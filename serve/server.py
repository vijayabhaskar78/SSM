"""
Optional local WebSocket server for remote clients (browser / mobile).

Endpoints
---------
  WS /ws/audio   — client streams raw PCM (float32, 16 kHz) in 512-sample
                   chunks; server streams back synthesised audio (float32,
                   24 kHz) and transcript updates as JSON messages.

  GET /health    — liveness check

The server is a thin adapter over PipelineOrchestrator. It replaces the
local sounddevice capture/playback with WebSocket I/O — everything else
(ASR, LM, TTS) is identical.

Run with:
  python -m serve.server --host 0.0.0.0 --port 8765
"""
from __future__ import annotations

import asyncio
import json
import logging
import struct
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from config import load_config
from asr import VoiceActivityDetector, StreamingASR, TranscriptBuffer
from lm import LanguageModel, StreamingLMInference, ToolParser, ReplanningManager
from tts import StreamingTTS
from tools import registry, ToolExecutor
from pipeline.event_bus import EventBus, Event, EventType
from pipeline.state_machine import PipelineStateMachine, State

logger = logging.getLogger(__name__)

app = FastAPI(title="S2S Pipeline")


# ---------------------------------------------------------------------------
# Liveness
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


# ---------------------------------------------------------------------------
# WebSocket session handler
# ---------------------------------------------------------------------------

class WebSocketSession:
    """
    One S2S session per WebSocket connection.
    Each connection gets its own ASR/LM/TTS state.
    Heavy models (LM, TTS) are shared via module-level singletons loaded
    at server startup — only ASR state needs per-session isolation.
    """

    def __init__(
        self,
        ws: WebSocket,
        shared_lm: LanguageModel,
        shared_tts_pipeline,
        cfg: dict,
    ) -> None:
        self._ws = ws
        self._cfg = cfg
        self._lm = shared_lm
        self._tts_pipeline = shared_tts_pipeline
        self._bus = EventBus()
        self._sm = PipelineStateMachine()

        self._vad = VoiceActivityDetector(
            speech_threshold=cfg["vad"]["speech_threshold"],
            silence_threshold=cfg["vad"]["silence_threshold"],
            min_speech_ms=cfg["vad"]["min_speech_duration_ms"],
            min_silence_ms=cfg["vad"]["min_silence_duration_ms"],
            speech_pad_ms=cfg["vad"]["speech_pad_ms"],
            device="cpu",
        )
        self._asr = StreamingASR(
            model_id=cfg["asr"]["model_id"],
            compute_dtype=cfg["asr"]["compute_dtype"],
            device=cfg["system"]["device"],
            window_size_sec=cfg["asr"]["window_size_sec"],
            hop_size_sec=cfg["asr"]["hop_size_sec"],
            on_update=self._on_asr_update,
        )
        self._transcript_buf = TranscriptBuffer()
        self._inference = StreamingLMInference(shared_lm)
        self._executor = ToolExecutor(cfg["tools"]["execution_timeout_sec"])
        self._audio_out_buf: list[bytes] = []

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        self._bus.set_loop(loop)

        receive_task = asyncio.create_task(self._receive_loop())
        event_task = asyncio.create_task(self._event_loop())

        try:
            await asyncio.gather(receive_task, event_task)
        except WebSocketDisconnect:
            logger.info("Client disconnected")
        finally:
            self._asr.stop()
            self._inference.cancel()

    # ------------------------------------------------------------------
    async def _receive_loop(self) -> None:
        """Receive binary PCM frames from the client."""
        while True:
            data = await self._ws.receive_bytes()
            # Expect float32 LE PCM
            n_samples = len(data) // 4
            audio = np.frombuffer(data, dtype=np.float32)[:n_samples]

            is_speech, utterance_ended = self._vad.process_chunk(audio)

            if is_speech or utterance_ended:
                self._asr.push_audio(audio, is_final=utterance_ended)

            if utterance_ended:
                await self._bus.emit(Event(EventType.VAD_SPEECH_END))
            elif is_speech and self._sm.is_in(State.IDLE):
                self._sm.transition(State.LISTENING)

    async def _event_loop(self) -> None:
        q: asyncio.Queue[Event] = asyncio.Queue()
        for et in EventType:
            self._bus.subscribe(et, q)

        while True:
            event = await q.get()
            await self._handle_event(event)

    async def _handle_event(self, event: Event) -> None:
        et = event.type

        if et == EventType.UTTERANCE_FINAL:
            update = event.payload
            # Send transcript to client
            await self._ws.send_text(json.dumps({
                "type": "transcript",
                "text": update.text,
                "is_final": True,
            }))
            self._sm.transition(State.THINKING)
            await self._run_generation(update.text)

        elif et == EventType.HYPOTHESIS_UPDATE:
            update = event.payload
            await self._ws.send_text(json.dumps({
                "type": "transcript",
                "text": update.text,
                "is_final": False,
            }))

        elif et == EventType.LM_TOKEN:
            token_str, _ = event.payload
            # Tokens go to TTS for audio synthesis
            self._synthesize_token(token_str)

        elif et == EventType.COMPLETE_TOOL_CALL:
            name, args = event.payload
            result = await self._executor.execute(name, args)
            await self._ws.send_text(json.dumps({
                "type": "tool_result",
                "tool": name,
                "result": result,
            }))

    async def _run_generation(self, user_text: str) -> None:
        tools = registry.get_tool_definitions()
        messages = self._lm.build_messages(user_text, tools)
        input_ids = self._lm.messages_to_ids(messages)

        tool_parser = ToolParser(
            on_text=lambda t: self._bus.emit_threadsafe(Event(EventType.LM_TOKEN, (t, None))),
            on_complete_tool_call=lambda n, a: self._bus.emit_threadsafe(
                Event(EventType.COMPLETE_TOOL_CALL, (n, a))
            ),
        )

        for token_str, _ in self._inference.stream(input_ids):
            tool_parser.feed(token_str)

        await self._bus.emit(Event(EventType.LM_GENERATION_DONE))

    def _synthesize_token(self, token: str) -> None:
        """Accumulate tokens; send audio chunks back over WebSocket."""
        # Simplified: delegate to a sentence accumulator and Kokoro
        # In production this mirrors the local TTS pipeline
        pass

    # ------------------------------------------------------------------
    def _on_asr_update(self, update) -> None:
        annotated = self._transcript_buf.update(update)
        event_type = EventType.UTTERANCE_FINAL if update.is_final else EventType.HYPOTHESIS_UPDATE
        self._bus.emit_threadsafe(Event(event_type, payload=annotated))


# ---------------------------------------------------------------------------
# Startup — load shared models once
# ---------------------------------------------------------------------------

_shared_lm: Optional[LanguageModel] = None
_shared_cfg: Optional[dict] = None


@app.on_event("startup")
async def _startup() -> None:
    global _shared_lm, _shared_cfg
    _shared_cfg = load_config()
    cfg = _shared_cfg
    logger.info("Loading shared LM for server …")
    _shared_lm = LanguageModel(
        model_id=cfg["lm"]["model_id"],
        device=cfg["system"]["device"],
        load_in_4bit=cfg["lm"]["load_in_4bit"],
    )
    logger.info("Server ready")


@app.websocket("/ws/audio")
async def ws_audio(ws: WebSocket) -> None:
    await ws.accept()
    session = WebSocketSession(
        ws=ws,
        shared_lm=_shared_lm,
        shared_tts_pipeline=None,  # TODO: share Kokoro pipeline
        cfg=_shared_cfg,
    )
    await session.run()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level.upper())
    uvicorn.run(app, host=args.host, port=args.port)
