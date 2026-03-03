"""
PipelineOrchestrator — the top-level controller.

Lifecycle
---------
  1. __init__:   Build all components from config.
  2. load():     Load model weights (blocking, called once).
  3. run():      Enter the async event loop (blocks until shutdown).
  4. shutdown(): Graceful teardown.

Audio capture
-------------
sounddevice.InputStream runs in a C callback thread. Each 512-sample
chunk is pushed to VAD synchronously. VAD result is emitted as an event
via EventBus.emit_threadsafe() which is safe from non-async threads.

Generation thread
-----------------
The LM custom generation loop is CPU/GPU-bound and cannot run inside
asyncio without blocking the event loop. It runs in a dedicated
threading.Thread. Token events are emitted via emit_threadsafe().

Barge-in
---------
When VAD fires SPEECH_START while state is SPEAKING:
  → interrupt TTS audio
  → cancel LM generation
  → transition to LISTENING
  → clear ASR/transcript buffers

Tool call flow
--------------
  LM token → ToolParser.feed()
    → on_partial_tool_call → executor.speculative_warmup(name)
    → on_complete_tool_call → EventBus emits COMPLETE_TOOL_CALL
  Orchestrator receives COMPLETE_TOOL_CALL:
    → cancel LM generation
    → state → TOOL_CALLING
    → await executor.execute(name, args)
    → inject tool_result into conversation history
    → build new prompt with result
    → restart LM generation in thread
    → state → THINKING → SPEAKING
"""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import sounddevice as sd

from config import load_config
from asr import VoiceActivityDetector, StreamingASR, TranscriptBuffer, HypothesisUpdate
from lm import LanguageModel, StreamingLMInference, ToolParser, ReplanningManager
from tts import StreamingTTS, AudioOutputStream
from tools import registry, ToolExecutor
from .event_bus import EventBus, Event, EventType
from .state_machine import PipelineStateMachine, State

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    def __init__(self, config_path: Optional[str] = None) -> None:
        self._cfg = load_config(config_path)
        self._bus = EventBus()
        self._sm = PipelineStateMachine()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # Component instances (populated in load())
        self._vad: Optional[VoiceActivityDetector] = None
        self._asr: Optional[StreamingASR] = None
        self._transcript_buf = TranscriptBuffer()
        self._lm: Optional[LanguageModel] = None
        self._inference: Optional[StreamingLMInference] = None
        self._replan_mgr: Optional[ReplanningManager] = None
        self._tts: Optional[StreamingTTS] = None
        self._executor = ToolExecutor(
            execution_timeout_sec=self._cfg["tools"]["execution_timeout_sec"]
        )

        # Conversation history (multi-turn)
        self._history: List[dict] = []
        self._pending_tool_results: List[dict] = []
        self._current_hypothesis: str = ""

        # Generation thread management
        self._gen_thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()

        self._register_state_hooks()

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load all model weights. Call once before run()."""
        cfg = self._cfg
        device = cfg["system"]["device"]

        logger.info("=== Loading components ===")

        self._vad = VoiceActivityDetector(
            speech_threshold=cfg["vad"]["speech_threshold"],
            silence_threshold=cfg["vad"]["silence_threshold"],
            min_speech_ms=cfg["vad"]["min_speech_duration_ms"],
            min_silence_ms=cfg["vad"]["min_silence_duration_ms"],
            speech_pad_ms=cfg["vad"]["speech_pad_ms"],
            device="cpu",  # VAD on CPU — no VRAM cost, plenty fast
        )

        self._asr = StreamingASR(
            model_id=cfg["asr"]["model_id"],
            compute_dtype=cfg["asr"]["compute_dtype"],
            device=device,
            window_size_sec=cfg["asr"]["window_size_sec"],
            hop_size_sec=cfg["asr"]["hop_size_sec"],
            min_energy_threshold=cfg["asr"]["min_energy_threshold"],
            on_update=self._on_asr_update,   # called from ASR worker thread
        )

        self._lm = LanguageModel(
            model_id=cfg["lm"]["model_id"],
            device=device,
            load_in_4bit=cfg["lm"]["load_in_4bit"],
        )
        self._inference = StreamingLMInference(self._lm)
        self._replan_mgr = ReplanningManager(
            inference=self._inference,
            replan_threshold_words=cfg["replanning"]["replan_threshold_words"],
            max_replan_token=cfg["replanning"]["max_replan_token"],
            on_replan=self._on_replan_triggered,
        )

        audio_out = AudioOutputStream(
            sample_rate=cfg["tts"]["sample_rate"],
            channels=1,
        )
        self._tts = StreamingTTS(
            model_id=cfg["tts"]["model_id"],
            voice=cfg["tts"]["voice"],
            speed=cfg["tts"]["speed"],
            sample_rate=cfg["tts"]["sample_rate"],
            max_buffer_tokens=cfg["tts"]["max_buffer_tokens"],
            device=device,
            audio_output=audio_out,
        )
        self._tts.load()

        logger.info("=== All components loaded ===")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._bus.set_loop(self._loop)
        self._executor_loop = self._loop

        self._tts.start_audio()
        self._start_audio_capture()

        logger.info("Pipeline running. Speak into the microphone.")

        try:
            await self._event_loop()
        finally:
            self._shutdown()

    # ------------------------------------------------------------------
    # Audio capture (runs in sounddevice C-thread)
    # ------------------------------------------------------------------

    def _start_audio_capture(self) -> None:
        cfg = self._cfg
        self._mic_stream = sd.InputStream(
            samplerate=cfg["asr"]["sample_rate"],
            channels=1,
            dtype="float32",
            blocksize=cfg["vad"]["chunk_size_samples"],
            callback=self._audio_callback,
        )
        self._mic_stream.start()
        logger.info("Microphone capture started")

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """Called from the sounddevice C thread ~every 32 ms."""
        audio = indata[:, 0].copy()  # mono

        is_speech, utterance_ended = self._vad.process_chunk(audio)

        if is_speech or utterance_ended:
            self._asr.push_audio(audio, is_final=utterance_ended)

        if is_speech and self._sm.is_in(State.SPEAKING):
            self._bus.emit_threadsafe(Event(EventType.AUDIO_BARGE_IN))

        if utterance_ended:
            self._bus.emit_threadsafe(Event(EventType.VAD_SPEECH_END))
        elif is_speech and self._sm.is_in(State.IDLE):
            self._bus.emit_threadsafe(Event(EventType.VAD_SPEECH_START))

    # ------------------------------------------------------------------
    # ASR callback (called from ASR worker thread)
    # ------------------------------------------------------------------

    def _on_asr_update(self, update: HypothesisUpdate) -> None:
        annotated = self._transcript_buf.update(update)
        self._current_hypothesis = annotated.text

        if self._sm.is_in(State.LISTENING, State.THINKING):
            self._replan_mgr.consider(annotated)

        event_type = EventType.UTTERANCE_FINAL if update.is_final else EventType.HYPOTHESIS_UPDATE
        self._bus.emit_threadsafe(Event(event_type, payload=annotated))

    def _on_replan_triggered(self, new_hypothesis: str) -> None:
        self._bus.emit_threadsafe(Event(EventType.LM_REPLAN, payload=new_hypothesis))

    # ------------------------------------------------------------------
    # Main async event loop
    # ------------------------------------------------------------------

    async def _event_loop(self) -> None:
        # Subscribe to all relevant event types
        bus = self._bus
        q: asyncio.Queue[Event] = asyncio.Queue()
        for et in EventType:
            if et != EventType.SHUTDOWN:
                bus.subscribe(et, q)

        while not self._shutdown_event.is_set():
            try:
                event = await asyncio.wait_for(q.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            await self._dispatch(event)

    async def _dispatch(self, event: Event) -> None:
        et = event.type

        if et == EventType.VAD_SPEECH_START:
            if self._sm.is_in(State.IDLE):
                self._sm.transition(State.LISTENING)
                self._transcript_buf.reset()
                self._replan_mgr.reset()

        elif et == EventType.AUDIO_BARGE_IN:
            self._handle_barge_in()

        elif et == EventType.HYPOTHESIS_UPDATE:
            update: HypothesisUpdate = event.payload
            if self._sm.is_in(State.LISTENING) and update.confidence > 0.5:
                # Speculatively start generation if not already running
                if self._gen_thread is None or not self._gen_thread.is_alive():
                    self._start_generation(update.text, speculative=True)

        elif et == EventType.UTTERANCE_FINAL:
            update: HypothesisUpdate = event.payload
            self._sm.transition(State.THINKING)
            # Final transcript: cancel speculative gen, restart with full hypothesis
            self._inference.cancel()
            if self._gen_thread and self._gen_thread.is_alive():
                self._gen_thread.join(timeout=2.0)
            self._start_generation(update.text, speculative=False)

        elif et == EventType.LM_REPLAN:
            new_text: str = event.payload
            logger.info("Replan: restarting generation with: %r", new_text)
            self._tts.interrupt()
            self._start_generation(new_text, speculative=True)

        elif et == EventType.PARTIAL_TOOL_CALL:
            name, _ = event.payload
            if self._cfg["tools"]["speculative_warmup"]:
                self._executor.speculative_warmup(name)

        elif et == EventType.COMPLETE_TOOL_CALL:
            name, args = event.payload
            await self._handle_tool_call(name, args)

        elif et == EventType.LM_TOKEN:
            token_str, _ = event.payload
            if self._sm.is_in(State.THINKING, State.SPEAKING):
                self._tts.push_token(token_str)
                if self._sm.is_in(State.THINKING):
                    self._sm.transition(State.SPEAKING)

        elif et == EventType.LM_GENERATION_DONE:
            self._tts.flush()
            if not self._sm.is_in(State.TOOL_CALLING):
                # Append assistant turn to history
                if hasattr(event, "payload") and event.payload:
                    self._history.append({"role": "assistant", "content": event.payload})

        elif et == EventType.TTS_PHRASE_DONE:
            if not self._tts.is_playing and self._sm.is_in(State.SPEAKING):
                self._sm.transition(State.IDLE)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _start_generation(self, user_text: str, speculative: bool = False) -> None:
        """Start LM generation in a daemon thread."""
        tools = registry.get_tool_definitions()
        messages = self._lm.build_messages(
            user_text=user_text,
            tools=tools,
            history=self._history,
            tool_results=self._pending_tool_results or None,
        )
        self._pending_tool_results.clear()
        input_ids = self._lm.messages_to_ids(messages)

        self._replan_mgr.set_prompt_length(int(input_ids.shape[-1]))

        tool_parser = ToolParser(
            on_text=lambda t: self._bus.emit_threadsafe(Event(EventType.LM_TOKEN, (t, None))),
            on_partial_tool_call=lambda n, a: self._bus.emit_threadsafe(
                Event(EventType.PARTIAL_TOOL_CALL, (n, a))
            ),
            on_complete_tool_call=lambda n, a: self._bus.emit_threadsafe(
                Event(EventType.COMPLETE_TOOL_CALL, (n, a))
            ),
        )

        cfg = self._cfg["lm"]

        def _generate():
            full_response = []
            gen = self._inference.stream(
                input_ids=input_ids,
                max_new_tokens=cfg["max_new_tokens"],
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
                repetition_penalty=cfg["repetition_penalty"],
            )
            for token_str, token_id in gen:
                tool_parser.feed(token_str)
                full_response.append(token_str)

            self._bus.emit_threadsafe(
                Event(EventType.LM_GENERATION_DONE, "".join(full_response))
            )

        self._inference.cancel()
        if self._gen_thread and self._gen_thread.is_alive():
            self._gen_thread.join(timeout=1.0)

        self._gen_thread = threading.Thread(
            target=_generate,
            daemon=True,
            name="lm-gen",
        )
        self._gen_thread.start()

    # ------------------------------------------------------------------
    # Tool call handling
    # ------------------------------------------------------------------

    async def _handle_tool_call(self, name: str, args: dict) -> None:
        self._inference.cancel()
        self._sm.transition(State.TOOL_CALLING)

        result = await self._executor.execute(name, args)
        self._pending_tool_results.append(result)

        # Re-inject result and continue generation
        self._sm.transition(State.THINKING)
        self._start_generation(self._current_hypothesis)

    # ------------------------------------------------------------------
    # Barge-in
    # ------------------------------------------------------------------

    def _handle_barge_in(self) -> None:
        logger.info("Barge-in detected — interrupting TTS and generation")
        self._tts.interrupt()
        self._inference.cancel()
        self._tts.resume()
        self._sm.transition(State.LISTENING)
        self._transcript_buf.reset()
        self._replan_mgr.reset()
        self._history.append({
            "role": "assistant",
            "content": "[interrupted by user]",
        })

    # ------------------------------------------------------------------
    # State hooks
    # ------------------------------------------------------------------

    def _register_state_hooks(self) -> None:
        @self._sm.on_enter(State.IDLE)
        def _on_idle(from_: State, to: State) -> None:
            logger.debug("Pipeline idle")

        @self._sm.on_enter(State.LISTENING)
        def _on_listening(from_: State, to: State) -> None:
            if self._tts:
                self._tts.resume()

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _shutdown(self) -> None:
        logger.info("Shutting down pipeline …")
        self._inference.cancel()
        if self._asr:
            self._asr.stop()
        if hasattr(self, "_mic_stream"):
            self._mic_stream.stop()
            self._mic_stream.close()
        if self._tts:
            self._tts.stop_audio()

    def request_shutdown(self) -> None:
        self._shutdown_event.set()
