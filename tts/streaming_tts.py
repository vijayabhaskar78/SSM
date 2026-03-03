"""
StreamingTTS — sentence-level streaming synthesis via Kokoro-82M.

Architecture decision: sentence-level (not token-level) dispatch
----------------------------------------------------------------
Kokoro operates on full phrases. Dispatching per-token would require a
live autoregressive TTS model (e.g. SoundStorm / VoiceBox), adding
another 200-400M parameters we don't have headroom for.

Sentence-level dispatch gives < 300 ms first-audio latency for short
sentences (typical opening phrase: "Sure, I'll..." → 2-4 words → ~100 ms
TTS inference on GPU for 82M params).

Streaming flow
--------------
  LM yields tokens one at a time → SentenceAccumulator buffers until
  punctuation or max_buffer_tokens → dispatches complete phrase to Kokoro
  → Kokoro returns audio tensor → AudioOutputStream.push()

Barge-in
---------
  interrupt() flushes both the sentence buffer AND the audio queue,
  stopping playback immediately.
"""
from __future__ import annotations

import logging
import threading
from typing import List, Optional

import numpy as np
import torch

from .audio_output import AudioOutputStream

logger = logging.getLogger(__name__)

_SENTENCE_ENDINGS = frozenset([".", "!", "?", "\n", "…", "。", "！", "？"])


class StreamingTTS:
    def __init__(
        self,
        model_id: str = "hexgrad/Kokoro-82M",
        voice: str = "af_heart",
        speed: float = 1.0,
        sample_rate: int = 24_000,
        max_buffer_tokens: int = 40,
        device: str = "cuda",
        audio_output: Optional[AudioOutputStream] = None,
    ) -> None:
        self._voice = voice
        self._speed = speed
        self._sr = sample_rate
        self._max_buffer = max_buffer_tokens
        self._device = device

        self._audio_out = audio_output or AudioOutputStream(sample_rate=sample_rate)

        self._token_buf: List[str] = []
        self._interrupt_event = threading.Event()

        # Lazy-load Kokoro to keep import side effects out of module init
        self._pipeline = None
        self._model_id = model_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Explicitly load the Kokoro pipeline (call once at startup)."""
        logger.info("Loading Kokoro-82M from %s …", self._model_id)
        try:
            from kokoro import KPipeline  # type: ignore[import]
            # lang_code 'a' = American English; change for other locales
            self._pipeline = KPipeline(lang_code="a")
        except ImportError:
            logger.error(
                "Kokoro not installed. Run: pip install kokoro>=0.9.4 soundfile"
            )
            raise

    def push_token(self, token_str: str) -> None:
        """
        Accept a raw decoded token from the LM.
        Accumulates until a sentence boundary or max_buffer_tokens,
        then dispatches to synthesis in a background thread.
        """
        if self._interrupt_event.is_set():
            return

        self._token_buf.append(token_str)
        text_so_far = "".join(self._token_buf)

        should_flush = (
            any(text_so_far.rstrip().endswith(c) for c in _SENTENCE_ENDINGS)
            or len(self._token_buf) >= self._max_buffer
        )

        if should_flush:
            phrase = text_so_far.strip()
            self._token_buf.clear()
            if phrase:
                t = threading.Thread(
                    target=self._synthesize_and_push,
                    args=(phrase,),
                    daemon=True,
                    name="tts-synth",
                )
                t.start()

    def flush(self) -> None:
        """Force synthesis of any remaining buffered tokens."""
        if self._interrupt_event.is_set():
            return
        phrase = "".join(self._token_buf).strip()
        self._token_buf.clear()
        if phrase:
            self._synthesize_and_push(phrase)

    def interrupt(self) -> None:
        """
        Immediately stop synthesis and clear audio buffer.
        Called on barge-in or replanning.
        """
        self._interrupt_event.set()
        self._token_buf.clear()
        self._audio_out.interrupt()

    def resume(self) -> None:
        self._interrupt_event.clear()
        self._audio_out.resume()

    def start_audio(self) -> None:
        self._audio_out.start()

    def stop_audio(self) -> None:
        self._audio_out.stop()

    @property
    def is_playing(self) -> bool:
        return self._audio_out.is_playing

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _synthesize_and_push(self, text: str) -> None:
        if self._interrupt_event.is_set():
            return
        if self._pipeline is None:
            logger.error("TTS pipeline not loaded — call load() first")
            return

        logger.debug("TTS synthesizing: %r", text)
        try:
            # Kokoro KPipeline.__call__ returns a generator of (audio, phonemes)
            # audio is a numpy float32 array at self._sr
            for audio, _phonemes in self._pipeline(
                text,
                voice=self._voice,
                speed=self._speed,
            ):
                if self._interrupt_event.is_set():
                    return
                if audio is not None and len(audio) > 0:
                    self._audio_out.push(audio.astype(np.float32))
        except Exception as exc:
            logger.error("TTS synthesis error for %r: %s", text, exc)
