"""
AudioOutputStream — non-blocking audio playback via sounddevice.

Design
------
Uses a ring buffer (collections.deque of chunks) and a sounddevice
OutputStream with a callback. The callback pulls chunks on demand at
the hardware interrupt interval — never blocks the Python thread.

Barge-in support: call interrupt() to immediately drain the buffer and
silence the output. The orchestrator calls this when VAD detects new
speech while TTS is playing.
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

_DTYPE = "float32"


class AudioOutputStream:
    def __init__(
        self,
        sample_rate: int = 24_000,
        channels: int = 1,
        blocksize: int = 1024,
        device: Optional[int] = None,   # None = system default output
    ) -> None:
        self._sr = sample_rate
        self._channels = channels
        self._blocksize = blocksize

        self._queue: deque[np.ndarray] = deque()
        self._lock = threading.Lock()
        self._interrupted = threading.Event()
        self._active = False
        self._leftover: Optional[np.ndarray] = None   # partial chunk carried over

        self._stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype=_DTYPE,
            blocksize=blocksize,
            device=device,
            callback=self._callback,
            finished_callback=self._on_stream_finished,
        )

    # ------------------------------------------------------------------
    def start(self) -> None:
        self._stream.start()
        self._active = True

    def stop(self) -> None:
        self._stream.stop()
        self._active = False

    def close(self) -> None:
        self._stream.close()

    # ------------------------------------------------------------------
    def push(self, audio: np.ndarray) -> None:
        """
        Enqueue float32 PCM audio for playback.
        Thread-safe; called from TTS thread.
        """
        if audio.ndim == 2 and audio.shape[1] == 1:
            audio = audio[:, 0]
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        with self._lock:
            self._queue.append(audio)

    def interrupt(self) -> None:
        """
        Immediately silence output and flush pending audio.
        Called on barge-in or replanning.
        """
        with self._lock:
            self._queue.clear()
            self._leftover = None
        self._interrupted.set()

    def resume(self) -> None:
        self._interrupted.clear()

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return bool(self._queue) or self._leftover is not None

    # ------------------------------------------------------------------
    def _callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time,
        status: sd.CallbackFlags,
    ) -> None:
        if status.output_underflow:
            logger.debug("Audio output underflow")

        if self._interrupted.is_set():
            outdata[:] = 0.0
            return

        filled = 0
        with self._lock:
            # Drain leftover from previous callback
            if self._leftover is not None:
                take = min(len(self._leftover), frames)
                outdata[:take, 0] = self._leftover[:take]
                filled = take
                self._leftover = self._leftover[take:] if take < len(self._leftover) else None

            # Pull from queue
            while filled < frames and self._queue:
                chunk = self._queue.popleft()
                need = frames - filled
                if len(chunk) <= need:
                    outdata[filled : filled + len(chunk), 0] = chunk
                    filled += len(chunk)
                else:
                    outdata[filled:frames, 0] = chunk[:need]
                    self._leftover = chunk[need:]
                    filled = frames

        # Zero-pad if queue is empty
        if filled < frames:
            outdata[filled:, 0] = 0.0

    def _on_stream_finished(self) -> None:
        logger.debug("Audio stream finished")
