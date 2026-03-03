"""
Voice Activity Detection via Silero-VAD.

Loaded from torch.hub (no extra package needed beyond torch).
Runs on CPU by default — GPU offers no meaningful speedup at 512-sample
chunks and avoids a VRAM competitor with the LM.

Frame processing:
  chunk_size = 512 samples @ 16 kHz → 32 ms per call
  Emits (is_speech: bool, utterance_ended: bool) per chunk.
  'utterance_ended' fires once per speech segment when silence crosses
  min_silence_duration_ms after a voiced region.
"""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


class VoiceActivityDetector:
    SAMPLE_RATE: int = 16_000
    CHUNK_SAMPLES: int = 512  # Silero requires power-of-2; 512 = ~32 ms

    def __init__(
        self,
        speech_threshold: float = 0.5,
        silence_threshold: float = 0.35,
        min_speech_ms: int = 250,
        min_silence_ms: int = 400,
        speech_pad_ms: int = 30,
        device: str = "cpu",
    ) -> None:
        self.device = device
        logger.info("Loading Silero-VAD from torch.hub …")
        self._model, utils = torch.hub.load(
            "snakers4/silero-vad",
            "silero_vad",
            trust_repo=True,
        )
        (
            _get_speech_ts,
            _,
            _read_audio,
            _VADIterator,
            _,
        ) = utils

        self._model = self._model.to(device)
        self._vad_iter = _VADIterator(
            self._model,
            threshold=speech_threshold,
            sampling_rate=self.SAMPLE_RATE,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )

        self._in_speech: bool = False

    # ------------------------------------------------------------------
    def process_chunk(self, audio: np.ndarray) -> Tuple[bool, bool]:
        """
        Feed exactly CHUNK_SAMPLES float32 samples.

        Returns
        -------
        (is_speech, utterance_ended)
          is_speech       — True while voice is active
          utterance_ended — True on the single frame that ends a segment
        """
        if len(audio) != self.CHUNK_SAMPLES:
            # Pad or truncate — keeps the iterator state clean
            buf = np.zeros(self.CHUNK_SAMPLES, dtype=np.float32)
            n = min(len(audio), self.CHUNK_SAMPLES)
            buf[:n] = audio[:n]
            audio = buf

        tensor = torch.from_numpy(audio).unsqueeze(0).to(self.device)  # [1, 512]

        result = self._vad_iter(tensor, return_seconds=False)

        utterance_ended = False
        if result is not None:
            if "start" in result:
                self._in_speech = True
            elif "end" in result:
                self._in_speech = False
                utterance_ended = True

        return self._in_speech, utterance_ended

    def reset(self) -> None:
        """Reset iterator state between sessions."""
        self._vad_iter.reset_states()
        self._in_speech = False
