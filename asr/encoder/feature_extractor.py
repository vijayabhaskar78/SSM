"""
LogMelExtractor — streaming-compatible log-mel front-end.

Design choices
--------------
- torchaudio MelSpectrogram is used for correctness and GPU support.
- Per-bin mean/std normalisation is fitted offline from data and stored
  as non-trainable buffers so it travels with the checkpoint.
- `forward_chunk` accepts raw waveform chunks and maintains a small
  overlap buffer so that STFT frames are consistent across chunk
  boundaries (avoids discontinuity artefacts at chunk edges).
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

try:
    import torchaudio
    _HAS_TORCHAUDIO = True
except ImportError:  # pragma: no cover
    _HAS_TORCHAUDIO = False

from .config import EncoderConfig

logger = logging.getLogger(__name__)


class LogMelExtractor(nn.Module):
    """
    Converts raw waveform → normalised 80-dim log-mel spectrogram.

    Output shape: (B, T_frames, n_mels)  where T_frames = samples / hop_length
    """

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        if not _HAS_TORCHAUDIO:
            raise ImportError("torchaudio is required for LogMelExtractor")

        self.hop_length = cfg.hop_length
        self.n_mels = cfg.input_dim
        self.fps = cfg.sample_rate / cfg.hop_length  # 50.0

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.input_dim,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            power=2.0,
        )

        # Normalisation buffers — updated via fit_normalizer(), not via grad.
        self.register_buffer("mean", torch.zeros(cfg.input_dim))
        self.register_buffer("std", torch.ones(cfg.input_dim))
        self._normalizer_fitted = False

        # Streaming overlap: last (n_fft - hop_length) samples
        # ensures the STFT window is correctly centred at chunk boundaries.
        self._overlap = cfg.n_fft - cfg.hop_length  # 80 samples

    # ── Full-sequence forward ────────────────────────────────────────────────

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (B, samples) float32, range [-1, 1]
        Returns:
            log_mel: (B, T_frames, n_mels)
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        mel = self.mel_spec(waveform)              # (B, n_mels, T)
        log_mel = torch.log(mel.clamp(min=1e-9))  # (B, n_mels, T)

        if self._normalizer_fitted:
            # mean/std are (n_mels,); broadcast over batch and time.
            log_mel = (log_mel - self.mean[:, None]) / (self.std[:, None] + 1e-8)

        return log_mel.transpose(1, 2)  # (B, T, n_mels)

    # ── Streaming forward ────────────────────────────────────────────────────

    def forward_chunk(
        self,
        waveform_chunk: torch.Tensor,
        overlap_buf: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Process one waveform chunk in streaming mode.

        Args:
            waveform_chunk: (B, chunk_samples)
            overlap_buf   : (B, overlap) — tail of previous chunk, or None
        Returns:
            log_mel      : (B, T_chunk_frames, n_mels)
            new_overlap  : (B, overlap) — tail of current chunk for next call
        """
        B = waveform_chunk.shape[0]
        if overlap_buf is None:
            overlap_buf = torch.zeros(
                B, self._overlap,
                device=waveform_chunk.device,
                dtype=waveform_chunk.dtype,
            )

        # Prepend overlap so STFT frames align with full-sequence processing.
        padded = torch.cat([overlap_buf, waveform_chunk], dim=1)
        log_mel_padded = self.forward(padded)  # (B, T_padded, n_mels)

        # Drop the frames that came purely from the overlap prefix.
        overlap_frames = self._overlap // self.hop_length
        log_mel = log_mel_padded[:, overlap_frames:]

        new_overlap = waveform_chunk[:, -self._overlap:]
        return log_mel, new_overlap

    # ── Normaliser fitting ───────────────────────────────────────────────────

    @torch.no_grad()
    def fit_normalizer(self, dataloader, max_batches: int = 2000) -> None:
        """
        Compute per-bin mean and std from a dataloader.

        Each batch must contain a 'waveform' key of shape (B, samples).
        Stores result in self.mean / self.std buffers.
        """
        device = self.mean.device
        sum_ = torch.zeros(self.n_mels, device=device)
        sq_sum = torch.zeros(self.n_mels, device=device)
        count = 0

        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break
            wav = batch["waveform"].to(device)
            mel = self.mel_spec(wav)
            log_mel = torch.log(mel.clamp(min=1e-9))  # (B, n_mels, T)
            sum_ += log_mel.sum(dim=[0, 2])
            sq_sum += (log_mel ** 2).sum(dim=[0, 2])
            count += log_mel.shape[0] * log_mel.shape[2]

        self.mean.copy_(sum_ / count)
        self.std.copy_((sq_sum / count - self.mean ** 2).clamp(min=1e-8).sqrt())
        self._normalizer_fitted = True
        logger.info(
            "LogMelExtractor normaliser fitted on %d frames. "
            "Mean ∈ [%.2f, %.2f], Std ∈ [%.3f, %.3f]",
            count, self.mean.min(), self.mean.max(),
            self.std.min(), self.std.max(),
        )
