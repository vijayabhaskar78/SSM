"""
EncoderConfig — single source of truth for the Conformer encoder.

Parameter budget (defaults):
  CausalConvSubsampling :   ~2.5 M
  16 × ConformerBlock   :  ~96.0 M
  CTC head              :   ~0.1 M
  ─────────────────────────────────
  Total                 :  ~98.6 M   (well under 150 M ceiling)
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EncoderConfig:
    # ── Input ────────────────────────────────────────────────────────────────
    input_dim: int = 80          # log-mel bins
    sample_rate: int = 16_000
    n_fft: int = 400             # 25 ms window  @ 16 kHz
    hop_length: int = 320        # 20 ms hop     → 50 fps raw
    f_min: float = 80.0
    f_max: float = 7_600.0

    # ── Architecture ─────────────────────────────────────────────────────────
    hidden_dim: int = 512
    num_heads: int = 8           # head_dim = 64
    num_layers: int = 16
    ff_expansion_factor: int = 4
    conv_kernel_size: int = 31   # depthwise kernel; must be odd
    dropout: float = 0.1
    subsampling_factor: int = 4  # 50 fps → 12.5 fps

    # ── Streaming ─────────────────────────────────────────────────────────────
    # 400 ms / 20 ms = 20 raw frames → 5 subsampled frames per chunk
    chunk_frames_in: int = 20    # raw frames per streaming chunk
    left_context_chunks: int = 4 # KV cache retains this many past chunks

    # ── CTC head ─────────────────────────────────────────────────────────────
    use_ctc: bool = True
    vocab_size: int = 29         # 26 letters + blank + space + unk

    # ── Training ─────────────────────────────────────────────────────────────
    use_amp: bool = True         # torch.cuda.amp mixed precision

    # ── Derived (read-only) ───────────────────────────────────────────────────
    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    @property
    def chunk_frames_out(self) -> int:
        """Subsampled frames produced per streaming chunk."""
        return self.chunk_frames_in // self.subsampling_factor

    @property
    def left_context_frames(self) -> int:
        """Max subsampled frames kept in MHSA KV cache."""
        return self.left_context_chunks * self.chunk_frames_out

    @property
    def conv_state_len(self) -> int:
        """Frames buffered for causal depthwise conv across chunk boundary."""
        return self.conv_kernel_size - 1

    @property
    def fps_out(self) -> float:
        """Output frame rate after subsampling."""
        return self.sample_rate / self.hop_length / self.subsampling_factor
