"""
Conformer building blocks — all streaming-aware.

Block topology (per original paper, Gulati et al. 2020):
    x = x + 0.5 * FF(x)
    x = x + MHSA(x)
    x = x + Conv(x)
    x = x + 0.5 * FF(x)
    x = LayerNorm(x)

Streaming modifications
-----------------------
FeedForward   : stateless — no changes needed.
MHSA          : rolling KV cache for left-context attention.
                Queries attend to [all cached frames] + [causal within chunk].
ConvModule    : depthwise conv is causal; (kernel_size-1) frame buffer
                maintained between chunks so continuity is preserved.
Subsampling   : two causal Conv1D layers (stride 2), each prepends
                a 2-frame boundary buffer. Zero-padded at t=0.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EncoderConfig


# ── Sinusoidal Positional Encoding ──────────────────────────────────────────

class SinusoidalPE(nn.Module):
    """Absolute sinusoidal PE with streaming offset support."""

    def __init__(self, hidden_dim: int, max_len: int = 8192) -> None:
        super().__init__()
        pe = torch.zeros(max_len, hidden_dim)
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(
            torch.arange(0, hidden_dim, 2).float()
            * (-math.log(10_000.0) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)  # (max_len, D)

    def forward(self, length: int, offset: int = 0) -> torch.Tensor:
        """Returns (length, hidden_dim) positional vectors starting at `offset`."""
        return self.pe[offset: offset + length]  # type: ignore[index]


# ── Feed-Forward Module ──────────────────────────────────────────────────────

class FeedForwardModule(nn.Module):
    """
    LN → Linear(D → 4D) → SiLU → Dropout → Linear(4D → D) → Dropout
    Half-step residual is applied by the parent ConformerBlock.
    """

    def __init__(self, hidden_dim: int, expansion: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        inner = hidden_dim * expansion
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, inner)
        self.fc2 = nn.Linear(inner, hidden_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        return self.drop(self.fc2(self.drop(self.act(self.fc1(self.norm(x))))))


# ── Multi-Head Self-Attention (streaming) ───────────────────────────────────

class StreamingMHSA(nn.Module):
    """
    MHSA with a rolling KV cache for streaming left-context attention.

    At each chunk step:
      - Q, K, V projections are computed for the current chunk only.
      - Cached K, V from previous chunks are prepended.
      - Causal masking is applied within the current chunk.
      - The KV cache is trimmed to `left_context_frames` before returning.
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, D) → (B, H, T, head_dim)"""
        B, T, D = x.shape
        return x.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        left_context_frames: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x                  : (B, T_chunk, D)
            kv_cache           : (K_prev, V_prev) each (B, H, T_cache, head_dim)
            left_context_frames: max frames to retain in cache after this step
        Returns:
            out      : (B, T_chunk, D)  — with residual added
            new_cache: (K, V) trimmed to left_context_frames
        """
        residual = x
        B, T, D = x.shape
        x_n = self.norm(x)

        Q = self._split(self.q_proj(x_n))  # (B, H, T, hd)
        K = self._split(self.k_proj(x_n))
        V = self._split(self.v_proj(x_n))

        # Extend K/V with cached context
        if kv_cache is not None:
            K_prev, V_prev = kv_cache
            K = torch.cat([K_prev, K], dim=2)  # (B, H, T_cache+T, hd)
            V = torch.cat([V_prev, V], dim=2)

        T_total = K.shape[2]
        T_cache = T_total - T

        # Attention scores
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B,H,T,T_total)

        # Build causal attention mask:
        #   - All cached frames (columns 0..T_cache-1): always visible
        #   - Current chunk (columns T_cache..T_total-1): causal (lower-tri)
        mask = torch.ones(T, T_total, dtype=torch.bool, device=x.device)
        chunk_future = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1
        )
        mask[:, T_cache:] = ~chunk_future  # block future positions in chunk

        attn = attn.masked_fill(~mask[None, None], float("-inf"))
        attn = self.drop(F.softmax(attn, dim=-1))

        out = torch.matmul(attn, V)                         # (B, H, T, hd)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.out_proj(out)

        # Trim KV cache to left_context_frames
        if left_context_frames > 0:
            K_new = K[:, :, -left_context_frames:].detach()
            V_new = V[:, :, -left_context_frames:].detach()
        else:
            K_new = K.detach()
            V_new = V.detach()

        return residual + self.drop(out), (K_new, V_new)


# ── Convolution Module (streaming) ──────────────────────────────────────────

class StreamingConvModule(nn.Module):
    """
    Conformer convolution module with causal streaming.

    Structure:
        LN → Pointwise(D→2D) → GLU → DepthwiseCausal(kernel) → BN → SiLU
           → Pointwise(D→D) → Dropout

    The depthwise conv is causal: it sees only the current frame and
    (kernel_size-1) frames to the left. A state buffer carries those
    left frames across chunk boundaries.
    """

    def __init__(
        self, hidden_dim: int, kernel_size: int = 31, dropout: float = 0.1
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.hidden_dim = hidden_dim
        self.state_len = kernel_size - 1  # frames buffered per chunk

        self.norm = nn.LayerNorm(hidden_dim)
        self.pw1 = nn.Conv1d(hidden_dim, 2 * hidden_dim, kernel_size=1)
        self.dw = nn.Conv1d(
            hidden_dim, hidden_dim,
            kernel_size=kernel_size,
            padding=0,      # handled manually via state buffer
            groups=hidden_dim,
        )
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.pw2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x         : (B, T, D)
            conv_state: (B, D, state_len) — left-context frames from prev chunk
        Returns:
            out      : (B, T, D)  — with residual added
            new_state: (B, D, state_len)
        """
        residual = x
        B, T, D = x.shape

        x = self.norm(x).transpose(1, 2)   # (B, D, T)

        # Pointwise expand + GLU
        x = self.pw1(x)                     # (B, 2D, T)
        x = F.glu(x, dim=1)                # (B, D, T)

        # Causal depthwise conv via explicit left-padding with state
        if conv_state is None:
            conv_state = torch.zeros(B, D, self.state_len, device=x.device, dtype=x.dtype)

        x_padded = torch.cat([conv_state, x], dim=2)           # (B, D, state+T)
        new_state = x_padded[:, :, -self.state_len:].detach()  # save last state_len frames
        x = self.dw(x_padded)                                  # (B, D, T)

        x = self.act(self.bn(x))
        x = self.drop(self.pw2(x))

        return residual + x.transpose(1, 2), new_state


# ── Causal Conv Subsampling ──────────────────────────────────────────────────

class CausalConvSubsampling(nn.Module):
    """
    Two causal Conv1D layers (stride 2 each) → 4× time reduction.

    Timeline:
        raw frames @ 50 fps  →  subsampled @ 12.5 fps

    Streaming:
        Each layer maintains a 2-frame boundary buffer across chunks
        so that the first output frame of each chunk sees the correct
        left-context from the previous chunk.

    Memory for state: 2 layers × 2 frames × C channels = negligible.
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        mid = output_dim // 2

        # Project frequency dimension first (pointwise over features)
        self.input_proj = nn.Linear(input_dim, mid)

        # Two strided causal conv layers; padding handled externally.
        self.conv1 = nn.Conv1d(mid, mid, kernel_size=3, stride=2, padding=0)
        self.conv2 = nn.Conv1d(mid, output_dim, kernel_size=3, stride=2, padding=0)
        self.act = nn.GELU()

    # ── Full-sequence forward (training) ────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, input_dim)  — T must be divisible by 4.
        Returns: (B, T//4, output_dim)
        """
        x = self.act(self.input_proj(x))    # (B, T, mid)
        x = x.transpose(1, 2)              # (B, mid, T)

        # Left-pad 2 zeros to emulate causal conv at t=0
        x = F.pad(x, (2, 0))              # (B, mid, T+2)
        x = self.act(self.conv1(x))       # (B, mid, T//2)

        x = F.pad(x, (2, 0))
        x = self.act(self.conv2(x))       # (B, output_dim, T//4)

        return x.transpose(1, 2)          # (B, T//4, output_dim)

    # ── Streaming chunk forward ──────────────────────────────────────────────

    def forward_chunk(
        self,
        x: torch.Tensor,
        state1: Optional[torch.Tensor] = None,
        state2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Process one chunk without boundary artefacts.

        Args:
            x     : (B, T_chunk, input_dim)  — T_chunk divisible by 4
            state1: (B, mid, 2)  — tail of previous chunk before conv1
            state2: (B, out, 2)  — tail of previous chunk before conv2
        Returns:
            out       : (B, T_chunk//4, output_dim)
            new_state1: (B, mid, 2)
            new_state2: (B, out, 2)
        """
        B = x.shape[0]
        x = self.act(self.input_proj(x)).transpose(1, 2)  # (B, mid, T)
        mid = x.shape[1]

        if state1 is None:
            state1 = torch.zeros(B, mid, 2, device=x.device, dtype=x.dtype)

        x_padded = torch.cat([state1, x], dim=2)                # (B, mid, T+2)
        new_state1 = x_padded[:, :, -2:].detach()
        x = self.act(self.conv1(x_padded))                      # (B, mid, T//2)

        out_dim = self.conv2.out_channels
        if state2 is None:
            state2 = torch.zeros(B, out_dim, 2, device=x.device, dtype=x.dtype)

        x_padded2 = torch.cat([state2, x], dim=2)               # (B, mid, T//2+2)
        new_state2 = x_padded2[:, :, -2:].detach()
        x = self.act(self.conv2(x_padded2))                     # (B, out_dim, T//4)

        return x.transpose(1, 2), new_state1, new_state2


# ── Conformer Block ──────────────────────────────────────────────────────────

class ConformerBlock(nn.Module):
    """
    0.5·FF → MHSA → Conv → 0.5·FF → LN

    All sub-modules support streaming via explicit state arguments.
    """

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        self.ff1 = FeedForwardModule(cfg.hidden_dim, cfg.ff_expansion_factor, cfg.dropout)
        self.attn = StreamingMHSA(cfg.hidden_dim, cfg.num_heads, cfg.dropout)
        self.conv = StreamingConvModule(cfg.hidden_dim, cfg.conv_kernel_size, cfg.dropout)
        self.ff2 = FeedForwardModule(cfg.hidden_dim, cfg.ff_expansion_factor, cfg.dropout)
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self._left_ctx = cfg.left_context_frames

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        conv_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """
        Full-sequence or single-chunk forward (same code path).

        Returns:
            x         : (B, T, D)
            new_kv    : (K, V) tensors for next chunk
            new_conv  : (B, D, state_len)
        """
        x = x + 0.5 * self.ff1(x)
        x, new_kv = self.attn(x, kv_cache, self._left_ctx)
        x, new_conv = self.conv(x, conv_state)
        x = x + 0.5 * self.ff2(x)
        x = self.norm(x)
        return x, new_kv, new_conv
