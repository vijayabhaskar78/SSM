"""
StreamingConformerEncoder — the trainable streaming speech encoder.

Two usage modes
---------------
1. Training / offline:
       embeddings, out_lengths = encoder(log_mel, input_lengths)
   Processes full sequences. All layers see the full left context.
   Mixed-precision via torch.cuda.amp.autocast().

2. Streaming inference:
       state = encoder.init_state(batch_size, device)
       for chunk in audio_stream:
           log_mel_chunk, waveform_overlap = extractor.forward_chunk(chunk, ...)
           embeddings, state = encoder.forward_chunk(log_mel_chunk, state)
           # embeddings: (B, chunk_frames_out, hidden_dim)

Parameter count (defaults)
--------------------------
  CausalConvSubsampling  :    ~2.5 M
  SinusoidalPE           :    ~0   (buffer only)
  16 × ConformerBlock    :   ~96.0 M
  ─────────────────────────────────
  Total (no CTC head)    :   ~98.5 M

Memory (FP16, batch=1, 2048-frame context)
------------------------------------------
  Weights                :  ~197 MB
  KV cache (16 layers)   :   ~64 MB   (4 chunks × 5 frames × 16 layers × 2 × 512 × 2 B)
  Conv states (16 layers):    ~1 MB
  Activations (streaming):    ~5 MB
  ─────────────────────────────────────
  Total streaming        :  ~267 MB
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from .config import EncoderConfig
from .conformer_blocks import (
    CausalConvSubsampling,
    ConformerBlock,
    SinusoidalPE,
)

logger = logging.getLogger(__name__)


# ── Streaming State ──────────────────────────────────────────────────────────

@dataclass
class ChunkState:
    """
    All state required to continue streaming inference across chunk boundaries.

    Attributes
    ----------
    subsample_state1 : (B, C_mid, 2)  — boundary buffer before conv1 in subsampling
    subsample_state2 : (B, C_out, 2)  — boundary buffer before conv2 in subsampling
    kv_caches        : len=num_layers, each (K, V) of shape (B, H, T_cache, hd)
    conv_states      : len=num_layers, each (B, D, kernel_size-1)
    frame_offset     : total subsampled frames produced so far (for positional encoding)
    waveform_overlap : (B, overlap) — tail of last waveform chunk (for feature extractor)
    """
    subsample_state1: torch.Tensor
    subsample_state2: torch.Tensor
    kv_caches: List[Tuple[torch.Tensor, torch.Tensor]]
    conv_states: List[torch.Tensor]
    frame_offset: int = 0
    waveform_overlap: Optional[torch.Tensor] = None


# ── Main Encoder ─────────────────────────────────────────────────────────────

class StreamingConformerEncoder(nn.Module):
    """
    Conformer encoder with chunk-level streaming inference.

    The same model weights are used in both training (full-sequence) and
    inference (chunk-by-chunk) modes. No separate export step needed.
    """

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.subsampling = CausalConvSubsampling(cfg.input_dim, cfg.hidden_dim)
        self.pe = SinusoidalPE(cfg.hidden_dim)
        self.input_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            [ConformerBlock(cfg) for _ in range(cfg.num_layers)]
        )

    # ── Training / offline forward ───────────────────────────────────────────

    def forward(
        self,
        log_mel: torch.Tensor,
        input_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Full-sequence forward pass (training mode).

        Args:
            log_mel       : (B, T, n_mels) — normalised log-mel features
            input_lengths : (B,) frame counts before padding, or None
        Returns:
            embeddings    : (B, T//4, hidden_dim)
            out_lengths   : (B,) subsampled lengths, or None
        """
        # Subsampling: T → T//4
        x = self.subsampling(log_mel)                    # (B, T//4, D)
        T_sub = x.shape[1]

        # Add positional encoding
        pe = self.pe(T_sub, offset=0).to(x.device)      # (T//4, D)
        x = self.input_drop(x + pe.unsqueeze(0))

        # Pass through all Conformer blocks (no state — full left context)
        for block in self.blocks:
            x, _, _ = block(x, kv_cache=None, conv_state=None)

        out_lengths = None
        if input_lengths is not None:
            out_lengths = (input_lengths // self.cfg.subsampling_factor).long()

        return x, out_lengths

    # ── Streaming inference ──────────────────────────────────────────────────

    def init_state(self, batch_size: int, device: torch.device) -> ChunkState:
        """Create a zeroed ChunkState for a new streaming session."""
        cfg = self.cfg
        mid = cfg.hidden_dim // 2

        kv_caches = [
            (
                torch.zeros(batch_size, cfg.num_heads, 0, cfg.head_dim, device=device),
                torch.zeros(batch_size, cfg.num_heads, 0, cfg.head_dim, device=device),
            )
            for _ in range(cfg.num_layers)
        ]
        conv_states = [
            torch.zeros(batch_size, cfg.hidden_dim, cfg.conv_state_len, device=device)
            for _ in range(cfg.num_layers)
        ]

        return ChunkState(
            subsample_state1=torch.zeros(batch_size, mid, 2, device=device),
            subsample_state2=torch.zeros(batch_size, cfg.hidden_dim, 2, device=device),
            kv_caches=kv_caches,
            conv_states=conv_states,
            frame_offset=0,
            waveform_overlap=None,
        )

    @torch.inference_mode()
    def forward_chunk(
        self,
        log_mel_chunk: torch.Tensor,
        state: ChunkState,
    ) -> Tuple[torch.Tensor, ChunkState]:
        """
        Process a single log-mel chunk in streaming mode.

        Args:
            log_mel_chunk : (B, chunk_frames_in, n_mels)
            state         : ChunkState from previous call (or init_state)
        Returns:
            embeddings : (B, chunk_frames_out, hidden_dim) — 5 frames per 400ms
            new_state  : updated ChunkState for the next call
        """
        # Subsampling with boundary buffers
        x, new_ss1, new_ss2 = self.subsampling.forward_chunk(
            log_mel_chunk, state.subsample_state1, state.subsample_state2
        )  # (B, T//4, D)
        T_sub = x.shape[1]

        # Positional encoding with global offset
        pe = self.pe(T_sub, offset=state.frame_offset).to(x.device)
        x = x + pe.unsqueeze(0)

        # Pass through Conformer blocks, threading state
        new_kv_caches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        new_conv_states: List[torch.Tensor] = []

        for i, block in enumerate(self.blocks):
            x, new_kv, new_conv = block(
                x,
                kv_cache=state.kv_caches[i],
                conv_state=state.conv_states[i],
            )
            new_kv_caches.append(new_kv)
            new_conv_states.append(new_conv)

        new_state = ChunkState(
            subsample_state1=new_ss1,
            subsample_state2=new_ss2,
            kv_caches=new_kv_caches,
            conv_states=new_conv_states,
            frame_offset=state.frame_offset + T_sub,
            waveform_overlap=state.waveform_overlap,
        )
        return x, new_state

    # ── Utility ──────────────────────────────────────────────────────────────

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_count_by_module(self) -> dict[str, int]:
        return {
            "subsampling": sum(p.numel() for p in self.subsampling.parameters()),
            "conformer_blocks": sum(p.numel() for p in self.blocks.parameters()),
        }

    def enable_gradient_checkpointing(self) -> None:
        """
        Wrap each ConformerBlock with gradient checkpointing to trade
        compute for activation memory (~40% memory reduction during training).
        """
        from torch.utils.checkpoint import checkpoint

        original_forwards = {}
        for i, block in enumerate(self.blocks):
            original_forwards[i] = block.forward

            def make_ckpt_forward(orig_fwd):
                def ckpt_forward(x, kv_cache=None, conv_state=None):
                    def fn(x_):
                        out, kv, cs = orig_fwd(x_, kv_cache, conv_state)
                        return out
                    return checkpoint(fn, x, use_reentrant=False), None, None
                return ckpt_forward

            block.forward = make_ckpt_forward(original_forwards[i])

        logger.info("Gradient checkpointing enabled on %d ConformerBlocks", len(self.blocks))

    def reset_streaming_state(self, state: ChunkState) -> ChunkState:
        """Return a zeroed copy of `state` — call between sessions."""
        return self.init_state(
            batch_size=state.subsample_state1.shape[0],
            device=state.subsample_state1.device,
        )
