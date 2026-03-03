"""
CTCHead — lightweight CTC output head for encoder pretraining.

Role in the system
------------------
CTC provides a supervised signal that forces the encoder to produce
frame-level embeddings that carry phonemic / graphemic information,
without requiring any autoregressive decoder. This lets the encoder
be pretrained independently of the reasoning LM.

After pretraining, the CTC head is discarded. The frozen (or partially
frozen) encoder is then used as a feature extractor for the semantic
state aggregator.

Vocabulary (29 tokens, default)
--------------------------------
  0        : <blank>   (CTC blank — reserved, never predicted as text)
  1        : <unk>
  2        : <space>
  3 – 28   : a – z     (lowercase only for char-level CTC)

For subword CTC, increase vocab_size to match your BPE vocabulary.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CTCHead(nn.Module):
    """
    Linear projection + log-softmax over encoder output frames.

    Parameters
    ----------
    hidden_dim : encoder output dimension (e.g. 512)
    vocab_size : number of output symbols including <blank> at index 0
    """

    BLANK_IDX = 0

    def __init__(self, hidden_dim: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, encoder_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoder_out : (B, T, hidden_dim)
        Returns:
            log_probs   : (T, B, vocab_size) — shape expected by nn.CTCLoss
        """
        logits = self.proj(encoder_out)               # (B, T, V)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.permute(1, 0, 2)             # (T, B, V)

    def compute_loss(
        self,
        encoder_out: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute CTC loss.

        Args:
            encoder_out    : (B, T, D)
            targets        : (B, S) — padded label sequences (long)
            input_lengths  : (B,) — number of valid encoder frames per sample
            target_lengths : (B,) — number of valid label tokens per sample
        Returns:
            loss : scalar tensor
        """
        log_probs = self(encoder_out)  # (T, B, V)
        return F.ctc_loss(
            log_probs,
            targets,
            input_lengths,
            target_lengths,
            blank=self.BLANK_IDX,
            reduction="mean",
            zero_infinity=True,  # prevents NaN from empty or too-short sequences
        )


# ── Vocabulary helpers ────────────────────────────────────────────────────────

CHAR_VOCAB: list[str] = ["<blank>", "<unk>", "<space>"] + list("abcdefghijklmnopqrstuvwxyz")
CHAR2IDX: dict[str, int] = {c: i for i, c in enumerate(CHAR_VOCAB)}


def text_to_ids(text: str) -> list[int]:
    """Convert a lowercase ASCII transcript to a list of char indices."""
    ids = []
    for ch in text.lower():
        if ch == " ":
            ids.append(CHAR2IDX["<space>"])
        elif ch in CHAR2IDX:
            ids.append(CHAR2IDX[ch])
        else:
            ids.append(CHAR2IDX["<unk>"])
    return ids


def ids_to_text(ids: list[int]) -> str:
    """Greedy CTC decode: collapse repeats, remove blanks."""
    prev = -1
    chars = []
    for idx in ids:
        if idx == CTCHead.BLANK_IDX:
            prev = idx
            continue
        if idx != prev:
            token = CHAR_VOCAB[idx] if idx < len(CHAR_VOCAB) else "?"
            chars.append(" " if token == "<space>" else token)
        prev = idx
    return "".join(chars)


def greedy_decode(log_probs: torch.Tensor) -> list[str]:
    """
    Greedy CTC decode from log-probability output.

    Args:
        log_probs : (T, B, V)
    Returns:
        List of decoded strings, one per batch item.
    """
    best = log_probs.argmax(dim=-1)  # (T, B)
    results = []
    for b in range(best.shape[1]):
        results.append(ids_to_text(best[:, b].tolist()))
    return results
