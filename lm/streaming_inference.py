"""
StreamingLMInference — token-by-token generation with KV-cache checkpointing.

Why a custom generation loop
-----------------------------
transformers `model.generate()` with TextIteratorStreamer yields decoded
text but hides `past_key_values`. We need per-step KV access for:
  1. Checkpointing: save KV snapshot every N tokens → rewind in O(1).
  2. Replanning: restore a checkpoint, append revised hypothesis tokens,
     re-run only the new suffix through the model, then continue.

KV-cache memory cost (Qwen2.5-0.5B, 24 layers, 8 KV heads, d=64, fp16)
  Per checkpoint: 24 × 2 × 1 × 8 × seq × 64 × 2 bytes
  At seq=200 tokens: ~6.1 MB / checkpoint
  8 checkpoints: ~49 MB — acceptable overhead

Cancellation
------------
A threading.Event signals the generator to stop at the next step.
The caller sets the event; the generator checks it at the top of each loop.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Generator, List, Optional, Tuple

import torch

from .model import LanguageModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal state objects
# ---------------------------------------------------------------------------

@dataclass
class _KVCheckpoint:
    n_generated: int                          # tokens generated so far when saved
    input_ids_snapshot: torch.Tensor          # full sequence up to this point [1, seq]
    past_key_values: tuple                    # deep-cloned KV-cache


@dataclass
class _GenState:
    input_ids: torch.Tensor                   # grows each step [1, seq]
    past_kv: Optional[tuple] = None
    generated_ids: List[int] = field(default_factory=list)
    checkpoints: dict[int, _KVCheckpoint] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core inference class
# ---------------------------------------------------------------------------

class StreamingLMInference:
    CHECKPOINT_INTERVAL: int = 64   # Save KV every N generated tokens
    MAX_CHECKPOINTS: int = 8        # Evict oldest beyond this

    def __init__(self, lm: LanguageModel) -> None:
        self._model = lm.model
        self._tokenizer = lm.tokenizer
        self._device = lm.device
        self._cancel = threading.Event()
        self._state: Optional[_GenState] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def stream(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> Generator[Tuple[str, int], None, None]:
        """
        Yield (decoded_token_str, token_id) until EOS or cancellation.

        KV-cache checkpointed every CHECKPOINT_INTERVAL tokens.
        Call cancel() from another thread to interrupt.
        """
        self._cancel.clear()
        state = _GenState(input_ids=input_ids.to(self._device))
        self._state = state
        yield from self._loop(state, max_new_tokens, temperature, top_p, repetition_penalty)

    def cancel(self) -> None:
        """Signal the active stream() call to stop at next token."""
        self._cancel.set()

    def rewind_and_stream(
        self,
        rewind_before_n: int,
        new_suffix_ids: torch.Tensor,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> Generator[Tuple[str, int], None, None]:
        """
        Mid-utterance replanning entry point.

        1. Cancels any active generation (caller should already have called cancel()).
        2. Finds the latest checkpoint at or before `rewind_before_n`.
        3. Runs the model over `new_suffix_ids` to update KV-cache.
        4. Resumes streaming.

        `new_suffix_ids` — tokenized updated hypothesis tail that replaces
        the speculative section that changed.
        """
        self._cancel.clear()

        state = self._state
        if state is None or not state.checkpoints:
            logger.warning("rewind_and_stream: no active state or checkpoints — cold start")
            combined = torch.cat([state.input_ids if state else new_suffix_ids, new_suffix_ids], dim=-1)
            yield from self.stream(combined, max_new_tokens, temperature, top_p, repetition_penalty)
            return

        ckpt = self._nearest_checkpoint(state.checkpoints, rewind_before_n)
        if ckpt is None:
            logger.warning("rewind_and_stream: no checkpoint ≤ %d — cold start", rewind_before_n)
            yield from self.stream(state.input_ids, max_new_tokens, temperature, top_p, repetition_penalty)
            return

        # Restore state from checkpoint
        state.past_kv = ckpt.past_key_values
        state.generated_ids = state.generated_ids[: ckpt.n_generated]
        state.input_ids = ckpt.input_ids_snapshot.clone()

        # Forward the new suffix to bring KV up to date
        suffix = new_suffix_ids.to(self._device)
        with torch.no_grad():
            out = self._model(
                input_ids=suffix,
                past_key_values=state.past_kv,
                use_cache=True,
            )
        state.past_kv = out.past_key_values
        state.input_ids = torch.cat([state.input_ids, suffix], dim=-1)

        yield from self._loop(state, max_new_tokens, temperature, top_p, repetition_penalty)

    def get_n_generated(self) -> int:
        return len(self._state.generated_ids) if self._state else 0

    # ------------------------------------------------------------------
    # Internal generation loop
    # ------------------------------------------------------------------

    def _loop(
        self,
        state: _GenState,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
    ) -> Generator[Tuple[str, int], None, None]:
        eos_id = self._tokenizer.eos_token_id

        for _ in range(max_new_tokens):
            if self._cancel.is_set():
                return

            with torch.no_grad():
                if state.past_kv is None:
                    out = self._model(input_ids=state.input_ids, use_cache=True)
                else:
                    out = self._model(
                        input_ids=state.input_ids[:, -1:],
                        past_key_values=state.past_kv,
                        use_cache=True,
                    )

            state.past_kv = out.past_key_values
            logits = out.logits[:, -1, :]  # [1, V]

            if repetition_penalty != 1.0:
                logits = self._apply_repetition_penalty(logits, state.generated_ids, repetition_penalty)

            next_id = _sample(logits, temperature, top_p)
            state.generated_ids.append(next_id)
            state.input_ids = torch.cat(
                [state.input_ids, torch.tensor([[next_id]], device=self._device)], dim=-1
            )

            n = len(state.generated_ids)
            if n % self.CHECKPOINT_INTERVAL == 0:
                self._save_checkpoint(state, n)

            token_str = self._tokenizer.decode([next_id], skip_special_tokens=False)
            yield token_str, next_id

            if next_id == eos_id:
                return

    # ------------------------------------------------------------------

    def _save_checkpoint(self, state: _GenState, n: int) -> None:
        kv_clone = tuple(
            tuple(kv.clone() for kv in layer)
            for layer in state.past_kv
        )
        state.checkpoints[n] = _KVCheckpoint(
            n_generated=n,
            input_ids_snapshot=state.input_ids.clone(),
            past_key_values=kv_clone,
        )
        if len(state.checkpoints) > self.MAX_CHECKPOINTS:
            oldest = min(state.checkpoints)
            del state.checkpoints[oldest]

    @staticmethod
    def _nearest_checkpoint(
        checkpoints: dict[int, _KVCheckpoint], before_n: int
    ) -> Optional[_KVCheckpoint]:
        valid = [n for n in checkpoints if n <= before_n]
        return checkpoints[max(valid)] if valid else None

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor, generated_ids: List[int], penalty: float
    ) -> torch.Tensor:
        if not generated_ids:
            return logits
        unique = torch.tensor(list(set(generated_ids)), device=logits.device, dtype=torch.long)
        logits[0, unique] = torch.where(
            logits[0, unique] > 0,
            logits[0, unique] / penalty,
            logits[0, unique] * penalty,
        )
        return logits


# ---------------------------------------------------------------------------
# Sampling utilities
# ---------------------------------------------------------------------------

def _sample(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    if temperature == 0.0:
        return int(logits.argmax(dim=-1).item())

    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)  # [1, V]

    # Top-p (nucleus) filtering
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cumprobs = torch.cumsum(sorted_probs, dim=-1)
    # Remove tokens that push cumulative probability above top_p
    mask = (cumprobs - sorted_probs) > top_p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)

    sample_idx = torch.multinomial(sorted_probs, num_samples=1)  # [1, 1]
    token_id = sorted_idx.gather(dim=-1, index=sample_idx)       # [1, 1]
    return int(token_id.item())
