"""
TranscriptBuffer — manages the lifecycle of partial ASR hypotheses.

Responsibilities
----------------
1. Track rolling hypothesis text and token IDs.
2. Compute word-level edit distance between consecutive updates.
3. Emit 'committed' tokens (high-confidence prefix shared by old and new
   hypothesis) vs 'speculative' tail.
4. Signal to the pipeline whether replanning is needed.

Design note: We do NOT use sequence alignment here — that would require
re-running the encoder. Instead we use word-level LCS to identify the
stable prefix, which is fast enough on CPU at <200 word utterances.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class HypothesisUpdate:
    text: str
    token_ids: List[int]
    confidence: float          # Mean top-1 token probability from Whisper
    is_final: bool             # True when VAD fires utterance_ended
    timestamp: float = field(default_factory=time.time)

    # Diff vs previous hypothesis (populated by TranscriptBuffer)
    committed_text: str = ""   # Stable prefix shared with prior hypothesis
    changed_word_count: int = 0


class TranscriptBuffer:
    """
    Sliding-window hypothesis tracker.

    The 'committed prefix' is the longest common word prefix between
    consecutive hypotheses. Replanning is signalled when
    changed_word_count > threshold.
    """

    def __init__(self) -> None:
        self._prev_text: str = ""
        self._prev_tokens: List[int] = []
        self._final_text: str = ""

    # ------------------------------------------------------------------
    def update(self, update: HypothesisUpdate) -> HypothesisUpdate:
        """
        Annotate update in-place with committed_text and changed_word_count.
        Returns the annotated update.
        """
        if update.is_final:
            self._final_text = update.text
            update.committed_text = update.text
            update.changed_word_count = 0
            self._prev_text = update.text
            self._prev_tokens = update.token_ids
            return update

        committed, changed = self._diff_words(self._prev_text, update.text)
        update.committed_text = committed
        update.changed_word_count = changed

        self._prev_text = update.text
        self._prev_tokens = update.token_ids
        return update

    def reset(self) -> None:
        self._prev_text = ""
        self._prev_tokens = []
        self._final_text = ""

    @property
    def last_final(self) -> str:
        return self._final_text

    # ------------------------------------------------------------------
    @staticmethod
    def _diff_words(prev: str, curr: str) -> tuple[str, int]:
        """
        Return (common_prefix_text, n_changed_words).

        Uses simple prefix match; sufficient because ASR partial
        hypotheses grow left-to-right — divergence is always a suffix.
        """
        prev_words = prev.split()
        curr_words = curr.split()

        common = 0
        for a, b in zip(prev_words, curr_words):
            if a == b:
                common += 1
            else:
                break

        committed = " ".join(curr_words[:common])
        changed = max(len(prev_words), len(curr_words)) - common
        return committed, changed

    @staticmethod
    def word_edit_distance(a: str, b: str) -> int:
        """Levenshtein distance on word tokens (used by ReplanningManager)."""
        a_w, b_w = a.lower().split(), b.lower().split()
        m, n = len(a_w), len(b_w)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev_diag = dp[0]
            dp[0] = i
            for j in range(1, n + 1):
                tmp = dp[j]
                dp[j] = prev_diag if a_w[i - 1] == b_w[j - 1] else 1 + min(prev_diag, dp[j], dp[j - 1])
                prev_diag = tmp
        return dp[n]
