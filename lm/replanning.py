"""
ReplanningManager — mid-utterance generation interruption and resumption.

Problem
-------
The LM begins generating a response as soon as the first partial hypothesis
arrives. If the ASR subsequently revises the hypothesis significantly (user
said "remind me at 3:30" not "remind me at 3"), the in-progress generation
is stale and must be restarted.

Strategy
---------
1. Each ASR hypothesis update is compared to the previous via word-level
   edit distance (computed in TranscriptBuffer).
2. If changed_word_count > replan_threshold, we:
     a. Call inference.cancel() — sets a threading.Event.
     b. Identify how many LM tokens were generated before the divergent
        hypothesis region began (approximated as prompt_len tokens in).
     c. Call inference.rewind_and_stream() with the updated prompt.

Threshold guidance
-------------------
  replan_threshold=4 words: tolerates minor Whisper hesitations ("uh", "um")
  while catching meaningful semantic changes.

  max_replan_token: once the LM has produced N tokens, the TTS may have
  already spoken them — replanning would create a jarring audio discontinuity.
  We freeze replanning after this point and commit to the current response.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

from .streaming_inference import StreamingLMInference
from ..asr.transcript_buffer import HypothesisUpdate, TranscriptBuffer

logger = logging.getLogger(__name__)


class ReplanningManager:
    def __init__(
        self,
        inference: StreamingLMInference,
        replan_threshold_words: int = 4,
        max_replan_token: int = 32,
        on_replan: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._inf = inference
        self._threshold = replan_threshold_words
        self._max_replan = max_replan_token
        self._on_replan = on_replan  # callback(new_hypothesis_text)

        self._last_hypothesis: str = ""
        self._prompt_length_tokens: int = 0  # set by orchestrator before each turn

    # ------------------------------------------------------------------

    def set_prompt_length(self, n_tokens: int) -> None:
        """
        Tell the manager how many tokens the prompt occupies.
        Needed to compute the rewind position relative to the checkpoint index.
        """
        self._prompt_length_tokens = n_tokens
        self._last_hypothesis = ""

    def consider(self, update: HypothesisUpdate) -> bool:
        """
        Evaluate an ASR hypothesis update. Returns True if replanning fired.

        Should be called from the pipeline event loop whenever a new
        hypothesis arrives while LM generation is in progress.
        """
        if update.is_final:
            # Final hypothesis: no more replanning for this turn
            self._last_hypothesis = update.text
            return False

        if not self._last_hypothesis:
            self._last_hypothesis = update.text
            return False

        n_generated = self._inf.get_n_generated()

        # Don't replan if TTS has already spoken these tokens
        if n_generated > self._max_replan:
            logger.debug(
                "Skipping replan: %d tokens already generated (max=%d)",
                n_generated, self._max_replan,
            )
            return False

        dist = TranscriptBuffer.word_edit_distance(self._last_hypothesis, update.text)
        if dist < self._threshold:
            self._last_hypothesis = update.text
            return False

        logger.info(
            "Replanning triggered: edit_dist=%d (threshold=%d) | '%s' → '%s'",
            dist, self._threshold, self._last_hypothesis, update.text,
        )

        self._last_hypothesis = update.text
        self._inf.cancel()

        if self._on_replan:
            self._on_replan(update.text)

        return True

    def reset(self) -> None:
        self._last_hypothesis = ""
        self._prompt_length_tokens = 0
