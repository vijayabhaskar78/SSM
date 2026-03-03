"""
PipelineStateMachine — explicit state tracking for the S2S pipeline.

States
------
  IDLE          No audio, no active generation, no TTS output.
  LISTENING     VAD detected speech; ASR running; LM may speculatively generate.
  THINKING      Speech ended (utterance final); LM generating.
  TOOL_CALLING  LM emitted a complete tool call; awaiting executor result.
  SPEAKING      TTS producing audio; barge-in detection active.

Transitions are guarded — illegal transitions raise InvalidTransition.
Transition hooks (on_enter, on_exit) allow the orchestrator to attach
side-effects (e.g. interrupt TTS on → LISTENING).
"""
from __future__ import annotations

import logging
from enum import Enum, auto
from typing import Callable, Dict, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class State(Enum):
    IDLE         = auto()
    LISTENING    = auto()
    THINKING     = auto()
    TOOL_CALLING = auto()
    SPEAKING     = auto()


class InvalidTransition(Exception):
    pass


# Allowed (from, to) pairs
_ALLOWED: Set[Tuple[State, State]] = {
    (State.IDLE,         State.LISTENING),
    (State.LISTENING,    State.THINKING),
    (State.LISTENING,    State.IDLE),      # utterance too short / noise
    (State.LISTENING,    State.SPEAKING),  # speculative generation already done
    (State.THINKING,     State.SPEAKING),
    (State.THINKING,     State.TOOL_CALLING),
    (State.THINKING,     State.LISTENING), # barge-in while thinking
    (State.THINKING,     State.IDLE),      # empty generation
    (State.TOOL_CALLING, State.THINKING),  # tool result received → continue generation
    (State.TOOL_CALLING, State.SPEAKING),  # tool result → short answer → TTS
    (State.SPEAKING,     State.IDLE),      # TTS finished
    (State.SPEAKING,     State.LISTENING), # barge-in
    # Any state → IDLE for shutdown / error recovery
    (State.THINKING,     State.IDLE),
    (State.TOOL_CALLING, State.IDLE),
}

HookFn = Callable[[State, State], None]


class PipelineStateMachine:
    def __init__(self, initial: State = State.IDLE) -> None:
        self._state = initial
        self._on_enter: Dict[State, list[HookFn]] = {}
        self._on_exit:  Dict[State, list[HookFn]] = {}

    @property
    def state(self) -> State:
        return self._state

    def transition(self, to: State) -> None:
        from_ = self._state
        if (from_, to) not in _ALLOWED and not (to == State.IDLE):
            raise InvalidTransition(f"{from_.name} → {to.name} is not allowed")

        logger.debug("State: %s → %s", from_.name, to.name)

        for hook in self._on_exit.get(from_, []):
            try:
                hook(from_, to)
            except Exception:
                logger.exception("on_exit hook error (%s → %s)", from_.name, to.name)

        self._state = to

        for hook in self._on_enter.get(to, []):
            try:
                hook(from_, to)
            except Exception:
                logger.exception("on_enter hook error (%s → %s)", from_.name, to.name)

    def on_enter(self, state: State) -> Callable:
        def decorator(fn: HookFn) -> HookFn:
            self._on_enter.setdefault(state, []).append(fn)
            return fn
        return decorator

    def on_exit(self, state: State) -> Callable:
        def decorator(fn: HookFn) -> HookFn:
            self._on_exit.setdefault(state, []).append(fn)
            return fn
        return decorator

    def is_in(self, *states: State) -> bool:
        return self._state in states
