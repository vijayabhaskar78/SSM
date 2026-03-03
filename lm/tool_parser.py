"""
ToolParser — streaming detection and extraction of Qwen2.5 tool calls.

Qwen2.5-0.5B-Instruct emits tool calls as:
  <tool_call>{"name": "fn", "arguments": {…}}</tool_call>

This parser operates on the raw token stream (strings) from the LM.
It is a deterministic state machine — no regex, no buffering beyond
what is necessary for multi-character tag detection.

States
------
  IDLE        Scanning for '<tool_call>'
  IN_CALL     Accumulating JSON body
  CLOSED      '</tool_call>' seen; result ready

Events emitted (via callbacks)
-------------------------------
  on_partial_tool_call(name, partial_args_str)
    Fired when JSON body contains a parseable "name" key — lets the
    executor warm up the tool before arguments are complete.

  on_complete_tool_call(name, arguments_dict)
    Fired when '</tool_call>' is seen and JSON is valid.

  on_text(token_str)
    Fired for non-tool-call tokens so TTS can consume them.
"""
from __future__ import annotations

import json
import logging
from enum import Enum, auto
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_OPEN_TAG  = "<tool_call>"
_CLOSE_TAG = "</tool_call>"


class _State(Enum):
    IDLE     = auto()
    IN_CALL  = auto()
    CLOSED   = auto()


class ToolParser:
    def __init__(
        self,
        on_text: Optional[Callable[[str], None]] = None,
        on_partial_tool_call: Optional[Callable[[str, str], None]] = None,
        on_complete_tool_call: Optional[Callable[[str, dict], None]] = None,
    ) -> None:
        self._on_text = on_text or (lambda _: None)
        self._on_partial = on_partial_tool_call or (lambda _n, _a: None)
        self._on_complete = on_complete_tool_call or (lambda _n, _a: None)
        self._reset()

    # ------------------------------------------------------------------
    def feed(self, token: str) -> None:
        """
        Feed one decoded token string (may be multi-character).
        All callbacks fire synchronously within this call.
        """
        self._buf += token

        if self._state is _State.IDLE:
            self._scan_for_open()
        elif self._state is _State.IN_CALL:
            self._scan_for_close()

    def reset(self) -> None:
        self._reset()

    # ------------------------------------------------------------------
    def _reset(self) -> None:
        self._state = _State.IDLE
        self._buf: str = ""          # sliding scan buffer
        self._json_buf: str = ""     # accumulated JSON body
        self._partial_name_emitted = False

    def _scan_for_open(self) -> None:
        idx = self._buf.find(_OPEN_TAG)
        if idx == -1:
            # Emit everything except a possible partial tag prefix
            safe_len = max(0, len(self._buf) - len(_OPEN_TAG))
            if safe_len > 0:
                self._on_text(self._buf[:safe_len])
                self._buf = self._buf[safe_len:]
        else:
            # Emit text before the tag
            if idx > 0:
                self._on_text(self._buf[:idx])
            self._buf = self._buf[idx + len(_OPEN_TAG):]
            self._state = _State.IN_CALL
            self._json_buf = ""
            self._partial_name_emitted = False
            # There might be more content after the open tag in the same token
            self._scan_for_close()

    def _scan_for_close(self) -> None:
        idx = self._buf.find(_CLOSE_TAG)
        if idx == -1:
            # Accumulate — but try to fire partial if name is available
            self._json_buf += self._buf
            self._buf = ""
            self._maybe_emit_partial()
        else:
            self._json_buf += self._buf[:idx]
            self._buf = self._buf[idx + len(_CLOSE_TAG):]
            self._state = _State.CLOSED
            self._finalize()
            # Process any remaining buffer as new text
            if self._buf:
                self._state = _State.IDLE
                self._scan_for_open()

    def _maybe_emit_partial(self) -> None:
        if self._partial_name_emitted:
            return
        # Try to extract just the "name" field from partial JSON
        raw = self._json_buf.strip()
        if '"name"' not in raw:
            return
        # Attempt a lenient parse by closing the JSON prematurely
        for close_attempt in ('"}', '", "arguments": {}}'):
            try:
                trial = raw + close_attempt if not raw.endswith('}') else raw
                parsed = json.loads(trial)
                name = parsed.get("name")
                if name:
                    self._partial_name_emitted = True
                    self._on_partial(name, raw)
                    return
            except json.JSONDecodeError:
                continue

    def _finalize(self) -> None:
        raw = self._json_buf.strip()
        try:
            parsed = json.loads(raw)
            name = parsed.get("name", "")
            args = parsed.get("arguments", {})
            self._on_complete(name, args)
        except json.JSONDecodeError as exc:
            logger.error("ToolParser: invalid JSON in tool call — %s\nRaw: %r", exc, raw)
        finally:
            self._json_buf = ""
            self._partial_name_emitted = False
