"""
EventBus — typed async pub/sub for inter-component communication.

Why an event bus
----------------
ASR, LM, and TTS run on different threads/coroutines with different
timings. Direct callbacks create tight coupling and risk deadlocks.
The event bus lets each component emit events without knowing who
consumes them, and lets the orchestrator subscribe exactly what it needs.

All events are dataclasses for type safety and IDE discoverability.
Delivery is via asyncio.Queue — no blocking puts from background threads
(use emit_threadsafe() from non-async contexts).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Event types
# ---------------------------------------------------------------------------

class EventType(Enum):
    # ASR
    HYPOTHESIS_UPDATE   = auto()   # partial ASR result
    UTTERANCE_FINAL     = auto()   # VAD-confirmed end of utterance
    VAD_SPEECH_START    = auto()
    VAD_SPEECH_END      = auto()

    # LM
    LM_TOKEN            = auto()   # single token yielded by LM
    LM_SENTENCE_READY   = auto()   # complete sentence ready for TTS
    LM_GENERATION_DONE  = auto()   # EOS or cancelled
    LM_REPLAN           = auto()   # replanning triggered

    # Tool
    PARTIAL_TOOL_CALL   = auto()   # name known, args accumulating
    COMPLETE_TOOL_CALL  = auto()   # ready to execute
    TOOL_RESULT         = auto()   # tool returned

    # TTS / audio
    TTS_PHRASE_START    = auto()
    TTS_PHRASE_DONE     = auto()
    AUDIO_BARGE_IN      = auto()   # user spoke while system was talking

    # System
    SHUTDOWN            = auto()


@dataclass
class Event:
    type: EventType
    payload: Any = None
    timestamp: float = field(default_factory=lambda: asyncio.get_event_loop().time()
                             if asyncio.get_event_loop().is_running() else 0.0)


# ---------------------------------------------------------------------------
# Bus implementation
# ---------------------------------------------------------------------------

class EventBus:
    def __init__(self) -> None:
        self._queues: Dict[EventType, List[asyncio.Queue]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self, event_type: EventType, queue: asyncio.Queue) -> None:
        self._queues.setdefault(event_type, []).append(queue)

    def unsubscribe(self, event_type: EventType, queue: asyncio.Queue) -> None:
        subs = self._queues.get(event_type, [])
        if queue in subs:
            subs.remove(queue)

    async def emit(self, event: Event) -> None:
        for q in self._queues.get(event.type, []):
            await q.put(event)

    def emit_threadsafe(self, event: Event) -> None:
        """
        Emit from a non-async thread (e.g. ASR worker, audio callback).
        Requires set_loop() to have been called first.
        """
        if self._loop is None:
            logger.warning("EventBus: emit_threadsafe called before loop is set")
            return
        asyncio.run_coroutine_threadsafe(self.emit(event), self._loop)

    async def emit_many(self, events: List[Event]) -> None:
        for ev in events:
            await self.emit(ev)


# ---------------------------------------------------------------------------
# Convenience helper: a subscriber that reads from its own queue
# ---------------------------------------------------------------------------

class EventSubscriber:
    def __init__(self, bus: EventBus, *event_types: EventType) -> None:
        self._bus = bus
        self._queue: asyncio.Queue = asyncio.Queue()
        for et in event_types:
            bus.subscribe(et, self._queue)

    async def get(self, timeout: Optional[float] = None) -> Optional[Event]:
        try:
            if timeout is not None:
                return await asyncio.wait_for(self._queue.get(), timeout)
            return await self._queue.get()
        except asyncio.TimeoutError:
            return None

    def get_nowait(self) -> Optional[Event]:
        try:
            return self._queue.get_nowait()
        except asyncio.QueueEmpty:
            return None
