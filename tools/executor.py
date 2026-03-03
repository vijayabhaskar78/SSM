"""
ToolExecutor — async tool dispatch with timeout and speculative warmup.

Speculative execution
---------------------
When the ToolParser fires on_partial_tool_call (name known, args not yet
complete), the executor calls warmup(name) — a hook that tools can register
to pre-fetch resources (e.g. open a DB connection, resolve a hostname).
Warmup is fire-and-forget; if the full call never arrives, warmup results
are discarded.

Timeout
-------
Each tool call gets execution_timeout_sec. On timeout, a structured error
dict is returned so the LM can tell the user the tool failed.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any, Dict, Optional

from .registry import registry

logger = logging.getLogger(__name__)

_WARMUP_REGISTRY: Dict[str, Any] = {}


def warmup_hook(name: str):
    """Decorator to register a warmup function for a tool."""
    def decorator(fn):
        _WARMUP_REGISTRY[name] = fn
        return fn
    return decorator


class ToolExecutor:
    def __init__(self, execution_timeout_sec: float = 8.0) -> None:
        self._timeout = execution_timeout_sec
        self._warmup_tasks: Dict[str, asyncio.Task] = {}

    # ------------------------------------------------------------------

    def speculative_warmup(self, tool_name: str) -> None:
        """
        Fire warmup for tool_name in the background.
        Safe to call multiple times; de-duplicates by name.
        """
        if tool_name in self._warmup_tasks:
            return
        warmup_fn = _WARMUP_REGISTRY.get(tool_name)
        if warmup_fn is None:
            return

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            return

        coro = warmup_fn() if inspect.iscoroutinefunction(warmup_fn) else asyncio.coroutine(warmup_fn)()
        task = loop.create_task(coro)
        self._warmup_tasks[tool_name] = task
        logger.debug("Speculative warmup started for %s", tool_name)

    async def execute(self, tool_name: str, arguments: dict) -> dict:
        """
        Execute a tool by name with given arguments.

        Returns a result dict:
          {"result": <value>}          on success
          {"error": <message>}         on failure or timeout
        """
        fn = registry.get(tool_name)
        if fn is None:
            logger.error("Tool not found: %s", tool_name)
            return {"error": f"Tool '{tool_name}' is not registered."}

        # Cancel warmup task if still pending (we're doing the real call now)
        task = self._warmup_tasks.pop(tool_name, None)
        if task and not task.done():
            task.cancel()

        logger.info("Executing tool %s with args: %s", tool_name, arguments)
        try:
            if inspect.iscoroutinefunction(fn):
                result = await asyncio.wait_for(fn(**arguments), timeout=self._timeout)
            else:
                loop = asyncio.get_event_loop()
                result = await asyncio.wait_for(
                    loop.run_in_executor(None, lambda: fn(**arguments)),
                    timeout=self._timeout,
                )
            return {"result": result}

        except asyncio.TimeoutError:
            logger.warning("Tool %s timed out after %.1fs", tool_name, self._timeout)
            return {"error": f"Tool '{tool_name}' timed out."}

        except Exception as exc:
            logger.exception("Tool %s raised: %s", tool_name, exc)
            return {"error": str(exc)}

    def reset(self) -> None:
        for task in self._warmup_tasks.values():
            task.cancel()
        self._warmup_tasks.clear()
