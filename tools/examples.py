"""
Example tool registrations.

Import this module to register these tools with the registry:
  python main.py --tools-module tools.examples

Or at the top of your own tool file:
  from tools.examples import *  # noqa
"""
from __future__ import annotations

import datetime
import json

from .registry import tool


@tool(
    description="Get the current date and time.",
    parameters={
        "type": "object",
        "properties": {
            "timezone": {
                "type": "string",
                "description": "IANA timezone string, e.g. 'America/New_York'. Defaults to local.",
            }
        },
        "required": [],
    },
)
def get_current_time(timezone: str = "local") -> dict:
    now = datetime.datetime.now()
    return {
        "datetime": now.isoformat(),
        "readable": now.strftime("%A, %B %d %Y at %I:%M %p"),
        "timezone": timezone,
    }


@tool(
    description="Set a reminder for a specified time with a message.",
    parameters={
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": "Reminder message"},
            "delay_seconds": {"type": "number", "description": "Seconds from now"},
        },
        "required": ["message", "delay_seconds"],
    },
)
def set_reminder(message: str, delay_seconds: float) -> dict:
    # In production: integrate with OS notification or task queue.
    # Here we just acknowledge.
    due_at = (datetime.datetime.now() + datetime.timedelta(seconds=delay_seconds)).isoformat()
    return {"status": "set", "message": message, "due_at": due_at}


@tool(
    description="Perform a simple arithmetic calculation.",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "A safe arithmetic expression, e.g. '3 * (4 + 2)'",
            }
        },
        "required": ["expression"],
    },
)
def calculate(expression: str) -> dict:
    # Restrict to safe arithmetic — no builtins, no attribute access
    allowed_chars = set("0123456789 +-*/().,")
    if not all(c in allowed_chars for c in expression):
        return {"error": "Expression contains disallowed characters"}
    try:
        result = eval(expression, {"__builtins__": {}}, {})  # noqa: S307
        return {"result": result, "expression": expression}
    except Exception as exc:
        return {"error": str(exc)}
