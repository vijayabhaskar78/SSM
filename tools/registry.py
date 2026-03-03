"""
ToolRegistry — decorator-based tool registration.

Usage
-----
  from tools.registry import tool, registry

  @tool(
      description="Get the current weather for a city.",
      parameters={
          "type": "object",
          "properties": {
              "city": {"type": "string", "description": "City name"},
              "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
          },
          "required": ["city"],
      },
  )
  async def get_weather(city: str, unit: str = "celsius") -> dict:
      ...

The registry exposes:
  registry.get_tool_definitions() -> list[dict]   (for the LM system prompt)
  registry.get(name) -> callable | None
"""
from __future__ import annotations

import inspect
import logging
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class _ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, dict] = {}   # name → {fn, description, parameters}

    def register(
        self,
        fn: Callable,
        name: Optional[str] = None,
        description: str = "",
        parameters: Optional[dict] = None,
    ) -> Callable:
        tool_name = name or fn.__name__
        self._tools[tool_name] = {
            "fn": fn,
            "name": tool_name,
            "description": description or (inspect.getdoc(fn) or ""),
            "parameters": parameters or {"type": "object", "properties": {}},
        }
        logger.debug("Registered tool: %s", tool_name)
        return fn

    def get(self, name: str) -> Optional[Callable]:
        entry = self._tools.get(name)
        return entry["fn"] if entry else None

    def get_tool_definitions(self) -> List[dict]:
        """Return tool list formatted for LanguageModel.build_messages()."""
        return [
            {
                "name": v["name"],
                "description": v["description"],
                "parameters": v["parameters"],
            }
            for v in self._tools.values()
        ]

    def list_names(self) -> List[str]:
        return list(self._tools.keys())

    def __len__(self) -> int:
        return len(self._tools)


# Singleton
registry = _ToolRegistry()


def tool(
    description: str = "",
    parameters: Optional[dict] = None,
    name: Optional[str] = None,
) -> Callable:
    """Decorator to register a function as a callable tool."""
    def decorator(fn: Callable) -> Callable:
        registry.register(fn, name=name, description=description, parameters=parameters)
        return fn
    return decorator
