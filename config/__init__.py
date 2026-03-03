from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


_CONFIG_PATH = Path(__file__).parent / "model_config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else _CONFIG_PATH
    with open(p) as f:
        return yaml.safe_load(f)


def get(key: str, cfg: dict | None = None) -> Any:
    """Dot-notation getter: get('lm.model_id', cfg)."""
    if cfg is None:
        cfg = load_config()
    parts = key.split(".")
    node = cfg
    for part in parts:
        node = node[part]
    return node
