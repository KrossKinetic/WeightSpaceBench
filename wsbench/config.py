"""Configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    return cfg


def p(cfg: dict, key: str) -> Path:
    """Resolve a configured path (paths.<key>) against the project root."""
    return (ROOT / cfg["paths"][key]).resolve()


def target_dir(cfg: dict, target: str) -> Path:
    return (ROOT / cfg["targets"][target]["local_dir"]).resolve()
