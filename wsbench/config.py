"""Configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a config. A config may say `extends: <other.yaml>` (relative to its own folder) and override only some
    keys; nested dictionaries are merged."""
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)
    cfg["_root"] = str(ROOT)
    return cfg


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def p(cfg: dict, key: str) -> Path:
    """Resolve a configured path (paths.<key>) against the project root."""
    return (ROOT / cfg["paths"][key]).resolve()


def cache_dir(cfg: dict) -> Path:
    """Baseline cache: paths.cache if set (e.g. a thinking-on config), else <data>/cache."""
    return p(cfg, "cache") if cfg["paths"].get("cache") else p(cfg, "data") / "cache"


def target_dir(cfg: dict, target: str) -> Path:
    return (ROOT / cfg["targets"][target]["local_dir"]).resolve()


def part1_sandbox_models(cfg: dict) -> Path:
    """Part 1's stripped, anonymized models (`<model_id>/blocks.npz`), mounted read-only into the sandbox.
    paths.sandbox_models if set (the selftest points it at a scratch folder), else models_sandbox/part1, which is
    where the Colab notebook's part1_trained_models.zip unpacks."""
    return p(cfg, "sandbox_models") if cfg["paths"].get("sandbox_models") else ROOT / "models_sandbox" / "part1"


def load_dotenv() -> None:
    """Read KEY=VALUE lines from the project's .env (git-ignored) without overriding the environment."""
    import os

    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
