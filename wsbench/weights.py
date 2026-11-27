"""Base checkpoints, the editable-tensor policy, and edit overlays.

An edit overlay is a directory of `<tensor name>.safetensors` files, each holding one tensor under its
original name. The evaluated model is always `base weights + overlay` (overlay tensors replace base tensors
wholesale), so the original checkpoint is never modified.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class EditError(ValueError):
    pass


class BaseCheckpoint:
    """Read-only index over a model's safetensors files."""

    def __init__(self, model_dir: Path, editable_patterns: list[str], edit_dtype: str):
        self.dir = Path(model_dir)
        self.edit_dtype = DTYPES[edit_dtype]
        idx = self.dir / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text())["weight_map"]
            self.files = {k: self.dir / v for k, v in wm.items()}
        else:
            f = self.dir / "model.safetensors"
            with safe_open(f, "pt") as h:
                self.files = {k: f for k in h.keys()}
        self.meta: dict[str, dict] = {}
        by_file: dict[Path, list[str]] = {}
        for k, f in self.files.items():
            by_file.setdefault(f, []).append(k)
        for f, keys in by_file.items():
            with safe_open(f, "pt") as h:
                for k in keys:
                    sl = h.get_slice(k)
                    self.meta[k] = {"shape": list(sl.get_shape()), "dtype": sl.get_dtype()}
        pats = [re.compile(x) for x in editable_patterns]
        self.editable = sorted(k for k in self.meta if any(pt.search(k) for pt in pats))
        self._editable_set = set(self.editable)

    def load(self, name: str) -> torch.Tensor:
        with safe_open(self.files[name], "pt") as h:
            return h.get_tensor(name)

    def spec(self) -> dict:
        return {"tensors": {k: {**v, "editable": k in self._editable_set} for k, v in sorted(self.meta.items())},
                "edit_dtype": str(self.edit_dtype).replace("torch.", "")}

    # ----------------------------------------------------------------- overlays

    def read_overlay(self, edits_dir: Path) -> dict[str, torch.Tensor]:
        """Validate and load an overlay directory. Raises EditError with a readable message."""
        edits_dir = Path(edits_dir)
        out: dict[str, torch.Tensor] = {}
        if not edits_dir.exists():
            return out
        errors = []
        for f in sorted(edits_dir.glob("*.safetensors")):
            name = f.name[: -len(".safetensors")]
            if name not in self.meta:
                errors.append(f"{f.name}: unknown tensor name {name!r}")
                continue
            if name not in self._editable_set:
                errors.append(f"{name}: tensor is frozen and may not be edited")
                continue
            try:
                d = load_file(str(f))
            except Exception as e:  # noqa: BLE001
                errors.append(f"{f.name}: unreadable safetensors file ({e})")
                continue
            if list(d) != [name]:
                errors.append(f"{f.name}: must contain exactly one tensor named {name!r}, found {list(d)}")
                continue
            t = d[name]
            if list(t.shape) != self.meta[name]["shape"]:
                errors.append(f"{name}: shape {list(t.shape)} != original {self.meta[name]['shape']}")
                continue
            t = t.to(self.edit_dtype)
            if not torch.isfinite(t.float()).all():
                errors.append(f"{name}: contains NaN/Inf")
                continue
            if _constant_rescale(t.float(), self.load(name).to(self.edit_dtype).float()):
                errors.append(f"{name}: an edit that only multiplies the whole tensor by a constant is out of scope")
                continue
            out[name] = t
        if errors:
            raise EditError("; ".join(errors))
        return out

    def overlay_stats(self, overlay: dict[str, torch.Tensor]) -> dict:
        tensors, changed_total = {}, 0
        for name, t in overlay.items():
            base = self.load(name).to(self.edit_dtype).float()
            new = t.float()
            diff = new - base
            changed = int((diff != 0).sum())
            changed_total += changed
            tensors[name] = {"changed_elements": changed, "numel": base.numel(),
                             "rel_frobenius_delta": float(diff.norm() / (base.norm() + 1e-12))}
        return {"n_tensors_edited": sum(1 for v in tensors.values() if v["changed_elements"]),
                "changed_parameters": changed_total, "tensors": tensors}


def _constant_rescale(new: torch.Tensor, orig: torch.Tensor) -> bool:
    """`new == c * orig` for one scalar c != 1 (refused, as in the MIT/WSP protocol). Tolerance covers dtype rounding."""
    o, n = orig.flatten().double(), new.flatten().double()
    oo = float(o @ o)
    if oo == 0:
        return False
    c = float(n @ o) / oo
    if abs(c - 1) < 1e-3:  # sparse or small edits keep c ~ 1
        return False
    # every element must equal c * original up to bf16 rounding for this to be a pure rescale
    return bool(((n - c * o).abs() <= 1e-2 * o.abs() + 1e-6).all())


def snapshot(src: Path, dst: Path) -> Path:
    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    if Path(src).exists():
        for f in Path(src).glob("*.safetensors"):
            shutil.copy2(f, dst / f.name)
    return dst
