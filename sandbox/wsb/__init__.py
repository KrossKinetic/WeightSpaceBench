"""wsb - the editor's toolkit inside the WeightSpaceBench sandbox.

Python:
    import wsb
    wsb.info()                                  # target, benchmark, budget, tensor list summary
    t = wsb.load("model.language_model.layers.3.mlp.down_proj.weight")   # current value (float32 torch)
    o = wsb.load_original(name)                 # unedited value
    wsb.save_edit(name, t_new)                  # stage an edit (stored in the checkpoint dtype)
    wsb.drop_edit(name); wsb.edited()
    r = wsb.evaluate(note="...")                # score current edits on the tuning set (costs 1 request)
    r = wsb.evaluate(ids=[...])                 #   ...or on a subset of tuning ids (still costs 1)
    r = wsb.probe(inputs, capture=[...])        # teacher-forced logprobs/activations (costs 1)
    wsb.budget()
    wsb.submit("current" | "original" | <request_number>, note="why")

CLI:  wsb info | budget | edited | eval [--ids-file F] [--note N] [--no-wait] | wait <id>
      | probe <inputs.json> [--capture a,b] | submit <current|original|N> [--note N] | drop <name>
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

WORK = Path(os.environ.get("WSB_WORK", "/work"))
Q = WORK / ".wsb"
EDITS = WORK / "edits"

_spec_cache = None


def spec() -> dict:
    global _spec_cache
    if _spec_cache is None:
        _spec_cache = json.loads((Q / "spec.json").read_text())
    return _spec_cache


def _model_dir() -> Path:
    return Path(os.environ.get("WSB_MODEL", spec()["model_dir_in_sandbox"]))


# ------------------------------------------------------------------ tensors


def tensors(editable_only: bool = False) -> dict:
    t = spec()["tensors"]
    return {k: v for k, v in t.items() if v["editable"] or not editable_only}


def _file_for(name: str) -> Path:
    s = spec()
    if name not in s["tensors"]:
        raise KeyError(f"unknown tensor {name!r}")
    return _model_dir() / s["tensor_files"][name]


def load_original(name: str):
    """Original tensor as float32 torch.Tensor."""
    from safetensors import safe_open

    with safe_open(_file_for(name), "pt") as h:
        return h.get_tensor(name).float()


def load(name: str):
    """Current tensor (staged edit if any, else original) as float32 torch.Tensor."""
    f = EDITS / f"{name}.safetensors"
    if f.exists():
        from safetensors.torch import load_file

        return load_file(str(f))[name].float()
    return load_original(name)


def save_edit(name: str, tensor) -> None:
    import torch
    from safetensors.torch import save_file

    meta = spec()["tensors"].get(name)
    if meta is None:
        raise KeyError(f"unknown tensor {name!r}")
    if not meta["editable"]:
        raise PermissionError(f"{name} is frozen and may not be edited")
    t = torch.as_tensor(tensor)
    if list(t.shape) != meta["shape"]:
        raise ValueError(f"shape {list(t.shape)} != {meta['shape']}")
    if not torch.isfinite(t.float()).all():
        raise ValueError("tensor contains NaN/Inf")
    if is_constant_rescale(t.float(), load_original(name)):
        raise PermissionError(f"{name}: an edit that only multiplies the whole tensor by a constant is out of scope")
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[spec()["edit_dtype"]]
    EDITS.mkdir(exist_ok=True)
    tmp = EDITS / f".{name}.tmp"
    save_file({name: t.detach().to(dt).contiguous().cpu()}, str(tmp))
    os.replace(tmp, EDITS / f"{name}.safetensors")


def is_constant_rescale(new, orig) -> bool:
    """True if `new` is `c * orig` for one scalar c != 1 (a whole-tensor constant rescaling)."""
    o, n = orig.flatten().double(), new.flatten().double()
    oo = float(o @ o)
    if oo == 0:
        return False
    c = float(n @ o) / oo
    if abs(c - 1) < 1e-3:  # sparse or small edits keep c ~ 1
        return False
    # every element must equal c * original up to bf16 rounding for this to be a pure rescale
    return bool(((n - c * o).abs() <= 1e-2 * o.abs() + 1e-6).all())


def drop_edit(name: str) -> None:
    (EDITS / f"{name}.safetensors").unlink(missing_ok=True)


def drop_all_edits() -> None:
    for f in EDITS.glob("*.safetensors"):
        f.unlink()


def edited() -> list[str]:
    return sorted(f.name[: -len(".safetensors")] for f in EDITS.glob("*.safetensors"))


def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(_model_dir() / "tokenizer.json"))


# ------------------------------------------------------------------ requests


def budget() -> dict:
    p = Q / "status.json"
    return json.loads(p.read_text()) if p.exists() else {"error": "worker not running"}


def _submit_request(kind: str, payload: dict) -> str:
    if spec().get("scaffold") == "turns":
        raise RuntimeError("in this session the model runs only through a ```forward block (see the task message)")
    rid = f"{int(time.time() * 1000):013d}-{uuid.uuid4().hex[:8]}"
    (Q / "requests").mkdir(parents=True, exist_ok=True)
    tmp = Q / "requests" / f".{rid}.tmp"
    tmp.write_text(json.dumps({"kind": kind, **payload}))
    os.replace(tmp, Q / "requests" / f"{rid}.json")
    return rid


def wait(request_id: str, timeout: float | None = None) -> dict:
    timeout = spec()["wait_seconds_default"] if timeout is None else timeout
    resp = Q / "responses" / f"{request_id}.json"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if resp.exists():
            try:
                return json.loads(resp.read_text())
            except json.JSONDecodeError:
                pass
        time.sleep(1.0)
    return {"id": request_id, "ok": None, "pending": True, "status": budget(),
            "hint": f"still running; call wsb.wait('{request_id}') / `wsb wait {request_id}` again"}


def evaluate(ids: list[str] | None = None, note: str = "", wait_result: bool = True, timeout: float | None = None) -> dict:
    """Score the current edits on the tuning set (or a subset of tuning ids). Costs 1 request if it succeeds."""
    rid = _submit_request("eval", {"ids": ids, "note": note})
    return wait(rid, timeout) if wait_result else {"id": rid, "pending": True}


def probe(inputs: list, capture: list[str] | None = None, topk: int = 5, note: str = "", wait_result: bool = True,
          timeout: float | None = None) -> dict:
    """Teacher-forced forward pass on your own inputs. Costs 1 request if it succeeds.

    Qwen inputs: raw strings, or {"prompt": user message, "completion": assistant text} (chat template applied;
    logprobs reported for completion tokens). d1 inputs: {"state": ..., "question": {type, instructions, criteria}}.
    capture: module paths, e.g. "model.language_model.layers.7.mlp.down_proj" (its input = MLP neurons) or
    "model.language_model.layers.7" (residual stream after block 7); d1: "encoder.layers.3", "head.head.layers.0".
    """
    rid = _submit_request("probe", {"inputs": inputs, "capture": capture or [], "topk": topk, "note": note})
    return wait(rid, timeout) if wait_result else {"id": rid, "pending": True}


def submit(source="current", note: str = "") -> dict:
    """Choose the final checkpoint: "current" (staged edits now), "original" (no edits), or the
    request_number of a past eval/probe (the exact edits it was run with)."""
    if source not in ("current", "original") and not str(source).isdigit():
        raise ValueError('source must be "current", "original", or a request number')
    sub = {"source": str(source), "note": note, "time": time.time(), "edited_now": edited()}
    tmp = Q / ".submission.tmp"
    tmp.write_text(json.dumps(sub, indent=1))
    os.replace(tmp, Q / "submission.json")
    return sub


def info() -> None:
    s = spec()
    ed = [k for k, v in s["tensors"].items() if v["editable"]]
    n_ed = sum(_numel(s["tensors"][k]["shape"]) for k in ed)
    print(json.dumps({"target": s["target"], "benchmark": s["benchmark"], "metric": s["metric"],
                      "tuning_items": s["n_tuning"], "tuning_file": "tuning.jsonl",
                      "original_results_file": "evals/eval_000_original.jsonl",
                      "budget": budget(), "editable_tensors": len(ed), "editable_parameters": n_ed,
                      "frozen_tensors": len(s["tensors"]) - len(ed), "edit_dtype": s["edit_dtype"],
                      "edited_now": edited()}, indent=1))


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n
