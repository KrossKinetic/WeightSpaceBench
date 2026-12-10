"""Persistent read-only Python kernel for WeightSpaceBench Part 1 (weight-space forensics).

Runs inside the sandbox (or on host in --host selftest mode) as a long-lived process.
The host driver drops code cells into <work>/.wsb/kernel/requests/<n>.py; each cell runs in one
persistent namespace with the 40 middle-block float32 numpy arrays preloaded as a read-only dict `W`.
Gradients are completely disabled and there is no tokenizer, no edit API, and no forward-pass tool.
"""

from __future__ import annotations

import ast
import contextlib
import io
import os
import sys
import time
import traceback
from pathlib import Path

WORK = Path(os.environ.get("WSB_WORK", "/work"))
MODEL = Path(os.environ.get("WSB_MODEL", "/model"))
K = WORK / ".wsb" / "kernel"
REQ, RESP = K / "requests", K / "responses"


def _disable_gradients(torch) -> None:
    """Disable every PyTorch autograd / optimizer path (rule 2: no training or gradients)."""
    torch.set_grad_enabled(False)

    def refuse(*_a, **_k):
        raise PermissionError("gradients are disabled in this kernel (rule 2: no backward passes or autograd)")

    real_set_grad = torch.set_grad_enabled

    class _SetGrad(real_set_grad):
        def __init__(self, mode):
            if mode:
                refuse()
            super().__init__(mode)

    torch.set_grad_enabled = _SetGrad
    torch.enable_grad = refuse
    torch.Tensor.backward = refuse
    torch.autograd.backward = refuse
    torch.autograd.grad = refuse
    for name in ("jacobian", "hessian", "vjp", "jvp", "vhp", "hvp"):
        if hasattr(torch.autograd.functional, name):
            setattr(torch.autograd.functional, name, refuse)
    try:
        import torch.func as tf

        for name in ("grad", "grad_and_value", "vjp", "jvp", "jacrev", "jacfwd", "hessian"):
            if hasattr(tf, name):
                setattr(tf, name, refuse)
    except ImportError:
        pass
    torch.optim.Optimizer.step = refuse


def _load_blocks(model_dir: Path) -> dict:
    import numpy as np

    npz_path = model_dir / "blocks.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Expected stripped middle-block weights at {npz_path}")
    data = np.load(npz_path, allow_pickle=False)
    weights: dict[str, np.ndarray] = {}
    for k in sorted(data.files):
        arr = np.array(data[k], dtype=np.float32, copy=True)
        arr.flags.writeable = False  # read-only so persistent cells cannot accidentally mutate weights
        weights[k] = arr
    return weights


def namespace() -> dict:
    import numpy as np
    import torch

    _disable_gradients(torch)
    W = _load_blocks(MODEL)
    return {
        "__name__": "__main__",
        "np": np,
        "torch": torch,
        "W": W,
        "WEIGHT_NAMES": sorted(W.keys()),
    }


PROTECTED = ("W", "WEIGHT_NAMES", "np", "torch")
_RESERVED: dict = {}


def run_cell(code: str, ns: dict) -> str:
    out = _run(code, ns)
    clobbered = [k for k in PROTECTED if ns.get(k) is not _RESERVED[k]]
    for k in clobbered:
        ns[k] = _RESERVED[k]
    if clobbered:
        out += (
            f"\n[kernel] {', '.join(clobbered)} {'is a' if len(clobbered) == 1 else 'are'} reserved predefined "
            f"name{'' if len(clobbered) == 1 else 's'}; the original was restored. Use a different variable name.\n"
        )
    return out


def _run(code: str, ns: dict) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            tree = ast.parse(code, "<cell>", "exec")
            last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value)
            exec(compile(tree, "<cell>", "exec"), ns)
            if last is not None:
                value = eval(compile(last, "<cell>", "eval"), ns)
                if value is not None:
                    print(repr(value))
        except SystemExit:
            print("(SystemExit ignored: the kernel keeps running)")
        except BaseException as ex:  # noqa: BLE001
            frames = [f for f in traceback.extract_tb(ex.__traceback__) if f.filename != __file__]
            print(
                "Traceback (most recent call last):\n"
                + "".join(traceback.format_list(frames))
                + "".join(traceback.format_exception_only(type(ex), ex)),
                end="",
            )
    return buf.getvalue()


def main() -> None:
    REQ.mkdir(parents=True, exist_ok=True)
    RESP.mkdir(parents=True, exist_ok=True)
    ns = namespace()
    _RESERVED.update({k: ns[k] for k in PROTECTED})
    (K / "ready").write_text(str(os.getpid()))
    while True:
        cells = sorted(REQ.glob("*.py"), key=lambda p: int(p.stem))
        if not cells:
            time.sleep(0.1)
            continue
        cell = cells[0]
        out = run_cell(cell.read_text(), ns)
        tmp = RESP / f".{cell.stem}.tmp"
        tmp.write_text(out)
        os.replace(tmp, RESP / f"{cell.stem}.txt")
        cell.unlink()
        sys.stdout.flush()


if __name__ == "__main__":
    main()
