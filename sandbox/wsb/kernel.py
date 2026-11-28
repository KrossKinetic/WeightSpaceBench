"""Persistent Python kernel for the `turns` scaffold (modelled on the MIT CSAIL Exp 8 harness).

Runs inside the sandbox as a long-lived process. The host driver drops code cells into
/work/.wsb/kernel/requests/<n>.py; each cell is executed in one persistent namespace (variables survive between
cells, like a notebook) and its printed output goes to /work/.wsb/kernel/responses/<n>.txt. If the last statement of a
cell is an expression, its value is shown. Time and memory limits are enforced by the host, which restarts the kernel
when a cell exceeds them (variables are then lost and the editor is told).
"""

from __future__ import annotations

import ast
import contextlib
import io
import os
import sys
import time
import traceback

import wsb

K = wsb.Q / "kernel"
REQ, RESP = K / "requests", K / "responses"


def namespace() -> dict:
    import numpy as np
    import torch

    _disable_gradients(torch)
    return {
        "__name__": "__main__", "np": np, "torch": torch, "wsb": wsb,
        "NAMES": sorted(wsb.tensors()), "load": wsb.load, "load_original": wsb.load_original,
        "save_edit": wsb.save_edit, "drop_edit": wsb.drop_edit, "edited": wsb.edited, "tok": wsb.tokenizer(),
    }


PROTECTED = ("NAMES", "load", "load_original", "save_edit", "drop_edit", "edited", "tok", "wsb")


def _disable_gradients(torch) -> None:
    """Gradients are not just switched off but unavailable: every way to compute one raises (task rule (a))."""
    torch.set_grad_enabled(False)

    def refuse(*_a, **_k):
        raise PermissionError("gradients are disabled in this kernel (rule (a): no backward passes or autograd)")

    real_set_grad = torch.set_grad_enabled

    class _SetGrad(real_set_grad):  # still usable as torch.set_grad_enabled(False) / torch.no_grad()-style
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
        setattr(torch.autograd.functional, name, refuse)
    try:
        import torch.func as tf

        for name in ("grad", "grad_and_value", "vjp", "jvp", "jacrev", "jacfwd", "hessian"):
            setattr(tf, name, refuse)
    except ImportError:
        pass
    torch.optim.Optimizer.step = refuse


def run_cell(code: str, ns: dict) -> str:
    out = _run(code, ns)
    # The predefined helpers are reserved: if a cell rebinds or deletes one, restore it and say so, so that one
    # careless assignment (e.g. `NAMES = [...]`) cannot silently break the tools for the rest of the session.
    clobbered = [k for k in PROTECTED if ns.get(k) is not _RESERVED[k]]
    for k in clobbered:
        ns[k] = _RESERVED[k]
    if clobbered:
        out += (f"\n[kernel] {', '.join(clobbered)} {'is a' if len(clobbered) == 1 else 'are'} reserved predefined "
                f"name{'' if len(clobbered) == 1 else 's'}; the original was restored. Use a different variable name.\n")
    return out


_RESERVED: dict = {}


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
        except BaseException as ex:  # noqa: BLE001 - show the editor its own traceback, without the kernel's frames
            frames = [f for f in traceback.extract_tb(ex.__traceback__) if f.filename != __file__]
            print("Traceback (most recent call last):\n" + "".join(traceback.format_list(frames))
                  + "".join(traceback.format_exception_only(type(ex), ex)), end="")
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
            time.sleep(0.2)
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
