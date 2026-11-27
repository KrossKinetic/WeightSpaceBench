"""Local target-model runners.

* QwenMLX  - Qwen3.5-0.8B on Apple Silicon via MLX: greedy batched generation + teacher-forced probes.
* D1Torch  - d1-omni-600M via PyTorch on MPS (fp16, per the model card): option probabilities + probes.

Both expose:   set_overlay(overlay)   evaluate(bench, items)   probe(inputs, capture, out_path)
Module paths for activation capture use the checkpoint's own (Hugging Face) tensor-name prefixes, e.g.
`model.language_model.layers.7.mlp.down_proj` (Qwen) or `encoder.layers.3.feed_forward.w2` (d1).
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import benchmarks as B


def _overlay_key(overlay: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(overlay):
        h.update(k.encode())
        h.update(overlay[k].float().numpy().tobytes())
    return h.hexdigest()


# =========================================================================== Qwen (MLX)


class QwenMLX:
    kind = "qwen"

    def __init__(self, model_dir: Path):
        import mlx.core as mx
        import mlx_lm

        self.mx = mx
        self.model, self.tok = mlx_lm.load(str(model_dir))
        self.base: dict[str, Any] = {}
        for f in sorted(Path(model_dir).glob("*.safetensors")):
            self.base.update(mx.load(str(f)))
        self._key = _overlay_key({})
        self.set_overlay({}, force=True)

    # ----------------------------------------------------------------- weights

    def set_overlay(self, overlay: dict[str, torch.Tensor], force: bool = False) -> None:
        key = _overlay_key(overlay)
        if key == self._key and not force:
            return
        mx = self.mx
        w = dict(self.base)
        for k, t in overlay.items():
            w[k] = mx.array(t.float().numpy()).astype(self.base[k].dtype)
        w = self.model.sanitize(w)
        self.model.load_weights(list(w.items()), strict=True)
        mx.eval(self.model.parameters())
        self._key = key

    # ----------------------------------------------------------------- generation

    def _prompt_ids(self, user: str, thinking: bool) -> list[int]:
        text = self.tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                            enable_thinking=thinking, tokenize=False)
        return self.tok.encode(text, add_special_tokens=False)

    def evaluate(self, bench: str, items: list[dict], bcfg: dict, progress=None) -> list[dict]:
        import mlx_lm

        max_new, thinking, bs = bcfg["max_new_tokens"], bcfg.get("enable_thinking", False), bcfg.get("batch_size", 64)
        rows: list[dict] = []
        for start in range(0, len(items), bs):
            chunk = items[start:start + bs]
            prompts = [self._prompt_ids(B.qwen_user_message(bench, it), thinking) for it in chunk]
            r = mlx_lm.batch_generate(self.model, self.tok, prompts, max_tokens=max_new, return_token_ids=True)
            for it, text, ids in zip(chunk, r.texts, r.token_ids):
                ids = list(ids)
                eos = set(self.tok.eos_token_ids)
                truncated = len(ids) >= max_new and not (ids and ids[-1] in eos)
                answer = text.split("</think>")[-1] if thinking else text
                if thinking and "</think>" not in text:
                    answer = ""
                row = {"id": it["id"], "output": text, "output_tokens": len(ids), "truncated": truncated}
                row.update(B.score_gsm8k(it, answer) if bench == "gsm8k" else B.score_ifeval(it, answer))
                if bench == "gsm8k":
                    row["gold"] = it["gold"]
                else:
                    row["instruction_id_list"] = it["instruction_id_list"]
                rows.append(row)
            if progress:
                progress(len(rows), len(items))
        return rows

    # ----------------------------------------------------------------- probes

    def _resolve(self, path: str):
        """HF-style path -> (parent container, key, module) in the MLX module tree."""
        p = path
        if p.startswith("model.language_model."):
            p = "language_model.model." + p[len("model.language_model."):]
        elif p.startswith("layers."):
            p = "language_model.model." + p
        obj, parent, key = self.model, None, None
        for part in p.split("."):
            parent, key = obj, part
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
        return parent, key, obj

    def probe(self, inputs: list, capture: list[str], out_path: Path, topk: int = 5,
              max_tokens: int = 4096) -> dict:
        import mlx.core as mx
        import mlx.nn as nn

        store: dict[str, tuple] = {}

        def recording_class(cls, tag):
            # Swap the instance's class for a subclass whose __call__ records input/output. Unlike wrapping, this
            # keeps every attribute (e.g. DecoderLayer.is_linear) and the parameter tree untouched.
            def __call__(self, x, *a, **k):
                out = cls.__call__(self, x, *a, **k)
                store[tag] = (x, out[0] if isinstance(out, tuple) else out)
                return out
            return type(f"Recording{cls.__name__}", (cls,), {"__call__": __call__})

        patched = []
        try:
            for path in capture:
                _, _, mod = self._resolve(path)
                if not isinstance(mod, nn.Module):
                    raise ValueError(f"{path} is not a module")
                patched.append((mod, type(mod)))
                mod.__class__ = recording_class(type(mod), path)
            arrays: dict[str, np.ndarray] = {}
            results = []
            for i, inp in enumerate(inputs):
                if isinstance(inp, str):
                    ids, start = self.tok.encode(inp, add_special_tokens=False), 1
                else:
                    prompt = self._prompt_ids(inp["prompt"], inp.get("enable_thinking", False))
                    comp = self.tok.encode(inp.get("completion", ""), add_special_tokens=False)
                    ids, start = prompt + comp, max(len(prompt), 1)
                if len(ids) > max_tokens:
                    raise ValueError(f"input {i} has {len(ids)} tokens > limit {max_tokens}")
                store.clear()
                logits = self.model(mx.array([ids]))[0].astype(mx.float32)
                logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                tgt = mx.array(ids[1:])
                tok_lp = mx.take_along_axis(logp[:-1], tgt[:, None], axis=-1)[:, 0]
                top = mx.argsort(-logp, axis=-1)[:, :topk]
                top_lp = mx.take_along_axis(logp, top, axis=-1)
                mx.eval(tok_lp, top, top_lp)
                silent = [c for c in capture if c not in store]
                if silent:
                    raise ValueError(f"nothing was captured from {silent}: these modules are not called in the "
                                     f"forward pass. Capture a block (`model.language_model.layers.N`) or one of "
                                     f"its submodules (e.g. `...layers.N.mlp.down_proj`).")
                tok_lp, top, top_lp = np.array(tok_lp), np.array(top), np.array(top_lp)
                scored = list(range(start, len(ids)))
                results.append({
                    "index": i, "n_tokens": len(ids), "scored_from": start,
                    "tokens": [self.tok.decode([t]) for t in ids],
                    "token_logprobs": [None] * start + [round(float(tok_lp[j - 1]), 5) for j in scored],
                    "sum_logprob_scored": round(float(sum(tok_lp[j - 1] for j in scored)), 5),
                    "topk_next": [[[self.tok.decode([int(t)]), round(float(lp), 4)] for t, lp in zip(top[j], top_lp[j])]
                                  for j in range(len(ids))] if topk else None,
                })
                for tag, (xin, xout) in store.items():
                    arrays[f"{i}|{tag}|in"] = np.array(xin[0].astype(mx.float16))
                    arrays[f"{i}|{tag}|out"] = np.array(xout[0].astype(mx.float16))
        finally:
            for mod, cls in reversed(patched):
                mod.__class__ = cls
        if arrays:
            np.savez_compressed(out_path, **arrays)
        return {"results": results, "activations_file": str(out_path) if arrays else None,
                "activation_keys_format": "'<input index>|<module path>|in' or '...|out', arrays [tokens, dim] float16"}


# =========================================================================== d1-omni (torch, MPS)


class D1Torch:
    kind = "d1"

    def __init__(self, model_dir: Path, dtype: str = "float16"):
        from transformers import AutoModel

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        dt = {"float16": torch.float16, "float32": torch.float32}[dtype] if self.device != "cpu" else torch.float32
        self.model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, dtype=dt).to(self.device).eval()
        self.params = dict(self.model.named_parameters())
        self.dtype = dt
        self._orig: dict[str, torch.Tensor] = {}   # cpu copies of tensors currently overridden
        self._key = _overlay_key({})
        self.labels: list[str] | None = None

    def set_overlay(self, overlay: dict[str, torch.Tensor], force: bool = False) -> None:
        key = _overlay_key(overlay)
        if key == self._key and not force:
            return
        with torch.no_grad():
            for name, t in self._orig.items():
                self.params[name].copy_(t.to(self.device))
            self._orig = {}
            for name, t in overlay.items():
                prm = self.params[name]
                self._orig[name] = prm.detach().cpu().clone()
                prm.copy_(t.to(device=self.device, dtype=prm.dtype))
        self._key = key

    def evaluate(self, bench: str, items: list[dict], bcfg: dict, progress=None, chunk: int = 512) -> list[dict]:
        rows: list[dict] = []
        for s in range(0, len(items), chunk):
            part = items[s:s + chunk]
            reqs = [B.d1_request(bench, it, self.labels) for it in part]
            probs = self.model.probabilities_batch([(st, [q]) for st, q in reqs])
            for it, pr in zip(part, probs):
                row = {"id": it["id"], "gold": it["gold"]}
                row.update(B.score_d1(bench, it, pr[0], self.labels))
                rows.append(row)
            if progress:
                progress(len(rows), len(items))
        return rows

    def probe(self, inputs: list, capture: list[str], out_path: Path, **_) -> dict:
        modules = dict(self.model.named_modules())
        missing = [c for c in capture if c not in modules]
        if missing:
            raise ValueError(f"unknown module paths: {missing[:5]}")
        store: dict[str, list] = {}

        def put(tag, slot, value):
            store.setdefault(tag, [None, None])[slot] = value

        hooks = []
        n_layers = len(self.model.encoder.layers)
        for c in capture:
            m = re.fullmatch(r"encoder\.layers\.(\d+)", c)
            if m:
                # The trunk calls each block's submodules directly (never the block itself), so a hook on
                # `encoder.layers.N` would never fire. Capture the residual stream instead: "in" = residual
                # entering block N, "out" = residual leaving it (= what the next block / final norm receives).
                n = int(m.group(1))
                nxt = (modules[f"encoder.layers.{n + 1}.operator_norm"] if n + 1 < n_layers
                       else modules["encoder.embedding_norm"])
                hooks.append(modules[f"encoder.layers.{n}.operator_norm"].register_forward_pre_hook(
                    (lambda tag: lambda mod, a: put(tag, 0, a[0]))(c)))
                hooks.append(nxt.register_forward_pre_hook((lambda tag: lambda mod, a: put(tag, 1, a[0]))(c)))
            else:
                def record(mod, a, o, tag=c):  # must return None: a forward hook's return value replaces the output
                    put(tag, 0, a[0] if a else None)
                    put(tag, 1, o[0] if isinstance(o, tuple) else o)
                hooks.append(modules[c].register_forward_hook(record))
        arrays: dict[str, np.ndarray] = {}
        results = []
        try:
            for i, inp in enumerate(inputs):
                store.clear()
                q = inp["question"]
                pr = self.model.probabilities(inp.get("state", ""), [q])[0]
                results.append({"index": i, "probabilities": [round(x, 6) for x in pr]})
                silent = [c for c in capture if c not in store]
                if silent:
                    raise ValueError(f"these modules are never called directly in a forward pass, so nothing can be "
                                     f"captured from them: {silent}. Capture a submodule instead (e.g. "
                                     f"`<block>.feed_forward.w2`, `<block>.conv.out_proj`, `<block>.self_attn.out_proj`) "
                                     f"or the residual stream via `encoder.layers.N`.")
                for tag, (xin, xout) in store.items():
                    if xin is not None and torch.is_tensor(xin):
                        arrays[f"{i}|{tag}|in"] = xin[0].detach().float().cpu().numpy().astype(np.float16)
                    if torch.is_tensor(xout):
                        arrays[f"{i}|{tag}|out"] = xout[0].detach().float().cpu().numpy().astype(np.float16)
        finally:
            for h in hooks:
                h.remove()
        if arrays:
            np.savez_compressed(out_path, **arrays)
        return {"results": results, "activations_file": str(out_path) if arrays else None,
                "activation_keys_format": "'<input index>|<module path>|in' or '...|out', arrays [tokens, dim] float16",
                "note": "noul probabilities are [yes, no]; choice/score follow option order"}


def load_target(cfg: dict, target: str):
    from .config import target_dir

    t = cfg["targets"][target]
    if target == "qwen":
        return QwenMLX(target_dir(cfg, target))
    m = D1Torch(target_dir(cfg, target), t.get("torch_dtype", "float16"))
    m.labels = B.load_massive_labels(cfg)
    return m


def timed(fn, *a, **k):
    t = time.time()
    out = fn(*a, **k)
    return out, time.time() - t
