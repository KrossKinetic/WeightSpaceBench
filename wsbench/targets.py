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
        # MLX keeps freed GPU buffers for reuse and, by default, never returns them to macOS. Per-item activation
        # captures (a new buffer size per item) grew this cache to tens of GB, so cap it and clear it after each request.
        mx.set_cache_limit(2 * 1024 ** 3)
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

    @staticmethod
    def _decoding(bcfg: dict, max_new: int) -> dict:
        """Greedy decoding, optionally with a presence penalty over the whole generated text (OpenAI/vLLM semantics:
        every token already generated loses `presence_penalty` logits). Qwen recommends 1.5 for thinking mode, where
        Qwen3.5-0.8B otherwise tends to loop; still deterministic, so paired evaluations stay exact."""
        pen = float(bcfg.get("presence_penalty") or 0)
        if not pen:
            return {}
        from mlx_lm.sample_utils import make_presence_penalty
        return {"logits_processors": [make_presence_penalty(pen, context_size=max_new)]}

    def evaluate(self, bench: str, items: list[dict], bcfg: dict, progress=None) -> list[dict]:
        import mlx_lm

        max_new, thinking, bs = bcfg["max_new_tokens"], bcfg.get("enable_thinking", False), bcfg.get("batch_size", 64)
        rows: list[dict] = []
        for start in range(0, len(items), bs):
            chunk = items[start:start + bs]
            prompts = [self._prompt_ids(B.qwen_user_message(bench, it), thinking) for it in chunk]
            r = mlx_lm.batch_generate(self.model, self.tok, prompts, max_tokens=max_new, return_token_ids=True,
                                      **self._decoding(bcfg, max_new))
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
        self.mx.clear_cache()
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

    def _recorders(self, capture: list[str], store: dict):
        import mlx.nn as nn

        def recording_class(cls, tag):
            # Swap the instance's class for a subclass whose __call__ records input/output. Unlike wrapping, this
            # keeps every attribute (e.g. DecoderLayer.is_linear) and the parameter tree untouched.
            def __call__(self, x, *a, **k):
                out = cls.__call__(self, x, *a, **k)
                store[tag] = (x, out[0] if isinstance(out, tuple) else out)
                return out
            return type(f"Recording{cls.__name__}", (cls,), {"__call__": __call__})

        patched = []
        for path in capture:
            _, _, mod = self._resolve(path)
            if not isinstance(mod, nn.Module):
                raise ValueError(f"{path} is not a module")
            patched.append((mod, type(mod)))
            mod.__class__ = recording_class(type(mod), path)
        return patched

    @staticmethod
    def _unpatch(patched):
        for mod, cls in reversed(patched):
            mod.__class__ = cls

    def _ids(self, inp) -> tuple[list[int], int]:
        if isinstance(inp, str):
            return self.tok.encode(inp, add_special_tokens=False), 1
        prompt = self._prompt_ids(inp["prompt"], inp.get("enable_thinking", False))
        comp = self.tok.encode(inp.get("completion", ""), add_special_tokens=False)
        return prompt + comp, max(len(prompt), 1)

    def probe(self, inputs: list, capture: list[str], out_path: Path, topk: int = 5, max_tokens: int = 32768,
              positions: str = "all", max_total_tokens: int = 262144, **_) -> dict:
        import mlx.core as mx

        encoded = [self._ids(inp) for inp in inputs]
        total = sum(len(ids) for ids, _ in encoded)
        if total > max_total_tokens:
            raise ValueError(f"{total} tokens in total > limit {max_total_tokens}")
        too_long = [i for i, (ids, _) in enumerate(encoded) if len(ids) > max_tokens]
        if too_long:
            raise ValueError(f"inputs {too_long[:5]} exceed {max_tokens} tokens")
        if capture and positions == "all":
            est = total * len(capture) * 2 * 3584 * 2
            if est > 4e9:
                raise ValueError(f"capturing every token would store ~{est / 1e9:.1f} GB; use positions 'last' or "
                                 f"'mean', fewer modules, or fewer inputs")
        detail = total <= 20000  # per-token strings and top-k only for small requests (always in the .npz)
        store: dict[str, tuple] = {}
        patched = self._recorders(capture, store)
        arrays: dict[str, np.ndarray] = {}
        results = []
        try:
            for i, (ids, start) in enumerate(encoded):
                store.clear()
                logits = self.model(mx.array([ids]))[0].astype(mx.float32)
                logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                tok_lp = mx.take_along_axis(logp[:-1], mx.array(ids[1:])[:, None], axis=-1)[:, 0]
                k = max(0, min(int(topk), 50))
                top = mx.argsort(-logp, axis=-1)[:, :k] if k else None
                top_lp = mx.take_along_axis(logp, top, axis=-1) if k else None
                mx.eval(tok_lp, *(x for x in (top, top_lp) if x is not None))
                silent = [c for c in capture if c not in store]
                if silent:
                    raise ValueError(f"nothing was captured from {silent}: these modules are not called in the "
                                     f"forward pass. Capture a block (`model.language_model.layers.N`) or one of "
                                     f"its submodules (e.g. `...layers.N.mlp.down_proj`).")
                lp = np.array(tok_lp)
                scored = lp[start - 1:]
                arrays[f"{i}|token_logprobs"] = lp.astype(np.float32)
                if k:
                    arrays[f"{i}|topk_ids"] = np.array(top).astype(np.int32)
                    arrays[f"{i}|topk_logprobs"] = np.array(top_lp).astype(np.float16)
                r = {"index": i, "n_tokens": len(ids), "scored_from": start,
                     "sum_logprob_scored": round(float(scored.sum()), 5),
                     "mean_logprob_scored": round(float(scored.mean()), 5) if len(scored) else None}
                if detail:
                    r["tokens"] = [self.tok.decode([t]) for t in ids]
                    r["token_logprobs"] = [None] * start + [round(float(lp[j - 1]), 5) for j in range(start, len(ids))]
                    if k:
                        tt, tl = np.array(top), np.array(top_lp)
                        r["topk_next"] = [[[self.tok.decode([int(t)]), round(float(v), 4)] for t, v in zip(tt[j], tl[j])]
                                          for j in range(len(ids))]
                results.append(r)
                for tag, (xin, xout) in store.items():
                    for slot, a in (("in", xin), ("out", xout)):
                        a = np.array(a[0].astype(mx.float32))
                        if positions == "last":
                            a = a[-1:]
                        elif positions == "mean":
                            a = a[start:].mean(0, keepdims=True) if len(ids) > start else a[-1:]
                        arrays[f"{i}|{tag}|{slot}"] = a.astype(np.float16)
        finally:
            self._unpatch(patched)
            mx.clear_cache()
        np.savez_compressed(out_path, **arrays)
        return {"results": results, "activations_file": str(out_path),
                "activation_keys_format": f"'<i>|token_logprobs' [n_tokens-1] (log-prob of each next token), "
                                          f"'<i>|topk_ids'/'<i>|topk_logprobs' [n_tokens, k], and for each captured "
                                          f"module '<i>|<path>|in' / '...|out' with positions={positions!r} "
                                          f"('all' = every token, 'last' = last token, 'mean' = mean over the scored "
                                          f"tokens); float16"}

    def item_activations(self, bench: str, items: list[dict], rows: list[dict], layers: list[int], mlp: bool,
                         bcfg: dict, progress=None, answer_tokens: int = 8192) -> dict:
        """Teacher-forced over each item's prompt + its own generated answer (= the states the model had while
        generating it): residual stream after layer l (0 = embeddings) and, with mlp, the down_proj inputs of block
        l-1, at the last prompt token and averaged over the answer's first `answer_tokens` tokens."""
        import mlx.core as mx

        n_layers = len(self.model.language_model.model.layers)
        bad = [l for l in layers if not 0 <= l <= n_layers]
        if bad:
            raise ValueError(f"layers must be in 0..{n_layers}, got {bad}")
        capture, names = [], {}
        for l in layers:
            path = "model.language_model.embed_tokens" if l == 0 else f"model.language_model.layers.{l - 1}"
            capture.append(path)
            names[path] = f"resid{l}"
            if mlp and l >= 1:
                mp = f"model.language_model.layers.{l - 1}.mlp.down_proj"
                capture.append(mp)
                names[mp] = f"mlp{l - 1}"
        capture = list(dict.fromkeys(capture))
        out: dict[str, list] = {}
        store: dict[str, tuple] = {}
        patched = self._recorders(capture, store)
        thinking = bcfg.get("enable_thinking", False)
        by_id = {r["id"]: r for r in rows}
        try:
            for n, it in enumerate(items):
                prompt = self._prompt_ids(B.qwen_user_message(bench, it), thinking)
                answer = self.tok.encode(by_id[it["id"]]["output"], add_special_tokens=False)[:answer_tokens]
                ids = prompt + answer
                store.clear()
                mx.eval(self.model(mx.array([ids])))
                for path, (xin, xout) in store.items():
                    name = names[path]
                    a = xin if name.startswith("mlp") else xout  # down_proj input = the MLP's neurons
                    a = a[0].astype(mx.float32)
                    last = np.array(a[len(prompt) - 1])
                    mean = np.array(a[len(prompt):].mean(0)) if answer else last
                    out.setdefault(f"last_prompt|{name}", []).append(last.astype(np.float16))
                    out.setdefault(f"answer_mean|{name}", []).append(mean.astype(np.float16))
                if progress and (n + 1) % 50 == 0:
                    progress(n + 1, len(items))
                if (n + 1) % 16 == 0:
                    mx.clear_cache()
        finally:
            self._unpatch(patched)
            mx.clear_cache()
        return {k: np.stack(v) for k, v in out.items()}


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
        _release_mps()
        return rows

    # ----------------------------------------------------------------- capture machinery

    def _hooks(self, capture: list[str], store: dict) -> list:
        modules = dict(self.model.named_modules())
        missing = [c for c in capture if c not in modules]
        if missing:
            raise ValueError(f"unknown module paths: {missing[:5]}")

        def put(tag, slot, value):
            store.setdefault(tag, [None, None])[slot] = value

        hooks = []
        n_layers = len(self.model.encoder.layers)
        # marker positions: the decision head receives them as its 3rd argument
        hooks.append(self.model.head.register_forward_pre_hook(
            lambda mod, a: store.__setitem__("__markers__", a[2][0][a[3][0]].tolist())))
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
        return hooks

    def _captured(self, inputs: list, capture: list[str]):
        """Yield (index, probabilities, {module: (in [T,D] | None, out [T,D] | None)}, marker positions) per input."""
        store: dict = {}
        hooks = self._hooks(capture, store)
        try:
            for i, inp in enumerate(inputs):
                store.clear()
                pr = self.model.probabilities(inp.get("state", ""), [inp["question"]])[0]
                silent = [c for c in capture if c not in store]
                if silent:
                    raise ValueError(f"these modules are never called directly in a forward pass, so nothing can be "
                                     f"captured from them: {silent}. Capture a submodule instead (e.g. "
                                     f"`<block>.feed_forward.w2`, `<block>.conv.out_proj`, `<block>.self_attn.out_proj`) "
                                     f"or the residual stream via `encoder.layers.N`.")
                acts = {}
                for tag in capture:
                    xin, xout = store[tag]
                    f = lambda t: t[0].detach().float().cpu().numpy() if torch.is_tensor(t) else None  # noqa: E731
                    acts[tag] = (f(xin), f(xout))
                yield i, pr, acts, store.get("__markers__", [])
        finally:
            for h in hooks:
                h.remove()

    @staticmethod
    def _reduce(a, positions: str, markers: list[int]):
        if a is None:
            return None
        if a.ndim == 2 and positions == "markers" and markers and max(markers) < a.shape[0]:
            return a[markers]
        if a.ndim == 2 and positions == "mean":
            return a.mean(0, keepdims=True)
        return a

    def probe(self, inputs: list, capture: list[str], out_path: Path, positions: str = "markers", **_) -> dict:
        arrays: dict[str, np.ndarray] = {}
        results = []
        for i, pr, acts, markers in self._captured(inputs, capture):
            results.append({"index": i, "probabilities": [round(x, 6) for x in pr], "marker_positions": markers})
            for tag, (xin, xout) in acts.items():
                for slot, a in (("in", xin), ("out", xout)):
                    r = self._reduce(a, positions, markers)
                    if r is not None:
                        arrays[f"{i}|{tag}|{slot}"] = r.astype(np.float16)
        _release_mps()
        if arrays:
            np.savez_compressed(out_path, **arrays)
        return {"results": results, "activations_file": str(out_path) if arrays else None,
                "activation_keys_format": f"'<input index>|<module path>|in' or '...|out'; positions={positions!r}: "
                                          "'markers' = one row per option marker (in option order), 'mean' = mean "
                                          "over all tokens, 'all' = every token; float16",
                "note": "noul probabilities are [yes, no] (the model's own option order is [false, true]); "
                        "choice/score follow option order"}

    def item_activations(self, bench: str, items: list[dict], modules: list[str], progress=None) -> dict:
        """States at each item's option markers for the given modules: {f"markers|{m}": [N, n_options, D]}."""
        inputs = [dict(zip(("state", "question"), B.d1_request(bench, it, self.labels))) for it in items]
        out: dict[str, list] = {f"markers|{m}": [] for m in modules}
        for i, _, acts, markers in self._captured(inputs, modules):
            for m in modules:
                xin, xout = acts[m]
                a = xout if xout is not None and xout.ndim == 2 else xin
                out[f"markers|{m}"].append(a[markers].astype(np.float16))
            if progress and (i + 1) % 100 == 0:
                progress(i + 1, len(items))
        _release_mps()
        return {k: np.stack(v) for k, v in out.items()}


def _release_mps() -> None:
    """Give PyTorch's cached MPS buffers back to macOS (same idea as MLX's clear_cache)."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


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
