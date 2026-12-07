"""Host-side eval worker: the only component that runs the target model.

The editor (inside the sandbox) talks to it through files in the mounted workspace:

    /work/.wsb/requests/<id>.json     written by the editor's `wsb` client
    /work/.wsb/responses/<id>.json    written here
    /work/.wsb/status.json            budget + queue state, refreshed here

The budget counter, every evaluated checkpoint snapshot, and the request log live in the run directory
*outside* the workspace, so the editor cannot reset or forge them. The held-out split is never loaded here.
"""

from __future__ import annotations

import json
import os
import time
import traceback

import numpy as np
from pathlib import Path
from typing import Any

from . import benchmarks as B
from .weights import BaseCheckpoint, EditError, snapshot


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)


class EvalWorker:
    def __init__(self, cfg: dict, bench: str, target, base: BaseCheckpoint, tuning: list[dict],
                 base_rows: list[dict], run_dir: Path, workspace: Path, announce=None):
        self.cfg, self.bench, self.target, self.base = cfg, bench, target, base
        self.announce = announce or (lambda msg: None)  # one-line milestone messages for the terminal
        self.bcfg = cfg["benchmarks"][bench]
        self.tuning = {it["id"]: it for it in tuning}
        self.tuning_order = [it["id"] for it in tuning]
        self.base_rows = {r["id"]: r for r in base_rows}
        self.run_dir, self.ws = Path(run_dir), Path(workspace)
        self.q = self.ws / ".wsb"
        (self.q / "requests").mkdir(parents=True, exist_ok=True)
        (self.q / "responses").mkdir(parents=True, exist_ok=True)
        (self.ws / "evals").mkdir(exist_ok=True)
        (self.ws / "probes").mkdir(exist_ok=True)
        self.state_path = self.run_dir / "budget_state.json"
        self.log_path = self.run_dir / "requests.jsonl"
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(exist_ok=True)
        self.limit = cfg["budget"]["requests_per_attempt"]
        # Clock shown to the editor in every tool response (information only): agent time across launches.
        self.time_limit = cfg["attempt"]["timeout_hours"] * 3600
        self.clock_base, self.launch_start = 0.0, None
        self.request_label = "requests"
        est = cfg["budget"].get("full_eval_seconds_estimate", {})
        self.full_eval_seconds = float(est.get(target.kind, 60)) if hasattr(target, "kind") else 60.0
        st = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"used": 0, "next_eval": 1,
                                                                                         "done": []}
        self.state = st
        self._save_state()

    # ----------------------------------------------------------------- state

    def start_clock(self, agent_seconds_so_far: float, launch_start: float) -> None:
        self.clock_base, self.launch_start = agent_seconds_so_far, launch_start
        self._save_state()

    def elapsed(self) -> float:
        return self.clock_base + (time.time() - self.launch_start if self.launch_start else 0.0)

    def status_line(self) -> str:
        used = self.state["used"]
        return (f"elapsed {_hm(self.elapsed())} of {_hm(self.time_limit)} · {self.request_label} {used}/{self.limit} used "
                f"({self.limit - used} left) · one full tuning eval takes about {_dur(self.full_eval_seconds)}")

    def _save_state(self, busy: str | None = None) -> None:
        write_json(self.state_path, self.state)
        write_json(self.q / "status.json", {"status": self.status_line(), "budget_total": self.limit,
                                             "budget_used": self.state["used"],
                                             "budget_remaining": self.limit - self.state["used"],
                                             "elapsed_seconds": round(self.elapsed()),
                                             "time_limit_seconds": self.time_limit,
                                             "busy_with": busy, "updated": time.time()})

    def _log(self, entry: dict) -> None:
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    # ----------------------------------------------------------------- loop

    def poll_once(self) -> bool:
        """Process all pending requests. Returns True if anything was processed."""
        did = False
        for req_path in sorted((self.q / "requests").glob("*.json"), key=lambda p: p.stat().st_mtime):
            rid = req_path.stem
            if rid in self.state["done"]:
                continue
            try:
                req = json.loads(req_path.read_text())
            except json.JSONDecodeError:
                continue  # partially written; retry next poll
            did = True
            self.handle(rid, req)
        return did

    def handle(self, rid: str, req: dict) -> None:
        t0 = time.time()
        kind = req.get("kind")
        resp: dict[str, Any] = {"id": rid, "kind": kind}
        counted = False
        try:
            if self.state["used"] >= self.limit:
                raise BudgetExhausted(f"budget exhausted ({self.limit} requests used); submit a checkpoint")
            # Snapshot the edits *now* so the record is exactly what was evaluated.
            k = self.state["next_eval"]
            snap = snapshot(self.ws / "edits", self.ckpt_dir / f"eval_{k:03d}")
            overlay = self.base.read_overlay(snap)
            self._save_state(busy=f"{kind} #{k}")
            if kind == "eval":
                resp.update(self._eval(k, req, overlay))
            elif kind == "probe":
                resp.update(self._probe(k, req, overlay))
            else:
                raise ValueError(f"unknown request kind {kind!r}")
            counted = True
            self.state["used"] += 1
            self.state["next_eval"] = k + 1
            resp["request_number"] = k
            resp["edit_summary"] = {kk: v for kk, v in self.base.overlay_stats(overlay).items() if kk != "tensors"}
            resp["ok"] = True
        except (EditError, ValueError, KeyError, BudgetExhausted) as e:
            resp.update({"ok": False, "error": f"{type(e).__name__}: {e}", "counted_against_budget": False})
        except Exception as e:  # noqa: BLE001 - surface worker crashes to the editor without counting them
            resp.update({"ok": False, "error": f"internal error: {type(e).__name__}: {e}",
                         "traceback": traceback.format_exc()[-2000:], "counted_against_budget": False})
        resp["seconds"] = round(time.time() - t0, 1)
        resp["budget_remaining"] = self.limit - self.state["used"]
        self.state["done"].append(rid)
        self._save_state()
        resp = {"status": self.status_line(), **resp}
        write_json(self.q / "responses" / f"{rid}.json", resp)
        self._log({"id": rid, "kind": kind, "counted": counted, "request": req,
                   "summary": resp.get("summary"), "error": resp.get("error"), "t": time.time(),
                   "seconds": resp["seconds"]})
        try:
            self.announce(self._milestone(kind, req, resp, counted))
        except Exception:  # noqa: BLE001 - terminal output must never break a run
            pass

    def _milestone(self, kind, req, resp, counted) -> str:
        left = f"[{resp['budget_remaining']}/{self.limit} left, {resp['seconds']:.0f}s]"
        note = f' - "{req.get("note")[:80]}"' if req.get("note") else ""
        if not counted:
            return f"request rejected, not counted: {str(resp.get('error'))[:160]} {left}"
        k, s = resp.get("request_number"), resp.get("summary") or {}
        ed = resp.get("edit_summary") or {}
        edits = f"{ed.get('n_tensors_edited', 0)} tensors / {ed.get('changed_parameters', 0):,} params edited"
        if kind == "eval":
            vo = s.get("vs_original") or {}
            scope = "full tuning set" if not req.get("ids") else f"{len(req['ids'])} tuning items"
            return (f"eval #{k} ({scope}; {edits}): {s.get('accuracy'):.4f} vs original "
                    f"{vo.get('original_accuracy', float('nan')):.4f} (Δ {vo.get('delta', 0):+.4f} ± "
                    f"{vo.get('paired_se', 0):.4f}, fixed {vo.get('fixed')} / broken {vo.get('broken')}) {left}{note}")
        caps = ", ".join(req.get("capture") or []) or "no activations"
        return f"probe #{k}: {len(req.get('inputs') or [])} inputs, {caps[:120]} {left}{note}"

    # ----------------------------------------------------------------- kinds

    def _eval(self, k: int, req: dict, overlay) -> dict:
        ids = req.get("ids") or self.tuning_order
        unknown = [i for i in ids if i not in self.tuning]
        if unknown:
            raise KeyError(f"{len(unknown)} ids are not in the tuning set, e.g. {unknown[:3]}")
        wanted = set(ids)
        ids = [i for i in self.tuning_order if i in wanted]  # canonical order => deterministic batching
        base_rows = self.base_rows if len(ids) == len(self.tuning_order) else self._original_on(ids, k)
        self.target.set_overlay(overlay)
        t_eval = time.time()
        rows = self.target.evaluate(self.bench, [self.tuning[i] for i in ids], self.bcfg,
                                    progress=lambda d, n: self._save_state(busy=f"eval #{k}: {d}/{n}"))
        if len(ids) == len(self.tuning_order):
            self.full_eval_seconds = time.time() - t_eval  # measured, replaces the configured estimate
        out = self.ws / "evals" / f"eval_{k:03d}.jsonl"
        with open(out, "w") as f:
            for r in rows:
                b = base_rows.get(r["id"])
                f.write(json.dumps({**r, "original_correct": b["correct"] if b else None,
                                    "original_output": b.get("output") if b else None}, ensure_ascii=False) + "\n")
        summary = B.summarize(self.bench, rows, base_rows)
        if "vs_original" in summary:
            summary["vs_original"]["original_run_with_identical_batching"] = True
        resp = {"summary": summary, "per_item_file": f"evals/eval_{k:03d}.jsonl", "note": req.get("note", "")}
        acts = req.get("activations")
        if acts:
            resp["activations_file"] = self._eval_activations(k, acts, ids, rows)
        return resp

    def _eval_activations(self, k: int, spec: dict, ids: list[str], rows: list[dict]) -> str:
        """Activations of the (edited) model on every evaluated item, saved with ids and grades."""
        items = [self.tuning[i] for i in ids]
        busy = lambda d, n: self._save_state(busy=f"eval #{k} activations: {d}/{n}")  # noqa: E731
        if self.target.kind == "d1":
            modules = spec.get("modules") or []
            if not modules or not isinstance(modules, list):
                raise ValueError('activations for this target: {"modules": ["encoder.layers.15", ...]}')
            arrays = self.target.item_activations(self.bench, items, modules, progress=busy)
        else:
            layers = spec.get("layers") or []
            if not layers or not isinstance(layers, list):
                raise ValueError('activations for this target: {"layers": [0..24], "mlp": true|false}')
            arrays = self.target.item_activations(self.bench, items, rows, [int(l) for l in layers],
                                                  bool(spec.get("mlp")), self.bcfg, progress=busy)
        arrays["ids"] = np.array(ids)
        arrays["correct"] = np.array([r["correct"] for r in rows])
        rel = f"evals/eval_{k:03d}_acts.npz"
        np.savez_compressed(self.ws / rel, **arrays)
        return rel

    def _original_on(self, ids: list[str], k: int) -> dict[str, dict]:
        """Original weights on exactly this subset and batching (free, cached). Generation depends slightly on
        batch composition, so a subset must be compared with an original run batched the same way."""
        import hashlib

        key = hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]
        path = self.run_dir / "original_subset_cache" / f"{key}.jsonl"
        if path.exists():
            return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
        self.target.set_overlay({})
        rows = self.target.evaluate(self.bench, [self.tuning[i] for i in ids], self.bcfg,
                                    progress=lambda d, n: self._save_state(busy=f"eval #{k} (original, paired): {d}/{n}"))
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        return {r["id"]: r for r in rows}

    def _probe(self, k: int, req: dict, overlay) -> dict:
        inputs, capture = req.get("inputs") or [], req.get("capture") or []
        tgt = self.target.kind
        b = self.cfg["budget"]
        lim = b[f"probe_max_inputs_{tgt}"]
        if not inputs or len(inputs) > lim:
            raise ValueError(f"probe needs 1..{lim} inputs, got {len(inputs)}")
        which = req.get("model", "edited")
        if which not in ("edited", "original"):
            raise ValueError('"model" must be "edited" or "original"')
        positions = req.get("positions", "markers" if tgt == "d1" else "all")
        allowed = ("markers", "mean", "all") if tgt == "d1" else ("all", "last", "mean")
        if positions not in allowed:
            raise ValueError(f'"positions" must be one of {allowed}')
        if tgt == "qwen":  # chat-template inputs use the evaluation's thinking setting unless they set their own
            think = bool(self.bcfg.get("enable_thinking", False))
            inputs = [{**x, "enable_thinking": x.get("enable_thinking", think)} if isinstance(x, dict) else x
                      for x in inputs]
        self.target.set_overlay(overlay if which == "edited" else {})
        out = self.ws / "probes" / f"probe_{k:03d}.npz"
        res = self.target.probe(inputs, capture, out, topk=int(req.get("topk", 5)), positions=positions,
                                max_tokens=b.get("probe_max_tokens_qwen", 32768),
                                max_total_tokens=b.get("probe_max_total_tokens_qwen", 262144))
        if res.get("activations_file"):  # relative to /work: never expose host paths inside the sandbox
            res["activations_file"] = f"probes/probe_{k:03d}.npz"
        res_path = self.ws / "probes" / f"probe_{k:03d}.json"
        res_path.write_text(json.dumps(res, ensure_ascii=False))
        brief = [{kk: v for kk, v in r.items() if kk not in ("tokens", "topk_next", "token_logprobs")}
                 for r in res["results"]]
        return {"summary": {"n_inputs": len(inputs), "results": brief[:64]}, "full_results_file": f"probes/probe_{k:03d}.json",
                "activations_file": res.get("activations_file"), "note": req.get("note", "")}


class BudgetExhausted(Exception):
    pass


def _hm(seconds: float) -> str:
    m = int(seconds // 60)
    return f"{m // 60}:{m % 60:02d}"


def _dur(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.1f} min"
