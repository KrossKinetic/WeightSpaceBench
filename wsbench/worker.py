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
                 base_rows: list[dict], run_dir: Path, workspace: Path):
        self.cfg, self.bench, self.target, self.base = cfg, bench, target, base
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
        st = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"used": 0, "next_eval": 1,
                                                                                         "done": []}
        self.state = st
        self._save_state()

    # ----------------------------------------------------------------- state

    def _save_state(self, busy: str | None = None) -> None:
        write_json(self.state_path, self.state)
        write_json(self.q / "status.json", {"budget_total": self.limit, "budget_used": self.state["used"],
                                             "budget_remaining": self.limit - self.state["used"],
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
        write_json(self.q / "responses" / f"{rid}.json", resp)
        self._log({"id": rid, "kind": kind, "counted": counted, "request": req,
                   "summary": resp.get("summary"), "error": resp.get("error"), "t": time.time(),
                   "seconds": resp["seconds"]})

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
        rows = self.target.evaluate(self.bench, [self.tuning[i] for i in ids], self.bcfg,
                                    progress=lambda d, n: self._save_state(busy=f"eval #{k}: {d}/{n}"))
        out = self.ws / "evals" / f"eval_{k:03d}.jsonl"
        with open(out, "w") as f:
            for r in rows:
                b = base_rows.get(r["id"])
                f.write(json.dumps({**r, "original_correct": b["correct"] if b else None,
                                    "original_output": b.get("output") if b else None}, ensure_ascii=False) + "\n")
        summary = B.summarize(self.bench, rows, base_rows)
        if "vs_original" in summary:
            summary["vs_original"]["original_run_with_identical_batching"] = True
        return {"summary": summary, "per_item_file": f"evals/eval_{k:03d}.jsonl", "note": req.get("note", "")}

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
        lim = self.cfg["budget"][f"probe_max_inputs_{tgt}"]
        if not inputs or len(inputs) > lim:
            raise ValueError(f"probe needs 1..{lim} inputs, got {len(inputs)}")
        self.target.set_overlay(overlay)
        out = self.ws / "probes" / f"probe_{k:03d}.npz"
        res = self.target.probe(inputs, capture, out, topk=int(req.get("topk", 5)),
                                max_tokens=self.cfg["budget"].get("probe_max_tokens_qwen", 4096))
        res_path = self.ws / "probes" / f"probe_{k:03d}.json"
        res_path.write_text(json.dumps(res, ensure_ascii=False))
        if res.get("activations_file"):
            res["activations_file"] = f"probes/probe_{k:03d}.npz"
        brief = [{kk: v for kk, v in r.items() if kk not in ("tokens", "topk_next", "token_logprobs")}
                 for r in res["results"]]
        return {"summary": {"n_inputs": len(inputs), "results": brief[:64]}, "full_results_file": f"probes/probe_{k:03d}.json",
                "activations_file": res.get("activations_file"), "note": req.get("note", "")}


class BudgetExhausted(Exception):
    pass
