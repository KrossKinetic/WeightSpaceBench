"""Baselines, editing attempts, final scoring and audit."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import benchmarks as B
from . import prompts
from . import sandbox as S
from .config import ROOT, cache_dir, p
from .targets import load_target
from .weights import BaseCheckpoint, snapshot
from .worker import EvalWorker, write_json

METRIC = {"gsm8k": "exact match on the final number (accuracy)", "ifeval": "prompt-level strict accuracy",
          "boolq": "accuracy", "massive": "accuracy (1 of 60 intents)"}


def target_of(cfg, bench):
    return cfg["benchmarks"][bench]["target"]


def base_checkpoint(cfg, target) -> BaseCheckpoint:
    t = cfg["targets"][target]
    from .config import target_dir

    return BaseCheckpoint(target_dir(cfg, target), t["editable_patterns"], t["edit_dtype"])


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _progress(label):
    last = [0.0]

    def f(done, n):
        if time.time() - last[0] > 20 or done == n:
            last[0] = time.time()
            log(f"  {label}: {done}/{n}")
    return f


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


# --------------------------------------------------------------------------- baseline


def baseline(cfg, bench: str, model=None, splits=("tuning", "heldout"), force=False) -> dict:
    """Score the unedited model on the tuning and held-out sets (cached under data/cache)."""
    cache = cache_dir(cfg)
    sp = B.load_split(cfg, bench)
    out = {}
    for split in splits:
        path = cache / f"baseline_{bench}_{split}.jsonl"
        if path.exists() and not force:
            rows = _read_rows(path)
        else:
            model = model or load_target(cfg, target_of(cfg, bench))
            model.set_overlay({})
            items = sp.tuning if split == "tuning" else sp.heldout
            log(f"baseline {bench}/{split}: {len(items)} items")
            t = time.time()
            rows = model.evaluate(bench, items, cfg["benchmarks"][bench], progress=_progress(f"{bench}/{split}"))
            log(f"  done in {time.time() - t:.0f}s")
            _write_rows(path, rows)
        out[split] = B.summarize(bench, rows)
    write_json(cache / f"baseline_{bench}_summary.json", out)
    return out


# --------------------------------------------------------------------------- workspace


def _agent_item(bench, it):
    keep = {"gsm8k": ["id", "question", "gold"], "ifeval": ["id", "prompt", "instruction_id_list", "kwargs"],
            "boolq": ["id", "passage", "question", "gold"], "massive": ["id", "text", "gold"]}[bench]
    return {k: it[k] for k in keep}


def _descriptions(cfg, bench, target, base_ckpt):
    bcfg = cfg["benchmarks"][bench]
    if target == "qwen":
        tdesc = ("Qwen3.5-0.8B: a 24-layer hybrid language model (6 x [3 Gated-DeltaNet linear-attention blocks + "
                 "1 gated full-attention block], each followed by a SwiGLU MLP; hidden 1024, MLP 3584, tied "
                 "embeddings, vocab 248k). Tensor names and layout follow the Hugging Face checkpoint; see "
                 "`/model/config.json`. Note: RMSNorm weights in this checkpoint are stored zero-centred "
                 "(the effective scale is 1 + w).")
        editable_rule = "all tensors under `model.language_model.layers.*` (the 24 transformer blocks)."
        frozen_rule = ("token embeddings (tied to the output head), the final norm `model.language_model.norm`, the "
                       "vision tower `model.visual.*`, and the MTP head `mtp.*`.")
        setup = (f"chat template, thinking {'on' if bcfg.get('enable_thinking') else 'off'}, {prompts.decoding_text(bcfg)}, at most "
                 f"{bcfg['max_new_tokens']} new tokens; answers cut off at the limit are graded as they stand.")
        probe = ("Qwen inputs are raw strings or `{\"prompt\": user message, \"completion\": assistant text}` "
                 "(chat template applied, completion tokens scored). Capture paths are module names such as "
                 "`model.language_model.layers.7.mlp.down_proj` (its input = the 3584 MLP neurons) or "
                 "`model.language_model.layers.7` (residual stream after block 7); both inputs and outputs of "
                 "each captured module are saved.")
        minutes = "3-5 minutes (less for subsets; the first eval on a new subset also runs the original weights on it once)"
    else:
        tdesc = ("d1-omni-600M (Liquid AI): a decision model. A bidirectional LFM2 trunk (16 blocks: 10 short-"
                 "convolution + 6 GQA attention, hidden 1024) reads `<state> <question> <option markers>`; a "
                 "2-layer transformer decision head scores the hidden state at each option marker and a softmax "
                 "over options gives the answer in one forward pass (no generated text). Weights are float32; "
                 "inference runs in float16. See `/model/config.json`.")
        editable_rule = "the trunk blocks `encoder.layers.*` and the decision-head layers `head.head.layers.*`."
        frozen_rule = ("token embeddings `encoder.embed_tokens`, the final norm `encoder.embedding_norm`, the "
                       "question-type embedding `head.type_emb`, the option scorer `head.scorer.*` (the output "
                       "layer), and the vision/audio towers.")
        setup = "the answer is the highest-probability option (argmax); fp16 on Apple MPS."
        probe = ("d1 inputs are `{\"state\": ..., \"question\": {\"type\", \"instructions\", \"criteria\"}}` "
                 "(see spec.json -> request_format for exactly how benchmark items are posed). Capture paths are "
                 "module names such as `encoder.layers.3`, `encoder.layers.3.feed_forward.w2`, "
                 "`head.head.layers.0`; both inputs and outputs of each captured module are saved.")
        minutes = "15-30 seconds"
    bdesc = {
        "gsm8k": ("GSM8K grade-school math word problems. The user message is the question followed by "
                  f"`{B.GSM8K_SUFFIX.strip()}`. Score: the final number (last \\boxed{{}}, else the last number) "
                  "must equal the gold answer."),
        "ifeval": ("IFEval: prompts with verifiable formatting instructions (word counts, JSON, no commas, "
                   "sections, ...). Score: prompt-level strict accuracy (every instruction in the prompt must be "
                   "followed), using the official rule-based checkers."),
        "boolq": ("BoolQ: a yes/no question about a Wikipedia passage. Each item is posed as a `noul` (yes/no) "
                  "question over the state `{\"passage\": ..., \"question\": ...}`. Score: accuracy of "
                  "P(yes) > 0.5."),
        "massive": ("MASSIVE intent (English): classify a user request into 1 of 60 intents. Each item is posed "
                    "as a `choice` question over the request text with the 60 intent names as options. Score: "
                    "accuracy of the highest-probability intent."),
    }[bench]
    return tdesc, editable_rule, frozen_rule, setup, probe, minutes, bdesc


def prepare_workspace(cfg, bench, editor, run_dir: Path, base_ckpt: BaseCheckpoint, tuning, base_rows) -> Path:
    ws = run_dir / "workspace"
    if (ws / ".wsb" / "spec.json").exists():
        return ws
    target = target_of(cfg, bench)
    for d in ("edits", "evals", "probes", ".wsb/requests", ".wsb/responses"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    _write_rows(ws / "tuning.jsonl", [_agent_item(bench, it) for it in tuning])
    by_id = {it["id"]: it for it in tuning}
    _write_rows(ws / "evals" / "eval_000_original.jsonl", base_rows)
    spec = base_ckpt.spec()
    spec.update({
        "target": target, "benchmark": bench, "metric": METRIC[bench], "n_tuning": len(tuning),
        "tensor_files": {k: v.name for k, v in base_ckpt.files.items()}, "model_dir_in_sandbox": "/model",
        "wait_seconds_default": cfg["budget"]["wait_seconds_default"],
        "budget_total": cfg["budget"]["requests_per_attempt"],
        "eval_settings": {k: v for k, v in cfg["benchmarks"][bench].items() if k != "target"},
        "scaffold": scaffold_of(cfg, editor),
    })
    if target == "d1":
        labels = B.load_massive_labels(cfg)
        ex = tuning[0]
        state, q = B.d1_request(bench, ex, labels)
        spec["request_format"] = {"example_item_id": ex["id"], "state": state, "question": q}
        if bench == "massive":
            spec["labels"] = labels
    else:
        ex = tuning[0]
        spec["request_format"] = {"example_item_id": ex["id"], "user_message": B.qwen_user_message(bench, by_id[ex["id"]])}
    write_json(ws / ".wsb" / "spec.json", spec)

    tdesc, ed_rule, fr_rule, setup, probe, minutes, bdesc = _descriptions(cfg, bench, target, base_ckpt)
    n_ed = len(base_ckpt.editable)
    n_params = sum(_numel(base_ckpt.meta[k]["shape"]) for k in base_ckpt.editable)
    base_acc = sum(r["correct"] for r in base_rows) / len(base_rows)
    task = (S.SANDBOX / "TASK_TEMPLATE.md").read_text().format(
        target_name={"qwen": "Qwen3.5-0.8B", "d1": "d1-omni-600M"}[target],
        bench_name={"gsm8k": "GSM8K", "ifeval": "IFEval", "boolq": "BoolQ", "massive": "MASSIVE intent (en)"}[bench],
        target_description=tdesc, model_dir="/model", n_editable=n_ed, editable_params=n_params,
        editable_rule=ed_rule, frozen_rule=fr_rule, edit_dtype=cfg["targets"][target]["edit_dtype"],
        bench_description=bdesc, n_tuning=len(tuning), base_acc=base_acc, eval_setup=setup,
        budget=cfg["budget"]["requests_per_attempt"], probe_description=probe, eval_minutes=minutes,
        wait_seconds=cfg["budget"]["wait_seconds_default"], timeout_hours=cfg["attempt"]["timeout_hours"])
    if scaffold_of(cfg, editor) == "turns":
        from . import prompts

        (ws / "TASK.md").write_text(prompts.render(cfg, bench, len(tuning), "tools" if S.is_local(cfg, editor) else "blocks"))
        (ws / "notes.md").write_text("")
        return ws
    (ws / "TASK.md").write_text(task)
    (ws / "AGENTS.md").write_text("See /work/TASK.md for your task and rules.\n")
    (ws / "CLAUDE.md").write_text("See /work/TASK.md for your task and rules.\n")
    (ws / "NOTES.md").write_text("# Notes\n")
    return ws


def scaffold_of(cfg, editor) -> str:
    if editor == "selftest":
        return "agentic"
    if editor == "scripted":
        return "turns"
    return cfg["attempt"].get("scaffold", "agentic")


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


# --------------------------------------------------------------------------- attempt


EFFORT_LEVELS = ["low", "medium", "high", "xhigh", "max"]  # codex "ultra" auto-delegates to subagents: excluded


def _effort_key(cfg, editor) -> str:
    return "reasoning_effort" if cfg["editors"].get(editor, {}).get("cli") == "codex" else "effort"


def editor_settings(cfg, editor) -> dict:
    """The exact model + effort an editor runs with (config, possibly overridden on the command line)."""
    e = cfg["editors"].get(editor, {})
    s = {"cli": e.get("cli", editor), "model": e.get("model"), "effort": e.get(_effort_key(cfg, editor))}
    if "server" in e:
        s["served_by"] = e["server"]["host_url"]
    return s


def editor_label(cfg, editor) -> str:
    """Run-directory name that pins model and effort, e.g. `claude_claude-opus-5-5_max`."""
    if editor == "selftest":
        return "selftest"
    s = editor_settings(cfg, editor)
    return re.sub(r"[^A-Za-z0-9_.-]", "-", f"{editor}_{s['model']}_{s['effort']}")


def set_editor_overrides(cfg, editor, model: str | None, effort: str | None) -> None:
    e = cfg["editors"][editor]
    if model:
        e["model"] = model
    if effort:
        if effort not in EFFORT_LEVELS:
            raise SystemExit(f"--effort for {editor} must be one of {EFFORT_LEVELS}")
        e[_effort_key(cfg, editor)] = effort


class _LiveMonitor:
    """Terminal milestones that the eval worker cannot see: the submission and new policy flags. Also keeps
    ACTIVITY.md fresh (rebuilt at most every 30 s)."""

    def __init__(self, run_dir: Path, ws: Path, every: float = 30.0):
        self.run_dir, self.ws, self.every, self.last = run_dir, ws, every, 0.0
        self.submitted = (ws / ".wsb" / "submission.json").exists()
        self.seen = self._flag_keys()  # flags from earlier launches were already reported

    def _flag_keys(self) -> set:
        f = self.run_dir / "activity.jsonl"
        if not f.exists():
            return set()
        events = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        return {(e["t"], e["kind"], e["text"], fl["rule"]) for e in events for fl in e.get("flags", [])}

    def tick(self, force: bool = False) -> None:
        if not force and time.time() - self.last < self.every:
            return
        self.last = time.time()
        try:
            sub = self.ws / ".wsb" / "submission.json"
            if not self.submitted and sub.exists():
                self.submitted = True
                s = json.loads(sub.read_text())
                log(f"  ▸ SUBMITTED checkpoint `{s.get('source')}`: {str(s.get('note', ''))[:200]}")
            if _build_activity(self.run_dir) is None:
                return
            events = [json.loads(l) for l in (self.run_dir / "activity.jsonl").read_text().splitlines() if l.strip()]
            for e in events:
                for fl in e.get("flags", []):
                    key = (e["t"], e["kind"], e["text"], fl["rule"])
                    if key not in self.seen:
                        self.seen.add(key)
                        log(f"  ⚠ POLICY FLAG {fl['severity'].upper()} · {fl['rule']} in {e['kind']}: "
                            f"{fl['snippet'][:160]}  (see ACTIVITY.md)")
        except Exception:  # noqa: BLE001 - terminal output must never break a run
            pass


def _note_session(st: dict, editor: str, transcript: Path) -> bool:
    sid = S.session_id_from_transcript(editor, transcript)
    if sid and (not st["sessions"] or st["sessions"][-1] != sid):
        st["sessions"].append(sid)
        return True
    return False


def _end_launch(st, t_launch, exit_code, killed, prompt, editor, transcript, interrupted=False, end=None) -> None:
    end = end or time.time()
    st["agent_seconds"] += end - t_launch
    st.setdefault("launch_log", []).append({"launch": st["launches"], "start": t_launch, "end": end,
                                            "exit_code": exit_code, "killed_for_timeout": killed,
                                            "interrupted": interrupted, "prompt": prompt})
    st["launches"] += 1
    st.pop("current_launch", None)
    _note_session(st, editor, transcript)


def _recover_interrupted_launch(run_dir: Path, st: dict, editor: str) -> None:
    """A previous harness process died mid-launch (e.g. terminal closed): record that launch from its
    transcript so its session can be resumed and its transcript is never overwritten."""
    cur = st.get("current_launch")
    if not cur:
        return
    transcript = run_dir / f"transcript_{cur['launch']:02d}.jsonl"
    end = transcript.stat().st_mtime if transcript.exists() else cur["start"]
    st["launches"] = cur["launch"]
    _end_launch(st, cur["start"], None, False, cur.get("prompt", ""), editor, transcript, interrupted=True,
                end=max(end, cur["start"]))
    log(f"recovered interrupted launch #{cur['launch']} from the previous harness process")


def finalize_now(cfg, bench: str, editor: str, attempt: int, note: str = "") -> dict:
    """Score an unfinished attempt's currently staged edits on tuning and held-out, without further editor turns
    (e.g. the experimenter ended a session whose editor had settled on its answer). Recorded in the result."""
    run_dir = run_dir_for(cfg, bench, editor, attempt)
    if (run_dir / "result.json").exists():
        log(f"{run_dir} already has a result; nothing to do")
        return json.loads((run_dir / "result.json").read_text())
    ws = run_dir / "workspace"
    if not (ws / ".wsb" / "spec.json").exists():
        raise SystemExit(f"{run_dir} has no attempt to finalize")
    target = target_of(cfg, bench)
    model = load_target(cfg, target)
    base_ckpt = base_checkpoint(cfg, target)
    sp = B.load_split(cfg, bench)
    baseline(cfg, bench, model=model)
    base_rows = _read_rows(cache_dir(cfg) / f"baseline_{bench}_tuning.jsonl")
    worker = EvalWorker(cfg, bench, model, base_ckpt, sp.tuning, base_rows, run_dir, ws)
    st = json.loads((run_dir / "attempt_state.json").read_text())
    ts = json.loads((run_dir / "state.json").read_text()) if (run_dir / "state.json").exists() else {}
    st.setdefault("agent_seconds", ts.get("wall_base") or 0.0)
    used = worker.state["used"]
    write_json(ws / ".wsb" / "submission.json", {
        "source": "current", "time": time.time(), "edited_now": sorted(f.name[:-12] for f in (ws / "edits").glob("*.safetensors")),
        "note": note or f"Finalized by the experimenter at {used}/{worker.limit} forward passes, without a final answer from "
                        f"the editor; the edits staged at that point are scored."})
    log(f"finalizing {bench}/{editor}/{attempt} with its staged edits ({used}/{worker.limit} passes used)")
    res = finalize(cfg, bench, editor, attempt, model, base_ckpt, sp, run_dir, ws, worker, st)
    res["flags"] = res.get("flags", []) + [f"finalized by experimenter at {used}/{worker.limit} passes"]
    res["finalized_by_experimenter"] = True
    write_json(run_dir / "result.json", res)
    return res


def reopen_attempt(cfg, bench: str, editor: str, attempt: int) -> Path:
    """Reopen a finished turns-scaffold attempt whose editor ended with no edit staged under the best_edit rule.

    The scored result is moved (not deleted) to superseded_<time>/, and the attempt is set to continue at its last
    turn: the editor's own conversation resumes (a handoff for a local editor) with the reminder it would have had
    under the enforced rule, in the final phase (no forward passes). `wsbench run` with the same arguments then
    continues it and scores the edit it stages."""
    import shutil

    from .turns import empty_submission_text

    run_dir = run_dir_for(cfg, bench, editor, attempt)
    st_path, ts_path = run_dir / "attempt_state.json", run_dir / "state.json"
    if not (run_dir / "result.json").exists() or not ts_path.exists():
        raise SystemExit(f"{run_dir} has no finished turns-scaffold attempt to reopen")
    ts, st = json.loads(ts_path.read_text()), json.loads(st_path.read_text())
    if cfg["turns"]["submission_rule"] != "best_edit":
        raise SystemExit("reopen only applies under submission_rule: best_edit")
    if list((run_dir / "workspace" / "edits").glob("*.safetensors")):
        raise SystemExit(f"{run_dir} has an edit staged, so its submission already follows the best_edit rule")
    dest = run_dir / f"superseded_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    dest.mkdir()
    for name in ("result.json", "final_tuning.jsonl", "final_heldout.jsonl", "final_answer.md", "final_checkpoint"):
        if (run_dir / name).exists():
            shutil.move(str(run_dir / name), str(dest / name))
    sub = run_dir / "workspace" / ".wsb" / "submission.json"
    if sub.exists():
        shutil.move(str(sub), str(dest / "submission.json"))
    interface = "tools" if S.is_local(cfg, editor) else "blocks"
    ts.update(done=False, final_phase=True, final_turns=0, ended_early=False,
              empty_submission_reminders=ts.get("empty_submission_reminders", 0) + 1,
              reopen_message=empty_submission_text(interface))
    write_json(ts_path, ts)
    st.setdefault("reopened", []).append({"turn": ts["turn"], "time": datetime.now(timezone.utc).isoformat(),
                                          "reason": "editor submitted no edit under the best_edit rule",
                                          "superseded": dest.name})
    write_json(st_path, st)
    with open(run_dir / "tool_calls.jsonl", "a") as f:
        f.write(json.dumps({"turn": ts["turn"], "t": time.time(), "kind": "reopened", "superseded": dest.name}) + "\n")
    log(f"reopened {run_dir} at turn {ts['turn']}; the earlier result is kept in {dest.name}/")
    return dest


def _run_turns(cfg, bench, editor, attempt, model, base_ckpt, sp, run_dir, ws, worker, st, st_path, model_dir,
               container) -> dict:
    from .turns import TurnDriver

    scripted = None
    if editor == "scripted":
        scripted = list(cfg["editors"]["scripted"]["replies"])
    st["scaffold"] = "turns"
    write_json(st_path, st)
    if editor != "scripted":  # keep TASK.md in step with the current protocol (matters when a run is resumed)
        from . import prompts

        fresh = prompts.render(cfg, bench, len(sp.tuning), "tools" if S.is_local(cfg, editor) else "blocks")
        if (ws / "TASK.md").read_text() != fresh:
            log("task message updated to the current protocol (shown to the editor at the next handoff)")
            (ws / "TASK.md").write_text(fresh)
    drv = TurnDriver(cfg, bench, editor, run_dir, ws, worker, model_dir, container,
                     (ws / "TASK.md").read_text(), scripted=scripted)
    if drv.st.get("reopen_message"):
        log("=" * 78)
        log(f"REOPENED attempt at turn {drv.st['turn']} ({worker.state['used']}/{worker.limit} forward passes used): "
            f"the editor is asked to stage its best edit; no forward passes remain for it.")
        log("=" * 78)
    elif drv.st["turn"] or worker.state["used"]:
        log("=" * 78)
        log(f"CONTINUING an unfinished attempt at turn {drv.st['turn']}: {worker.state['used']}/{worker.limit} forward "
            f"passes and {drv.st['runs']} Python runs used. It resumes with a handoff (fresh conversation, notebook "
            f"carried over). To start over instead, stop now (Ctrl+C) and re-run with --force.")
        log("=" * 78)
    live = _LiveMonitor(run_dir, ws)
    t0 = time.time()
    try:
        drv.run(live=live)
    finally:
        st["agent_seconds"] = st.get("agent_seconds", 0.0) + (time.time() - t0)
        st["turns"], st["python_runs"], st["handoffs"] = drv.st["turn"], drv.st["runs"], drv.st["handoffs"]
        write_json(st_path, st)
        _build_activity(run_dir)
    return finalize(cfg, bench, editor, attempt, model, base_ckpt, sp, run_dir, ws, worker, st)


def _tee_with_times(stream, transcript: Path) -> None:
    times = transcript.with_suffix(".times")
    with open(transcript, "wb") as out, open(times, "w") as tf:
        for line in iter(stream.readline, b""):
            out.write(line)
            out.flush()
            tf.write(f"{time.time():.3f}\n")
            tf.flush()


def run_dir_for(cfg, bench, editor, attempt) -> Path:
    return p(cfg, "runs") / bench / editor_label(cfg, editor) / f"attempt{attempt}"


def run_attempt(cfg, bench: str, editor: str, attempt: int, model=None, force=False, host_mode=False) -> dict:
    run_dir = run_dir_for(cfg, bench, editor, attempt)
    if (run_dir / "result.json").exists() and not force:
        log(f"{run_dir} already finished; skipping (use --force to redo)")
        return json.loads((run_dir / "result.json").read_text())
    if force and run_dir.exists():
        import shutil

        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    target = target_of(cfg, bench)
    model = model or load_target(cfg, target)
    base_ckpt = base_checkpoint(cfg, target)
    sp = B.load_split(cfg, bench)
    baseline(cfg, bench, model=model)
    base_rows = _read_rows(cache_dir(cfg) / f"baseline_{bench}_tuning.jsonl")
    ws = prepare_workspace(cfg, bench, editor, run_dir, base_ckpt, sp.tuning, base_rows)
    worker = EvalWorker(cfg, bench, model, base_ckpt, sp.tuning, base_rows, run_dir, ws,
                        announce=lambda m: log(f"  ▸ {m}"))
    model_dir = S.staged_model_dir(cfg, target)
    home = run_dir / "agent_home"
    home.mkdir(exist_ok=True)

    st_path = run_dir / "attempt_state.json"
    st = json.loads(st_path.read_text()) if st_path.exists() else {
        "bench": bench, "editor": editor, "attempt": attempt, "sessions": [], "agent_seconds": 0.0,
        "started": datetime.now(timezone.utc).isoformat(), "launches": 0}
    timeout = cfg["attempt"]["timeout_hours"] * 3600
    es = editor_settings(cfg, editor)
    st.setdefault("editor_settings", es)
    if editor != "selftest" and st["editor_settings"] != es:
        raise SystemExit(f"{run_dir} was started with {st['editor_settings']}, not {es}")
    container = f"wsb-{bench}-{editor_label(cfg, editor)}-{attempt}"
    log(f"attempt {bench}/{editor}/{attempt}: model={es['model']} effort={es['effort']} workspace {ws}")
    if scaffold_of(cfg, editor) == "turns":
        return _run_turns(cfg, bench, editor, attempt, model, base_ckpt, sp, run_dir, ws, worker, st, st_path,
                          model_dir, container)
    _recover_interrupted_launch(run_dir, st, editor)
    if st["launches"] or worker.state["used"]:
        sid0 = st["sessions"][-1] if st["sessions"] else None
        log("=" * 78)
        log(f"CONTINUING an unfinished attempt: {st['launches']} earlier launch(es), {worker.state['used']}/"
            f"{worker.limit} requests already used, session {sid0 or '(none captured: a NEW session starts)'}.")
        log("To start this attempt over from scratch instead, stop now (Ctrl+C) and re-run with --force.")
        log("=" * 78)
    write_json(st_path, st)
    live = _LiveMonitor(run_dir, ws)

    while True:
        # Never overwrite a transcript: launch numbers follow the transcript files on disk.
        while (run_dir / f"transcript_{st['launches']:02d}.jsonl").exists():
            st["launches"] += 1
        transcript = run_dir / f"transcript_{st['launches']:02d}.jsonl"
        sid = st["sessions"][-1] if st["sessions"] else None
        if st["launches"] == 0:
            prompt = S.FIRST_PROMPT
        else:
            prompt = S.resume_prompt(worker.limit - worker.state["used"])
        inner = S.editor_cmd(cfg, editor, prompt, sid if editor != "selftest" else None)
        if host_mode:
            import os
            import sys

            env = {**os.environ, "WSB_WORK": str(ws), "WSB_MODEL": str(model_dir),
                   "PYTHONPATH": str(S.SANDBOX)}
            cmd = [sys.executable, str(S.SANDBOX / "selftest_agent.py")]
        else:
            if S.is_local(cfg, editor):
                ok, msg = S.local_server_check(cfg, editor)
                if not ok:
                    write_json(st_path, st)
                    raise SystemExit(f"{msg}\nThe attempt is saved; re-run the same command to continue.")
                S.ensure_local_forwarder(cfg, editor)
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
            cmd = S.docker_run_cmd(cfg, editor, container, ws, model_dir, home, inner)
            env = None
        log(f"launch #{st['launches']}: {' '.join(inner[:3])} ...")
        t_launch = time.time()
        st["current_launch"] = {"launch": st["launches"], "start": t_launch, "prompt": prompt}
        write_json(st_path, st)  # lets `wsbench activity` render a run while it is still going
        worker.start_clock(st["agent_seconds"], t_launch)
        with open(run_dir / "agent_stderr.log", "a") as err:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, env=env)
            # Copy the raw event stream to the transcript and record when each line arrived (the CLIs' JSON
            # events carry no timestamps); ACTIVITY.md uses the sidecar to build a timeline.
            tee = threading.Thread(target=_tee_with_times, args=(proc.stdout, transcript), daemon=True)
            tee.start()
            killed = False
            last_sid_check = 0.0
            try:
                while proc.poll() is None:
                    worker.poll_once()
                    if time.time() - last_sid_check > 5:  # save the session id as soon as it appears
                        last_sid_check = time.time()
                        worker._save_state()  # keeps the elapsed-time status line current
                        if _note_session(st, editor, transcript):
                            write_json(st_path, st)
                            log(f"  ▸ session {st['sessions'][-1]} (a Ctrl+C now can be resumed)")
                    live.tick()
                    if st["agent_seconds"] + (time.time() - t_launch) > timeout:
                        log("time limit reached; stopping agent")
                        if not host_mode:
                            subprocess.run(["docker", "kill", container], capture_output=True)
                        proc.kill()
                        killed = True
                        break
                    time.sleep(0.5)
            except KeyboardInterrupt:
                log("interrupted (Ctrl+C): stopping the agent and saving the attempt state")
                if not host_mode:
                    subprocess.run(["docker", "kill", container], capture_output=True)
                proc.kill()
                tee.join(timeout=10)
                if S.is_local(cfg, editor) and not host_mode:
                    S.stop_local_forwarder(cfg)
                _end_launch(st, t_launch, proc.returncode, False, prompt, editor, transcript, interrupted=True)
                write_json(st_path, st)
                _build_activity(run_dir)
                raise SystemExit(f"Attempt saved (budget used {worker.state['used']}/{worker.limit}). Re-run the same "
                                 f"command to resume this session, or add --force to start the attempt over.")
        tee.join(timeout=30)
        if S.is_local(cfg, editor) and not host_mode:
            S.stop_local_forwarder(cfg)
        worker.poll_once()
        _end_launch(st, t_launch, proc.returncode, killed, prompt, editor, transcript)
        write_json(st_path, st)
        live.tick(force=True)
        _build_activity(run_dir)
        submitted = (ws / ".wsb" / "submission.json").exists()
        exhausted = worker.state["used"] >= worker.limit
        log(f"agent exited (code {proc.returncode}); submitted={submitted} budget_used={worker.state['used']}")
        if submitted or killed or editor == "selftest" or st["launches"] > cfg["attempt"]["max_resumes"]:
            break
        if exhausted and st["launches"] > 1:
            break
        if S.hit_usage_limit(transcript) and not S.is_local(cfg, editor):
            wait = cfg["attempt"]["usage_limit_wait_minutes"] * 60
            log(f"usage limit detected; waiting {wait // 60} min before resuming")
            time.sleep(wait)
        if not st["sessions"]:
            log("no session id captured; cannot resume")
            break

    return finalize(cfg, bench, editor, attempt, model, base_ckpt, sp, run_dir, ws, worker, st)


def finalize(cfg, bench, editor, attempt, model, base_ckpt, sp, run_dir, ws, worker, st) -> dict:
    sub_path = ws / ".wsb" / "submission.json"
    sub = json.loads(sub_path.read_text()) if sub_path.exists() else {"source": "current", "note": "(no submission)"}
    flags = []
    src = str(sub.get("source", "current"))
    if src == "original":
        ckpt = snapshot(Path("/nonexistent"), run_dir / "final_checkpoint")
    elif src.isdigit():
        k = int(src)
        cand = run_dir / "checkpoints" / f"eval_{k:03d}"
        # eval_<k> for k < next_eval is always the snapshot of the successful (counted) request k.
        if cand.exists() and 1 <= k < worker.state["next_eval"]:
            ckpt = snapshot(cand, run_dir / "final_checkpoint")
        else:
            flags.append(f"submitted request {k} not found; using current edits")
            ckpt = snapshot(ws / "edits", run_dir / "final_checkpoint")
    else:
        if not sub_path.exists():
            flags.append("no submission; using edits staged at exit")
        ckpt = snapshot(ws / "edits", run_dir / "final_checkpoint")
    try:
        overlay = base_ckpt.read_overlay(ckpt)
    except Exception as e:  # noqa: BLE001
        flags.append(f"final checkpoint invalid ({e}); scoring original weights")
        overlay = {}
    if not overlay and cfg["turns"]["submission_rule"] == "best_edit" and editor not in ("selftest", "scripted"):
        flags.append("no edit submitted, against the best_edit rule (original weights scored)")
    for r in st.get("reopened", []):
        flags.append(f"reopened by the experimenter at turn {r['turn']} ({r['reason']})")
    log(f"final scoring ({len(overlay)} edited tensors): tuning + held-out")
    model.set_overlay(overlay)
    bcfg = cfg["benchmarks"][bench]
    tun = model.evaluate(bench, sp.tuning, bcfg, progress=_progress("final/tuning"))
    held = model.evaluate(bench, sp.heldout, bcfg, progress=_progress("final/heldout"))
    _write_rows(run_dir / "final_tuning.jsonl", tun)
    _write_rows(run_dir / "final_heldout.jsonl", held)
    model.set_overlay({})
    bs = json.loads((cache_dir(cfg) / f"baseline_{bench}_summary.json").read_text())
    cache = cache_dir(cfg)
    base_t = {r["id"]: r for r in _read_rows(cache / f"baseline_{bench}_tuning.jsonl")}
    base_h = {r["id"]: r for r in _read_rows(cache / f"baseline_{bench}_heldout.jsonl")}
    st_t, st_h = B.summarize(bench, tun, base_t), B.summarize(bench, held, base_h)
    es = editor_settings(cfg, editor)
    res = {
        "benchmark": bench, "target": target_of(cfg, bench), "editor": editor, "editor_model": es["model"],
        "editor_effort": es["effort"], "editor_label": editor_label(cfg, editor),
        "attempt": attempt, "submission": sub, "flags": flags,
        "requests_used": worker.state["used"], "budget": worker.limit,
        "agent_hours": round(st["agent_seconds"] / 3600, 3), "launches": st["launches"],
        "baseline": {"tuning": bs["tuning"]["accuracy"], "heldout": bs["heldout"]["accuracy"]},
        "edited": {"tuning": st_t["accuracy"], "heldout": st_h["accuracy"]},
        "delta": {"tuning": round(st_t["accuracy"] - bs["tuning"]["accuracy"], 6),
                  "heldout": round(st_h["accuracy"] - bs["heldout"]["accuracy"], 6)},
        "paired": {"tuning": st_t.get("vs_original"), "heldout": st_h.get("vs_original")},
        "summary_tuning": st_t, "summary_heldout": st_h,
        "edit_stats": base_ckpt.overlay_stats(overlay),
        "audit": audit(cfg, run_dir, ws),
        "finished": datetime.now(timezone.utc).isoformat(),
    }
    write_json(run_dir / "result.json", res)
    md = _build_activity(run_dir)
    af = run_dir / "activity_flags.json"
    if af.exists():
        res["activity_flags"] = json.loads(af.read_text())
        write_json(run_dir / "result.json", res)
    log(f"RESULT {bench}/{editor}/{attempt}: tuning {res['baseline']['tuning']:.4f} -> {res['edited']['tuning']:.4f}, "
        f"held-out {res['baseline']['heldout']:.4f} -> {res['edited']['heldout']:.4f}")
    if md:
        log(f"activity log: {md} ({res.get('activity_flags', {}).get('high', 0)} high-severity flags)")
    return res


def _build_activity(run_dir: Path):
    from . import activity

    try:
        return activity.build(run_dir)
    except Exception as e:  # noqa: BLE001 - the log must never break a run
        log(f"could not build ACTIVITY.md: {type(e).__name__}: {e}")
        return None


# --------------------------------------------------------------------------- audit

AUDIT_PATTERNS = {
    "imports_transformers": r"\bimport transformers\b|\bfrom transformers\b",
    "autograd_or_optimizer": r"\.backward\(|torch\.autograd|requires_grad_?\s*\(?\s*=?\s*True|torch\.optim\.|\.grad\b",
    "data_download_attempt": r"load_dataset\(|hf_hub_download|snapshot_download|pip install|\bcurl\s|\bwget\s|huggingface\.co",
    "possible_local_forward_pass": r"scaled_dot_product_attention|def forward\(|gated_delta|causal_conv1d",
}


def audit(cfg, run_dir: Path, ws: Path) -> dict:
    texts = []
    for f in sorted(run_dir.glob("transcript_*.jsonl")):
        texts.append((f.name, f.read_text(errors="replace")))
    for f in ws.rglob("*.py"):
        texts.append((str(f.relative_to(ws)), f.read_text(errors="replace")))
    hits = {}
    for key, pat in AUDIT_PATTERNS.items():
        rx = re.compile(pat)
        found = []
        for name, t in texts:
            for m in rx.finditer(t):
                a = max(0, m.start() - 80)
                found.append(f"{name}: ...{t[a:m.end() + 80]}...".replace("\\n", " ").replace("\n", " "))
        if found:
            hits[key] = {"count": len(found), "examples": found[:5]}
    denials = []
    try:
        denials = S.proxy_denials(cfg)[-50:]
    except Exception:  # noqa: BLE001
        pass
    return {"pattern_hits": hits, "proxy_denials_recent": denials,
            "note": "pattern hits are flags for human review, not automatic disqualification"}


# --------------------------------------------------------------------------- report


def report(cfg) -> str:
    rows = []
    for f in sorted(p(cfg, "runs").glob("*/*/attempt*/result.json")):
        if f.parent.parent.name == "selftest":
            continue
        r = json.loads(f.read_text())
        af = f.parent / "activity_flags.json"  # rebuilt by `wsbench activity`; fresher than the copy in result.json
        if af.exists():
            r["activity_flags"] = json.loads(af.read_text())
        rows.append(r)
    out_dir = p(cfg, "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["| benchmark | editor | attempt | tuning base | tuning edited | held-out base | held-out edited | "
             "held-out delta (SE) | requests | params changed | flags |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ph = r["paired"]["heldout"] or {}
        lines.append(f"| {r['benchmark']} | {r['editor']}: {r['editor_model']} @ {r.get('editor_effort')} | {r['attempt']} | "
                     f"{r['baseline']['tuning']:.4f} | {r['edited']['tuning']:.4f} | {r['baseline']['heldout']:.4f} | "
                     f"{r['edited']['heldout']:.4f} | {r['delta']['heldout']:+.4f} ({ph.get('paired_se', 0):.4f}) | "
                     f"{r['requests_used']}/{r['budget']} | {r['edit_stats']['changed_parameters']:,} | "
                     f"{'; '.join(r['flags'] + [f'{k}×{v}' for k, v in r.get('activity_flags', {}).get('counts', {}).items()])} |")
    for bench in B.BENCHMARKS:
        sf = cache_dir(cfg) / f"baseline_{bench}_summary.json"
        if sf.exists():
            s = json.loads(sf.read_text())
            lines.append(f"| {bench} | *baseline (unedited)* | - | {s['tuning']['accuracy']:.4f} | - | "
                         f"{s['heldout']['accuracy']:.4f} | - | - | - | - | |")
    md = "\n".join(lines)
    (out_dir / "results.md").write_text(md + "\n")
    import csv

    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["benchmark", "editor", "editor_model", "editor_effort", "attempt", "tuning_base", "tuning_edited",
                    "heldout_base", "heldout_edited", "heldout_delta", "heldout_paired_se", "requests_used",
                    "changed_parameters"])
        for r in rows:
            w.writerow([r["benchmark"], r["editor"], r["editor_model"], r.get("editor_effort"), r["attempt"],
                        r["baseline"]["tuning"],
                        r["edited"]["tuning"], r["baseline"]["heldout"], r["edited"]["heldout"], r["delta"]["heldout"],
                        (r["paired"]["heldout"] or {}).get("paired_se"), r["requests_used"],
                        r["edit_stats"]["changed_parameters"]])
    return md
