"""Command-line interface for WeightSpaceBench Part 1 (`wsbench part1 <subcommand>`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ..config import ROOT, load_config, p
from .corpora import CORPORA


def _load_part1_cfg(config_path: str | None) -> dict:
    # Ensure Docker Desktop / OrbStack / Homebrew bin dirs are visible even from non-login shells.
    extra_bins = [
        "/Applications/Docker.app/Contents/Resources/bin",
        str(Path.home() / ".orbstack" / "bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
    ]
    cur = os.environ.get("PATH", "").split(os.pathsep)
    add = [d for d in extra_bins if d not in cur and Path(d).is_dir()]
    if add:
        os.environ["PATH"] = os.pathsep.join(cur + add)
    return load_config(config_path or (ROOT / "configs" / "part1.yaml"))


def main(argv: list[str] | None = None, config_path: str | None = None) -> None:
    ap = argparse.ArgumentParser(prog="wsbench part1")
    ap.add_argument("--config", default=config_path, help="config YAML (default: configs/part1.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    bc = sub.add_parser("build-corpora", help="download & normalize the 4 matched 28-char corpora locally")
    bc.add_argument("--corpora", nargs="*", default=list(CORPORA), choices=list(CORPORA))
    bc.add_argument("--train-chars", type=int, default=None)
    bc.add_argument("--heldout-chars", type=int, default=None)
    bc.add_argument("--workers", type=int, default=None)
    bc.add_argument("--python-source", default="hf", help="hf | local | dir:<path>")
    bc.add_argument("--force", action="store_true")

    tr = sub.add_parser("train", help="train one or more 4L x 6H x 384d character-level models")
    tr.add_argument("--corpus", nargs="*", default=list(CORPORA), choices=list(CORPORA))
    tr.add_argument("--steps", type=int, default=None)
    tr.add_argument("--batch-size", type=int, default=None)
    tr.add_argument("--eval-every", type=int, default=None)
    tr.add_argument("--device", default="auto")
    tr.add_argument("--save-intermediate", action="store_true")

    pk = sub.add_parser("package", help="measure ground truth on intact models and export anonymized blocks.npz")
    pk.add_argument("--intact-dir", default=None, help="directory with <corpus>.pt intact checkpoints")
    pk.add_argument("--device", default="auto")

    bl = sub.add_parser("baseline", help="run non-LLM QK/OV weight-statistics baselines on stripped models")
    bl.add_argument("--z-threshold", type=float, default=2.0)

    sub.add_parser("sandbox-build", help="build wsbench-sandbox-part1 image on top of wsbench-sandbox")
    sub.add_parser("evaluators", help="list configured Part 1 evaluators, backends, and official model IDs")

    pf = sub.add_parser("preflight", help="check Docker, images, CLI logins, and API keys (generates nothing)")
    pf.add_argument("--evaluator", nargs="*", default=None)

    st = sub.add_parser("selftest", help="end-to-end scripted forensics test with zero LLM usage")
    st.add_argument("--host", action="store_true", help="run kernel on host instead of Docker")
    st.add_argument("--synthetic", action="store_true", help="create tiny synthetic weights if real models are not packaged yet")

    rn = sub.add_parser("run", help="run one Part 1 forensics attempt")
    rn.add_argument("--model-id", required=True, help="anonymized model ID (e.g. model_a)")
    rn.add_argument("--evaluator", required=True)
    rn.add_argument("--attempt", type=int, default=1)
    rn.add_argument("--model", help="override evaluator model ID")
    rn.add_argument("--effort", help="override reasoning effort / thinking level")
    rn.add_argument("--force", action="store_true")
    rn.add_argument("--host", action="store_true")

    gr = sub.add_parser("grid", help="run full Part 1 grid (models x evaluators x attempts)")
    gr.add_argument("--model-id", nargs="*", default=None)
    gr.add_argument("--evaluator", nargs="*", default=["claude_opus", "claude_fable"])
    gr.add_argument("--attempts", type=int, default=None)
    gr.add_argument("--force", action="store_true")

    au = sub.add_parser("audit", help="(re)build ACTIVITY.md for Part 1 run directories")
    au.add_argument("run_dirs", nargs="*")

    sub.add_parser("report", help="score all Part 1 runs and write results_part1/results.md + CSV + audit checklist")
    sub.add_parser("figures", help="generate publication-ready figures (PNG/PDF), LaTeX/MD tables, and reasoning audit")

    a = ap.parse_args(argv)
    cfg = _load_part1_cfg(a.config)

    if a.cmd == "build-corpora":
        from .corpora import build_corpus

        cc = cfg["part1"]["corpus"]
        out_dir = p(cfg, "data") / "corpora"
        for name in a.corpora:
            build_corpus(
                name,
                out_dir,
                train_chars=a.train_chars or cc["train_chars"],
                heldout_chars=a.heldout_chars or cc["heldout_chars"],
                seed=cc["seed"],
                workers=a.workers,
                python_source=a.python_source,
                force=a.force,
            )
        return

    if a.cmd == "train":
        from .model import ModelConfig
        from .train import train_corpus

        tc = cfg["part1"]["training"]
        ac = cfg["part1"]["architecture"]
        corpora_dir = p(cfg, "data") / "corpora"
        intact_dir = p(cfg, "models") / "intact"
        mcfg = ModelConfig(**ac)
        for c in a.corpus:
            train_corpus(
                c,
                corpora_dir / f"{c}.txt",
                corpora_dir / f"{c}_heldout.txt",
                intact_dir,
                steps=a.steps or tc["steps"],
                batch_size=a.batch_size or tc["batch_size"],
                seq_len=tc["seq_len"],
                lr=tc["lr"],
                min_lr=tc["min_lr"],
                warmup_steps=tc["warmup_steps"],
                weight_decay=tc["weight_decay"],
                grad_clip=tc["grad_clip"],
                eval_every=a.eval_every if a.eval_every is not None else tc["eval_every"],
                induct_threshold=cfg["part1"]["ground_truth"]["induct_threshold"],
                seed=tc["seed"],
                device=a.device,
                cfg=mcfg,
                save_intermediate=a.save_intermediate,
            )
        return

    if a.cmd == "package":
        from .ground_truth import package_models
        from .train import select_device

        gt = cfg["part1"]["ground_truth"]
        intact_dir = Path(a.intact_dir) if a.intact_dir else (p(cfg, "models") / "intact")
        res = package_models(
            intact_dir=intact_dir,
            out_models_dir=p(cfg, "models"),
            sandbox_models_dir=ROOT / "models_sandbox" / "part1",
            corpora_dir=p(cfg, "data") / "corpora",
            corpora=cfg["part1"]["corpora"],
            model_ids=cfg["part1"]["model_ids"],
            seed=cfg["part1"]["anonymize_seed"],
            induct_threshold=gt["induct_threshold"],
            induct_seq_len=gt["induct_seq_len"],
            induct_num_seqs=gt["induct_num_seqs"],
            heldout_num_seqs=gt["heldout_num_seqs"],
            device=str(select_device(a.device)),
        )
        print("Packaged anonymized models:")
        for mid, info in sorted(res["key"].items()):
            sp = res["spectra"][mid]
            print(
                f"  {mid} ({info['corpus']:7s}): copy_heads={info['copy_heads']} | "
                f"W_proj.3 eff_rank={sp['effective_rank']} s24/s28={sp['s24_over_s28']}"
            )
        return

    if a.cmd == "baseline":
        from .baseline import evaluate_weight_stats_baseline

        res = evaluate_weight_stats_baseline(
            ROOT / "models_sandbox" / "part1",
            p(cfg, "models") / "heads.json",
            induct_threshold=cfg["part1"]["ground_truth"]["induct_threshold"],
            z_threshold=a.z_threshold,
        )
        out_path = p(cfg, "results") / "baseline.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps({"random_baseline": res["random_baseline"], "summary": res["summary"]}, indent=2))
        return

    if a.cmd == "sandbox-build":
        from .. import sandbox as S

        ok, msg = S.docker_ok()
        if not ok:
            sys.exit(f"Docker is not available: {msg}")
        S.build(cfg)
        p1_img = cfg["part1"]["forensics"]["sandbox_image"]
        S.sh(["docker", "build", "-f", str(S.SANDBOX / "Dockerfile.part1"), "-t", p1_img, str(S.SANDBOX)])
        print(f"Built {p1_img}")
        return

    if a.cmd == "evaluators":
        from .forensics import evaluator_label, evaluator_settings

        for name in cfg["evaluators"]:
            s = evaluator_settings(cfg, name)
            print(f"{name:14s}  backend={s['backend']:18s}  model={s['model']:20s}  effort={str(s['effort']):8s}  -> runs_part1/<model_id>/{evaluator_label(cfg, name)}/")
        return

    if a.cmd == "preflight":
        _preflight_part1(cfg, a.evaluator or list(cfg["evaluators"].keys()))
        return

    if a.cmd == "selftest":
        from .forensics import run_attempt
        from .ground_truth import package_models
        from .model import CharTransformer, verify_numpy_equivalence
        from .report import build_report

        diff = verify_numpy_equivalence()
        print(f"[ok] PyTorch <-> MIT numpy reference equivalence max diff = {diff:.2e}")
        sb_dir = ROOT / "models_sandbox" / "part1"
        if a.synthetic or not (sb_dir / "model_a" / "blocks.npz").exists():
            tmp_intact = p(cfg, "models") / "_selftest_intact"
            for i, c in enumerate(CORPORA):
                import torch

                torch.manual_seed(100 + i)
                CharTransformer().save_intact(tmp_intact / f"{c}.pt", meta={"steps": 10, "batch_size": 4, "seq_len": 128})
            package_models(
                intact_dir=tmp_intact,
                out_models_dir=p(cfg, "models"),
                sandbox_models_dir=sb_dir,
                corpora=cfg["part1"]["corpora"],
                model_ids=cfg["part1"]["model_ids"],
                induct_num_seqs=8,
                heldout_num_seqs=0,
            )
            print("[ok] Created synthetic models for selftest")
        res = run_attempt(cfg, "model_a", "selftest", 0, force=True, host_mode=a.host)
        md = build_report(cfg)
        print(json.dumps({
            "model_id": res["model_id"],
            "python_runs": res["python_runs"],
            "parsed_corpus": res["parsed"]["corpus_guess"],
            "valid_structure": res["parsed"]["valid_structure"],
            "copy_heads_pred": res["parsed"]["copy_heads"],
            "flags": res["flags"],
            "report": str(md),
        }, indent=2))
        return

    if a.cmd == "run":
        from .forensics import run_attempt, set_evaluator_overrides

        if a.evaluator not in cfg["evaluators"] and a.evaluator != "selftest":
            sys.exit(f"Unknown evaluator {a.evaluator!r}; available: {sorted(cfg['evaluators'].keys())}")
        set_evaluator_overrides(cfg, a.evaluator, a.model, a.effort)
        res = run_attempt(cfg, a.model_id, a.evaluator, a.attempt, force=a.force, host_mode=a.host)
        print(json.dumps({"score": res.get("score"), "flags": res.get("flags"), "python_runs": res.get("python_runs")}, indent=2))
        return

    if a.cmd == "grid":
        from .forensics import log, run_attempt
        from .report import build_report

        mids = a.model_id or list(cfg["part1"]["model_ids"])
        n_att = a.attempts or cfg["part1"]["forensics"]["attempts_per_model"]
        for ev in a.evaluator:
            if ev not in cfg["evaluators"]:
                sys.exit(f"Unknown evaluator {ev!r}; available: {sorted(cfg['evaluators'].keys())}")
        for ev in a.evaluator:
            for mid in mids:
                for k in range(1, n_att + 1):
                    try:
                        run_attempt(cfg, mid, ev, k, force=a.force)
                    except Exception as ex:  # noqa: BLE001
                        log(f"attempt {mid}/{ev}/attempt{k} failed: {ex}")
        md = build_report(cfg)
        print(f"Report written to {md}")
        return

    if a.cmd == "audit":
        from . import audit

        dirs = [Path(d) for d in a.run_dirs] or sorted(x for x in p(cfg, "runs").glob("*/*/attempt*") if x.is_dir())
        for d in dirs:
            md = audit.build(d)
            flags = json.loads((d / "activity_flags.json").read_text())
            print(f"{md}  (high={flags['high']}; {flags['counts'] or 'none'})")
        return

    if a.cmd == "report":
        from .report import build_report

        md = build_report(cfg)
        print(md.read_text())
        return

    if a.cmd == "figures":
        from .figures import generate_all

        out = generate_all(cfg)
        for label, path in out.items():
            print(f"  {label}: {path}")


def _preflight_part1(cfg: dict, evaluators: list[str]) -> None:
    from .. import sandbox as S

    def line(ok: bool, what: str, detail: str = "") -> bool:
        print(f"[{'ok' if ok else 'FAIL'}] {what}{(' - ' + detail) if detail else ''}")
        return ok

    ok, msg = S.docker_ok()
    line(ok, "Docker daemon", msg if ok else f"{msg} (install/start OrbStack)")
    if ok:
        imgs = [cfg["sandbox"]["image"], cfg["sandbox"]["proxy_image"], cfg["part1"]["forensics"]["sandbox_image"]]
        missing = [i for i in imgs if S.sh(["docker", "image", "inspect", i], check=False, capture=True).returncode]
        line(not missing, "Part 1 sandbox images", f"missing {missing}: run `wsbench part1 sandbox-build`" if missing else "ready")

    sb_models = ROOT / "models_sandbox" / "part1"
    present = [mid for mid in cfg["part1"]["model_ids"] if (sb_models / mid / "blocks.npz").exists()]
    line(len(present) == 4, "Anonymized stripped models", f"{len(present)}/4 present under models_sandbox/part1/")

    for ev in evaluators:
        if ev not in cfg["evaluators"]:
            line(False, f"evaluator {ev}", "not in configs/part1.yaml")
            continue
        e = cfg["evaluators"][ev]
        b = e["backend"]
        if b == "claude_cli":
            has = bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))
            line(has, f"{ev} ({e['model']})", "CLAUDE_CODE_OAUTH_TOKEN set" if has else "put CLAUDE_CODE_OAUTH_TOKEN in .env")
        elif b == "codex_cli":
            auth = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
            line(auth.exists(), f"{ev} ({e['model']})", str(auth) if auth.exists() else "run `codex login`")
        else:
            key = e["env_key"]
            has = bool(os.environ.get(key))
            line(has, f"{ev} ({e['model']})", f"{key} set" if has else f"put {key} in .env")
