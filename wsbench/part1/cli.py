"""Command-line interface for WeightSpaceBench Part 1 (`wsbench part1 <subcommand>`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ..config import ROOT, load_config, load_dotenv, p, part1_sandbox_models
from .corpora import CORPORA

# The evaluators of the reported Part 1 runs: the default for `grid` and `preflight`.
PRIMARY_EVALUATORS = ["claude_opus", "claude_fable"]
# Everything `wsbench part1 selftest` writes goes here (git-ignored), never to runs_part1/, results_part1/ or the
# packaged models.
SELFTEST_ROOT = ROOT / "runs_part1_selftest"


def _load_part1_cfg(config_path: str | None) -> dict:
    from .. import sandbox as S

    S.ensure_docker_on_path()
    path = config_path or (ROOT / "configs" / "part1.yaml")
    cfg = load_config(path)
    if "part1" not in cfg:
        sys.exit(f"{path} is not a Part 1 config (it has no `part1:` section). Part 1 uses configs/part1.yaml; "
                 f"Part 2 configs go with `wsbench part2 ...`.")
    return cfg


def build_image(cfg: dict) -> None:
    """Build the Part 1 sandbox image on top of the Part 2 one (which must exist)."""
    from .. import sandbox as S

    p1_img = cfg["part1"]["forensics"]["sandbox_image"]
    S.sh(["docker", "build", "-f", str(S.SANDBOX / "Dockerfile.part1"), "-t", p1_img, str(S.SANDBOX)])
    print(f"Built {p1_img}")


def main(argv: list[str] | None = None, config_path: str | None = None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="wsbench part1", description="Part 1: weight-space identification and "
                                 "copying-head forensics. See docs/PART1.md.")
    ap.add_argument("--config", default=config_path, help="config YAML (default: configs/part1.yaml)")
    # --config is accepted after the subcommand too (`wsbench part1 run --config X ...`).
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS, help="config YAML (default: configs/part1.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, **kw) -> argparse.ArgumentParser:
        return sub.add_parser(name, parents=[common], **kw)

    bc = add("build-corpora", help="download & normalize the 4 matched 28-char corpora locally")
    bc.add_argument("--corpora", nargs="*", default=list(CORPORA), choices=list(CORPORA))
    bc.add_argument("--train-chars", type=int, default=None)
    bc.add_argument("--heldout-chars", type=int, default=None)
    bc.add_argument("--workers", type=int, default=None)
    bc.add_argument("--python-source", default="hf", help="hf | local | dir:<path>")
    bc.add_argument("--force", action="store_true")

    tr = add("train", help="train one or more 4L x 6H x 384d character-level models")
    tr.add_argument("--corpus", nargs="*", default=list(CORPORA), choices=list(CORPORA))
    tr.add_argument("--steps", type=int, default=None)
    tr.add_argument("--batch-size", type=int, default=None)
    tr.add_argument("--eval-every", type=int, default=None)
    tr.add_argument("--device", default="auto")
    tr.add_argument("--save-intermediate", action="store_true")

    pk = add("package", help="measure ground truth on intact models and export anonymized blocks.npz")
    pk.add_argument("--intact-dir", default=None, help="directory with <corpus>.pt intact checkpoints")
    pk.add_argument("--device", default="auto")

    bl = add("baseline", help="run non-LLM QK/OV weight-statistics baselines on stripped models")
    bl.add_argument("--z-threshold", type=float, default=2.0)

    add("sandbox-build", help="build the shared sandbox images and the Part 1 image on top of them")
    add("evaluators", help="list configured Part 1 evaluators, backends, and official model IDs")

    pf = add("preflight", help="check Docker, images, CLI logins, and API keys (generates nothing)")
    pf.add_argument("--evaluator", nargs="*", default=PRIMARY_EVALUATORS,
                    help=f"evaluators to check (default: {' '.join(PRIMARY_EVALUATORS)})")

    st = add("selftest", help="end-to-end scripted forensics test with zero LLM usage")
    st.add_argument("--host", action="store_true", help="run kernel on host instead of Docker")
    st.add_argument("--synthetic", action="store_true",
                    help="use tiny synthetic models even if real ones are packaged (always used when they are not)")

    rn = add("run", help="run one Part 1 forensics attempt")
    rn.add_argument("--target", "--model-id", dest="model_id", required=True, metavar="TARGET",
                    help="anonymized target model (model_a .. model_d)")
    rn.add_argument("--evaluator", required=True)
    rn.add_argument("--attempt", type=int, default=1)
    rn.add_argument("--model", help="override evaluator model ID")
    rn.add_argument("--effort", help="override reasoning effort / thinking level")
    rn.add_argument("--force", action="store_true")
    rn.add_argument("--host", action="store_true")

    gr = add("grid", help="run full Part 1 grid (models x evaluators x attempts)")
    gr.add_argument("--target", "--model-id", dest="model_id", nargs="*", default=None, metavar="TARGET",
                    help="target models (default: all four)")
    gr.add_argument("--evaluator", nargs="*", default=PRIMARY_EVALUATORS)
    gr.add_argument("--attempts", type=int, default=None)
    gr.add_argument("--force", action="store_true")

    au = add("audit", aliases=["activity"], help="(re)build ACTIVITY.md for Part 1 run directories")
    au.add_argument("run_dirs", nargs="*")

    add("report", help="score all Part 1 runs and write results_part1/results.md + CSV + audit checklist")
    add("figures", help="generate publication-ready figures (PNG/PDF), LaTeX/MD tables, and reasoning audit")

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
            sandbox_models_dir=part1_sandbox_models(cfg),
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
            part1_sandbox_models(cfg),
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
        build_image(cfg)
        return

    if a.cmd == "evaluators":
        from .forensics import evaluator_label, evaluator_settings

        for name in cfg["evaluators"]:
            s = evaluator_settings(cfg, name)
            print(f"{name:14s}  backend={s['backend']:18s}  model={s['model']:20s}  effort={str(s['effort']):8s}  -> runs_part1/<model_id>/{evaluator_label(cfg, name)}/")
        return

    if a.cmd == "preflight":
        preflight(cfg, a.evaluator)
        return

    if a.cmd == "selftest":
        from .forensics import run_attempt
        from .ground_truth import package_models
        from .model import CharTransformer, verify_numpy_equivalence
        from .report import build_report

        import shutil

        diff = verify_numpy_equivalence()
        print(f"[ok] PyTorch <-> MIT numpy reference equivalence max diff = {diff:.2e}")
        real = all((part1_sandbox_models(cfg) / mid / "blocks.npz").exists() for mid in cfg["part1"]["model_ids"])
        if SELFTEST_ROOT.exists():
            shutil.rmtree(SELFTEST_ROOT)
        cfg["paths"] = dict(cfg["paths"], runs=str(SELFTEST_ROOT / "runs"), results=str(SELFTEST_ROOT / "results"))
        if a.synthetic or not real:
            cfg["paths"].update(models=str(SELFTEST_ROOT / "models"), sandbox_models=str(SELFTEST_ROOT / "models_sandbox"))
            tmp_intact = p(cfg, "models") / "intact"
            for i, c in enumerate(CORPORA):
                import torch

                torch.manual_seed(100 + i)
                CharTransformer().save_intact(tmp_intact / f"{c}.pt", meta={"steps": 10, "batch_size": 4, "seq_len": 128})
            package_models(
                intact_dir=tmp_intact,
                out_models_dir=p(cfg, "models"),
                sandbox_models_dir=part1_sandbox_models(cfg),
                corpora=cfg["part1"]["corpora"],
                model_ids=cfg["part1"]["model_ids"],
                induct_num_seqs=8,
                heldout_num_seqs=0,
            )
            print(f"[ok] Created synthetic models in {SELFTEST_ROOT.name}/ (the packaged models are untouched)")
        else:
            print("[ok] Using the packaged models, read-only")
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

    if a.cmd in ("audit", "activity"):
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


def preflight(cfg: dict, evaluators: list[str]) -> None:
    """Readiness checks for Part 1 (generates nothing)."""
    from .. import sandbox as S

    def line(ok: bool, what: str, detail: str = "") -> bool:
        print(f"[{'ok' if ok else 'FAIL'}] {what}{(' - ' + detail) if detail else ''}")
        return ok

    ok, msg = S.docker_ok()
    line(ok, "Docker daemon", msg if ok else f"{msg} (start OrbStack or Docker Desktop)")
    if ok:
        imgs = [cfg["sandbox"]["image"], cfg["sandbox"]["proxy_image"], cfg["part1"]["forensics"]["sandbox_image"]]
        missing = [i for i in imgs if S.sh(["docker", "image", "inspect", i], check=False, capture=True).returncode]
        line(not missing, "Part 1 sandbox images", f"missing {missing}: run `wsbench part1 sandbox-build`" if missing else "ready")

    sb_models = part1_sandbox_models(cfg)
    present = [mid for mid in cfg["part1"]["model_ids"] if (sb_models / mid / "blocks.npz").exists()]
    n = len(cfg["part1"]["model_ids"])
    line(len(present) == n, "Anonymized stripped models", f"{len(present)}/{n} present under {sb_models.relative_to(ROOT)}/"
         + ("" if len(present) == n else ". Train them on Colab (notebooks/train_part1_t4.ipynb) and unzip "
            "part1_trained_models.zip at the repo root, or run `wsbench part1 train` then `wsbench part1 package`"))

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
