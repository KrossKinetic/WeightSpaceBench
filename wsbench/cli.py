"""wsbench command line.

  wsbench prepare                      download datasets + models, write fixed splits
  wsbench baseline [--bench ...]       score unedited models on tuning + held-out
  wsbench sandbox-build                build the sandbox + proxy images, create the internal network
  wsbench selftest --bench boolq       scripted editor exercising every tool (no LLM usage)
  wsbench run --bench gsm8k --editor claude --attempt 1
  wsbench grid [--bench ...] [--editor ...]   all attempts (resumable; finished attempts are skipped)
  wsbench report                       results/results.md + results.csv
"""

from __future__ import annotations

import argparse
import json
import sys

from . import benchmarks as B
from .config import load_config


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="wsbench")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    b = sub.add_parser("baseline")
    b.add_argument("--bench", nargs="*", default=B.BENCHMARKS)
    b.add_argument("--force", action="store_true")
    sub.add_parser("sandbox-build")
    s = sub.add_parser("selftest")
    s.add_argument("--bench", default="boolq", choices=B.BENCHMARKS)
    s.add_argument("--host", action="store_true", help="run the scripted editor on the host instead of in Docker")
    r = sub.add_parser("run")
    r.add_argument("--bench", required=True, choices=B.BENCHMARKS)
    r.add_argument("--editor", required=True, choices=["codex", "claude"])
    r.add_argument("--attempt", type=int, default=1)
    r.add_argument("--model", help="override the editor's model (default: configs/default.yaml)")
    r.add_argument("--effort", help="override reasoning effort: low|medium|high|xhigh|max")
    r.add_argument("--force", action="store_true")
    g = sub.add_parser("grid")
    g.add_argument("--bench", nargs="*", default=B.BENCHMARKS)
    g.add_argument("--editor", nargs="*", default=["codex", "claude"])
    for ed in ("claude", "codex"):
        g.add_argument(f"--{ed}-model")
        g.add_argument(f"--{ed}-effort")
    sub.add_parser("editors", help="show the exact model, effort and CLI command each editor runs")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    _load_dotenv()
    from . import runner as R

    if a.cmd == "run":
        R.set_editor_overrides(cfg, a.editor, a.model, a.effort)
    if a.cmd == "grid":
        for ed in ("claude", "codex"):
            R.set_editor_overrides(cfg, ed, getattr(a, f"{ed}_model"), getattr(a, f"{ed}_effort"))
    if a.cmd in ("run", "grid", "editors"):
        for ed in ([a.editor] if a.cmd == "run" else a.editor if a.cmd == "grid" else ["claude", "codex"]):
            s = R.editor_settings(cfg, ed)
            print(f"editor {ed}: model={s['model']} effort={s['effort']} -> runs/<bench>/{R.editor_label(cfg, ed)}/")
    if a.cmd == "editors":
        from . import sandbox as S

        for ed in ("claude", "codex"):
            print(f"\n{ed} command inside the sandbox:\n  " + " ".join(S.editor_cmd(cfg, ed, "<prompt>", None)))
        return

    if a.cmd == "prepare":
        from huggingface_hub import snapshot_download

        from .config import target_dir
        from .sandbox import staged_model_dir

        for t, tc in cfg["targets"].items():
            snapshot_download(tc["hf_repo"], local_dir=str(target_dir(cfg, t)))
            staged_model_dir(cfg, t)
        for bench in B.BENCHMARKS:
            path = B.prepare(cfg, bench)
            s_ = json.loads(path.read_text())
            print(f"{bench}: {len(s_['tuning'])} tuning / {len(s_['heldout'])} held-out (seed {s_['seed']})")
        B.load_massive_labels(cfg)
        return

    if a.cmd == "baseline":
        by_target: dict[str, list[str]] = {}
        for bench in a.bench:
            by_target.setdefault(R.target_of(cfg, bench), []).append(bench)
        for target, benches in by_target.items():
            from .targets import load_target

            model = load_target(cfg, target)
            for bench in benches:
                print(bench, json.dumps({k: {kk: v[kk] for kk in ("n", "accuracy")} for k, v in
                                         R.baseline(cfg, bench, model=model, force=a.force).items()}))
    elif a.cmd == "sandbox-build":
        from . import sandbox as S

        ok, msg = S.docker_ok()
        if not ok:
            sys.exit(f"Docker is not available: {msg}")
        S.build(cfg)
        print("sandbox images built; network + proxy running")
    elif a.cmd == "selftest":
        cfg["editors"]["selftest"] = {"model": "scripted"}
        if not a.host:
            from . import sandbox as S

            S.ensure_network(cfg)
        res = R.run_attempt(cfg, a.bench, "selftest", 0, force=True, host_mode=a.host)
        print(json.dumps({k: res[k] for k in ("baseline", "edited", "delta", "requests_used", "flags")}, indent=1))
    elif a.cmd == "run":
        from . import sandbox as S

        S.ensure_network(cfg)
        R.run_attempt(cfg, a.bench, a.editor, a.attempt, force=a.force)
    elif a.cmd == "grid":
        from . import sandbox as S
        from .targets import load_target

        S.ensure_network(cfg)
        by_target: dict[str, list[str]] = {}
        for bench in a.bench:
            by_target.setdefault(R.target_of(cfg, bench), []).append(bench)
        for target, benches in by_target.items():
            model = load_target(cfg, target)
            for bench in benches:
                for editor in a.editor:
                    for k in range(1, cfg["attempt"]["attempts_per_benchmark"] + 1):
                        try:
                            R.run_attempt(cfg, bench, editor, k, model=model)
                        except Exception as e:  # noqa: BLE001 - keep the grid going
                            R.log(f"attempt {bench}/{editor}/{k} failed: {e}")
        print(R.report(cfg))
    elif a.cmd == "report":
        print(R.report(cfg))


def _load_dotenv() -> None:
    """Read KEY=VALUE lines from the project's .env (git-ignored) without overriding the environment."""
    import os

    from .config import ROOT

    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


if __name__ == "__main__":
    main()
