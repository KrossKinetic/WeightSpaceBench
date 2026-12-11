"""WeightSpaceBench: one command line for both parts.

set up (both parts):
  wsbench sandbox-build     build every sandbox image (the Part 2 images and the Part 1 image on top of them)
  wsbench check             fast offline checks for both parts (no LLM, no GPU, no Docker)
  wsbench preflight         Docker, images, logins and keys, and prepared targets for both parts

Part 1, weight-space identification (docs/PART1.md):
  wsbench part1 build-corpora | train | package | baseline | selftest | run | grid | audit | report | figures
Part 2, weight-space improvement (docs/PART2.md):
  wsbench part2 prepare | baseline | selftest | run | grid | finalize | reopen | audit | report

`wsbench part1 -h` and `wsbench part2 -h` list each part's commands and options. --config may go before or after
the subcommand. The older Part 2 forms without `part2` (`wsbench run ...`) still work.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import benchmarks as B
from .config import ROOT, load_config, load_dotenv

EDITORS = ["claude", "codex", "qwen4"]
# Part 2 subcommands that also work without the `part2` prefix (the form used before Part 1 was added).
# sandbox-build and preflight are not among them: at the top level they cover both parts.
PART2_COMMANDS = {"prepare", "baseline", "selftest", "run", "grid", "editors", "audit", "activity", "finalize",
                  "reopen", "report"}


def main(argv=None) -> None:
    from . import sandbox as S

    load_dotenv()
    S.ensure_docker_on_path()
    args = list(sys.argv[1:] if argv is None else argv)
    config = None
    if args and args[0] == "--config" and len(args) >= 2:
        config, args = args[1], args[2:]
    elif args and args[0].startswith("--config="):
        config, args = args[0].split("=", 1)[1], args[1:]
    cmd = args[0] if args else None
    if cmd == "part1":
        from .part1.cli import main as part1_main

        return part1_main(args[1:], config_path=config)
    if cmd == "part2":
        return part2_main(args[1:], config)
    if cmd in PART2_COMMANDS:
        return part2_main(args, config)

    ap = argparse.ArgumentParser(prog="wsbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    sub.add_parser("part1", help="Part 1: weight-space identification (wsbench part1 -h)")
    sub.add_parser("part2", help="Part 2: weight-space improvement (wsbench part2 -h)")
    sub.add_parser("sandbox-build", help="build every sandbox image for both parts")
    pf = sub.add_parser("preflight", help="check Docker, images, logins and keys, and prepared targets for both parts")
    pf.add_argument("--editor", nargs="*", default=EDITORS, choices=EDITORS, help="Part 2 editors to check")
    pf.add_argument("--evaluator", nargs="*", default=None,
                    help="Part 1 evaluators to check (default: the ones in the reported runs)")
    sub.add_parser("check", help="fast offline checks for both parts (no LLM, no GPU, no Docker)")
    a = ap.parse_args(args)
    if config:
        sys.exit("--config belongs to one part: `wsbench part1 --config ...` or `wsbench part2 --config ...`")

    if a.cmd == "sandbox-build":
        from .part1 import cli as P1

        ok, msg = S.docker_ok()
        if not ok:
            sys.exit(f"Docker is not available: {msg}")
        S.build(load_config(None))
        P1.build_image(P1._load_part1_cfg(None))
        print("all sandbox images built; network + proxy running")
    elif a.cmd == "preflight":
        from .part1 import cli as P1

        print("== Part 1: weight-space identification")
        P1.preflight(P1._load_part1_cfg(None), a.evaluator or P1.PRIMARY_EVALUATORS)
        print("\n== Part 2: weight-space improvement")
        _preflight(load_config(None), a.editor)
    elif a.cmd == "check":
        _check()


def part2_main(argv: list[str], config_path: str | None = None) -> None:
    ap = argparse.ArgumentParser(prog="wsbench part2", description="Part 2: weight-space improvement. "
                                 "See docs/PART2.md.")
    ap.add_argument("--config", default=config_path, help="config YAML (default: configs/default.yaml)")
    # --config is accepted after the subcommand too (`wsbench part2 run --config X ...`).
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS, help="config YAML (default: configs/default.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, **kw) -> argparse.ArgumentParser:
        return sub.add_parser(name, parents=[common], **kw)

    add("prepare", help="download both target models and the 4 datasets, write the fixed splits")
    b = add("baseline", help="score the unedited targets on tuning and held-out (GPU)")
    b.add_argument("--bench", nargs="*", default=B.BENCHMARKS)
    b.add_argument("--force", action="store_true")
    add("sandbox-build", help="build the Part 2 sandbox images")
    s = add("selftest", help="scripted editor exercising every tool; no LLM, but loads the target and runs evaluations")
    s.add_argument("--bench", default="boolq", choices=B.BENCHMARKS)
    s.add_argument("--host", action="store_true", help="run the scripted editor on the host instead of in Docker")
    r = add("run", help="run one editing attempt")
    r.add_argument("--bench", required=True, choices=B.BENCHMARKS)
    r.add_argument("--editor", required=True, choices=EDITORS)
    r.add_argument("--attempt", type=int, default=1)
    r.add_argument("--model", help="override the editor's model (default: configs/default.yaml)")
    r.add_argument("--effort", help="override reasoning effort: low|medium|high|xhigh|max")
    r.add_argument("--force", action="store_true")
    g = add("grid", help="all attempts for benchmarks x editors (resumable)")
    g.add_argument("--bench", nargs="*", default=B.BENCHMARKS)
    g.add_argument("--editor", nargs="*", default=EDITORS, choices=EDITORS)
    for ed in EDITORS:
        g.add_argument(f"--{ed}-model")
        g.add_argument(f"--{ed}-effort")
    add("editors", help="show the exact model, effort and CLI command each editor runs")
    pf = add("preflight", help="check targets and splits, Docker, logins and the local model server (generates nothing)")
    pf.add_argument("--editor", nargs="*", default=EDITORS, choices=EDITORS)
    act = add("audit", aliases=["activity"], help="(re)build ACTIVITY.md for run directories (default: all runs)")
    act.add_argument("run_dirs", nargs="*")
    fz = add("finalize", help="score an unfinished attempt's staged edits without further editor turns")
    fz.add_argument("--bench", required=True, choices=B.BENCHMARKS)
    fz.add_argument("--editor", required=True, choices=EDITORS)
    fz.add_argument("--attempt", type=int, required=True)
    fz.add_argument("--model")
    fz.add_argument("--effort")
    fz.add_argument("--note", default="")
    ro = add("reopen", help="reopen a finished attempt whose editor submitted no edit under the best_edit "
                                       "rule; then `run` with the same arguments continues it")
    ro.add_argument("--bench", required=True, choices=B.BENCHMARKS)
    ro.add_argument("--editor", required=True, choices=EDITORS)
    ro.add_argument("--attempt", type=int, required=True)
    ro.add_argument("--model")
    ro.add_argument("--effort")
    add("report", help="write results/results.md and results.csv")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if "part1" in cfg:
        sys.exit(f"{a.config} is a Part 1 config. Use it with `wsbench part1 ...`; Part 2 configs are default.yaml, "
                 f"thinking.yaml and budget50.yaml.")
    from . import runner as R

    if a.cmd in ("run", "finalize", "reopen"):
        R.set_editor_overrides(cfg, a.editor, a.model, a.effort)
    if a.cmd == "grid":
        for ed in EDITORS:
            R.set_editor_overrides(cfg, ed, getattr(a, f"{ed}_model"), getattr(a, f"{ed}_effort"))
    if a.cmd in ("run", "grid", "editors"):
        for ed in ([a.editor] if a.cmd == "run" else a.editor if a.cmd == "grid" else EDITORS):
            s = R.editor_settings(cfg, ed)
            served = f" served by {s['served_by']}" if s.get("served_by") else ""
            print(f"editor {ed}: {s['cli']} CLI, model={s['model']} effort={s['effort']}{served} "
                  f"-> {str(cfg['paths']['runs']).rstrip('/').split('/')[-1]}/<bench>/{R.editor_label(cfg, ed)}/")
    if a.cmd == "editors":
        from . import sandbox as S

        for ed in EDITORS:
            print(f"\n{ed} command inside the sandbox:\n  " + " ".join(S.editor_cmd(cfg, ed, "<prompt>", None)))
        return
    if a.cmd == "preflight":
        _preflight(cfg, a.editor)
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

    if a.cmd == "finalize":
        res = R.finalize_now(cfg, a.bench, a.editor, a.attempt, a.note)
        print(json.dumps({k: res.get(k) for k in ("baseline", "edited", "delta", "requests_used", "flags")}, indent=1))
        return

    if a.cmd == "reopen":
        dest = R.reopen_attempt(cfg, a.bench, a.editor, a.attempt)
        print(f"Reopened. The earlier result is kept in {dest}. Continue it with the same `run` command, e.g.:\n  "
              f".venv/bin/wsbench part2 {'--config ' + a.config + ' ' if a.config else ''}run --bench {a.bench} "
              f"--editor {a.editor} --attempt {a.attempt}"
              + (f" --effort {a.effort}" if a.effort else "") + (f" --model {a.model}" if a.model else ""))
        return

    if a.cmd in ("audit", "activity"):
        from pathlib import Path

        from . import activity
        from .config import p

        dirs = [Path(d) for d in a.run_dirs] or sorted(x for x in p(cfg, "runs").glob("*/*/attempt*") if x.is_dir())
        for d in dirs:
            md = activity.build(d)
            flags = json.loads((d / "activity_flags.json").read_text())
            print(f"{md}  ({flags['high']} high-severity flags; {flags['counts'] or 'none'})")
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


def _preflight(cfg, editors) -> None:
    """Readiness checks without running any model: Docker + images, editor logins, local model server and
    the sandbox -> forwarder -> server path."""
    import os
    from pathlib import Path

    from . import sandbox as S

    from .config import p, target_dir

    def line(ok, what, detail=""):
        print(f"[{'ok' if ok else 'FAIL'}] {what}{(' - ' + detail) if detail else ''}")
        return ok

    for t in cfg["targets"]:
        d = target_dir(cfg, t)
        has = any(d.glob("*.safetensors"))
        line(has, f"target {t}", str(d.relative_to(ROOT)) if has else "run `wsbench part2 prepare`")
    absent = [b for b in B.BENCHMARKS if not (p(cfg, "data") / "splits" / f"{b}.json").exists()]
    line(not absent, "benchmark splits", f"missing {absent}: run `wsbench part2 prepare`" if absent else "")
    ok, msg = S.docker_ok()
    if not line(ok, "Docker daemon", msg if ok else f"{msg} (start OrbStack or Docker Desktop)"):
        return
    imgs = [cfg["sandbox"][k] for k in ("image", "proxy_image", "forwarder_image")]
    missing = [i for i in imgs if S.sh(["docker", "image", "inspect", i], check=False, capture=True).returncode]
    line(not missing, "sandbox images", f"missing {missing}: run `wsbench sandbox-build`" if missing else "")
    for ed in editors:
        e = cfg["editors"][ed]
        if S.is_local(cfg, ed):
            ok, msg = S.local_server_check(cfg, ed)
            if line(ok, f"{ed}: host model server", msg) and not missing:
                S.ensure_local_forwarder(cfg, ed)
                port, fwd = e["server"]["port"], cfg["sandbox"]["forwarder_name"]
                r = S.sh(["docker", "run", "--rm", "--network", cfg["sandbox"]["local_network"], cfg["sandbox"]["image"],
                          "curl", "-s", "-m", "10", f"http://{fwd}:{port}/v1/models"], check=False, capture=True)
                seen = e["model"] in r.stdout
                line(seen, f"{ed}: sandbox -> forwarder -> MLX-Serve", "model listed" if seen else (r.stdout + r.stderr)[:200])
                r = S.sh(["docker", "run", "--rm", "--network", cfg["sandbox"]["local_network"], cfg["sandbox"]["image"],
                          "curl", "-s", "-o", "/dev/null", "-m", "8", "-w", "%{http_code}", "https://chatgpt.com"],
                         check=False, capture=True)
                line(r.stdout.strip() in ("", "000"), f"{ed}: sandbox has no internet", f"got HTTP {r.stdout.strip()}"
                     if r.stdout.strip() not in ("", "000") else "")
                S.stop_local_forwarder(cfg)
        elif e.get("cli") == "codex":
            auth = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
            line(auth.exists(), f"{ed}: Codex ChatGPT login", str(auth) if auth.exists() else "run `codex login`")
        elif e.get("cli") == "claude":
            line(bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")), f"{ed}: Claude token",
                 "found" if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") else "put CLAUDE_CODE_OAUTH_TOKEN in .env")


def _check() -> None:
    """Fast offline checks for both parts: no LLM usage, no GPU, no Docker. Exits non-zero if any check fails."""
    import subprocess
    import time

    from . import prompts

    results = []

    def step(label, fn):
        t0 = time.time()
        try:
            detail, ok = fn() or "", True
        except Exception as e:  # noqa: BLE001 - report every check
            detail, ok = f"{type(e).__name__}: {e}", False
        print(f"[{'ok' if ok else 'FAIL'}] {label} ({time.time() - t0:.0f}s){' - ' + detail if detail else ''}", flush=True)
        results.append(ok)

    def run(*cmd) -> str:
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("exit code " + str(r.returncode) + "\n    "
                               + "\n    ".join((r.stdout + r.stderr).strip().splitlines()[-15:]))
        return r.stdout

    def part2_configs():
        names = []
        for path in sorted((ROOT / "configs").glob("*.yaml")):
            cfg = load_config(path)
            if "part1" not in cfg:
                for bench in B.BENCHMARKS:
                    prompts.render(cfg, bench, 100)
                names.append(path.name)
        return ", ".join(names)

    step("Part 2 configs load and every benchmark's task text renders", part2_configs)
    step("Part 2 editor commands (wsbench part2 editors)", lambda: run("-m", "wsbench.cli", "part2", "editors") and "")
    step("Part 1 config and evaluators (wsbench part1 evaluators)",
         lambda: run("-m", "wsbench.cli", "part1", "evaluators") and "")
    step("Part 1 unit tests (tests/test_part1.py)", lambda: run("tests/test_part1.py").strip().splitlines()[-1])
    step("Part 1 scripted selftest on the host with synthetic models (writes only runs_part1_selftest/)",
         lambda: run("-m", "wsbench.cli", "part1", "selftest", "--host", "--synthetic") and "")
    print("\nNot covered here: Part 2's scripted selftest loads a target and runs evaluations on the GPU. Run it with\n"
          "  .venv/bin/wsbench part2 selftest --bench boolq     (needs Docker and `wsbench part2 prepare`)")
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
