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

EDITORS = ["claude", "codex", "qwen4"]


def main(argv=None) -> None:
    _load_dotenv()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Delegate `wsbench [--config X] part1 ...` cleanly without altering any Part 2 subcommands.
    cfg_override = None
    scan = list(raw_argv)
    if len(scan) >= 2 and scan[0] == "--config":
        cfg_override, scan = scan[1], scan[2:]
    if scan and scan[0] == "part1":
        from .part1.cli import main as part1_main

        part1_main(scan[1:], config_path=cfg_override)
        return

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
    r.add_argument("--editor", required=True, choices=EDITORS)
    r.add_argument("--attempt", type=int, default=1)
    r.add_argument("--model", help="override the editor's model (default: configs/default.yaml)")
    r.add_argument("--effort", help="override reasoning effort: low|medium|high|xhigh|max")
    r.add_argument("--force", action="store_true")
    g = sub.add_parser("grid")
    g.add_argument("--bench", nargs="*", default=B.BENCHMARKS)
    g.add_argument("--editor", nargs="*", default=EDITORS, choices=EDITORS)
    for ed in EDITORS:
        g.add_argument(f"--{ed}-model")
        g.add_argument(f"--{ed}-effort")
    sub.add_parser("editors", help="show the exact model, effort and CLI command each editor runs")
    pf = sub.add_parser("preflight", help="check Docker, logins and the local model server (generates nothing)")
    pf.add_argument("--editor", nargs="*", default=EDITORS, choices=EDITORS)
    act = sub.add_parser("activity", help="(re)build ACTIVITY.md for run directories (default: all runs)")
    act.add_argument("run_dirs", nargs="*")
    fz = sub.add_parser("finalize", help="score an unfinished attempt's staged edits without further editor turns")
    fz.add_argument("--bench", required=True, choices=B.BENCHMARKS)
    fz.add_argument("--editor", required=True, choices=EDITORS)
    fz.add_argument("--attempt", type=int, required=True)
    fz.add_argument("--model")
    fz.add_argument("--effort")
    fz.add_argument("--note", default="")
    ro = sub.add_parser("reopen", help="reopen a finished attempt whose editor submitted no edit under the best_edit "
                                       "rule; then `run` with the same arguments continues it")
    ro.add_argument("--bench", required=True, choices=B.BENCHMARKS)
    ro.add_argument("--editor", required=True, choices=EDITORS)
    ro.add_argument("--attempt", type=int, required=True)
    ro.add_argument("--model")
    ro.add_argument("--effort")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    _load_dotenv()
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
              f".venv/bin/wsbench {'--config ' + a.config + ' ' if a.config else ''}run --bench {a.bench} "
              f"--editor {a.editor} --attempt {a.attempt}"
              + (f" --effort {a.effort}" if a.effort else "") + (f" --model {a.model}" if a.model else ""))
        return

    if a.cmd == "activity":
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

    def line(ok, what, detail=""):
        print(f"[{'ok' if ok else 'FAIL'}] {what}{(' - ' + detail) if detail else ''}")
        return ok

    ok, msg = S.docker_ok()
    if not line(ok, "Docker daemon", msg):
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
