# Notes for AI coding agents

`README.md` is the source of truth: setup checklist, architecture, data formats, extension guide and
troubleshooting. Read it before changing anything.

## Rules for working in this repo

- **Never commit secrets or outputs:** `.env` (Claude token), `runs*/`, `results*/`, `data/`, `models*/` and any
  `agent_home/` folder (CLI logins). `.gitignore` covers them; don't weaken it.
- **Don't start long GPU jobs unasked.** `baseline`, `run`, `grid` and `finalize` take minutes to many hours and
  share the GPU with any run in progress. Give the user the exact command instead.
- **Keep the existing protocol comparable.** Don't change behaviour under `configs/default.yaml`; add a new config
  (`extends: default.yaml`) and new registry entries instead. Work on a branch.
- **`--config` goes before the subcommand:** `.venv/bin/wsbench --config configs/thinking.yaml run ...`.
- **Logins are the user's.** `codex login` and `claude setup-token` must be done by a person.

## Fast checks after a change (no LLM usage)

```bash
.venv/bin/wsbench -h
.venv/bin/wsbench editors
.venv/bin/wsbench selftest --bench boolq
```

## Where things are

- Harness (host): `wsbench/` (`cli.py` commands, `runner.py` attempts, `turns.py` turn loop, `worker.py`
  forward passes, `targets.py` models, `prompts.py` task text, `activity.py` audit, `benchmarks.py` data).
- Sandbox side: `sandbox/` (Dockerfiles, proxy allowlist, `wsb/kernel.py`, task templates).
- Configs: `configs/`.
