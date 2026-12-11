# Notes for AI coding agents

`README.md` is the project overview. Each part has its own source of truth with the setup checklist,
architecture, data formats, extension guide and troubleshooting. Part 1 (weight-space identification) is
`docs/PART1.md` and Part 2 (weight-space improvement) is `docs/PART2.md`. Read the doc for the part you are
changing before changing anything.

## Rules for working in this repo

- **Never commit secrets or outputs:** `.env` (Claude token), `runs*/`, `results*/`, `data/`, `models*/` and any
  `agent_home/` folder (CLI logins). `.gitignore` covers them; don't weaken it.
- **Don't start long GPU jobs unasked.** `baseline`, `run`, `grid` and `finalize` (and their `wsbench part1`
  counterparts, plus `part1 train`) take minutes to many hours and share the GPU with any run in progress.
  Give the user the exact command instead.
- **Keep the existing protocol comparable.** Don't change behaviour under `configs/default.yaml` (Part 2) or
  `configs/part1.yaml` (Part 1); add a new config (`extends: default.yaml`) and new registry entries instead.
  Work on a branch.
- **`--config` goes before the subcommand:** `.venv/bin/wsbench --config configs/thinking.yaml run ...`.
- **Logins are the user's.** `codex login` and `claude setup-token` must be done by a person.

## Fast checks after a change (no LLM usage)

```bash
.venv/bin/wsbench -h
.venv/bin/wsbench editors
.venv/bin/wsbench selftest --bench boolq          # needs Docker running
.venv/bin/wsbench part1 -h
.venv/bin/python tests/test_part1.py              # needs `uv sync --extra part1`
```

## Where things are

- Part 2 harness (host): `wsbench/` (`cli.py` commands, `runner.py` attempts, `turns.py` turn loop, `worker.py`
  forward passes, `targets.py` models, `prompts.py` task text, `activity.py` audit, `benchmarks.py` data).
- Sandbox side: `sandbox/` (Dockerfiles, proxy allowlist, `wsb/kernel.py`, task templates).
- Part 1: `wsbench/part1/`, `configs/part1.yaml`, `sandbox/Dockerfile.part1`, `sandbox/TASK_PART1_TEMPLATE.md`,
  `sandbox/wsb/forensics_kernel.py`, `tests/test_part1.py`, `notebooks/train_part1_t4.ipynb`.
- Configs: `configs/`.
