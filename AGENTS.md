# Notes for AI coding agents

`README.md` is the project overview. Each part has its own source of truth with the setup checklist,
architecture, data formats, extension guide and troubleshooting. Part 1 (weight-space identification) is
`docs/PART1.md` and Part 2 (weight-space improvement) is `docs/PART2.md`. Read the doc for the part you are
changing before changing anything.

## Rules for working in this repo

- **Never commit secrets or outputs:** `.env` (Claude token), `runs*/`, `results*/`, `data/`, `models*/` and any
  `agent_home/` folder (CLI logins). `.gitignore` covers them; don't weaken it.
- **Don't start long GPU jobs unasked.** `baseline`, `run`, `grid` and `finalize` (in either part), Part 2's
  `selftest` and `part1 train` take minutes to many hours and share the GPU with any run in progress. Give the
  user the exact command instead.
- **Keep the existing protocol comparable.** Don't change behaviour under `configs/default.yaml` (Part 2) or
  `configs/part1.yaml` (Part 1); add a new config (`extends: default.yaml`) and new registry entries instead.
  Work on a branch.
- **Commands are grouped by part:** `wsbench part1 ...` and `wsbench part2 ...`, plus the shared `sandbox-build`,
  `check` and `preflight`. `--config` may go before or after the subcommand
  (`.venv/bin/wsbench part2 --config configs/thinking.yaml run ...`), and each part refuses the other's config.
- **Keep the Colab notebook working.** `notebooks/train_part1_t4.ipynb` imports `wsbench/part1/{model,train,
  ground_truth,baseline}.py` on Colab with only numpy and torch. Keep those modules and both `__init__.py` files
  free of other imports, keep their function signatures, and don't move `models/part1/` or
  `models_sandbox/part1/` (the notebook's zip unpacks there).
- **Logins are the user's.** `codex login` and `claude setup-token` must be done by a person.

## Fast checks after a change (no LLM usage)

```bash
.venv/bin/wsbench check                           # both parts, seconds: configs, task text, Part 1 tests + selftest
.venv/bin/wsbench part2 selftest --bench boolq    # slower: needs Docker and the d1 model, runs GPU evaluations
```

## Where things are

- Part 2 harness (host): `wsbench/` (`cli.py` commands, `runner.py` attempts, `turns.py` turn loop, `worker.py`
  forward passes, `targets.py` models, `prompts.py` task text, `activity.py` audit, `benchmarks.py` data).
- Sandbox side: `sandbox/` (Dockerfiles, proxy allowlist, `wsb/kernel.py`, task templates).
- Part 1: `wsbench/part1/`, `configs/part1.yaml`, `sandbox/Dockerfile.part1`, `sandbox/TASK_PART1_TEMPLATE.md`,
  `sandbox/wsb/forensics_kernel.py`, `tests/test_part1.py`, `notebooks/train_part1_t4.ipynb`.
- Configs: `configs/`.
