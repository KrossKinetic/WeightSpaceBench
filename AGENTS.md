# Notes for AI coding agents

`README.md` is the project overview. Each part has its own source of truth with the setup checklist,
architecture, data formats, extension guide and troubleshooting. Part 1 (weight-space identification) is
`docs/PART1.md` and Part 2 (weight-space improvement) is `docs/PART2.md`. Read the doc for the part you are
changing before changing anything. If you were asked to set the project up, follow the checklist below.

## Setting the project up

Work through the steps in order and check each one before moving on.
- **agent:** run it yourself.
- **human:** it needs a person (installing apps, logins, Colab).
- **user command:** give the user the exact command, because it is long or uses the GPU.

| # | who | step | command | done when |
|---|---|---|---|---|
| 1 | human | Apple Silicon Mac with Docker running ([OrbStack](https://orbstack.dev) or Docker Desktop) and [uv](https://docs.astral.sh/uv/) installed | — | `docker info` prints a version and `uv --version` works |
| 2 | agent | Python environment for both parts | `uv sync` | `.venv/bin/wsbench -h` lists `part1`, `part2`, `sandbox-build`, `preflight` and `check` |
| 3 | agent | Offline checks (seconds; no LLM, GPU or Docker) | `.venv/bin/wsbench check` | every line is `[ok]` |
| 4 | agent | Sandbox images for both parts (needs Docker) | `.venv/bin/wsbench sandbox-build` | ends with `all sandbox images built` |
| 5 | human | Logins, only for the LLMs they will use. Copy `.env.example` to `.env`. Claude: `claude setup-token`, then `CLAUDE_CODE_OAUTH_TOKEN=...` in `.env`. GPT: `codex login` | — | step 9 shows `[ok]` for them |
| 6 | agent | Part 2 targets: download both models and the four datasets and write the splits (several GB) | `.venv/bin/wsbench part2 prepare` | `models/Qwen3.5-0.8B/`, `models/d1-omni-600M/` and `data/splits/*.json` exist |
| 7 | user command | Part 2 baselines (GPU, tens of minutes; `run` would otherwise compute them on first use) | `.venv/bin/wsbench part2 baseline` | `data/cache/baseline_<bench>_summary.json` for each benchmark |
| 8 | agent, then human | Part 1 targets. Build the corpora (about 5 to 10 minutes). The user then uploads them to Google Drive, trains the four models on a Colab T4 with `notebooks/train_part1_t4.ipynb` (the repo is private, so the notebook needs a GitHub token or a copy of the repo on Drive) and unzips `part1_trained_models.zip` at the repo root. Training locally (`wsbench part1 train`, then `package`) also works but is a user command, slower, and not bit-identical to the reported models | `.venv/bin/wsbench part1 build-corpora` | `models_sandbox/part1/model_{a..d}/blocks.npz` exist |
| 9 | agent | Readiness for both parts (generates nothing) | `.venv/bin/wsbench preflight` | `[ok]` lines, except for LLMs the user won't use (`qwen4` needs MLX-Serve running) |

Experiments themselves (`run`, `grid`) are user commands. The README's "Run experiments" section lists them.

## Rules for working in this repo

- **Never commit secrets or outputs:** `.env` (Claude token), `runs*/`, `results*/`, `data/`, `models*/` and any
  `agent_home/` folder (CLI logins). `.gitignore` covers them; don't weaken it.
- **Don't start long jobs unasked.** `run`, `grid` and `finalize` (in either part), Part 2's `baseline` and
  `selftest`, and `part1 train` take minutes to many hours, and most share the GPU with any run in progress.
  Give the user the exact command instead.
- **Keep the existing protocol comparable.** Don't change behaviour under `configs/default.yaml` (Part 2) or
  `configs/part1.yaml` (Part 1); add a new config that `extends:` the part's config, and new registry entries
  instead. Work on a branch.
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

- Command line: `wsbench/cli.py` (shared commands and `part2`; `part1` is routed to `wsbench/part1/cli.py`).
- Part 2 harness (host): `wsbench/` (`runner.py` attempts, `turns.py` turn loop, `worker.py`
  forward passes, `targets.py` models, `prompts.py` task text, `activity.py` audit, `benchmarks.py` data).
- Sandbox side: `sandbox/` (Dockerfiles, proxy allowlist, `wsb/kernel.py`, task templates).
- Part 1: `wsbench/part1/`, `configs/part1.yaml`, `sandbox/Dockerfile.part1`, `sandbox/TASK_PART1_TEMPLATE.md`,
  `sandbox/wsb/forensics_kernel.py`, `tests/test_part1.py`, `notebooks/train_part1_t4.ipynb`.
- Configs: `configs/`.
