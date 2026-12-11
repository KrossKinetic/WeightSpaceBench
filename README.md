# WeightSpaceBench

**Can a frontier LLM read and improve another model's weights directly, without gradient training?**

WeightSpaceBench tests this in two parts. In both, an LLM works inside a locked-down sandbox with a persistent
Python kernel, and the harness audits every cell it runs.

| | Part 1: weight-space identification | Part 2: weight-space improvement |
|---|---|---|
| **Question** | From a small Transformer's middle blocks alone, can an LLM tell which language it was trained on and find its copying (induction) heads? | Can an LLM edit a small model's weights to raise its benchmark score, and does the gain hold on questions it never saw? |
| **Targets** | Four 4-layer, 6-head character-level Transformers trained from scratch on Python, Romaji, Pinyin and English | Qwen3.5-0.8B (GSM8K, IFEval) and d1-omni-600M (BoolQ, MASSIVE intent) |
| **What the LLM gets** | Stripped middle-block weights only. No embeddings, no output head, no forward passes | The full weights, a 30% tuning split and a budget of forward passes for evaluations and probes |
| **Scored on** | 4-way language accuracy, calibration (Brier), copying-head precision / recall / F1 against behavioral ground truth | Held-out (70%) accuracy before vs after the edit |
| **LLMs evaluated** | Claude Opus 5.5, Claude Fable 5.2 | Claude Opus 5.5, GPT-6.2 Sol, Qwen4-35B-A3B (local) |
| **Docs** | [`docs/PART1.md`](docs/PART1.md), [`docs/PART1_DISCUSSION.md`](docs/PART1_DISCUSSION.md) | [`docs/PART2.md`](docs/PART2.md) |
| **Commands** | `wsbench part1 ...` | `wsbench part2 ...` |

Each part's doc is its source of truth, with a quick start checklist, how a run works, rules and enforcement,
configs, data formats, troubleshooting and its own repository layout. Run outputs (transcripts, checkpoints,
results) stay local and are git-ignored.

> **Note for AI coding agents.** Read the doc for the part you are changing before changing anything, and see
> `AGENTS.md`. Never commit `.env`, `runs*/`, `results*/`, `data*/`, `models*/` or any `agent_home/` folder.
> Long jobs (`baseline`, `run`, `grid`, `finalize`, Part 2's `selftest`, training) take minutes to many hours;
> give the user the command rather than starting them unasked.

---

## Set up (both parts)

Requirements: Apple Silicon Mac, Docker ([OrbStack](https://orbstack.dev) or Docker Desktop),
[uv](https://docs.astral.sh/uv/).

```bash
uv sync                            # Python env for both parts
.venv/bin/wsbench check            # offline checks for both parts: no LLM, no GPU, no Docker (seconds)
.venv/bin/wsbench sandbox-build    # every sandbox image (Part 2's, and Part 1's on top of them)
.venv/bin/wsbench preflight        # Docker, images, logins and keys, and prepared targets for both parts
```

Credentials are the user's. Copy `.env.example` to a git-ignored `.env` and fill in only what you need, or use
`codex login` and `claude setup-token`.

Each part then prepares its own targets, and this is where the two differ:

* **Part 1 builds its targets.** `wsbench part1 build-corpora` on the Mac, then train the four models on a Colab
  T4 GPU with `notebooks/train_part1_t4.ipynb` and unzip its `part1_trained_models.zip` at the repo root. The
  notebook clones this private repository, so give it a GitHub token or copy the repo to Drive. Training on the
  Mac also works (`wsbench part1 train`, then `package`), but it is slower and its models are not bit-identical
  to the reported ones.
* **Part 2 downloads its targets.** `wsbench part2 prepare`, then `wsbench part2 baseline` (GPU).

`wsbench preflight` says which of these steps is still missing. Details are in each part's quick start.

---

## Run experiments

```bash
# Part 1: weight-space identification
.venv/bin/wsbench part1 run --target model_a --evaluator claude_opus --attempt 1
.venv/bin/wsbench part1 grid                   # 4 targets x 2 attempts, for claude_opus and claude_fable
.venv/bin/wsbench part1 audit
.venv/bin/wsbench part1 report
.venv/bin/wsbench part1 figures

# Part 2: weight-space improvement
.venv/bin/wsbench part2 run --bench boolq --editor claude --attempt 1
.venv/bin/wsbench part2 grid --bench gsm8k boolq --editor codex claude
.venv/bin/wsbench part2 audit
.venv/bin/wsbench part2 report
```

`wsbench part1 -h` and `wsbench part2 -h` list every command. `--config` may go before or after the subcommand.
Part 1 uses `configs/part1.yaml`. Part 2 uses `configs/default.yaml`, or its variants `thinking.yaml` and
`budget50.yaml`. Each part refuses the other's config. The older Part 2 forms without `part2` (`wsbench run ...`)
still work.

---

## Repository layout

```
wsbench/                 Part 2 harness (host side). See docs/PART2.md.
  cli.py                 shared commands (sandbox-build, check, preflight) and `wsbench part2 ...`.
                         `wsbench part1 ...` is routed to wsbench/part1/cli.py
  part1/                 Part 1 pipeline. See docs/PART1.md.
sandbox/                 sandbox side
  Dockerfile, TASK_TURNS_TEMPLATE.md, wsb/kernel.py, proxy/, forwarder/      Part 2
  Dockerfile.part1, TASK_PART1_TEMPLATE.md, wsb/forensics_kernel.py          Part 1
configs/                 default, thinking, budget50 (Part 2) and part1 (Part 1)
docs/                    PART1.md, PART1_DISCUSSION.md, PART2.md, proposal/
notebooks/               Part 1 Colab T4 training notebook
tests/                   Part 1 offline unit tests
.env.example             credential template
NOTICE.md                attribution for prompts and code adapted from MIT CSAIL (CC BY 4.0)
```

---

## Credits

* Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab. *Sparks of Weight-Space Programming.* MIT CSAIL blog,
  2026. Part 1 extends their Experiment 3 and Part 2 adapts the scaffold and prompts of their Experiment 8. See
  `NOTICE.md`.
* Hu et al. *Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations.*
  arXiv:2611.09382, 2026.
* Olsson et al. *In-context Learning and Induction Heads.* Transformer Circuits Thread, 2022.
* Target models: Qwen3.5-0.8B (Qwen) and d1-omni-600M (Liquid AI). Datasets: GSM8K, IFEval, BoolQ, MASSIVE.

Built for a CSE354 final project by Manas Singh (Part 2) and Jinyu Yang (Part 1).

---

Using an AI agent to set the project up? Point it here: [AGENTS.md](AGENTS.md)
