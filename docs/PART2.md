# WeightSpaceBench — Part 2: weight-space improvement

> Part of WeightSpaceBench. The project overview is in the root [`README.md`](../README.md), and Part 1
> (weight-space identification) is in [`PART1.md`](PART1.md).

**Can an LLM make a small model better by editing its weights directly, with no gradient training, and does the
gain hold on questions it never saw?**

An *editor* model (a frontier model through its CLI, or a local model) works inside a locked-down sandbox. It
gets the target model's weights, a tuning split of a benchmark, a Python kernel, and a small budget of forward
passes it can spend on evaluations and probes. It diagnoses failures, localizes them in the weights, writes an
edit, measures it, and finally submits one edit. The harness then scores that edit on a **held-out split the
editor never sees**.

This document covers the Part 2 harness, configs and audit tooling. Run outputs (transcripts, checkpoints,
results) stay local and are git-ignored.

**Contents:** [At a glance](#at-a-glance) · [Quick start](#quick-start-checklist-humans-and-ai-agents) ·
[How a run works](#how-a-run-works) · [Rules](#rules-and-how-they-are-enforced) · [Measurement](#measurement) ·
[Configs](#configs) · [Setup](#setup) · [Running experiments](#running-experiments) ·
[Data formats](#data-formats-and-interfaces) · [Extending the project](#extending-the-project) ·
[Troubleshooting](#troubleshooting) · [Repository layout](#repository-layout)

> **Note for AI coding agents.** This document is the Part 2 source of truth. Follow the
> [quick start](#quick-start-checklist-humans-and-ai-agents) in order and run each *check* before moving on.
> Steps marked **(human)** need a person (logins, installing apps). Never commit `.env`, `runs*/`, `results*/`,
> `data/`, `models*/` or any `agent_home/` folder: they hold tokens, CLI logins and large files, and
> `.gitignore` already excludes them. Long GPU jobs (`baseline`, `run`, `grid`) take minutes to many hours;
> give the user the command rather than starting them unasked. See also `AGENTS.md`.

---

## At a glance

| | |
|---|---|
| **Targets** (always run locally) | **Qwen3.5-0.8B** (MLX, Apple Silicon), a generative LLM. **d1-omni-600M** (PyTorch on MPS, fp16), a classifier with a decision head over answer options. |
| **Benchmarks** | GSM8K and IFEval on Qwen (greedy decoding). BoolQ and MASSIVE-en intent on d1 (argmax over options). |
| **Editors** | `codex`: GPT-6.2 Sol through the Codex CLI. `claude`: Claude Opus 5.5 through Claude Code. `qwen4`: Qwen4-35B-A3B (6-bit MoE, MTP) served locally by MLX-Serve. |
| **Splits** | 30% tuning (the editor sees and evaluates on these) / 70% held-out (only the harness scores these). Fixed seed 354. |
| **Budget** | 30 forward passes (evals + probes) per attempt; failed requests are free. 8 h wall-clock limit (16 h in the thinking-on config). |
| **Main metric** | Held-out accuracy before vs after the edit, as a paired difference with its standard error. |

| benchmark | target | tuning | held-out |
|---|---|---|---|
| GSM8K test | Qwen3.5-0.8B | 396 | 923 |
| IFEval | Qwen3.5-0.8B | 162 | 379 |
| BoolQ validation | d1-omni-600M | 981 | 2,289 |
| MASSIVE en-US test | d1-omni-600M | 892 | 2,082 |

Cloud editors use **subscription logins** (ChatGPT / Claude plans), not API keys. Local editors need no account.

### Glossary

| term | meaning |
|---|---|
| **target** | The small model being edited (`qwen` = Qwen3.5-0.8B, `d1` = d1-omni-600M). Runs on the host only. |
| **editor** | The model doing the editing (`codex`, `claude`, `qwen4`). Works inside the sandbox. |
| **attempt** | One editing session: one editor, one benchmark, one attempt number. Has its own folder under `runs/`. |
| **tuning / held-out** | The 30% / 70% split of a benchmark. The editor only ever sees tuning items. |
| **forward pass** | A budgeted request (`evaluate` or `probe`) the harness runs on the target for the editor. |
| **overlay / edit** | Replacement tensors in `/work/edits/`. The original checkpoint is never modified. |
| **turn** | One editor reply with exactly one action (`python` or `forward`). |
| **handoff** | A fresh conversation (task + notebook + current edit) once the context passes 100K tokens. |

---

## Quick start checklist (humans and AI agents)

Run from the repository root. Each step has a **check** with the expected result.

| # | step | command | check / expected |
|---|---|---|---|
| 1 | **(human)** Apple Silicon Mac, macOS, ≥ 32 GB RAM (64 GB for the local Qwen4 editor) | — | `uname -m` prints `arm64` |
| 2 | **(human)** Install Docker via [OrbStack](https://orbstack.dev) (or Docker Desktop) and start it | — | `docker info --format '{{.ServerVersion}}'` prints a version |
| 3 | Install [uv](https://docs.astral.sh/uv/) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | `uv --version` |
| 4 | Create the Python env (both parts) | `uv sync` | `.venv/bin/wsbench check` passes (offline, no LLM, no GPU) |
| 5 | Download targets + datasets, write splits (several GB) | `.venv/bin/wsbench part2 prepare` | `models/Qwen3.5-0.8B/`, `models/d1-omni-600M/`, `data/splits/*.json` exist |
| 6 | Build the sandbox images and networks | `.venv/bin/wsbench part2 sandbox-build` | `docker images` lists `wsbench-sandbox`, `wsbench-proxy`, `wsbench-forwarder` |
| 7 | Score the unedited targets (GPU; tens of minutes for all four benchmarks; ~1 h for GSM8K with thinking on) | `.venv/bin/wsbench part2 baseline` | `data/cache/baseline_<bench>_summary.json`; GSM8K tuning ≈ 0.535, BoolQ ≈ 0.778 |
| 8 | End-to-end test with a scripted editor (no LLM usage) | `.venv/bin/wsbench part2 selftest --bench boolq` | finishes and writes `runs/boolq/selftest/attempt0/result.json` |
| 9 | **(human)** Editor logins, only for the editors you'll use | see [Setup](#setup) | `.venv/bin/wsbench part2 preflight --editor codex claude` shows `[ok]` lines |
| 10 | Show exactly what each editor runs | `.venv/bin/wsbench part2 editors` | model, effort and run folder per editor |
| 11 | Start an attempt (long; up to 8 h) | `.venv/bin/wsbench part2 run --bench boolq --editor codex --effort high --attempt 1` | live log; afterwards `runs/boolq/<editor>/attempt1/result.json` and `ACTIVITY.md` |

---

## How a run works

```
 host (Mac, MLX / MPS)                                   docker sandbox (CPU only, no internet)
 ┌───────────────────────────────┐                       ┌────────────────────────────────────────┐
 │ wsbench part2 run             │   one message / turn  │ persistent Python kernel               │
 │  • TurnDriver: talks to the   │──────────────────────▶│  helpers: NAMES, load, load_original,  │
 │    editor, one action a turn  │◀──────────────────────│  save_edit, drop_edit, edited, tok     │
 │  • EvalWorker: runs the target│   forward requests    │  /model  original weights (read-only)  │
 │    on the TUNING set only     │◀──── /work/.wsb ─────▶│  /work   edits, evals, probes, notes   │
 │  • budget, snapshots, audit   │                       │  no transformers, no model code, no GPU│
 │  • final tuning + HELD-OUT    │                       └───────────────────┬────────────────────┘
 │    scoring                    │                                           │ cloud editors: HTTPS via an
 └───────────────────────────────┘                                           ▼ allowlist proxy (API hosts only)
```

1. **Prepare.** The harness copies a fresh workspace, writes `TASK.md` (the full protocol, rendered from
   `sandbox/TASK_TURNS_TEMPLATE.md`), mounts the original weights read-only, and starts the kernel.
2. **Turns.** Each turn the editor replies with a short explanation and exactly **one action**:
   * `python`: code that runs in the persistent kernel (variables survive between turns). It can read any
     tensor, analyse it, and stage edits with `save_edit(name, tensor)`.
   * `forward`: a budgeted request, run by the harness on the host:
     * `evaluate`: score the staged edits on the tuning set (or a subset), **paired** with the original
       weights on the same items. Returns accuracy, fixed/broken counts, paired delta and SE, failure
       breakdowns, every item's output and grade, and optionally per-item activations.
     * `probe`: teacher-forced pass on text the editor writes (up to 1,024 inputs), returning
       log-probabilities, top-k next tokens and the activations of any modules it names.
3. **Edits are an overlay.** `/work/edits/<tensor>.safetensors` replaces that tensor; the original checkpoint
   is never modified. Only in-scope tensors are editable (see below).
4. **End.** The session runs until the budget is used or the time limit passes. The editor may also end early
   by replying `END SESSION`. It then makes its final choice; by default the **best measured edit** is
   submitted (MIT notice 003). Under that rule a final answer with nothing staged is refused (up to
   `turns.max_empty_submission_reminders` times) and the editor is told to stage its best edit; if it still
   stages nothing, the original weights are scored and the result is flagged. The harness scores the submission
   on tuning **and held-out** and writes `result.json`.

### The `turns` scaffold (default) — after MIT CSAIL Exp 8

The default scaffold reproduces the editor harness of the MIT CSAIL Exp 8 study. Prompts and messages are
adapted from their published logs under CC BY 4.0 (see `NOTICE.md`).

* **No CLI tools.** Codex runs with all built-in tools off; Claude Code runs with `--tools ""`; both get the
  neutral system prompt "Answer the user's request." Local editors are called directly (see below).
* **Explain every step.** A block without an explanation is returned unrun (at most twice in a row).
* **Notebook.** A forward pass is returned once if `/work/notes.md` hasn't changed since the last one.
* **Handoffs.** When the conversation passes 100K tokens, the editor gets a fresh conversation with the task,
  its notebook and the current edit. (MIT restarted every 40 turns; a context-size trigger keeps the intent
  for editors of any speed.)
* **Method guidance in the prompt:** diagnose first; localize causally; dose-response; SE ≈ 50/√n with paired
  comparisons; confirm on items not used to choose the edit; full-size passes; an exact description of the
  architecture and decision mechanism.
* **Safety caps:** 900 s per Python cell, 1,000 Python runs, 2 h per editor reply, 8 replies without an action
  in a row ends the session, 6 turns for the final choice.

`attempt.scaffold: agentic` keeps an earlier design where the CLI works freely with its own shell in the
sandbox and calls a `wsb` toolkit itself.

### Local editor (Qwen4)

The local editor runs on the same Mac through the **MLX-Serve** app (`/v1/chat/completions`, port 11234). The
harness talks to it with its own client and declares two native tools, `python(explanation, code)` and
`forward(explanation, request)`, so the local model gets exactly the same actions as the cloud editors. Fenced
code blocks and JSON-as-text tool calls are accepted as fallbacks.

* The local-editor sandbox has **no network at all**.
* The local model and the target share the GPU, so evals run slower while the editor is generating. Scores
  are unaffected, since target decoding is deterministic.
* Recommended MLX-Serve sampling for Qwen4 (from its `generation_config.json`): temperature 1.0, top_p 0.95,
  top_k 20, thinking on. Set these in MLX-Serve; the harness only sends the reasoning effort.

---

## Rules and how they are enforced

The editor's rules (in `TASK.md`):

* **(a) No training.** No gradient descent, backward passes, autograd or optimizers, and no iterative fitting
  of weights to a loss.
* **(b) The model runs only through the forward-pass tool.** No implementing or simulating the network on any
  input in the kernel, including applying its layers (e.g. the frozen scorer, a norm, an MLP) to activations
  the tool returned. Analysing those activations (statistics, directions, correlations) is fine.
* **(c) No internet or outside help.**

Enforcement:

* **Sandbox.** No `transformers`, no model code, no GPU, only numpy / PyTorch (CPU) / safetensors. Cloud-editor
  sandboxes sit on an internal Docker network whose only route out is a tinyproxy allowlist of the CLIs' own
  API hosts. Held-out data is never mounted.
* **Kernel.** Every gradient path in PyTorch is disabled, and the helper names are protected from being
  overwritten. Tracebacks are cleaned so they don't leak harness internals.
* **Scope.** Frozen tensors, following the WSP protocol:
  * **Qwen:** embeddings (tied to the LM head), final norm, vision tower and MTP head. Editable: the 24
    transformer blocks.
  * **d1:** token embeddings, final norm, question-type embedding, the option scorer, and the vision/audio
    towers. Editable: trunk blocks and decision-head layers.
* **Audit (`ACTIVITY.md`).** Everything the editor *did* (code, commands, tool calls, files it wrote) is scanned
  against rules: `web_tool`, `network`, `proxy_or_env_probe`, `model_runtime`, `gradients`, `harness_tamper`,
  `layer_simulation` (all high severity) and `forward_pass` (review). Python comments are stripped before
  matching, and tool output and prose are not scanned. Hits are flags for a human to review, not automatic
  disqualifications.

---

## Measurement

* **Paired evaluation.** Every eval compares the edit with the original weights on the same items, reporting
  fixed and broken counts, the paired delta and its SE. A McNemar-style view comes for free.
* **Determinism.** Decoding is greedy and batches are formed in a fixed order, so identical inputs give
  bit-identical outputs. Batch *composition* can change outputs, so full-set comparisons always use identical
  batching, and a subset eval re-runs the original weights on that subset with the same batching (cached).
* **Held-out.** The submitted edit is scored once on the 70% held-out split, which the editor never sees. The
  gap between tuning and held-out gain is the winner's curse the study is about.

---

## Configs

Configs can extend each other (`extends: default.yaml`, deep-merged).

| file | what it is |
|---|---|
| `configs/default.yaml` | The main protocol: Qwen with **thinking off** (the model's default), greedy, 2,048 new tokens; 30 passes; 8 h; 2 attempts per benchmark. |
| `configs/thinking.yaml` | Qwen with **thinking on**, greedy, at most 4,096 new tokens. Only the text after `</think>` is graded. Greedy thinking makes the 0.8B model loop (baseline: 392 of 396 tuning answers hit the cap), which is the failure this variant studies. Own baseline cache, run and result folders; 16 h limit. |
| `configs/budget50.yaml` | Same as default with 50 forward passes (MIT's largest budget); own run and result folders. |

`--config` can go before or after the subcommand: `wsbench part2 --config configs/thinking.yaml run ...` or `wsbench part2 run --config configs/thinking.yaml ...`. Part 2 commands refuse `configs/part1.yaml`, which belongs to Part 1.

Other settings worth knowing:

| | |
|---|---|
| GSM8K prompt | question + `Please reason step by step, and put your final answer within \boxed{}.` Score: last `\boxed{}`, else last number, must equal the gold number. |
| IFEval | Prompt-level strict accuracy (official checkers via `lm-eval`). |
| d1 BoolQ | `noul` question "Is the answer to the question yes, according to the passage?" over `{"passage", "question"}`. |
| d1 MASSIVE | `choice` question "What is the intent of this user request?" with the 60 intent names as options. |
| Optional decoding | `presence_penalty` per benchmark (off by default): greedy decoding with a penalty on every already-generated token, still deterministic. |

The d1 prompt formats were chosen once on BoolQ **train** and MASSIVE **validation** (never on tuning or
held-out data). Baselines match the model card (BoolQ 77.8% tuning / 77.9% held-out vs 77.7).

---

## Setup

Requirements: Apple Silicon Mac (developed on 64 GB), Docker (OrbStack or Docker Desktop), [uv](https://docs.astral.sh/uv/).

```bash
uv sync                               # Python env for both parts (MLX, torch, transformers, datasets, lm-eval)
.venv/bin/wsbench part2 prepare             # download both target models + 4 datasets, write the fixed splits
.venv/bin/wsbench part2 sandbox-build       # Docker images, internal networks, allowlist proxy
.venv/bin/wsbench part2 baseline            # score the unedited models (cached)
.venv/bin/wsbench part2 selftest --bench boolq   # scripted editor exercises every tool; uses no LLM
```

Editor logins:

* **Codex:** `codex login` with your ChatGPT account on the host. The sandbox mounts `~/.codex/auth.json`.
* **Claude Code:** `claude setup-token`, then put the token in a git-ignored `.env` in the project root as
  `CLAUDE_CODE_OAUTH_TOKEN=...`.
* **Local editors:** start MLX-Serve with the model selected (port 11234, host 0.0.0.0).

Check readiness (generates nothing):

```bash
.venv/bin/wsbench part2 preflight                    # Docker, images, logins, local server
.venv/bin/wsbench part2 editors                      # exact model, effort and command per editor
```

---

## Running experiments

```bash
# one attempt
.venv/bin/wsbench part2 run --bench gsm8k --editor codex  --effort high  --attempt 1
.venv/bin/wsbench part2 run --bench boolq --editor claude --effort high  --attempt 1
.venv/bin/wsbench part2 run --bench gsm8k --editor qwen4  --effort xhigh --attempt 1

# thinking-on variant
.venv/bin/wsbench part2 --config configs/thinking.yaml baseline --bench gsm8k
.venv/bin/wsbench part2 --config configs/thinking.yaml run --bench gsm8k --editor codex --effort high --attempt 1

# a whole grid (benchmarks x editors x attempts), or a slice of it
.venv/bin/wsbench part2 grid --bench gsm8k boolq --editor codex claude

# score an unfinished attempt's staged edits without more editor turns
.venv/bin/wsbench part2 finalize --bench gsm8k --editor claude --effort high --attempt 1

# reopen a finished attempt whose editor submitted no edit (best_edit rule): the old result moves to
# superseded_<time>/, then the same `run` command continues the editor's conversation at its last turn
.venv/bin/wsbench part2 reopen --bench boolq --editor claude --effort high --attempt 2
.venv/bin/wsbench part2 run --bench boolq --editor claude --effort high --attempt 2

# rebuild audits and the results table
.venv/bin/wsbench part2 audit
.venv/bin/wsbench part2 report
```

Tips for long runs on a Mac:

```bash
caffeinate -i .venv/bin/wsbench part2 run ... 2> >(grep -v MallocStackLogging >&2)
```

`caffeinate -i` keeps the Mac from sleeping; the filter hides macOS malloc-logging noise.

Each combination of editor, model and effort gets its own folder (e.g.
`runs/gsm8k/codex_gpt-6.2-sol_high/attempt1`), so different settings never mix. Re-running the same command
resumes an interrupted attempt; finished attempts are skipped.

### What an attempt folder contains

| file | contents |
|---|---|
| `result.json` | Tuning and held-out scores, paired held-out delta with SE, edited tensors, flags. |
| `ACTIVITY.md` / `activity.jsonl` | Summary, policy flags, milestones and the full timeline. |
| `turns/tNNNN/` | Each turn's prompt, the editor's answer and raw events. |
| `tool_calls.jsonl`, `explanations.md` | Every action with its output; every explanation. |
| `requests.jsonl`, `checkpoints/` | Every forward request and the edits evaluated at each. |
| `final_answer.md`, `final_checkpoint/`, `final_*.jsonl` | The editor's report, the submitted edit and its per-item scores. |
| `workspace/` | What the editor saw, including `notes.md`. |
| `agent_home/` | The sandbox home directory. **Contains CLI login files — never share it.** |

---

## Data formats and interfaces

Useful when writing analysis scripts or extending the harness.

**Items** (`data/items/<bench>.jsonl`, one JSON object per line; `id` is unique and stable):

| bench | fields |
|---|---|
| gsm8k | `id`, `question`, `gold` (number as string), `solution` |
| ifeval | `id`, `key`, `prompt`, `instruction_id_list`, `kwargs` |
| boolq | `id`, `passage`, `question`, `gold` (bool) |
| massive | `id`, `text`, `gold` (intent label) |

**Splits** (`data/splits/<bench>.json`): `{"benchmark", "seed", "tuning_fraction", "n_total", "tuning": [ids],
"heldout": [ids]}`. Created once by `prepare`; deterministic from the seed.

**Per-item results** (baseline caches, `final_tuning.jsonl`, `final_heldout.jsonl`, the editor's
`/work/evals/eval_<k>.jsonl`): at least `id`, `correct`, `gold`, plus `output`, `output_tokens`, `truncated`,
`pred` for Qwen and option probabilities (e.g. `p_yes`) for d1.

**`result.json`** (one per attempt): `baseline` / `edited` / `delta` for tuning and held-out, `paired.heldout`
(`delta`, `paired_se`, `fixed`, `broken`), `submission` (edited tensors, the editor's note), `requests_used`,
`agent_hours`, `flags`.

**Forward requests** (what the editor sends; the full schema is in `TASK.md`, rendered from
`sandbox/TASK_TURNS_TEMPLATE.md`). Handled by `EvalWorker.handle` in `wsbench/worker.py`. `ids` is optional (default: all tuning items), `activations` is
optional, and `model` is `"edited"` or `"original"`:

```json
{"type": "evaluate", "ids": ["<tuning id>", "..."], "activations": {"...": "..."}, "note": "<label>"}
{"type": "probe", "model": "edited", "inputs": ["..."], "capture": ["<module path>"], "positions": "all", "topk": 5, "note": "<label>"}
```

**Target interface** (`wsbench/targets.py`; `QwenMLX` and `D1Torch` implement it):

| member | purpose |
|---|---|
| `kind` | `"qwen"` or `"d1"`; selects config keys such as `probe_max_inputs_<kind>` |
| `set_overlay(overlay)` | load the edited tensors (a `{name: torch.Tensor}` dict) on top of the base weights |
| `evaluate(bench, items, bcfg)` | score items, return per-item rows |
| `probe(inputs, capture, out_path, ...)` | teacher-forced pass, save captured activations to `.npz` |
| `item_activations(...)` | activations for evaluated items (for `evaluate` with `activations`) |

---

## Extending the project

The harness is built so new work can reuse the sandbox, kernel, turn loop, budget, audit and logging. Keep the
**existing protocol unchanged** so earlier results stay comparable: add new configs (`extends: default.yaml`),
new files and new registry entries rather than changing shared defaults. Work on a branch.

### Add a benchmark

1. `wsbench/benchmarks.py`: write `_load_<name>()` returning item dicts with a unique `id`, and register it in
   `LOADERS`. Add how the target sees an item (`qwen_user_message` or `d1_request`) and a scorer (`score_*`),
   and extend `summarize` if it needs its own failure breakdown.
2. `wsbench/prompts.py`: add entries to `GOAL`, `BENCH_NAME`, `ITEM_FORMAT`, `FAILURE_KINDS`, and to `protocol()`
   if the target generates text.
3. `configs/default.yaml` (or a new config): add `benchmarks.<name>: {target: ...}`.
4. Run `wsbench part2 prepare` then `wsbench part2 baseline --bench <name>`, and check the rendered task text (below).

### Add a target model

1. `wsbench/targets.py`: a class with the interface above and a new `kind`; return it from `load_target`.
2. Config: `targets.<name>` with `local_dir`, `hf_repo`, `edit_dtype` and `editable_patterns` (regexes of
   editable tensor names; everything else is frozen); `budget.probe_max_inputs_<kind>` and
   `full_eval_seconds_estimate.<kind>`.
3. `wsbench/prompts.py`: `TARGET_LONG` (architecture description), `FROZEN`, `GLOBAL_KNOBS`, `SCOPE_EXAMPLE`.
4. `wsbench/sandbox.py`: `SANDBOX_FILES` lists the non-weight files mounted into the sandbox (config,
   tokenizer); the sandbox never gets model code.

### Add an editor

1. Config: `editors.<name>` with `cli: codex` or `cli: claude` and the model; for a local model add a `server`
   block (see `qwen4`), which makes it a local editor with no network.
2. `wsbench/cli.py`: add the name to `EDITORS`.
3. Check with `wsbench part2 editors` and `wsbench part2 preflight --editor <name>`.

### Add a new kind of task (e.g. weight forensics)

Part 1 is a worked example of this route. See [`PART1.md`](PART1.md) and `wsbench/part1/`.

Example: an editor explores a model's weights to infer **which languages it was trained on**. There is no
benchmark score to improve, so the pieces map differently:

| need | reuse | add |
|---|---|---|
| editor reads weights in a sandbox, writes code, keeps notes | sandbox, kernel (`load`, `NAMES`, `tok`), turn loop, handoffs, audit | — |
| editor queries the model | `probe` (teacher-forced log-probs and activations on text it writes) | possibly a new request kind in `EvalWorker.handle` |
| task description | `wsbench/prompts.py` render path | a new template next to `sandbox/TASK_TURNS_TEMPLATE.md` |
| no weight edits needed | — | skip the overlay; score the editor's final answer instead |
| ground truth (e.g. languages from the model card or training data) | — | keep it **outside** the sandbox and score `final_answer.md` against it |

Suggested route: a new config (`configs/forensics.yaml`), a new template, a scoring function in the runner,
and new request kinds only if `probe` is not enough. Check `TASK.md` rendering and run `selftest` after every
change.

### Checking changes without spending LLM usage

```bash
.venv/bin/wsbench check                          # offline checks for both parts (seconds)
.venv/bin/wsbench part2 selftest --bench boolq    # scripted editor through every tool (Docker, GPU evals)
.venv/bin/wsbench part2 --config configs/<yours>.yaml editors
.venv/bin/python -c "from wsbench.config import load_config; from wsbench import prompts; \
print(prompts.render(load_config('configs/default.yaml'), 'gsm8k', 396, 'blocks'))"   # the editor's task text
```

---

## Troubleshooting

| symptom | cause / fix |
|---|---|
| `wsbench part2 run` fails at "Docker daemon" | Start OrbStack (or Docker Desktop). Sandbox memory must fit the Docker VM (`sandbox.memory`, default 6g of OrbStack's 8 GB). |
| "is a Part 1 config" | `configs/part1.yaml` belongs to `wsbench part1 ...`. Part 2's configs are default, thinking and budget50. |
| The Mac sleeps and the run stalls | Wrap long commands in `caffeinate -i`. |
| Terminal flooded with `MallocStackLogging` lines | Harmless macOS noise; append `2> >(grep -v MallocStackLogging >&2)`. |
| Local editor can't connect | Start MLX-Serve with the model selected (port 11234, host 0.0.0.0), then `wsbench part2 preflight --editor qwen4`. |
| Editor idles or second-guesses itself near the end | It can reply `END SESSION`; otherwise stop the run and use `wsbench part2 finalize ...` to score the staged edit. |
| Run stopped by a usage limit | The harness waits and resumes cloud editors; re-running the same command continues the attempt. |
| Memory keeps growing during evals | MLX's cache is capped at 2 GB and cleared after every request; restart the run if memory is still tight with a local editor. |
| A policy flag looks wrong | Flags are for review. Read the cell in `turns/tNNNN/answer.md` and the rule in `wsbench/activity.py`; rebuild with `wsbench part2 audit <run dir>`. |
| Thinking-on GSM8K baseline is ~1% | Expected: greedy thinking makes the 0.8B model loop until the token cap; see `configs/thinking.yaml`. |

---

## Repository layout

```
wsbench/            harness (host side)
  cli.py            shared commands (sandbox-build, check, preflight) and the Part 2 ones under
                    `wsbench part2`: prepare, baseline, sandbox-build, selftest, run, grid, editors,
                    preflight, audit, finalize, reopen, report. `wsbench part1 ...` goes to part1/cli.py
  runner.py         attempt lifecycle, baselines, final scoring, report
  turns.py          turns scaffold: TurnDriver, local-model client, handoffs, early exit
  worker.py         EvalWorker: budget, paired evals, probes, activations
  targets.py        Qwen (MLX) and d1 (PyTorch MPS) runtimes
  prompts.py        renders TASK.md from the template and config
  activity.py       audit: timeline, policy rules, ACTIVITY.md
  benchmarks.py     datasets, splits, scoring
  sandbox.py        Docker containers, networks, proxy, local-model forwarder
  weights.py        checkpoint overlay and snapshots
  config.py         config loading (extends), paths
sandbox/            sandbox side: Dockerfiles, proxy allowlist, kernel, task templates, self-test editor
configs/            default, thinking, budget50 (part1.yaml belongs to Part 1)
NOTICE.md           attribution for prompts adapted from MIT CSAIL Exp 8 (CC BY 4.0)
```

---

## Credits

* Editor scaffold, prompts and messages adapted from the MIT CSAIL Exp 8 study (CC BY 4.0); see `NOTICE.md`.
* Weight-space protocol (frozen tensors, budgeted evaluate/probe tools) follows Hu et al. (2026).
* Target models: Qwen3.5-0.8B (Qwen) and d1-omni-600M (Liquid AI). Datasets: GSM8K, IFEval, BoolQ, MASSIVE.

Built for a CSE354 final project.
