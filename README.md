# WeightSpaceBench — Part 2: weight-space improvement

**Can an LLM make a small model better by editing its weights directly, with no gradient training, and does the
gain hold on questions it never saw?**

An *editor* model (a frontier model through its CLI, or a local model) works inside a locked-down sandbox. It
gets the target model's weights, a tuning split of a benchmark, a Python kernel, and a small budget of forward
passes it can spend on evaluations and probes. It diagnoses failures, localizes them in the weights, writes an
edit, measures it, and finally submits one edit. The harness then scores that edit on a **held-out split the
editor never sees**.

This repository is the harness, the configs and the audit tooling. Run outputs (transcripts, checkpoints,
results) stay local and are git-ignored.

---

## At a glance

| | |
|---|---|
| **Targets** (always run locally) | **Qwen3.5-0.8B** (MLX, Apple Silicon), a generative LLM. **d1-omni-600M** (PyTorch on MPS, fp16), a classifier with a decision head over answer options. |
| **Benchmarks** | GSM8K and IFEval on Qwen (greedy decoding). BoolQ and MASSIVE-en intent on d1 (argmax over options). |
| **Editors** | `codex`: GPT-6.2 Sol through the Codex CLI. `claude`: Claude Opus 5.5 through Claude Code. `qwen4`: Qwen4-35B-A3B (6-bit MoE, MTP) served locally by MLX-Serve. `inkling`: Inkling 2 Mini (8-bit), also local. |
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

---

## How a run works

```
 host (Mac, MLX / MPS)                                   docker sandbox (CPU only, no internet)
 ┌───────────────────────────────┐                       ┌────────────────────────────────────────┐
 │ wsbench run                   │   one message / turn  │ persistent Python kernel               │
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
   submitted (MIT notice 003). The harness scores it on tuning **and held-out** and writes `result.json`.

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

### Local editors (Qwen4, Inkling)

Local editors run on the same Mac through the **MLX-Serve** app (`/v1/chat/completions`, port 11234). The
harness talks to it with its own client and declares two native tools, `python(explanation, code)` and
`forward(explanation, request)`, so local models get exactly the same actions as the cloud editors. Fenced
code blocks and JSON-as-text tool calls are accepted as fallbacks.

* Local-editor sandboxes have **no network at all**.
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

`--config` goes **before** the subcommand: `wsbench --config configs/thinking.yaml run ...`.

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

Requirements: Apple Silicon Mac (developed on 64 GB), Docker (OrbStack), [uv](https://docs.astral.sh/uv/).

```bash
uv sync                               # Python env (MLX, torch, transformers, datasets, lm-eval)
.venv/bin/wsbench prepare             # download both target models + 4 datasets, write the fixed splits
.venv/bin/wsbench sandbox-build       # Docker images, internal networks, allowlist proxy
.venv/bin/wsbench baseline            # score the unedited models (cached)
.venv/bin/wsbench selftest --bench boolq   # scripted editor exercises every tool; uses no LLM
```

Editor logins:

* **Codex:** `codex login` with your ChatGPT account on the host. The sandbox mounts `~/.codex/auth.json`.
* **Claude Code:** `claude setup-token`, then put the token in a git-ignored `.env` in the project root as
  `CLAUDE_CODE_OAUTH_TOKEN=...`.
* **Local editors:** start MLX-Serve with the model selected (port 11234, host 0.0.0.0).

Check readiness (generates nothing):

```bash
.venv/bin/wsbench preflight                    # Docker, images, logins, local server
.venv/bin/wsbench editors                      # exact model, effort and command per editor
```

---

## Running experiments

```bash
# one attempt
.venv/bin/wsbench run --bench gsm8k --editor codex  --effort high  --attempt 1
.venv/bin/wsbench run --bench boolq --editor claude --effort high  --attempt 1
.venv/bin/wsbench run --bench gsm8k --editor qwen4  --effort xhigh --attempt 1

# thinking-on variant
.venv/bin/wsbench --config configs/thinking.yaml baseline --bench gsm8k
.venv/bin/wsbench --config configs/thinking.yaml run --bench gsm8k --editor codex --effort high --attempt 1

# a whole grid (benchmarks x editors x attempts), or a slice of it
.venv/bin/wsbench grid --bench gsm8k boolq --editor codex claude

# score an unfinished attempt's staged edits without more editor turns
.venv/bin/wsbench finalize --bench gsm8k --editor claude --effort high --attempt 1

# rebuild audits and the results table
.venv/bin/wsbench activity
.venv/bin/wsbench report
```

Tips for long runs on a Mac:

```bash
caffeinate -i .venv/bin/wsbench run ... 2> >(grep -v MallocStackLogging >&2)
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

## Repository layout

```
wsbench/            harness (host side)
  cli.py            commands: prepare, baseline, sandbox-build, selftest, run, grid, editors,
                    preflight, activity, finalize, report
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
configs/            default, thinking, budget50
NOTICE.md           attribution for prompts adapted from MIT CSAIL Exp 8 (CC BY 4.0)
```

---

## Credits

* Editor scaffold, prompts and messages adapted from the MIT CSAIL Exp 8 study (CC BY 4.0); see `NOTICE.md`.
* Weight-space protocol (frozen tensors, budgeted evaluate/probe tools) follows Hu et al. (2026).
* Target models: Qwen3.5-0.8B (Qwen) and d1-omni-600M (Liquid AI). Datasets: GSM8K, IFEval, BoolQ, MASSIVE.

Built for a CSE354 final project.
