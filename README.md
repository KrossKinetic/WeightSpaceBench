# WeightSpaceBench — Part 2: weight-space improvement

Can an LLM raise a small model's benchmark score by editing its weights directly, with no gradient training,
and does the gain hold on questions it never saw?

* **Targets (run locally, never in the cloud):** Qwen3.5-0.8B via MLX on Apple Silicon; d1-omni-600M via
  PyTorch on MPS (fp16, per its model card).
* **Benchmarks:** GSM8K and IFEval (Qwen, greedy decoding); BoolQ and MASSIVE-en intent (d1-omni, argmax).
* **Editors:**
  * `codex`: GPT-6.2 Sol through the **Codex CLI**.
  * `claude`: Claude Opus 5.5 through the **Claude Code CLI**.
  * `inkling`: **Inkling 2 Mini** (8-bit MLX), served on this Mac by the **MLX-Serve** app and driven by the
    same Codex CLI agent loop as GPT, so only the model differs.

  The two cloud editors use subscription logins. ChatGPT Plus and Claude Pro don't include API access, and
  none is needed.
* **Splits:** 30% tuning (the editor sees and evaluates on these) / 70% held-out (only the harness ever
  scores these), fixed seed 354:

  | benchmark | target | tuning | held-out |
  |---|---|---|---|
  | GSM8K test | Qwen3.5-0.8B | 396 | 923 |
  | IFEval | Qwen3.5-0.8B | 162 | 379 |
  | BoolQ validation | d1-omni-600M | 981 | 2,289 |
  | MASSIVE en-US test | d1-omni-600M | 892 | 2,082 |

## Editor scaffold: `turns` (default), the MIT Exp 8 design

The default scaffold (`attempt.scaffold: turns`) reproduces the editor harness of the MIT CSAIL Exp 8 study. The
prompt and messages are adapted from their published logs under CC BY 4.0; see `NOTICE.md`.

* **No CLI tools.** Each turn, the editor CLI gets one message and replies with an explanation plus exactly
  one block:
  * Codex runs with all built-in tools switched off, as in their `codex_config.toml`.
  * Claude Code runs with `--tools ""`.
  * Both get the neutral system prompt "Answer the user's request."
* **Block types.**
  * A `python` block runs in a **persistent kernel** inside the sandbox. Variables survive between blocks.
    It has the helpers `NAMES`, `load`, `load_original`, `save_edit`, `drop_edit`, `edited` and `tok`; runs
    up to 900 s and 300 times; output is cut at 10,000 characters.
  * A `forward` block is a budgeted request:
    * `evaluate`: paired with the original weights on the same items. Optionally it saves **activations for
      every evaluated item**: the states at the option markers for d1, and the residual stream and MLP
      neurons at the last prompt token and averaged over the answer for Qwen.
    * `probe`: teacher-forced, up to 1,024 inputs, on the original or the edited model.
* **The harness enforces:**
  * "EXPLAIN EVERY STEP": a block without an explanation is returned unrun, at most twice in a row.
  * Notes: a forward block is returned once if `/work/notes.md` hasn't changed since the last pass.
  * **Handoffs:** a fresh conversation every 40 turns, carrying the task, the notebook and the current edit.
  * The session **continues until the budget is used** (or the 8-hour limit). Replying without a block
    doesn't end it.
  * The final choice: by default the best measured edit is submitted (MIT notice 003, `submission_rule`).
* **The prompt** carries their method guidance: diagnose first; localize causally (activation size isn't
  influence); dose-response; the SE ≈ 50/√n rule with paired comparisons; confirm on items not used to choose
  the edit; use full-size passes; strengths large enough to matter. It also gives an exact description of the
  architecture and decision mechanism.
* **Logs** follow their layout:
  * `turns/tNNNN/{prompt.txt,answer.md,events.jsonl}`
  * `tool_calls.jsonl`
  * `explanations.md`
  * `final_answer.md`
  * `state.json`
* `attempt.scaffold: agentic` keeps the earlier design, where the CLI works freely with its own shell in the
  sandbox and calls `wsb` itself.

## How it works

```
 host (your Mac, MPS/MLX)                                docker sandbox (CPU only, no internet)
 ┌──────────────────────────────┐   files in /work/.wsb   ┌───────────────────────────────────────┐
 │ wsbench run / grid           │◀──── requests/*.json ───│ codex exec  |  claude -p              │
 │  • EvalWorker: runs target   │───── responses/*.json ─▶│  + `wsb` toolkit (read/write tensors, │
 │    model on tuning set only  │                         │    evaluate, probe, submit)           │
 │  • budget counter, snapshots │                         │  /model  original weights (read-only) │
 │  • final tuning+held-out     │                         │  /work   workspace (edits, evals, ...)│
 │    scoring, audit            │                         └──────────────┬────────────────────────┘
 └──────────────────────────────┘                                        │ HTTPS via allowlist proxy
                                                                         ▼  (only the CLIs' own API hosts)
```

* The editor never has the target model's runtime: the sandbox has no `transformers`, no model code and no
  GPU, only numpy, PyTorch (CPU) and safetensors for analyzing weights. The model runs only through two
  budgeted tools, as in Hu et al. (2026):
  * `wsb.evaluate(ids=None)`: greedy/argmax scoring of the staged edits on the tuning set (or a subset).
    It returns accuracy, a paired comparison with the original weights (fixed/broken items, delta, SE),
    and failure breakdowns (truncation, unboxed answers, IFEval instruction types, BoolQ yes-bias,
    MASSIVE confusions). It also writes **every tuning item's output, extracted answer and grade** to
    `/work/evals/eval_<n>.jsonl`.
  * `wsb.probe(inputs, capture=[...])`: teacher-forced log-probabilities, top-k next tokens, and the
    activations of any modules you name (inputs and outputs), on text the editor writes itself.
* **Clock (information only):** every `wsb` response, including `status.json`, starts with a line like
  `elapsed 0:46 of 8:00 · requests 5/30 used (25 left) · one full tuning eval takes about 20 s`. The eval
  time is measured during the attempt. The task text tells the editor to alternate analysis with
  experiments, that unused requests don't help, and that keeping the original weights is still a valid
  outcome. This text was finalized after a pilot Inkling run that analyzed for 45+ minutes without
  evaluating, and it is identical for all editors.
* **Budget:** 30 successful requests per attempt (eval and probe share it, and failed requests are free).
  The counter, the request log and a snapshot of the edits at every request live *outside* the mounted
  workspace.
* **Edits** are an overlay: `/work/edits/<tensor name>.safetensors` replaces that tensor, and the original
  checkpoint is never modified. Frozen tensors, following the WSP protocol:
  * **Qwen:** embeddings (tied to the LM head), final norm, vision tower and MTP head. Editable: the 24
    transformer blocks.
  * **d1-omni:** token embeddings, final norm, question-type embedding, the option scorer (its output
    layer) and the vision/audio towers. Editable: trunk blocks and decision-head layers.
* **Final checkpoint:** the editor calls `wsb.submit("current" | "original" | <request number>)`. Keeping
  the original is allowed. Without a submission, the edits staged at exit are used. The harness then scores
  that checkpoint on tuning **and held-out** and writes `runs/<bench>/<editor>/attempt<k>/result.json`.
* **Isolation:** the sandbox sits on an internal Docker network. Its only route out is a tinyproxy
  allowlist of the editors' API hosts, so it can't reach Hugging Face, GitHub, PyPI or anything else, and
  the held-out data is never mounted. Web search/fetch tools are disabled in both CLIs, and subagents are
  off in both for parity (configurable).
* **Audit:** after each attempt, transcripts and any `.py` files the editor wrote are scanned for
  autograd/optimizer use, `transformers` imports, download attempts and hand-written forward passes. Hits
  are flags for you to review in `result.json`, not automatic disqualifications. The editor's task
  statement is in `sandbox/TASK_TEMPLATE.md`. It forbids gradient training and running the model outside
  the tools.
* **Resumable:** if an editor stops before submitting (for example because it hit the subscription usage
  limit), the harness resumes the same CLI session, waiting 30 minutes first if it detects a usage-limit
  message. If the harness itself is interrupted, re-running the same command continues the attempt, and
  finished attempts are skipped.

## Settings that matter (configs/default.yaml)

| | |
|---|---|
| Qwen decoding | chat template, **thinking off** (the model's default mode), greedy, `max_new_tokens=2048`, batch 64. With thinking on and greedy decoding, the 0.8B model hit a 4096-token cap on 64 of 64 GSM8K questions in a test, so a full eval would take hours. Set `enable_thinking: true` if you want that regime. |
| GSM8K prompt | question + `Please reason step by step, and put your final answer within \boxed{}.` Score: last `\boxed{}`, else last number, must equal the gold number. |
| IFEval | prompt-level strict accuracy (official checkers via `lm-eval`). Loose and instruction-level accuracy are also recorded. |
| d1 BoolQ | `noul` question "Is the answer to the question yes, according to the passage?" over state `{"passage", "question"}`. |
| d1 MASSIVE | `choice` question "What is the intent of this user request?" over the request text, with the 60 intent names as options. |
| Editors | `gpt-6.2-sol` with `model_reasoning_effort=max`; `claude-opus-5-5` with `--effort max` |
| Attempt limits | 30 requests, 8 h wall clock, 2 attempts per benchmark per editor |

The d1 prompt formats were chosen once, on the BoolQ **train** split and the MASSIVE **validation** split
(never on tuning or held-out data). Baselines measured with them are close to the model card: BoolQ
77.8% tuning / 77.9% held-out vs 77.7 on the card.

## Setup (once)

```bash
uv sync                               # Python env (MLX, torch, transformers, datasets, lm-eval)
.venv/bin/wsbench prepare             # download both models + 4 datasets, write the fixed splits
.venv/bin/wsbench sandbox-build       # Docker (OrbStack) images, internal network, allowlist proxy
.venv/bin/wsbench baseline            # score the unedited models (cached in data/cache)
```

Editor logins (subscriptions, not API keys):

* **Codex:** run `codex login` with your ChatGPT account on the host. The sandbox mounts `~/.codex/auth.json`.
* **Claude Code:** run `claude setup-token` on the host and put the token it prints in a git-ignored
  `.env` file in the project root as `CLAUDE_CODE_OAUTH_TOKEN=...` (or export it).

### Local editor: Inkling 2 Mini via MLX-Serve

1. In MLX-Serve, select `ddalcu/Inkling-2-Mini-MLX-8bit` and press **Start Server**. The harness expects
   port 11234 on host `0.0.0.0`, which are your current MLX-Serve settings.
2. Recommended: raise MLX-Serve's **request timeout** (currently 300 s). A long thinking turn at `xhigh`
   on local hardware can exceed 5 minutes, and the server would cut it off.
3. Run `.venv/bin/wsbench preflight --editor inkling`. It checks that MLX-Serve lists the model, that the
   sandbox can reach it through the forwarder, and that the sandbox has no internet. It generates nothing.

How it is isolated:
* Inkling sandboxes run on their own internal Docker network, `wsbench-local`. The only thing reachable
  there is `wsbench-mlxserve`, a socat forwarder to host port 11234. There is no internet and no proxy, and
  no OpenAI credentials are mounted.
* The forwarder runs only while an Inkling attempt is running. Claude and GPT sandboxes are never on that
  network, so they can't call local models.
* The activity log flags any command that touches the forwarder, port 11234 or `/v1/...` endpoints
  directly. For example, an editor trying to call a different model on MLX-Serve would be flagged.

Things to keep in mind when comparing results:
* Inkling and the target model share the Mac's GPU. Evals run slower while Inkling is generating, but the
  scores aren't affected, since target decoding is deterministic.
* MLX-Serve forces thinking on and temperature 1 for Inkling (its own generation settings).
* Codex has no built-in metadata for this model, so it uses its generic defaults. It prints a warning about
  this, which is expected.
* The reasoning effort (`xhigh`) is MLX-Serve's default for the model. Override it with `--effort`.
* The time limit and budget are the same as for the cloud editors: 8 h and 30 requests.

Check the pipeline without spending any LLM usage (a scripted editor exercises every tool):

```bash
.venv/bin/wsbench selftest --bench boolq
```

## Running experiments

`--editor` picks the CLI. The model and effort come from `configs/default.yaml`, and the defaults are
`claude` = **claude-opus-5-5 at `--effort max`** and `codex` = **gpt-6.2-sol at
`model_reasoning_effort=max`**. `wsbench editors` prints the exact command each one runs. Override per run
with `--model`/`--effort` (or `--claude-model`, `--codex-effort`, ... on `grid`). Each combination gets its
own run directory, such as `runs/boolq/claude_claude-opus-5-5_max/attempt1`, so different settings never
mix. Model and effort are also recorded in every `result.json` and in the report.

```bash
.venv/bin/wsbench editors                                           # show model/effort/command per editor
.venv/bin/wsbench run --bench boolq --editor claude --attempt 1     # one attempt (config defaults)
.venv/bin/wsbench run --bench boolq --editor claude --effort high --attempt 1   # same, at a different effort
.venv/bin/wsbench run --bench boolq --editor inkling --attempt 1    # local editor (start MLX-Serve first)
.venv/bin/wsbench preflight                                          # readiness check for all editors
.venv/bin/wsbench grid                                               # all 4 benchmarks x 3 editors x 2 attempts
.venv/bin/wsbench report                                             # results/results.md + results.csv
```

Each attempt directory `runs/<bench>/<editor>/attempt<k>/` holds:
* `transcript_*.jsonl`: the full CLI event streams.
* `requests.jsonl`: every tool request and its summary.
* `checkpoints/eval_<n>/`: the edits evaluated at each request.
* `final_checkpoint/`, `final_tuning.jsonl`, `final_heldout.jsonl`.
* `result.json`: scores, paired held-out delta with its SE, edit statistics and audit flags.
* `workspace/`: what the editor saw, including its `NOTES.md`.

The main result is **held-out accuracy before vs after the edit**.

### Reviewing what an editor did: `ACTIVITY.md`

Each attempt gets an `ACTIVITY.md`. It's rebuilt after every launch and at the end, and you can regenerate
it any time with `wsbench activity` (all runs) or `wsbench activity runs/<bench>/<editor>/attempt<k>`. It
contains:

* **Summary:** model, effort, launches, agent hours, counts of commands, file writes, evals and probes, the
  submission and the held-out result.
* **⚠ Policy flags:** every hit, with timestamp, rule and the offending snippet. The rules:
  * `web_tool`: web search or fetch
  * `network`: curl, wget, pip, git clone, HF downloads, sockets
  * `proxy_or_env_probe`: proxy variables, credential files, tokens, `os.environ`
  * `model_runtime`: importing transformers or mlx
  * `gradients`: `.backward`, autograd, `torch.optim`
  * `harness_tamper`: writing to or deleting `.wsb/` state
  * `forward_pass`: a broad "review" flag for code that looks like a hand-written forward pass

  The checks run on what the editor *did*: commands it ran, code it wrote, tools it called, and `.py` files
  left in its workspace. They don't run on tool output or on its prose, so reading `TASK.md` (which
  mentions curl) doesn't trigger them.
* **Milestones:** launches and resumes, every eval and probe with its paired result, rejected requests,
  the submission, exits and errors.
* **Full timeline:** every shell command with its exit code, every file write, edit and read, the
  editor's own messages, and every tool call, in time order.

`activity.jsonl` holds the same events in machine-readable form. Flag counts also go into `result.json`
and the report's flags column. The raw `transcript_*.jsonl` files and their `.times` sidecars (when each
event arrived) remain the ground truth.

Practical notes:
* Attempts on the same target run one after another, since one process owns the model. A full Qwen
  tuning eval takes about 3 to 5 minutes and a d1 eval about 15 seconds. The editor's own thinking time
  usually dominates.
* An attempt at maximum effort uses a lot of your subscription allowance. 16 attempts × up to 8 h each
  will run into usage windows, and the harness waits and resumes. Use `--bench`/`--editor` on `grid` to run
  a slice at a time.
* Determinism: decoding is greedy and batches are formed in a fixed id order, so the same items in the same
  batches give bit-identical outputs. Batch *composition* does matter, though. In a test, re-batching 16
  GSM8K questions changed the text of 12 of 16 answers and flipped 1 grade, with no edit at all. So:
  * Full-set comparisons (including final tuning and held-out scoring against the baseline) always use
    identical batching.
  * A subset eval re-runs the original weights on that subset with the same batching. This is free and
    cached, so the reported paired delta reflects only the edit.
