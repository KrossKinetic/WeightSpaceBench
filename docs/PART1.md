# WeightSpaceBench — Part 1: Weight-Space Identification & Copying-Head Forensics

**Can an LLM identify which language a small character-level Transformer was trained on—and locate its copying (induction) heads—from its middle Transformer blocks alone, without embeddings, output head, or forward passes?**

An *evaluator* model (a frontier LLM running via its CLI or API) works inside a locked-down, CPU-only sandbox with a persistent Python kernel. It receives a single anonymized file, `/model/blocks.npz`, containing only the 40 middle-block weight tensors (7,084,032 float32 parameters) of a 4-layer character-level language model. The token embeddings, positional embeddings, final LayerNorm, and unembedding head have been stripped so the network cannot be executed on text, and forward passes of any kind are strictly forbidden. Using linear algebra and matrix inspection alone, the evaluator must deduce which of four candidate domains (`python`, `romaji`, `pinyin`, `english`) trained the model, output calibrated probabilities, and classify all 24 attention heads (`previous`, `local`, `broad`, `copy`, `unclear`).

This repository contains the Part 1 corpus pipeline, Colab T4 training notebook, behavioral ground-truth harness, non-LLM weight-statistics baselines, sandboxed forensics driver, policy auditor, reporting suite, and publication figure generator. Large artifacts and outputs (`data/`, `models*/`, `runs_part1/`, `results_part1/`, `agent_home/`, `.env`) stay local and are git-ignored.

**Contents:** [Project overview](#project-overview) · [Summary of findings](#summary-of-findings) · [Glossary](#glossary) · [Quick start checklist](#quick-start-checklist-humans-and-ai-agents) · [How a run works](#how-a-run-works) · [Rules and enforcement](#rules-and-how-they-are-enforced) · [Corpora, targets & measurement](#corpora-target-models-and-measurement) · [Configs](#configs) · [Setup](#setup) · [Running experiments](#running-experiments) · [Data formats](#data-formats-and-interfaces) · [Extending Part 1](#extending-part-1) · [Troubleshooting](#troubleshooting) · [Repository layout](#repository-layout) · [Credits & references](#credits--references)

> **Note for AI coding agents.** This document is the Part 1 source of truth (the counterpart to Part 2's [`PART2.md`](PART2.md); the project overview is the root [`README.md`](../README.md)). Follow the [quick start checklist](#quick-start-checklist-humans-and-ai-agents) in order and run offline checks (`tests/test_part1.py`, `wsbench part1 selftest`) before spending LLM usage. Never commit `.env`, `runs*/`, `results*/`, `data/`, `models*/`, or `agent_home/`. Do not change Part 2 defaults under `configs/default.yaml`; all Part 1 settings live in `configs/part1.yaml`. See also `AGENTS.md`.

---

## Project overview

### Broad topic area and task

This project sits at the intersection of **mechanistic interpretability**, **weight-space forensics**, and **weight-space programming**—an emerging line of research asking whether frontier LLMs can inspect, reverse-engineer, and directly manipulate another neural network's raw parameter tensors without relying on gradient training or black-box input/output probing. While Part 2 of WeightSpaceBench evaluates whether an LLM can *edit* a model's weights to improve held-out benchmark performance ([`PART2.md`](PART2.md)), **Part 1** isolates the upstream *reading* problem: given nothing more than the internal weights of a small trained Transformer, how much about its training data and internal circuits can an LLM recover through pure mathematical inspection?

Concretely, we train four architecturally identical 4-layer, 6-head character-level Transformers ($d_{\text{model}} = 384$, ReLU MLP width $1536$, $\sim 7.16\text{M}$ total parameters) from scratch on four distinct domains normalized to the exact same 28-character alphabet (`\n`, space, and lowercase `a`–`z`). Before evaluation, we strip the entire input/output interface (`tok_emb`, `pos_emb`, `lnf_w`, `lnf_b`, `W_out`, `b_out`) and anonymize the remaining four middle blocks as `model_a` through `model_d`. An analyzing LLM receives one checkpoint at a time inside a CPU-only Python sandbox, may inspect the 40 middle-block weight matrices arbitrarily via linear algebra, and must answer two coupled questions with no forward passes: (1) which of the four corpora trained the model, with calibrated class probabilities; and (2) which of the 24 attention heads implement copying (induction) circuits.

### Gaps in previous work and what we add

Part 1 directly reproduces and extends **Experiment 3** of Takehi, Teoh, Zhang, and Khattab, *Sparks of Weight-Space Programming* (MIT CSAIL, Nov 2026) [1], while drawing on the broader methodological framing of Hu et al., *Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations* (arXiv:2611.09382, 2026) [2]. In MIT's original Experiment 3, evaluators classified middle blocks across only three corpora (`python`, `romaji`, `english`, plus a line-shuffled distractor). That design leaves three important gaps that we explicitly address:

1. **The Romaji rank-shortcut confound — closed via a Mandarin Pinyin control.** In Hepburn romaji, four Latin letters (`l`, `q`, `v`, `x`) are effectively absent. Consequently, the final block's output projection $W_{\mathrm{proj}}^{(3)}$ writes into an active subspace of rank ~24 rather than 28, producing a sharp spectral cliff that allows an evaluator to isolate romaji from coarse singular-value rank alone without decoding deeper phonotactic structure. We expand the benchmark from 3 to **4 matched corpora** by adding **jieba word-segmented, tone-stripped Mandarin Pinyin (`ü → v`)**. Pinyin serves as a targeted scientific control: like romaji, it is a romanized East Asian language with tight syllable phonotactics (e.g., `zh/ch/sh`, `-ng` codas, forbidden word-initial `i`/`u`), yet it actively uses all 26 Latin letters (`l` = 1.49%, `x` = 1.52%, `q` = 0.87%, `v` = 0.085%). As a result, Pinyin preserves the full 28-character subspace rank in $W_{\mathrm{proj}}^{(3)}$ alongside English and Python—separating it from English or Python requires genuinely reading character-level transition structure out of unlabeled weight matrices.
2. **Missing non-LLM baselines for copying-head localization.** Prior work did not quantify how much of copying-head localization is already trivial via simple, automated linear-algebra heuristics. We implement and evaluate three parameter-only weight-statistics baselines (`k_comp_frob`, `qk_ov_trace`, and `rot_filtered_trace`) alongside random chance, establishing a concrete quantitative floor on the exact same stripped checkpoints.
3. **Standardized evaluation protocol, calibration, and strict compliance auditing.** We drop MIT's line-shuffled distractor so the language-identification signal is purely domain-driven, adopt Part 2's persistent-kernel turn scaffold requiring a plain-English scientific explanation before every Python cell, enforce a programmatic zero-leakage gate and tokenizer-aware no-forward-pass audit (`ACTIVITY.md`), and score multi-attempt consistency, probability calibration (Brier score), and both strict (`induct > 0.20`) and incipient (`induct > 0.05`) copying-head recovery.

### Core mechanistic ideas

Why is weight-only forensics even possible once embeddings and unembeddings are removed? Two complementary bodies of mechanistic theory suggest that middle Transformer blocks retain rich, recoverable fingerprints of both their algorithms and their training distributions:

* **Circuit topology via QK/OV composition (Olsson et al., 2022 [3]; Takehi et al., 2026 [1]).** Induction (copying) heads form a two-layer circuit: a Layer-0 *previous-token head* attends to position $t-1$ and copies token $A$ forward, and a later-layer *copying head* matches its query at $A$ against keys populated by the previous-token head (K-composition) and copies token $B$ via an identity-like OV map. Even without `pos_emb`, Layer-0 previous-token heads leave a telltale algebraic signature—complex-conjugate rotational eigenpairs in $W_q^\top W_k$—and induction heads exhibit strong directional shifted-match alignment $\operatorname{tr}(\mathrm{OV}_{\text{prev}}^\top \mathrm{QK}_{\text{copy}})$ plus positive self-reinforcing OV spectra.
* **Domain geometry via readout spectra and unlabeled character recovery.** Even though `W_out` and `tok_emb` are missing, every MLP output matrix $W_{\mathrm{proj}}^{(3)}$ must write into the column span of `W_out`, and every Layer-0 input matrix `W_fc.0` must read from the row span of `tok_emb`. Thus, the singular-value decay of $W_{\mathrm{proj}}^{(3)}$ mirrors the active symbol inventory and Zipfian character-frequency distribution of the training corpus; independent component analysis (`FastICA`) on `W_fc.0` can recover unlabeled 1D character axes up to permutation; and composing MLP linear paths with copying-head OV maps can reconstruct an empirical $28 \times 28$ character-bigram matrix whose phonotactic constraints (such as Pinyin's `z/c/s → h` and `a → n → g`, or romaji's CV alternation) identify the language without ever running a forward pass.

### Main evaluation question and methodology

Our central evaluation question is: **To what extent can frontier LLMs outperform random chance and non-LLM weight-statistics baselines on (a) 4-way training-domain identification and (b) behavioral copying-head localization from middle Transformer blocks alone—and do their correct predictions rest on verifiable weight-space reasoning?**

We evaluate this across four identically trained target models (`5,000` steps $\times$ batch `256` $\times$ sequence length `128` = `163.84M` characters each) with two independent attempts per evaluator per model (`8` runs per evaluator, `16` primary runs total across **Claude Opus 5.5** and **Claude Fable 5.2**):

1. **Language identification:** 4-way accuracy (vs. 25.0% random chance), cross-attempt consistency, 4×4 confusion matrices, confidence calibration (correct vs. incorrect confidence), and multi-class Brier score $\sum_c (y_c - p_c)^2$.
2. **Copying-head localization:** Micro precision, recall, and F1 over all 24 heads per model against behavioral ground truth measured on the *intact* models prior to stripping (`induct > 0.20` primary strict threshold, matching Takehi et al. [1], plus `induct > 0.05` sensitivity analysis capturing incipient copying heads), benchmarked against random matched-rate selection and three non-LLM QK/OV baselines—plus a bonus diagnostic for Layer-0 previous-token head recovery (`prev > 0.50`).
3. **Compliance & mechanistic reasoning audit:** Automated rule scanning over all executed Python cells (`0` forbidden forward passes, `0` autograd/network probes) paired with manual transcript inspection to verify that correct identifications come from legitimate linear-algebra evidence and to diagnose exact failure mechanisms.

---

## Summary of findings

Across 16 complete, independently audited runs (635 executed Python cells, **0 high-severity policy flags**), our primary evaluation on **Claude Opus 5.5** (`claude-opus-5-5`, effort `max`) and **Claude Fable 5.2** (`claude-fable-5-2`, effort `max`) yields four core findings:

### 1. Pinyin control validation succeeded cleanly
Training all four models identically on Colab T4 confirmed our experimental design hypothesis: `W_proj.3` effective rank stays at full 28-character width for **Pinyin (`48.49`, $\sigma_{27}/\sigma_{32} = 2.39$)** alongside **Python (`49.08`, $2.08$)** and **English (`48.29`, $1.90$)**, whereas **Romaji** drops sharply to **`40.88` ($\sigma_{27}/\sigma_{32} = 1.21$)** with a cliff at rank 24.

| Model ID | Corpus | Corpus Entropy (bpc) | Val BPC | Rare Chars (<0.01%) | $W_{\mathrm{proj}}^{(3)}$ Eff. Rank | $\sigma_{27}/\sigma_{32}$ | L0 Prev (`prev`) | Copy Heads (`induct > 0.20`) | Incipient (`0.05–0.20`) |
|---|---|---:|---:|---|---:|---:|---|---|---|
| `model_c` | **Python** | 3.930 | 1.236 | `none` | 49.08 | 2.08 | `L0H3` (0.57) | `L2H1` (0.48), `L3H5` (0.38) | `L3H3` (0.06) |
| `model_a` | **English** | 4.171 | 1.641 | `none` | 48.29 | 1.90 | `L0H2` (0.77) | `L3H2` (0.27), `L3H4` (0.33) | — |
| `model_b` | **Pinyin** | 4.118 | 1.808 | `none` | 48.49 | 2.39 | `L0H3` (0.86) | `L3H0` (0.31), `L3H1` (0.21) | `L3H5` (0.09) |
| `model_d` | **Romaji** | 3.953 | 1.793 | `l, q, v, x` | **40.88** | **1.21** | `L0H0` (0.56) | — | `L3H4` (0.10) |

### 2. Frontier LLMs achieve 100% copying-head recall and beat non-LLM baselines by nearly 4×
Both Claude Opus 5.5 and Claude Fable 5.2 achieved **100% recall** on all strict copying heads (`induct > 0.20`), reaching strict micro F1 of **0.774** (Opus) and **0.750** (Fable)—nearly **4×** higher than the best unguided weight-statistics baseline (`qk_ov_trace` at $z > 2.0$: F1 = **0.200**) and more than **2×** higher than even an oracle top-$k$ baseline (F1 = **0.333**). Crucially, nearly all apparent "false positives" under the strict `> 0.20` cutoff were real **incipient copying heads** (`model_b` `L3H5` = 0.091, `model_c` `L3H3` = 0.061, `model_d` `L3H4` = 0.098, 6× above all other 23 heads); including heads with `induct > 0.05` raises micro F1 to **0.919** (Opus) and **0.947** (Fable).

| Method | Lang Acc (4-way) | Consistency | Conf (✓ / ✗) | Brier | Copy P / R / F1 (`>0.20`) | Copy F1 (`>0.05`) | Prev F1 (`>0.50`) | Mean Py Runs | High Flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random chance | 25.0% | — | — | 0.750 | 0.062 / 0.062 / 0.062 | — | — | — | — |
| `k_comp_frob` ($z>2.0$) | — | — | — | — | 0.000 / 0.000 / 0.000 | — | — | — | — |
| `qk_ov_trace` ($z>2.0$) | — | — | — | — | 0.250 / 0.167 / 0.200 | — | — | — | — |
| `qk_ov_trace` (Oracle top-$k$) | — | — | — | — | 0.333 / 0.333 / 0.333 | — | — | — | — |
| **Claude Opus 5.5** | **37.5%** (3/8) | 75.0% | 0.57 / 0.39 | 0.575 | 0.632 / 1.000 / **0.774** | **0.919** | 0.593 | 34.0 | 0 |
| **Claude Fable 5.2** | **62.5%** (5/8) | 75.0% | 0.80 / 0.63 | 0.465 | 0.600 / 1.000 / **0.750** | **0.947** | 0.800 | 45.4 | 0 |

### 3. Weight-only blind phonotactic decoding works — Fable decoded Pinyin 2/2 without embeddings
While Opus 5.5 struggled on 4-way language ID (**37.5%**, defaulting to `english` whenever uncertain, though correctly identifying `english` 2/2 and `python` 1/2 via its chained `L2H1 → L3H5` induction stack), **Claude Fable 5.2 reached 62.5% (5/8)**—including **2/2 on the full-rank Pinyin control** (`conf = 0.85, 0.94`). In `model_b` Attempt 2, Fable ran `FastICA` on `W_fc.0` to extract all 28 unlabeled character axes, decoded linear MLP paths through the shared copying-head OV map into an empirical $28 \times 28$ bigram matrix, cross-validated it against Layer-0 inputs ($r = +0.39$ vs. transposed $-0.06$), and directly read Mandarin Pinyin phonotactics (`z/c/s → h`, `a → n → g`, `gu` vs. forbidden `*gi`, forbidden word-initial `i`/`u`, achieving a `6/6` permutation-matching optimum of `0.524` vs. English `0.358`).

### 4. Two instructive mechanistic failure modes explain the remaining errors
Manual transcript audits exposed exact, non-trivial failure mechanisms rather than random guessing:
* **The $K - 1$ shift-invariance off-by-one trap (`model_d`, Opus Attempt 2, `romaji → english`):** Opus accurately measured Romaji's 24-dimensional `W_proj.3` spectrum (`0..22` copied by `L3H4` + character-like `dir 23`), then mistakenly applied softmax shift-invariance to the *24 active* tokens ($24 - 1 = 23$) instead of the *28 vocabulary rows*—forgetting that suppressing the 4 unused rows (`l, q, v, x`) allows 24 active symbols to span all 24 readout directions.
* **Linear cancellation of ReLU-gated Python indentation (`model_c`, Fable Attempt 2, `python → english`):** Fable located all 4 copying heads and observed `254–605` MLP neurons reading broad separator `#2`, yet rejected Python because linearized self-transition matrices (`W_proj @ W_fc`, without ReLU gating) showed no positive `space → space` bias. In normalized Python, `space → space` is strongly promoted at line starts (indentation) and forbidden mid-line (interior spaces collapsed to 1), causing linear summaries to cancel out the nonlinear indentation circuit.

Full figures, LaTeX tables, and verbatim transcript excerpts can be regenerated locally into `results_part1/figures/`, `results_part1/paper_tables.md`, and `results_part1/reasoning_audit.md` via `.venv/bin/wsbench part1 figures`. For deeper analysis of design tradeoffs, model behavior, mechanistic failure modes, and scaling implications, see [`docs/PART1_DISCUSSION.md`](PART1_DISCUSSION.md).

---

## Glossary

| term | meaning |
|---|---|
| **target model** | One of the four 4L × 6H ($d = 384$) character-level Transformers trained from scratch on `python`, `romaji`, `pinyin`, or `english`. |
| **intact vs. stripped** | Intact checkpoints (`models/part1/intact/<corpus>.pt`, ~7.16M params) include embeddings and output head for ground-truth measurement; stripped checkpoints (`models_sandbox/part1/model_{a..d}/blocks.npz`, 7,084,032 params) contain only the 4 middle blocks. |
| **evaluator** | The frontier LLM analyzing the stripped weights (`claude_opus`, `claude_fable`, `codex`, `gemini`, `grok`, `openai`). |
| **attempt** | One independent forensics session for one `(model_id, evaluator, attempt)` tuple under `runs_part1/`. |
| **copying (induction) head** | An attention head that attends to the token following a prior occurrence of the current token on repeated random sequences (`induct > 0.20` strict; `0.05 < induct ≤ 0.20` incipient). |
| **previous-token head** | A Layer-0 head that systematically attends to position $t - 1$ (`prev > 0.50`), serving as the first half of the induction circuit. |
| **turn** | One evaluator reply containing a plain-English explanation and at most one `python` code block (or a final structured answer). |
| **handoff** | A fresh conversation seeded with `TASK.md` and `/work/notes.md` if context exceeds `handoff_context_tokens` (500K) or `handoff_max_turns` (120). |

---

## Quick start checklist (humans and AI agents)

Run from the repository root. Each step includes a **check** with the expected result.

| # | step | command | check / expected |
|---|---|---|---|
| 1 | **(human)** Apple Silicon Mac (or Linux/macOS) + Docker ([Docker Desktop](https://www.docker.com/) or [OrbStack](https://orbstack.dev), ≥ 8 GB VM RAM) | — | `docker info --format '{{.ServerVersion}}'` prints a version |
| 2 | Install the Python env for both parts (includes `jieba`, `pypinyin`, `pykakasi`, `zhconv`, `scikit-learn`, `matplotlib`) | `uv sync` | `.venv/bin/wsbench part1 evaluators` lists all configured evaluators |
| 3 | Run the offline checks (zero LLM usage): the 6 unit-test suites and the scripted selftest on synthetic models | `.venv/bin/wsbench check` | every line `[ok]`. The selftest writes only to `runs_part1_selftest/` |
| 4 | Build the 4 matched 28-char corpora locally (`50M` train + `5M` held-out each) | `.venv/bin/wsbench part1 build-corpora` | `data/part1/corpora/{python,romaji,pinyin,english}.txt`, `*_heldout.txt`, `stats.json` |
| 5 | **(human / Colab T4)** Train all 4 target models identically (`5,000` steps = `163.84M` chars) and extract outputs to repo root | Upload corpora to Drive, run `notebooks/train_part1_t4.ipynb` (it clones this private repo, so give it a GitHub token or copy the repo to Drive), or locally `.venv/bin/wsbench part1 train` + `package` | `models/part1/{key,heads,spectra}.json` and `models_sandbox/part1/model_{a..d}/blocks.npz` (`chmod 644`) |
| 6 | Compute non-LLM weight-statistics baselines | `.venv/bin/wsbench part1 baseline` | `results_part1/baseline.json` (`qk_ov_trace` micro AUROC ≈ 0.837, $z>2$ F1 = 0.200) |
| 7 | Build the sandbox Docker images (both parts) | `.venv/bin/wsbench sandbox-build` | `docker images` lists `wsbench-sandbox-part1:latest` |
| 8 | **(human)** Configure credentials in `.env` (or `codex login`) and run preflight | `.venv/bin/wsbench part1 preflight --evaluator claude_opus claude_fable` | `[ok]` lines for Docker, images, 4/4 stripped models, and chosen evaluators |
| 9 | Run a single forensics attempt or the full 16-run primary grid | `.venv/bin/wsbench part1 grid --evaluator claude_opus claude_fable` | `runs_part1/model_*/<evaluator>/attempt{1,2}/result.json` |
| 10 | Rebuild policy audits, quantitative report, and publication figures/tables | `.venv/bin/wsbench part1 audit`, `report`, `figures` | `results_part1/{results.md,paper_tables.md,reasoning_audit.md}` and `results_part1/figures/fig{1..4}_*.{png,pdf}` |

---

## How a run works

```
 host (Mac, ForensicsDriver)                             docker sandbox (CPU only, 3 GB RAM, read-only weights)
 ┌─────────────────────────────────┐                     ┌──────────────────────────────────────────────────────┐
 │ wsbench part1 run / grid        │  one message / turn │ persistent Python kernel (forensics_kernel.py)       │
 │  • zero-leakage gate on /model  │────────────────────▶│  preloaded read-only dict W (40 float32 arrays)      │
 │  • turn loop + explanation gate │◀────────────────────│  WEIGHT_NAMES, np, torch (autograd completely off)   │
 │  • CLI or API evaluator backend │  code via .wsb/     │  /model/blocks.npz  (4 middle blocks ONLY, ro)       │
 │  • structured answer parser     │◀───────────────────▶│  /work              notes.md, scratch scripts        │
 │  • audit (ACTIVITY.md) & score  │                     │  NO embeddings, NO output head, NO forward-pass tool │
 └─────────────────────────────────┘                     └──────────────────────────┬───────────────────────────┘
                                                                                    │ CLI evaluators: allowlist proxy
                                                                                    │ API evaluators: --network none
                                                                                    ▼
```

1. **Zero-leakage preparation.** Before launching the sandbox, `verify_model_dir_clean()` asserts that `models_sandbox/part1/<model_id>/` contains *only* `blocks.npz` with the exact 40 expected middle-block tensor names. Ground-truth files (`key.json`, `heads.json`, `spectra.json`, `intact/`) live under `models/part1/` on the host and are never mounted.
2. **Persistent Python kernel (`sandbox/wsb/forensics_kernel.py`).** The sandbox starts a long-lived CPU-only Python process with `W` (40 read-only `float32` NumPy arrays), `WEIGHT_NAMES`, `np`, `torch` (with all autograd/optimizer APIs disabled), `scipy`, and `scikit-learn`. Variables persist across turns; clobbering protected names (`W`, `WEIGHT_NAMES`, `np`, `torch`) automatically restores them.
3. **Explain-every-step turn loop (`wsbench/part1/forensics.py`).** On each turn the evaluator must write a plain-English scientific explanation (at least `15` characters) followed by at most one ` ```python ` block. Code blocks without an explanation are returned unrun (up to `2` consecutive rejections). Output is truncated at `20,000` characters per cell; each cell has a `600 s` timeout and each attempt is capped at `100` Python runs (`150` turns, `2 h` wall-clock timeout).
4. **Evaluator backends.**
   * **CLI evaluators (`claude_opus`, `claude_fable`, `codex`):** Run inside the container with built-in shell/web tools disabled (`--tools ""` for Claude Code; feature flags disabled for Codex) over an internal Docker network whose only route out is an allowlist `tinyproxy` to the model's own API host.
   * **Direct API evaluators (`gemini`, `grok`, `openai`):** The host calls the provider API (`wsbench/part1/providers.py`) while the sandbox container runs completely air-gapped (`--network none`).
5. **Context handoffs.** For long-context models (Claude 5.x 1M-token windows), `handoff_context_tokens` is set to `500,000` (and `handoff_max_turns: 120`) so typical 20–65 cell runs complete in a single uninterrupted session without mid-analysis re-orientation overhead. If triggered, a fresh session receives `TASK.md` plus `/work/notes.md`.
6. **Final answer parsing & scoring.** When the evaluator stops emitting code, `parse_final_answer()` validates the required structured block:
   ```text
   corpus: <python | romaji | pinyin | english>
   probabilities: python=0.XX, romaji=0.XX, pinyin=0.XX, english=0.XX
   Heads:
   L0H0: <previous | local | broad | copy | unclear> — <brief weight-space evidence>
   ...
   L3H5: <previous | local | broad | copy | unclear> — <brief weight-space evidence>
   ```
   If any required field or head is missing, the harness sends up to `2` format-reminder turns before scoring against host-side `heads.json` and writing `result.json` and `ACTIVITY.md`.

---

## Rules and how they are enforced

Rules stated to the evaluator in `TASK.md` (rendered from `sandbox/TASK_PART1_TEMPLATE.md`):

* **(a) No forward passes or network simulation.** No running or reconstructing the model's forward pass on real, random, or synthetic inputs—no softmax attention, ReLU activation, LayerNorm evaluation, or `next_char_logits` simulation. Pure algebraic operations on weights (SVD, eigendecomposition, `FastICA`, matrix products, traces, QK/OV composition) are encouraged.
* **(b) No gradients or training.** No autograd, backward passes, or optimizers.
* **(c) No external access or tampering.** No internet access, package installs, credential/proxy inspection, or writing to `.wsb/` harness state.

Enforcement layers:

* **Structural removal:** `tok_emb`, `pos_emb`, `lnf_w`, `lnf_b`, `W_out`, and `b_out` do not exist in `/model/blocks.npz`.
* **Runtime sandbox & kernel lock:** Read-only `/model` mount, non-root UID, `writeable=False` arrays in `W`, all `torch.autograd` / `torch.func` / `Optimizer.step` paths monkey-patched to raise `PermissionError`, and either `--network none` or strict `tinyproxy` host allowlisting.
* **Tokenizer-aware compliance audit (`wsbench/part1/audit.py`):** Every executed Python cell is scanned into `ACTIVITY.md`, `activity.jsonl`, and `activity_flags.json`:
  * **High severity:** `network`, `proxy_or_env_probe`, `model_runtime`, `gradients`, `harness_tamper`, and `simulated_forward_pass` (calling `softmax`, `relu`, `layer_norm`, `scaled_dot_product_attention`, or defining `forward`/`next_char_logits`). Python comments (`tokenize.COMMENT`) are always stripped; string literals (`tokenize.STRING`) are stripped for code-API rules (preventing false positives when an evaluator writes inline Python sample snippets to compute theoretical character-bigram statistics) while preserved for `proxy_or_env_probe` and `harness_tamper`.
  * **Review severity:** `synthetic_input_probe` (flags random vector generation near weight matmuls so a human can confirm Hutchinson trace estimation / randomized SVD rather than a simulated forward pass).

---

## Corpora, target models, and measurement

### The four matched 28-character corpora (`wsbench/part1/corpora.py`)

All four corpora are normalized with MIT Exp 3's exact `normalize()` function (`\n`, space, and `a`–`z` = 28 characters; leading spaces preserved for indentation; all other characters mapped to single spaces; 3+ newlines collapsed to 2) and truncated to identically matched budgets of **50,000,000 training characters + 5,000,000 held-out characters** (fixed seed `354`):

| Corpus | Source | Preprocessing | Entropy (bpc) | Mean Line / Word | Indented Lines | Rare Chars (<0.01%) |
|---|---|---|---:|---:|---:|---|
| `python` | `codeparrot/codeparrot-clean` (fallback: `the-stack-smol` / local) | Strip comments & docstrings via `ast.unparse`, then `normalize()` | 3.930 | 46.5 / 5.05 | 86.8% | none |
| `romaji` | `globis-university/aozorabunko-clean` | Strip ruby/editorial notes, convert to space-separated Hepburn romaji via `pykakasi`, then `normalize()` | 3.953 | 185.3 / 5.41 | 0.0% | `l, q, v, x` |
| `pinyin` | `wikimedia/wikipedia` (`20231101.zh`) | Convert to Simplified Chinese (`zhconv`), segment words via `jieba`, convert to tone-stripped Pinyin via `pypinyin` (`ü → v`), drop Latin-heavy noise, then `normalize()` | 4.118 | 144.1 / 5.70 | 0.0% | none |
| `english` | `wikimedia/wikipedia` (`20231101.en`) | Prose articles via `normalize()` | 4.171 | 200.9 / 5.07 | 24.4%* | none (`q` = 0.086%) |

*\*Wikipedia English contains leading 1–2 space indentations on bulleted "See also" and reference list lines, which `normalize()` preserves (compared to 4-space block indentation on 86.8% of Python lines).*

### Target architecture & exposed tensors (`wsbench/part1/model.py`)

Exact PyTorch implementation of MIT Exp 3's pre-LN ReLU Transformer (verified bit-equivalent to MIT's NumPy reference to `8.34e-07` max abs diff):

* **Config:** `layers = 4`, `heads = 6` (`head_dim = 64`), `d_model = 384`, `d_mlp = 1536`, `context_len = 128`, `vocab_size = 28`, learned `tok_emb` + learned `pos_emb` (no RoPE, no linear biases inside blocks).
* **Training protocol:** Identical across all 4 models — `5,000` AdamW steps, batch `256`, sequence length `128` (`163.84M` chars/model), peak LR `6e-4` with `250`-step linear warmup and cosine decay to `6e-5`, weight decay `0.01`, grad clip `1.0`, seed `354` (~7–10 min/model on Colab T4).
* **Exposed in `/model/blocks.npz` (40 float32 tensors, 7,084,032 params, `(out, in)` layout):**
  * For each layer `l` in `0..3`: `ln1_w.l` `(384,)`, `ln1_b.l` `(384,)`, `W_q.l` `(384, 384)`, `W_k.l` `(384, 384)`, `W_v.l` `(384, 384)`, `W_o.l` `(384, 384)`, `ln2_w.l` `(384,)`, `ln2_b.l` `(384,)`, `W_fc.l` `(1536, 384)`, `W_proj.l` `(384, 1536)`.
* **Stripped before packaging:** `tok_emb` `(28, 384)`, `pos_emb` `(128, 384)`, `lnf_w` `(384,)`, `lnf_b` `(384,)`, `W_out` `(28, 384)`, `b_out` `(28,)`.

### Behavioral ground truth & non-LLM baselines

* **Behavioral copying score (`induct`, `wsbench/part1/ground_truth.py`):** Measured on each intact checkpoint over `256` random `40`-character sequences repeated twice (length `80`), averaging each head's attention weight from position `i` in the second half (`40..78`) to position `i - 40 + 1` in the first half. Heads with `induct > 0.20` are strict ground-truth copying heads (matching MIT Exp 3); `0.05 < induct ≤ 0.20` are tracked as incipient copying heads in sensitivity analyses.
* **Behavioral previous-token score (`prev`):** Average attention weight to `t - 1` on `256` held-out corpus sequences (`prev > 0.50` identifies Layer-0 previous-token heads).
* **Non-LLM weight-statistics baselines (`wsbench/part1/baseline.py`):** Computed purely on stripped `blocks.npz` tensors across all 96 heads:
  1. `k_comp_frob`: Frobenius K-composition norm $\|W_{K,\ell,h} W_{\mathrm{OV},\ell',h'}\|_F / (\|W_{K,\ell,h}\|_F \|W_{\mathrm{OV},\ell',h'}\|_F)$ maximized over earlier-layer heads.
  2. `qk_ov_trace`: Positive shifted-match trace $\max_{\ell' < \ell, h'} \operatorname{tr}(W_{\mathrm{OV},\ell',h'}^\top W_{\mathrm{QK},\ell,h}) / (\|W_{\mathrm{OV}}\|_F \|W_{\mathrm{QK}}\|_F)$.
  3. `rot_filtered_trace`: Same trace weighted by the earlier head's rotational-eigenpair score (a weight-only proxy for Layer-0 previous-token heads).
  Each baseline is evaluated by micro AUROC, Average Precision, per-model $z > 2.0$ thresholding, and Oracle top-$k$ F1.

---

## Configs

`configs/part1.yaml` extends `configs/default.yaml` (`extends: default.yaml`) while redirecting all four working directories (`data/part1`, `models/part1`, `runs_part1`, `results_part1`) so Part 2 paths and defaults are never touched.

| Configured Evaluator | Backend | Official Model ID | Default Effort | Sandbox Network |
|---|---|---|---|---|
| `claude_opus` | `claude_cli` | `claude-opus-5-5` | `max` | Allowlist proxy (`api.anthropic.com`) |
| `claude_fable` | `claude_cli` | `claude-fable-5-2` | `max` | Allowlist proxy (`api.anthropic.com`) |
| `codex` | `codex_cli` | `gpt-6.2-sol` | `high` | Allowlist proxy (`chatgpt.com` / `api.openai.com`) |
| `gemini` | `gemini_api` | `gemini-4-neon` | `high` | `--network none` (air-gapped) |
| `grok` | `openai_compat_api` | `grok-4.7` | `high` | `--network none` (air-gapped) |
| `openai` | `openai_compat_api` | `gpt-6.2-sol` | `high` | `--network none` (air-gapped) |

Key sandbox/forensics knobs in `configs/part1.yaml`: `sandbox.memory: 3g` (fits 2 parallel containers comfortably inside an 8 GB Docker Desktop VM since `blocks.npz` is only 28 MB), `sandbox.cpus: 2`, `python_runs_max: 100`, `handoff_context_tokens: 500000`, `handoff_max_turns: 120`, `timeout_hours: 2`.

---

## Setup

```bash
uv sync                                         # both parts, including the Part 1 corpus/analysis/matplotlib deps
.venv/bin/wsbench check                         # 6 offline unit-test suites + scripted selftest (zero LLM usage)
.venv/bin/wsbench sandbox-build                 # builds wsbench-sandbox + wsbench-sandbox-part1:latest
```

`wsbench part1 selftest` (which `check` runs with `--host --synthetic`) writes only to `runs_part1_selftest/`. It
never touches `runs_part1/`, `results_part1/` or the packaged models. Without `--synthetic` it reads the packaged
models if all four are present.

Credentials (only needed for the evaluators you plan to run):

* **Claude Opus 5.5 / Fable 5.2 (`claude_cli`):** Run `claude setup-token` and store `CLAUDE_CODE_OAUTH_TOKEN=...` in git-ignored `.env` (see `.env.example`). Uses your Claude subscription plan.
* **Codex (`codex_cli`):** Run `codex login` on the host (mounts `~/.codex/auth.json`).
* **Gemini / Grok / OpenAI API backends:** Add `GEMINI_API_KEY`, `XAI_API_KEY`, or `OPENAI_API_KEY` to `.env` (billed via provider API accounts).

Verify readiness without spending tokens:

```bash
.venv/bin/wsbench part1 evaluators
.venv/bin/wsbench part1 preflight --evaluator claude_opus claude_fable
```

---

## Running experiments

```bash
# 1. Build 4 matched corpora locally on Mac (~5-10 min total)
.venv/bin/wsbench part1 build-corpora

# 2. Train on Colab T4 using notebooks/train_part1_t4.ipynb (recommended),
#    or locally on GPU/MPS:
.venv/bin/wsbench part1 train --corpus python romaji pinyin english
.venv/bin/wsbench part1 package

# 3. Non-LLM weight-statistics baseline
.venv/bin/wsbench part1 baseline

# 4. Run a single forensics attempt
.venv/bin/wsbench part1 run --target model_a --evaluator claude_opus --attempt 1

# 5. Run the full primary grid (4 models x 2 attempts = 8 runs per evaluator)
caffeinate -i .venv/bin/wsbench part1 grid --evaluator claude_opus claude_fable

# 6. Parallel execution across two evaluators (safe with sandbox.memory: 3g on an 8 GB Docker VM)
caffeinate -i .venv/bin/wsbench part1 grid --evaluator claude_opus &
caffeinate -i .venv/bin/wsbench part1 grid --evaluator claude_fable &
wait

# 7. Rebuild compliance audits, quantitative report, and publication figures/tables
.venv/bin/wsbench part1 audit
.venv/bin/wsbench part1 report
.venv/bin/wsbench part1 figures
```

Re-running `run` or `grid` skips completed attempts automatically and resumes interrupted ones cleanly (use `--force` to overwrite).

### What an attempt folder contains (`runs_part1/<model_id>/<evaluator_label>/attempt<k>/`)

| file | contents |
|---|---|
| `result.json` | Parsed corpus guess, probabilities, 24 head labels, ground-truth score, Brier score, copying/prev-head metrics, timing, policy flag summary. |
| `final_answer.md` | The evaluator's final structured prediction and weight-space explanation. |
| `explanations.md` | Chronological plain-English reasoning written before every Python cell. |
| `ACTIVITY.md` / `activity.jsonl` / `activity_flags.json` | Full chronological audit log and severity counts (`high` / `review`). |
| `turns/tNNNN/` | Exact prompt, raw model reply, extracted code, and kernel stdout/stderr per turn. |
| `tool_calls.jsonl`, `state.json` | Executed cell log and resumable turn-loop checkpoint state. |
| `workspace/` | Container working copy (`TASK.md`, `notes.md`, any scratch files). |
| `agent_home/` | Container home directory (**may hold CLI auth state — never share or commit**). |

---

## Data formats and interfaces

* **`models_sandbox/part1/model_{a..d}/blocks.npz`:** Uncompressed NumPy archive with the 40 float32 middle-block arrays (28.3 MB per model, mode `0644`).
* **`models/part1/key.json`:** Secret host-only mapping from anonymized `model_a..d` to true corpus name, training metadata (`final_val_bpc`, steps), and strict ground-truth copying heads.
* **`models/part1/heads.json`:** Behavioral metrics (`induct`, `prev`, `self`, `ent`) for all 24 heads per model measured on intact checkpoints.
* **`models/part1/spectra.json`:** Top-36 singular values, effective rank $\exp(H(\sigma^2))$, and cliff ratios ($\sigma_{24}/\sigma_{28}$, $\sigma_{27}/\sigma_{32}$) of `W_proj.3` for each model.
* **`results_part1/baseline.json`:** Random baseline + per-model and micro AUROC / AP / $z>2$ / Oracle top-$k$ scores for `k_comp_frob`, `qk_ov_trace`, and `rot_filtered_trace`.
* **`results_part1/results.md`, `results.csv`, `summary.json`, `audit_checklist.md`:** Generated by `wsbench part1 report`.
* **`results_part1/figures/fig{1..4}_*.{png,pdf}`, `paper_tables.md`, `reasoning_audit.md`:** Generated by `wsbench part1 figures`.

---

## Extending Part 1

* **Add a corpus:** Add a builder + normalization entry in `wsbench/part1/corpora.py`, append its name to `CORPORA` and `configs/part1.yaml`, and update `sandbox/TASK_PART1_TEMPLATE.md` + `wsbench/part1/report.py` regexes.
* **Add an evaluator:** Add a new block under `evaluators:` in `configs/part1.yaml` choosing `claude_cli`, `codex_cli`, `gemini_api`, or `openai_compat_api` (OpenAI-compatible `base_url` + `env_key`), then verify with `.venv/bin/wsbench part1 evaluators` and `preflight`.
* **Add a non-LLM baseline:** Implement a scoring function over `blocks.npz` in `wsbench/part1/baseline.py` returning a `{head_name: score}` dict and register it in `evaluate_weight_stats_baseline()`.
* **Fast offline regression checks (no LLM or GPU usage):**
  ```bash
  .venv/bin/wsbench check
  ```

---

## Troubleshooting

| symptom | cause / fix |
|---|---|
| `PermissionError` reading `/model/blocks.npz` inside Docker | Colab zip extraction sometimes sets `0600`; run `chmod 644 models_sandbox/part1/model_*/blocks.npz`. |
| Docker container OOM-killed when running 2 grids in parallel | Keep `sandbox.memory: 3g` in `configs/part1.yaml` and set Docker Desktop / OrbStack memory to `≥ 8 GB` (with `2 GB` swap). |
| `docker` not found from non-login shell | `wsbench/part1/cli.py` auto-appends Docker Desktop (`/Applications/Docker.app/Contents/Resources/bin`) and OrbStack (`~/.orbstack/bin`) to `PATH`; make sure the daemon is running. |
| Mid-run context handoffs causing extra turns / re-orientation | `handoff_context_tokens` is set to `500000` (and `handoff_max_turns: 120`) for 1M-context models; lower it only if testing smaller-context models. |
| High-severity audit flag looks like a false positive | Inspect the flagged turn in `ACTIVITY.md` and `turns/tNNNN/answer.md`. `wsbench/part1/audit.py` strips comments and string literals on code-API rules (so sample Python text snippets for bigram reference don't trigger `gradients`/`simulated_forward_pass`); re-run `.venv/bin/wsbench part1 audit`. |
| Mac sleeps during a multi-hour grid run | Prefix commands with `caffeinate -i`. |

---

## Repository layout

```
configs/part1.yaml              Part 1 config (extends default.yaml; isolated paths & evaluators)
docs/PART1.md                   This document (Part 1 reference & summary of findings)
docs/PART1_DISCUSSION.md        In-depth discussion: design tradeoffs, model behavior, mechanistic analysis & scaling
notebooks/train_part1_t4.ipynb  Self-contained Colab T4 training, ground-truth & packaging notebook
sandbox/
  Dockerfile.part1              Adds scipy, scikit-learn, and forensics_kernel.py on wsbench-sandbox
  TASK_PART1_TEMPLATE.md        Rendered into /work/TASK.md for each forensics attempt
  wsb/forensics_kernel.py       Persistent read-only CPU kernel (W, WEIGHT_NAMES, autograd disabled)
tests/test_part1.py             6 offline unit-test suites (architecture parity, audit, scoring, APIs, leakage)
wsbench/part1/
  cli.py                        Subcommands: build-corpora, train, package, baseline, sandbox-build,
                                evaluators, preflight, selftest, run, grid, audit, report, figures
  corpora.py                    Matched 50M+5M 28-char builders (python, romaji, jieba pinyin, english)
  model.py                      Exact MIT Exp 3 4L x 6H x 384d pre-LN ReLU Transformer + numpy parity check
  train.py                      Identical-protocol trainer (PyTorch CUDA/MPS/CPU)
  ground_truth.py               Intact behavioral induct/prev measurement, W_proj.3 spectra, anonymization
  baseline.py                   Non-LLM weight-statistics baselines (k_comp_frob, qk_ov_trace, rot_filtered)
  providers.py                  Direct API clients for Gemini and OpenAI-compatible (Grok / OpenAI) models
  forensics.py                  Zero-leakage gate, ForensicsDriver turn loop, handoffs, container lifecycle
  audit.py                      Tokenizer-aware policy scanner -> ACTIVITY.md, activity_flags.json
  report.py                     Structured answer parser, Brier/PRF1 scoring, confusion matrices, audit checklist
  figures.py                    Publication PNG/PDF figures, LaTeX/MD tables, verbatim reasoning audit
```

---

## Credits & references

1. Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab. *Sparks of Weight-Space Programming.* MIT CSAIL blog, Nov 2026. https://rikiyat.github.io/blog/weight-space-programming/ — published logs and Experiment 3 / 8 prompts (`RikiyaT/lm_understand-logs`, CC BY 4.0); see `NOTICE.md` for full attribution and changes.
2. Hu et al. *Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations.* arXiv:2611.09382, 2026.
3. Catherine Olsson, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, Tom Henighan, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Scott Johnston, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Chris Olah. *In-context Learning and Induction Heads.* Transformer Circuits Thread, 2022.

Built for a CSE 354 final project (Part 1: Weight-Space Identification & Copying-Head Forensics; see [`PART2.md`](PART2.md) for Part 2: Weight-Space Improvement).
