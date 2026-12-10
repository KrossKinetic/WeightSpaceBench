# WeightSpaceBench — Part 1: Weight-Space Identification & Copying-Head Forensics

Reproduces and extends Experiment 3 of *Sparks of Weight-Space Programming* (Takehi et al., MIT CSAIL, Nov 2026) from 3 to 4 corpora by adding **jieba word-segmented Mandarin Pinyin** (`ü -> v`).

**Question:** Can an LLM identify which language a small character-level Transformer (4L × 6H, $d=384$, MLP $1536$, ~7.16M params) was trained on—and locate its copying (induction) heads—from its 4 middle Transformer blocks alone, without embeddings, output head, or forward passes?

---

## Workflow at a Glance

1. **Install Python env (with Part 1 corpus extras) on Mac**
   ```bash
   uv sync --extra part1
   ```
2. **Verify everything offline (zero LLM usage)**
   ```bash
   .venv/bin/wsbench -h
   .venv/bin/wsbench editors
   .venv/bin/wsbench part1 evaluators
   .venv/bin/wsbench part1 selftest --host --synthetic
   ```
3. **Build the 4 matched 28-character corpora locally on Mac** (`50M` train + `5M` held-out chars each)
   ```bash
   .venv/bin/wsbench part1 build-corpora
   ```
   Outputs: `data/part1/corpora/{python,romaji,pinyin,english}.txt`, `*_heldout.txt`, and `stats.json`.
   Compress and upload `data/part1/corpora/` to Google Drive (`MyDrive/weight-space-bench/corpora/`).

4. **Train all 4 models identically on Colab T4**
   - Open `notebooks/train_part1_t4.ipynb` in Google Colab with a **T4 GPU** runtime.
   - Run the 100-step benchmark (~10s), optionally verify induction-head formation on 1 pilot model, then train all 4 models with identical step budget (`5,000` steps × batch `256` × seq `128` = `163.84M` chars, ~6–10 min/model on T4).
   - The notebook measures behavioral ground truth (`heads.json`), checks `W_proj.3` spectra, exports anonymized stripped `blocks.npz` (`model_a..d`), and zips `part1_trained_models.zip` on Google Drive.
   - Download and unzip into the repo root on your Mac (creating `models/part1/{intact,key.json,heads.json,spectra.json}` and `models_sandbox/part1/model_{a,b,c,d}/blocks.npz`).

5. **Run the non-LLM weight-statistics baseline**
   ```bash
   .venv/bin/wsbench part1 baseline
   ```

6. **Build the Part 1 Docker sandbox & check credentials** (requires OrbStack / Docker)
   ```bash
   .venv/bin/wsbench part1 sandbox-build
   .venv/bin/wsbench part1 preflight
   ```
   Add tokens/keys to `.env` (see `.env.example`): `CLAUDE_CODE_OAUTH_TOKEN`, `GEMINI_API_KEY`, `XAI_API_KEY` (and `codex login` if running Codex).

7. **Run forensics evaluations**
   ```bash
   # Single attempt
   .venv/bin/wsbench part1 run --model-id model_a --evaluator claude_opus --attempt 1

   # Primary grid: Claude Opus 5.5 + Claude Fable 5.2 (4 models x 2 attempts = 8 runs each)
   .venv/bin/wsbench part1 grid --evaluator claude_opus claude_fable

   # Optional additional evaluators
   .venv/bin/wsbench part1 grid --evaluator gemini grok codex
   ```

8. **Audit & Report**
   ```bash
   .venv/bin/wsbench part1 audit
   .venv/bin/wsbench part1 report
   ```
   Writes `results_part1/results.md` (accuracy, consistency, 4×4 confusion matrices, copying-head P/R/F1 vs random & weight-stats baselines), `results_part1/results.csv`, `results_part1/summary.json`, and `results_part1/audit_checklist.md` for manual reasoning verification.

---

## Configured Evaluators (`configs/part1.yaml`)

| Name | Backend | Official Model ID | Sandbox Network |
|---|---|---|---|
| `claude_opus` | `claude_cli` | `claude-opus-5-5` | Allowlist proxy (`api.anthropic.com`) |
| `claude_fable` | `claude_cli` | `claude-fable-5-2` | Allowlist proxy (`api.anthropic.com`) |
| `codex` | `codex_cli` | `gpt-6.2-sol` | Allowlist proxy (`chatgpt.com` / `api.openai.com`) |
| `gemini` | `gemini_api` | `gemini-4-neon` | `--network none` (air-gapped) |
| `grok` | `openai_compat_api` | `grok-4.7` | `--network none` (air-gapped) |
