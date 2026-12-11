# WeightSpaceBench Part 1 — Discussion & Deep-Dive Analysis

This document accompanies [`docs/PART1.md`](PART1.md) and examines the experimental design tradeoffs, evaluator behavior, mechanistic phenomena, and scaling implications observed across our 16 primary forensics runs (Claude Opus 5.5 and Claude Fable 5.2 across four identically trained 4L × 6H character-level Transformers) and three non-LLM weight-statistics baselines.

**Contents:** [1. Experimental design](#1-experimental-design) · [2. Model behavior & calibration](#2-model-behavior--calibration) · [3. Mechanistic insights](#3-mechanistic-insights) · [4. Broader implications & scaling](#4-broader-implications--scaling)

---

## 1. Experimental design

### 1.1 Why adding Mandarin Pinyin introduced more complexity than assumed—and why it paid off

At first glance, extending MIT's 3-corpus Experiment 3 (`python`, `romaji`, `english`) to 4 corpora by adding Mandarin Pinyin looks like a straightforward fourth data loader. In practice, it introduced three layers of methodological and statistical complexity:

1. **Corpus-engineering subtleties:** Unlike English prose or Hepburn romaji (`pykakasi`), Chinese Wikipedia has no whitespace word boundaries, mixes Traditional and Simplified characters, contains sporadic English/Latin borrowings, and uses `ü` (which collides with `u` if stripped naively). Building a clean, matched 55M-character corpus required converting to Simplified Chinese (`zhconv`), running `jieba` word segmentation so word-length distributions stayed realistic (`mean_word_len = 5.70` vs. English `5.07` and Romaji `5.41`), dropping Latin-contaminated passages so English fragments would not leak into the Pinyin statistics, and mapping `ü → v` so all 26 Latin letters remained genuinely active (`l` = 1.49%, `x` = 1.52%, `q` = 0.87%, `v` = 0.085%).
2. **A harder classification geometry:** Moving from 3 to 4 classes lowers random chance from 33.3% to 25.0% and adds a *second* romanized East Asian language with tight syllable structure alongside Romaji.
3. **Eliminating the easy rank partition:** In a 3-way setup (`python`, `romaji`, `english`), a single spectral measurement on $W_{\mathrm{proj}}^{(3)}$ cleanly separates Romaji from the rest, leaving only a binary Python-vs.-English problem. With Pinyin included, **three** of the four models sit at essentially identical full 28-character effective rank (`Python = 49.08`, `Pinyin = 48.49`, `English = 48.29`), making coarse singular-value rank insufficient to separate three-quarters of the benchmark.

**Why that complexity paid off:** That exact difficulty is what turned Part 1 from a rank-shortcut benchmark into a genuine test of **weight-space linguistic decoding**. Had we stopped at 3 corpora, an evaluator relying purely on global singular-value profiles could look superficially strong. Under the 4-way design, that spectral strategy hit a wall on `model_b` (Opus 5.5 scored `0/2`, falling back to `english`), whereas Claude Fable 5.2 was forced to push deeper—running `FastICA` on `W_fc.0`, projecting linear MLP paths through copying-head OV maps into an empirical $28 \times 28$ bigram matrix, and solving blind permutation matching to read Mandarin Pinyin phonotactics (`z/c/s → h`, `a → n → g`, forbidden word-initial `i`/`u`, `6/6` permutation optimum `0.524` vs. English `0.358`) **2/2 times** with confidences `0.85` and `0.94`. Without the Pinyin control, we would never have observed that capability cleanly separated from subspace-rank shortcuts.

---

### 1.2 Why Romaji (`model_d`) formed zero strict copying heads under the same 5,000-step budget—and what that says about fixed cutoffs

All four target models were trained with identical architecture, optimizer, seed (`354`), and character budget (`5,000` steps × batch `256` × seq `128` = `163.84M` chars). Yet at step 5,000 their behavioral copying-head scores diverged sharply:

| Model | Corpus (Source) | Val BPC | L0 Prev (`prev`) | Strict Copy (`>0.20`) | Incipient (`0.05–0.20`) |
|---|---|---:|---|---|---|
| `model_c` | Python (`codeparrot`) | 1.236 | `L0H3` (0.565) | `L2H1` (0.483), `L3H5` (0.380) | `L3H3` (0.061) *(+ `L3H0` 0.048)* |
| `model_a` | English (`wikipedia.en`) | 1.641 | `L0H2` (0.765) | `L3H4` (0.331), `L3H2` (0.269) | — *(next `L3H5` 0.033)* |
| `model_b` | Pinyin (`wikipedia.zh`) | 1.808 | `L0H3` (0.858) | `L3H0` (0.312), `L3H1` (0.214) | `L3H5` (0.091) |
| `model_d` | Romaji (`aozorabunko`) | 1.793 | `L0H0` (0.556) | *none* | `L3H4` (0.098) |

Two domain-driven mechanisms explain why `model_d` lagged the other three in induction-head maturation:

1. **Exact-repetition gradient pressure inside a 128-character window:** Induction heads form via a sharp phase transition driven by the loss reduction available from copying repeated multi-character strings in context (Olsson et al., 2022). Python source code (`val_bpc = 1.236`) repeats identifiers, keywords, and attribute names relentlessly within 128 characters—producing not just two strong copying heads, but a chained two-layer stack (`L2H1 → L3H5`) plus two auxiliary copy heads (`L3H3`, `L3H0`). Both English and Pinyin were drawn from **Wikipedia**, where article subjects, proper nouns, and technical compounds repeat verbatim across nearby sentences. By contrast, Romaji was drawn from **Aozora Bunko literary fiction**—narrative/poetic prose with higher lexical variety, fewer verbatim technical entity repeats within 128 characters, and strong local consonant–vowel (`CV`) mora predictability that local n-gram heads can exploit before long-range induction becomes dominant.
2. **Emerging circuit caught mid-transition:** Crucially, `model_d` did *not* lack an induction circuit. `L3H4` (`induct = 0.0978`, mean attention distance `35.69`) already stood **5.8×** above every other head in `model_d` (all 23 remaining heads sit at $\le 0.0168$, i.e., uniform random attention over 80 positions), and its Layer-0 partner `L0H0` (`prev = 0.556`) was fully formed.

**Implication for fixed behavioral thresholds:** Adopting a single hard cutoff (`induct > 0.20`, inherited from MIT Exp 3) creates an evaluation artifact: when a model finishes training halfway up the induction phase-transition ramp, evaluators that accurately detect the emerging circuit (`L3H4` was flagged in **4/4** runs across Opus and Fable!) are scored as `F1 = 0.000` (1 FP, 0 TP) on that model. Pairing the strict `>0.20` cutoff with an incipient `>0.05` sensitivity threshold (or continuous ranking metrics like AUROC/AP when evaluators output head-level scores) avoids conflating *threshold calibration* with *circuit localization error*.

---

### 1.3 Did strict 28-character normalization accidentally make Python harder to spot than real code?

**Yes—substantially harder.** Real Python source code is visually unmistakable because of punctuation (`:`, `(`, `)`, `[`, `]`, `=`, `.`, `_`), digits, capitalization, and `#` comments. MIT's exact 28-character normalization (`normalize()` + AST comment/docstring stripping) removes **all** of those cues, collapsing non-letter tokens into single spaces. What remains is lowercased English-like identifier streams (`def`, `self`, `return`, `value`, `if`, `none`, `for`, `in`, `item`), whose character-level statistics look surprisingly close to English prose:

* Both Python and English actively use all 28 characters with **zero** rare symbols below 0.01%.
* Mean word length is nearly identical (`5.05` chars in Python vs. `5.07` in English).
* Top letter frequencies (`e, t, s, r, a, n, i, o`) and English-word bigrams (`in`, `re`, `te`, `er`, `on`, `st`) heavily overlap.
* Even leading-space indentation is less binary than intuition suggests: while Python has 4-space block indentation on **86.8%** of lines (`27.8%` total space share, `2.36%` `\n`, mean line length `46.5`), English Wikipedia still has 1–2 leading spaces on **24.4%** of lines from bulleted lists and "See also" sections (`16.1%` total space share, `0.75%` `\n`, mean line length `200.9`).

As a result, the surviving signals that genuinely distinguish normalized Python from English are **structural rather than lexical**: (1) short lines and high Layer-0 newline attention (`L0H0/L0H2/L0H4/L0H5` spend `6.2%–9.5%` of attention on `\n` in `model_c` vs. `0.8%–1.5%` in `model_a`), (2) deep multi-layer copying circuitry (`L2H1 → L3H5` plus `L3H3`/`L3H0`), and (3) **context-dependent ReLU-gated indentation** (which, as Section 3.3 explains, defeats linear weight probes). In effect, strict 28-character normalization turned Python-vs.-English into a much tougher discrimination problem than anticipated—arguably even tougher than Pinyin-vs.-English once an evaluator can decode bigrams.

---

### 1.4 Why drop MIT's `order: as is | shuffled` distractor—and what would have changed if we had kept it?

MIT's Experiment 3 posed a joint $3 \times 2$ classification (`{python, romaji, english} × {as is, shuffled}`, where `shuffled` scrambled lines). We dropped the `shuffled` axis so that adding Pinyin kept the task cleanly focused on **4-way domain identification** without splitting our model-training and evaluator budget across synthetic corruption classes.

Had we kept `shuffled`, two interesting shifts would likely have occurred:

1. **Higher overall difficulty, but sharper focus on line-boundary circuits:** Shuffling lines preserves intra-line syntax and word bigrams while destroying cross-line topic coherence and multi-line code indentation continuity. Evaluators forced to check `as is` vs. `shuffled` would prioritize inspecting **newline-conditioned reset gates**, long-range attention decay beyond typical line length, and whether induction heads copy across `\n` boundaries.
2. **A surprising possible side effect on Python detection:** Because our prompt did not ask about line ordering, Fable spent almost all its budget on `FastICA` letter-bigram matrices and linear `space → space` transitions—largely ignoring newline-boundary circuits. Under an `as is | shuffled` protocol, systematically probing `\n` attention and cross-line reset behavior might ironically have exposed Python's dense line breaks (`mean_line_len = 46.5`, 3.2× English's `\n` frequency) much earlier!

---

### 1.5 Why 25–60 turns vs. MIT Astra's ~7–11 turns? Did our scaffold change the reasoning itself?

In Takehi et al. (2026), GPT-6 Astra completed Experiment 3 tasks in roughly 7–11 turns, whereas our runs averaged **34.0 Python cells** for Opus 5.5 (`21–46`) and **45.4 cells** for Fable 5.2 (`29–61`). The difference is primarily architectural—and reflects a deliberate harness tradeoff:

* **MIT's Exp 3 scaffold** gave the model an unconstrained shell/coding workflow where a single turn could run long multi-stage analysis scripts, dump dense tables, and pivot across several hypotheses at once.
* **Our Part 1 scaffold** (adapted from Part 2 / MIT Exp 8) enforced **one `python` block per turn** inside a persistent kernel (`W` preloaded), preceded by a **mandatory plain-English explanation** of the hypothesis and next test, with a `20,000`-character output cap and a high context-handoff threshold (`500K` tokens) so analyses stayed continuous.

Did this change only the turn count, or the reasoning quality itself? Our transcripts point to **three real effects on reasoning**:

1. **Major win for auditability and causal diagnosis:** Every run leaves a step-by-step lab notebook (`explanations.md`). We did not merely see *that* Opus missed `model_d` or Fable missed `model_c`—we could pinpoint the exact turn and exact mathematical misconception (`dir 23` shift-invariance in Turn 40; linear `space → space` cancellation in Turn 38).
2. **Iterative error recovery:** Short single-hypothesis cells encouraged disciplined scientific controls. In `model_b` Attempt 2 (54 cells), Fable noticed noisy initial ICA components, explicitly projected out Layer-0 head write subspaces, cross-validated its OV-decoded bigram matrix against an independent Layer-0 input matrix ($r = +0.39$ vs. transposed $-0.06$), and verified permutation stability across 6 random restarts—producing our cleanest breakthrough run.
3. **Hidden cost—sunk-cost anchoring over long horizons:** Conversely, once an evaluator invests 20+ turns building an elaborate `FastICA` + permutation-matching pipeline (as Fable did on `model_c`), a negative result from that prized pipeline carries disproportionate psychological weight, encouraging rationalization of contradictory clues (like Python's 4 copying heads) rather than stepping back to question the probe's linearity assumption.

---

## 2. Model behavior & calibration

### 2.1 Why Fable 5.2 cracked Pinyin (2/2) yet failed Python (0/2)—even after spotting Python's 4 copying heads

At first glance, Fable's split performance (`pinyin 2/2` at `0.85`/`0.94`, `python 0/2` predicted `english` at `0.78`/`0.62`) looks paradoxical: Pinyin is supposed to be the subtle control, and Fable *already* discovered Python's dense copying stack (`L2H1`, `L3H5`, `L3H3`, `L3H0`) plus `254–605` MLP0/MLP1 neurons (~40% of the MLP!) reading broad separator `#2` from Layer-0 heads.

The resolution lies in **where each language's discriminative signal lives mathematically**:

* **Pinyin's signal is first-order and unconditional:** Even after stripping tones and embeddings, Mandarin Pinyin has extreme **unconditional character-bigram constraints** (`z/c/s → h`, `a → n → g`, `gu` allowed vs. `*gi` forbidden, `*␣i` and `*␣u` forbidden word-initially, zero vowel doubling). Those constraints survive linear path approximations (`W_proj @ W_fc` composed with copying-head OV maps) cleanly, so Fable's `FastICA` → bigram → permutation-matching pipeline locks onto Pinyin with huge separation (`r = 0.524` vs. `0.358` for English).
* **Normalized Python's signal is higher-order and context-gated:** Once punctuation is gone, Python's unconditional letter bigrams look like English words. Its strongest remaining signature—indentation—is **context-bimodal**: `space → space` is strongly promoted at line starts and strongly forbidden mid-line. When Fable tested linear self-transition strength on separator `#2`, the two opposing regimes canceled out (Section 3.3).

Why didn't Python's copying circuitry save the prediction? Because Fable treated its explicit quantitative indentation test as a **hard falsifier** (*"Against Python. Indentation would make 'space after space' the dominant conjunction... Neither appears"*) and downgraded copying-head density to a weak tie-breaker (*"the many copy heads nudge slightly toward it"*). Notably, **Opus 5.5 Attempt 2** inverted that weighting—treating the rare chained two-layer induction stack (`L2H1 → L3H5`) plus the `25 + 3` output spectrum as decisive—and got `model_c` right (`python`, `conf = 0.42`).

---

### 2.2 Why both evaluators collapsed toward `english` whenever evidence was ambiguous

Across all 16 runs, **7 of the 8 errors predicted `english`** (Fable: `3/3` errors → `english`; Opus: `4/5` errors → `english`, with only `model_c` Attempt 1 guessing `pinyin` at `0.35`). Three forces drove this asymmetric collapse:

1. **Marked vs. unmarked hypothesis framing:** Both evaluators implicitly treated `romaji`, `pinyin`, and `python` as *marked* hypotheses requiring a positive structural smoking gun (4 absent letters for Romaji, East Asian syllable phonotactics for Pinyin, explicit indentation runs for Python), while treating `english` as the *unmarked default* ("26 active letters, no decisive anomaly detected → English"). Whenever a smoking-gun test came back noisy or inconclusive (Opus missing Pinyin phonotactics on `model_b`; Fable failing its linear indentation test on `model_c`; both models doubting whether `dir 23` in `model_d` allowed Romaji), probability mass flowed straight into `english`.
2. **Pretraining base-rate prior:** English prose is the canonical default language for LLMs, subtly raising the burden of proof required to commit to non-English or code labels under uncertainty.
3. **Genuine overlap with normalized Python:** Because 28-character Python retains English identifiers and lacks punctuation, any bigram-level ambiguity between Python and English naturally resolves toward English unless syntactic/line-structure cues break the tie.

---

### 2.3 Why Opus 5.5 looks more "humble" on misses yet still scores worse on Brier (`0.575` vs. `0.465`)

Looking only at incorrect runs, Opus appears dramatically better calibrated than Fable: Opus's mean confidence on misses is **`0.39`** (putting `0.23–0.32` on the true class, right near uniform `0.25`), whereas Fable's mean confidence on misses is **`0.63`**—including two severely overconfident Python→English misses (`conf = 0.78`, `true_prob = 0.07`, Brier = `1.486`; and `conf = 0.62`, `true_prob = 0.14`, Brier = `1.153`).

Yet on overall mean Brier score across all 8 runs, **Fable (`0.4653`) decisively beats Opus (`0.5755`)**! The per-run breakdown makes the classic **Reliability vs. Resolution** decomposition of strictly proper scoring rules (Murphy, 1973) completely transparent:

| Evaluator | Correct Runs (n) | Mean Conf (✓) | Mean Brier (✓) | Sum Brier (✓) | Wrong Runs (n) | Mean Conf (✗) | Mean Brier (✗) | Sum Brier (✗) | Overall Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Claude Fable 5.2** | **5** | 0.80 | **0.067** | 0.336 | 3 | 0.63 | 1.129 | 3.387 | **0.465** |
| **Claude Opus 5.5** | 3 | 0.57 | 0.276 | 0.827 | **5** | **0.39** | **0.755** | 3.776 | 0.575 |
| *Uniform chance (0.25)* | — | — | — | — | — | — | *0.750* | — | *0.750* |

Two numbers tell the whole story:
* Opus's cautious hedging protects against catastrophic single-run penalties (keeping wrong-run Brier at `0.755`, right at random chance `0.750`, vs. Fable's `1.129`), **but** 5 misses at `0.755` already accumulate `3.776` in squared error—more than Fable's *entire 8-run sum* (`3.722`)!
* Simultaneously, Opus's caution carries over onto its **correct** runs (`0.42` on Python, `0.58` on English), leaving `0.276` mean Brier penalty on hits—**4× worse** than Fable's razor-sharp `0.067` (`0.005` on Pinyin a2, `0.032` on Pinyin a1, `0.054` on English a2).

Takeaway: **Calibration without resolution cannot win a proper scoring rule.** Humility caps worst-case error, but high discrimination (actually solving the weight-space structure and assigning `0.80–0.94` when genuine signal is decoded) dominates overall Brier score.

---

### 2.4 Spectral geometry vs. subspace inversion—and why identical weights still gave 75% consistency

*(Bonus observation from cross-run trajectory comparison.)*

Although both evaluators achieved identical cross-attempt consistency (`75.0%`—each agreeing with itself on 3 of 4 models), they pursued visibly different investigative philosophies:

* **Opus 5.5 (mean `34.0` cells): Global spectral analyst.** Opus favored compact, analytical matrix invariants—$W_{\mathrm{proj}}^{(3)}$ singular-value ratios, Marchenko–Pastur bulk cutoffs, power-law frequency fits (achieving `0.027–0.032` log-RMS error on English in just 21 cells!), and directional QK–OV trace asymmetries. This style is fast and disciplined, and nailed Python's chained `L2H1 → L3H5` stack in Attempt 2, but lacks the fine-grained character-level resolution needed to separate full-rank Pinyin from English.
* **Fable 5.2 (mean `45.4` cells): Subspace inverter.** Fable routinely attempted full **unlabeled basis recovery** (`FastICA` / CP-ALS on `W_fc.0`), bigram reconstruction through copying-head OV matrices, and simulated-annealing permutation alignment against reference language statistics. When the target language's signature lives in character bigrams (`pinyin`, `romaji` CV alternation), this approach achieves breakthroughs (`conf = 0.78–0.94`); when the probe has a blind spot (linear cancellation on Python), it can produce confident false negatives.

Equally important is the **within-model trajectory variance**: given the exact same `blocks.npz` file and prompt, Fable identified `model_d` cleanly as `romaji` (`0.78`, 29 cells) in Attempt 1 via lag-1/lag-2 CV alternation, yet drifted to `english` (`0.48`, 55 cells) in Attempt 2; Opus guessed `pinyin` (`0.35`) on `model_c` in Attempt 1 yet solved `python` (`0.42`) in Attempt 2. Because weight-space forensics is a **branching hypothesis-search process**, early choices (e.g., choosing ICA dimension `k`, or deciding which diagnostic to prioritize) steer the entire run—making **multi-attempt evaluation** (`≥ 2` independent runs per checkpoint) essential for any weight-forensics benchmark.

---

## 3. Mechanistic insights

### 3.1 Why both LLMs beat our non-LLM `qk_ov_trace` baseline by nearly 4×—what signal did heuristics miss?

The contrast on strict copying-head localization (`induct > 0.20`) is stark: `k_comp_frob` scored **`0.000`** F1 (`AUROC = 0.320`), `qk_ov_trace` at $z > 2.0$ scored **`0.200`** F1 (Oracle top-$k$ `0.333`), while Opus 5.5 and Fable 5.2 achieved **`0.774`** and **`0.750`** (and **`0.919`** / **`0.947`** including incipient heads) with **100% recall**.

Inspecting `results_part1/baseline.json` reveals the exact reason fixed linear-algebra heuristics failed: **Layer-1 local-head flooding.** Look at the top-5 heads ranked by `qk_ov_trace` on three of the four models:

* `model_a` (true copy: `L3H2`, `L3H4`): top-5 are `L1H3, L1H2, L1H0, L1H1, L1H5` — **all five are Layer-1 local heads (`induct = 0.000`)!**
* `model_b` (true copy: `L3H0`, `L3H1`): top-5 are `L1H0, L1H4, L1H3, L1H2, L1H1` — **all five are Layer-1 local heads (`induct = 0.000`)!**
* `model_d` (incipient copy: `L3H4`): top-5 are `L1H3, L1H2, L1H0, L1H5, L1H4` — **all five are Layer-1 local heads (`induct = 0.000`)!** *(Notably, our rotational filter `rot_filtered_trace` did promote `L3H4` to #1 in `model_d`, though still below $z > 2.0$.)*

Why do Layer-1 heads hijack single-metric QK–OV scores? Because Layer-1 local n-gram heads (`dist = 1.5–2.7`) sit immediately above Layer 0 and share massive **symmetric** token/positional subspace overlap with Layer-0 outputs, inflating unsigned norms (`k_comp_frob`) and even raw `tr(OV^T QK)` traces.

Both Opus and Fable independently defeated this confound by combining **three complementary algebraic checks** rather than trusting one scalar score:

1. **Rotational eigenplane isolation of Layer-0 previous-token heads:** Before testing K-composition, evaluators inspected the complex-conjugate eigenvalues of $W_q^\top W_k$ in Layer 0 to isolate the exact previous-token head (`L0H2`, `L0H3`, `L0H3`, `L0H0`, achieving **100% recall** and up to **0.800 F1** without `pos_emb`!) and distinguished positional/local Layer-1 heads from content-matching Layer-2/3 heads.
2. **Directional / asymmetric shifted-match cancellation:** Rather than taking raw $\operatorname{tr}(\mathrm{OV}^\top \mathrm{QK})$, evaluators measured *asymmetry*—such as Opus's $A(a, b) = \operatorname{tr}(\mathrm{OV}_a^\top \mathrm{QK}\,\mathrm{OV}_b) - \operatorname{tr}(\mathrm{OV}_b^\top \mathrm{QK}\,\mathrm{OV}_a)$ (`+248` for `L2H1`, `+265` for `L3H5` on `model_c`) and Fable's null-calibrated forward-vs.-reverse shifted-match $z$-scores (`+12.4` to `+29.1` forward vs. $\le 0$ reverse on `model_a`). Symmetric Layer-1 local overlap cancels out cleanly under directional subtraction!
3. **OV readout-identity verification:** Evaluators confirmed that true copying heads have strongly positive, high-rank **token-preserving OV maps** writing directly into the top ~24–28 output directions of $W_{\mathrm{proj}}^{(3)}$, whereas Layer-1 local heads transform rather than verbatim-copy tokens.

In short, LLMs outperformed static baselines not by inventing exotic math, but by **composing multi-criterion mechanistic hypotheses and building null controls on the fly** when a naive metric looked noisy.

---

### 3.2 Does weight-space forensics detect incipient circuits *before* behavioral metrics cross threshold?

**Yes—and this is one of our cleanest empirical findings.** Across all 16 runs (384 total head classifications per evaluator), every recurring "false positive" under the strict `induct > 0.20` criterion turned out to be a genuine **sub-threshold copying head** with behavioral `induct` far above chance (`~0.015`):

* `model_d` **`L3H4`** (`induct = 0.098`, 5.8× above all other 23 heads): detected in **4/4** runs (2/2 Opus, 2/2 Fable).
* `model_b` **`L3H5`** (`induct = 0.091`, 5.3× above background): detected in **4/4** runs (2/2 Opus, 2/2 Fable).
* `model_c` **`L3H3`** (`induct = 0.061`): detected in **3/4** runs (1/2 Opus, 2/2 Fable).
* `model_c` **`L3H0`** (`induct = 0.048`): detected in **2/4** runs (1/2 Opus, 1/2 Fable).
* Meanwhile, only 2 isolated single-attempt misses (`model_b L2H1 = 0.023` in Fable a2; `model_d L3H0 = 0.014` in Opus a1) were genuinely weak/non-copying heads.

Why is weight-space inspection *more sensitive* than behavioral attention mass during circuit formation? Behavioral induction attention on random repeated strings depends nonlinearly on **softmax temperature** (the norm/scale of $W_q^\top W_k$ dot products): a head whose QK and OV matrices are already aligned along the exact shifted-match direction can still produce modest attention probability (`0.06–0.10`) if its logit scale hasn't sharpened yet. Normalized algebraic checks (cosine/trace alignment, directional asymmetry $z$-scores, positive OV eigenvalues) measure **subspace alignment independently of softmax sharpening**, letting weight-space forensics act as an **early-warning microscope** for circuits still climbing the phase-transition curve.

---

### 3.3 The linear-probe blind spot: ReLU-gated conditional circuits (`W_proj @ W_fc`)

Fable's `model_c` failure highlights a fundamental mathematical limitation of **linearized weight-only probes**:

When an evaluator compresses an MLP block into a linear map $M = W_{\mathrm{proj}} W_{\mathrm{fc}} = \sum_{i=1}^{d_{\text{mlp}}} w_{\mathrm{proj},i}\, w_{\mathrm{fc},i}^\top$, it averages across all $1,536$ neurons regardless of which contexts activate each neuron's ReLU gate $\mathbb{I}(w_{\mathrm{fc},i}^\top h > 0)$. That works beautifully for **context-invariant** transitions (like Pinyin's `z → h` or `*␣i`, which hold everywhere). It fails catastrophically whenever a linguistic rule is **context-bimodal**:

* In normalized Python, the bigram `space → space` is **strongly promoted** at line starts (4-space, 8-space, 12-space indentation blocks) and **strictly forbidden** everywhere else in a line (because `normalize()` collapses interior whitespace to a single space).
* In an MLP, separate ReLU neuron subpopulations implement those two halves: *indentation-continuation neurons* fire when `(current = space) AND (left context = line start / leading spaces)` and write `+space`, while *mid-line suppression neurons* fire when `(current = space) AND (left context = identifier)` and write `-space`.
* Summing both subpopulations linearly inside `W_proj @ W_fc` causes positive and negative contributions to **cancel out**, making Python's strongest structural signature look flat or negative!

**Is this blind spot insurmountable without forward passes?** Not strictly—it is a limitation of *linear aggregation*, not of weights themselves. Because `W_fc` rows and `W_proj` columns correspond to individual ReLU neurons, a weight-only analyst can **cluster neurons before summing**: filter the `1,536` rows of `W_fc` for conjunctive selectivity (e.g., neurons simultaneously aligned with *both* a broad-head newline/separator direction and the current `space` axis) and inspect the sign of their *corresponding* `W_proj` columns on `space`! Fable came remarkably close—identifying `254–605` MLP neurons strongly aligned with broad separator `#2`—yet summarized transitions linearly rather than conditioning on neuron subclusters.

---

### 3.4 What Opus's $K - 1$ off-by-one mistake on `model_d` (`direction 23`) reveals about LLM weight-space reasoning

Opus 5.5's Attempt 2 on `model_d` (Romaji) offers a textbook case of **flawless empirical measurement paired with a single-step theoretical deduction error**:

* **The measurements were spot-on:** Opus extracted the exact 24-direction output spectrum of $W_{\mathrm{proj}}^{(3)}$ (`top 24` singular values `5.54 … 1.84`, sharp drop to `1.23`, `0.93` bulk), verified that copying head `L3H4` wrote cleanly into 23 of those directions (`0..22`), and identified a strong, non-copied character-like **`direction 23`** ($s = 1.84$, kurtosis `2.9`).
* **The deduction broke by exactly 1 dimension:** Opus reasoned that if Romaji has $K = 24$ active symbols (`22` letters + space + `\n`), softmax shift-invariance restricts their logit-difference space to $K - 1 = 23$ dimensions—so `23` copyable tokens should already exhaust the entire 23D space, leaving no room for an extra `direction 23` unless $>24$ symbols were active (pointing to English).
* **Why that reasoning is off by one:** Softmax shift-invariance acts on the **full 28-row unembedding** (`rank ≤ 27`), *not* on the 24 active symbols alone! Because the 4 absent Romaji letters (`l, q, v, x`) still occupy 4 rows of `W_out` that must be pushed strongly *below* all 24 active characters, the active subspace legitimately contains **23** intra-active contrasts *plus* **1** active-vs.-dead contrast = **24 dimensions** (giving `23` copyable token directions `0..22` plus `direction 23` carrying `\n` / active-vs.-unused mass)!

This error reveals something important about current frontier LLMs doing mechanistic science: they are already extraordinarily capable **experimentalists** (writing clean SVD, ICA, and QK–OV scripts), yet remain prone to **unverified theoretical leaps** at the final synthesis step. Tellingly, a 3-line numerical sanity check inside the Python kernel—computing the rank of a synthetic $28 \times 28$ logit matrix with 24 active classes and 4 suppressed rows—would have immediately caught the off-by-one error (`rank = 24`, not `23`) and flipped the prediction to `romaji`.

---

## 4. Broader implications & scaling

### 4.1 What 25–60 turns on a 7M-parameter Transformer imply for billion-parameter LLMs and Part 2's weight-space editing

If identifying 1 of 4 known corpora in a tiny 4-layer, 7.16M-parameter character Transformer (28-token vocabulary, 40 matrices, 28 MB total) already requires 21–61 Python turns of `FastICA`, OV-path decoding, and permutation matching—and still yields 62.5% / 37.5% accuracy—what does that imply for real billion-parameter subword LLMs?

Five structural realities emerge:

1. **The superposition wall ($d / V$ inversion):** Our toy models had $d_{\text{model}} = 384$ and $V = 28$ ($d / V = 13.7$), leaving plenty of geometric room for all 28 character axes to sit nearly orthogonally in residual space—the exact reason `FastICA` on `W_fc.0` worked cleanly! Real LLMs invert that ratio by two orders of magnitude ($V \approx 100\text{k}–150\text{k}$ subword tokens packed into $d \approx 1\text{k}–8\text{k}$, $d / V \ll 0.1$). Unlabeled basis recovery via `FastICA` cannot directly separate 100,000 superposed tokens; weight-space reading at scale must instead rely on known embedding anchors (`W_emb` / `W_out`) or overcomplete sparse dictionary methods.
2. **Depth and nonlinear gating multiply quickly:** Even with only 4 ReLU layers, context-dependent gating hid Python's indentation circuit from linear matrix probes. At 24–80+ layers with SwiGLU MLPs, RoPE, grouped-query attention, and multi-hop routing, pure static linear products decay rapidly across layers.
3. **Search cost scales combinatorially:** Exhaustive cross-head comparisons ($24 \times 24$) and full SVDs on `384 × 1536` tensors take milliseconds. On a 1B–70B model with thousands of attention heads and gigabyte MLP projections, naive exploration is infeasible without hierarchical triage.
4. **Why Part 2's hybrid protocol is the right bridge:** These findings directly illuminate the design of **Part 2** (weight-space improvement on Qwen3.5-0.8B and d1-omni-600M, see [`README.md`](../README.md)). Part 1 shows that **pure weight-space algebra already excels at structural circuit localization** (100% copying-head recall, 0.92–0.95 F1 including incipient heads, 4× above static baselines), whereas **pure weight-only decoding hits sharp ceilings on nonlinear gating and ambiguity**. Giving an editing LLM direct weight access *paired with* a small, budgeted set of forward probes (`evaluate` + `probe`, as in Part 2) gets the best of both worlds: targeted activations immediately break ReLU-gating and superposition ambiguities, while algebraic weight inspection pinpoints *which* subspaces and heads to edit.
5. **Dual-use & model-privacy takeaway:** Conversely, Fable's `model_b` Attempt 2 result carries a sobering lesson for weight security and privacy. Even after completely deleting a model's tokenizer, embedding matrix, and output head—and forbidding forward passes—a frontier LLM recovered recognizable linguistic phonotactics (`z/c/s → h`, `a → n → g`, forbidden word-initial `i`/`u`) directly from middle-block weights. Stripping input/output interfaces obscures a model's training distribution from casual inspection, but does **not** erase its recoverable statistical fingerprint against an automated weight-space analyst.
