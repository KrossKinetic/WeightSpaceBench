# **WeightSpaceBench: Can LLMs Read and Improve Other Models from Their Weights Alone?**

CSE 354 Final Project Proposal · Manas Singh, Jinyu Yang · Nov 20, 2026

## **Overview**

WeightSpaceBench tests whether an LLM can work with another model using only its weights. Part 1 asks the LLM to identify what a small model was trained on. Part 2 asks it to raise a small model's benchmark score by editing the weights directly, with no gradient training.

Recent MIT work showed GPT-6 Astra raising Qwen3.5-0.8B's MATH-500 score from 7.9% to 48.1% this way \[1\]. A follow-up study found that such gains often did not hold on held-out questions \[2\]. We test the idea on a small scale, scoring on questions the editing LLM never saw.

## Part 1: Weight-Space Identification

**Question**. Can an LLM identify which language a small character-level language model was trained on – and locate its copying heads – from its middle Transformer blocks alone, without embeddings or forward passes?

**Setup**

\- Target models: four character-level Transformer language models with identical architecture – 4 layers, 6 attention heads per layer (24 heads total), hidden width d \= 384, and MLP width 1,536 (\~7.16M parameters) – trained from scratch with the same hyperparameters and character budget (\~164M characters, \~10k steps) until induction heads clearly form.

\- Corpora and vocabulary: all four models share the exact same 28-character vocabulary (lowercase a through z, space, and newline) so vocabulary size cannot leak the domain. Each model is trained on one corpus normalized to this alphabet:

  \- Python source code (filtered open-source repositories)

  \- Japanese romaji

  \- Mandarin Pinyin (tone-stripped; normalizing ü to v)

  \- English prose (Wikipedia)

\- Weight-only restriction: before evaluation, we strip both the input token-embedding matrix and the output unembedding head, leaving only the 4 middle Transformer blocks (attention projections, MLP weights, and layer norms). Because the character-to-vector mapping is removed, the model cannot be executed on text

\- Analyzing LLM: receives one anonymized model checkpoint at a time (without revealing its corpus label) and works in a CPU-only, network-free Python sandbox. It can inspect weight tensors freely but is forbidden from running forward passes. It is given the list of four candidate languages (Python, romaji, Pinyin, English) and asked to: (1) identify the training language with a confidence score, and (2) identify which of the 24 attention heads act as copying heads, explaining its weight-space evidence

\- Evaluators: Claude Opus 5.5 and Claude Fable 5.2 (primary), with 2 independent attempts each per target model (8 runs per evaluator across the 4 models). Budget and access permitting, we will also evaluate GPT-6.2 Sol, Gemini Neon, and Grok 4.7 under the same protocol.

**Baseline**

\- Random chance: 25.0% accuracy (1 in 4\) on language identification, and random selection over 24 heads for induction-head detection.

\- Weight-statistics baseline: a simple non-LLM heuristic that ranks heads by cross-layer QK/OV composition norms for induction-head detection, providing a floor for what basic linear-algebra statistics capture without LLM reasoning.

**Metrics**

\- Language identification accuracy across the 8 runs per evaluator (4 models × 2 attempts), plus cross-attempt consistency and a 4-way confusion matrix.

\- Induction-head detection precision, recall, and F1 over the 24 attention heads per model. Ground-truth copying heads are measured behaviorally on the intact models (before stripping embeddings) by running them on repeated random character sequences and computing each head's induction attention score; heads scoring above 0.2 are labeled copying heads.

\- Reasoning audit: manual verification that correct predictions rely on verifiable weight-space properties rather than unsupported guesses.

**Expected outcome**

Reproducing and extending Takehi et al. \[1\], we expect evaluators to locate induction heads with high F1 via algebraic QK/OV circuit analysis across layers. Language identification from middle blocks alone is harder – especially with four classes – so we expect lower accuracy and higher variance across attempts than in the original 3-way setup. Romaji should remain easiest to isolate (its final block writes into a lower-rank subspace because letters like l, q, v, and x do not occur), while adding Pinyin creates a stronger control. It shares a tight syllable structure with romaji while actively using all 26 Latin letters. Separating romaji from the other 3 – and separating Python from English – will test whether evaluators genuinely read structural weight-space signatures rather than relying on coarse rank cues.

## **Part 2: Weight-Space Improvement**

**Question.** Can an LLM improve a small model's score on a deterministic benchmark by editing its weights directly, and does the gain hold on unseen questions?

**Setup**

* **Target models:**  
  * (priority) d1-omni-600M (Liquid AI), a small decision model. Given a state and a typed question (yes/no, multiple choice, or score), it returns the answer and its probabilities in one forward pass, with no generated text.  
  * Qwen3.5-0.8B, a small language model.  
* **Benchmarks:**  
  * Qwen3.5-0.8B: GSM8K (exact match on the final number) and IFEval (rule-based checks), with greedy decoding.  
  * d1-omni-600M: BoolQ (yes/no questions about a passage) and MASSIVE intent, English (pick 1 of 60 intents for a user request), both scored by accuracy. The model's card already reports results on both, which gives a reference point.  
  * All four benchmarks are deterministic: Qwen uses greedy decoding, and d1-omni-600M's answer is its highest-probability option.  
* **Splits:** each benchmark is split 30/70 with a fixed random seed. The editing LLM can test against the 30% tuning set and never sees the 70% held-out set.  
  * Qwen3.5-0.8B: about 396 / 923 GSM8K questions and 162 / 379 IFEval questions.  
  * d1-omni-600M: about 981 / 2,289 BoolQ validation questions and 892 / 2,082 MASSIVE English test requests.  
* **Editing LLM:** works in a Python sandbox with tools to read weight tensors, write changes to them, and score the target model on the tuning set (up to 30 test evaluations per attempt). It gets no gradients and no training data.  
* **Editors:** GPT-6.2 Sol, Claude Opus 5.5, with 2 attempts each per benchmark.

**Baseline.** The original, unedited target models, scored on the same tuning and held-out sets.

**Metrics.** Benchmark score on the tuning set and on the held-out set, before and after the edit (accuracy on all four). The held-out score is the main result.

**Expected outcome.** We expect gains on GSM8K, mostly from fewer looping or cut-off answers, and smaller gains on the held-out set than on the tuning set. d1-omni-600M generates no text, so it has no loops to remove; any gain there has to come from better decisions, which makes it the harder test. 

## **References**

1. Takehi, Teoh, Zhang, Khattab. [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/). MIT CSAIL blog, Nov 2026\.  
2. Hu et al. [Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations](https://arxiv.org/abs/2611.09382). arXiv:2611.09382, 2026\.