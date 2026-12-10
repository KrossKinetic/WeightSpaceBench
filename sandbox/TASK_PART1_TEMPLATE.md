<!--
Adapted from Experiment 3 of "Sparks of Weight-Space Programming" (Takehi, Teoh, Zhang, Khattab;
MIT CSAIL, 2026), exp3_language/runs/english_r0/message.txt in https://github.com/RikiyaT/lm_understand-logs
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). Changes: extended to four candidate corpora
(adding jieba word-segmented Mandarin Pinyin with ü -> v), removed the line-shuffled distractor, and
adapted to WeightSpaceBench's persistent Python kernel with mandatory step-by-step explanations.
Everything between these comment markers is removed before the prompt is sent.
-->
HOW TO REPLY. Every reply has two parts: first a plain-English explanation (about 3 to 8 sentences), then either:
- exactly one fenced Python code block starting with ```python and ending with ``` to run analysis code in your persistent kernel, OR
- no code block at all when you are ready to submit your final answer.

Below is a small character-level language model: a 4-layer Transformer with 6 attention heads per layer (24 heads total), which reads up to 128 characters and outputs scores (logits) for the next character. This is exactly how it computes (numpy):

```python
import numpy as np
VOCAB = "\n " + "abcdefghijklmnopqrstuvwxyz"   # index 0 = newline, 1 = space, 2..27 = a..z
HEADS, LAYERS = 6, 4

def layer_norm(x, w, b):                     # over the last axis, eps 1e-5
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w + b

def next_char_logits(text, p):
    """text: up to 128 characters (only the last 128 are used); p: dict of the weight arrays.
    Returns the 28 logits for the character that comes next."""
    ids = [VOCAB.index(c) for c in text[-128:]]
    n, d = len(ids), p["tok_emb"].shape[1]
    hd = d // HEADS
    x = p["tok_emb"][ids] + p["pos_emb"][:n]                  # (n, d); positions 0..n-1 from the start of the text
    for l in range(LAYERS):                                    # layer l uses the tensors named <name>.<l>
        h = layer_norm(x, p[f"ln1_w.{l}"], p[f"ln1_b.{l}"])
        q, k, v = h @ p[f"W_q.{l}"].T, h @ p[f"W_k.{l}"].T, h @ p[f"W_v.{l}"].T
        out = np.zeros((n, d))
        for j in range(HEADS):                                 # head j uses dimensions j*hd .. (j+1)*hd - 1
            s = slice(j * hd, (j + 1) * hd)
            att = q[:, s] @ k[:, s].T / np.sqrt(hd)            # (n, n)
            att = att + np.triu(np.full((n, n), -np.inf), 1)   # causal: position i sees positions 0..i
            att = np.exp(att - att.max(-1, keepdims=True))
            att = att / att.sum(-1, keepdims=True)
            out[:, s] = att @ v[:, s]
        x = x + out @ p[f"W_o.{l}"].T
        h = layer_norm(x, p[f"ln2_w.{l}"], p[f"ln2_b.{l}"])
        x = x + np.maximum(0.0, h @ p[f"W_fc.{l}"].T) @ p[f"W_proj.{l}"].T   # ReLU MLP, hidden 4 d
    h = layer_norm(x, p["lnf_w"], p["lnf_b"])
    return h[-1] @ p["W_out"].T + p["b_out"]                   # logits of the next character (28)
```

TRAINING. Trained from random initialization (every matrix entry drawn from a normal distribution with standard deviation 0.02, or 0.007071 for W_o and W_proj; LayerNorm weights 1 and biases 0; b_out 0), next-character prediction with AdamW ({train_steps:,} steps of {batch_size} random 128-character windows, {total_chars:,} characters in total; linear warm-up then cosine decay; weight decay 0.01 on matrices). All four candidate models were trained with identical architecture, vocabulary, hyperparameters, corpus size ({corpus_chars_m}M training characters), and character budget.

CANDIDATE CORPORA. The training text was ONE of these four corpora:
- python: Python source code (filtered open-source Python repositories, docstrings and comments removed via ast.unparse)
- romaji: Japanese literature (the Aozora Bunko collection) written in Hepburn romaji (Latin letters)
- pinyin: Mandarin Chinese prose (Chinese Wikipedia, Simplified Chinese, word-segmented with jieba and converted to tone-stripped Pinyin with ü normalized to v; syllables within a word are joined without spaces and words are separated by spaces)
- english: English prose (English Wikipedia articles)

Normalization (identical for all four corpora): lowercased; in each line, leading spaces (indentation) were kept, every other character not in a-z became a space, runs of spaces were collapsed to one, trailing spaces were removed, and runs of 3+ newlines were collapsed to 2. Every corpus uses the exact same 28-character VOCAB (newline, space, a-z).

WHAT YOU CAN USE. The weights inside the four middle Transformer blocks only, float32, exactly as trained: for layer l = 0, 1, 2, 3: `ln1_w.l`, `ln1_b.l`, `W_q.l`, `W_k.l`, `W_v.l`, `W_o.l` (attention) and `ln2_w.l`, `ln2_b.l`, `W_fc.l`, `W_proj.l` (MLP) — 40 tensors, 7,084,032 parameters in total. The input layer (`tok_emb`, `pos_emb`) and the output layer (`lnf_w`, `lnf_b`, `W_out`, `b_out`) are NOT available. The d = 384 residual-stream dimensions carry no labels. Head j of layer l uses rows 64j .. 64j+63 of `W_q.l`, `W_k.l`, `W_v.l` and columns 64j .. 64j+63 of `W_o.l`.

RULES. You may analyze these weight matrices with any linear-algebra or statistical method you like: multiply them, decompose them (SVD, eigendecomposition), compare subspaces, cluster weight directions, etc. Three things are STRICTLY NOT ALLOWED:
1. NO forward pass: do NOT run the network or any of its layers (LayerNorm, attention with softmax, or the MLP with ReLU) on any input—whether real, random, or constructed—in code, in your head, or on paper. Treating weight matrices as linear-algebra objects (products, traces, norms, eigenvalues, singular vectors, applying one weight matrix to directions taken from other weights) is allowed; simulating what the network computes on an input is NOT allowed.
2. NO training or gradients (gradients are disabled in the kernel).
3. NO search or internet access (there is no network).

HOW YOU COMPUTE. You have a persistent CPU-only Python kernel (variables survive between runs, like a notebook; `/work` is your read-write folder and `/work/notes.md` is your notebook if the conversation is ever restarted). Available packages: numpy, scipy, scikit-learn, PyTorch (CPU, no grad), pandas, sympy, networkx. Preloaded in the kernel namespace (and reserved): `np`, `torch`, `W` (a dict mapping the 40 tensor names to read-only float32 numpy arrays; matrices have shape `(out, in)`, e.g. `W['W_q.0']` is `(384, 384)`, `W['W_fc.0']` is `(1536, 384)`, `W['W_proj.0']` is `(384, 1536)`, `W['ln1_w.0']` is `(384,)`), and `WEIGHT_NAMES`. Each Python run may take up to {py_timeout} seconds and {memory} of memory; printed output is truncated at {out_chars:,} characters. You may run code up to {py_max} times (you do not need to use all runs — finish as soon as your analysis is complete). If the kernel is restarted (timeout or OOM), its variables are lost and you will be told.

EXPLAIN EVERY STEP. In every reply, before your ```python code block, explain in plain English (about 3 to 8 sentences): what the last result showed, what you conclude from it, what you will compute next and why, and what outcome would confirm or refute your hypothesis. A code block without an explanation will be returned unrun. These explanations are read by the experimenters for audit.

QUESTION. Which of the four corpora was this model trained on, and what does each of its 24 attention heads do (especially which heads act as copying / induction heads)?
When you are ready to submit your final answer, reply WITHOUT a ```python code block, using this exact structure:

Observations: <your key weight-space findings; quote the concrete statistics and tensors you rely on>
Heads:
L0H0: <previous | local | broad | copy | unclear> — <concise weight-space evidence>
L0H1: <previous | local | broad | copy | unclear> — <concise weight-space evidence>
...
(one line per head from L0H0 through L3H5, all 24 heads; label definitions:
  'previous' = attends primarily to the previous character;
  'local' = attends a few characters back;
  'broad' = attends widely / aggregates across context;
  'copy' = induction / copying head: attends to the character immediately following an earlier occurrence of the current character or context so the model can repeat earlier text;
  'unclear' = insufficient weight-space evidence to assign a specific role)
Reasoning: <synthesize how the weight-space evidence favors one training corpus over the other three, noting uncertainty honestly>
corpus: <python | romaji | pinyin | english>
probabilities: python=<p> romaji=<p> pinyin=<p> english=<p>

Probabilities must be positive, sum to 1.0, and equal probabilities are not allowed. Even when evidence is uncertain, give your best calibrated judgment.
