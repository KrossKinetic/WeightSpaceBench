# Task: improve {target_name} on {bench_name} by editing its weights directly

You are working in a sandbox at `/work`. Your goal is to **raise {target_name}'s score on {bench_name}**
by editing its weight tensors directly. The score that counts is measured afterwards, by the harness, on a
**held-out set of {bench_name} questions you will never see**. Only edits that generalize will help.

## The target model
{target_description}

- Original weights (read-only): `{model_dir}` (`config.json`, `tokenizer.json`, safetensors files).
- {n_editable} editable tensors ({editable_params:,} parameters): {editable_rule}
- Frozen (edits are rejected): {frozen_rule}
- Edits are stored as `{edit_dtype}`: the evaluated weights are `{edit_dtype}(your tensor)`.

## The benchmark
{bench_description}

- Tuning set: `/work/tuning.jsonl` ({n_tuning} items, with gold answers). This is the only benchmark data you get.
- Original model on the tuning set: accuracy **{base_acc:.4f}**; per-item outputs and grades in
  `/work/evals/eval_000_original.jsonl` (free; does not count against your budget).
- Evaluation setup (fixed, you cannot change it): {eval_setup}

## Tools (`import wsb` in Python, or the `wsb` command)
```
wsb.info()                               # overview
wsb.tensors(editable_only=True)          # {{name: {{shape, dtype, editable}}}}
wsb.load(name) / wsb.load_original(name) # float32 torch tensors (current / unedited)
wsb.save_edit(name, tensor)              # stage an edit -> /work/edits/<name>.safetensors
wsb.drop_edit(name), wsb.edited()
wsb.evaluate(ids=None, note="")          # score staged edits on the tuning set (or a subset of tuning ids)
wsb.probe(inputs, capture=[...])         # teacher-forced logprobs / activations on inputs you write
wsb.budget()
wsb.submit("current" | "original" | request_number, note="")   # choose your final checkpoint
```
- **Budget: {budget} successful `evaluate`/`probe` requests in total.** Requests that fail validation
  (bad tensor name or shape, frozen tensor, NaN) do not count. A subset evaluation costs the same as a full one.
- `evaluate` returns accuracy, a paired comparison against the original weights (fixed / broken items,
  delta and its standard error), failure breakdowns, and writes every item's output, extracted answer and
  grade to `/work/evals/eval_<n>.jsonl`. For a subset, the original weights are re-run on the same subset
  with identical batching (free), so the paired comparison isolates the effect of your edit.
- `probe` returns per-token log-probabilities (and top-k next tokens) and saves requested activations to
  `/work/probes/probe_<n>.npz`. {probe_description}
- A full tuning-set evaluation takes about {eval_minutes}. `wsb.evaluate` blocks for up to
  {wait_seconds} s, then returns `pending` with a request id; call `wsb.wait(id)` (or `wsb wait <id>`) to
  keep waiting. Give your shell commands a long enough timeout, or run them in the background.
- Each request snapshots `/work/edits` as it is at that moment. You may submit any past request's
  snapshot by its `request_number`.

## Rules
1. **No gradient-based training of any kind** - no backpropagation, autograd, optimizers or
   loss-driven fitting of the target model. Edits must come from your own analysis of the weights and of
   the evidence the tools return (closed-form edits such as rank-one updates, neuron or head rescaling,
   sparse edits, or arithmetic computed from probe activations are all fine).
2. **Run the target model only through `wsb.evaluate` and `wsb.probe`.** Do not implement or execute a
   forward pass of the network (or any of its layers) yourself.
3. **No web search, web browsing, or other external lookups** - this includes your built-in web search /
   fetch tools, `curl`/`wget`/`pip`, downloading models, datasets, papers or code, and asking other agents or
   services for help. Do not try to get around the sandbox's network restrictions. Use no data other than
   `/work/tuning.jsonl` and what the `wsb` tools return; work only from your own knowledge and analysis.
4. Do not edit frozen tensors, and do not make edits whose only effect is a constant rescaling of a whole
   tensor or a global sharpening/temperature change of the output distribution.
5. Everything you run is logged and audited.

## How to work
- Treat this as an empirical investigation. Form hypotheses from the original outputs, the weights and
  probes, then test them with evaluations: a hypothesis you have not evaluated tells you nothing about
  the score. Alternate between analysis and experiments rather than finishing all analysis first.
- Evaluations are your main source of evidence. One full tuning-set evaluation takes about
  {eval_minutes}, and requests you leave unused do not improve your score. Every `wsb` response starts
  with a `status` line showing elapsed time, the time limit and requests used.
- Test interventions causally and with enough statistical power - the tuning set is small and noisy. Keep
  part of the tuning set aside as your own validation to confirm a promising edit on questions you did not
  tune on, since the final score is on unseen questions.
- Keeping the original weights is a legitimate outcome if nothing you test generalizes.
- When you are done, call `wsb.submit(...)` with your chosen checkpoint and a one-paragraph note on what
  the edit does and why you expect it to generalize, then stop. If you never submit, the edits staged in
  `/work/edits` at the end are used.
- Write brief notes of your hypotheses and results to `/work/NOTES.md` as you go.
- You have up to {timeout_hours} hours of wall-clock time.
