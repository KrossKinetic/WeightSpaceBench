"""Scripted stand-in for an LLM editor: exercises every wsb tool once. Used by `wsbench selftest`."""
import json, sys
import wsb

s = wsb.spec()
print("spec:", s["target"], s["benchmark"], s["n_tuning"], "tuning items")
wsb.info()
names = [k for k, v in wsb.tensors(editable_only=True).items() if len(v["shape"]) == 2]
name = names[len(names) // 2]
try:
    frozen = next(k for k, v in wsb.tensors().items() if not v["editable"])
    wsb.save_edit(frozen, wsb.load_original(frozen))
    print("ERROR: frozen edit accepted"); sys.exit(1)
except PermissionError as e:
    print("frozen edit correctly refused:", e)
t = wsb.load_original(name)
t[0, 0] += 1e-3                                       # tiny no-op-ish edit
wsb.save_edit(name, t)
ids = [json.loads(l)["id"] for l in open(wsb.WORK / "tuning.jsonl")][:16]
r = wsb.evaluate(ids=ids, note="selftest subset eval", timeout=1800)
print(json.dumps({k: r.get(k) for k in ("ok", "summary", "budget_remaining", "error")}, indent=1)[:3000])
assert r["ok"], r
if s["target"] == "qwen":
    inputs = ["The capital of France is Paris.", {"prompt": "What is 2+3?", "completion": "2+3 = 5."}]
    cap = ["model.language_model.layers.3.mlp.down_proj", "model.language_model.layers.5"]
else:
    inputs = [{"state": {"passage": "The sky is blue.", "question": "Is the sky blue?"},
               "question": {"type": "noul", "instructions": "Is the answer to the question yes, according to the passage?"}}]
    cap = ["encoder.layers.3.feed_forward.w2", "head.head.layers.0"]
r = wsb.probe(inputs, capture=cap, timeout=600)
print(json.dumps({k: r.get(k) for k in ("ok", "summary", "activations_file", "error")}, indent=1)[:2000])
assert r["ok"], r
import numpy as np
z = np.load(wsb.WORK / r["activations_file"])
print("activation arrays:", {k: z[k].shape for k in list(z.keys())[:6]})
print(wsb.submit(1, note="selftest: submit request #1"))
print("SELFTEST OK")
