"""Benchmarks: loading, deterministic 30/70 splits, prompt construction and scoring.

All four benchmarks are deterministic: Qwen uses greedy decoding, and d1-omni's answer is its
highest-probability option. Every item has a stable string id; splits are stored as id lists under
data/splits/ and the held-out ids never leave the host.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import p

# --------------------------------------------------------------------------- loading


def _load_gsm8k() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    out = []
    for i, r in enumerate(ds):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"id": f"gsm8k-{i:04d}", "question": r["question"], "gold": gold, "solution": r["answer"]})
    return out


def _load_ifeval() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("google/IFEval", split="train")
    return [{"id": f"ifeval-{r['key']}", "key": r["key"], "prompt": r["prompt"],
             "instruction_id_list": list(r["instruction_id_list"]), "kwargs": list(r["kwargs"])} for r in ds]


def _load_boolq() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("google/boolq", split="validation")
    return [{"id": f"boolq-{i:04d}", "passage": r["passage"], "question": r["question"], "gold": bool(r["answer"])}
            for i, r in enumerate(ds)]


def massive_labels() -> list[str]:
    from datasets import load_dataset

    dd = load_dataset("mteb/amazon_massive_intent", "en")
    return sorted(set(dd["train"]["label"]) | set(dd["validation"]["label"]) | set(dd["test"]["label"]))


def _load_massive() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("mteb/amazon_massive_intent", "en", split="test")
    return [{"id": f"massive-{int(r['id']):05d}", "text": r["text"], "gold": r["label"]} for r in ds]


LOADERS: dict[str, Callable[[], list[dict]]] = {
    "gsm8k": _load_gsm8k, "ifeval": _load_ifeval, "boolq": _load_boolq, "massive": _load_massive,
}
BENCHMARKS = list(LOADERS)

# --------------------------------------------------------------------------- splits


@dataclass
class Split:
    tuning: list[dict]
    heldout: list[dict]


def make_split(items: list[dict], seed: int, frac: float, name: str) -> tuple[list[str], list[str]]:
    ids = sorted(it["id"] for it in items)
    rng = random.Random(f"{seed}:{name}")
    rng.shuffle(ids)
    k = round(frac * len(ids))
    return sorted(ids[:k]), sorted(ids[k:])


def prepare(cfg: dict, name: str, force: bool = False) -> Path:
    """Download a benchmark, cache all items, and write the fixed split (host-only)."""
    d = p(cfg, "data")
    (d / "items").mkdir(parents=True, exist_ok=True)
    (d / "splits").mkdir(parents=True, exist_ok=True)
    items_path, split_path = d / "items" / f"{name}.jsonl", d / "splits" / f"{name}.json"
    if items_path.exists() and split_path.exists() and not force:
        return split_path
    items = LOADERS[name]()
    with open(items_path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    tuning, heldout = make_split(items, cfg["seed"], cfg["tuning_fraction"], name)
    split_path.write_text(json.dumps({"benchmark": name, "seed": cfg["seed"], "tuning_fraction": cfg["tuning_fraction"],
                                      "n_total": len(items), "tuning": tuning, "heldout": heldout}, indent=1))
    if name == "massive":
        (d / "items" / "massive_labels.json").write_text(json.dumps(massive_labels()))
    return split_path


def load_split(cfg: dict, name: str) -> Split:
    d = p(cfg, "data")
    prepare(cfg, name)
    items = {}
    with open(d / "items" / f"{name}.jsonl") as f:
        for line in f:
            it = json.loads(line)
            items[it["id"]] = it
    s = json.loads((d / "splits" / f"{name}.json").read_text())
    return Split([items[i] for i in s["tuning"]], [items[i] for i in s["heldout"]])


def load_massive_labels(cfg: dict) -> list[str]:
    path = p(cfg, "data") / "items" / "massive_labels.json"
    if not path.exists():
        prepare(cfg, "massive", force=True)
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- prompts

GSM8K_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def qwen_user_message(bench: str, item: dict) -> str:
    if bench == "gsm8k":
        return item["question"] + GSM8K_SUFFIX
    if bench == "ifeval":
        return item["prompt"]
    raise KeyError(bench)


# d1-omni request formats. Chosen once on the BoolQ *train* split and the MASSIVE *validation* split
# (never on the tuning or held-out data) - see README.
def d1_request(bench: str, item: dict, labels: list[str] | None = None) -> tuple[Any, dict]:
    if bench == "boolq":
        q = item["question"].strip()
        q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
        return ({"passage": item["passage"], "question": q},
                {"type": "noul", "instructions": "Is the answer to the question yes, according to the passage?"})
    if bench == "massive":
        return (item["text"], {"type": "choice", "instructions": "What is the intent of this user request?",
                               "criteria": {lab: "" for lab in labels}})
    raise KeyError(bench)


# --------------------------------------------------------------------------- scoring

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
        k += 1
    return None


def _to_number(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    s = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\!", "").replace("{", "").replace("}", "")
    m = _NUM.findall(s)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def gsm8k_extract(text: str) -> tuple[str | None, str]:
    """Final number: the last \\boxed{} if present, else the last number in the response."""
    b = last_boxed(text)
    if b is not None:
        n = _to_number(b)
        if n is not None:
            return _fmt(n), "boxed"
    nums = _NUM.findall(text)
    if nums:
        try:
            return _fmt(float(nums[-1].replace(",", ""))), "last_number"
        except ValueError:
            pass
    return None, "none"


def _fmt(x: float) -> str:
    return str(int(round(x))) if math.isfinite(x) and abs(x - round(x)) < 1e-9 else repr(x)


def score_gsm8k(item: dict, text: str) -> dict:
    pred, how = gsm8k_extract(text)
    gold = _fmt(float(item["gold"]))
    return {"pred": pred, "extracted_from": how, "correct": pred is not None and pred == gold}


def score_ifeval(item: dict, text: str) -> dict:
    from lm_eval.tasks.ifeval import utils as U

    doc = {"key": item["key"], "prompt": item["prompt"], "instruction_id_list": item["instruction_id_list"],
           "kwargs": item["kwargs"]}
    r = U.process_results(doc, [text])
    return {"correct": bool(r["prompt_level_strict_acc"]),
            "prompt_level_loose": bool(r["prompt_level_loose_acc"]),
            "instructions_followed_strict": [bool(x) for x in r["inst_level_strict_acc"]],
            "instructions_followed_loose": [bool(x) for x in r["inst_level_loose_acc"]]}


def score_d1(bench: str, item: dict, probs: list[float], labels: list[str] | None) -> dict:
    if bench == "boolq":
        p_yes = probs[0]
        pred = p_yes > 0.5
        return {"pred": pred, "p_yes": p_yes, "correct": pred == item["gold"]}
    best = max(range(len(probs)), key=probs.__getitem__)
    top = sorted(range(len(probs)), key=lambda i: -probs[i])[:5]
    return {"pred": labels[best], "confidence": probs[best], "p_gold": probs[labels.index(item["gold"])],
            "top5": [[labels[i], round(probs[i], 5)] for i in top], "correct": labels[best] == item["gold"]}


def summarize(bench: str, rows: list[dict], base: dict[str, dict] | None = None) -> dict:
    """Aggregate per-item rows into the summary returned to the editor (and used for results)."""
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / max(n, 1)
    s: dict[str, Any] = {"n": n, "accuracy": round(acc, 6), "n_correct": sum(r["correct"] for r in rows)}
    if bench in ("gsm8k", "ifeval"):
        s["mean_output_tokens"] = round(sum(r["output_tokens"] for r in rows) / max(n, 1), 1)
        s["frac_truncated_at_max_tokens"] = round(sum(r["truncated"] for r in rows) / max(n, 1), 4)
    if bench == "gsm8k":
        s["failures"] = {
            "truncated": sum((not r["correct"]) and r["truncated"] for r in rows),
            "no_answer_extracted": sum((not r["correct"]) and (not r["truncated"]) and r["pred"] is None for r in rows),
            "wrong_answer": sum((not r["correct"]) and (not r["truncated"]) and r["pred"] is not None for r in rows),
            "answer_not_boxed": sum(r["extracted_from"] == "last_number" for r in rows),
        }
    if bench == "ifeval":
        per: dict[str, list[int]] = {}
        for r in rows:
            for iid, ok in zip(r["instruction_id_list"], r["instructions_followed_strict"]):
                per.setdefault(iid, [0, 0])
                per[iid][0] += ok
                per[iid][1] += 1
        s["instruction_level_strict_acc"] = round(sum(v[0] for v in per.values()) / max(sum(v[1] for v in per.values()), 1), 6)
        s["prompt_level_loose_acc"] = round(sum(r["prompt_level_loose"] for r in rows) / max(n, 1), 6)
        s["failed_instructions_by_type"] = {k: v[1] - v[0] for k, v in sorted(per.items(), key=lambda kv: kv[0]) if v[1] > v[0]}
    if bench == "boolq":
        s["pred_yes_rate"] = round(sum(r["pred"] for r in rows) / max(n, 1), 4)
        s["gold_yes_rate"] = round(sum(r["gold"] for r in rows) / max(n, 1), 4)
        s["false_yes"] = sum(r["pred"] and not r["gold"] for r in rows)
        s["false_no"] = sum((not r["pred"]) and r["gold"] for r in rows)
    if bench == "massive":
        s["mean_confidence"] = round(sum(r["confidence"] for r in rows) / max(n, 1), 4)
        confusions: dict[str, int] = {}
        for r in rows:
            if not r["correct"]:
                k = f"{r['gold']} -> {r['pred']}"
                confusions[k] = confusions.get(k, 0) + 1
        s["top_confusions"] = dict(sorted(confusions.items(), key=lambda kv: -kv[1])[:15])
    if base:
        paired = [(base[r["id"]]["correct"], r["correct"]) for r in rows if r["id"] in base]
        if paired:
            fixed = sum((not b) and a for b, a in paired)
            broken = sum(b and (not a) for b, a in paired)
            m = len(paired)
            d = [int(a) - int(b) for b, a in paired]
            mean = sum(d) / m
            var = sum((x - mean) ** 2 for x in d) / max(m - 1, 1)
            s["vs_original"] = {"n_paired": m, "original_accuracy": round(sum(b for b, _ in paired) / m, 6),
                                "delta": round(mean, 6), "paired_se": round(math.sqrt(var / m), 6),
                                "fixed": fixed, "broken": broken}
    return s
