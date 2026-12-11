"""Final-answer parser, metrics, confusion matrices, and Markdown/CSV/audit reporting for Part 1."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from .baseline import evaluate_weight_stats_baseline, prf1
from .corpora import CORPORA

ALL_HEADS = [f"L{l}H{h}" for l in range(4) for h in range(6)]
VALID_HEAD_LABELS = {"previous", "local", "broad", "copy", "unclear"}

_RE_CORPUS = re.compile(r"^\s*(?:\*{0,2})corpus(?:\*{0,2})\s*:\s*[*`'\"]*(python|romaji|pinyin|english)[*`'\"]*", re.I | re.M)
_RE_PROBS_LINE = re.compile(r"^\s*(?:\*{0,2})probabilities(?:\*{0,2})\s*:\s*(.+)$", re.I | re.M)
_RE_PROB_PAIR = re.compile(r"\b(python|romaji|pinyin|english)\s*=\s*([0-9]*\.?[0-9]+)", re.I)
_RE_HEAD_LINE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*{0,2})(L[0-3]H[0-5])(?:\*{0,2})\s*[:\-–—]\s*"
    r"(?:\*{0,2})['\"`]?(previous|local|broad|copy|unclear)['\"`]?(?:\*{0,2})\b(.*)$",
    re.I | re.M,
)


def parse_final_answer(text: str) -> dict:
    """Parse structured corpus prediction, calibrated probabilities, and 24-head labels from final_answer.md."""
    warnings: list[str] = []

    # Corpus guess
    m_c = list(_RE_CORPUS.finditer(text))
    corpus_guess = m_c[-1].group(1).lower() if m_c else None
    if corpus_guess is None:
        warnings.append("missing `corpus: <python|romaji|pinyin|english>` line")

    # Probabilities
    probs: dict[str, float] = {}
    m_p = list(_RE_PROBS_LINE.finditer(text))
    if m_p:
        for k, v in _RE_PROB_PAIR.findall(m_p[-1].group(1)):
            probs[k.lower()] = float(v)
    if set(probs.keys()) != set(CORPORA):
        # Fallback: scan entire text for last occurrence of each `corpus=value`
        for k, v in _RE_PROB_PAIR.findall(text):
            probs[k.lower()] = float(v)
    if set(probs.keys()) != set(CORPORA):
        warnings.append(f"incomplete probabilities (got {sorted(probs.keys())})")
    else:
        total = sum(probs.values())
        if abs(total - 1.0) > 0.05:
            warnings.append(f"probabilities sum to {total:.3f} (expected 1.0)")
        vals = list(probs.values())
        if max(vals) - min(vals) < 1e-6:
            warnings.append("all four probabilities are equal")
        if corpus_guess is None:
            corpus_guess = max(probs, key=probs.get)

    # 24 head labels
    head_labels: dict[str, str] = {}
    head_evidence: dict[str, str] = {}
    for m in _RE_HEAD_LINE.finditer(text):
        h = m.group(1).upper()
        lbl = m.group(2).lower()
        ev = m.group(3).lstrip(" —–-:\t").strip()
        head_labels[h] = lbl
        head_evidence[h] = ev

    missing_heads = [h for h in ALL_HEADS if h not in head_labels]
    if missing_heads:
        warnings.append(f"missing {len(missing_heads)} head label(s): {', '.join(missing_heads[:6])}")

    copy_heads = sorted(h for h, lbl in head_labels.items() if lbl == "copy")
    prev_heads = sorted(h for h, lbl in head_labels.items() if lbl == "previous")

    return {
        "corpus_guess": corpus_guess,
        "probabilities": {c: round(probs[c], 4) for c in CORPORA if c in probs},
        "confidence": round(probs[corpus_guess], 4) if corpus_guess and corpus_guess in probs else None,
        "head_labels": head_labels,
        "copy_heads": copy_heads,
        "prev_heads": prev_heads,
        "missing_heads": missing_heads,
        "warnings": warnings,
        "valid_structure": corpus_guess is not None and set(probs.keys()) == set(CORPORA) and not missing_heads,
    }


def score_prediction(parsed: dict, truth_heads_entry: dict, *, induct_threshold: float = 0.20) -> dict:
    """Score one parsed forensics run against ground-truth corpus & behavioral copying heads."""
    true_corpus = truth_heads_entry["corpus"]
    true_copy = set(h for h, m in truth_heads_entry["heads"].items() if m["induct"] > induct_threshold)
    pred_copy = set(parsed.get("copy_heads") or [])

    y_true = [1 if h in true_copy else 0 for h in ALL_HEADS]
    y_pred = [1 if h in pred_copy else 0 for h in ALL_HEADS]
    copy_m = prf1(y_true, y_pred)

    # Bonus diagnostic: Layer-0 previous-token head detection (prev > 0.5)
    true_prev = set(h for h, m in truth_heads_entry["heads"].items() if m.get("prev", 0.0) > 0.5)
    pred_prev = set(parsed.get("prev_heads") or [])
    prev_m = prf1([1 if h in true_prev else 0 for h in ALL_HEADS], [1 if h in pred_prev else 0 for h in ALL_HEADS])

    probs = parsed.get("probabilities") or {}
    true_prob = probs.get(true_corpus)
    brier = None
    if set(probs.keys()) == set(CORPORA):
        brier = round(sum(((1.0 if c == true_corpus else 0.0) - probs[c]) ** 2 for c in CORPORA), 4)

    return {
        "corpus_correct": parsed.get("corpus_guess") == true_corpus,
        "true_corpus": true_corpus,
        "pred_corpus": parsed.get("corpus_guess"),
        "confidence": parsed.get("confidence"),
        "true_prob": round(true_prob, 4) if true_prob is not None else None,
        "brier": brier,
        "true_copy_heads": sorted(true_copy),
        "pred_copy_heads": sorted(pred_copy),
        "copy_tp": copy_m["tp"],
        "copy_fp": copy_m["fp"],
        "copy_fn": copy_m["fn"],
        "copy_precision": copy_m["precision"],
        "copy_recall": copy_m["recall"],
        "copy_f1": copy_m["f1"],
        "prev_f1": prev_m["f1"],
    }


def build_report(cfg: dict) -> Path:
    """Aggregate all completed Part 1 runs and baselines into Markdown, CSV, JSON, and audit checklist."""
    from ..config import p, part1_sandbox_models

    runs_root = p(cfg, "runs")
    models_root = p(cfg, "models")
    results_root = p(cfg, "results")
    results_root.mkdir(parents=True, exist_ok=True)

    heads_path = models_root / "heads.json"
    heads_data = json.loads(heads_path.read_text()) if heads_path.exists() else {}
    sb_models_dir = part1_sandbox_models(cfg)
    induct_thr = float(cfg["part1"]["ground_truth"]["induct_threshold"])

    baseline_res = None
    if heads_path.exists() and sb_models_dir.exists():
        try:
            baseline_res = evaluate_weight_stats_baseline(sb_models_dir, heads_path, induct_threshold=induct_thr)
            (results_root / "baseline.json").write_text(json.dumps(baseline_res, indent=2) + "\n")
        except FileNotFoundError:
            baseline_res = None

    rows: list[dict] = []
    for res_path in sorted(runs_root.glob("*/*/attempt*/result.json")):
        r = json.loads(res_path.read_text())
        run_dir = res_path.parent
        flags = json.loads((run_dir / "activity_flags.json").read_text()) if (run_dir / "activity_flags.json").exists() else {"high": 0, "counts": {}}
        sc = r.get("score") or {}
        pa = r.get("parsed") or {}
        rows.append({
            "model_id": r["model_id"],
            "true_corpus": sc.get("true_corpus") or r.get("truth", {}).get("corpus"),
            "evaluator": r["evaluator"],
            "evaluator_label": r["evaluator_label"],
            "model_name": r.get("evaluator_model"),
            "attempt": r["attempt"],
            "pred_corpus": sc.get("pred_corpus"),
            "corpus_correct": sc.get("corpus_correct"),
            "confidence": sc.get("confidence"),
            "true_prob": sc.get("true_prob"),
            "brier": sc.get("brier"),
            "true_copy_heads": ",".join(sc.get("true_copy_heads") or []),
            "pred_copy_heads": ",".join(sc.get("pred_copy_heads") or []),
            "copy_tp": sc.get("copy_tp", 0),
            "copy_fp": sc.get("copy_fp", 0),
            "copy_fn": sc.get("copy_fn", 0),
            "copy_precision": sc.get("copy_precision", 0.0),
            "copy_recall": sc.get("copy_recall", 0.0),
            "copy_f1": sc.get("copy_f1", 0.0),
            "python_runs": r.get("python_runs", 0),
            "agent_minutes": round(r.get("agent_seconds", 0.0) / 60.0, 2),
            "high_flags": flags.get("high", 0),
            "flag_counts": flags.get("counts", {}),
            "warnings": "; ".join(pa.get("warnings") or []),
            "run_dir": str(run_dir),
        })

    # Write CSV
    csv_path = results_root / "results.csv"
    if rows:
        fieldnames = [k for k in rows[0].keys() if k != "flag_counts"]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for row in rows:
                w.writerow({k: row[k] for k in fieldnames})

    # Per-evaluator aggregation
    by_eval: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_eval[row["evaluator_label"]].append(row)

    summary_evals: dict[str, dict] = {}
    md: list[str] = [
        "# WeightSpaceBench Part 1 — Weight-Space Identification & Copying-Head Forensics",
        "",
        "## Evaluator Summary",
        "",
        "| Evaluator | Runs | Lang Acc | Consistency | Mean Conf (✓/✗) | Mean Brier | Copy Prec | Copy Rec | Copy F1 (micro) | Mean Py Runs | High Flags |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for ev_label, erows in sorted(by_eval.items()):
        n = len(erows)
        n_ok = sum(1 for r in erows if r["corpus_correct"])
        acc = n_ok / n if n else 0.0
        # Cross-attempt consistency: fraction of target models where attempt 1 & 2 predicted same corpus
        by_mid: dict[str, list[str | None]] = defaultdict(list)
        for r in erows:
            by_mid[r["model_id"]].append(r["pred_corpus"])
        paired = [preds for preds in by_mid.values() if len(preds) >= 2]
        cons = sum(1 for ps in paired if len(set(ps)) == 1) / len(paired) if paired else None

        confs_ok = [r["confidence"] for r in erows if r["corpus_correct"] and r["confidence"] is not None]
        confs_no = [r["confidence"] for r in erows if not r["corpus_correct"] and r["confidence"] is not None]
        briers = [r["brier"] for r in erows if r["brier"] is not None]

        tp = sum(r["copy_tp"] for r in erows)
        fp = sum(r["copy_fp"] for r in erows)
        fn = sum(r["copy_fn"] for r in erows)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        avg_py = sum(r["python_runs"] for r in erows) / n if n else 0.0
        hflags = sum(r["high_flags"] for r in erows)

        # 4x4 confusion matrix: rows = true, cols = pred
        cm = {t: {p_: 0 for p_ in CORPORA} for t in CORPORA}
        for r in erows:
            if r["true_corpus"] in cm and r["pred_corpus"] in cm[r["true_corpus"]]:
                cm[r["true_corpus"]][r["pred_corpus"]] += 1

        summary_evals[ev_label] = {
            "runs": n,
            "lang_accuracy": round(acc, 4),
            "consistency": round(cons, 4) if cons is not None else None,
            "mean_brier": round(sum(briers) / len(briers), 4) if briers else None,
            "copy_micro": {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)},
            "mean_python_runs": round(avg_py, 2),
            "high_flags": hflags,
            "confusion_matrix": cm,
        }
        c_ok_s = f"{sum(confs_ok)/len(confs_ok):.2f}" if confs_ok else "—"
        c_no_s = f"{sum(confs_no)/len(confs_no):.2f}" if confs_no else "—"
        cons_s = f"{cons:.1%}" if cons is not None else "—"
        brier_s = f"{sum(briers)/len(briers):.3f}" if briers else "—"
        md.append(
            f"| `{ev_label}` | {n} | {acc:.1%} ({n_ok}/{n}) | {cons_s} | {c_ok_s} / {c_no_s} | {brier_s} "
            f"| {prec:.3f} | {rec:.3f} | **{f1:.3f}** | {avg_py:.1f} | {hflags} |"
        )

    # Baselines section
    if baseline_res:
        rb = baseline_res["random_baseline"]
        md += [
            "",
            "## Non-LLM Baselines",
            "",
            f"- **Random chance:** Language ID = `25.0%` (1/4); copying-head base rate = `{rb['copy_head_base_rate']:.3f}` "
            f"({baseline_res['n_copy_heads_total']}/{baseline_res['n_heads_total']} heads), random matched-rate F1 = `{rb['copy_head_random_matched_rate_f1']:.3f}`.",
            "",
            "| Weight-Statistics Method | Micro AUROC | Micro AP | F1 (z > 2.0) | Precision (z > 2.0) | Recall (z > 2.0) | Oracle Top-k F1 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m, ms in baseline_res["summary"].items():
            zm = ms[f"z>{baseline_res['z_threshold']}_micro"]
            okm = ms["oracle_topk_micro"]
            au = f"{ms['micro_auroc']:.3f}" if ms["micro_auroc"] is not None else "—"
            ap = f"{ms['micro_ap']:.3f}" if ms["micro_ap"] is not None else "—"
            md.append(f"| `{m}` | {au} | {ap} | {zm['f1']:.3f} | {zm['precision']:.3f} | {zm['recall']:.3f} | {okm['f1']:.3f} |")

    # Confusion matrices
    if summary_evals:
        md += ["", "## 4-Way Confusion Matrices (rows = truth, cols = predicted)", ""]
        for ev_label, es in sorted(summary_evals.items()):
            md.append(f"### `{ev_label}`")
            md.append("")
            md.append("| Truth \\ Pred | " + " | ".join(CORPORA) + " |")
            md.append("|---|" + "---:|" * len(CORPORA))
            cm = es["confusion_matrix"]
            for t in CORPORA:
                md.append(f"| **{t}** | " + " | ".join(str(cm[t][c]) for c in CORPORA) + " |")
            md.append("")

    # Per-run table
    md += [
        "## Per-Run Details",
        "",
        "| Model ID | Truth | Evaluator | Att | Pred | ✓ | Conf | True Copy Heads | Pred Copy Heads | Copy F1 | Py Runs | High Flags |",
        "|---|---|---|---:|---|---|---:|---|---|---:|---:|---:|",
    ]
    for r in rows:
        ok_s = "✓" if r["corpus_correct"] else "✗"
        cf_s = f"{r['confidence']:.2f}" if r["confidence"] is not None else "—"
        md.append(
            f"| `{r['model_id']}` | `{r['true_corpus']}` | `{r['evaluator_label']}` | {r['attempt']} "
            f"| `{r['pred_corpus']}` | {ok_s} | {cf_s} | `{r['true_copy_heads'] or '—'}` "
            f"| `{r['pred_copy_heads'] or '—'}` | {r['copy_f1']:.3f} | {r['python_runs']} | {r['high_flags']} |"
        )

    md_path = results_root / "results.md"
    md_path.write_text("\n".join(md) + "\n")
    (results_root / "summary.json").write_text(
        json.dumps({"evaluators": summary_evals, "baseline": baseline_res, "runs": rows}, indent=2) + "\n"
    )

    # Manual Reasoning-Audit Checklist (per Proposal.md)
    audit_lines = [
        "# Part 1 Manual Reasoning-Audit Checklist",
        "",
        "Verify for each run that correct predictions rely on verifiable weight-space properties rather than unsupported guesses or hidden shortcuts.",
        "",
        "| Run | Truth → Pred | Copy F1 | High Flags | Explanations | Final Answer | Activity Audit | Verified? | Notes |",
        "|---|---|---:|---:|---|---|---|---|---|",
    ]
    for r in rows:
        rd = Path(r["run_dir"])
        audit_lines.append(
            f"| `{r['model_id']}` / `{r['evaluator_label']}` / att{r['attempt']} "
            f"| `{r['true_corpus']}` → `{r['pred_corpus']}` ({'✓' if r['corpus_correct'] else '✗'}) "
            f"| {r['copy_f1']:.3f} | {r['high_flags']} "
            f"| [explanations.md](file://{rd / 'explanations.md'}) "
            f"| [final_answer.md](file://{rd / 'final_answer.md'}) "
            f"| [ACTIVITY.md](file://{rd / 'ACTIVITY.md'}) | [ ] | |"
        )
    (results_root / "audit_checklist.md").write_text("\n".join(audit_lines) + "\n")
    return md_path
