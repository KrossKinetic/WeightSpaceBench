"""Non-LLM weight-statistics baselines for Part 1 copying-head (induction) detection.

Computes pure linear-algebra composition scores across the 40 stripped middle-block weight matrices
(zero forward passes, zero LLM reasoning), providing the floor specified in Proposal.md:
  1. `k_comp_frob`:        Elhage-style K-composition Frobenius norm across earlier->later head pairs.
  2. `qk_ov_trace`:        Directional centered LN-weighted QK-OV trace alignment tr(M_a B_e) / (||M_a|| ||B_e||).
  3. `rot_filtered_trace`: Directional QK-OV trace alignment weighted by the earlier head's rotational QK spectrum
                           (imaginary eigenvalue share of M_e, identifying positional/previous-token precursors).

Also reports exact random-chance baselines for 4-way language ID and 24-head copying-head detection.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _head_matrices(blocks: dict[str, np.ndarray], layers: int = 4, heads: int = 6) -> dict[tuple[int, int], dict]:
    """Compute per-head centered LN-weighted QK (M), OV (B), and K-read matrices."""
    d = blocks["W_q.0"].shape[0]
    hd = d // heads
    P = np.eye(d, dtype=np.float64) - np.full((d, d), 1.0 / d, dtype=np.float64)
    scale = 1.0 / math.sqrt(hd)
    out: dict[tuple[int, int], dict] = {}
    for l in range(layers):
        ln1 = blocks[f"ln1_w.{l}"].astype(np.float64)
        DP = ln1[:, None] * P  # diag(ln1_w) @ P
        Wq = blocks[f"W_q.{l}"].astype(np.float64)
        Wk = blocks[f"W_k.{l}"].astype(np.float64)
        Wv = blocks[f"W_v.{l}"].astype(np.float64)
        Wo = blocks[f"W_o.{l}"].astype(np.float64)
        for h in range(heads):
            s = slice(h * hd, (h + 1) * hd)
            wq, wk, wv, wo = Wq[s, :], Wk[s, :], Wv[s, :], Wo[:, s]
            # M = P D W_q^T W_k D P / sqrt(hd)
            q_eff = wq @ DP
            k_eff = wk @ DP
            M = (q_eff.T @ k_eff) * scale
            # B = P W_o W_v D P
            B = P @ (wo @ (wv @ DP))
            # Rotational QK score: imaginary energy fraction of eigenvalues of M (strong in prev-token heads).
            eigvals = np.linalg.eigvals(M)
            eig_energy = float(np.sum(np.abs(eigvals) ** 2)) + 1e-12
            imag_frac = float(np.sum(np.imag(eigvals) ** 2) / eig_energy)
            out[(l, h)] = {
                "M": M,
                "B": B,
                "k_eff": k_eff,
                "norm_M": float(np.linalg.norm(M, "fro")) + 1e-12,
                "norm_B": float(np.linalg.norm(B, "fro")) + 1e-12,
                "norm_k": float(np.linalg.norm(k_eff, "fro")) + 1e-12,
                "imag_frac": imag_frac,
            }
    return out


def score_blocks_weight_stats(blocks: dict[str, np.ndarray], layers: int = 4, heads: int = 6) -> dict[str, dict[str, float]]:
    """Score all 24 heads in one stripped checkpoint using pure weight-space linear algebra."""
    hm = _head_matrices(blocks, layers=layers, heads=heads)
    scores: dict[str, dict[str, float]] = {}
    for l2 in range(layers):
        for h2 in range(heads):
            name = f"L{l2}H{h2}"
            if l2 == 0:
                scores[name] = {
                    "k_comp_frob": 0.0,
                    "qk_ov_trace": 0.0,
                    "rot_filtered_trace": 0.0,
                    "best_precursor": "",
                    "imag_frac": round(hm[(l2, h2)]["imag_frac"], 4),
                }
                continue
            a = hm[(l2, h2)]
            best_frob = 0.0
            best_trace = -1e9
            best_rot = -1e9
            best_pre = ""
            for l1 in range(l2):
                for h1 in range(heads):
                    e = hm[(l1, h1)]
                    # 1. Elhage K-composition Frobenius norm: ||W_k_eff @ B_e||_F / (||W_k_eff||_F ||B_e||_F)
                    frob = float(np.linalg.norm(a["k_eff"] @ e["B"], "fro")) / (a["norm_k"] * e["norm_B"])
                    if frob > best_frob:
                        best_frob = frob
                    # 2. Directional QK-OV trace alignment: tr(M_a @ B_e) / (||M_a||_F ||B_e||_F)
                    # Note: tr(M_a @ B_e) == sum(M_a * B_e.T)
                    tr = float(np.sum(a["M"] * e["B"].T)) / (a["norm_M"] * e["norm_B"])
                    if tr > best_trace:
                        best_trace = tr
                        best_pre = f"L{l1}H{h1}"
                    # 3. Rotational-precursor weighted trace alignment
                    rot_tr = tr * math.sqrt(max(e["imag_frac"], 0.0))
                    if rot_tr > best_rot:
                        best_rot = rot_tr
            scores[name] = {
                "k_comp_frob": round(best_frob, 5),
                "qk_ov_trace": round(max(best_trace, 0.0), 5),
                "rot_filtered_trace": round(max(best_rot, 0.0), 5),
                "best_precursor": best_pre,
                "imag_frac": round(a["imag_frac"], 4),
            }
    return scores


# --------------------------------------------------------------------------- ranking & classification metrics


def auroc(y_true: list[int], y_score: list[float]) -> float | None:
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def average_precision(y_true: list[int], y_score: list[float]) -> float | None:
    n_pos = sum(y_true)
    if n_pos == 0:
        return None
    order = sorted(range(len(y_true)), key=lambda i: y_score[i], reverse=True)
    tp = 0
    ap = 0.0
    for rank, idx in enumerate(order, start=1):
        if y_true[idx] == 1:
            tp += 1
            ap += tp / rank
    return ap / n_pos


def prf1(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def evaluate_weight_stats_baseline(
    sandbox_models_dir: str | Path,
    heads_json_path: str | Path,
    *,
    induct_threshold: float = 0.20,
    z_threshold: float = 2.0,
) -> dict:
    """Evaluate all three non-LLM weight-statistics baselines across the packaged stripped models."""
    sb_dir = Path(sandbox_models_dir)
    heads_data = json.loads(Path(heads_json_path).read_text())
    methods = ("k_comp_frob", "qk_ov_trace", "rot_filtered_trace")
    per_model: dict[str, dict] = {}
    agg_true: list[int] = []
    agg_scores: dict[str, list[float]] = {m: [] for m in methods}
    agg_pred_z: dict[str, list[int]] = {m: [] for m in methods}
    agg_pred_topk: dict[str, list[int]] = {m: [] for m in methods}

    for mid, entry in sorted(heads_data.items()):
        npz_path = sb_dir / mid / "blocks.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing stripped blocks at {npz_path}")
        blocks = dict(np.load(npz_path, allow_pickle=False))
        ws = score_blocks_weight_stats(blocks)
        head_names = sorted(entry["heads"].keys())
        y_true = [1 if entry["heads"][h]["induct"] > induct_threshold else 0 for h in head_names]
        k_true = sum(y_true)
        agg_true.extend(y_true)

        model_res: dict[str, dict] = {"corpus": entry["corpus"], "true_copy_heads": entry["copy_heads"], "methods": {}}
        for m in methods:
            vals = [ws[h][m] for h in head_names]
            arr = np.array(vals, dtype=np.float64)
            mu, sd = float(arr.mean()), float(arr.std()) + 1e-12
            z = (arr - mu) / sd
            pred_z = [1 if zv > z_threshold else 0 for zv in z]
            top_idx = set(np.argsort(arr)[::-1][:k_true].tolist()) if k_true > 0 else set()
            pred_topk = [1 if i in top_idx else 0 for i in range(len(head_names))]

            agg_scores[m].extend(vals)
            agg_pred_z[m].extend(pred_z)
            agg_pred_topk[m].extend(pred_topk)

            model_res["methods"][m] = {
                "auroc": round(v, 4) if (v := auroc(y_true, vals)) is not None else None,
                "ap": round(v, 4) if (v := average_precision(y_true, vals)) is not None else None,
                "z_predicted": [head_names[i] for i, p in enumerate(pred_z) if p == 1],
                "z_metrics": prf1(y_true, pred_z),
                "oracle_topk_metrics": prf1(y_true, pred_topk),
                "top5": sorted(((ws[h][m], h) for h in head_names), reverse=True)[:5],
            }
        per_model[mid] = model_res

    n_total = len(agg_true)
    n_pos = sum(agg_true)
    p_pos = n_pos / max(n_total, 1)
    summary: dict[str, dict] = {}
    for m in methods:
        summary[m] = {
            "micro_auroc": round(v, 4) if (v := auroc(agg_true, agg_scores[m])) is not None else None,
            "micro_ap": round(v, 4) if (v := average_precision(agg_true, agg_scores[m])) is not None else None,
            f"z>{z_threshold}_micro": prf1(agg_true, agg_pred_z[m]),
            "oracle_topk_micro": prf1(agg_true, agg_pred_topk[m]),
        }

    return {
        "induct_threshold": induct_threshold,
        "z_threshold": z_threshold,
        "n_models": len(per_model),
        "n_heads_total": n_total,
        "n_copy_heads_total": n_pos,
        "random_baseline": {
            "language_id_accuracy": 0.25,
            "copy_head_base_rate": round(p_pos, 4),
            "copy_head_random_matched_rate_f1": round(p_pos, 4),
            "copy_head_random_half_f1": round(p_pos / (p_pos + 0.5), 4) if p_pos > 0 else 0.0,
        },
        "summary": summary,
        "per_model": per_model,
    }
