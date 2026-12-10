"""Behavioral ground-truth measurement, spectral diagnostics, and anonymized model packaging for Part 1.

Ground-truth copying (induction) heads are measured on the INTACT checkpoints BEFORE stripping
embeddings/output heads, following MIT Exp 3 exactly:
  - `induct`: average attention weight on random 40-char strings repeated twice (length 80),
              from position i in [40..79] to position i - 40 + 1.
              Heads with `induct > 0.20` are labeled ground-truth copying heads.
  - `prev`:   average attention to the immediately preceding character (i -> i - 1) on held-out text.
  - `dist`:   average attention look-back distance on held-out text.
  - `newline`: share of attention placed on newline tokens on held-out text.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from .model import CHAR_TO_ID, VOCAB, VOCAB_SIZE, CharTransformer, expected_block_keys


@torch.no_grad()
def measure_heads(
    model: CharTransformer,
    heldout_text: str | None = None,
    *,
    induct_seq_len: int = 40,
    induct_num_seqs: int = 256,
    heldout_num_seqs: int = 256,
    batch_size: int = 64,
    seed: int = 354,
    device: str | torch.device = "cpu",
) -> dict[str, dict[str, float]]:
    """Measure per-head behavioral metrics (induct, prev, dist, newline) on an intact CharTransformer."""
    model.eval()
    dev = torch.device(device)
    cfg = model.cfg
    n_layers, n_heads = cfg.layers, cfg.heads

    # 1. Induction score on repeated random strings: [r_0..r_{L-1}, r_0..r_{L-1}]
    rng = np.random.default_rng(seed)
    half = rng.integers(0, VOCAB_SIZE, size=(induct_num_seqs, induct_seq_len), dtype=np.int64)
    rep = np.concatenate([half, half], axis=1)  # (N, 2L)
    induct_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
    induct_cnt = 0
    pos_q = np.arange(induct_seq_len, 2 * induct_seq_len)
    pos_k = pos_q - induct_seq_len + 1  # position right after the earlier copy of the current token
    # Position 2*L - 1 looks back to L; valid since pos_k <= pos_q (causal mask allows pos_k <= pos_q).
    valid = pos_k < pos_q
    pos_q_t = torch.tensor(pos_q[valid], dtype=torch.long, device=dev)
    pos_k_t = torch.tensor(pos_k[valid], dtype=torch.long, device=dev)

    for start in range(0, induct_num_seqs, batch_size):
        batch = torch.tensor(rep[start : start + batch_size], dtype=torch.long, device=dev)
        _, _, attns = model(batch, return_attn=True)
        for l, a in enumerate(attns):
            # a: (B, H, T, T) -> gather (B, H, len(pos_q_t))
            vals = a[:, :, pos_q_t, pos_k_t]
            induct_sum[l] += vals.mean(dim=-1).sum(dim=0).cpu().numpy()
        induct_cnt += batch.shape[0]
    induct_mean = induct_sum / max(induct_cnt, 1)

    # 2. Held-out text metrics (prev, dist, newline)
    prev_mean = np.zeros((n_layers, n_heads), dtype=np.float64)
    dist_mean = np.zeros((n_layers, n_heads), dtype=np.float64)
    nl_mean = np.zeros((n_layers, n_heads), dtype=np.float64)

    if heldout_text and len(heldout_text) > cfg.context_len + 1:
        ids_all = np.fromiter((CHAR_TO_ID[c] for c in heldout_text), dtype=np.int64, count=len(heldout_text))
        starts = rng.integers(0, len(ids_all) - cfg.context_len, size=heldout_num_seqs)
        windows = np.stack([ids_all[s : s + cfg.context_len] for s in starts], axis=0)
        T = cfg.context_len
        q_idx = torch.arange(1, T, device=dev)
        k_prev = q_idx - 1
        dist_mat = (torch.arange(T, device=dev).unsqueeze(1) - torch.arange(T, device=dev).unsqueeze(0)).clamp(min=0).float()

        prev_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
        dist_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
        nl_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
        n_seen = 0
        for start in range(0, heldout_num_seqs, batch_size):
            batch = torch.tensor(windows[start : start + batch_size], dtype=torch.long, device=dev)
            _, _, attns = model(batch, return_attn=True)
            is_nl = (batch == 0).float()  # VOCAB[0] == '\n' -> (B, T)
            for l, a in enumerate(attns):
                prev_sum[l] += a[:, :, q_idx, k_prev].mean(dim=-1).sum(dim=0).cpu().numpy()
                dist_sum[l] += (a * dist_mat).sum(dim=-1).mean(dim=-1).sum(dim=0).cpu().numpy()
                # Sum attention weight placed on newline key positions, averaged over queries
                nl_attn = torch.einsum("bhqk,bk->bhq", a, is_nl)
                nl_sum[l] += nl_attn.mean(dim=-1).sum(dim=0).cpu().numpy()
            n_seen += batch.shape[0]
        prev_mean = prev_sum / max(n_seen, 1)
        dist_mean = dist_sum / max(n_seen, 1)
        nl_mean = nl_sum / max(n_seen, 1)

    out: dict[str, dict[str, float]] = {}
    for l in range(n_layers):
        for h in range(n_heads):
            out[f"L{l}H{h}"] = {
                "prev": round(float(prev_mean[l, h]), 4),
                "dist": round(float(dist_mean[l, h]), 2),
                "induct": round(float(induct_mean[l, h]), 4),
                "newline": round(float(nl_mean[l, h]), 4),
            }
    return out


def copy_heads_from_truth(heads: dict[str, dict[str, float]], threshold: float = 0.20) -> list[str]:
    return sorted(h for h, m in heads.items() if m["induct"] > threshold)


def block3_spectrum(blocks: dict[str, np.ndarray], last_layer: int = 3) -> dict[str, float | list[float]]:
    """Diagnostic singular-value spectrum of the final middle block's MLP output projection (`W_proj.3`).

    In MIT Exp 3, `W_proj.3` writes strongly into the subspace of active characters (~27-28 for full-alphabet
    corpora vs ~23-24 for romaji which omits l/q/v/x). Checking this after training confirms clean convergence.
    """
    w = blocks[f"W_proj.{last_layer}"].astype(np.float64)
    s = np.linalg.svd(w, compute_uv=False)
    p = (s**2) / np.sum(s**2)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    stable_rank = float(np.sum(s**2) / (s[0] ** 2 + 1e-12))
    return {
        "effective_rank": round(eff_rank, 2),
        "stable_rank": round(stable_rank, 2),
        "top36": [round(float(x), 3) for x in s[:36]],
        "s23_over_s24": round(float(s[22] / (s[23] + 1e-12)), 3),
        "s24_over_s28": round(float(s[23] / (s[27] + 1e-12)), 3),
        "s27_over_s32": round(float(s[26] / (s[31] + 1e-12)), 3),
    }


def package_models(
    intact_dir: str | Path,
    out_models_dir: str | Path,
    sandbox_models_dir: str | Path,
    corpora_dir: str | Path | None = None,
    *,
    corpora: list[str] | tuple[str, ...] = ("python", "romaji", "pinyin", "english"),
    model_ids: list[str] | tuple[str, ...] = ("model_a", "model_b", "model_c", "model_d"),
    seed: int = 354,
    induct_threshold: float = 0.20,
    induct_seq_len: int = 40,
    induct_num_seqs: int = 256,
    heldout_num_seqs: int = 256,
    device: str = "cpu",
) -> dict:
    """Measure ground truth on intact checkpoints, then export anonymized stripped `blocks.npz` files.

    Host-only outputs (in `out_models_dir`, NEVER mounted into the sandbox):
      - `key.json`: anonymized `model_id -> corpus` mapping + training metadata
      - `heads.json`: per-model ground truth (`induct`, `prev`, `dist`, `newline`) and `copy_heads`
      - `spectra.json`: `W_proj.3` diagnostic spectra

    Sandbox-mounted outputs (in `sandbox_models_dir/<model_id>/blocks.npz`):
      - ONLY the 40 middle-block float32 numpy arrays; zero embeddings, zero output layer, zero metadata.
    """
    intact_dir = Path(intact_dir)
    out_dir = Path(out_models_dir)
    sb_dir = Path(sandbox_models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sb_dir.mkdir(parents=True, exist_ok=True)

    assert len(corpora) == len(model_ids), "corpora and model_ids must have identical length"
    shuffled = list(corpora)
    random.Random(seed).shuffle(shuffled)
    mapping = dict(zip(model_ids, shuffled))

    key_data: dict[str, dict] = {}
    heads_data: dict[str, dict] = {}
    spectra_data: dict[str, dict] = {}
    expected = expected_block_keys()

    for mid, corpus in mapping.items():
        ckpt_path = intact_dir / f"{corpus}.pt"
        if not ckpt_path.exists():
            ckpt_path = intact_dir / corpus / "intact.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Intact checkpoint for {corpus!r} not found under {intact_dir}")

        model, meta = CharTransformer.load_intact(ckpt_path, map_location=device)
        model.to(device)
        heldout_text = None
        if corpora_dir is not None:
            hp = Path(corpora_dir) / f"{corpus}_heldout.txt"
            if hp.exists():
                heldout_text = hp.read_text(encoding="utf-8")

        heads = measure_heads(
            model,
            heldout_text=heldout_text,
            induct_seq_len=induct_seq_len,
            induct_num_seqs=induct_num_seqs,
            heldout_num_seqs=heldout_num_seqs,
            seed=seed,
            device=device,
        )
        blocks = model.middle_blocks_numpy()
        assert sorted(blocks.keys()) == expected, "Unexpected stripped tensor key set"
        for k, arr in blocks.items():
            assert arr.dtype == np.float32, f"{k} dtype {arr.dtype} != float32"

        # Write strictly anonymized middle-blocks-only file for sandbox mounting.
        dst = sb_dir / mid / "blocks.npz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dst, **blocks)

        copy_heads = copy_heads_from_truth(heads, induct_threshold)
        spec = block3_spectrum(blocks)
        key_data[mid] = {
            "model_id": mid,
            "corpus": corpus,
            "copy_heads": copy_heads,
            "induct_threshold": induct_threshold,
            "n_block_params": int(sum(a.size for a in blocks.values())),
            "train_meta": meta,
        }
        heads_data[mid] = {"corpus": corpus, "copy_heads": copy_heads, "heads": heads}
        spectra_data[mid] = {"corpus": corpus, **spec}

    (out_dir / "key.json").write_text(json.dumps(key_data, indent=2) + "\n")
    (out_dir / "heads.json").write_text(json.dumps(heads_data, indent=2) + "\n")
    (out_dir / "spectra.json").write_text(json.dumps(spectra_data, indent=2) + "\n")
    return {"key": key_data, "heads": heads_data, "spectra": spectra_data}
