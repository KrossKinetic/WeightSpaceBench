"""Fast trainer for Part 1 character-level Transformers (optimized for Colab T4 fp16 + SDPA, also runs on MPS/CPU).

Follows MIT Exp 3 training protocol:
  - Random 128-character windows from the normalized 28-character corpus
  - AdamW with weight decay 0.01 on 2D matrices only (0.0 on LayerNorm & biases)
  - Linear warmup + cosine learning-rate decay
  - Periodic validation loss, inline behavioral induction-head probe, and Block-3 spectrum logging
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .ground_truth import block3_spectrum, copy_heads_from_truth, measure_heads
from .model import CHAR_TO_ID, CharTransformer, ModelConfig


def encode_corpus(path: str | Path) -> np.ndarray:
    """Load a normalized 28-char corpus into a compact uint8 numpy array."""
    text = Path(path).read_text(encoding="utf-8")
    lut = np.full(256, 255, dtype=np.uint8)
    for ch, idx in CHAR_TO_ID.items():
        lut[ord(ch)] = idx
    raw = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    ids = lut[raw]
    if (ids == 255).any():
        raise ValueError(f"{path} contains characters outside the 28-character VOCAB")
    return ids


def select_device(requested: str | None = None) -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_loss(
    model: CharTransformer,
    val_ids: np.ndarray,
    *,
    seq_len: int = 128,
    batch_size: int = 128,
    num_batches: int = 16,
    device: torch.device,
    use_amp: bool,
    seed: int = 0,
) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    max_start = len(val_ids) - seq_len - 1
    for _ in range(num_batches):
        starts = rng.integers(0, max_start, size=batch_size)
        x = np.stack([val_ids[s : s + seq_len] for s in starts], axis=0)
        y = np.stack([val_ids[s + 1 : s + seq_len + 1] for s in starts], axis=0)
        xt = torch.from_numpy(x.astype(np.int64)).to(device)
        yt = torch.from_numpy(y.astype(np.int64)).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _, loss = model(xt, yt)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def train_corpus(
    corpus_name: str,
    train_path: str | Path,
    heldout_path: str | Path,
    out_dir: str | Path,
    *,
    steps: int = 5000,
    batch_size: int = 256,
    seq_len: int = 128,
    lr: float = 6e-4,
    min_lr: float = 6e-5,
    warmup_steps: int = 250,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    eval_every: int = 1000,
    induct_threshold: float = 0.20,
    seed: int = 354,
    device: str = "auto",
    cfg: ModelConfig | None = None,
    save_intermediate: bool = False,
) -> dict:
    """Train one 4L x 6H x 384d character-level Transformer from scratch and save intact + stripped outputs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = select_device(device)
    use_amp = dev.type == "cuda"

    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    train_ids = encode_corpus(train_path)
    val_ids = encode_corpus(heldout_path)
    heldout_text = Path(heldout_path).read_text(encoding="utf-8")

    mcfg = cfg or ModelConfig(context_len=seq_len)
    model = CharTransformer(mcfg).to(dev)

    # Weight decay on 2D matrices only (matches MIT Exp 3).
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(steps - warmup_steps, 1)
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

    rng = np.random.default_rng(seed)
    max_start = len(train_ids) - seq_len - 1
    history: list[dict] = []
    t0 = time.time()
    running_loss = 0.0
    running_n = 0

    print(
        f"[{corpus_name}] training on {dev} (amp={use_amp}): {steps:,} steps x bs={batch_size} x seq={seq_len} "
        f"= {steps * batch_size * seq_len:,} chars (corpus={len(train_ids):,} chars)",
        flush=True,
    )

    model.train()
    for step in range(1, steps + 1):
        cur_lr = lr_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        starts = rng.integers(0, max_start, size=batch_size)
        offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
        chunk = train_ids[starts[:, None] + offsets].astype(np.int64)
        xt = torch.from_numpy(chunk[:, :-1]).to(dev, non_blocking=True)
        yt = torch.from_numpy(chunk[:, 1:]).to(dev, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            _, loss = model(xt, yt)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()

        running_loss += float(loss.item())
        running_n += 1

        if step % max(eval_every // 5, 50) == 0 or step == 1:
            elapsed = time.time() - t0
            chars_seen = step * batch_size * seq_len
            rate = chars_seen / max(elapsed, 1e-6)
            print(
                f"  [{corpus_name}] step {step:>5d}/{steps} | train_loss={running_loss / running_n:.4f} "
                f"| lr={cur_lr:.2e} | {rate / 1e6:.2f}M chars/s | {elapsed:.0f}s",
                flush=True,
            )
            running_loss, running_n = 0.0, 0

        if (eval_every > 0 and step % eval_every == 0) or step == steps:
            val_loss = evaluate_loss(model, val_ids, seq_len=seq_len, device=dev, use_amp=use_amp, seed=seed)
            bpc = val_loss / math.log(2)
            heads = measure_heads(model, heldout_text=heldout_text, induct_num_seqs=128, heldout_num_seqs=128, device=dev)
            ch = copy_heads_from_truth(heads, induct_threshold)
            top_induct = sorted(((m["induct"], h) for h, m in heads.items()), reverse=True)[:5]
            spec = block3_spectrum(model.middle_blocks_numpy())
            rec = {
                "step": step,
                "chars_seen": step * batch_size * seq_len,
                "elapsed_s": round(time.time() - t0, 1),
                "val_loss": round(val_loss, 4),
                "val_bpc": round(bpc, 4),
                "copy_heads": ch,
                "top5_induct": [(h, round(v, 4)) for v, h in top_induct],
                "block3_eff_rank": spec["effective_rank"],
                "s24_over_s28": spec["s24_over_s28"],
            }
            history.append(rec)
            print(
                f"  [{corpus_name}] EVAL step {step}: val_bpc={bpc:.3f} | copy_heads(>={induct_threshold})={ch} "
                f"| top5={rec['top5_induct']} | W_proj.3 eff_rank={spec['effective_rank']} s24/s28={spec['s24_over_s28']}",
                flush=True,
            )
            if save_intermediate and step < steps:
                model.save_intact(out / f"{corpus_name}_step{step}.pt", meta={"corpus": corpus_name, "step": step})
            model.train()

    wall = round(time.time() - t0, 1)
    meta = {
        "corpus": corpus_name,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "total_chars": steps * batch_size * seq_len,
        "train_corpus_chars": int(len(train_ids)),
        "lr": lr,
        "min_lr": min_lr,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "seed": seed,
        "device": str(dev),
        "wall_seconds": wall,
        "final_val_loss": history[-1]["val_loss"],
        "final_val_bpc": history[-1]["val_bpc"],
        "history": history,
    }
    intact_path = model.save_intact(out / f"{corpus_name}.pt", meta=meta)
    (out / f"{corpus_name}_train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[{corpus_name}] finished in {wall:.1f}s -> {intact_path}", flush=True)
    return meta
