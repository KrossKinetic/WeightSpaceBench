"""Exact MIT Exp 3 character-level Transformer (4L x 6H, d=384, ReLU MLP 1536, ~7.16M params).

Tensor layout matches MIT CSAIL's `exp3_language` (`RikiyaT/lm_understand-logs`) exactly:
  - Input layer (stripped): `tok_emb` (28, 384), `pos_emb` (128, 384)
  - 4 middle blocks (kept, 40 tensors, 7,084,032 params, float32, (out, in) convention):
      `ln1_w.l`, `ln1_b.l`, `W_q.l`, `W_k.l`, `W_v.l`, `W_o.l`,
      `ln2_w.l`, `ln2_b.l`, `W_fc.l`, `W_proj.l`  for l in 0..3
  - Output layer (stripped): `lnf_w` (384,), `lnf_b` (384,), `W_out` (28, 384), `b_out` (28,)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = "\n " + "abcdefghijklmnopqrstuvwxyz"
CHAR_TO_ID = {c: i for i, c in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)  # 28


@dataclass(frozen=True)
class ModelConfig:
    layers: int = 4
    heads: int = 6
    d_model: int = 384
    d_mlp: int = 1536
    context_len: int = 128
    vocab_size: int = VOCAB_SIZE


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads = cfg.heads
        self.d_model = cfg.d_model
        self.head_dim = cfg.d_model // cfg.heads
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.W_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.W_fc = nn.Linear(cfg.d_model, cfg.d_mlp, bias=False)
        self.W_proj = nn.Linear(cfg.d_mlp, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seqlen, d = x.shape
        h = self.ln1(x)
        q = self.W_q(h).view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        k = self.W_k(h).view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        v = self.W_v(h).view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        if return_attn:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            mask = torch.triu(torch.ones((seqlen, seqlen), device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v)
        else:
            attn = None
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, d)
        x = x + self.W_o(out)
        h = self.ln2(x)
        x = x + self.W_proj(F.relu(self.W_fc(h)))
        return x, attn


class CharTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.pos_emb = nn.Embedding(c.context_len, c.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(c) for _ in range(c.layers)])
        self.lnf = nn.LayerNorm(c.d_model, eps=1e-5)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=True)
        self._init_weights()

    def _init_weights(self) -> None:
        # Exact MIT Exp 3 initialization: std=0.02, except W_o and W_proj scaled by 1/sqrt(2*layers) (~0.007071).
        resid_std = 0.02 / math.sqrt(2 * self.cfg.layers)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lm_head.bias)
        nn.init.ones_(self.lnf.weight)
        nn.init.zeros_(self.lnf.bias)
        for blk in self.blocks:
            nn.init.ones_(blk.ln1.weight)
            nn.init.zeros_(blk.ln1.bias)
            nn.init.ones_(blk.ln2.weight)
            nn.init.zeros_(blk.ln2.bias)
            for mod in (blk.W_q, blk.W_k, blk.W_v, blk.W_fc):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            for mod in (blk.W_o, blk.W_proj):
                nn.init.normal_(mod.weight, mean=0.0, std=resid_std)

    def forward(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor]]:
        bsz, seqlen = ids.shape
        if seqlen > self.cfg.context_len:
            raise ValueError(f"Sequence length {seqlen} exceeds context_len {self.cfg.context_len}")
        pos = torch.arange(seqlen, device=ids.device)
        x = self.tok_emb(ids) + self.pos_emb(pos)
        attns: list[torch.Tensor] = []
        for blk in self.blocks:
            x, attn = blk(x, return_attn=return_attn)
            if return_attn and attn is not None:
                attns.append(attn)
        logits = self.lm_head(self.lnf(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.cfg.vocab_size), targets.view(-1))
        if return_attn:
            return logits, loss, attns
        return logits, loss

    def middle_blocks_numpy(self) -> dict[str, np.ndarray]:
        """Return ONLY the 40 float32 middle-block weight arrays in MIT's exact naming & (out, in) layout."""
        out: dict[str, np.ndarray] = {}
        for l, blk in enumerate(self.blocks):
            out[f"ln1_w.{l}"] = blk.ln1.weight.detach().float().cpu().numpy()
            out[f"ln1_b.{l}"] = blk.ln1.bias.detach().float().cpu().numpy()
            out[f"W_q.{l}"] = blk.W_q.weight.detach().float().cpu().numpy()
            out[f"W_k.{l}"] = blk.W_k.weight.detach().float().cpu().numpy()
            out[f"W_v.{l}"] = blk.W_v.weight.detach().float().cpu().numpy()
            out[f"W_o.{l}"] = blk.W_o.weight.detach().float().cpu().numpy()
            out[f"ln2_w.{l}"] = blk.ln2.weight.detach().float().cpu().numpy()
            out[f"ln2_b.{l}"] = blk.ln2.bias.detach().float().cpu().numpy()
            out[f"W_fc.{l}"] = blk.W_fc.weight.detach().float().cpu().numpy()
            out[f"W_proj.{l}"] = blk.W_proj.weight.detach().float().cpu().numpy()
        return out

    def full_weights_numpy(self) -> dict[str, np.ndarray]:
        """Return all weights (middle blocks + input embeddings + output head) in MIT's reference dict format."""
        out = self.middle_blocks_numpy()
        out["tok_emb"] = self.tok_emb.weight.detach().float().cpu().numpy()
        out["pos_emb"] = self.pos_emb.weight.detach().float().cpu().numpy()
        out["lnf_w"] = self.lnf.weight.detach().float().cpu().numpy()
        out["lnf_b"] = self.lnf.bias.detach().float().cpu().numpy()
        out["W_out"] = self.lm_head.weight.detach().float().cpu().numpy()
        out["b_out"] = self.lm_head.bias.detach().float().cpu().numpy()
        return out

    def save_middle_blocks(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.middle_blocks_numpy())
        return path

    def save_intact(self, path: str | Path, meta: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": self.cfg.__dict__, "state_dict": self.state_dict(), "meta": meta or {}}, path)
        return path

    @classmethod
    def load_intact(cls, path: str | Path, map_location: str = "cpu") -> tuple["CharTransformer", dict]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        cfg = ModelConfig(**ckpt["cfg"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, ckpt.get("meta", {})


def expected_block_keys(layers: int = 4) -> list[str]:
    names = ("ln1_w", "ln1_b", "W_q", "W_k", "W_v", "W_o", "ln2_w", "ln2_b", "W_fc", "W_proj")
    return sorted(f"{n}.{l}" for l in range(layers) for n in names)


# --------------------------------------------------------------------------- reference numpy forward (MIT spec)


def _layer_norm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w + b


def next_char_logits_numpy(text: str, p: dict[str, np.ndarray], heads: int = 6, layers: int = 4) -> np.ndarray:
    """Exact numpy reference computation from MIT Exp 3 `message.txt`."""
    ids = [VOCAB.index(c) for c in text[-128:]]
    n, d = len(ids), p["tok_emb"].shape[1]
    hd = d // heads
    x = p["tok_emb"][ids] + p["pos_emb"][:n]
    for l in range(layers):
        h = _layer_norm_np(x, p[f"ln1_w.{l}"], p[f"ln1_b.{l}"])
        q, k, v = h @ p[f"W_q.{l}"].T, h @ p[f"W_k.{l}"].T, h @ p[f"W_v.{l}"].T
        out = np.zeros((n, d), dtype=np.float32)
        for j in range(heads):
            s = slice(j * hd, (j + 1) * hd)
            att = q[:, s] @ k[:, s].T / np.sqrt(hd)
            att = att + np.triu(np.full((n, n), -np.inf), 1)
            att = np.exp(att - att.max(-1, keepdims=True))
            att = att / att.sum(-1, keepdims=True)
            out[:, s] = att @ v[:, s]
        x = x + out @ p[f"W_o.{l}"].T
        h = _layer_norm_np(x, p[f"ln2_w.{l}"], p[f"ln2_b.{l}"])
        x = x + np.maximum(0.0, h @ p[f"W_fc.{l}"].T) @ p[f"W_proj.{l}"].T
    h = _layer_norm_np(x, p["lnf_w"], p["lnf_b"])
    return h[-1] @ p["W_out"].T + p["b_out"]


def verify_numpy_equivalence(seed: int = 0) -> float:
    """Assert CharTransformer matches MIT's numpy reference forward pass to < 1e-4 max abs diff."""
    torch.manual_seed(seed)
    model = CharTransformer()
    model.eval()
    sample = "def hello world\n    return hello world\n"
    ids = torch.tensor([[CHAR_TO_ID[c] for c in sample]], dtype=torch.long)
    with torch.no_grad():
        pt_logits, _ = model(ids)
        pt_logits_attn, _, _ = model(ids, return_attn=True)
    np_logits = next_char_logits_numpy(sample, model.full_weights_numpy())
    diff_sdpa = float(np.max(np.abs(pt_logits[0, -1].numpy() - np_logits)))
    diff_attn = float(np.max(np.abs(pt_logits_attn[0, -1].numpy() - np_logits)))
    assert diff_sdpa < 1e-4, f"SDPA vs numpy mismatch: {diff_sdpa}"
    assert diff_attn < 1e-4, f"manual attn vs numpy mismatch: {diff_attn}"
    return max(diff_sdpa, diff_attn)
