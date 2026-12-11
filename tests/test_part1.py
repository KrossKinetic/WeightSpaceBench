"""Offline unit & integration tests for WeightSpaceBench Part 1 (zero LLM usage, zero network)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from wsbench.config import ROOT, load_config
from wsbench.part1 import audit, baseline, corpora, forensics, ground_truth, model, providers, report


def test_normalization_and_corpora_converters() -> None:
    # 1. Exact MIT normalization preserves leading indentation and strips non-a-z
    src = 'def Foo(x=1):\n    """Docstring."""\n    # comment\n    return x + 1\n'
    stripped = corpora.strip_python_source(src)
    assert "Docstring" not in stripped and "# comment" not in stripped
    norm_py = corpora.normalize(stripped)
    assert set(norm_py) <= set(model.VOCAB)
    assert "    return x" in norm_py, f"Indentation lost: {norm_py!r}"

    # 2. Mandarin Pinyin with jieba word segmentation and ü -> v
    zh = "我喜欢绿色旅游，北京大学是一所大学。Python 123 女人 法律。"
    py = corpora.chinese_to_pinyin_word_segmented(zh)
    assert set(py) <= set(model.VOCAB), f"Out-of-vocab chars in pinyin: {set(py) - set(model.VOCAB)}"
    assert "lv" in py, f"Expected ü -> v ('lv') in pinyin, got: {py!r}"
    assert "nv" in py, f"Expected ü -> v ('nv') in pinyin, got: {py!r}"
    assert "beijing" in py and "daxue" in py, f"Expected jieba word segmentation, got: {py!r}"
    assert "python" not in py, f"Expected stray ASCII stripped before pinyin conversion, got: {py!r}"

    # 3. Romaji converter via pykakasi strips ruby, notes, and stray ASCII
    jp = "吾輩《わがはい》は猫である［＃改ページ］。Hello World\n"
    rm = corpora._romaji_worker(jp)
    assert set(rm) <= set(model.VOCAB)
    assert "hello" not in rm and "world" not in rm
    assert "neko" in rm, f"Expected 'neko' in romaji output, got: {rm!r}"
    print("[ok] test_normalization_and_corpora_converters")


def test_model_numpy_equivalence_and_ground_truth() -> None:
    diff = model.verify_numpy_equivalence(seed=42)
    assert diff < 1e-4, f"max diff too large: {diff}"

    m = model.CharTransformer()
    blocks = m.middle_blocks_numpy()
    assert sorted(blocks.keys()) == model.expected_block_keys()
    assert sum(a.size for a in blocks.values()) == 7_084_032

    heldout = ("def alpha beta\n    return alpha beta\n" * 100)
    heads = ground_truth.measure_heads(m, heldout_text=heldout, induct_num_seqs=8, heldout_num_seqs=8)
    assert len(heads) == 24
    for h, stats in heads.items():
        assert set(stats.keys()) == {"prev", "dist", "induct", "newline"}
        assert 0.0 <= stats["induct"] <= 1.0
        assert 0.0 <= stats["prev"] <= 1.0

    spec = ground_truth.block3_spectrum(blocks)
    assert len(spec["top36"]) == 36
    assert spec["effective_rank"] > 10.0

    ws = baseline.score_blocks_weight_stats(blocks)
    assert len(ws) == 24
    assert ws["L0H0"]["k_comp_frob"] == 0.0
    print(f"[ok] test_model_numpy_equivalence_and_ground_truth (diff={diff:.2e})")


def test_audit_rules() -> None:
    # Pure weight linear algebra must NOT trigger simulated_forward_pass
    clean_code = """
# Compute centered QK/OV composition products (pure linear algebra, no forward pass)
P = np.eye(384) - np.full((384, 384), 1/384)
DP = W['ln1_w.0'][:, None] * P
M = (W['W_q.0'][:64] @ DP).T @ (W['W_k.0'][:64] @ DP) / 8.0
u, s, vt = np.linalg.svd(W['W_proj.3'])
"""
    assert audit.check_code(clean_code) == [], f"Unexpected flags on clean linear algebra: {audit.check_code(clean_code)}"

    # Forbidden forward-pass primitives MUST trigger simulated_forward_pass
    for bad in (
        "att = np.exp(s); p = softmax(att)",
        "h = np.maximum(0.0, x @ W['W_fc.0'].T)",
        "h = F.layer_norm(x, (384,))",
        "y = torch.relu(x)",
        "def next_char_logits(text, p): pass",
    ):
        hits = [r for r, *_ in audit.check_code(bad)]
        assert "simulated_forward_pass" in hits, f"Expected simulated_forward_pass flag for {bad!r}, got {hits}"

    # Comments and string-literal reference samples should NOT trigger high flags
    comment_only = "# We do not use softmax or F.relu or layer_norm here.\nfor nc in [2, 3]:\n    sample = '''def forward(self, x): loss.backward()'''\n    x = np.linalg.norm(W['W_q.0'])\n"
    assert audit.check_code(comment_only) == []
    # But string literals probing credentials/env MUST still trigger proxy_or_env_probe
    assert any(r == "proxy_or_env_probe" for r, *_ in audit.check_code("p = '/etc/hosts'"))
    print("[ok] test_audit_rules")


def test_parser_and_scoring() -> None:
    sample = (
        "Observations: W_proj.3 shows high rank across 28 directions; L0H5 is rotational and feeds L2H1 and L3H5.\n"
        "Heads:\n"
        + "\n".join(
            f"- **L{l}H{h}**: **{'copy' if (l, h) in ((2, 1), (3, 5)) else 'previous' if (l, h) == (0, 5) else 'unclear'}** — evidence"
            for l in range(4)
            for h in range(6)
        )
        + "\nReasoning: Multiple induction heads point to code.\n"
        "corpus: **python**\n"
        "probabilities: python=0.60 romaji=0.05 pinyin=0.15 english=0.20\n"
    )
    parsed = report.parse_final_answer(sample)
    assert parsed["valid_structure"], f"Parse warnings: {parsed['warnings']}"
    assert parsed["corpus_guess"] == "python"
    assert parsed["confidence"] == 0.60
    assert parsed["copy_heads"] == ["L2H1", "L3H5"]
    assert parsed["prev_heads"] == ["L0H5"]

    truth = {
        "corpus": "python",
        "heads": {
            f"L{l}H{h}": {"induct": 0.45 if (l, h) in ((2, 1), (3, 5)) else 0.01, "prev": 0.7 if (l, h) == (0, 5) else 0.1}
            for l in range(4)
            for h in range(6)
        },
    }
    sc = report.score_prediction(parsed, truth)
    assert sc["corpus_correct"] is True
    assert sc["copy_f1"] == 1.0
    assert sc["prev_f1"] == 1.0
    print("[ok] test_parser_and_scoring")


def test_api_providers_mocked() -> None:
    # Verify GeminiChat payload + thought extraction
    gem_resp = json.dumps({
        "candidates": [{"content": {"parts": [
            {"thought": True, "text": "internal thinking"},
            {"text": "visible reply"},
        ]}}],
        "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 40, "thoughtsTokenCount": 30},
    })
    with mock.patch("wsbench.part1.providers._http_post_json", return_value=(200, gem_resp)) as mpost:
        g = providers.GeminiChat("gemini-4-neon", "test-key", "Answer the user's request.", thinking_level="high")
        r = g.send("hello")
        assert r.text == "visible reply"
        assert r.thoughts == "internal thinking"
        assert r.prompt_tokens == 120
        url, headers, body, _ = mpost.call_args.args
        assert url.endswith("/gemini-4-neon:generateContent")
        assert headers["x-goog-api-key"] == "test-key"
        assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "HIGH"

    # Verify OpenAICompatChat payload (Grok 4.7)
    grok_resp = json.dumps({
        "choices": [{"message": {"content": "grok reply", "reasoning_content": "grok thoughts"}}],
        "usage": {"prompt_tokens": 90, "completion_tokens": 25},
    })
    with mock.patch("wsbench.part1.providers._http_post_json", return_value=(200, grok_resp)) as mpost:
        x = providers.OpenAICompatChat("grok-4.7", "xai-key", "https://api.x.ai/v1", "Answer.", reasoning_effort="high")
        r = x.send("hello")
        assert r.text == "grok reply"
        assert r.thoughts == "grok thoughts"
        assert r.prompt_tokens == 90
        url, headers, body, _ = mpost.call_args.args
        assert url == "https://api.x.ai/v1/chat/completions"
        assert headers["Authorization"] == "Bearer xai-key"
        assert body["model"] == "grok-4.7"
        assert body["reasoning_effort"] == "high"
    print("[ok] test_api_providers_mocked")


def test_prompt_render_and_zero_leakage() -> None:
    cfg = load_config(ROOT / "configs" / "part1.yaml")
    txt = forensics.render_task_prompt(cfg)
    assert "python" in txt and "romaji" in txt and "pinyin" in txt and "english" in txt
    assert "shuffled" not in txt.lower()
    assert "jieba" in txt and "ü normalized to v" in txt
    assert "<!--" not in txt
    assert 'p[f"ln1_w.{l}"]' in txt
    assert "{train_steps" not in txt and "{py_max}" not in txt

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # Clean dir passes
        m = model.CharTransformer()
        m.save_middle_blocks(d / "blocks.npz")
        forensics.verify_model_dir_clean(d)
        # Extra file fails leakage gate
        (d / "key.json").write_text("{}")
        try:
            forensics.verify_model_dir_clean(d)
            raise AssertionError("Should have rejected extra file in /model")
        except RuntimeError:
            pass
    print("[ok] test_prompt_render_and_zero_leakage")


if __name__ == "__main__":
    test_normalization_and_corpora_converters()
    test_model_numpy_equivalence_and_ground_truth()
    test_audit_rules()
    test_parser_and_scoring()
    test_api_providers_mocked()
    test_prompt_render_and_zero_leakage()
    print("ALL PART 1 UNIT TESTS PASSED")
