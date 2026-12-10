"""Part 1 corpus builder: four matched-size 28-character corpora.

Corpora:
  - python:  open-source Python source code, docstrings & comments stripped via ast.unparse
  - romaji:  Japanese literature (globis-university/aozorabunko-clean), Hepburn romaji via pykakasi
  - pinyin:  Mandarin Chinese prose (wikimedia/wikipedia 20231101.zh), Simplified Chinese,
             jieba word-segmented -> tone-stripped Pinyin with ü normalized to v
  - english: English prose (wikimedia/wikipedia 20231101.en)

All four corpora share the exact MIT Exp 3 28-character normalization (`normalize()`):
  - lowercase; preserve leading spaces (indentation) on each line
  - every other character outside a-z -> space, runs of spaces collapsed, trailing spaces stripped
  - runs of 3+ newlines collapsed to 2
  - vocabulary: "\\n " + "abcdefghijklmnopqrstuvwxyz" (28 chars)
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

from .model import VOCAB

CORPORA = ("python", "romaji", "pinyin", "english")

_RE_NON_AZ = re.compile(r"[^a-z]+")
_RE_MULTI_NL = re.compile(r"\n{3,}")
_RE_ASCII_LETTERS = re.compile(r"[A-Za-z]+")
_RE_AOZORA_RUBY = re.compile(r"《[^》]*》")
_RE_AOZORA_NOTE = re.compile(r"［＃[^］]*］")
_RE_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")


def normalize(text: str) -> str:
    """Exact MIT Exp 3 character normalization (from `exp3_language/python_dataset/scripts/tinylm/data.py`)."""
    out: list[str] = []
    for line in text.lower().split("\n"):
        body = line.lstrip(" ")
        lead = len(line) - len(body)
        body = _RE_NON_AZ.sub(" ", body).strip()
        out.append(" " * lead + body if body else "")
    t = "\n".join(out)
    t = _RE_MULTI_NL.sub("\n\n", t).strip("\n")
    return (t + "\n") if t else ""


# --------------------------------------------------------------------------- Python


def strip_python_source(src: str) -> str:
    """Remove comments and docstrings from Python source via AST round-trip (exact MIT method)."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(body, list)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def _python_worker(src: str) -> str | None:
    import warnings

    if not src or len(src) > 2_000_000:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cleaned = strip_python_source(src)
    except Exception:  # noqa: BLE001
        return None
    norm = normalize(cleaned)
    return norm if len(norm) >= 32 else None


def _iter_python_hf(seed: int) -> Iterable[str]:
    from datasets import load_dataset

    candidates = [
        ("codeparrot/codeparrot-clean", None, "content"),
        ("bigcode/the-stack-smol", "data/python", "content"),
    ]
    last_err: Exception | None = None
    for repo, data_dir, col in candidates:
        try:
            kwargs = {"split": "train", "streaming": True}
            if data_dir:
                kwargs["data_dir"] = data_dir
            ds = load_dataset(repo, **kwargs)
            seen: set[str] = set()
            for row in ds:
                text = row.get(col)
                if not isinstance(text, str) or not text:
                    continue
                h = hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                yield text
            return
        except Exception as ex:  # noqa: BLE001
            last_err = ex
            print(f"  [python] HF dataset {repo} unavailable ({ex}); trying next source...", flush=True)
    raise RuntimeError(f"Could not stream any HF Python dataset (last error: {last_err})")


def _iter_python_local(seed: int, extra_roots: list[str] | None = None) -> Iterable[str]:
    roots = list(extra_roots or [])
    for p in sys.path:
        if p and os.path.isdir(p) and ("site-packages" in p or "python3" in p):
            roots.append(p)
    seen: set[str] = set()
    files: list[str] = []
    for root in sorted(set(roots)):
        for dp, _, fns in os.walk(root):
            for fn in sorted(fns):
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dp, fn)
                try:
                    raw = open(path, "rb").read()
                except OSError:
                    continue
                if len(raw) > 2_000_000:
                    continue
                h = hashlib.md5(raw).hexdigest()
                if h not in seen:
                    seen.add(h)
                    files.append(path)
    random.Random(seed).shuffle(files)
    for path in files:
        try:
            yield open(path, encoding="utf-8").read()
        except Exception:  # noqa: BLE001
            continue


# --------------------------------------------------------------------------- Romaji


_KAKASI = None


def _romaji_worker(text: str) -> str:
    global _KAKASI
    if _KAKASI is None:
        import pykakasi

        _KAKASI = pykakasi.kakasi()
    t = _RE_AOZORA_RUBY.sub("", text)
    t = _RE_AOZORA_NOTE.sub("", t).replace("｜", "").replace("\u3000", "")
    # Strip stray ASCII Latin letters before romanization so foreign footnotes do not inject fake l/q/v/x.
    t = _RE_ASCII_LETTERS.sub(" ", t)
    lines: list[str] = []
    for para in t.split("\n"):
        para = para.strip()
        if not para:
            lines.append("")
            continue
        tokens = [x["hepburn"].strip() for x in _KAKASI.convert(para) if x.get("hepburn", "").strip()]
        lines.append(" ".join(tokens))
    return normalize("\n".join(lines))


def _iter_romaji_hf(seed: int) -> Iterable[str]:
    from datasets import load_dataset

    ds = load_dataset("globis-university/aozorabunko-clean", split="train")
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)
    for idx in indices:
        txt = ds[idx].get("text", "")
        if txt:
            yield txt


# --------------------------------------------------------------------------- Mandarin Pinyin (jieba + pypinyin, ü -> v)


_PINYIN_READY = False


def _init_pinyin_worker() -> None:
    global _PINYIN_READY
    if _PINYIN_READY:
        return
    import jieba

    jieba.setLogLevel(40)  # silence noisy startup logs across worker processes
    jieba.initialize()
    _PINYIN_READY = True


def chinese_to_pinyin_word_segmented(text: str) -> str:
    """Convert Mandarin Chinese text to word-segmented, tone-stripped Pinyin with ü -> v.

    - Converts Traditional -> Simplified Chinese (when `zhconv` is installed) so jieba segments accurately.
    - Strips stray ASCII Latin letters before romanization so English loanwords do not pollute letter stats.
    - Segments each line into words with `jieba.cut`.
    - Romanizes each CJK word with `pypinyin.lazy_pinyin(..., style=Style.NORMAL, v_to_u=True)` and maps `ü -> v`,
      joining syllables within each word without spaces and separating words with a single space.
    """
    _init_pinyin_worker()
    import jieba
    from pypinyin import Style, lazy_pinyin

    try:
        import zhconv

        text = zhconv.convert(text, "zh-cn")
    except ImportError:
        pass

    text = _RE_ASCII_LETTERS.sub(" ", text)
    out_lines: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            out_lines.append("")
            continue
        words: list[str] = []
        for tok in jieba.cut(line, cut_all=False):
            tok = tok.strip()
            if not tok or not _RE_CJK_CHAR.search(tok):
                continue
            # Keep only CJK characters inside the segmented word token so punctuation breaks cleanly.
            cjk_only = "".join(_RE_CJK_CHAR.findall(tok))
            if not cjk_only:
                continue
            syllables = lazy_pinyin(cjk_only, style=Style.NORMAL, v_to_u=True, errors="ignore")
            word = "".join(s.replace("ü", "v") for s in syllables)
            if word:
                words.append(word)
        out_lines.append(" ".join(words))
    return normalize("\n".join(out_lines))


def _pinyin_worker(text: str) -> str:
    return chinese_to_pinyin_word_segmented(text)


def _iter_pinyin_hf() -> Iterable[str]:
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.zh", split="train", streaming=True)
    for row in ds:
        txt = row.get("text", "")
        if txt:
            yield txt


# --------------------------------------------------------------------------- English


def _iter_english_hf() -> Iterable[str]:
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    for row in ds:
        txt = row.get("text", "")
        if txt:
            yield txt


# --------------------------------------------------------------------------- Stats & Driver


def compute_corpus_stats(text: str, train_chars: int, heldout_chars: int) -> dict:
    counts = Counter(text)
    total = len(text)
    entropy = 0.0
    for c in VOCAB:
        p = counts[c] / total if total else 0.0
        if p > 0:
            entropy -= p * math.log2(p)
    lines = text.split("\n")
    nonempty = [ln for ln in lines if ln]
    indented = sum(1 for ln in nonempty if ln.startswith(" "))
    words = [w for w in text.replace("\n", " ").split(" ") if w]
    return {
        "total_chars": total,
        "train_chars": train_chars,
        "heldout_chars": heldout_chars,
        "entropy_bpc": round(entropy, 4),
        "mean_line_len": round(sum(len(ln) for ln in nonempty) / max(len(nonempty), 1), 2),
        "indented_line_frac": round(indented / max(len(nonempty), 1), 4),
        "mean_word_len": round(sum(len(w) for w in words) / max(len(words), 1), 2),
        "unused_chars": [c for c in VOCAB if counts[c] == 0],
        "rare_chars_lt_0_01pct": [c for c in VOCAB if 0 < counts[c] / max(total, 1) < 1e-4],
        "counts": {repr(c) if c in "\n " else c: counts[c] for c in VOCAB},
        "freqs": {repr(c) if c in "\n " else c: round(counts[c] / max(total, 1), 6) for c in VOCAB},
    }


def _collect_stream(
    name: str,
    raw_iter: Iterable[str],
    worker_fn,
    total_target: int,
    workers: int,
    chunksize: int,
) -> str:
    import time

    parts: list[str] = []
    total = 0
    stop_at = total_target + 50_000  # small cushion so clean newline-aligned cut always has >= total_target chars
    last_log = 0.0
    if workers <= 1:
        for i, raw in enumerate(raw_iter):
            res = worker_fn(raw)
            if not res:
                continue
            res = res.strip("\n")
            if not res:
                continue
            parts.append(res)
            total += len(res) + 1
            now = time.time()
            if i % 500 == 0 or now - last_log >= 15.0:
                last_log = now
                print(f"  [{name}] {i:,} docs -> {total:,} / {total_target:,} chars ({min(100.0, 100 * total / total_target):.1f}%)", flush=True)
            if total >= stop_at:
                break
    else:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(workers)
        try:
            it = iter(raw_iter)
            # Feed bounded batches so early exit never leaves a streaming HF iterator dangling in pool._task_handler.
            batch_size = max(workers * chunksize * 2, 64)
            doc_idx = 0
            while total < stop_at:
                batch = []
                for _ in range(batch_size):
                    try:
                        batch.append(next(it))
                    except StopIteration:
                        break
                if not batch:
                    break
                for res in pool.map(worker_fn, batch, chunksize=chunksize):
                    doc_idx += 1
                    if not res:
                        continue
                    res = res.strip("\n")
                    if not res:
                        continue
                    parts.append(res)
                    total += len(res) + 1
                    if total >= stop_at:
                        break
                now = time.time()
                if doc_idx % 500 < batch_size or now - last_log >= 15.0 or total >= stop_at:
                    last_log = now
                    print(
                        f"  [{name}] {doc_idx:,} docs -> {total:,} / {total_target:,} chars "
                        f"({min(100.0, 100 * total / total_target):.1f}%)",
                        flush=True,
                    )
        finally:
            pool.close()
            pool.join()
    text = "\n".join(parts) + "\n"
    if len(text) < total_target:
        raise RuntimeError(f"[{name}] only collected {len(text):,} chars (needed {total_target:,})")
    # Cut cleanly at a newline near total_target so train and heldout don't split mid-word/line.
    cut = text.find("\n", total_target)
    text = text[: cut + 1] if cut != -1 and cut - total_target < 5000 else text[:total_target]
    bad = set(text) - set(VOCAB)
    assert not bad, f"[{name}] unexpected characters outside VOCAB: {bad}"
    return text


def build_corpus(
    name: str,
    out_dir: str | Path,
    train_chars: int = 50_000_000,
    heldout_chars: int = 5_000_000,
    seed: int = 354,
    workers: int | None = None,
    python_source: str = "hf",
    force: bool = False,
) -> dict:
    """Build one normalized 28-character corpus and write `<name>.txt`, `<name>_heldout.txt`, and stats."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / f"{name}.txt"
    held_path = out / f"{name}_heldout.txt"
    stats_path = out / "stats.json"

    if train_path.exists() and held_path.exists() and not force:
        all_stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
        if name in all_stats:
            print(f"[{name}] already built ({all_stats[name]['train_chars']:,} train chars); pass --force to rebuild")
            return all_stats[name]

    n_workers = workers if workers is not None else max(1, (os.cpu_count() or 4) - 1)
    total_target = train_chars + heldout_chars
    print(f"[{name}] building {train_chars:,} train + {heldout_chars:,} held-out chars (workers={n_workers})...", flush=True)

    if name == "python":
        if python_source == "local":
            raw_iter = _iter_python_local(seed)
        elif python_source.startswith("dir:"):
            raw_iter = _iter_python_local(seed, [python_source[4:]])
        else:
            raw_iter = _iter_python_hf(seed)
        text = _collect_stream(name, raw_iter, _python_worker, total_target, n_workers, chunksize=32)
    elif name == "romaji":
        raw_iter = _iter_romaji_hf(seed)
        text = _collect_stream(name, raw_iter, _romaji_worker, total_target, n_workers, chunksize=4)
    elif name == "pinyin":
        raw_iter = _iter_pinyin_hf()
        text = _collect_stream(name, raw_iter, _pinyin_worker, total_target, n_workers, chunksize=16)
    elif name == "english":
        raw_iter = _iter_english_hf()
        text = _collect_stream(name, raw_iter, normalize, total_target, n_workers, chunksize=32)
    else:
        raise ValueError(f"Unknown corpus {name!r}; expected one of {CORPORA}")

    train_txt = text[:train_chars]
    held_txt = text[train_chars : train_chars + heldout_chars]
    train_path.write_text(train_txt, encoding="utf-8")
    held_path.write_text(held_txt, encoding="utf-8")

    st = compute_corpus_stats(train_txt + held_txt, len(train_txt), len(held_txt))
    all_stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    all_stats[name] = st
    stats_path.write_text(json.dumps(all_stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{name}] done: train={len(train_txt):,}, heldout={len(held_txt):,}, "
        f"entropy={st['entropy_bpc']} bpc, mean_word={st['mean_word_len']}, "
        f"indent_frac={st['indented_line_frac']}, unused={st['unused_chars']}",
        flush=True,
    )
    return st
