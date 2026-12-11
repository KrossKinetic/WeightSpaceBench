"""Part 1 Forensics Turn Driver: weight-space identification & copying-head analysis with zero forward passes.

Supports five evaluator backends under one unified turn loop:
  - `claude_cli`:        Claude Opus 5.5 (`claude-opus-5-5`), Claude Fable 5.2 (`claude-fable-5-2`)
  - `codex_cli`:         GPT-6.2 Sol (`gpt-6.2-sol`)
  - `gemini_api`:        Gemini Neon (`gemini-4-neon`) — host-side API call, sandbox runs `--network none`
  - `openai_compat_api`: Grok 4.7 (`grok-4.7`) / OpenAI API — host-side API call, sandbox runs `--network none`
  - `selftest`:          deterministic scripted evaluator (no LLM usage; runs in Docker or `--host` mode)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import sandbox as S
from ..config import p, part1_sandbox_models
from ..turns import CODEX_FEATURES_OFF, CONTENT_FILTER, NEUTRAL_INSTRUCTIONS, _ascii
from ..worker import write_json
from . import audit
from .model import expected_block_keys
from .providers import ProviderError, make_api_chat
from .report import parse_final_answer, score_prediction

PY_BLOCK = re.compile(r"```[ \t]*python[ \t]*\n(.*?)```", re.S | re.I)

NO_EXPLANATION_PART1 = (
    "Your reply had no plain-English explanation before the ```python block, so the code was NOT run (no Python "
    "run was used). EXPLAIN EVERY STEP. Before your ```python block, write 3 to 8 sentences explaining: what the "
    "last result showed, what you conclude from it, what you will compute next and why, and what outcome would "
    "confirm or refute your hypothesis. Send the code block again, preceded by your explanation."
)

SCRIPTED_SELFTEST_REPLIES = [
    (
        "First I will inspect the 40 preloaded middle-block weight arrays in `W` to verify their shapes and "
        "dtypes, and compute the singular-value spectrum of `W_proj.3` as well as Frobenius norms of each head's "
        "centered QK and OV products. This checks the representational rank of the final block and highlights "
        "candidate previous-token heads in Layer 0.\n\n"
        "```python\n"
        "assert len(WEIGHT_NAMES) == 40\n"
        "s3 = np.linalg.svd(W['W_proj.3'].astype(np.float64), compute_uv=False)\n"
        "print('W_proj.3 s[23:30]:', np.round(s3[23:30], 3).tolist())\n"
        "d, hd = 384, 64\n"
        "P = np.eye(d) - np.full((d, d), 1.0 / d)\n"
        "M_all, B_all = {}, {}\n"
        "for l in range(4):\n"
        "    DP = W[f'ln1_w.{l}'].astype(np.float64)[:, None] * P\n"
        "    for h in range(6):\n"
        "        sl = slice(h * hd, (h + 1) * hd)\n"
        "        wq, wk = W[f'W_q.{l}'][sl].astype(np.float64) @ DP, W[f'W_k.{l}'][sl].astype(np.float64) @ DP\n"
        "        wv, wo = W[f'W_v.{l}'][sl].astype(np.float64) @ DP, W[f'W_o.{l}'][:, sl].astype(np.float64)\n"
        "        M_all[(l, h)] = (wq.T @ wk) / 8.0\n"
        "        B_all[(l, h)] = P @ (wo @ wv)\n"
        "print('Computed M_all and B_all for', len(M_all), 'heads')\n"
        "```\n"
    ),
    (
        "The persistent kernel retained `M_all` and `B_all` across cells. Next I compute directional QK-OV "
        "composition trace scores `tr(M_later @ B_earlier) / (||M_later||_F ||B_earlier||_F)` across all "
        "earlier-to-later head pairs to locate copying (induction) head candidates purely via linear algebra.\n\n"
        "```python\n"
        "best = []\n"
        "for l2 in range(1, 4):\n"
        "    for h2 in range(6):\n"
        "        M = M_all[(l2, h2)]\n"
        "        nM = np.linalg.norm(M, 'fro') + 1e-12\n"
        "        top_c, top_src = -1.0, ''\n"
        "        for l1 in range(l2):\n"
        "            for h1 in range(6):\n"
        "                B = B_all[(l1, h1)]\n"
        "                c = float(np.sum(M * B.T)) / (nM * (np.linalg.norm(B, 'fro') + 1e-12))\n"
        "                if c > top_c:\n"
        "                    top_c, top_src = c, f'L{l1}H{h1}'\n"
        "        best.append((top_c, f'L{l2}H{h2}', top_src))\n"
        "best.sort(reverse=True)\n"
        "print('Top QK-OV trace pairs:', [(h, src, round(c, 4)) for c, h, src in best[:5]])\n"
        "```\n"
    ),
    (
        "Observations: Scripted selftest inspected `W_proj.3` singular values and centered cross-layer QK-OV "
        "trace alignments across all 24 heads without running any forward pass.\n"
        "Heads:\n"
        + "\n".join(
            f"L{l}H{h}: {'previous' if (l == 0 and h == 0) else 'copy' if (l == 3 and h == 1) else 'unclear'} — scripted selftest placeholder evidence."
            for l in range(4)
            for h in range(6)
        )
        + "\nReasoning: Scripted selftest exercises end-to-end parsing, auditing, and reporting.\n"
        "corpus: english\n"
        "probabilities: python=0.20 romaji=0.15 pinyin=0.25 english=0.40\n"
    ),
]


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def render_task_prompt(cfg: dict, train_meta: dict | None = None) -> str:
    fc = cfg["part1"]["forensics"]
    tc = cfg["part1"]["training"]
    cc = cfg["part1"]["corpus"]
    steps = int((train_meta or {}).get("steps", tc["steps"]))
    bs = int((train_meta or {}).get("batch_size", tc["batch_size"]))
    seq = int((train_meta or {}).get("seq_len", tc["seq_len"]))
    total_chars = int((train_meta or {}).get("total_chars", steps * bs * seq))
    corpus_chars = int((train_meta or {}).get("train_corpus_chars", cc["train_chars"]))
    corpus_chars_m = f"{corpus_chars / 1e6:g}"

    tmpl = (S.SANDBOX / "TASK_PART1_TEMPLATE.md").read_text()
    tmpl = re.sub(r"<!--.*?-->\s*", "", tmpl, flags=re.S)
    replacements = {
        "{train_steps:,}": f"{steps:,}",
        "{batch_size}": str(bs),
        "{total_chars:,}": f"{total_chars:,}",
        "{corpus_chars_m}": corpus_chars_m,
        "{py_timeout}": str(fc["python_timeout_s"]),
        "{memory}": cfg["sandbox"]["memory"].upper().replace("G", " GB"),
        "{out_chars:,}": f"{fc['output_max_chars']:,}",
        "{py_max}": str(fc["python_runs_max"]),
    }
    for k, v in replacements.items():
        tmpl = tmpl.replace(k, v)
    return tmpl.strip() + "\n"


def verify_model_dir_clean(model_dir: Path) -> None:
    """Zero-leakage gate: ensure the mounted `/model` directory contains ONLY `blocks.npz` with the 40 expected keys."""
    files = sorted(f.name for f in model_dir.iterdir() if not f.name.startswith("."))
    if files != ["blocks.npz"]:
        raise RuntimeError(f"Zero-leakage violation in {model_dir}: expected ['blocks.npz'], found {files}")
    data = np.load(model_dir / "blocks.npz", allow_pickle=False)
    keys = sorted(data.files)
    expected = expected_block_keys()
    if keys != expected:
        raise RuntimeError(f"Zero-leakage violation in {model_dir}/blocks.npz: unexpected keys ({len(keys)} vs {len(expected)})")


def evaluator_settings(cfg: dict, evaluator: str) -> dict:
    if evaluator == "selftest":
        return {"backend": "selftest", "model": "scripted", "effort": None}
    e = cfg["evaluators"][evaluator]
    effort = e.get("effort") or e.get("reasoning_effort") or e.get("thinking_level")
    return {"backend": e["backend"], "model": e["model"], "effort": effort}


def evaluator_label(cfg: dict, evaluator: str) -> str:
    if evaluator == "selftest":
        return "selftest"
    s = evaluator_settings(cfg, evaluator)
    raw = f"{evaluator}_{s['model']}_{s['effort'] or 'default'}"
    return re.sub(r"[^A-Za-z0-9_.-]", "-", raw)


def set_evaluator_overrides(cfg: dict, evaluator: str, model: str | None, effort: str | None) -> None:
    if evaluator == "selftest":
        return
    e = cfg["evaluators"][evaluator]
    if model:
        e["model"] = model
    if effort:
        b = e["backend"]
        if b == "claude_cli":
            e["effort"] = effort
        elif b == "gemini_api":
            e["thinking_level"] = effort
        else:
            e["reasoning_effort"] = effort


def _extract_python_action(text: str) -> tuple[str, str | None, int]:
    """Return (prose_before_block, code_or_none, n_blocks)."""
    blocks = list(PY_BLOCK.finditer(text))
    if not blocks:
        return text.strip(), None, 0
    m = blocks[0]
    return text[: m.start()].strip(), m.group(1), len(blocks)


class ForensicsDriver:
    """Turn-based Part 1 weight-forensics harness (persistent Python kernel, zero forward passes)."""

    def __init__(
        self,
        cfg: dict,
        model_id: str,
        evaluator: str,
        attempt: int,
        run_dir: Path,
        model_dir: Path,
        task_text: str,
        *,
        host_mode: bool = False,
        scripted: list[str] | None = None,
    ):
        self.cfg = cfg
        self.fc = cfg["part1"]["forensics"]
        self.model_id = model_id
        self.evaluator = evaluator
        self.attempt = attempt
        self.run_dir = Path(run_dir)
        self.ws = self.run_dir / "workspace"
        self.home = self.run_dir / "agent_home"
        self.turns_dir = self.run_dir / "turns"
        self.model_dir = Path(model_dir)
        self.task_text = task_text
        self.host_mode = host_mode
        self.scripted = list(scripted) if scripted is not None else (
            list(SCRIPTED_SELFTEST_REPLIES) if evaluator == "selftest" else None
        )

        self.es = evaluator_settings(cfg, evaluator)
        self.backend = self.es["backend"]
        self.container = re.sub(r"[^a-zA-Z0-9_.-]", "-", f"wsb-p1-{model_id}-{evaluator}-a{attempt}")
        self._host_kernel_proc: subprocess.Popen | None = None

        self.ws.mkdir(parents=True, exist_ok=True)
        self.home.mkdir(parents=True, exist_ok=True)
        self.turns_dir.mkdir(parents=True, exist_ok=True)
        if not (self.ws / "notes.md").exists():
            (self.ws / "notes.md").write_text("")
        (self.ws / "TASK.md").write_text(self.task_text)

        self.state_path = self.run_dir / "state.json"
        self.st = (
            json.loads(self.state_path.read_text())
            if self.state_path.exists()
            else {
                "model_id": model_id,
                "evaluator": evaluator,
                "evaluator_label": evaluator_label(cfg, evaluator),
                "backend": self.backend,
                "model": self.es["model"],
                "effort": self.es["effort"],
                "attempt": attempt,
                "turn": 0,
                "runs": 0,
                "thread": None,
                "handoffs": 0,
                "since_handoff": 0,
                "explain_streak": 0,
                "format_retries": 0,
                "context_tokens": 0,
                "codex_cum_input": 0,
                "agent_seconds": 0.0,
                "wall_base": 0.0,
                "kernel_restarts": 0,
                "done": False,
                "next": None,
            }
        )

        self.api_chat = None
        if self.backend in ("gemini_api", "openai_compat_api"):
            self.api_chat = make_api_chat(cfg["evaluators"][evaluator], NEUTRAL_INSTRUCTIONS.strip())

    # ------------------------------------------------------------------ kernel lifecycle

    def start_sandbox(self) -> None:
        verify_model_dir_clean(self.model_dir)
        if self.host_mode:
            self._start_host_kernel()
            return
        S.sh(["docker", "rm", "-f", self.container], check=False, capture=True)
        sb = self.cfg["sandbox"]
        image = self.fc.get("sandbox_image", sb["image"])
        # Check if part1 image exists; fall back to base sandbox image if not built yet.
        if S.sh(["docker", "image", "inspect", image], check=False, capture=True).returncode != 0:
            image = sb["image"]

        uses_cli_net = self.backend in ("claude_cli", "codex_cli")
        if uses_cli_net:
            S.ensure_network(self.cfg)
            proxy = f"http://{sb['proxy_name']}:8888"
            net = [
                "--network", sb["network"],
                "-e", f"HTTPS_PROXY={proxy}", "-e", f"HTTP_PROXY={proxy}",
                "-e", f"https_proxy={proxy}", "-e", f"http_proxy={proxy}",
                "-e", "NO_PROXY=localhost,127.0.0.1",
            ]
        else:
            # Host-side API evaluators (Gemini/Grok/OpenAI) & selftest: completely air-gapped container!
            net = ["--network", "none"]

        codex_home = self.home / ".codex"
        codex_home.mkdir(parents=True, exist_ok=True)
        (codex_home / "instructions_neutral.md").write_text(NEUTRAL_INSTRUCTIONS)

        cmd = [
            "docker", "run", "-d", "--name", self.container, *net,
            "--memory", sb["memory"], "--cpus", str(sb["cpus"]),
            "-e", "WSB_MODEL=/model", "-e", "WSB_WORK=/work", "-e", "HOME=/home/agent",
            "-v", f"{self.ws}:/work",
            "-v", f"{self.model_dir}:/model:ro",
            "-v", f"{S.SANDBOX / 'wsb'}:/opt/wsb/wsb:ro",
            "-v", f"{self.home}:/home/agent",
        ]
        if self.backend == "codex_cli":
            auth = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
            if not auth.exists():
                raise RuntimeError(f"{auth} not found — run `codex login` on the host first")
            cmd += ["-v", f"{auth}:/home/agent/.codex/auth.json:ro", "-e", "CODEX_HOME=/home/agent/.codex"]
        elif self.backend == "claude_cli":
            if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
                raise RuntimeError("CLAUDE_CODE_OAUTH_TOKEN is not set — add it to `.env`")
            cmd += [
                "-e", "CLAUDE_CODE_OAUTH_TOKEN",
                "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
                "-e", "DISABLE_AUTOUPDATER=1",
            ]
        cmd += [image, "sleep", "infinity"]
        S.sh(cmd, capture=True)
        self._start_docker_kernel()

    def stop_sandbox(self) -> None:
        if self.host_mode:
            if self._host_kernel_proc and self._host_kernel_proc.poll() is None:
                self._host_kernel_proc.terminate()
                try:
                    self._host_kernel_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._host_kernel_proc.kill()
            self._host_kernel_proc = None
            return
        S.sh(["docker", "rm", "-f", self.container], check=False, capture=True)

    def _reset_kernel_dirs(self) -> Path:
        k = self.ws / ".wsb" / "kernel"
        for sub in ("requests", "responses"):
            (k / sub).mkdir(parents=True, exist_ok=True)
            for f in (k / sub).glob("*"):
                f.unlink()
        (k / "ready").unlink(missing_ok=True)
        return k

    def _wait_kernel_ready(self, k: Path) -> None:
        t0 = time.time()
        while not (k / "ready").exists():
            if time.time() - t0 > 120:
                raise RuntimeError("Part 1 forensics kernel did not start within 120s")
            time.sleep(0.2)

    def _start_host_kernel(self) -> None:
        k = self._reset_kernel_dirs()
        env = dict(os.environ)
        env["WSB_WORK"] = str(self.ws)
        env["WSB_MODEL"] = str(self.model_dir)
        env["PYTHONPATH"] = str(S.SANDBOX) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._host_kernel_proc = subprocess.Popen(
            [sys.executable, "-m", "wsb.forensics_kernel"],
            cwd=str(self.ws),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._wait_kernel_ready(k)

    def _start_docker_kernel(self) -> None:
        k = self._reset_kernel_dirs()
        S.sh(
            ["docker", "exec", "-d", "-w", "/work", self.container, "python", "-m", "wsb.forensics_kernel"],
            capture=True,
        )
        self._wait_kernel_ready(k)

    def _kernel_alive(self) -> bool:
        if self.host_mode:
            return self._host_kernel_proc is not None and self._host_kernel_proc.poll() is None
        r = S.sh(["docker", "exec", self.container, "pgrep", "-f", "wsb.forensics_kernel"], check=False, capture=True)
        return r.returncode == 0

    def _restart_kernel(self, reason: str) -> str:
        if self.host_mode:
            self.stop_sandbox()
            self._start_host_kernel()
        else:
            S.sh(["docker", "exec", self.container, "pkill", "-9", "-f", "wsb.forensics_kernel"], check=False, capture=True)
            time.sleep(1)
            self._start_docker_kernel()
        self.st["kernel_restarts"] += 1
        return f"The kernel was restarted ({reason}); its variables were lost. `W` and `/work` files are intact."

    def run_python(self, code: str) -> str:
        k = self.ws / ".wsb" / "kernel"
        n = self.st["runs"] + 1
        req, resp = k / "requests" / f"{n}.py", k / "responses" / f"{n}.txt"
        tmp = k / "requests" / f".{n}.tmp"
        tmp.write_text(code)
        os.replace(tmp, req)
        t0, last_check = time.time(), time.time()
        while not resp.exists():
            if time.time() - t0 > self.fc["python_timeout_s"]:
                return self._restart_kernel(f"execution exceeded {self.fc['python_timeout_s']} seconds")
            if time.time() - last_check > 5:
                last_check = time.time()
                if not self._kernel_alive():
                    return self._restart_kernel("it ran out of memory or crashed")
            time.sleep(0.15)
        time.sleep(0.05)
        return resp.read_text()

    # ------------------------------------------------------------------ evaluator calls

    def _cli_cmd(self, resume: str | None) -> list[str]:
        e = self.cfg["evaluators"][self.evaluator]
        if self.backend == "codex_cli":
            opts = [
                "--json", "--skip-git-repo-check", "-m", e["model"],
                "-c", f'model_reasoning_effort="{e.get("reasoning_effort", "high")}"',
                "-c", 'web_search="disabled"',
                "-c", 'approval_policy="never"',
                "-c", 'sandbox_mode="read-only"',
                "-c", 'model_instructions_file="/home/agent/.codex/instructions_neutral.md"',
                "-c", "agents.enabled=false",
            ]
            for f in CODEX_FEATURES_OFF:
                opts += ["-c", f"features.{f}=false"]
            return ["codex", "exec"] + (["resume"] if resume else []) + opts + ([resume] if resume else []) + ["-"]
        if self.backend == "claude_cli":
            cmd = [
                "claude", "-p", "--output-format", "stream-json", "--verbose",
                "--model", e["model"], "--tools", "", "--system-prompt", NEUTRAL_INSTRUCTIONS.strip(),
            ]
            if e.get("effort"):
                cmd += ["--effort", e["effort"]]
            if resume:
                cmd += ["--resume", resume]
            return cmd
        raise ValueError(f"Not a CLI backend: {self.backend}")

    def _parse_cli_events(self, out: str) -> tuple[str, str | None, str | None]:
        texts, thread, error = [], None, None
        for line in out.splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            typ = ev.get("type")
            if typ == "thread.started":
                thread = ev.get("thread_id")
            elif typ == "item.completed" and ev.get("item", {}).get("type") == "agent_message":
                texts.append(ev["item"].get("text", ""))
            elif typ == "turn.completed" and ev.get("usage"):
                cum = int(ev["usage"].get("input_tokens", 0))
                prev = self.st.get("codex_cum_input", 0) if self.st.get("thread") else 0
                self.st["codex_cum_input"] = cum
                self.st["context_tokens"] = max(cum - prev, 0)
            elif typ in ("turn.failed", "error"):
                msg = ev.get("message") or ev.get("error")
                if "Reconnecting" not in str(msg):
                    error = json.dumps(msg) if not isinstance(msg, str) else msg
            elif typ == "system" and ev.get("session_id"):
                thread = ev["session_id"]
            elif typ == "result":
                thread = ev.get("session_id", thread)
                u = ev.get("usage") or {}
                if u:
                    self.st["context_tokens"] = int(
                        u.get("input_tokens", 0)
                        + u.get("cache_read_input_tokens", 0)
                        + u.get("cache_creation_input_tokens", 0)
                    )
                if ev.get("is_error"):
                    error = str(ev.get("result") or ev.get("subtype"))
                elif ev.get("result"):
                    texts = [ev["result"]]
        return "\n\n".join(t for t in texts if t), thread, error

    def call_evaluator(self, message: str, tdir: Path) -> tuple[str, str | None]:
        if self.scripted is not None:
            reply = self.scripted.pop(0) if self.scripted else "Done."
            (tdir / "events.jsonl").write_text("")
            return reply, "scripted"

        if self.api_chat is not None:
            if self.st["thread"] is None:
                self.api_chat.reset()
            attempt = 0
            while True:
                attempt += 1
                t0 = time.time()
                try:
                    res = self.api_chat.send(message, timeout=self.fc["turn_timeout_s"])
                    self.st["agent_seconds"] += time.time() - t0
                    (tdir / "events.jsonl").write_text(res.raw)
                    if res.thoughts:
                        (tdir / "thoughts.md").write_text(res.thoughts)
                    if res.prompt_tokens:
                        self.st["context_tokens"] = res.prompt_tokens
                    if res.text.strip():
                        return res.text, "api"
                    self.api_chat.rollback()
                    err = "empty reply"
                    rate_limited = False
                except ProviderError as ex:
                    self.st["agent_seconds"] += time.time() - t0
                    err = str(ex)
                    rate_limited = ex.rate_limited
                    if not ex.retryable:
                        raise
                if attempt >= self.fc["max_call_retries"]:
                    raise RuntimeError(f"API evaluator failed {attempt} times: {err[:400]}")
                wait = (self.cfg["attempt"]["usage_limit_wait_minutes"] * 60) if rate_limited else min(30 * 2 ** min(attempt - 1, 4), 600)
                log(f"  API call failed (attempt {attempt}): {err[:180]}; retrying in {wait}s")
                time.sleep(wait)

        # CLI backends inside Docker (claude_cli, codex_cli)
        resume = self.st["thread"]
        attempt = 0
        while True:
            attempt += 1
            cmd = ["docker", "exec", "-i", "-w", "/work", self.container] + self._cli_cmd(resume)
            t0 = time.time()
            try:
                proc = subprocess.run(cmd, input=message, capture_output=True, text=True, timeout=self.fc["turn_timeout_s"])
                out, err = proc.stdout, proc.stderr
            except subprocess.TimeoutExpired as ex:
                out = (ex.stdout or "") if isinstance(ex.stdout, str) else ""
                err = "turn timed out"
            (tdir / "events.jsonl").write_text(out)
            (tdir / "stderr.log").write_text(err or "")
            reply, thread, error = self._parse_cli_events(out)
            self.st["agent_seconds"] += time.time() - t0
            if reply.strip() and not error:
                return reply, thread or resume
            blob = (error or "") + (err or "")[-3000:]
            if CONTENT_FILTER.search(blob):
                raise RuntimeError(f"Provider content filter refused the turn: {blob[:400]}")
            wait = (
                self.cfg["attempt"]["usage_limit_wait_minutes"] * 60
                if S.USAGE_LIMIT.search(blob)
                else min(60 * 2 ** min(attempt - 1, 4), 1800)
            )
            log(f"  CLI call failed (attempt {attempt}): {(error or err or 'empty reply')[-180:]!r}; retry in {wait}s")
            if attempt >= self.fc["max_call_retries"]:
                raise RuntimeError(f"CLI evaluator failed {attempt} times: {(error or err)[-400:]}")
            time.sleep(wait)

    # ------------------------------------------------------------------ turn loop

    def _status(self, elapsed_s: float) -> str:
        return (
            f"[status] elapsed {elapsed_s / 60:.1f} min · "
            f"Python runs {self.st['runs']}/{self.fc['python_runs_max']} · forward passes: 0 (forbidden)"
        )

    def _handoff_message(self, last_result: str, kernel_note: str = "") -> str:
        notes = (self.ws / "notes.md").read_text(errors="replace") if (self.ws / "notes.md").exists() else ""
        kernel = kernel_note or "Your persistent Python kernel is still running with its variables."
        return (
            f"{self.task_text}\n\n"
            f"THIS IS A RESTARTED CONVERSATION (to keep context compact): {self.st['turn']} turns occurred earlier; "
            f"Python runs used: {self.st['runs']}/{self.fc['python_runs_max']}. {kernel}\n"
            f"YOUR NOTEBOOK (/work/notes.md, last 8,000 chars):\n```\n{notes[-8000:]}\n```\n"
            f"Continue your analysis.\n\nLast result:\n{last_result}"
        )

    def _tool_log(self, kind: str, **kw) -> None:
        with open(self.run_dir / "tool_calls.jsonl", "a") as f:
            f.write(json.dumps({"turn": self.st["turn"], "t": time.time(), "kind": kind, **kw}, default=str) + "\n")

    def save(self) -> None:
        write_json(self.state_path, self.st)

    def run(self) -> dict:
        resumed = self.st["turn"] > 0 and not self.st["done"]
        self.start_sandbox()
        t_session = time.time()
        timeout_s = self.fc["timeout_hours"] * 3600

        if self.st["turn"] == 0:
            message = self.task_text
        elif resumed:
            log(f"resuming {self.model_id}/{self.evaluator}/attempt{self.attempt} at turn {self.st['turn']} via handoff")
            self.st["thread"], self.st["since_handoff"] = None, 0
            self.st["handoffs"] += 1
            message = self._handoff_message(
                self.st.get("next") or "(harness restarted)",
                "Your kernel was restarted when the harness resumed; variables were lost, `W` is reloaded.",
            )
        else:
            message = self.task_text

        try:
            while True:
                self.st["turn"] += 1
                self.st["since_handoff"] += 1
                tdir = self.turns_dir / f"t{self.st['turn']:04d}"
                tdir.mkdir(exist_ok=True)
                elapsed = self.st["wall_base"] + (time.time() - t_session)

                force_final = elapsed > timeout_s or self.st["runs"] >= self.fc["python_runs_max"]
                if force_final:
                    message += (
                        "\n\nYour Python run/time limit has been reached. Do NOT include a ```python block now; "
                        "submit your complete final answer in the required format (Observations, Heads L0H0..L3H5, "
                        "Reasoning, corpus, probabilities)."
                    )

                full_prompt = f"{self._status(elapsed)}\n\n{message}"
                (tdir / "prompt.txt").write_text(full_prompt)
                self.st["next"] = message
                self.save()

                t_call = time.time()
                reply, thread = self.call_evaluator(full_prompt, tdir)
                self.st["thread"] = thread
                (tdir / "answer.md").write_text(reply)
                (tdir / "run.json").write_text(
                    json.dumps({"evaluator": self.evaluator, "seconds": round(time.time() - t_call, 1), "thread": thread})
                )

                prose, code, n_blocks = _extract_python_action(reply)

                if code is None:
                    parsed = parse_final_answer(reply)
                    if not parsed["valid_structure"] and self.st["format_retries"] < self.fc["max_format_retries"]:
                        self.st["format_retries"] += 1
                        reason = "; ".join(parsed["warnings"])
                        self._tool_log("rejected_format", reason=reason, text=reply[:1000])
                        log(f"  turn {self.st['turn']}: final answer incomplete ({reason}); asking for completion")
                        message = (
                            f"Your final answer was missing required structured fields ({reason}). "
                            "Without running any more code, please provide your complete final answer containing:\n"
                            "- `Observations:` ...\n"
                            "- `Heads:` all 24 lines `L0H0:` through `L3H5:` (each labeled previous / local / broad / copy / unclear)\n"
                            "- `Reasoning:` ...\n"
                            "- `corpus: <python | romaji | pinyin | english>`\n"
                            "- `probabilities: python=<p> romaji=<p> pinyin=<p> english=<p>` (summing to 1.0, not all equal)."
                        )
                        continue
                    (self.run_dir / "final_answer.md").write_text(reply)
                    self._tool_log("final", text=reply[:4000], warnings=parsed["warnings"])
                    log(
                        f"  turn {self.st['turn']}: FINAL answer submitted — corpus={parsed['corpus_guess']} "
                        f"conf={parsed['confidence']} copy_heads={parsed['copy_heads']}"
                    )
                    self.st["done"] = True
                    self.save()
                    break

                # Code block path
                if force_final:
                    message = (
                        "Python run/time limit reached; your code block was NOT run. Please reply WITHOUT any "
                        "```python block and provide your complete final answer now."
                    )
                    continue

                if (
                    len(re.sub(r"\s+", " ", prose)) < self.fc["explanation_min_chars"]
                    and self.st["explain_streak"] < self.fc["max_rejections_in_a_row"]
                ):
                    self.st["explain_streak"] += 1
                    self._tool_log("rejected_explanation", text=reply[:500])
                    log(f"  turn {self.st['turn']}: code block returned unrun (missing explanation)")
                    message = NO_EXPLANATION_PART1
                    continue

                self.st["explain_streak"] = 0
                with open(self.run_dir / "explanations.md", "a") as f:
                    f.write(f"\n## Turn {self.st['turn']} (python)\n\n{prose}\n")

                first_line = next((ln.strip("# ").strip() for ln in code.splitlines() if ln.strip()), "")
                log(f"  turn {self.st['turn']} · python run {self.st['runs'] + 1}: {first_line[:110]}")
                t_py = time.time()
                out = self.run_python(code)
                self.st["runs"] += 1
                self._tool_log("python", code=code, output=out[:20000], seconds=round(time.time() - t_py, 1))

                extra = "" if n_blocks <= 1 else "\n(Only the first ```python block of your reply was run.)"
                out_clean = _ascii(out, self.fc["output_max_chars"])
                if out_clean.startswith("The kernel was restarted"):
                    nxt = out_clean + extra
                else:
                    nxt = (
                        f"OUTPUT of Python run {self.st['runs']} of at most {self.fc['python_runs_max']}:\n"
                        f"```\n{out_clean}\n```{extra}"
                    )

                if self.st["turn"] >= self.fc["max_turns"]:
                    (self.run_dir / "final_answer.md").write_text(reply)
                    self.st["done"] = True
                    self.save()
                    break

                ctx = self.st.get("context_tokens", 0)
                if ctx >= self.fc["handoff_context_tokens"] or self.st["since_handoff"] >= self.fc["handoff_max_turns"]:
                    self.st["thread"], self.st["since_handoff"] = None, 0
                    if self.api_chat is not None:
                        self.api_chat.reset()
                    self.st["handoffs"] += 1
                    self.st["context_tokens"], self.st["codex_cum_input"] = 0, 0
                    self._tool_log("handoff", handoffs=self.st["handoffs"])
                    log(f"  handoff #{self.st['handoffs']} (context {ctx:,} tokens)")
                    nxt = self._handoff_message(nxt)

                message = nxt
                self.save()
        except KeyboardInterrupt:
            self.save()
            log("interrupted (Ctrl+C): stopping sandbox; progress saved (re-run same command to resume)")
            raise SystemExit(1)
        finally:
            self.st["wall_base"] += time.time() - t_session
            self.save()
            self.stop_sandbox()

        return self.finalize_result()

    def finalize_result(self) -> dict:
        final_text = (self.run_dir / "final_answer.md").read_text() if (self.run_dir / "final_answer.md").exists() else ""
        parsed = parse_final_answer(final_text)

        models_root = p(self.cfg, "models")
        heads_path = models_root / "heads.json"
        truth = None
        score = None
        if heads_path.exists():
            all_heads = json.loads(heads_path.read_text())
            if self.model_id in all_heads:
                truth_entry = all_heads[self.model_id]
                truth = {"corpus": truth_entry["corpus"], "copy_heads": truth_entry["copy_heads"]}
                score = score_prediction(
                    parsed,
                    truth_entry,
                    induct_threshold=float(self.cfg["part1"]["ground_truth"]["induct_threshold"]),
                )

        res = {
            "model_id": self.model_id,
            "evaluator": self.evaluator,
            "evaluator_label": evaluator_label(self.cfg, self.evaluator),
            "evaluator_model": self.es["model"],
            "evaluator_effort": self.es["effort"],
            "backend": self.backend,
            "attempt": self.attempt,
            "finished": datetime.now(timezone.utc).isoformat(),
            "turns": self.st["turn"],
            "python_runs": self.st["runs"],
            "handoffs": self.st["handoffs"],
            "agent_seconds": round(self.st["agent_seconds"], 1),
            "wall_seconds": round(self.st["wall_base"], 1),
            "parsed": parsed,
            "truth": truth,
            "score": score,
        }
        write_json(self.run_dir / "result.json", res)
        audit.build(self.run_dir)
        flags = json.loads((self.run_dir / "activity_flags.json").read_text())
        res["flags"] = flags
        write_json(self.run_dir / "result.json", res)
        return res


def run_attempt(
    cfg: dict,
    model_id: str,
    evaluator: str,
    attempt: int,
    *,
    force: bool = False,
    host_mode: bool = False,
) -> dict:
    sb_model_dir = part1_sandbox_models(cfg) / model_id
    if not (sb_model_dir / "blocks.npz").exists():
        raise FileNotFoundError(
            f"Stripped checkpoint not found at {sb_model_dir}/blocks.npz — run `wsbench part1 package` first"
        )
    run_dir = p(cfg, "runs") / model_id / evaluator_label(cfg, evaluator) / f"attempt{attempt}"
    if force and run_dir.exists():
        shutil.rmtree(run_dir)
    res_path = run_dir / "result.json"
    if res_path.exists():
        log(f"skipping finished attempt {run_dir}")
        return json.loads(res_path.read_text())

    # Load neutral training metadata (steps/batch_size/total_chars only — NEVER the corpus name!).
    key_path = p(cfg, "models") / "key.json"
    train_meta = None
    if key_path.exists():
        kd = json.loads(key_path.read_text())
        if model_id in kd:
            raw_meta = kd[model_id].get("train_meta") or {}
            train_meta = {
                k: raw_meta[k]
                for k in ("steps", "batch_size", "seq_len", "total_chars", "train_corpus_chars")
                if k in raw_meta
            }

    task_text = render_task_prompt(cfg, train_meta=train_meta)
    run_dir.mkdir(parents=True, exist_ok=True)
    driver = ForensicsDriver(
        cfg,
        model_id,
        evaluator,
        attempt,
        run_dir,
        sb_model_dir,
        task_text,
        host_mode=host_mode,
    )
    return driver.run()
