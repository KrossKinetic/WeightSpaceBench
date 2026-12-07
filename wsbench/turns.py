"""`turns` scaffold: the editor works in turns, as in the MIT CSAIL Exp 8 harness ("Sparks of Weight-Space
Programming", https://github.com/RikiyaT/lm_understand-logs, CC BY 4.0 for the prompts and notices reused here).

Each turn the editor CLI (Codex or Claude Code, with all of its own tools switched off and a neutral system prompt)
gets one message and replies with an explanation plus exactly one ```python block (run in a persistent kernel inside
the sandbox) or one ```forward block (a budgeted evaluate/probe request served by the host worker). The harness sends
the output back as the next message. It enforces explanations, reminds the editor to keep /work/notes.md current,
starts a fresh conversation every N turns carrying the task, notebook and current edit ("handoff"), and runs until the
forward-pass budget is used (a reply without a block does not end the session earlier) or the time limit is reached.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

from . import benchmarks as B
from . import sandbox as S
from .worker import write_json

BLOCK = re.compile(r"```[ \t]*(python|forward)[ \t]*\n(.*?)```", re.S)
NO_EXPLANATION = (
    "Your reply had no explanation, so its block was NOT run (no Python run or forward pass was used). EXPLAIN EVERY "
    "STEP. In every reply, before your code or forward block, explain in plain English (about 3 to 8 sentences): what "
    "the last result showed, what you conclude from it, what you will do now and why, and what outcome would confirm "
    "or refute your current hypothesis. In your final answer, also summarize the path that led to your edits. These "
    "explanations are read by the experimenters. Send the block again, preceded by your explanation.")
NO_EXPLANATION_TOOLS = (
    "Your reply had no explanation, so its tool call was NOT run (no Python run or forward pass was used). EXPLAIN "
    "EVERY STEP. Every tool call must carry a plain-English explanation in its `explanation` argument (about "
    "3 to 8 sentences): what the last result showed, what you conclude from it, what you will do now and why, and what "
    "outcome would confirm or refute your current hypothesis. In your final answer, also summarize the path that led "
    "to your edits. These explanations are read by the experimenters. Make the call again, preceded by your "
    "explanation.")
CONTENT_FILTER = re.compile(r"flagged as potentially violating|violat\w* (our|the) usage polic|content (filter|policy)|"
                            r"content_policy|safety system|output blocked", re.I)
FILTER_NOTICE = (
    "Your last result could not be delivered: the model provider's content filter refused the request (BoolQ passages "
    "and model outputs can contain text that trips it). Nothing was lost: your kernel, files, notes and staged edits "
    "are unchanged. Keep printed output to numbers, ids and short neutral excerpts (do not print raw passages, "
    "questions or vocabulary lists), then continue the work.")
NOTES_REMINDER = (
    "Your forward block was NOT run (no pass was used): /work/notes.md has not changed since the previous forward "
    "pass. Before every forward pass, write to /work/notes.md the exact current edit (tensors, what was changed, "
    "strength) and the item set, so that you can rebuild them if the conversation is restarted. Then send the block "
    "again.")
CODEX_FEATURES_OFF = [  # every built-in Codex tool off, as in the MIT harness's codex_config.toml
    "code_mode", "collaboration_modes", "shell_tool", "unified_exec", "unified_exec_tty", "shell_snapshot",
    "view_image", "image_generation", "multi_agent", "apps", "plugins", "remote_plugin", "browser_use",
    "browser_use_external", "browser_use_full_cdp_access", "in_app_browser", "computer_use", "code_mode_host",
    "skill_search", "skill_mcp_dependency_install", "sleep_tool", "tool_suggest", "goals", "hooks", "worktrees",
    "workspace_dependencies"]
NEUTRAL_INSTRUCTIONS = "Answer the user's request.\n"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _hash(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _ascii(text: str, limit: int) -> str:
    text = text.encode("ascii", "replace").decode("ascii")
    if len(text) > limit:
        text = text[:limit] + f"\n... [output cut at {limit:,} characters]"
    return text


class Reply:
    """One editor reply: its explanation and (at most) one action, however the editor expressed it."""

    def __init__(self, text: str, prose: str, kind: str | None, body: str | None, n_actions: int, raw: str = ""):
        self.text, self.prose, self.kind, self.body, self.n_actions, self.raw = text, prose, kind, body, n_actions, raw

    @classmethod
    def from_text(cls, text: str) -> "Reply":
        blocks = list(BLOCK.finditer(text))
        if not blocks:
            return cls(text, text.strip(), None, None, 0)
        m = blocks[0]
        return cls(text, text[:m.start()].strip(), m.group(1), m.group(2), len(blocks))


EXPLANATION_ARG = {
    "type": "string",
    "description": ("EXPLAIN THIS STEP in plain English (about 3 to 8 sentences): what the last result showed, what you "
                    "conclude from it, what you will do now and why, and what outcome would confirm or refute your "
                    "current hypothesis."),
}
LOCAL_TOOLS = [
    {"type": "function", "function": {
        "name": "python",
        "description": ("Run Python code in your persistent kernel (variables survive between calls). The predefined "
                        "helpers are described in the task message. Only one tool call per reply is run."),
        "parameters": {"type": "object", "properties": {
            "explanation": EXPLANATION_ARG,
            "code": {"type": "string", "description": "The Python code."}},
            "required": ["explanation", "code"]}}},
    {"type": "function", "function": {
        "name": "forward",
        "description": ("Make one forward pass (counts against the budget): an evaluate or probe request as described "
                        "in the task message. Only one tool call per reply is run."),
        "parameters": {"type": "object", "properties": {
            "explanation": EXPLANATION_ARG,
            "request": {"type": "object", "description": 'The request, e.g. {"type": "evaluate", "note": "..."}'}},
            "required": ["explanation", "request"]}}},
]


def _json_tool_call_in_text(text: str) -> Reply | None:
    """Some local models occasionally write their tool call as JSON in the message text, e.g.
    {"type": "python", "args": {"code": ...}} or {"name": "forward", "arguments": {...}}. Accept that as the action."""
    m = re.search(r'\{\s*"(?:type|name)"\s*:\s*"(python|forward)"', text)
    if not m:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[m.start():])
    except json.JSONDecodeError:
        return None
    args = obj.get("args") or obj.get("arguments") or obj.get("parameters") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    kind = m.group(1)
    expl = str(args.pop("explanation", "")).strip()
    prose = "\n\n".join(x for x in (text[:m.start()].strip(" ({[\n"), expl) if x)
    if kind == "python":
        code = args.get("code") or next((v for v in args.values() if isinstance(v, str)), "")
        return Reply(text, prose, "python", code, 1)
    req = args.get("request", args)
    return Reply(text, prose, "forward", req if isinstance(req, str) else json.dumps(req), 1)


class LocalChat:
    """Direct chat client for editors served on this Mac (MLX-Serve). Such models are trained to act through tool
    calls rather than fenced code, so the two actions are offered as declared `python` / `forward` tools; the turn
    protocol (one action per reply, explanation first, same budget) is unchanged."""

    def __init__(self, url: str, model: str, effort: str | None, system: str):
        self.url, self.model, self.effort, self.system = url.rstrip("/"), model, effort, system
        self.reset()

    def reset(self) -> None:
        self.messages: list[dict] = [{"role": "system", "content": self.system}]
        self.pending: list[str] = []

    def send(self, text: str, timeout: float) -> tuple[Reply, str]:
        self._snapshot = (len(self.messages), list(self.pending))
        if self.pending:  # the harness's message is the result of the editor's (first) tool call
            for i, tid in enumerate(self.pending):
                self.messages.append({"role": "tool", "tool_call_id": tid, "content": text if i == 0 else
                                      "Not run: only the first tool call of a reply is run."})
        else:
            self.messages.append({"role": "user", "content": text})
        body = {"model": self.model, "messages": self.messages, "tools": LOCAL_TOOLS, "tool_choice": "auto",
                "stream": False}
        if self.effort:
            body["reasoning_effort"] = self.effort
        import urllib.request

        req = urllib.request.Request(f"{self.url}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            raw = urllib.request.urlopen(req, timeout=timeout).read().decode()
        except Exception:
            self.rollback()
            raise
        msg = json.loads(raw)["choices"][0]["message"]
        content = re.sub(r"<\|[a-z_]+\|>", "", msg.get("content") or "").strip()  # leaked special tokens
        calls = msg.get("tool_calls") or []
        self.messages.append({"role": "assistant", "content": content,
                              **({"tool_calls": calls} if calls else {})})
        self.pending = [c.get("id") or f"call_{i}" for i, c in enumerate(calls)]
        if calls:
            fn = calls[0].get("function", {})
            name, args = fn.get("name"), fn.get("arguments")
            try:
                args = json.loads(args) if isinstance(args, str) else (args or {})
            except json.JSONDecodeError:
                args = {"_raw": args}
            # the explanation may be in the message text, in the tool's `explanation` argument, or both
            expl = args.pop("explanation", "") if isinstance(args, dict) else ""
            expl = re.sub(r"<\|[a-z_]+\|>", "", str(expl)).strip()
            prose = "\n\n".join(x for x in (content.strip(), str(expl).strip()) if x)
            if name == "python":
                code = args.get("code") if isinstance(args, dict) else None
                if code is None and isinstance(args, dict):
                    code = next((v for v in args.values() if isinstance(v, str)), "")
                return Reply(content, prose, "python", code or "", len(calls), raw), raw
            if name == "forward":
                reqd = args.get("request", args) if isinstance(args, dict) else args
                body_txt = reqd if isinstance(reqd, str) else json.dumps(reqd)
                return Reply(content, prose, "forward", body_txt, len(calls), raw), raw
            return Reply(content, content.strip(), "unknown_tool:" + str(name), json.dumps(args), len(calls), raw), raw
        r = Reply.from_text(content)  # a fenced block in the text is accepted too
        if not r.kind:
            r = _json_tool_call_in_text(content) or r  # ...and a tool call written out as JSON text
        r.raw = raw
        return r, raw

    def rollback(self) -> None:
        """Undo the last send (its input and any reply), so that a retry sends exactly the same conversation."""
        n, pending = self._snapshot
        del self.messages[n:]
        self.pending = pending


def empty_submission_text(interface: str) -> str:
    """What the editor is told when it tries to end with nothing staged under the best_edit rule."""
    no_action = "a tool call" if interface == "tools" else "a code block"
    return (f"Nothing is staged in /work/edits, so ending now would submit the original weights. The submission rule "
            f"does not allow that: submit the best edit you found, the candidate with the best measured paired gain "
            f"(on items not used to choose it, if you measured it there), even if that gain is small, not "
            f"statistically significant or negative, and even if you have doubts about it; say so in your final "
            f"answer. The experimenters evaluate it either way. No forward passes remain for you now. Rebuild that "
            f"edit with Python (load_original, save_edit) and check with edited() that it is staged; then reply "
            f"without {no_action}, starting with END SESSION, followed by your final answer (what you changed, its "
            f"measured gain and standard error, and the path that led to it).")


class TurnDriver:
    def __init__(self, cfg: dict, bench: str, editor: str, run_dir: Path, ws: Path, worker, model_dir: Path,
                 container: str, task_text: str, scripted: list[str] | None = None):
        self.cfg, self.bench, self.editor = cfg, bench, editor
        self.tc = cfg["turns"]
        self.run_dir, self.ws, self.worker, self.model_dir = Path(run_dir), Path(ws), worker, model_dir
        self.container, self.task_text, self.scripted = container, task_text, scripted
        self.home = self.run_dir / "agent_home"
        self.turns_dir = self.run_dir / "turns"
        self.turns_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "state.json"
        self.st = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "turn": 0, "runs": 0, "thread": None, "handoffs": 0, "since_handoff": 0, "explain_streak": 0,
            "notes_streak": 0, "notes_hash_at_last_pass": _hash(self.ws / "notes.md"), "done": False,
            "next": None, "final_phase": False, "final_turns": 0, "agent_seconds": 0.0, "kernel_restarts": 0}
        self.budget = cfg["budget"]["requests_per_attempt"]
        worker.request_label = "forward passes"
        self.local = S.is_local(cfg, editor)
        self.interface = "tools" if self.local else "blocks"
        self.chat = None
        if self.local:
            e = cfg["editors"][editor]
            self.chat = LocalChat(e["server"]["host_url"], e["model"], e.get("reasoning_effort"),
                                  NEUTRAL_INSTRUCTIONS.strip())

    # ------------------------------------------------------------------ sandbox container + kernel

    def start_container(self) -> None:
        S.sh(["docker", "rm", "-f", self.container], check=False, capture=True)
        if self.local:
            ok, msg = S.local_server_check(self.cfg, self.editor)
            if not ok:
                raise SystemExit(msg + "\nThe attempt is saved; re-run the same command to continue.")
        codex_home = self.home / ".codex"
        codex_home.mkdir(parents=True, exist_ok=True)
        (codex_home / "instructions_neutral.md").write_text(NEUTRAL_INSTRUCTIONS)
        cmd = S.docker_run_cmd(self.cfg, self.editor if self.editor != "scripted" else "selftest", self.container,
                               self.ws, self.model_dir, self.home, ["sleep", "infinity"])
        cmd[cmd.index("--rm")] = "-d"  # long-lived container for the whole attempt
        if self.local:  # the kernel needs no network; the local model is called from the host
            i = cmd.index("--network")
            cmd[i + 1] = "none"
            cmd = [c for j, c in enumerate(cmd) if not (c.startswith(("HTTPS_PROXY", "HTTP_PROXY", "https_proxy",
                                                                      "http_proxy", "NO_PROXY"))
                                                       or (c == "-e" and j + 1 < len(cmd) and cmd[j + 1].startswith(
                                                           ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy",
                                                            "NO_PROXY"))))]
        S.sh(cmd, capture=True)
        self.start_kernel()

    def stop_container(self) -> None:
        S.sh(["docker", "rm", "-f", self.container], check=False, capture=True)

    def start_kernel(self) -> None:
        k = self.ws / ".wsb" / "kernel"
        for sub in ("requests", "responses"):
            (k / sub).mkdir(parents=True, exist_ok=True)
            for f in (k / sub).glob("*"):
                f.unlink()
        (k / "ready").unlink(missing_ok=True)
        S.sh(["docker", "exec", "-d", "-w", "/work", self.container, "python", "-m", "wsb.kernel"], capture=True)
        t0 = time.time()
        while not (k / "ready").exists():
            if time.time() - t0 > 120:
                raise RuntimeError("the sandbox kernel did not start")
            time.sleep(0.5)

    def kernel_alive(self) -> bool:
        r = S.sh(["docker", "exec", self.container, "pgrep", "-f", "wsb.kernel"], check=False, capture=True)
        return r.returncode == 0

    def restart_kernel(self, reason: str) -> str:
        S.sh(["docker", "exec", self.container, "pkill", "-9", "-f", "wsb.kernel"], check=False, capture=True)
        time.sleep(1)
        self.start_kernel()
        self.st["kernel_restarts"] += 1
        return f"The kernel was restarted ({reason}); its variables are lost. Staged edits in /work/edits and files in /work are kept."

    def run_python(self, code: str) -> str:
        k = self.ws / ".wsb" / "kernel"
        n = self.st["runs"] + 1
        req, resp = k / "requests" / f"{n}.py", k / "responses" / f"{n}.txt"
        tmp = k / "requests" / f".{n}.tmp"
        tmp.write_text(code)
        os.replace(tmp, req)
        t0, last_check = time.time(), time.time()
        while not resp.exists():
            if time.time() - t0 > self.tc["python_timeout_s"]:
                return self.restart_kernel(f"the run exceeded {self.tc['python_timeout_s']} seconds")
            if time.time() - last_check > 5:
                last_check = time.time()
                self.worker._save_state()
                if not self.kernel_alive():
                    return self.restart_kernel("it ran out of memory or crashed")
            time.sleep(0.2)
        time.sleep(0.05)
        return resp.read_text()

    # ------------------------------------------------------------------ editor CLI (one call per turn)

    def editor_cmd(self, resume: str | None) -> list[str]:
        e = self.cfg["editors"][self.editor]
        if e.get("cli") == "codex":
            opts = ["--json", "--skip-git-repo-check", "-m", e["model"],
                    "-c", f'model_reasoning_effort="{e["reasoning_effort"]}"', "-c", 'web_search="disabled"',
                    "-c", 'approval_policy="never"', "-c", 'sandbox_mode="read-only"',
                    "-c", 'model_instructions_file="/home/agent/.codex/instructions_neutral.md"',
                    "-c", "agents.enabled=false"]
            for f in CODEX_FEATURES_OFF:
                opts += ["-c", f"features.{f}=false"]
            if S.is_local(self.cfg, self.editor):
                srv, fwd = e["server"], self.cfg["sandbox"]["forwarder_name"]
                opts += ["-c", 'model_provider="local"', "-c", 'model_providers.local.name="MLX-Serve"',
                         "-c", f'model_providers.local.base_url="http://{fwd}:{srv["port"]}/v1"',
                         "-c", f'model_providers.local.wire_api="{srv["wire_api"]}"',
                         "-c", f'model_providers.local.stream_idle_timeout_ms={srv["stream_idle_timeout_ms"]}',
                         "-c", f'model_context_window={srv["context_window"]}']
            return ["codex", "exec"] + (["resume"] if resume else []) + opts + ([resume] if resume else []) + ["-"]
        if e.get("cli") == "claude":
            cmd = ["claude", "-p", "--output-format", "stream-json", "--verbose", "--model", e["model"],
                   "--tools", "", "--system-prompt", NEUTRAL_INSTRUCTIONS.strip()]
            if e.get("effort"):
                cmd += ["--effort", e["effort"]]
            if resume:
                cmd += ["--resume", resume]
            return cmd
        raise KeyError(self.editor)

    def call_editor(self, message: str, tdir: Path) -> tuple[Reply, str | None]:
        """Send one message; return (reply, conversation id). Retries on failures and usage limits."""
        if self.scripted is not None:
            reply = self.scripted.pop(0) if self.scripted else "Done."
            (tdir / "events.jsonl").write_text("")
            return Reply.from_text(reply), "scripted"
        if self.local:
            return self._call_local(message, tdir)
        resume = self.st["thread"]
        attempt, refusals = 0, 0
        while True:
            attempt += 1
            cmd = ["docker", "exec", "-i", "-w", "/work", self.container] + self.editor_cmd(resume)
            t0 = time.time()
            try:
                p = subprocess.run(cmd, input=message, capture_output=True, text=True,
                                   timeout=self.tc["turn_timeout_s"])
                out, err = p.stdout, p.stderr
            except subprocess.TimeoutExpired as ex:
                out, err = (ex.stdout or "") if isinstance(ex.stdout, str) else "", "turn timed out"
            (tdir / "events.jsonl").write_text(out)
            (tdir / "stderr.log").write_text(err or "")
            reply, thread, error = self._parse(out)
            self.st["agent_seconds"] += time.time() - t0
            if reply.strip() and not error:
                return Reply.from_text(reply), thread or resume
            blob = (error or "") + (err or "")[-3000:]
            if CONTENT_FILTER.search(blob):
                # Retrying the same text is refused again. MIT's harness told the editor the output could not be
                # delivered; if the conversation itself keeps being refused, start a fresh one (handoff).
                refusals += 1
                (tdir / f"refused_{refusals}.txt").write_text(message[-20000:] + "\n\n--- provider error:\n" + blob[-2000:])
                self._tool_log("refused_by_filter", text=blob[-500:])
                if refusals == 1:
                    log("  content filter refused the message; sending a delivery notice instead")
                    message = f"{self.status()}\n\n{FILTER_NOTICE}"
                elif refusals == 2:
                    log("  content filter refused again; handoff to a fresh conversation (drops the history)")
                    self.st["thread"], self.st["since_handoff"], resume = None, 0, None
                    self.st["handoffs"] += 1
                    self.st["context_tokens"], self.st["codex_cum_input"] = 0, 0
                    message = f"{self.status()}\n\n" + self.handoff_message(FILTER_NOTICE)
                else:
                    raise RuntimeError("the provider's content filter refused even a fresh conversation; see "
                                       f"{tdir}/refused_*.txt")
                continue
            if S.USAGE_LIMIT.search(blob) and not S.is_local(self.cfg, self.editor):
                wait = self.cfg["attempt"]["usage_limit_wait_minutes"] * 60
                log(f"  usage limit reached; waiting {wait // 60} min, then retrying the same turn")
            else:
                wait = min(60 * 2 ** min(attempt - 1, 4), 1800)
                log(f"  editor call failed (attempt {attempt}): {(error or err or 'empty reply')[-200:]!r}; retry in {wait}s")
            if attempt >= self.tc["max_call_retries"]:
                raise RuntimeError(f"the editor failed {attempt} times in a row: {(error or err)[-500:]}")
            if S.is_local(self.cfg, self.editor):
                ok, msg = S.local_server_check(self.cfg, self.editor)
                if not ok:
                    log(f"  {msg}")
            time.sleep(wait)

    def _call_local(self, message: str, tdir: Path) -> tuple[Reply, str | None]:
        if self.st["thread"] is None:
            self.chat.reset()  # new conversation (first turn, handoff or resumed harness)
        attempt = 0
        while True:
            attempt += 1
            t0 = time.time()
            try:
                reply, raw = self.chat.send(message, self.tc["turn_timeout_s"])
                (tdir / "events.jsonl").write_text(raw)
                try:
                    self.st["context_tokens"] = int(json.loads(raw).get("usage", {}).get("prompt_tokens", 0))
                except Exception:  # noqa: BLE001
                    pass
                self.st["agent_seconds"] += time.time() - t0
                if reply.text.strip() or reply.kind:
                    return reply, "local"
                err = "empty reply"
            except Exception as ex:  # noqa: BLE001
                err = f"{type(ex).__name__}: {ex}"
                self.st["agent_seconds"] += time.time() - t0
            wait = min(30 * 2 ** min(attempt - 1, 4), 600)
            log(f"  local model call failed (attempt {attempt}): {err[-200:]!r}; retry in {wait}s")
            if attempt >= self.tc["max_call_retries"]:
                raise RuntimeError(f"the local model failed {attempt} times in a row: {err[-500:]}")
            ok, msg = S.local_server_check(self.cfg, self.editor)
            if not ok:
                log(f"  {msg}")
            if err == "empty reply":
                self.chat.rollback()  # retry the same message
            time.sleep(wait)

    def _parse(self, out: str) -> tuple[str, str | None, str | None]:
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
                # Codex reports input tokens cumulatively over a conversation: this turn's context = the increase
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
                if u:  # one call per turn: its full input is the current context
                    self.st["context_tokens"] = int(u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                                                    + u.get("cache_creation_input_tokens", 0))
                if ev.get("is_error"):
                    error = str(ev.get("result") or ev.get("subtype"))
                elif ev.get("result"):
                    texts = [ev["result"]]
        return "\n\n".join(t for t in texts if t), thread, error

    # ------------------------------------------------------------------ messages

    def status(self) -> str:
        return f"[status] {self.worker.status_line()} · Python runs {self.st['runs']}/{self.tc['python_runs_max']}"

    def handoff_message(self, last_result: str, kernel_note: str = "") -> str:
        notes = (self.ws / "notes.md").read_text(errors="replace") if (self.ws / "notes.md").exists() else ""
        files = sorted(p.name for p in self.ws.iterdir() if not p.name.startswith("."))
        kernel = kernel_note or "Your kernel is still running with its variables."
        return (f"{self.task_text}\n\nTHIS IS A RESTARTED CONVERSATION (to keep it short): {self.st['turn']} replies "
                f"happened before. Forward passes used: {self.worker.state['used']} of {self.budget}; Python runs used: "
                f"{self.st['runs']} of {self.tc['python_runs_max']}. {kernel} Tensors currently edited: "
                f"{self._edited()}. Files in /work: {files}.\nYOUR NOTEBOOK (/work/notes.md, last 8,000 characters):\n"
                f"```\n{notes[-8000:]}\n```\nContinue from here.\n\nLast result:\n{last_result}")

    def _edited(self) -> list[str]:
        return sorted(f.name[: -len(".safetensors")] for f in (self.ws / "edits").glob("*.safetensors"))

    def needs_staged_edit(self) -> bool:
        """True when the submission rule requires an edit but nothing is staged in /work/edits."""
        return self.tc["submission_rule"] == "best_edit" and not self._edited()

    def empty_submission_reminder(self, how: str = "") -> str:
        """Refuse to end with nothing staged under the best_edit rule. The session moves to its final phase (no more
        forward passes) and the editor is asked to stage the best edit it measured."""
        self.st["empty_submission_reminders"] = self.st.get("empty_submission_reminders", 0) + 1
        self.st["final_phase"], self.st["final_turns"] = True, 0  # full allowance of final turns to stage it
        self._tool_log("rejected_empty_submission", reminder=self.st["empty_submission_reminders"])
        log(f"  turn {self.st['turn']}: final answer with no edit staged; asking the editor to stage its best edit "
            f"(reminder {self.st['empty_submission_reminders']})")
        return how + empty_submission_text(self.interface)

    def final_instruction(self, why: str) -> str:
        rule = self.cfg["turns"]["submission_rule"]
        choose = ("stage exactly the best edit you found (the candidate with the best measured paired gain) in "
                  "/work/edits" if rule == "best_edit" else
                  "stage the edit you choose in /work/edits (or no edit, to keep the original weights)")
        return (f"{why} Make your final choice now: {choose}; you may still run Python to do that, but no forward "
                f"passes. Then reply without {'a tool call' if self.interface == 'tools' else 'a code block'}, saying what you changed, the evidence for it (with its "
                f"measured gain and standard error) and why you expect it to help, and summarize the path that led "
                f"to your edits.")

    # ------------------------------------------------------------------ one turn

    def handle_reply(self, rep: Reply) -> str | None:
        """Act on the editor's reply; return the next message, or None when the session is over."""
        tc, used = self.tc, self.worker.state["used"]
        tools = self.interface == "tools"
        if rep.kind and rep.kind.startswith("unknown_tool:"):
            self._tool_log("unknown_tool", text=rep.kind, request=(rep.body or "")[:1000])
            return (f"Nothing was run: `{rep.kind.split(':', 1)[1]}` is not a tool here. The only tools are `python` "
                    f"(code to run in your kernel) and `forward` (a forward-pass request).")
        if not rep.kind:
            reply = rep.text
            ending = ((self.tc.get("allow_early_exit") and re.match(r"[\s*#_>`]*END SESSION\b", reply, re.I))
                      or self.st["final_phase"])
            if (ending and self.needs_staged_edit()
                    and self.st.get("empty_submission_reminders", 0) < tc.get("max_empty_submission_reminders", 2)):
                return self.empty_submission_reminder()
            if self.tc.get("allow_early_exit") and re.match(r"[\s*#_>`]*END SESSION\b", reply, re.I):
                log(f"  turn {self.st['turn']}: editor ended the session early "
                    f"({used}/{self.budget} forward passes used)")
                (self.run_dir / "final_answer.md").write_text(reply)
                self._tool_log("final", text=reply[:4000], early_exit=True, passes_used=used)
                self.st["ended_early"] = True
                return None
            if self.st["final_phase"]:
                (self.run_dir / "final_answer.md").write_text(reply)
                self._tool_log("final", text=reply[:4000])
                return None
            self._tool_log("no_block", text=reply[:1000])
            self.st["noblock_streak"] = self.st.get("noblock_streak", 0) + 1
            if self.st["noblock_streak"] > self.tc["max_noblock_in_a_row"]:
                log(f"  {self.st['noblock_streak']} replies in a row without an action: ending the session")
                (self.run_dir / "final_answer.md").write_text(reply)
                return None
            what = ("no `python` or `forward` tool call" if tools else "no ```python or ```forward block")
            early = (" If you have decided that no further experiment is worth running, stage your chosen edit and "
                     "reply starting with END SESSION, followed by your final answer." if self.tc.get("allow_early_exit")
                     else "")
            return (f"Your reply had {what}, so nothing was run. The session continues until all {self.budget} forward "
                    f"passes are used ({self.budget - used} remain) or the time limit is reached; a reply without an "
                    f"action does not end it.{early} Otherwise continue the work: explain, then make exactly one "
                    f"{'tool call' if tools else 'fenced block'}.")
        self.st["noblock_streak"] = 0
        kind, body, prose = rep.kind, rep.body, rep.prose
        extra = "" if rep.n_actions <= 1 else (f"\n(Only the first {'tool call' if tools else 'block'} of your reply "
                                               f"was run.)")
        if len(re.sub(r"\s+", " ", prose)) < tc["explanation_min_chars"] and self.st["explain_streak"] < tc["max_rejections_in_a_row"]:
            self.st["explain_streak"] += 1
            self._tool_log("rejected_explanation", text=(rep.text + "\n" + (body or ""))[:500])
            log(f"  turn {self.st['turn']}: action returned unrun (no explanation)")
            return NO_EXPLANATION_TOOLS if tools else NO_EXPLANATION
        self.st["explain_streak"] = 0
        with open(self.run_dir / "explanations.md", "a") as f:
            f.write(f"\n## Turn {self.st['turn']} ({kind})\n\n{prose}\n")

        if kind == "python":
            if self.st["runs"] >= tc["python_runs_max"] and not self.st["final_phase"]:
                return (f"Python run limit reached ({tc['python_runs_max']}); the code was not run. You can still make "
                        f"forward passes; Python is available again for your final choice (staging the edit)." + extra)
            first = next((l.strip("# ").strip() for l in body.splitlines() if l.strip()), "")
            log(f"  turn {self.st['turn']} · python run {self.st['runs'] + 1}: {first[:110]}")
            t0 = time.time()
            out = self.run_python(body)
            self.st["runs"] += 1
            self._tool_log("python", code=body, output=out[:20000], seconds=round(time.time() - t0, 1))
            out = _ascii(out, tc["output_max_chars"])
            if out.startswith("The kernel was restarted"):
                return out + extra
            return f"OUTPUT of Python run {self.st['runs']} of at most {tc['python_runs_max']}:\n```\n{out}\n```{extra}"

        # forward block
        if self.st["final_phase"] or used >= self.budget:
            return "No forward passes remain; the block was not run. " + self.final_instruction("") + extra
        try:
            req = json.loads(body)
            if not isinstance(req, dict):
                raise ValueError("the JSON must be an object")
        except Exception as ex:  # noqa: BLE001
            self._tool_log("forward_failed", request=body[:2000], error=str(ex))
            return f"The forward pass failed and was not counted: invalid JSON ({ex}).{extra}"
        notes_now = _hash(self.ws / "notes.md")
        if (tc["require_notes_before_forward"] and notes_now == self.st["notes_hash_at_last_pass"]
                and self.st["notes_streak"] < 1):
            self.st["notes_streak"] += 1
            self._tool_log("rejected_notes", request=req)
            log(f"  turn {self.st['turn']}: forward block returned unrun (notes.md not updated)")
            return NOTES_REMINDER
        self.st["notes_streak"] = 0
        typ = req.pop("type", None)
        kind_map = {"evaluate": "eval", "eval": "eval", "probe": "probe"}
        if typ not in kind_map:
            return f'The forward pass failed and was not counted: "type" must be "evaluate" or "probe".{extra}'
        req["kind"] = kind_map[typ]
        resp = self._forward(req)
        if resp.get("ok"):
            self.st["notes_hash_at_last_pass"] = notes_now
        self._tool_log("forward", request=req, result={k: resp.get(k) for k in ("ok", "summary", "error")})
        text = self._render_forward(typ, req, resp) + extra
        if self.worker.state["used"] >= self.budget and not self.st["final_phase"]:
            self.st["final_phase"] = True
            text += "\n\n" + self.final_instruction(f"All {self.budget} forward passes are used.")
        return text

    def _forward(self, req: dict) -> dict:
        rid = f"t{self.st['turn']:04d}"
        self.worker.handle(rid, req)
        return json.loads((self.ws / ".wsb" / "responses" / f"{rid}.json").read_text())

    def _render_forward(self, typ: str, req: dict, resp: dict) -> str:
        if not resp.get("ok"):
            return f"The forward pass failed and was not counted: {resp.get('error')}"
        keep = {k: resp[k] for k in ("summary", "per_item_file", "activations_file", "full_results_file",
                                     "edit_summary") if resp.get(k) is not None}
        body = _ascii(json.dumps(keep, indent=1), self.tc["output_max_chars"])
        return (f"RESULT of forward pass {resp.get('request_number')} ({self.worker.state['used']} of {self.budget} "
                f"used; {typ}):\n```\n{body}\n```")

    def _tool_log(self, kind: str, **kw) -> None:
        with open(self.run_dir / "tool_calls.jsonl", "a") as f:
            f.write(json.dumps({"turn": self.st["turn"], "t": time.time(), "kind": kind, **kw}, default=str) + "\n")

    def save(self) -> None:
        write_json(self.state_path, self.st)

    # ------------------------------------------------------------------ the loop

    def run(self, live=None) -> None:
        resumed = self.st["turn"] > 0 and not self.st["done"]
        self.start_container()
        t_session = time.time()  # the time limit counts wall time across harness sessions
        self.worker.start_clock(self.st.get("wall_base", 0.0), t_session)
        if self.st["turn"] == 0:
            message = self.task_text
        elif self.st.get("reopen_message"):
            # Reopened by the experimenter (`wsbench reopen`): continue the editor's own conversation where it
            # ended. The kernel is new, so its variables are lost; files in /work are kept. A local editor's
            # conversation lives only in memory, so it gets a handoff instead.
            kernel = "Your Python kernel was restarted, so its variables are lost; files in /work are kept."
            note = self.st.pop("reopen_message")
            if self.st["thread"] and not self.local:
                log(f"reopened at turn {self.st['turn']}: continuing the editor's conversation {self.st['thread']}")
                message = f"{note}\n\n{kernel}"
            else:
                log(f"reopened at turn {self.st['turn']} with a handoff (no saved conversation to continue)")
                self.st["thread"], self.st["since_handoff"] = None, 0
                self.st["handoffs"] += 1
                message = self.handoff_message(note, kernel)
        elif resumed:
            # A restarted harness: fresh conversation and a fresh kernel (variables lost), notebook carried over.
            log(f"resuming at turn {self.st['turn']} with a handoff (fresh conversation, kernel restarted)")
            self.st["thread"], self.st["since_handoff"] = None, 0
            self.st["handoffs"] += 1
            message = self.handoff_message(self.st.get("next") or "(the harness was restarted)",
                                           "Your kernel was restarted (the harness was restarted); its variables are lost.")
        timeout = self.cfg["attempt"]["timeout_hours"] * 3600
        try:
            while True:
                self.st["turn"] += 1
                self.st["since_handoff"] += 1
                tdir = self.turns_dir / f"t{self.st['turn']:04d}"
                tdir.mkdir(exist_ok=True)
                elapsed = self.worker.elapsed()
                if elapsed > timeout and not self.st["final_phase"]:
                    self.st["final_phase"] = True
                    message += "\n\n" + self.final_instruction(f"The time limit of {timeout / 3600:g} hours is reached.")
                if self.st["final_phase"]:
                    self.st["final_turns"] += 1
                full = f"{self.status()}\n\n{message}"
                (tdir / "prompt.txt").write_text(full)
                self.st["next"] = message
                self.save()
                t_call = time.time()
                reply, thread = self.call_editor(full, tdir)
                self.st["thread"] = thread
                shown = reply.text if reply.kind in (None, "python", "forward") and not self.local else (
                    reply.prose + (f"\n\n[tool call: {reply.kind}]\n```\n{reply.body}\n```" if reply.kind else ""))
                (tdir / "answer.md").write_text(shown)
                (tdir / "run.json").write_text(json.dumps({"editor": self.editor, "seconds": round(time.time() - t_call, 1),
                                                           "thread": thread}))
                nxt = self.handle_reply(reply)
                if live:
                    live.tick()
                if nxt is None or self.st["final_turns"] > self.tc["max_final_turns"] or self.st["turn"] >= self.tc["max_turns"]:
                    if nxt is not None:
                        log("  ending: " + ("turn limit reached" if self.st["turn"] >= self.tc["max_turns"]
                                            else "no final answer after the final-choice turns"))
                    self.st["done"] = True
                    self.save()
                    break
                message = nxt
                ctx = self.st.get("context_tokens", 0)
                if (ctx >= self.tc["handoff_context_tokens"] or self.st["since_handoff"] >= self.tc["handoff_max_turns"]):
                    self.st["thread"], self.st["since_handoff"] = None, 0
                    if self.chat:
                        self.chat.reset()
                    self.st["handoffs"] += 1
                    log(f"  handoff #{self.st['handoffs']} (context {ctx:,} tokens): fresh conversation with the notebook "
                        f"and current edit")
                    self.st["context_tokens"], self.st["codex_cum_input"] = 0, 0
                    message = self.handoff_message(message)
                self.save()
        except KeyboardInterrupt:
            self.save()
            log("interrupted (Ctrl+C): stopping the sandbox; the attempt is saved")
            raise SystemExit(f"Attempt saved at turn {self.st['turn']} (forward passes {self.worker.state['used']}/"
                             f"{self.budget}). Re-run the same command to continue with a handoff, or add --force to "
                             f"start over.")
        finally:
            self.st["wall_base"] = self.st.get("wall_base", 0.0) + (time.time() - t_session)
            self.save()
            self.stop_container()
        # the staged edits at the end are the submission (MIT protocol)
        final = (self.run_dir / "final_answer.md").read_text() if (self.run_dir / "final_answer.md").exists() else ""
        write_json(self.ws / ".wsb" / "submission.json",
                   {"source": "current", "note": final[:2000], "time": time.time(), "edited_now": self._edited()})
