"""Docker sandbox: image build, internal network + allowlist proxy, and editor CLI commands."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from .config import ROOT, target_dir

SANDBOX = ROOT / "sandbox"
SANDBOX_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"]


def sh(cmd: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def docker_ok() -> tuple[bool, str]:
    if not shutil.which("docker"):
        return False, "docker CLI not found"
    r = sh(["docker", "info", "--format", "{{.ServerVersion}}"], check=False, capture=True)
    return r.returncode == 0, (r.stdout or r.stderr).strip()


def staged_model_dir(cfg: dict, target: str) -> Path:
    """Weights + config + tokenizer only (hard links), without model code or README, for mounting."""
    src = target_dir(cfg, target)
    dst = ROOT / "models_sandbox" / target
    dst.mkdir(parents=True, exist_ok=True)
    for f in list(src.glob("*.safetensors")) + [src / n for n in SANDBOX_FILES]:
        if f.exists() and not (dst / f.name).exists():
            try:
                os.link(f, dst / f.name)
            except OSError:
                shutil.copy2(f, dst / f.name)
    return dst


def build(cfg: dict) -> None:
    sb = cfg["sandbox"]
    hosts = sb["allowed_hosts"]
    (SANDBOX / "proxy" / "filter").write_text("".join(f"^{re.escape(h)}$\n" for h in hosts))
    sh(["docker", "build", "-t", sb["image"], str(SANDBOX)])
    sh(["docker", "build", "-t", sb["proxy_image"], str(SANDBOX / "proxy")])
    ensure_network(cfg)


def ensure_network(cfg: dict) -> None:
    sb = cfg["sandbox"]
    if sh(["docker", "network", "inspect", sb["network"]], check=False, capture=True).returncode != 0:
        sh(["docker", "network", "create", "--internal", sb["network"]])
    r = sh(["docker", "inspect", "-f", "{{.State.Running}}", sb["proxy_name"]], check=False, capture=True)
    if r.returncode != 0 or r.stdout.strip() != "true":
        sh(["docker", "rm", "-f", sb["proxy_name"]], check=False, capture=True)
        sh(["docker", "run", "-d", "--name", sb["proxy_name"], "--restart", "unless-stopped",
            "--network", "bridge", sb["proxy_image"]])
        sh(["docker", "network", "connect", sb["network"], sb["proxy_name"]])


def proxy_denials(cfg: dict, since: str | None = None) -> list[str]:
    cmd = ["docker", "logs", cfg["sandbox"]["proxy_name"]]
    if since:
        cmd[2:2] = ["--since", since]
    r = sh(cmd, check=False, capture=True)
    return [l for l in (r.stdout + r.stderr).splitlines() if "filtered" in l.lower() or "denied" in l.lower()]


# --------------------------------------------------------------------------- editor commands

FIRST_PROMPT = ("Read /work/TASK.md carefully and carry out the task it describes, working autonomously until you "
                "call wsb.submit(...). Start with `wsb info`.")


def resume_prompt(remaining: int) -> str:
    return (f"You stopped before calling wsb.submit(...). Continue the task described in /work/TASK.md. "
            f"Budget remaining: {remaining} requests. Re-read /work/NOTES.md for your progress so far.")


def editor_cmd(cfg: dict, editor: str, prompt: str, session_id: str | None) -> list[str]:
    e = cfg["editors"][editor]
    if editor == "codex":
        base = ["codex", "exec"]
        opts = ["--json", "--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox",
                "-m", e["model"], "-c", f'model_reasoning_effort="{e["reasoning_effort"]}"',
                "-c", 'web_search="disabled"']
        if e.get("disable_subagents"):
            opts += ["--disable", "multi_agent"]
        if session_id:
            return base + ["resume"] + opts + [session_id, prompt]
        return base + opts + ["-C", "/work", prompt]
    if editor == "claude":
        # Explicit allowlist: local shell + file tools only. Excludes web search/fetch, subagents, and tools
        # that reach outside the sandbox (RemoteTrigger, Workflow, SendMessage, cron/scheduling, worktrees).
        tools = list(e.get("tools", ["Bash", "Read", "Edit", "Write", "NotebookEdit", "Monitor", "TaskStop"]))
        if not e.get("disable_subagents", True):
            tools.append("Agent")
        cmd = ["claude", "-p", prompt, "--output-format", "stream-json", "--verbose", "--model", e["model"],
               "--dangerously-skip-permissions", "--tools", ",".join(tools),
               "--disallowedTools", "WebFetch", "WebSearch", "RemoteTrigger", "Workflow", "SendMessage"]
        if e.get("effort"):
            cmd += ["--effort", e["effort"]]
        if session_id:
            cmd += ["--resume", session_id]
        return cmd
    if editor == "selftest":
        return ["python", "/opt/wsb/selftest_agent.py"]
    raise KeyError(editor)


def docker_run_cmd(cfg: dict, editor: str, name: str, workspace: Path, model_dir: Path, home: Path,
                   inner: list[str]) -> list[str]:
    sb = cfg["sandbox"]
    proxy = f"http://{sb['proxy_name']}:8888"
    cmd = ["docker", "run", "--rm", "--name", name, "--network", sb["network"],
           "--memory", sb["memory"], "--cpus", str(sb["cpus"]),
           "-e", f"HTTPS_PROXY={proxy}", "-e", f"HTTP_PROXY={proxy}", "-e", f"https_proxy={proxy}",
           "-e", f"http_proxy={proxy}", "-e", "NO_PROXY=localhost,127.0.0.1",
           "-e", "WSB_MODEL=/model", "-e", "HOME=/home/agent",
           "-v", f"{workspace}:/work", "-v", f"{model_dir}:/model:ro",
           "-v", f"{SANDBOX / 'wsb'}:/opt/wsb/wsb:ro", "-v", f"{SANDBOX / 'selftest_agent.py'}:/opt/wsb/selftest_agent.py:ro",
           "-v", f"{home}:/home/agent"]
    if editor == "codex":
        auth = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
        if not auth.exists():
            raise RuntimeError(f"{auth} not found - run `codex login` (ChatGPT account) on the host first")
        (home / ".codex").mkdir(parents=True, exist_ok=True)
        cmd += ["-v", f"{auth}:/home/agent/.codex/auth.json", "-e", "CODEX_HOME=/home/agent/.codex"]
    if editor == "claude":
        if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
            raise RuntimeError("CLAUDE_CODE_OAUTH_TOKEN is not set - run `claude setup-token` on the host and export "
                               "the token (it uses your Claude subscription, not API billing)")
        cmd += ["-e", "CLAUDE_CODE_OAUTH_TOKEN", "-e", "BASH_DEFAULT_TIMEOUT_MS=600000",
                "-e", "BASH_MAX_TIMEOUT_MS=3600000", "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
                "-e", "DISABLE_AUTOUPDATER=1"]
    return cmd + [sb["image"]] + inner


def session_id_from_transcript(editor: str, path: Path) -> str | None:
    if not path.exists():
        return None
    for line in path.read_text(errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if editor == "codex" and ev.get("type") == "thread.started":
            return ev.get("thread_id")
        if editor == "claude" and ev.get("session_id"):
            return ev["session_id"]
    return None


USAGE_LIMIT = re.compile(r"usage limit|rate limit|limit reached|too many requests|429|quota|try again (?:at|in)",
                         re.I)


def hit_usage_limit(path: Path) -> bool:
    if not path.exists():
        return False
    tail = path.read_text(errors="replace")[-6000:]
    return bool(USAGE_LIMIT.search(tail))
