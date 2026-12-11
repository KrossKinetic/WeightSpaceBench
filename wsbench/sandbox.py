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


def ensure_docker_on_path() -> None:
    """Make the docker CLI of OrbStack or Docker Desktop (and Homebrew) visible even from non-login shells."""
    extra_bins = ["/Applications/Docker.app/Contents/Resources/bin", str(Path.home() / ".orbstack" / "bin"),
                  "/opt/homebrew/bin", "/usr/local/bin"]
    cur = os.environ.get("PATH", "").split(os.pathsep)
    add = [d for d in extra_bins if d not in cur and Path(d).is_dir()]
    if add:
        os.environ["PATH"] = os.pathsep.join(cur + add)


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
    sh(["docker", "build", "-t", sb["forwarder_image"], str(SANDBOX / "forwarder")])
    ensure_network(cfg)


def is_local(cfg: dict, editor: str) -> bool:
    """Editors whose model is served on this Mac (e.g. Qwen4 via MLX-Serve)."""
    return "server" in cfg["editors"].get(editor, {})


def ensure_local_forwarder(cfg: dict, editor: str) -> None:
    """Internal network + a socat forwarder to the host's model-server port. Started only for local-editor
    runs, so Claude/GPT sandboxes can never reach the local models."""
    sb, srv = cfg["sandbox"], cfg["editors"][editor]["server"]
    if sh(["docker", "network", "inspect", sb["local_network"]], check=False, capture=True).returncode != 0:
        sh(["docker", "network", "create", "--internal", sb["local_network"]])
    sh(["docker", "rm", "-f", sb["forwarder_name"]], check=False, capture=True)
    port = srv["port"]
    sh(["docker", "run", "-d", "--name", sb["forwarder_name"], "--network", "bridge", sb["forwarder_image"],
        f"TCP-LISTEN:{port},fork,reuseaddr", f"TCP:host.docker.internal:{port}"])
    sh(["docker", "network", "connect", sb["local_network"], sb["forwarder_name"]])


def stop_local_forwarder(cfg: dict) -> None:
    sh(["docker", "rm", "-f", cfg["sandbox"]["forwarder_name"]], check=False, capture=True)


def local_server_check(cfg: dict, editor: str) -> tuple[bool, str]:
    """Is the host's model server up and serving the configured model? (Lists models; generates nothing.)"""
    import urllib.request

    e = cfg["editors"][editor]
    url = e["server"]["host_url"].rstrip("/") + "/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            data = json.loads(r.read())
    except Exception as ex:  # noqa: BLE001
        return False, (f"cannot reach {url} ({type(ex).__name__}: {ex}). Start the server in MLX-Serve "
                       f"with {e['model']} selected.")
    ids = [m.get("id") for m in data.get("data", [])]
    if e["model"] not in ids:
        return False, (f"MLX-Serve is up but does not list {e['model']!r}; it serves {ids}. Select the model in "
                       f"MLX-Serve or set editors.{editor}.model to one of these ids.")
    return True, f"MLX-Serve is serving {e['model']}"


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
    if e.get("cli") == "codex":
        base = ["codex", "exec"]
        opts = ["--json", "--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox",
                "-m", e["model"], "-c", f'model_reasoning_effort="{e["reasoning_effort"]}"',
                "-c", 'web_search="disabled"']
        if e.get("disable_subagents"):
            opts += ["--disable", "multi_agent"]
        if is_local(cfg, editor):  # same Codex agent loop, model served by MLX-Serve through the forwarder
            srv, fwd = e["server"], cfg["sandbox"]["forwarder_name"]
            opts += ["-c", 'model_provider="local"',
                     "-c", 'model_providers.local.name="MLX-Serve"',
                     "-c", f'model_providers.local.base_url="http://{fwd}:{srv["port"]}/v1"',
                     "-c", f'model_providers.local.wire_api="{srv["wire_api"]}"',
                     "-c", f'model_providers.local.stream_idle_timeout_ms={srv["stream_idle_timeout_ms"]}',
                     "-c", f'model_context_window={srv["context_window"]}']
        if session_id:
            return base + ["resume"] + opts + [session_id, prompt]
        return base + opts + ["-C", "/work", prompt]
    if e.get("cli") == "claude":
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
    local = is_local(cfg, editor)
    # Cloud editors: internal network + allowlist proxy. Local editors: their own internal network whose only
    # endpoint is the model-server forwarder - no proxy, no internet.
    net = ["--network", sb["local_network"]] if local else [
        "--network", sb["network"],
        "-e", f"HTTPS_PROXY={proxy}", "-e", f"HTTP_PROXY={proxy}", "-e", f"https_proxy={proxy}",
        "-e", f"http_proxy={proxy}", "-e", "NO_PROXY=localhost,127.0.0.1"]
    cmd = ["docker", "run", "--rm", "--name", name, *net,
           "--memory", sb["memory"], "--cpus", str(sb["cpus"]),
           "-e", "WSB_MODEL=/model", "-e", "HOME=/home/agent",
           "-v", f"{workspace}:/work", "-v", f"{model_dir}:/model:ro",
           "-v", f"{SANDBOX / 'wsb'}:/opt/wsb/wsb:ro", "-v", f"{SANDBOX / 'selftest_agent.py'}:/opt/wsb/selftest_agent.py:ro",
           "-v", f"{home}:/home/agent"]
    if local:
        (home / ".codex").mkdir(parents=True, exist_ok=True)
        cmd += ["-e", "CODEX_HOME=/home/agent/.codex"]  # no OpenAI credentials are mounted
    elif editor == "codex":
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
    with open(path, errors="replace") as f:
        head = [line for _, line in zip(range(200), f)]  # the id is in the first events; don't read MBs
    for line in head:
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):  # plain output lines that happen to parse as JSON numbers or strings
            continue
        if ev.get("type") == "thread.started":  # Codex CLI (GPT and local editors)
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
