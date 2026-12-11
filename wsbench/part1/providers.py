"""Host-side HTTP API chat adapters for Part 1 evaluators (Gemini Neon, Grok 4.7, OpenAI API).

Because these adapters run on the host while the Docker sandbox executes Python with `--network none`,
API keys stay strictly on the host and the sandbox container is completely air-gapped.
Zero external HTTP dependencies (uses Python stdlib `urllib.request`).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass


class ProviderError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False, rate_limited: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.rate_limited = rate_limited


@dataclass
class ChatTurnResult:
    text: str
    raw: str
    thoughts: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0


def _http_post_json(url: str, headers: dict[str, str], body: dict, timeout: float) -> tuple[int, str]:
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as ex:
        err_body = ex.read().decode("utf-8", errors="replace") if ex.fp else str(ex)
        return int(ex.code), err_body
    except (urllib.error.URLError, TimeoutError, OSError) as ex:
        raise ProviderError(f"Network error calling API: {type(ex).__name__}: {ex}", retryable=True) from ex


class GeminiChat:
    """Native Google Gemini REST API multi-turn chat adapter (e.g., `gemini-4-neon`)."""

    BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        model: str,
        api_key: str,
        system: str,
        *,
        thinking_level: str | None = None,
        thinking_budget: int | None = None,
        base_url: str | None = None,
    ):
        self.model = model
        self.api_key = api_key
        self.system = system
        self.thinking_level = thinking_level
        self.thinking_budget = thinking_budget
        self.base_url = (base_url or self.BASE).rstrip("/")
        self._drop_thinking = False
        self.reset()

    def reset(self) -> None:
        self.contents: list[dict] = []
        self._snapshot = 0

    def rollback(self) -> None:
        del self.contents[self._snapshot :]

    def _build_body(self) -> dict:
        body: dict = {
            "systemInstruction": {"parts": [{"text": self.system}]},
            "contents": self.contents,
        }
        if not self._drop_thinking and (self.thinking_level or self.thinking_budget is not None):
            tc: dict = {"includeThoughts": True}
            if self.thinking_level:
                tc["thinkingLevel"] = str(self.thinking_level).upper()
            if self.thinking_budget is not None:
                tc["thinkingBudget"] = int(self.thinking_budget)
            body["generationConfig"] = {"thinkingConfig": tc}
        return body

    def send(self, text: str, timeout: float = 1800.0) -> ChatTurnResult:
        self._snapshot = len(self.contents)
        self.contents.append({"role": "user", "parts": [{"text": text}]})
        url = f"{self.base_url}/{self.model}:generateContent"
        headers = {"x-goog-api-key": self.api_key}

        status, raw = _http_post_json(url, headers, self._build_body(), timeout)
        if status == 400 and not self._drop_thinking and ("thinking" in raw.lower() or "thinkingLevel" in raw):
            # Graceful fallback if a specific model endpoint does not support thinkingLevel/thinkingConfig.
            self._drop_thinking = True
            status, raw = _http_post_json(url, headers, self._build_body(), timeout)

        if status != 200:
            self.rollback()
            raise ProviderError(
                f"Gemini API HTTP {status}: {raw[:800]}",
                status_code=status,
                retryable=status in (408, 429, 500, 502, 503, 504),
                rate_limited=(status == 429),
            )

        data = json.loads(raw)
        cands = data.get("candidates") or []
        if not cands:
            self.rollback()
            raise ProviderError(f"Gemini API returned no candidates: {raw[:600]}", status_code=200, retryable=True)
        content = cands[0].get("content") or {}
        parts = content.get("parts") or []
        visible, thoughts = [], []
        for pt in parts:
            t = pt.get("text", "")
            if not t:
                continue
            if pt.get("thought"):
                thoughts.append(t)
            else:
                visible.append(t)
        reply_text = "\n".join(visible).strip()
        # Preserve exact model parts (including thought signatures if present) for multi-turn fidelity.
        self.contents.append({"role": "model", "parts": parts})
        usage = data.get("usageMetadata") or {}
        return ChatTurnResult(
            text=reply_text,
            raw=raw,
            thoughts="\n".join(thoughts).strip(),
            prompt_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=int(usage.get("candidatesTokenCount", 0)),
            thoughts_tokens=int(usage.get("thoughtsTokenCount", 0)),
        )


class OpenAICompatChat:
    """OpenAI-compatible `/chat/completions` multi-turn adapter (for Grok 4.7 via xAI API, or OpenAI API)."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        system: str,
        *,
        reasoning_effort: str | None = None,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.system = system
        self.reasoning_effort = reasoning_effort
        self._drop_effort = False
        self.reset()

    def reset(self) -> None:
        self.messages: list[dict] = [{"role": "system", "content": self.system}]
        self._snapshot = 1

    def rollback(self) -> None:
        del self.messages[self._snapshot :]

    def _build_body(self) -> dict:
        body: dict = {"model": self.model, "messages": self.messages, "stream": False}
        if self.reasoning_effort and not self._drop_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def send(self, text: str, timeout: float = 1800.0) -> ChatTurnResult:
        self._snapshot = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}

        status, raw = _http_post_json(url, headers, self._build_body(), timeout)
        if status == 400 and self.reasoning_effort and not self._drop_effort and "reasoning" in raw.lower():
            self._drop_effort = True
            status, raw = _http_post_json(url, headers, self._build_body(), timeout)

        if status != 200:
            self.rollback()
            raise ProviderError(
                f"API HTTP {status} ({self.base_url}): {raw[:800]}",
                status_code=status,
                retryable=status in (408, 429, 500, 502, 503, 504),
                rate_limited=(status == 429),
            )

        data = json.loads(raw)
        choices = data.get("choices") or []
        if not choices:
            self.rollback()
            raise ProviderError(f"API returned no choices: {raw[:600]}", status_code=200, retryable=True)
        msg = choices[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        thoughts = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        self.messages.append({"role": "assistant", "content": content})
        usage = data.get("usage") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        return ChatTurnResult(
            text=content,
            raw=raw,
            thoughts=thoughts,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            thoughts_tokens=int(comp_details.get("reasoning_tokens", 0)),
        )


def make_api_chat(ecfg: dict, system: str) -> GeminiChat | OpenAICompatChat:
    """Instantiate the configured host-side API chat client using its env key."""
    env_key = ecfg["env_key"]
    api_key = os.environ.get(env_key, "").strip()
    if not api_key:
        raise RuntimeError(f"{env_key} is not set — add `{env_key}=...` to your git-ignored `.env` file")
    backend = ecfg["backend"]
    if backend == "gemini_api":
        return GeminiChat(
            model=ecfg["model"],
            api_key=api_key,
            system=system,
            thinking_level=ecfg.get("thinking_level"),
            thinking_budget=ecfg.get("thinking_budget"),
            base_url=ecfg.get("base_url"),
        )
    if backend == "openai_compat_api":
        return OpenAICompatChat(
            model=ecfg["model"],
            api_key=api_key,
            base_url=ecfg["base_url"],
            system=system,
            reasoning_effort=ecfg.get("reasoning_effort"),
        )
    raise ValueError(f"Unsupported API backend: {backend!r}")
