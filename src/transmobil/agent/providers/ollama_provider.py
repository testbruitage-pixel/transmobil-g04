"""Fournisseur local : modèle Qwen ou Llama servi par Ollama (API native ``/api/chat``).

Les petits modèles locaux renvoient parfois l'appel d'outil sous forme de JSON dans le texte
au lieu du champ ``tool_calls`` : on le récupère (et on le compte comme appel d'outil) pour
ne pas pénaliser l'agent sur une simple question de format.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any

import httpx

from transmobil.agent.providers.base import LLMProvider, LLMResult, ProviderError, ToolCall

DEFAULT_MODEL = "qwen2.5:3b"
JSON_CALL_RE = re.compile(
    r"\{\s*\"name\"\s*:\s*\"(\w+)\"\s*,\s*\"(?:arguments|parameters)\"\s*:\s*(\{.*?\})\s*\}", re.S
)


class OllamaProvider(LLMProvider):
    name = "ollama"
    supports_parallel_tools = True

    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 240.0) -> None:
        self.model = model or os.environ.get("TRANSMOBIL_OLLAMA_MODEL", DEFAULT_MODEL)
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.client = httpx.Client(timeout=timeout)

    def _messages(self, system: list[str], messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(system)}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("content", "")}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [
                        {"function": {"name": c.name, "arguments": c.arguments or {}}} for c in m["tool_calls"]
                    ]
                out.append(msg)
            elif m["role"] == "tool":
                out.extend({"role": "tool", "content": r["content"], "tool_name": r["name"]} for r in m["results"])
        return out

    def complete(self, system: list[str], messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResult:
        payload = {
            "model": self.model,
            "messages": self._messages(system, messages),
            "tools": [{"type": "function", "function": t} for t in tools],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 8192},
        }
        try:
            resp = self.client.post(f"{self.host}/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama indisponible sur {self.host} ({type(exc).__name__})") from exc
        data = resp.json()
        msg = data.get("message", {})
        text = (msg.get("content") or "").strip()
        calls: list[ToolCall] = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None
            calls.append(ToolCall(f"call_{uuid.uuid4().hex[:8]}", fn.get("name", ""), args))
        if not calls and text:
            for name, raw in JSON_CALL_RE.findall(text):
                try:
                    calls.append(ToolCall(f"call_{uuid.uuid4().hex[:8]}", name, json.loads(raw)))
                except json.JSONDecodeError:
                    continue
            if calls:
                text = ""
        usage = {"input_tokens": int(data.get("prompt_eval_count", 0)), "output_tokens": int(data.get("eval_count", 0))}
        return LLMResult(text, calls, usage, "tool_use" if calls else "end_turn", msg)
