"""Fournisseur « API » : Claude via le SDK officiel Anthropic.

* outils en mode ``strict`` (arguments conformes au schéma) et appels parallèles natifs ;
* effort de raisonnement réglable (``low`` par défaut pour tenir p95 < 6 s par tour) ;
* bascule automatique côté serveur si le modèle décline une requête (``fallbacks``) ;
* consignes statiques et outils mis en cache (préfixe stable) ;
* les blocs de contenu de l'assistant sont renvoyés inchangés aux tours suivants.
"""

from __future__ import annotations

import os
from typing import Any

import anthropic

from transmobil.agent.providers.base import LLMProvider, LLMResult, ProviderError, ToolCall

DEFAULT_MODEL = "claude-opus-5-5"


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    supports_parallel_tools = True

    def __init__(self, model: str | None = None, effort: str | None = None, max_tokens: int = 8000) -> None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ProviderError("ANTHROPIC_API_KEY absente : renseigner .env (voir .env.example)")
        self.model = model or os.environ.get("TRANSMOBIL_CLAUDE_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.environ.get("TRANSMOBIL_CLAUDE_EFFORT", "low")
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic(max_retries=2, timeout=60.0)

    # -- traduction de la transcription neutre ------------------------------------------------
    def _messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                native = (m.get("native") or {}).get(self.name)
                if native is not None:
                    out.append({"role": "assistant", "content": native})
                    continue
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for call in m.get("tool_calls", []):
                    blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments or {}})
                out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": r["tool_call_id"],
                                "content": r["content"],
                                "is_error": r["is_error"],
                            }
                            for r in m["results"]
                        ],
                    }
                )
        return out

    @staticmethod
    def _tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"], "strict": True}
            for t in tools
        ]
        if out:
            out[-1]["cache_control"] = {"type": "ephemeral"}
        return out

    # -- appel --------------------------------------------------------------------------------
    def complete(self, system: list[str], messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResult:
        system_blocks: list[dict[str, Any]] = [
            {"type": "text", "text": system[0], "cache_control": {"type": "ephemeral"}}
        ]
        system_blocks += [{"type": "text", "text": s} for s in system[1:]]
        try:
            request: dict[str, Any] = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": system_blocks,
                "messages": self._messages(messages),
                "tools": self._tools(tools),
                "output_config": {"effort": self.effort},
                # Bascule serveur si le modèle décline la requête (routage selon la catégorie de refus).
                "betas": ["server-side-fallback-2026-07-01"],
                "fallbacks": "default",
            }
            response = self.client.beta.messages.create(**request)
        except anthropic.AuthenticationError as exc:
            raise ProviderError("clé Anthropic refusée") from exc
        except anthropic.RateLimitError as exc:
            raise ProviderError("quota Anthropic atteint, réessayer plus tard") from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"erreur API Anthropic {exc.status_code}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError("API Anthropic injoignable") from exc

        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "cache_read_input_tokens": getattr(response.usage, "cache_read_input_tokens", 0) or 0,
        }
        if response.stop_reason == "refusal":
            return LLMResult("Je ne peux pas traiter cette demande.", [], usage, "refusal", response.content)
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        calls = [
            ToolCall(b.id, b.name, dict(b.input) if isinstance(b.input, dict) else None)
            for b in response.content
            if b.type == "tool_use"
        ]
        return LLMResult(text, calls, usage, str(response.stop_reason), response.content)
