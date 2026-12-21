"""Fournisseur « API » rapide : Gemini via l'API REST ``generateContent`` de Google.

* outils déclarés en JSON Schema complet (``parametersJsonSchema``) et appels parallèles natifs ;
* raisonnement réglé au minimum (``thinkingLevel=low``) pour tenir la latence par tour ;
* les ``parts`` de l'assistant (dont les signatures de raisonnement exigées par Gemini 3)
  sont renvoyées inchangées aux tours suivants ;
* quota gratuit compté par modèle (quelques dizaines de requêtes par jour) : sur un 429, un
  modèle surchargé (5xx) ou un délai dépassé, on bascule sur le modèle suivant de
  ``TRANSMOBIL_GEMINI_MODELS`` ; le modèle qui a répondu est retenu pour les conversations suivantes ;
* une seule connexion HTTPS par clé, partagée par toutes les conversations (pas de nouvelle
  poignée de main TLS à chaque conversation).
"""

from __future__ import annotations

import json
import os
import uuid
from functools import lru_cache
from typing import Any

import httpx

from transmobil.agent.providers.base import LLMProvider, LLMResult, ProviderError, ToolCall

DEFAULT_MODELS = "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.5-flash,gemini-flash-lite-latest"
API = "https://generativelanguage.googleapis.com/v1beta"
# Signature neutre admise par l'API quand un appel d'outil vient d'un autre modèle (bascule).
SKIP_SIGNATURE = "skip_thought_signature_validator"
# Erreurs pour lesquelles un autre modèle de la chaîne a des chances de répondre.
SWITCHABLE = ("quota", "surchargé", "délai")
# Dernier modèle ayant répondu, par chaîne de modèles (partagé entre conversations).
_last_good: dict[tuple[str, ...], str] = {}


@lru_cache(maxsize=4)
def shared_client(api_key: str, timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout, headers={"x-goog-api-key": api_key})


class GeminiProvider(LLMProvider):
    name = "gemini"
    supports_parallel_tools = True

    def __init__(self, model: str | None = None, timeout: float = 30.0) -> None:
        self.api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY absente : renseigner .env (voir .env.example)")
        chain = model or os.environ.get("TRANSMOBIL_GEMINI_MODELS", DEFAULT_MODELS)
        self.models = [m.strip() for m in chain.split(",") if m.strip()]
        self.model = _last_good.get(tuple(self.models), self.models[0])
        self.thinking = os.environ.get("TRANSMOBIL_GEMINI_THINKING", "low")
        self.client = shared_client(self.api_key, timeout)

    # -- traduction de la transcription neutre ------------------------------------------------
    def _contents(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "parts": [{"text": m["content"]}]})
            elif m["role"] == "assistant":
                native = (m.get("native") or {}).get(self.name)
                if native is not None and native["model"] == self.model:
                    out.append({"role": "model", "parts": native["parts"]})
                    continue
                parts: list[dict[str, Any]] = []
                if m.get("content"):
                    parts.append({"text": m["content"]})
                parts += [
                    {"functionCall": {"name": c.name, "args": c.arguments or {}}, "thoughtSignature": SKIP_SIGNATURE}
                    for c in m.get("tool_calls", [])
                ]
                out.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif m["role"] == "tool":
                out.append(
                    {
                        "role": "user",
                        "parts": [
                            {"functionResponse": {"name": r["name"], "response": self._response(r)}}
                            for r in m["results"]
                        ],
                    }
                )
        return out

    @staticmethod
    def _response(result: dict[str, Any]) -> dict[str, Any]:
        """``response`` doit être un objet JSON : on décode le résultat d'outil s'il l'est déjà."""
        try:
            body = json.loads(result["content"])
        except (TypeError, json.JSONDecodeError):
            body = result["content"]
        key = "error" if result.get("is_error") else "result"
        return body if isinstance(body, dict) and not result.get("is_error") else {key: body}

    # -- appel --------------------------------------------------------------------------------
    def complete(self, system: list[str], messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResult:
        tried: set[str] = set()
        while True:
            tried.add(self.model)
            try:
                result = self._complete(system, messages, tools)
            except ProviderError as exc:
                nxt = next((m for m in self.models if m not in tried), None)
                if not any(k in str(exc) for k in SWITCHABLE) or nxt is None:
                    raise
                self.model = nxt
                continue
            _last_good[tuple(self.models)] = self.model
            return result

    def _complete(self, system: list[str], messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResult:
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": "\n\n".join(system)}]},
            "contents": self._contents(messages),
            "generationConfig": {"temperature": 0},
        }
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": t["name"], "description": t["description"], "parametersJsonSchema": t["parameters"]}
                        for t in tools
                    ]
                }
            ]
        if self.model.startswith("gemini-3"):
            payload["generationConfig"]["thinkingConfig"] = {"thinkingLevel": self.thinking}
        try:
            resp = self.client.post(f"{API}/models/{self.model}:generateContent", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(f"délai dépassé pour {self.model}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"API Gemini injoignable ({type(exc).__name__})") from exc
        if resp.status_code in (401, 403):
            raise ProviderError("clé Gemini refusée")
        if resp.status_code == 429:
            raise ProviderError("quota Gemini atteint, réessayer plus tard")
        if resp.status_code in (500, 502, 503, 504):
            raise ProviderError(f"modèle {self.model} surchargé ({resp.status_code})")
        if not resp.is_success:
            raise ProviderError(f"erreur API Gemini {resp.status_code}")

        data = resp.json()
        meta = data.get("usageMetadata", {})
        usage = {
            "input_tokens": int(meta.get("promptTokenCount", 0)),
            "output_tokens": int(meta.get("candidatesTokenCount", 0)) + int(meta.get("thoughtsTokenCount", 0)),
            "cache_read_input_tokens": int(meta.get("cachedContentTokenCount", 0)),
        }
        candidates = data.get("candidates") or []
        if not candidates:
            return LLMResult("Je ne peux pas traiter cette demande.", [], usage, "refusal", None)
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        calls = [
            ToolCall(
                p["functionCall"].get("id") or f"call_{uuid.uuid4().hex[:8]}",
                p["functionCall"].get("name", ""),
                p["functionCall"].get("args") if isinstance(p["functionCall"].get("args"), dict) else None,
            )
            for p in parts
            if "functionCall" in p
        ]
        return LLMResult(text, calls, usage, "tool_use" if calls else "end_turn", {"model": self.model, "parts": parts})
