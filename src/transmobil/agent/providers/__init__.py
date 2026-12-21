"""Fournisseurs LLM interchangeables (EF3.4)."""

from __future__ import annotations

import os

from transmobil.agent.providers.base import LLMProvider, LLMResult, ProviderError, ToolCall


def make_provider(name: str | None = None, model: str | None = None) -> LLMProvider:
    """Fabrique : ``gemini`` (API, par défaut), ``anthropic`` (API) ou ``ollama`` (modèle local)."""
    name = (name or os.environ.get("TRANSMOBIL_PROVIDER", "gemini")).lower()
    if name == "gemini":
        from transmobil.agent.providers.gemini_provider import GeminiProvider

        return GeminiProvider(model=model)
    if name == "anthropic":
        from transmobil.agent.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(model=model)
    if name == "ollama":
        from transmobil.agent.providers.ollama_provider import OllamaProvider

        return OllamaProvider(model=model)
    raise ProviderError(f"fournisseur inconnu : {name}")


__all__ = ["LLMProvider", "LLMResult", "ProviderError", "ToolCall", "make_provider"]
