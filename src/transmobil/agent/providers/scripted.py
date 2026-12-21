"""Fournisseur scripté, déterministe : rejoue une suite de réponses préparées (tests unitaires)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from transmobil.agent.providers.base import LLMProvider, LLMResult

Step = LLMResult | Callable[[list[dict[str, Any]]], LLMResult]


class ScriptedProvider(LLMProvider):
    name = "scripted"
    model = "script"

    def __init__(self, steps: list[Step]) -> None:
        self.steps = list(steps)
        self.calls: list[list[dict[str, Any]]] = []

    def complete(self, system: list[str], messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResult:
        self.calls.append(list(messages))
        if not self.steps:
            return LLMResult("Fin du script.", [])
        step = self.steps.pop(0)
        return step(messages) if callable(step) else step
