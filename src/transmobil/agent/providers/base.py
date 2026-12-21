"""EF3.4 — Interface commune des fournisseurs LLM.

L'agent manipule une transcription neutre :

* ``{"role": "user", "content": str}``
* ``{"role": "assistant", "content": str, "tool_calls": [ToolCall…], "native": {fournisseur: brut}}``
* ``{"role": "tool", "results": [{"tool_call_id", "name", "content", "is_error"}]}``

Chaque fournisseur traduit cette transcription dans son format. Le message natif de
l'assistant est conservé pour être renvoyé tel quel au même fournisseur (blocs de
raisonnement, blocs de bascule), ce que certains modèles exigent.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | None
    raw_arguments: str | None = None


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCall]
    usage: dict[str, int] = field(default_factory=dict)
    stop_reason: str = "end_turn"
    native: Any = None


class ProviderError(RuntimeError):
    """Le fournisseur est indisponible (clé absente, serveur éteint, quota)."""


class LLMProvider(ABC):
    name: str = "abstract"
    model: str = ""
    supports_parallel_tools: bool = True

    @abstractmethod
    def complete(self, system: list[str], messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResult:
        """Un appel au modèle : renvoie du texte et/ou des appels d'outils."""

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}"
