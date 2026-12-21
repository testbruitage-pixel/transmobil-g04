"""Exécution des 7 outils : validation Pydantic, garde-fous métier, mesure de latence.

Chaque appel renvoie un ``ToolOutcome`` sérialisable : c'est ce que voit le LLM (contenu JSON
ou erreur actionnable) et ce que journalise la trace.

Garde-fou d'ambiguïté (EF3.2) : si ``resolve_stop`` a déclaré une requête ambiguë pendant le
tour courant, tout outil de prédiction appelé dans le même tour avec l'un des candidats est
refusé : l'agent doit d'abord poser la question à l'usager. Le choix ne peut venir que de
l'usager (tour suivant).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from transmobil.agent.backend import PredictionBackend, ToolError
from transmobil.agent.conditions import ConditionsProvider
from transmobil.agent.schemas import TOOL_MODELS
from transmobil.agent.stops import StopResolver

PREDICTIVE_TOOLS = {"predict_trip", "compare_routes", "latest_departure"}
STOP_ID_RE = re.compile(r"\bS\d{3}\b")


@dataclass
class ToolOutcome:
    name: str
    arguments: dict[str, Any]
    ok: bool
    content: dict[str, Any]
    latency_ms: float
    error_kind: str | None = None  # "validation" | "business" | "internal"

    def for_llm(self) -> dict[str, Any]:
        return self.content


@dataclass
class TurnState:
    """État propre à un tour usager (réinitialisé à chaque nouveau message)."""

    ambiguous_ids: set[str] = field(default_factory=set)
    validation_failures: dict[str, int] = field(default_factory=dict)


class ToolExecutor:
    def __init__(
        self,
        backend: PredictionBackend,
        resolver: StopResolver,
        conditions: ConditionsProvider,
        require_resolution: bool = False,
    ) -> None:
        self.backend = backend
        self.resolver = resolver
        self.conditions = conditions
        self.turn = TurnState()
        # Garde-fou anti-identifiant inventé : en conversation, un arrêt n'est utilisable que s'il
        # a été renvoyé par resolve_stop ou écrit par l'usager lui-même.
        self.require_resolution = require_resolution
        self.known_stop_ids: set[str] = set()

    def note_user_message(self, text: str) -> None:
        self.known_stop_ids.update(STOP_ID_RE.findall(text))

    def new_turn(self) -> None:
        self.turn = TurnState()

    def execute(self, name: str, arguments: dict[str, Any] | None) -> ToolOutcome:
        start = time.perf_counter()
        args = arguments or {}
        try:
            if name not in TOOL_MODELS:
                raise ToolError(
                    "UNKNOWN_TOOL", f"Outil inconnu « {name} ». Outils disponibles : {', '.join(TOOL_MODELS)}."
                )
            parsed = TOOL_MODELS[name].model_validate(args)
            content = self._dispatch(name, parsed.model_dump())
            return ToolOutcome(name, args, True, content, (time.perf_counter() - start) * 1000)
        except ValidationError as exc:
            self.turn.validation_failures[name] = self.turn.validation_failures.get(name, 0) + 1
            errors = [
                {"champ": ".".join(str(p) for p in e["loc"]) or "(racine)", "probleme": e["msg"]}
                for e in exc.errors(include_url=False)
            ]
            content = {
                "error": "INVALID_ARGUMENTS",
                "message": "Arguments invalides : corriger puis rappeler l'outil.",
                "details": errors,
                "attempt": self.turn.validation_failures[name],
            }
            return ToolOutcome(name, args, False, content, (time.perf_counter() - start) * 1000, "validation")
        except ToolError as exc:
            return ToolOutcome(name, args, False, exc.as_dict(), (time.perf_counter() - start) * 1000, "business")
        except Exception as exc:
            content = {
                "error": "INTERNAL_ERROR",
                "message": f"L'outil a échoué ({type(exc).__name__}). Ne donner aucun chiffre.",
            }
            return ToolOutcome(name, args, False, content, (time.perf_counter() - start) * 1000, "internal")

    # -- implémentations ------------------------------------------------------------------------
    def _guard_ambiguity(self, *stop_ids: str) -> None:
        clash = [s for s in stop_ids if s in self.turn.ambiguous_ids]
        if clash:
            raise ToolError(
                "AMBIGUOUS_STOP_NOT_CONFIRMED",
                "Cet arrêt provient d'une recherche ambiguë non tranchée par l'usager. "
                "Poser la question à l'usager (lister les candidats) avant de prédire.",
            )

    def _guard_resolution(self, *stop_ids: str) -> None:
        if not self.require_resolution:
            return
        unknown = [s for s in stop_ids if s not in self.known_stop_ids]
        if unknown:
            raise ToolError(
                "UNRESOLVED_STOP_ID",
                f"Identifiant(s) {', '.join(unknown)} jamais obtenu(s) par resolve_stop. Appeler d'abord "
                "resolve_stop avec le nom de lieu donné par l'usager ; ne jamais deviner un identifiant.",
            )

    def _dispatch(self, name: str, a: dict[str, Any]) -> dict[str, Any]:
        if name == "resolve_stop":
            res = self.resolver.resolve(a["query"])
            for c in res["candidates"]:  # type: ignore[attr-defined]
                if res["status"] != "not_found":
                    self.known_stop_ids.add(c["stop_id"])
                    if "second_platform_id" in c:
                        self.known_stop_ids.add(c["second_platform_id"])
            if res["status"] == "ambiguous":
                for c in res["candidates"]:  # type: ignore[attr-defined]
                    self.turn.ambiguous_ids.add(c["stop_id"])
                    if "second_platform_id" in c:
                        self.turn.ambiguous_ids.add(c["second_platform_id"])
            elif res["status"] == "unique":
                # Une désignation sans équivoque lève le doute sur cet arrêt précis.
                for c in res["candidates"]:  # type: ignore[attr-defined]
                    self.turn.ambiguous_ids.discard(c["stop_id"])
            return res
        if name == "get_conditions":
            return self.conditions.get(datetime.fromisoformat(a["datetime"])).as_dict()
        if name in PREDICTIVE_TOOLS:
            self._guard_resolution(a["origin_stop_id"], a["destination_stop_id"])
            self._guard_ambiguity(a["origin_stop_id"], a["destination_stop_id"])
        if name == "predict_trip":
            return self.backend.predict(
                a["origin_stop_id"],
                a["destination_stop_id"],
                datetime.fromisoformat(a["departure_time"]),
                float(a["confidence"]),
            )
        if name == "compare_routes":
            return self.backend.compare(
                a["origin_stop_id"], a["destination_stop_id"], datetime.fromisoformat(a["departure_time"])
            )
        if name == "latest_departure":
            return self.backend.latest_departure(
                a["origin_stop_id"],
                a["destination_stop_id"],
                datetime.fromisoformat(a["arrival_time"]),
                float(a["risk"]),
            )
        if name == "explain_prediction":
            return self.backend.explain(a["prediction_id"])
        if name == "report_feedback":
            return self.backend.feedback(a["prediction_id"], float(a["actual_duration_min"]))
        raise ToolError("UNKNOWN_TOOL", name)
