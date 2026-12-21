"""EF3.1 / T04 — Schémas des 7 outils de l'agent.

Deux niveaux de validation :

1. le schéma JSON envoyé au LLM (types, ``enum``, champs requis, ``additionalProperties:
   false``) — c'est le contrat lu par le modèle ;
2. la validation Pydantic, plus fine (motifs d'identifiants, bornes, dates), dont le message
   d'erreur est renvoyé au LLM pour auto-correction (2 tentatives au plus).

Les fournisseurs en mode strict n'acceptent qu'un sous-ensemble de JSON Schema : les mots-clés
non portables (``pattern``, bornes numériques, longueurs) ne restent que côté Pydantic.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

STOP_ID = r"^S\d{3}$"
PREDICTION_ID = r"^P-\d{8}-[0-9A-F]{6}$"
DATETIME_DESC = "Date et heure locales (Dakar) au format ISO 8601 AAAA-MM-JJTHH:MM, ex. 2026-12-12T07:30"


CONFIDENCES = [0.5, 0.8, 0.9, 0.95]
RISKS = [0.05, 0.1, 0.25]


def _enum(values: list[float]) -> dict[str, Any]:
    return {"enum": values}


def _one_of(value: float, allowed: list[float]) -> float:
    if not any(abs(value - a) < 1e-9 for a in allowed):
        raise ValueError(f"valeur autorisée parmi {allowed}")
    return value


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _parse_local_datetime(value: str) -> str:
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("format attendu AAAA-MM-JJTHH:MM (ex. 2026-12-12T07:30)") from exc
    return value


class ResolveStopInput(_Strict):
    """Trouver l'identifiant d'un arrêt à partir d'un texte libre (nom d'arrêt, quartier, commune)."""

    query: str = Field(
        ...,
        min_length=2,
        max_length=80,
        description="Texte libre tel que dit par l'usager, ex. « Parcelles », « gare Petersen »",
    )


class GetConditionsInput(_Strict):
    """Conditions attendues (météo, événement, indice de trafic) à une date et heure données."""

    datetime: str = Field(..., description=DATETIME_DESC)

    _check = field_validator("datetime")(lambda cls, v: _parse_local_datetime(v))


class PredictTripInput(_Strict):
    """Durée prévue d'un trajet direct : médiane q50 et intervalle conforme au niveau demandé."""

    origin_stop_id: str = Field(
        ..., pattern=STOP_ID, description="Identifiant de l'arrêt de départ (S001…S120), obtenu via resolve_stop"
    )
    destination_stop_id: str = Field(
        ..., pattern=STOP_ID, description="Identifiant de l'arrêt d'arrivée, obtenu via resolve_stop"
    )
    departure_time: str = Field(..., description=DATETIME_DESC)
    confidence: float = Field(
        ..., description="Niveau de confiance de l'intervalle ; 0.9 par défaut", json_schema_extra=_enum(CONFIDENCES)
    )

    _check = field_validator("departure_time")(lambda cls, v: _parse_local_datetime(v))
    _conf = field_validator("confidence")(lambda cls, v: _one_of(v, CONFIDENCES))


class CompareRoutesInput(_Strict):
    """Comparer 2 à 3 itinéraires (directs ou avec une correspondance), classés par borne haute."""

    origin_stop_id: str = Field(..., pattern=STOP_ID, description="Identifiant de l'arrêt de départ")
    destination_stop_id: str = Field(..., pattern=STOP_ID, description="Identifiant de l'arrêt d'arrivée")
    departure_time: str = Field(..., description=DATETIME_DESC)

    _check = field_validator("departure_time")(lambda cls, v: _parse_local_datetime(v))


class LatestDepartureInput(_Strict):
    """Heure de départ au plus tard pour arriver à temps avec un risque de retard accepté."""

    origin_stop_id: str = Field(..., pattern=STOP_ID, description="Identifiant de l'arrêt de départ")
    destination_stop_id: str = Field(..., pattern=STOP_ID, description="Identifiant de l'arrêt d'arrivée")
    arrival_time: str = Field(..., description="Heure d'arrivée souhaitée. " + DATETIME_DESC)
    risk: float = Field(
        ...,
        description="Risque de retard accepté : 0.05 (prudent), 0.1 (standard), 0.25 (serré)",
        json_schema_extra=_enum(RISKS),
    )

    _check = field_validator("arrival_time")(lambda cls, v: _parse_local_datetime(v))
    _risk = field_validator("risk")(lambda cls, v: _one_of(v, RISKS))


class ExplainPredictionInput(_Strict):
    """Les 5 facteurs qui pèsent le plus sur la durée médiane d'une prédiction déjà faite."""

    prediction_id: str = Field(
        ...,
        pattern=PREDICTION_ID,
        description="Identifiant exact renvoyé par predict_trip ou compare_routes (format P-AAAAMMJJ-XXXXXX)",
    )


class ReportFeedbackInput(_Strict):
    """Enregistrer la durée réellement constatée d'un trajet prédit (met à jour l'ACI)."""

    prediction_id: str = Field(..., pattern=PREDICTION_ID, description="Identifiant renvoyé par predict_trip")
    actual_duration_min: float = Field(..., gt=0, le=300, description="Durée réelle du trajet en minutes")


TOOL_MODELS: dict[str, type[BaseModel]] = {
    "resolve_stop": ResolveStopInput,
    "get_conditions": GetConditionsInput,
    "predict_trip": PredictTripInput,
    "compare_routes": CompareRoutesInput,
    "latest_departure": LatestDepartureInput,
    "explain_prediction": ExplainPredictionInput,
    "report_feedback": ReportFeedbackInput,
}

_NON_PORTABLE = {"pattern", "minLength", "maxLength", "exclusiveMinimum", "minimum", "maximum", "title", "default"}


def _clean(schema: Any) -> Any:
    if isinstance(schema, dict):
        out = {k: _clean(v) for k, v in schema.items() if k not in _NON_PORTABLE}
        if "const" in out and "enum" not in out:
            out["enum"] = [out.pop("const")]
        return out
    if isinstance(schema, list):
        return [_clean(v) for v in schema]
    return schema


def tool_json_schema(name: str) -> dict[str, Any]:
    """Schéma JSON strict d'un outil (sans les mots-clés non portables)."""
    raw = TOOL_MODELS[name].model_json_schema()
    schema = _clean(raw)
    schema["additionalProperties"] = False
    schema["required"] = list(raw.get("properties", {}).keys())
    schema.pop("description", None)
    return schema


def tool_specs() -> list[dict[str, Any]]:
    """Spécifications neutres {name, description, parameters} des 7 outils."""
    return [
        {"name": name, "description": (model.__doc__ or "").strip(), "parameters": tool_json_schema(name)}
        for name, model in TOOL_MODELS.items()
    ]


def full_json_schema(name: str) -> dict[str, Any]:
    """Schéma complet (avec motifs et bornes) pour la documentation et le contrat OpenAPI."""
    return TOOL_MODELS[name].model_json_schema()
