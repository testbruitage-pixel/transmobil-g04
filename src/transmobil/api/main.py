"""API FastAPI TransMobil (EF4.1 — rôle A, branchée sur la calibration et l'agent du rôle B).

    uvicorn transmobil.api.main:app --port 8000          # make serve / docker compose up

Routes imposées : ``POST /predict``, ``POST /chat``, ``POST /feedback``, ``GET /health``,
``GET /coverage``. Routes complémentaires utilisées par l'agent : ``POST /trips/predict``,
``POST /routes/compare``, ``POST /routes/latest-departure``, ``GET /predictions/{id}/explain``.

Chaque intervalle provient du modèle quantile d'A calibré par la CQR Mondrian + ACI de B
(``ConformalService``) ; chaque retour terrain met à jour l'αₜ du segment concerné. Si les
modèles ne sont pas chargés, l'API répond 503 : elle ne renvoie jamais de durée inventée.
"""

from __future__ import annotations

import json
import secrets
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from transmobil.agent.backend import LocalBackend, ToolError
from transmobil.agent.providers import ProviderError
from transmobil.api.database import FeedbackRecord, PredictionRecord, compute_rolling_coverage, get_db, init_db
from transmobil.data.dataset import EVENT_ALIASES, EVENT_VALUES, WEATHER_ALIASES, WEATHER_VALUES

CONFIDENCES = (0.5, 0.8, 0.9, 0.95)


class EngineState:
    """Moteur partagé : modèle quantile + calibration conforme + réseau (un par processus)."""

    def __init__(self) -> None:
        self.backend: LocalBackend | None = None
        self.chat: Any = None
        self.error: str | None = None

    def load(self) -> None:
        try:
            self.backend = LocalBackend.build()
            from transmobil.agent.session import ChatService

            self.chat = ChatService(backend=self.backend)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def require(self) -> LocalBackend:
        if self.backend is None:
            raise HTTPException(
                503,
                detail={
                    "error": "MODELS_NOT_LOADED",
                    "message": f"Modèles non chargés ({self.error}). Lancer make train calibrate.",
                },
            )
        return self.backend


state = EngineState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if state.backend is None:
        state.load()
    yield


app = FastAPI(title="TransMobil SA — API de prédiction conforme", version="1.0.0", lifespan=lifespan)


# --- schémas -----------------------------------------------------------------------------------
class PredictRequest(BaseModel):
    """Trajet complet (rejeu, centre d'appels) : toutes les variables connues au départ."""

    line_id: str = Field(..., examples=["L01"])
    mode: str = Field(..., pattern="^(bus|brt|minibus)$", examples=["brt"])
    origin_stop: str = Field(..., examples=["S024"])
    dest_stop: str = Field(..., examples=["S086"])
    n_stops: int = Field(..., ge=1, examples=[2])
    distance_km: float = Field(..., gt=0.0, examples=[1.9])
    departure_ts: datetime = Field(..., examples=["2025-10-15T08:00:00"])
    weather: str = Field(default="sec", examples=["sec"])
    event: str = Field(default="aucun", examples=["aucun"])
    traffic_index: float | None = Field(default=None, ge=0.0, le=1.0)
    driver_experience_y: float = Field(default=5.6, ge=0.0)
    vehicle_age_y: float = Field(default=9.0, ge=0.0)
    confidence_level: float = Field(default=0.90)

    @field_validator("line_id", "origin_stop", "dest_stop")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("weather")
    @classmethod
    def _weather(cls, v: str) -> str:
        v = WEATHER_ALIASES.get(v.strip().lower(), v.strip().lower())
        if v not in WEATHER_VALUES:
            raise ValueError(f"météo parmi {WEATHER_VALUES}")
        return v

    @field_validator("event")
    @classmethod
    def _event(cls, v: str) -> str:
        v = EVENT_ALIASES.get(v.strip().lower(), v.strip().lower())
        if v not in EVENT_VALUES:
            raise ValueError(f"événement parmi {EVENT_VALUES}")
        return v

    @field_validator("confidence_level")
    @classmethod
    def _confidence(cls, v: float) -> float:
        if not any(abs(v - c) < 1e-9 for c in CONFIDENCES):
            raise ValueError(f"niveau de confiance parmi {CONFIDENCES}")
        return v


class PredictResponse(BaseModel):
    prediction_id: str
    q05: float
    q50: float
    q95: float
    lower: float
    upper: float
    confidence: float
    method: str
    segment: str
    alpha_t: float


class FeedbackRequest(BaseModel):
    prediction_id: str
    actual_duration_min: float = Field(..., gt=0.0, le=300.0)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)  # conservé pour compatibilité (ignoré)


class TripRequest(BaseModel):
    origin_stop: str
    dest_stop: str
    departure_ts: datetime
    confidence: float = 0.90


class LatestRequest(BaseModel):
    origin_stop: str
    dest_stop: str
    arrival_ts: datetime
    risk: float = 0.10


def _business_error(exc: ToolError) -> HTTPException:
    return HTTPException(status_code=409, detail=exc.as_dict())


def _new_id(departure: datetime) -> str:
    return f"P-{departure:%Y%m%d}-{secrets.token_hex(3).upper()}"


def _persist_agent_prediction(db: Session, backend: LocalBackend, pid: str) -> None:
    """Enregistre en base une prédiction faite par l'agent (pour /feedback et /coverage)."""
    rec = backend.records.get(pid)
    if rec is None or db.get(PredictionRecord, pid) is not None:
        return
    leg = rec.legs[0]
    direct = len(rec.legs) == 1
    db.add(
        PredictionRecord(
            prediction_id=pid,
            source="agent",
            line_id=rec.route.label,
            mode=leg["mode"],
            origin_stop=rec.route.legs[0].origin_stop,
            dest_stop=rec.route.legs[-1].dest_stop,
            departure_ts=rec.departure,
            weather=leg["conditions"]["weather"],
            event=leg["conditions"]["event"],
            traffic_index=leg["conditions"]["traffic_index"],
            q05=leg["quantiles"]["q05"],
            q50=rec.q50,
            q95=leg["quantiles"]["q95"],
            lower=rec.lower,
            upper=rec.upper,
            confidence=rec.confidence,
            method=rec.method,
            segment=leg["segment"] if direct else None,
            qhat=leg["qhat"] if direct else None,
            alpha_t=backend.service.aci.alpha_t(leg["segment"]),
        )
    )
    db.commit()


# --- routes imposées ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    backend = state.backend
    snapshot = backend.service.aci.snapshot() if backend else {}
    return {
        "status": "ok" if backend else "degraded",
        "models_loaded": backend is not None,
        "quantile_model": backend.service.quantile_model if backend else None,
        "error": state.error,
        "aci_segments": len(snapshot),
        "current_alpha_t": round(float(np.mean([v["alpha_t"] for v in snapshot.values()])), 4) if snapshot else None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, db: Session = Depends(get_db)) -> PredictResponse:
    backend = state.require()
    trip = pd.DataFrame([req.model_dump(exclude={"confidence_level"})])
    q = backend.model.predict_quantiles(trip).iloc[0]
    iv = backend.service.interval(trip, q, req.confidence_level)
    pid = _new_id(req.departure_ts)
    alpha_t = backend.service.aci.alpha_t(iv.segment)
    db.add(
        PredictionRecord(
            prediction_id=pid,
            source="api",
            line_id=req.line_id,
            mode=req.mode,
            origin_stop=req.origin_stop,
            dest_stop=req.dest_stop,
            departure_ts=req.departure_ts,
            weather=req.weather,
            event=req.event,
            traffic_index=req.traffic_index,
            features_json=trip.to_json(orient="records", date_format="iso"),
            q05=float(q["q05"]),
            q50=float(q["q50"]),
            q95=float(q["q95"]),
            lower=iv.lower,
            upper=iv.upper,
            confidence=req.confidence_level,
            method=iv.method,
            segment=iv.segment,
            qhat=iv.details.get("qhat"),
            alpha_t=alpha_t,
        )
    )
    db.commit()
    return PredictResponse(
        prediction_id=pid,
        q05=round(float(q["q05"]), 2),
        q50=round(float(q["q50"]), 2),
        q95=round(float(q["q95"]), 2),
        lower=round(iv.lower, 2),
        upper=round(iv.upper, 2),
        confidence=req.confidence_level,
        method=iv.method,
        segment=iv.segment,
        alpha_t=round(alpha_t, 5),
    )


@app.post("/feedback")
def report_feedback(req: FeedbackRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    backend = state.require()
    pred = db.get(PredictionRecord, req.prediction_id)
    if pred is None:
        raise HTTPException(
            404, detail={"error": "UNKNOWN_PREDICTION", "message": f"Prédiction {req.prediction_id} introuvable."}
        )
    if pred.feedback is not None:
        raise HTTPException(409, detail={"error": "ALREADY_REPORTED", "message": "Retour déjà enregistré."})

    covered = bool(pred.lower <= req.actual_duration_min <= pred.upper)
    aci = None
    if pred.segment is not None and abs(pred.confidence - 0.90) < 1e-9:
        aci = backend.service.feedback(
            pred.segment, pred.q05, pred.q95, req.actual_duration_min, pred.qhat, np.datetime64(pred.departure_ts, "s")
        )
    if req.prediction_id in backend.records:
        backend.records[req.prediction_id].actual = req.actual_duration_min
    db.add(
        FeedbackRecord(
            prediction_id=req.prediction_id,
            actual_duration_min=req.actual_duration_min,
            is_covered=covered,
            alpha_updated=aci["alpha_after"] if aci else None,
        )
    )
    db.commit()
    return {
        "status": "recorded",
        "prediction_id": req.prediction_id,
        "is_covered": covered,
        "interval": [pred.lower, pred.upper],
        "aci_update": aci,
        "new_alpha_t": aci["alpha_after"] if aci else None,
    }


@app.get("/coverage")
def coverage(days: int = 7, db: Session = Depends(get_db)) -> dict[str, Any]:
    return compute_rolling_coverage(db, days=days)


@app.post("/chat")
def chat(req: ChatRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Agent LLM à function calling (rôle B) : réponse, prediction_id cités, trace des outils."""
    backend = state.require()
    try:
        out: dict[str, Any] = state.chat.handle(req.session_id, req.message)
    except ProviderError as exc:
        raise HTTPException(503, detail={"error": "LLM_UNAVAILABLE", "message": str(exc)}) from exc
    for pid in out.get("prediction_ids", []):
        _persist_agent_prediction(db, backend, pid)
    out["reply"] = out["answer"]  # clé historique du tableau de bord
    return out


# --- routes de l'agent (architecture cible : l'agent passe par l'API) --------------------------
@app.post("/trips/predict")
def trip_predict(req: TripRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    backend = state.require()
    try:
        out = backend.predict(req.origin_stop.upper(), req.dest_stop.upper(), req.departure_ts, req.confidence)
    except ToolError as exc:
        raise _business_error(exc) from exc
    _persist_agent_prediction(db, backend, out["prediction_id"])
    return out


@app.post("/routes/compare")
def routes_compare(req: TripRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    backend = state.require()
    try:
        out = backend.compare(req.origin_stop.upper(), req.dest_stop.upper(), req.departure_ts)
    except ToolError as exc:
        raise _business_error(exc) from exc
    for r in out["routes"]:
        _persist_agent_prediction(db, backend, r["prediction_id"])
    return out


@app.post("/routes/latest-departure")
def routes_latest(req: LatestRequest) -> dict[str, Any]:
    backend = state.require()
    try:
        return backend.latest_departure(req.origin_stop.upper(), req.dest_stop.upper(), req.arrival_ts, req.risk)
    except ToolError as exc:
        raise _business_error(exc) from exc


@app.get("/predictions/{prediction_id}/explain")
@app.get("/explain/{prediction_id}")
def explain_prediction(prediction_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """5 facteurs principaux (SHAP sur q50) calculés sur les vraies variables du trajet (T21)."""
    backend = state.require()
    if prediction_id in backend.records:
        try:
            return backend.explain(prediction_id)
        except ToolError as exc:
            raise _business_error(exc) from exc
    pred = db.get(PredictionRecord, prediction_id)
    if pred is None or not pred.features_json:
        raise HTTPException(
            404, detail={"error": "UNKNOWN_PREDICTION", "message": f"Prédiction {prediction_id} introuvable."}
        )
    trip = pd.DataFrame(json.loads(pred.features_json))
    trip["departure_ts"] = pd.to_datetime(trip["departure_ts"])
    model = backend.model
    if not hasattr(model, "explain") or getattr(model, "name", "") != "lgbm":
        raise HTTPException(
            501, detail={"error": "SHAP_UNAVAILABLE", "message": "SHAP requiert le modèle LightGBM d'A (make train)."}
        )
    return {
        "prediction_id": prediction_id,
        "q50_min": round(pred.q50, 1),
        "factors": model.explain(trip),
        "method": "SHAP (TreeExplainer) sur le modèle LightGBM q50, regroupé par variable",
    }
