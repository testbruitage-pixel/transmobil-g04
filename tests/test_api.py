"""EF4.1 / T20 — Tests httpx des routes de l'API (repris des tests de l'étudiante A, corrigés)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from transmobil.agent.providers.base import LLMResult, ToolCall
from transmobil.agent.providers.scripted import ScriptedProvider
from transmobil.agent.session import ChatService
from transmobil.api.database import Base, get_db
from transmobil.api.main import app, state

PAYLOAD = {
    "line_id": "L01",
    "mode": "brt",
    "origin_stop": "S024",
    "dest_stop": "S086",
    "n_stops": 2,
    "distance_km": 1.9,
    "departure_ts": "2025-10-15T08:15:00",
    "weather": "pluie légère",  # libellé accentué accepté, ramené à « pluie_legere »
    "event": "aucun",
    "traffic_index": 0.72,
}


@pytest.fixture
def client(tmp_path: Path, backend):
    """Client isolé : base SQLite temporaire, moteur partagé (modèle + calibration) déjà chargé."""
    test_engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    state.backend, state.error = backend, None
    state.chat = ChatService(backend=backend)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_endpoint(client: TestClient) -> None:
    data = client.get("/health").json()
    assert data["status"] == "ok" and data["models_loaded"] is True
    assert data["aci_segments"] >= 1


def test_predict_feedback_and_coverage_flow(client: TestClient) -> None:
    pred = client.post("/predict", json=PAYLOAD).json()
    assert pred["prediction_id"].startswith("P-20251015-")
    assert pred["lower"] <= pred["q50"] <= pred["upper"]  # la CQR peut resserrer : lower > q05 est permis
    assert pred["q05"] <= pred["q50"] <= pred["q95"]
    assert pred["method"] == "cqr_mondrian_aci"

    fb = client.post(
        "/feedback", json={"prediction_id": pred["prediction_id"], "actual_duration_min": pred["upper"] + 25.0}
    ).json()
    assert fb["is_covered"] is False
    assert fb["aci_update"]["alpha_after"] < fb["aci_update"]["alpha_before"]  # erreur -> intervalle élargi

    again = client.post("/feedback", json={"prediction_id": pred["prediction_id"], "actual_duration_min": 10})
    assert again.status_code == 409

    cov = client.get("/coverage", params={"days": 7}).json()
    assert cov["total_evaluated"] == 1 and cov["global_coverage"] == 0.0
    assert cov["alerts"] == []  # pas d'alerte sur un seul retour (minimum 100)


def test_coverage_alert_below_85_percent(client: TestClient) -> None:
    for _ in range(105):
        p = client.post("/predict", json=PAYLOAD).json()
        client.post("/feedback", json={"prediction_id": p["prediction_id"], "actual_duration_min": p["upper"] + 30})
    cov = client.get("/coverage").json()
    assert cov["global_coverage"] == 0.0 and len(cov["alerts"]) == 1


def test_invalid_inputs_are_rejected(client: TestClient) -> None:
    assert client.post("/predict", json={**PAYLOAD, "weather": "neige"}).status_code == 422
    assert client.post("/predict", json={**PAYLOAD, "confidence_level": 0.7}).status_code == 422
    unknown = {"prediction_id": "P-20251015-ABCDEF", "actual_duration_min": 20}
    assert client.post("/feedback", json=unknown).status_code == 404


def test_agent_routes_and_explanation(client: TestClient) -> None:
    body = {"origin_stop": "S017", "dest_stop": "S002", "departure_ts": "2026-12-12T07:30:00", "confidence": 0.9}
    out = client.post("/trips/predict", json=body).json()
    assert out["lower_min"] <= out["q50_min"] <= out["upper_min"]
    t0 = time.perf_counter()
    exp = client.get(f"/predictions/{out['prediction_id']}/explain")
    assert exp.status_code == 200 and len(exp.json()["factors"]) == 5
    assert (time.perf_counter() - t0) * 1000 < 300  # critère T21
    err = client.post("/trips/predict", json={**body, "dest_stop": "S999"})
    assert err.status_code == 409 and err.json()["detail"]["error"] == "UNKNOWN_STOP"
    cmp = client.post("/routes/compare", json={**body, "origin_stop": "S032"}).json()
    assert 2 <= len(cmp["routes"]) <= 3
    late = client.post(
        "/routes/latest-departure",
        json={"origin_stop": "S017", "dest_stop": "S002", "arrival_ts": "2026-12-12T08:30:00", "risk": 0.1},
    ).json()
    assert late["latest_departure"] < "2026-12-12 08:30"


def test_agent_prediction_feedback_through_api(client: TestClient) -> None:
    body = {"origin_stop": "S008", "dest_stop": "S047", "departure_ts": "2026-12-12T18:00:00"}
    out = client.post("/trips/predict", json=body).json()
    fb = client.post("/feedback", json={"prediction_id": out["prediction_id"], "actual_duration_min": 20.0})
    assert fb.status_code == 200 and fb.json()["aci_update"] is not None


def test_chat_endpoint(client: TestClient, backend) -> None:
    script = ScriptedProvider(
        [
            LLMResult(
                "",
                [
                    ToolCall("a", "resolve_stop", {"query": "UCAD"}),
                    ToolCall("b", "resolve_stop", {"query": "gare Petersen"}),
                ],
            ),
            LLMResult(
                "",
                [
                    ToolCall(
                        "c",
                        "predict_trip",
                        {
                            "origin_stop_id": "S017",
                            "destination_stop_id": "S002",
                            "departure_time": "2026-12-12T07:30",
                            "confidence": 0.9,
                        },
                    )
                ],
            ),
            LLMResult("Voici votre estimation.", []),
        ]
    )
    state.chat = ChatService(provider=script, backend=backend)
    data = client.post("/chat", json={"message": "UCAD vers Gare Petersen demain à 7h30 ?"}).json()
    assert data["reply"] == data["answer"] and data["prediction_ids"]
    fb = client.post("/feedback", json={"prediction_id": data["prediction_ids"][0], "actual_duration_min": 15})
    assert fb.status_code == 200  # la prédiction de l'agent a bien été enregistrée en base


def test_api_refuses_to_invent_without_models(client: TestClient) -> None:
    saved = state.backend
    state.backend = None
    try:
        resp = client.post("/predict", json=PAYLOAD)
        assert resp.status_code == 503 and resp.json()["detail"]["error"] == "MODELS_NOT_LOADED"
    finally:
        state.backend = saved


def test_replay_runs_through_the_api(client: TestClient, monkeypatch, tmp_path: Path) -> None:
    """EF4.4 — mini-rejeu (2 jours × 4 trajets) via /predict, /feedback et /coverage."""
    from transmobil.api import replay

    monkeypatch.setattr(replay, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(replay, "_client", lambda api_url: client)
    history = replay.run_replay(None, max_days=2, max_trips_per_day=4)
    assert len(history) == 2 and (tmp_path / "replay_history.csv").exists()
    assert history["n_trips"].tolist() == [4, 4]


def test_predictions_file_format(tmp_path: Path) -> None:
    """T22 — format imposé de predictions.csv (essai sur quelques trajets de septembre)."""
    import pandas as pd

    from transmobil.conformal.datasets import load_trips, temporal_split
    from transmobil.quantile.predict_test import COLUMNS, check_format, predict_file

    sample = temporal_split(load_trips()).valid.head(50)
    out = predict_file(sample)
    assert list(out.columns) == COLUMNS and len(out) == 50
    bad = out.assign(lower=out["upper"] + 1)
    with pytest.raises(ValueError):
        check_format(bad, 50)
    with pytest.raises(ValueError):
        check_format(pd.concat([out, out]), 100)
