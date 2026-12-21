"""Service de calibration en ligne, baselines, modèle de référence, réseau, conditions, metrics.json."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_trips
from transmobil.agent.stops import StopResolver, normalize
from transmobil.conformal.datasets import LEAKAGE_COLUMNS, load_trips, temporal_split
from transmobil.conformal.service import ConformalService
from transmobil.metrics.report import TEMPLATE, deep_merge, update_metrics
from transmobil.quantile.baseline import Z_90, LineSlotMeanBaseline, time_slot


def _with_quantiles(df):
    q = df[["q05", "q50", "q95"]].copy()
    q["q10"], q["q25"], q["q75"], q["q90"] = df["q05"] + 1, df["q50"] - 2, df["q50"] + 2, df["q95"] - 1
    return q


def test_service_levels_and_feedback(tmp_path):
    df = synthetic_trips(4000, seed=20)
    svc = ConformalService.fit(df, _with_quantiles(df), alpha=0.1, gamma=0.01, quantile_model="test")
    trip = df.head(1)
    q = _with_quantiles(df).iloc[0]
    w = {c: (lambda iv: iv.upper - iv.lower)(svc.interval(trip, q, c)) for c in (0.5, 0.8, 0.9, 0.95)}
    assert w[0.5] < w[0.8] and w[0.9] < w[0.95]
    iv = svc.interval(trip, q, 0.9)
    assert iv.method == "cqr_mondrian_aci"
    ack = svc.feedback(iv.segment, q["q05"], q["q95"], y=iv.upper + 50, qhat_used=iv.details["qhat"])
    assert ack["covered"] is False and ack["alpha_after"] < ack["alpha_before"]
    ub, method = svc.upper_bound(q, 0.05)
    assert ub >= q["q95"] - 10 and "q95" in method
    path = svc.save(tmp_path / "svc.pkl")
    assert ConformalService.load(path).quantile_model == "test"
    with pytest.raises(ValueError):
        svc.interval(trip, q, 0.3)


def test_temporal_split_is_never_random():
    sp = temporal_split(load_trips())
    assert sp.train["departure_ts"].dt.month.max() == 7
    assert set(sp.calib["departure_ts"].dt.month) == {8}
    assert set(sp.valid["departure_ts"].dt.month) == {9}
    assert sp.train["departure_ts"].max() < sp.calib["departure_ts"].min() < sp.valid["departure_ts"].min()


def test_arrival_ts_leak_is_removed():
    df = load_trips()
    assert not set(LEAKAGE_COLUMNS) & set(df.columns)


def test_baseline_line_slot_mean_and_naive_interval():
    df = pd.DataFrame(
        {
            "line_id": ["L01", "L01", "L02"],
            "departure_ts": pd.to_datetime(["2025-01-01 08:00", "2025-01-01 08:30", "2025-01-01 12:00"]),
        }
    )
    b = LineSlotMeanBaseline().fit(df, [10.0, 20.0, 30.0])
    np.testing.assert_allclose(b.predict(df), [15.0, 15.0, 30.0])
    lo, hi = b.predict_interval(df)
    assert hi[0] - lo[0] == pytest.approx(2 * Z_90 * b.sigma_) or lo[0] == 0.0
    assert time_slot(df["departure_ts"]).tolist() == ["pointe_matin", "pointe_matin", "journee"]


def test_reference_model_has_no_crossing():
    from transmobil.conformal.reference_model import ReferenceQuantileModel
    from transmobil.metrics import crossing_rate

    sp = temporal_split(load_trips())
    m = ReferenceQuantileModel().fit(sp.train, sp.train["duration_min"])
    q = m.predict_quantiles(sp.valid.head(3000))
    assert crossing_rate(q.to_numpy()) == 0.0


def test_stop_normalization_and_exact_match():
    assert normalize("Sacré-Cœur  3") == "sacre coeur 3"
    r = StopResolver(pd.read_csv("data/raw/stops.csv"))
    assert r.resolve("gare Petersen")["status"] == "unique"
    assert r.resolve("Plateau")["status"] == "ambiguous"


def test_network_distances_are_additive():
    from transmobil.agent.network import default_network

    n = default_network()
    d = n.leg("L01", "S024", "S086").distance_km
    assert d == pytest.approx(
        n.leg("L01", "S024", "S066").distance_km + n.leg("L01", "S066", "S086").distance_km, abs=0.02
    )
    trips = load_trips().sample(500, random_state=0)
    errs = [abs(n.leg(t.line_id, t.origin_stop, t.dest_stop).distance_km - t.distance_km) for t in trips.itertuples()]
    assert max(errs) < 0.02


def test_metrics_json_merge_keeps_other_sections(tmp_path):
    path = tmp_path / "metrics.json"
    update_metrics({"quantile_models": {"lgbm": {"pinball_mean": 1.5}}}, path)
    merged = update_metrics({"intervals": {"cqr": {"coverage": 0.9}}}, path)
    assert merged["quantile_models"]["lgbm"]["pinball_mean"] == 1.5
    assert merged["intervals"]["cqr"]["coverage"] == 0.9
    assert set(json.loads(path.read_text(encoding="utf-8"))) == set(TEMPLATE)
    assert deep_merge({"a": {"b": 1}}, {"a": {"c": 2}}) == {"a": {"b": 1, "c": 2}}


def test_drift_stress_only_touches_target_lines():
    from transmobil.conformal.stress import apply_drift

    valid = temporal_split(load_trips()).valid
    y = valid["duration_min"].to_numpy()
    y2 = apply_drift(valid, y)
    untouched = (
        ~valid["line_id"].isin(["L03", "L07", "L11"]).to_numpy() & (valid["departure_ts"] < "2025-09-15").to_numpy()
    )
    np.testing.assert_allclose(y2[untouched], np.maximum(y[untouched], 1.0))
    hit = valid["line_id"].isin(["L03", "L07", "L11"]).to_numpy() & (valid["departure_ts"] >= "2025-09-17").to_numpy()
    assert np.median(y2[hit] / y[hit]) == pytest.approx(0.8 * np.exp(-0.5 * 0.35**2), rel=0.05)


def test_quantile_source_contract(tmp_path):
    from transmobil.conformal.quantile_source import available_models, load_predictions

    trips = load_trips().head(50)
    preds = pd.DataFrame({"trip_id": trips["trip_id"][::-1].to_numpy()})
    for i, c in enumerate(["q05", "q10", "q25", "q50", "q75", "q90", "q95"]):
        preds[c] = float(i)
    preds.to_parquet(tmp_path / "lgbm_calib.parquet")
    assert available_models(tmp_path) == ["lgbm"]
    aligned = load_predictions("lgbm", "calib", trips, tmp_path)
    assert list(aligned.index) == list(trips.index) and aligned["q95"].eq(6.0).all()
    preds.drop(columns="q50").to_parquet(tmp_path / "bad_calib.parquet")
    with pytest.raises(ValueError):
        load_predictions("bad", "calib", trips, tmp_path)


@pytest.mark.slow
def test_pipeline_end_to_end(monkeypatch, tmp_path):
    from transmobil.conformal import pipeline

    captured = {}
    monkeypatch.setattr(pipeline, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(pipeline, "FIG_DIR", tmp_path / "fig")
    monkeypatch.setattr(pipeline, "update_metrics", lambda upd: captured.update(upd))
    report = pipeline.evaluate()
    iv = captured["intervals"]
    assert 0.88 <= iv["cqr"]["coverage"] <= 0.92  # critère T14
    assert iv["mondrian"]["worst_segment_coverage"] >= 0.85
    assert iv["aci"]["rolling_7d_min_coverage"] >= 0.85
    assert report["mapie"]["max_coverage_gap_points"] < 0.5  # critère T18
    assert (tmp_path / "fig" / "validity_beta.png").exists() and (
        tmp_path / "fig" / "aci_rolling_coverage.png"
    ).exists()
