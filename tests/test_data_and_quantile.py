"""T05, T07, T10–T13 — données, anti-fuite, découpage et modèles quantiles (tests de l'étudiante A)."""

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest

from transmobil.data.dataset import generate_stress_scenario, validate_trips
from transmobil.data.pipeline import (
    DataLeakageError,
    build_features,
    prepare_datasets,
    temporal_split,
)
from transmobil.quantile.models import (
    LightGBMQuantileModel,
    QuantRegModel,
    mean_pinball_loss,
)
from transmobil.quantile.postprocess import (
    TARGET_QUANTILES,
    compute_crossing_rate,
    fix_quantile_crossing,
    quantile_col_name,
)


@pytest.fixture
def sample_trips_df() -> pd.DataFrame:
    """Génère un mini jeu de données synthétique couvrant les mois 1 à 11 (sans fuite)."""
    rng = np.random.default_rng(42)
    n_rows = 240
    # Dates réparties de janvier à novembre 2025
    dates = pd.date_range("2025-01-05 07:30:00", "2025-11-25 18:30:00", periods=n_rows)

    modes = rng.choice(["bus", "brt", "minibus"], size=n_rows)
    weathers = rng.choice(["sec", "pluie légère", "forte pluie"], size=n_rows)
    events = rng.choice(["aucun", "marché", "match", "fête religieuse"], size=n_rows)
    lines = rng.choice(["l01", "l03", "l07", "l12"], size=n_rows)
    distance = rng.uniform(2.0, 20.0, size=n_rows)
    n_stops = rng.integers(3, 25, size=n_rows)

    # Durée réaliste corrélée à la distance et au mode
    base_dur = 10.0 + 2.2 * distance + np.where(modes == "minibus", 8.0, 0.0)
    duration = base_dur + rng.normal(0, 3.0, size=n_rows)
    duration = np.clip(duration, 5.0, None)

    traffic = rng.uniform(0.1, 0.95, size=n_rows)
    traffic[rng.random(n_rows) < 0.1] = np.nan  # 10 % manquants

    return pd.DataFrame(
        {
            "trip_id": [f"TRIP_{i:05d}" for i in range(n_rows)],
            "line_id": lines,
            "mode": modes,
            "origin_stop": rng.choice(["parcelles", "petersen", "liberté 5"], size=n_rows),
            "dest_stop": rng.choice(["plateau", "colobane", "guédiawaye"], size=n_rows),
            "n_stops": n_stops,
            "distance_km": np.round(distance, 2),
            "departure_ts": dates,
            "weather": weathers,
            "event": events,
            "traffic_index": traffic,
            "driver_experience_y": rng.uniform(1.0, 15.0, size=n_rows),
            "vehicle_age_y": rng.uniform(0.5, 12.0, size=n_rows),
            "duration_min": np.round(duration, 2),
        }
    )


def test_anti_leakage_fails_if_arrival_ts_present(sample_trips_df: pd.DataFrame) -> None:
    """
    Critère T07 : le pipeline et la validation Pandera doivent échouer
    si la variable de fuite `arrival_ts` est présente.
    """
    df_leaked = sample_trips_df.copy()
    df_leaked["arrival_ts"] = df_leaked["departure_ts"] + pd.to_timedelta(df_leaked["duration_min"], unit="m")

    with pytest.raises(DataLeakageError):
        build_features(df_leaked)

    with pytest.raises(DataLeakageError):
        temporal_split(df_leaked)

    with pytest.raises(pa.errors.SchemaErrors):
        validate_trips(df_leaked)


def test_temporal_split_strict_order(sample_trips_df: pd.DataFrame) -> None:
    """Vérifie le découpage temporel obligatoire : M1-7, M8, M9, M10-12."""
    df_feat = build_features(sample_trips_df)
    splits = temporal_split(df_feat)

    assert set(splits["train"]["departure_ts"].dt.month).issubset({1, 2, 3, 4, 5, 6, 7})
    assert set(splits["calib"]["departure_ts"].dt.month).issubset({8})
    assert set(splits["val"]["departure_ts"].dt.month).issubset({9})
    assert set(splits["test"]["departure_ts"].dt.month).issubset({10, 11, 12})

    # Aucun chevauchement chronologique
    assert splits["train"]["departure_ts"].max() < splits["calib"]["departure_ts"].min()
    assert splits["calib"]["departure_ts"].max() < splits["val"]["departure_ts"].min()
    assert splits["val"]["departure_ts"].max() < splits["test"]["departure_ts"].min()


def test_stress_scenarios_reproducible(sample_trips_df: pd.DataFrame) -> None:
    """Critère T05 : les 3 scénarios de stress sont valides et reproductibles."""
    for scenario in ["pluie_extreme", "greve_transports", "panne_majeure_axe"]:
        df_s1 = generate_stress_scenario(sample_trips_df, scenario_name=scenario, seed=123)
        df_s2 = generate_stress_scenario(sample_trips_df, scenario_name=scenario, seed=123)

        pd.testing.assert_frame_equal(df_s1, df_s2)
        assert len(df_s1) == len(sample_trips_df)


def test_quantile_crossing_correction() -> None:
    """Critère T13 : le taux de croisement doit être strictement nul après correction."""
    # Matrice artificielle contenant volontairement des croisements
    raw_crossed = np.array(
        [
            [15.0, 12.0, 20.0, 25.0, 22.0, 30.0, 28.0],
            [10.0, 14.0, 18.0, 22.0, 26.0, 30.0, 35.0],
            [40.0, 35.0, 30.0, 25.0, 20.0, 15.0, 10.0],
        ]
    )

    rate_before = compute_crossing_rate(raw_crossed, TARGET_QUANTILES)
    assert rate_before > 0.0

    for method in ["sort", "chernozhukov"]:
        df_fixed = fix_quantile_crossing(raw_crossed, TARGET_QUANTILES, method=method)
        rate_after = compute_crossing_rate(df_fixed, TARGET_QUANTILES)
        assert rate_after == 0.0
        assert list(df_fixed.columns) == [quantile_col_name(q) for q in TARGET_QUANTILES]


def test_three_quantile_models_end_to_end(sample_trips_df: pd.DataFrame) -> None:
    """Vérifie que les 3 familles de modèles s'entraînent et prédisent les 7 quantiles sans croisement."""
    df_feat = build_features(sample_trips_df)
    splits = temporal_split(df_feat)
    prepared, _ = prepare_datasets(sample_trips_df)

    X_train, y_train = prepared["train"]
    X_val, y_val = prepared["val"]

    # 1. QuantReg (utilise df_feat directement pour la formule patsy)
    qr = QuantRegModel(max_iter=200).fit(splits["train"], splits["train"]["duration_min"])
    preds_qr, stats_qr = qr.predict(splits["val"], fix_crossing=True)
    assert stats_qr["crossing_rate_after"] == 0.0
    assert mean_pinball_loss(y_val.to_numpy(), preds_qr) > 0.0

    # 2. LightGBM Quantile
    lgbm = LightGBMQuantileModel().fit(X_train, y_train)
    preds_lgb, stats_lgb = lgbm.predict(X_val, fix_crossing=True)
    assert stats_lgb["crossing_rate_after"] == 0.0
    assert preds_lgb.shape == (len(X_val), len(TARGET_QUANTILES))


def test_qrf_third_model(sample_trips_df: pd.DataFrame) -> None:
    """EF1.4 — QRF ; ignoré là où la bibliothèque compilée est bloquée (contrôle d'application Windows)."""
    pytest.importorskip("quantile_forest", exc_type=ImportError)
    from transmobil.quantile.models import QRFQuantileModel

    prepared, _ = prepare_datasets(sample_trips_df)
    X_train, y_train = prepared["train"]
    X_val, _ = prepared["val"]
    qrf = QRFQuantileModel(n_estimators=20, min_samples_leaf=5).fit(X_train, y_train)
    preds_qrf, stats_qrf = qrf.predict(X_val, fix_crossing=True)
    assert stats_qrf["crossing_rate_after"] == 0.0
    assert preds_qrf.shape == (len(X_val), len(TARGET_QUANTILES))


def test_categories_are_normalized_to_dataset_codes(sample_trips_df: pd.DataFrame) -> None:
    """Correction de revue : « forte pluie » / « marché » deviennent les codes du jeu de données."""
    checked = validate_trips(sample_trips_df)
    assert set(checked["weather"]) <= {"sec", "pluie_legere", "forte_pluie"}
    assert set(checked["event"]) <= {"aucun", "marche", "match", "fete_religieuse"}


def test_cleaning_keeps_identifier_case_consistent_with_stops() -> None:
    """Correction de revue : les identifiants restent des clés valides vers stops.csv et lines.csv."""
    from transmobil.data.dataset import clean_trips

    raw = pd.DataFrame(
        {
            "trip_id": ["T1", "T1", "T2"],
            "line_id": ["L01", "L01", "l02"],
            "mode": ["BRT", "BRT", "brt"],
            "origin_stop": ["S024", "S024", "s023"],
            "dest_stop": ["S066", "S066", "S020"],
            "n_stops": [1, 1, 1],
            "distance_km": [1.0, 1.0, 1.2],
            "departure_ts": ["2025-01-01 07:00"] * 3,
            "weather": ["forte pluie"] * 3,
            "event": ["marché"] * 3,
            "traffic_index": [0.4, 0.4, None],
            "driver_experience_y": [3.0] * 3,
            "vehicle_age_y": [5.0] * 3,
            "duration_min": [10.0, 10.0, 12.0],
            "arrival_ts": ["2025-01-01 07:10"] * 3,
        }
    )
    clean = clean_trips(raw)
    assert len(clean) == 2 and "arrival_ts" not in clean.columns
    assert clean["line_id"].tolist() == ["L01", "L02"] and clean["origin_stop"].tolist() == ["S024", "S023"]
    assert set(clean["weather"]) == {"forte_pluie"} and set(clean["event"]) == {"marche"}
    assert clean["traffic_missing"].tolist() == [0, 1]


def test_drift_hits_configured_lines_only(sample_trips_df: pd.DataFrame) -> None:
    """Correction de revue : les lignes de dérive (L03, L07, L11) existent bien dans les données."""
    from transmobil.data.dataset import simulate_drift

    df = sample_trips_df.assign(line_id=sample_trips_df["line_id"].str.upper())
    drifted = simulate_drift(df, seed=1)
    hit = df["line_id"].isin(["L03", "L07"])
    assert (drifted.loc[~hit, "duration_min"] == df.loc[~hit, "duration_min"].round(2)).all()
    assert (drifted.loc[hit, "duration_min"] != df.loc[hit, "duration_min"]).any()


def test_hyperparameter_tuning_never_sees_september(monkeypatch) -> None:
    """Correction de revue : Optuna est réglé sur juillet (interne à l'entraînement), pas sur septembre."""
    import transmobil.quantile.train as train

    assert train.TUNING_MONTH == 7
    assert train.TUNING_MONTH in [1, 2, 3, 4, 5, 6, 7]
