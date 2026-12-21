"""Entraînement des 3 familles de modèles quantiles (EF1 — rôle A).

python -m transmobil.quantile.train            # make train
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from transmobil import ARTIFACTS
from transmobil.data.dataset import DEFAULT_CONFIG, load_clean_trips
from transmobil.data.pipeline import build_features, prepare_datasets, temporal_split
from transmobil.metrics.report import update_metrics
from transmobil.quantile.models import (
    LightGBMQuantileModel,
    QuantRegModel,
    mean_pinball_loss,
)

ARTIFACTS_DIR = ARTIFACTS
QUANTILE_EXPORT_DIR = ARTIFACTS / "quantile"  # contrat avec la calibration (rôle B)
TUNING_MONTH = 7  # validation temporelle interne pour Optuna : apprentissage 1–6, évaluation 7


def export_predictions(name: str, split: str, trips: pd.DataFrame, preds: pd.DataFrame) -> None:
    """Écrit ``artifacts/quantile/<modele>_<partie>.parquet`` (trip_id + 7 quantiles)."""
    QUANTILE_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.concat([trips[["trip_id"]].reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
    out.to_parquet(QUANTILE_EXPORT_DIR / f"{name}_{split}.parquet", index=False)


def run_training(
    config_path: str = str(DEFAULT_CONFIG),
    n_optuna_trials: int = 30,
    qrf_max_samples: int = 40000,
) -> dict:
    """
    Entraîne les 3 familles de modèles quantiles (EF1), évalue leurs performances
    sur le mois 9 (validation) et sauvegarde les artefacts dans `artifacts/`.
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 — Chargement et validation Pandera des données nettoyées...")
    df_clean = load_clean_trips(config_path)
    df_feat = build_features(df_clean)
    splits = temporal_split(df_feat, config_path)
    prepared, preprocessor = prepare_datasets(df_clean, config_path)

    X_train, y_train = prepared["train"]
    X_calib, _ = prepared["calib"]
    X_val, y_val = prepared["val"]

    print(f"Découpage temporel OK — Train: {len(X_train):,} | Calib: {len(X_calib):,} | Val: {len(X_val):,}")

    results_summary: dict[str, dict] = {}

    # -------------------------------------------------------------------------
    # 1. Régression Quantile Linéaire (statsmodels.QuantReg — EF1.2)
    # -------------------------------------------------------------------------
    print("\n2/5 — Entraînement de statsmodels.QuantReg (splines + heure x mode)...")
    qr_model = QuantRegModel(max_iter=1000).fit(splits["train"], splits["train"]["duration_min"])
    preds_qr_val, stats_qr = qr_model.predict(splits["val"], fix_crossing=True)
    loss_qr = mean_pinball_loss(y_val.to_numpy(), preds_qr_val)

    results_summary["quantreg"] = {
        "pinball_mean": round(loss_qr, 4),
        "crossing_rate_before": round(stats_qr["crossing_rate_before"], 4),
        "crossing_rate_after": round(stats_qr["crossing_rate_after"], 4),
    }
    print(f"QuantReg -> Pinball Val: {loss_qr:.4f} | Croisement après: {stats_qr['crossing_rate_after']}")

    # -------------------------------------------------------------------------
    # 2. Gradient Boosting Quantile (LightGBM + Optuna >= 30 essais — EF1.3)
    # -------------------------------------------------------------------------
    print(f"\n3/5 — Optimisation Optuna ({n_optuna_trials} essais) et entraînement LightGBM...")
    lgbm_model = LightGBMQuantileModel(random_state=42)
    # Validation temporelle *interne* : septembre reste intouché jusqu'à l'évaluation finale.
    train_months = splits["train"]["departure_ts"].dt.month.to_numpy()
    inner_fit, inner_val = train_months < TUNING_MONTH, train_months == TUNING_MONTH
    best_params = lgbm_model.tune_hyperparameters(
        X_train[inner_fit], y_train[inner_fit], X_train[inner_val], y_train[inner_val], n_trials=n_optuna_trials
    )
    print(f"Meilleurs hyperparamètres Optuna : {best_params}")

    lgbm_model.fit(X_train, y_train)
    preds_lgb_val, stats_lgb = lgbm_model.predict(X_val, fix_crossing=True)
    loss_lgb = mean_pinball_loss(y_val.to_numpy(), preds_lgb_val)

    results_summary["lgbm"] = {
        "pinball_mean": round(loss_lgb, 4),
        "crossing_rate_before": round(stats_lgb["crossing_rate_before"], 4),
        "crossing_rate_after": round(stats_lgb["crossing_rate_after"], 4),
        "best_params": best_params,
    }
    print(f"LightGBM -> Pinball Val: {loss_lgb:.4f} | Croisement après: {stats_lgb['crossing_rate_after']}")

    # -------------------------------------------------------------------------
    # 3. Troisième modèle : Quantile Regression Forest (QRF — EF1.4)
    # -------------------------------------------------------------------------
    print("\n4/5 — Entraînement de Quantile Regression Forest (QRF)...")
    qrf_model = None
    try:
        from transmobil.quantile.models import QRFQuantileModel

        if len(X_train) > qrf_max_samples:
            rng = np.random.default_rng(42)
            idx_sub = rng.choice(len(X_train), size=qrf_max_samples, replace=False)
            X_train_qrf, y_train_qrf = X_train.iloc[idx_sub], y_train.iloc[idx_sub]
        else:
            X_train_qrf, y_train_qrf = X_train, y_train
        qrf_model = QRFQuantileModel(n_estimators=100, min_samples_leaf=20, random_state=42)
        qrf_model.fit(X_train_qrf, y_train_qrf)
        preds_qrf_val, stats_qrf = qrf_model.predict(X_val, fix_crossing=True)
        loss_qrf = mean_pinball_loss(y_val.to_numpy(), preds_qrf_val)
        results_summary["third"] = {
            "name": "qrf",
            "pinball_mean": round(loss_qrf, 4),
            "crossing_rate_before": round(stats_qrf["crossing_rate_before"], 4),
            "crossing_rate_after": round(stats_qrf["crossing_rate_after"], 4),
        }
        print(f"QRF      -> Pinball Val: {loss_qrf:.4f} | Croisement après: {stats_qrf['crossing_rate_after']}")
    except ImportError as exc:
        print(f"QRF ignoré sur ce poste : quantile-forest indisponible ({exc}).")

    # -------------------------------------------------------------------------
    # 4. Sauvegarde des artefacts pour l'API FastAPI et la calibration de J
    # -------------------------------------------------------------------------
    print("\n5/5 — Sauvegarde des modèles et des prédictions pour la calibration (rôle B)...")
    joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.joblib")
    joblib.dump(lgbm_model, ARTIFACTS_DIR / "lgbm_quantile.joblib")
    joblib.dump(qr_model, ARTIFACTS_DIR / "quantreg.joblib")
    if qrf_model is not None:
        joblib.dump(qrf_model, ARTIFACTS_DIR / "qrf_quantile.joblib")

    preds_qr_calib, _ = qr_model.predict(splits["calib"], fix_crossing=True)
    preds_lgb_calib, _ = lgbm_model.predict(X_calib, fix_crossing=True)
    export_predictions("quantreg", "calib", splits["calib"], preds_qr_calib)
    export_predictions("quantreg", "valid", splits["val"], preds_qr_val)
    export_predictions("lgbm", "calib", splits["calib"], preds_lgb_calib)
    export_predictions("lgbm", "valid", splits["val"], preds_lgb_val)
    if qrf_model is not None:
        preds_qrf_calib, _ = qrf_model.predict(X_calib, fix_crossing=True)
        export_predictions("third", "calib", splits["calib"], preds_qrf_calib)
        export_predictions("third", "valid", splits["val"], preds_qrf_val)

    with open(ARTIFACTS_DIR / "quantile_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    update_metrics(
        {
            "quantile_models": {
                k: {kk: vv for kk, vv in v.items() if kk != "best_params"} for k, v in results_summary.items()
            }
        }
    )

    print("Entraînement terminé : artefacts dans artifacts/, metrics.json mis à jour.")
    return results_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement des 3 modèles quantiles TransMobil (EF1)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Chemin vers simulator.yaml")
    parser.add_argument("--trials", type=int, default=30, help="Nombre d'essais Optuna (>= 30)")
    args = parser.parse_args()

    run_training(config_path=args.config, n_optuna_trials=args.trials)
