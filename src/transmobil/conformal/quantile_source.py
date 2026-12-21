"""Contrat d'échange entre les modèles quantiles (rôle A) et la calibration (rôle B).

L'étudiante A dépose, pour chaque modèle ``m`` ∈ {quantreg, lgbm, third} et chaque partie
``s`` ∈ {calib, valid, test}, un fichier ``artifacts/quantile/<m>_<s>.parquet`` contenant
``trip_id`` et les sept colonnes ``q05 … q95`` *déjà corrigées du croisement* (EF1.5).

Tant que ces fichiers n'existent pas, la chaîne de B tourne sur son modèle de référence
(``reference_model.py``) : rien n'est bloqué, et le basculement est automatique.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from transmobil import ARTIFACTS, QUANTILE_COLUMNS
from transmobil.conformal.reference_model import ReferenceQuantileModel

QUANTILE_DIR = ARTIFACTS / "quantile"
A_MODELS = ("quantreg", "lgbm", "third")


def available_models(directory: Path = QUANTILE_DIR) -> list[str]:
    return [m for m in A_MODELS if (directory / f"{m}_calib.parquet").exists()]


def load_predictions(model: str, split: str, trips: pd.DataFrame, directory: Path = QUANTILE_DIR) -> pd.DataFrame:
    """Prédictions d'A alignées sur l'ordre de ``trips`` (jointure par ``trip_id``)."""
    preds = pd.read_parquet(directory / f"{model}_{split}.parquet")
    missing = set(QUANTILE_COLUMNS) - set(preds.columns)
    if missing:
        raise ValueError(f"{model}_{split}: colonnes manquantes {sorted(missing)}")
    aligned = trips[["trip_id"]].merge(preds, on="trip_id", how="left", validate="one_to_one")
    if aligned[list(QUANTILE_COLUMNS)].isna().any().any():
        raise ValueError(f"{model}_{split}: trajets sans prédiction")
    return aligned[list(QUANTILE_COLUMNS)].set_axis(trips.index)


def reference_predictions(
    train: pd.DataFrame, parts: dict[str, pd.DataFrame]
) -> tuple[ReferenceQuantileModel, dict[str, pd.DataFrame]]:
    model = ReferenceQuantileModel().fit(train, train["duration_min"])
    return model, {name: model.predict_quantiles(df) for name, df in parts.items()}
