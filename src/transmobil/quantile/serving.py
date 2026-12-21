"""Service des modèles quantiles entraînés (rôle A) pour l'API, la calibration et l'agent.

Interface commune ``predict_quantiles(df) -> DataFrame[q05 … q95]`` — la même que le modèle de
référence de B — pour que l'agent, la calibration et l'API utilisent indifféremment l'un ou
l'autre. ``explain`` renvoie les contributions SHAP sur q50, regroupées par variable d'origine
(les colonnes d'un encodage one-hot sont additionnées : « ligne », « météo »…).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from transmobil import ARTIFACTS
from transmobil.data.dataset import normalize_categories
from transmobil.data.pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

FEATURE_LABELS = {
    "n_stops": "Nombre d'arrêts",
    "distance_km": "Distance",
    "hour": "Heure de départ",
    "hour_sin": "Heure de départ",
    "hour_cos": "Heure de départ",
    "dayofweek": "Jour de la semaine",
    "is_weekend": "Jour de la semaine",
    "is_peak_hour": "Heure de pointe",
    "traffic_index": "Indice de trafic",
    "traffic_missing": "Indice de trafic",
    "driver_experience_y": "Ancienneté du chauffeur",
    "vehicle_age_y": "Âge du véhicule",
    "line_id": "Ligne",
    "mode": "Mode",
    "origin_stop": "Arrêt de départ",
    "dest_stop": "Arrêt d'arrivée",
    "weather": "Météo",
    "event": "Événement",
    "mode_peak_interaction": "Heure de pointe",
}


class QuantileModelAdapter:
    def __init__(self, name: str, model: Any, preprocessor: Any) -> None:
        self.name = name
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = list(preprocessor.get_feature_names_out())
        self._explainer: Any = None
        self._explainer_lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_explainer"], state["_explainer_lock"] = None, None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._explainer_lock = threading.Lock()

    def _get_explainer(self) -> Any:
        # L'import de shap et la construction de l'explicateur coûtent ~20 s à froid, puis ~0,1 s par
        # explication : on les fait une seule fois, sous verrou, idéalement en arrière-plan au démarrage.
        with self._explainer_lock:
            if self._explainer is None:
                import shap

                self._explainer = shap.TreeExplainer(self.model.models[0.50])
        return self._explainer

    def warm_up(self) -> threading.Thread | None:
        """Prépare SHAP dans un fil d'exécution séparé (démarrage de l'API non bloqué)."""
        if self.name != "lgbm":
            return None
        thread = threading.Thread(target=self._get_explainer, name="shap-warm-up", daemon=True)
        thread.start()
        return thread

    @classmethod
    def load(cls, name: str = "lgbm", directory: Path = ARTIFACTS) -> QuantileModelAdapter:
        files = {"lgbm": "lgbm_quantile.joblib", "quantreg": "quantreg.joblib", "third": "qrf_quantile.joblib"}
        model = joblib.load(directory / files[name])
        preprocessor = joblib.load(directory / "preprocessor.joblib")
        return cls(name, model, preprocessor)

    @staticmethod
    def available(name: str = "lgbm", directory: Path = ARTIFACTS) -> bool:
        files = {"lgbm": "lgbm_quantile.joblib", "quantreg": "quantreg.joblib", "third": "qrf_quantile.joblib"}
        return (directory / files.get(name, "?")).exists() and (directory / "preprocessor.joblib").exists()

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = normalize_categories(df).drop(columns=["arrival_ts"], errors="ignore")
        for col in ("line_id", "origin_stop", "dest_stop"):
            frame[col] = frame[col].astype(str).str.upper()
        return build_features(frame)

    def _matrix(self, feat: pd.DataFrame) -> pd.DataFrame:
        x = self.preprocessor.transform(feat[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
        return pd.DataFrame(x, columns=self.feature_names, index=feat.index)

    def predict_quantiles(self, df: pd.DataFrame) -> pd.DataFrame:
        feat = self._features(df)
        preds, _ = self.model.predict(feat if self.name == "quantreg" else self._matrix(feat), fix_crossing=True)
        return preds.set_axis(df.index)

    def explain(self, df_row: pd.DataFrame, top: int = 5) -> list[dict[str, float | str]]:
        """Contributions SHAP (minutes) sur q50, regroupées par variable d'origine."""
        if self.name != "lgbm":
            raise NotImplementedError("SHAP disponible pour le modèle LightGBM")
        feat = self._features(df_row)
        values = np.asarray(self._get_explainer().shap_values(self._matrix(feat)))[0]
        raw = feat.iloc[0]
        grouped: dict[str, float] = {}
        for name, value in zip(self.feature_names, values, strict=True):
            original = _original_feature(name)
            label = FEATURE_LABELS.get(original, original)
            grouped[label] = grouped.get(label, 0.0) + float(value)
        detail = {
            "Ligne": raw["line_id"],
            "Mode": raw["mode"],
            "Météo": raw["weather"],
            "Événement": raw["event"],
            "Heure de départ": f"{int(raw['hour']):02d}h",
            "Distance": f"{raw['distance_km']} km",
            "Nombre d'arrêts": str(int(raw["n_stops"])),
            "Indice de trafic": "absent" if pd.isna(raw["traffic_index"]) else f"{raw['traffic_index']:.2f}",
        }
        ranked = sorted(grouped.items(), key=lambda kv: -abs(kv[1]))[:top]
        return [
            {"factor": f"{label} ({detail[label]})" if label in detail else label, "effect_min": round(v, 2)}
            for label, v in ranked
        ]


def _original_feature(encoded: str) -> str:
    """``num__distance_km`` → distance_km ; ``cat__line_id_L01`` → line_id."""
    name = encoded.split("__", 1)[-1]
    for cat in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        if name == cat or name.startswith(cat + "_"):
            return cat
    return name
