"""Modèle quantile de référence du rôle B — substitut en attendant les modèles de l'étudiante A.

La calibration conforme ne dépend que des quantiles prédits ; pour développer, tester et
démontrer la chaîne de B avant la livraison des modèles d'A (QuantReg, LightGBM, 3e modèle),
on utilise ce modèle volontairement simple, *non concurrent* des modèles d'A :

    q̂_τ(x) = allure_médiane(ligne, tranche) × distance × Q_τ(rapport | cellule)

* allure médiane = minutes par km, par ligne et tranche horaire (entraînement uniquement) ;
* rapport = durée / prédiction de base, dont on prend les quantiles empiriques par cellule
  (mode × tranche × météo × événement × classe de trafic, trafic manquant = classe à part
  car son absence est informative : capteurs en panne sous la pluie).

Les quantiles d'une même distribution empirique sont croissants : aucun croisement.
Dès que les prédictions d'A existent (``artifacts/quantile/<modele>_<split>.parquet``),
le pipeline de calibration les utilise à la place (voir ``quantile_source.py``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from transmobil import QUANTILE_COLUMNS, QUANTILE_LEVELS
from transmobil.quantile.baseline import time_slot

TRAFFIC_BINS = (-0.01, 0.25, 0.45, 0.65, 1.01)
MIN_CELL = 150


def _traffic_class(traffic: pd.Series) -> np.ndarray:
    cls = pd.cut(traffic, bins=TRAFFIC_BINS, labels=["t1", "t2", "t3", "t4"]).astype(object)
    return np.where(traffic.isna(), "na", cls).astype(str)


def _cells(df: pd.DataFrame) -> pd.DataFrame:
    event = np.where(df["event"].astype(str) == "aucun", "aucun", df["event"].astype(str))
    return pd.DataFrame(
        {
            "mode": df["mode"].astype(str).to_numpy(),
            "slot": time_slot(df["departure_ts"]).to_numpy(),
            "weather": df["weather"].astype(str).to_numpy(),
            "event": event,
            "traffic": _traffic_class(df["traffic_index"]),
        }
    )


HIERARCHY: tuple[tuple[str, ...], ...] = (
    ("mode", "slot", "weather", "event", "traffic"),
    ("mode", "slot", "weather", "traffic"),
    ("mode", "slot", "traffic"),
    ("mode", "slot"),
    ("mode",),
)


class ReferenceQuantileModel:
    """Quantiles conditionnels empiriques multiplicatifs (aucun paramètre appris par gradient)."""

    name = "reference_b"

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray) -> ReferenceQuantileModel:
        y_ = np.asarray(y, dtype=float)
        dist = df["distance_km"].to_numpy(dtype=float)
        pace = pd.DataFrame({"line": df["line_id"].to_numpy(), "slot": time_slot(df["departure_ts"]).to_numpy()})
        pace["pace"] = y_ / np.maximum(dist, 0.1)
        self.pace_ = pace.groupby(["line", "slot"])["pace"].median().to_dict()
        self.line_pace_ = pace.groupby("line")["pace"].median().to_dict()
        self.global_pace_ = float(pace["pace"].median())

        ratio = y_ / self._base(df)
        cells = _cells(df)
        self.tables_: list[dict[tuple[str, ...], np.ndarray]] = []
        for level in HIERARCHY:
            grouped = pd.DataFrame({"r": ratio}).join(cells[list(level)]).groupby(list(level))["r"]
            sizes = grouped.size()
            qs = grouped.quantile(list(QUANTILE_LEVELS)).unstack()
            qs = qs[sizes.reindex(qs.index) >= MIN_CELL]
            self.tables_.append({(k if isinstance(k, tuple) else (k,)): v.to_numpy() for k, v in qs.iterrows()})
        self.global_ratio_q_ = np.quantile(ratio, QUANTILE_LEVELS)
        return self

    def _base(self, df: pd.DataFrame) -> np.ndarray:
        lines = df["line_id"].to_numpy()
        slots = time_slot(df["departure_ts"]).to_numpy()
        pace = np.array(
            [
                self.pace_.get((ln, sl), self.line_pace_.get(ln, self.global_pace_))
                for ln, sl in zip(lines, slots, strict=True)
            ]
        )
        return pace * np.maximum(df["distance_km"].to_numpy(dtype=float), 0.1)

    def predict_quantiles(self, df: pd.DataFrame) -> pd.DataFrame:
        base = self._base(df)
        cells = _cells(df)
        ratios = np.tile(self.global_ratio_q_, (len(df), 1))
        filled = np.zeros(len(df), dtype=bool)
        for level, table in zip(HIERARCHY, self.tables_, strict=True):
            if filled.all():
                break
            keys = list(cells[list(level)].itertuples(index=False, name=None))
            for i in np.flatnonzero(~filled):
                row = table.get(keys[i])
                if row is not None:
                    ratios[i] = row
                    filled[i] = True
        q = base[:, None] * ratios
        return pd.DataFrame(np.sort(q, axis=1), columns=list(QUANTILE_COLUMNS), index=df.index)
