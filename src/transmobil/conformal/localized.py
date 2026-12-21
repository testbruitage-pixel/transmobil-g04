"""Bonus — CQR localisée : prédiction conforme conditionnelle locale par similarité.

Au lieu d'une correction Q̂ unique (CQR) ou par segment discret (Mondrian), chaque trajet
reçoit une correction calculée sur ses K voisins de calibration les plus semblables
(heure, mode, météo, trafic, distance, largeur de l'intervalle quantile brut) :

    Q̂(x) = E_(⌈(K+1)(1−α)⌉) parmi les scores des K plus proches voisins de x

C'est la prédiction conforme pondérée de Tibshirani et al. (2019) avec un noyau boîte
adaptatif (poids 1 pour les K voisins, 0 ailleurs), proche de la *Localized Conformal
Prediction* de Guan (2023). La garantie marginale exacte devient approchée, en échange
d'une couverture conditionnelle bien meilleure dans les zones hétérogènes (heure de pointe
sous la pluie, minibus).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from transmobil.conformal.base import IntervalArrays
from transmobil.conformal.cqr import cqr_scores

MODES = ("brt", "bus", "minibus")
WEATHER_LEVEL = {"sec": 0.0, "pluie_legere": 1.0, "forte_pluie": 2.0}


def similarity_features(df: pd.DataFrame, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    hours = pd.to_datetime(df["departure_ts"])
    h = hours.dt.hour.to_numpy() + hours.dt.minute.to_numpy() / 60.0
    traffic = df["traffic_index"].to_numpy(dtype=float)
    missing = np.isnan(traffic).astype(float)
    traffic = np.where(np.isnan(traffic), 0.42, traffic)
    cols = [
        np.sin(2 * np.pi * h / 24.0),
        np.cos(2 * np.pi * h / 24.0),
        *[3.0 * (df["mode"].to_numpy() == m) for m in MODES],  # le mode domine la similarité
        df["weather"].map(WEATHER_LEVEL).fillna(0.0).to_numpy(dtype=float),
        2.0 * traffic,
        missing,
        np.log1p(df["distance_km"].to_numpy(dtype=float)),
        np.log1p(np.maximum(np.asarray(q_hi, float) - np.asarray(q_lo, float), 0.0)),
    ]
    return np.column_stack(cols)


class LocalizedCQR:
    def __init__(self, alpha: float = 0.10, n_neighbors: int = 1500) -> None:
        self.alpha = alpha
        self.k = n_neighbors

    def fit(self, df_cal: pd.DataFrame, y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> LocalizedCQR:
        x = similarity_features(df_cal, q_lo, q_hi)
        self.mean_, self.std_ = x.mean(axis=0), x.std(axis=0) + 1e-9
        self.scores_ = cqr_scores(y, q_lo, q_hi)
        self.k_ = min(self.k, self.scores_.size)
        self.nn_ = NearestNeighbors(n_neighbors=self.k_).fit((x - self.mean_) / self.std_)
        return self

    def qhat_for(self, df: pd.DataFrame, q_lo: np.ndarray, q_hi: np.ndarray, batch: int = 4000) -> np.ndarray:
        x = (similarity_features(df, q_lo, q_hi) - self.mean_) / self.std_
        rank = int(np.ceil((self.k_ + 1) * (1 - self.alpha) - 1e-9))
        out = np.empty(x.shape[0])
        for start in range(0, x.shape[0], batch):
            _, idx = self.nn_.kneighbors(x[start : start + batch])
            neigh = self.scores_[idx]
            if rank > self.k_:
                out[start : start + batch] = neigh.max(axis=1)
            else:
                out[start : start + batch] = np.partition(neigh, rank - 1, axis=1)[:, rank - 1]
        return out

    def predict(self, df: pd.DataFrame, q_lo: np.ndarray, q_hi: np.ndarray) -> IntervalArrays:
        q = self.qhat_for(df, q_lo, q_hi)
        return IntervalArrays(np.asarray(q_lo, float) - q, np.asarray(q_hi, float) + q).clip_lower()
