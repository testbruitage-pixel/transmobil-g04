"""EF1.1 / T08 — Baselines (rôle B).

* Prédiction ponctuelle : moyenne historique de la durée par ligne × tranche horaire.
* Intervalle naïf : ± 1,645 σ, σ étant l'écart-type global des résidus d'entraînement
  (1,645 = quantile 95 % de la loi normale : intervalle à 90 % *si* les résidus étaient
  gaussiens et homoscédastiques, ce qu'ils ne sont pas — c'est tout l'objet du projet).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Z_90 = 1.645

TIME_SLOTS: tuple[tuple[str, int, int], ...] = (
    ("matin_tot", 5, 7),
    ("pointe_matin", 7, 10),
    ("journee", 10, 17),
    ("pointe_soir", 17, 20),
    ("soiree", 20, 24),
)


def time_slot(departure_ts: pd.Series) -> pd.Series:
    hours = pd.to_datetime(departure_ts).dt.hour
    labels = pd.Series("nuit", index=departure_ts.index, dtype=object)
    for name, start, end in TIME_SLOTS:
        labels[(hours >= start) & (hours < end)] = name
    return labels


class LineSlotMeanBaseline:
    """Moyenne historique par (ligne, tranche horaire), repli sur la moyenne de la ligne puis globale."""

    def fit(self, df: pd.DataFrame, y: pd.Series | np.ndarray) -> LineSlotMeanBaseline:
        frame = pd.DataFrame({"line": df["line_id"].to_numpy(), "slot": time_slot(df["departure_ts"]).to_numpy()})
        frame["y"] = np.asarray(y, dtype=float)
        self.table_ = frame.groupby(["line", "slot"])["y"].mean().to_dict()
        self.line_mean_ = frame.groupby("line")["y"].mean().to_dict()
        self.global_mean_ = float(frame["y"].mean())
        residuals = frame["y"].to_numpy() - self.predict(df)
        self.sigma_ = float(np.std(residuals, ddof=1))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        lines = df["line_id"].to_numpy()
        slots = time_slot(df["departure_ts"]).to_numpy()
        return np.array(
            [
                self.table_.get((ln, sl), self.line_mean_.get(ln, self.global_mean_))
                for ln, sl in zip(lines, slots, strict=True)
            ],
            dtype=float,
        )

    def predict_interval(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        center = self.predict(df)
        half = Z_90 * self.sigma_
        return np.maximum(center - half, 0.0), center + half
