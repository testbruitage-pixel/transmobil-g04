"""EF2.1 — Split conformal sur résidus absolus autour de q50 (largeur constante, référence).

Score : E_i = |Y_i − q̂50(X_i)| ; intervalle : [q̂50(x) − Q̂, q̂50(x) + Q̂].
"""

from __future__ import annotations

import numpy as np

from transmobil.conformal.base import IntervalArrays, conformal_quantile


class SplitConformal:
    """Split conformal « absolu » autour d'une prédiction ponctuelle."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.scores_: np.ndarray | None = None
        self.qhat_: float | None = None

    @staticmethod
    def scores(y: np.ndarray, q50: np.ndarray) -> np.ndarray:
        return np.abs(np.asarray(y, dtype=float) - np.asarray(q50, dtype=float))

    def fit(self, y_cal: np.ndarray, q50_cal: np.ndarray) -> SplitConformal:
        self.scores_ = self.scores(y_cal, q50_cal)
        self.qhat_ = conformal_quantile(self.scores_, self.alpha)
        return self

    def qhat(self, alpha: float | None = None) -> float:
        if self.scores_ is None or self.qhat_ is None:
            raise RuntimeError("appeler fit() avant predict()")
        return self.qhat_ if alpha is None else conformal_quantile(self.scores_, alpha)

    def predict(self, q50: np.ndarray, alpha: float | None = None) -> IntervalArrays:
        q = self.qhat(alpha)
        center = np.asarray(q50, dtype=float)
        return IntervalArrays(center - q, center + q).clip_lower()
