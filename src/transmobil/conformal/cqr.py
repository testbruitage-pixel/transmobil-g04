"""EF2.2 — Conformalized Quantile Regression (Romano, Patterson, Candès, 2019).

Score (annexe B) : E_i = max(q̂_{α/2}(X_i) − Y_i, Y_i − q̂_{1−α/2}(X_i))
Intervalle      : C(x) = [q̂_{α/2}(x) − Q̂, q̂_{1−α/2}(x) + Q̂],  Q̂ = E_(⌈(n+1)(1−α)⌉)

Le score est négatif quand Y tombe strictement à l'intérieur : la CQR peut donc aussi
*rétrécir* un intervalle quantile trop prudent.

On fournit aussi la version unilatérale (borne haute seule) utilisée par l'outil
``latest_departure`` : E_i = Y_i − q̂_τ(X_i), garantie P(Y ≤ q̂_τ(X) + Q̂) ≥ 1 − α.
"""

from __future__ import annotations

import numpy as np

from transmobil.conformal.base import IntervalArrays, conformal_quantile


def cqr_scores(y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    y_ = np.asarray(y, dtype=float)
    return np.maximum(np.asarray(q_lo, dtype=float) - y_, y_ - np.asarray(q_hi, dtype=float))


class CQR:
    """CQR symétrique (une seule correction Q̂ pour les deux bornes)."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.scores_: np.ndarray | None = None
        self.qhat_: float | None = None

    def fit(self, y_cal: np.ndarray, q_lo_cal: np.ndarray, q_hi_cal: np.ndarray) -> CQR:
        self.scores_ = cqr_scores(y_cal, q_lo_cal, q_hi_cal)
        self.qhat_ = conformal_quantile(self.scores_, self.alpha)
        return self

    def qhat(self, alpha: float | None = None) -> float:
        if self.scores_ is None or self.qhat_ is None:
            raise RuntimeError("appeler fit() avant predict()")
        return self.qhat_ if alpha is None else conformal_quantile(self.scores_, alpha)

    def predict(self, q_lo: np.ndarray, q_hi: np.ndarray, alpha: float | None = None) -> IntervalArrays:
        q = self.qhat(alpha)
        return IntervalArrays(np.asarray(q_lo, float) - q, np.asarray(q_hi, float) + q).clip_lower()


class UpperCQR:
    """Borne supérieure conforme unilatérale : P(Y ≤ q̂_τ(X) + Q̂) ≥ 1 − α."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.scores_: np.ndarray | None = None
        self.qhat_: float | None = None

    def fit(self, y_cal: np.ndarray, q_hi_cal: np.ndarray) -> UpperCQR:
        self.scores_ = np.asarray(y_cal, float) - np.asarray(q_hi_cal, float)
        self.qhat_ = conformal_quantile(self.scores_, self.alpha)
        return self

    def predict(self, q_hi: np.ndarray) -> np.ndarray:
        if self.qhat_ is None:
            raise RuntimeError("appeler fit() avant predict()")
        return np.asarray(q_hi, float) + self.qhat_
