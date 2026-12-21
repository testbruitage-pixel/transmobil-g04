"""EF2.5 — Vérification de l'implémentation maison contre MAPIE (comparaison uniquement).

MAPIE (≥ 1.0) attend des estimateurs scikit-learn. Les quantiles étant déjà prédits, on les
passe comme colonnes de X et on enveloppe chaque colonne dans un estimateur « pré-entraîné »
qui la renvoie telle quelle : les deux implémentations calibrent alors exactement les mêmes
prédictions et l'écart de couverture ne mesure que la mécanique conforme.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from transmobil.conformal.cqr import CQR
from transmobil.conformal.split import SplitConformal
from transmobil.metrics import coverage, mean_width


class ColumnPredictor(RegressorMixin, BaseEstimator):
    """Estimateur trivial : prédit la colonne ``col`` de X (déjà pré-entraîné)."""

    def __init__(self, col: int = 0) -> None:
        self.col = col

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> ColumnPredictor:
        self.n_features_in_ = np.asarray(X).shape[1]
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float)[:, self.col]


def compare_with_mapie(
    y_cal: np.ndarray,
    q_cal: dict[str, np.ndarray],
    y_test: np.ndarray,
    q_test: dict[str, np.ndarray],
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Compare split conformal et CQR maison avec MAPIE ; renvoie les écarts en points."""
    from mapie.regression import ConformalizedQuantileRegressor, SplitConformalRegressor

    x_cal = np.column_stack([q_cal["q05"], q_cal["q95"], q_cal["q50"]])
    x_test = np.column_stack([q_test["q05"], q_test["q95"], q_test["q50"]])
    out: dict[str, Any] = {}

    # Split conformal (résidus absolus autour de q50)
    median = ColumnPredictor(2).fit(x_cal)
    split_mapie = SplitConformalRegressor(median, confidence_level=1 - alpha, prefit=True)
    split_mapie.conformalize(x_cal, y_cal)
    _, pis = split_mapie.predict_interval(x_test)
    lo_m, hi_m = np.maximum(pis[:, 0, 0], 0.0), pis[:, 1, 0]
    ours = SplitConformal(alpha).fit(y_cal, q_cal["q50"]).predict(q_test["q50"])
    out["split"] = _row(y_test, ours.lower, ours.upper, lo_m, hi_m)

    # CQR (estimateurs bas, haut, médian dans l'ordre attendu par MAPIE)
    estimators = [ColumnPredictor(0).fit(x_cal), ColumnPredictor(1).fit(x_cal), ColumnPredictor(2).fit(x_cal)]
    cqr_mapie = ConformalizedQuantileRegressor(estimators, confidence_level=1 - alpha, prefit=True)
    cqr_mapie.conformalize(x_cal, y_cal)
    _, pis = cqr_mapie.predict_interval(x_test, symmetric_correction=True)
    lo_m, hi_m = np.maximum(pis[:, 0, 0], 0.0), pis[:, 1, 0]
    ours_cqr = CQR(alpha).fit(y_cal, q_cal["q05"], q_cal["q95"]).predict(q_test["q05"], q_test["q95"])
    out["cqr"] = _row(y_test, ours_cqr.lower, ours_cqr.upper, lo_m, hi_m)
    out["max_coverage_gap_points"] = round(max(out["split"]["gap_points"], out["cqr"]["gap_points"]), 4)
    return out


def _row(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, lo_m: np.ndarray, hi_m: np.ndarray) -> dict[str, float]:
    c_ours, c_mapie = coverage(y, lo, hi), coverage(y, lo_m, hi_m)
    return {
        "coverage_ours": round(c_ours, 6),
        "coverage_mapie": round(c_mapie, 6),
        "gap_points": round(abs(c_ours - c_mapie) * 100, 4),
        "width_ours": round(mean_width(lo, hi), 4),
        "width_mapie": round(mean_width(lo_m, hi_m), 4),
        "max_bound_diff": round(float(max(np.abs(lo - lo_m).max(), np.abs(hi - hi_m).max())), 6),
    }
