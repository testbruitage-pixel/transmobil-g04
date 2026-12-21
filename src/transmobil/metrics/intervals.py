"""Métriques d'évaluation probabiliste (T09 — rôle B).

Toutes les fonctions acceptent des tableaux de même longueur et renvoient des flottants Python
pour être sérialisables directement dans ``metrics.json``.

Formules (cahier des charges, annexes A et C) :

* perte pinball  L_τ(y, q) = max(τ (y − q), (τ − 1)(y − q))
* score de Winkler W_α(l, u; y) = (u − l) + 2/α (l − y) 1{y < l} + 2/α (y − u) 1{y > u}
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
import pandas as pd

ArrayLike: TypeAlias = Sequence[float] | np.ndarray | pd.Series


def _arr(x: ArrayLike) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _check_same_length(*arrays: np.ndarray) -> None:
    sizes = {a.shape[0] for a in arrays}
    if len(sizes) != 1:
        raise ValueError(f"tableaux de longueurs différentes : {sorted(sizes)}")
    if sizes == {0}:
        raise ValueError("tableaux vides")


def covered(y: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> np.ndarray:
    """Indicateur booléen l ≤ y ≤ u (bornes incluses)."""
    y_, lo, up = _arr(y), _arr(lower), _arr(upper)
    _check_same_length(y_, lo, up)
    return (y_ >= lo) & (y_ <= up)


def coverage(y: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Couverture empirique marginale : proportion des y dans [l, u]."""
    return float(covered(y, lower, upper).mean())


def mean_width(lower: ArrayLike, upper: ArrayLike) -> float:
    """Largeur moyenne des intervalles (minutes)."""
    lo, up = _arr(lower), _arr(upper)
    _check_same_length(lo, up)
    return float(np.mean(up - lo))


def winkler_scores(y: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float) -> np.ndarray:
    """Interval score de Winkler point par point (plus petit = meilleur)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha doit être dans ]0, 1[")
    y_, lo, up = _arr(y), _arr(lower), _arr(upper)
    _check_same_length(y_, lo, up)
    below = np.clip(lo - y_, 0.0, None)
    above = np.clip(y_ - up, 0.0, None)
    return (up - lo) + (2.0 / alpha) * below + (2.0 / alpha) * above


def winkler(y: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float) -> float:
    """Interval score de Winkler moyen."""
    return float(np.mean(winkler_scores(y, lower, upper, alpha)))


def pinball_loss(y: ArrayLike, q_pred: ArrayLike, tau: float) -> float:
    """Perte pinball moyenne au niveau τ."""
    if not 0.0 < tau < 1.0:
        raise ValueError("tau doit être dans ]0, 1[")
    y_, q = _arr(y), _arr(q_pred)
    _check_same_length(y_, q)
    diff = y_ - q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def pinball_mean(y: ArrayLike, quantiles: pd.DataFrame | dict[float, ArrayLike]) -> float:
    """Moyenne des pertes pinball sur plusieurs niveaux.

    ``quantiles`` est un dict {τ: prédictions} ou un DataFrame dont les colonnes sont
    nommées ``q05``, ``q10``… (le niveau est lu dans le nom).
    """
    if isinstance(quantiles, pd.DataFrame):
        items = {int(c[1:]) / 100.0: quantiles[c].to_numpy() for c in quantiles.columns}
    else:
        items = dict(quantiles)
    if not items:
        raise ValueError("aucun quantile fourni")
    return float(np.mean([pinball_loss(y, q, tau) for tau, q in items.items()]))


def crossing_rate(quantiles: pd.DataFrame | np.ndarray) -> float:
    """Proportion de lignes où les quantiles ne sont pas croissants (colonnes triées par niveau)."""
    q = np.asarray(quantiles, dtype=float)
    if q.ndim != 2 or q.shape[1] < 2:
        raise ValueError("il faut une matrice n × k avec k ≥ 2")
    return float(np.mean(np.any(np.diff(q, axis=1) < 0, axis=1)))


def coverage_by_segment(
    y: ArrayLike, lower: ArrayLike, upper: ArrayLike, segments: ArrayLike | Sequence[str]
) -> pd.DataFrame:
    """Couverture conditionnelle par segment : n, couverture et largeur par groupe."""
    cov = covered(y, lower, upper)
    width = _arr(upper) - _arr(lower)
    seg = np.asarray(segments)
    if seg.shape[0] != cov.shape[0]:
        raise ValueError("segments de longueur incorrecte")
    frame = pd.DataFrame({"segment": seg, "covered": cov, "width": width})
    out = frame.groupby("segment", observed=True).agg(
        n=("covered", "size"), coverage=("covered", "mean"), mean_width=("width", "mean")
    )
    return out.sort_values("coverage")


def worst_segment_coverage(
    y: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    segments: ArrayLike | Sequence[str],
    min_size: int = 1,
) -> float:
    """Pire couverture parmi les segments d'au moins ``min_size`` observations."""
    table = coverage_by_segment(y, lower, upper, segments)
    table = table[table["n"] >= min_size]
    if table.empty:
        raise ValueError("aucun segment n'atteint la taille minimale")
    return float(table["coverage"].min())


def rolling_coverage(
    timestamps: ArrayLike | pd.Series,
    is_covered: ArrayLike,
    window: str = "7D",
    min_periods: int = 1,
) -> pd.Series:
    """Couverture glissante dans le temps (fenêtre calendaire, par défaut 7 jours).

    La série renvoyée est indexée par horodatage ; la valeur au temps t est la couverture des
    observations de ]t − fenêtre, t].
    """
    ts = pd.to_datetime(pd.Series(timestamps)).reset_index(drop=True)
    cov = pd.Series(np.asarray(is_covered, dtype=float))
    if ts.shape[0] != cov.shape[0]:
        raise ValueError("timestamps et indicateurs de longueurs différentes")
    s = pd.Series(cov.to_numpy(), index=pd.DatetimeIndex(ts)).sort_index()
    return s.rolling(window, min_periods=min_periods).mean()


def rolling_min_coverage(
    timestamps: ArrayLike | pd.Series, is_covered: ArrayLike, window: str = "7D", warmup: str | None = None
) -> float:
    """Minimum de la couverture glissante, évalué une fois la première fenêtre complète.

    ``warmup`` (par défaut égal à la fenêtre) évite de juger la couverture sur les quelques
    premières observations, où une moyenne glissante n'a pas de sens.
    """
    roll = rolling_coverage(timestamps, is_covered, window=window)
    start = roll.index.min() + pd.Timedelta(warmup or window)
    tail = roll[roll.index >= start]
    if tail.empty:
        tail = roll
    return float(tail.min())


def interval_report(y: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float) -> dict[str, float]:
    """Bloc standard ``{"coverage", "mean_width", "winkler"}`` de ``metrics.json``."""
    return {
        "coverage": round(coverage(y, lower, upper), 6),
        "mean_width": round(mean_width(lower, upper), 6),
        "winkler": round(winkler(y, lower, upper, alpha), 6),
    }
