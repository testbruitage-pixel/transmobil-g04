"""Briques communes de la prédiction conforme (implémentation maison, sans MAPIE).

Notations : n points de calibration, scores de non-conformité E_1..E_n, niveau d'erreur α.
Le quantile conforme est la k-ième plus petite valeur avec k = ⌈(n + 1)(1 − α)⌉ ; si k > n,
l'intervalle doit être infini pour garantir la couverture (on renvoie +∞).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def conformal_rank(n: int, alpha: float) -> int:
    """Rang k = ⌈(n + 1)(1 − α)⌉ du quantile conforme (1-indexé)."""
    if n <= 0:
        raise ValueError("il faut au moins un score de calibration")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha doit être dans ]0, 1[")
    # Petite tolérance pour éviter qu'un produit flottant 900.0000000001 ne monte d'un rang.
    return math.ceil((n + 1) * (1.0 - alpha) - 1e-9)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Quantile conforme Q̂ = E_(k) ; +∞ si k > n."""
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    k = conformal_rank(s.size, alpha)
    if k > s.size:
        return math.inf
    return float(np.partition(s, k - 1)[k - 1])


def conformal_quantile_sorted(sorted_scores: np.ndarray, alpha: float, cap: float | None = None) -> float:
    """Version O(1) sur scores déjà triés, utilisée dans les boucles en ligne (ACI).

    ``alpha`` peut sortir de ]0, 1[ dans l'ACI : α ≤ 0 donne l'intervalle « tout » (borné par
    ``cap`` s'il est fourni), α ≥ 1 l'intervalle vide (score −∞ ramené au plus petit score).
    """
    n = sorted_scores.size
    if alpha <= 0.0:
        return math.inf if cap is None else cap
    if alpha >= 1.0:
        return float(sorted_scores[0]) if n else 0.0
    k = math.ceil((n + 1) * (1.0 - alpha) - 1e-9)
    if k > n:
        return math.inf if cap is None else cap
    return float(sorted_scores[max(k, 1) - 1])


def weighted_conformal_quantile(scores: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    """Quantile conforme pondéré (Tibshirani et al., 2019) avec masse du point test en +∞.

    Les poids sont normalisés avec un poids test w_{n+1} égal au poids maximal, ce qui
    correspond à la prédiction conforme localisée à noyau boîte.
    """
    s = np.asarray(scores, dtype=float)
    w = np.asarray(weights, dtype=float)
    if s.shape != w.shape or s.size == 0:
        raise ValueError("scores et poids incohérents")
    order = np.argsort(s)
    s, w = s[order], w[order]
    w_test = w.max()
    p = w / (w.sum() + w_test)
    cum = np.cumsum(p)
    idx = int(np.searchsorted(cum, 1.0 - alpha - 1e-12))
    return math.inf if idx >= s.size else float(s[idx])


@dataclass(frozen=True)
class IntervalArrays:
    """Intervalle prédit pour un lot de points."""

    lower: np.ndarray
    upper: np.ndarray

    @property
    def width(self) -> np.ndarray:
        return self.upper - self.lower

    def clip_lower(self, minimum: float = 0.0) -> IntervalArrays:
        """Une durée est positive : remonter la borne basse à 0 ne retire aucune couverture."""
        return IntervalArrays(np.maximum(self.lower, minimum), self.upper)
