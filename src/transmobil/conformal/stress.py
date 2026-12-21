"""Flux de dérive pour éprouver l'ACI avant l'arrivée du test caché (rôle B).

Ce n'est pas le simulateur du projet (T05, rôle A) : c'est une perturbation contrôlée du flux de
validation de septembre, qui reproduit la dérive annoncée par le cahier des charges :

* à partir de ``start``, une nouvelle ligne BRT réduit de 20 % la durée de trois lignes
  concurrentes et en augmente la variance (bruit log-normal multiplicatif) ;
* deux journées de grand événement (type Magal) allongent toutes les durées.

Les variables explicatives ne changent pas : le modèle ne « voit » pas la dérive, exactement
comme en production. Seule la cible observée bouge.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from transmobil.conformal.config import load_config


def apply_drift(df: pd.DataFrame, y: np.ndarray, cfg: dict[str, Any] | None = None) -> np.ndarray:
    cfg = (cfg or load_config())["drift_stress"]
    rng = np.random.default_rng(load_config()["seed"])
    y_new = np.asarray(y, dtype=float).copy()
    ts = pd.to_datetime(df["departure_ts"]).to_numpy()
    after = ts >= np.datetime64(cfg["start"])
    lines = df["line_id"].isin(cfg["lines"]).to_numpy()
    hit = after & lines
    noise = rng.lognormal(mean=-0.5 * cfg["noise_sigma"] ** 2, sigma=cfg["noise_sigma"], size=hit.sum())
    y_new[hit] = y_new[hit] * cfg["duration_factor"] * noise
    days = pd.to_datetime(df["departure_ts"]).dt.strftime("%Y-%m-%d").to_numpy()
    surge = np.isin(days, cfg["surge_days"])
    y_new[surge] *= cfg["surge_factor"]
    return np.maximum(y_new, 1.0)
