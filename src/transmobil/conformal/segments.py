"""Définition des segments de calibration : mode × heure de pointe × météo (EF2.3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from transmobil.conformal.config import load_config

SEGMENT_FACTORS = ("mode", "peak", "weather", "rain")


def is_peak(hours: pd.Series | np.ndarray, cfg: dict[str, Any] | None = None) -> np.ndarray:
    cfg = cfg or load_config()
    h = np.asarray(hours)
    (m0, m1), (e0, e1) = cfg["peak_hours"]["morning"], cfg["peak_hours"]["evening"]
    return ((h >= m0) & (h < m1)) | ((h >= e0) & (h < e1))


def segment_frame(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Facteurs de segmentation lisibles, calculés uniquement à partir de variables connues au départ."""
    hours = pd.to_datetime(df["departure_ts"]).dt.hour
    peak = np.where(is_peak(hours, cfg), "pointe", "creuse")
    weather = df["weather"].astype(str).to_numpy()
    rain = np.where(weather == "sec", "sec", "pluie")
    return pd.DataFrame(
        {"mode": df["mode"].astype(str).to_numpy(), "peak": peak, "weather": weather, "rain": rain},
        index=df.index,
    )


def segment_key(frame: pd.DataFrame, factors: list[str] | tuple[str, ...]) -> pd.Series:
    """Clé texte « bus|pointe|forte_pluie » ; la liste vide donne le segment global « * »."""
    if not factors:
        return pd.Series("*", index=frame.index)
    key = frame[factors[0]].astype(str)
    for f in factors[1:]:
        key = key + "|" + frame[f].astype(str)
    return key
