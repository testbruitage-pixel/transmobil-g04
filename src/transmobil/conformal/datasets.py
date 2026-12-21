"""Accès aux données pour la calibration (rôle B).

Le découpage temporel officiel (T07) appartient à l'étudiante A dans ``transmobil.data``.
Ce module délègue à son implémentation, qui applique la règle imposée par le cahier des
charges : mois 1–7 entraînement, 8 calibration, 9
validation. **Jamais de découpage aléatoire** (la couverture du test caché serait notée 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from transmobil import DATA_RAW

TRIPS_FILE = "transmobil_trips_2025_01_09.parquet"
LEAKAGE_COLUMNS = ("arrival_ts",)  # calculée à partir de la cible : interdite comme variable


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    calib: pd.DataFrame
    valid: pd.DataFrame


def load_trips(path: Path | None = None) -> pd.DataFrame:
    path = path or DATA_RAW / TRIPS_FILE
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    df["departure_ts"] = pd.to_datetime(df["departure_ts"])
    df = df.drop(columns=[c for c in LEAKAGE_COLUMNS if c in df.columns])
    return df.sort_values("departure_ts", kind="stable").reset_index(drop=True)


def temporal_split(df: pd.DataFrame) -> Splits:
    """Découpage officiel de l'étudiante A (``transmobil.data.pipeline.temporal_split``)."""
    from transmobil.data.pipeline import temporal_split as official

    parts = official(df)
    return Splits(parts["train"], parts["calib"], parts["val"])


def load_lines() -> pd.DataFrame:
    return pd.read_csv(DATA_RAW / "lines.csv")


def load_stops() -> pd.DataFrame:
    return pd.read_csv(DATA_RAW / "stops.csv")


def load_calendar() -> pd.DataFrame:
    cal = pd.read_csv(DATA_RAW / "calendar_2025_01_09.csv")
    cal["date"] = pd.to_datetime(cal["date"]).dt.date
    return cal
