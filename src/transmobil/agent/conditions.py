"""Outil ``get_conditions`` : météo, événement et indice de trafic pour une date/heure.

* Dates couvertes par le calendrier (janvier–septembre 2025) : valeurs historiques réelles.
* Autres dates : conditions **simulées**, déterministes (graine = date) et marquées comme
  telles, à partir de la climatologie du calendrier (hivernage juillet–octobre), du marché du
  dimanche et d'un agenda d'événements connus (``config/events.yaml``).
* Indice de trafic : profil horaire moyen observé (jour ouvré / week-end), majoré sous la
  pluie et les jours d'événement.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from transmobil import PROJECT_ROOT

EVENTS_PATH = PROJECT_ROOT / "config" / "events.yaml"
RAINY_MONTHS = (7, 8, 9, 10)


@dataclass(frozen=True)
class Conditions:
    timestamp: datetime
    weather: str
    event: str
    traffic_index: float
    source: str

    def as_dict(self) -> dict[str, object]:
        return {
            "date": self.timestamp.strftime("%Y-%m-%d"),
            "time": self.timestamp.strftime("%H:%M"),
            "weekday": ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"][
                self.timestamp.weekday()
            ],
            "weather": self.weather,
            "event": self.event,
            "traffic_index": round(self.traffic_index, 2),
            "source": self.source,
        }


def _unit(seed_text: str) -> float:
    digest = hashlib.sha256(seed_text.encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class ConditionsProvider:
    def __init__(self, calendar: pd.DataFrame, trips: pd.DataFrame, events_path: Path = EVENTS_PATH) -> None:
        self.calendar = {row.date: (row.weather, row.event) for row in calendar.itertuples()}
        cal = calendar.assign(month=pd.to_datetime(calendar["date"]).dt.month)
        self.rain_prob = (
            cal.assign(rain=cal["weather"] != "sec", heavy=cal["weather"] == "forte_pluie")
            .groupby("month")[["rain", "heavy"]]
            .mean()
            .to_dict(orient="index")
        )
        ts = trips["departure_ts"]
        frame = pd.DataFrame(
            {
                "hour": ts.dt.hour,
                "weekend": ts.dt.dayofweek >= 5,
                "traffic": trips["traffic_index"],
                "weather": trips["weather"],
            }
        )
        dry = frame[frame["weather"] == "sec"]
        self.profile = dry.groupby(["weekend", "hour"])["traffic"].mean().to_dict()
        wet = frame.groupby("weather")["traffic"].mean()
        self.rain_bump = {w: float(wet.get(w, wet["sec"]) - wet["sec"]) for w in ("sec", "pluie_legere", "forte_pluie")}
        self.events: dict[date, str] = {}
        if events_path.exists():
            raw = yaml.safe_load(events_path.read_text(encoding="utf-8")) or {}
            self.events = {pd.Timestamp(k).date(): v for k, v in raw.get("events", {}).items()}

    def _weather(self, d: date) -> tuple[str, str]:
        if d in self.calendar:
            return self.calendar[d][0], "historique"
        # Octobre (fin d'hivernage) n'est pas dans le calendrier : on reprend septembre.
        month = d.month if d.month in self.rain_prob else (9 if d.month in RAINY_MONTHS else 1)
        probs = self.rain_prob[month]
        if d.month not in RAINY_MONTHS:
            probs = {"rain": min(probs["rain"], 0.05), "heavy": 0.0}
        u = _unit(f"meteo-{d.isoformat()}")
        if u < probs["heavy"]:
            return "forte_pluie", "simulée"
        if u < probs["rain"]:
            return "pluie_legere", "simulée"
        return "sec", "simulée"

    def _event(self, d: date) -> str:
        if d in self.calendar:
            return str(self.calendar[d][1])
        if d in self.events:
            return self.events[d]
        return "marche" if d.weekday() == 6 else "aucun"

    def get(self, ts: datetime) -> Conditions:
        d = ts.date()
        weather, source = self._weather(d)
        event = self._event(d)
        base = self.profile.get((ts.weekday() >= 5, ts.hour))
        if base is None or np.isnan(base):
            base = 0.35
        traffic = base + self.rain_bump.get(weather, 0.0) + (0.08 if event in ("match", "fete_religieuse") else 0.0)
        return Conditions(ts, weather, event, float(np.clip(traffic, 0.0, 1.0)), source)
