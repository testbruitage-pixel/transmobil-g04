"""Réseau TransMobil : arrêts, lignes, distances et itinéraires (direct ou avec correspondance).

Les distances du jeu de données sont additives le long du tracé d'une ligne mais ne suivent
pas la géographie des coordonnées (données synthétiques). On reconstruit donc, pour chaque
ligne, la position kilométrique cumulée x_k de chaque arrêt en résolvant au sens des moindres
carrés le système x_j − x_i = distance(i → j) sur les trajets observés (résidu nul constaté).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from transmobil.conformal.datasets import load_lines, load_stops, load_trips


@dataclass(frozen=True)
class Leg:
    line_id: str
    mode: str
    origin_stop: str
    dest_stop: str
    n_stops: int
    distance_km: float


@dataclass(frozen=True)
class Route:
    legs: tuple[Leg, ...]

    @property
    def is_direct(self) -> bool:
        return len(self.legs) == 1

    @property
    def distance_km(self) -> float:
        return round(sum(leg.distance_km for leg in self.legs), 2)

    @property
    def label(self) -> str:
        return " puis ".join(leg.line_id for leg in self.legs)


class Network:
    def __init__(self, stops: pd.DataFrame, lines: pd.DataFrame, positions: dict[str, np.ndarray]) -> None:
        self.stops = stops.set_index("stop_id")
        self.lines = lines.set_index("line_id")
        self.sequences = {ln: seq.split(" > ") for ln, seq in self.lines["stop_sequence"].items()}
        self.positions = positions
        self.index = {ln: {s: k for k, s in enumerate(seq)} for ln, seq in self.sequences.items()}
        self.lines_at: dict[str, list[str]] = {}
        for ln, seq in self.sequences.items():
            for s in seq:
                self.lines_at.setdefault(s, []).append(ln)

    # -- construction ---------------------------------------------------------------------------
    @classmethod
    def from_data(cls, trips: pd.DataFrame | None = None) -> Network:
        trips = trips if trips is not None else load_trips()
        lines = load_lines()
        positions: dict[str, np.ndarray] = {}
        for row in lines.itertuples():
            seq = row.stop_sequence.split(" > ")
            idx = {s: k for k, s in enumerate(seq)}
            sub = trips.loc[trips["line_id"] == row.line_id, ["origin_stop", "dest_stop", "distance_km"]]
            sub = sub.drop_duplicates(["origin_stop", "dest_stop"])
            i = sub["origin_stop"].map(idx).to_numpy()
            j = sub["dest_stop"].map(idx).to_numpy()
            lo, hi = np.minimum(i, j), np.maximum(i, j)
            a = np.zeros((len(sub) + 1, len(seq)))
            a[np.arange(len(sub)), hi] = 1.0
            a[np.arange(len(sub)), lo] = -1.0
            a[-1, 0] = 1.0  # ancrage x_0 = 0
            b = np.append(sub["distance_km"].to_numpy(), 0.0)
            x, *_ = np.linalg.lstsq(a, b, rcond=None)
            positions[row.line_id] = x
        return cls(load_stops(), lines, positions)

    # -- requêtes -------------------------------------------------------------------------------
    def stop_name(self, stop_id: str) -> str:
        return str(self.stops.at[stop_id, "stop_name"])

    def commune(self, stop_id: str) -> str:
        return str(self.stops.at[stop_id, "commune"])

    def has_stop(self, stop_id: str) -> bool:
        return stop_id in self.stops.index

    def mode(self, line_id: str) -> str:
        return str(self.lines.at[line_id, "mode"])

    def leg(self, line_id: str, origin: str, dest: str) -> Leg:
        i, j = self.index[line_id][origin], self.index[line_id][dest]
        x = self.positions[line_id]
        return Leg(line_id, self.mode(line_id), origin, dest, abs(j - i), round(float(abs(x[j] - x[i])), 2))

    def direct_routes(self, origin: str, dest: str) -> list[Route]:
        if origin == dest:
            return []
        common = set(self.lines_at.get(origin, [])) & set(self.lines_at.get(dest, []))
        return [Route((self.leg(ln, origin, dest),)) for ln in sorted(common)]

    def transfer_routes(self, origin: str, dest: str, limit: int = 6) -> list[Route]:
        """Itinéraires à une correspondance, triés par distance totale."""
        routes: list[Route] = []
        for l1 in self.lines_at.get(origin, []):
            for hub in self.sequences[l1]:
                if hub in (origin, dest):
                    continue
                for l2 in self.lines_at.get(hub, []):
                    if l2 == l1 or dest not in self.index[l2]:
                        continue
                    routes.append(Route((self.leg(l1, origin, hub), self.leg(l2, hub, dest))))
        routes.sort(key=lambda r: (r.distance_km, sum(leg.n_stops for leg in r.legs)))
        unique: dict[tuple[str, str], Route] = {}
        for r in routes:  # une seule correspondance par couple de lignes (la plus courte)
            unique.setdefault((r.legs[0].line_id, r.legs[1].line_id), r)
        return list(unique.values())[:limit]


@lru_cache(maxsize=1)
def default_network() -> Network:
    return Network.from_data()
