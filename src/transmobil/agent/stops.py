"""Outil ``resolve_stop`` : texte libre → arrêt(s) candidat(s) avec score de similarité.

Règles :

* normalisation (minuscules, accents, ponctuation, mots vides « arrêt », « gare de »…) ;
* score = maximum entre similarité de séquence (difflib) et recouvrement de mots ;
* un nom de commune (« Parcelles », « Plateau ») renvoie les arrêts de la commune ;
* les doublons « X » / « X Arrêt 2 » désignent le même lieu : ils ne créent pas d'ambiguïté,
  l'arrêt principal est retenu et le quai secondaire signalé ;
* ambigu ⇔ au moins deux *lieux* distincts dont les scores sont à moins de ``margin`` du
  meilleur : l'agent doit alors poser la question (EF3.2), jamais choisir à la place de l'usager.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

import pandas as pd

STOPWORDS = {"arret", "gare", "de", "du", "la", "le", "les", "l", "d", "a", "au", "station", "quartier", "vers"}
ALIASES = {
    "aeroport": "aeroport lss",
    "lss": "aeroport lss",
    "universite": "ucad",
    "fac": "ucad",
    "cices": "foire cices",
    "foire": "foire cices",
    "petersen": "gare petersen",
    "independance": "place de l independance",
    "centre ville": "plateau",
    "rufisque": "rufisque centre",
    "parcelles assainies": "parcelles",
    "pa": "parcelles",
}
NOT_FOUND_THRESHOLD = 0.60


def normalize(text: str) -> str:
    text = text.replace("œ", "oe").replace("Œ", "Oe").replace("æ", "ae")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> set[str]:
    return {t for t in normalize(text).split() if t not in STOPWORDS}


@dataclass(frozen=True)
class Candidate:
    stop_id: str
    name: str
    commune: str
    score: float
    platform_2: str | None = None


class StopResolver:
    def __init__(self, stops: pd.DataFrame, margin: float = 0.08) -> None:
        self.margin = margin
        self.stops = stops.reset_index(drop=True)
        self.base_name = {r.stop_id: re.sub(r"\s+Arrêt 2$", "", r.stop_name) for r in self.stops.itertuples()}
        self.communes = {normalize(c) for c in self.stops["commune"].unique()}

    def _score(self, query: str, name: str, commune: str) -> float:
        q, n, c = normalize(query), normalize(name), normalize(commune)
        q_tok, n_tok, c_tok = _tokens(query), _tokens(name), _tokens(commune)
        seq = SequenceMatcher(None, q, n).ratio()
        overlap = len(q_tok & n_tok) / len(q_tok) if q_tok else 0.0
        prefix = 1.0 if q_tok and all(any(nt.startswith(qt) for nt in n_tok) for qt in q_tok) else 0.0
        score = max(seq, 0.92 * overlap, 0.9 * prefix)
        if q == n:
            score = 1.0
        if q_tok and (q == c or q_tok <= c_tok):
            score = max(score, 0.90)  # nom de commune
        return round(min(score, 1.0), 3)

    def resolve(self, query: str, limit: int = 5) -> dict[str, object]:
        q = normalize(query)
        q = ALIASES.get(q, q)
        scored = [
            Candidate(r.stop_id, r.stop_name, r.commune, self._score(q, r.stop_name, r.commune))
            for r in self.stops.itertuples()
        ]
        # Regroupe « X » et « X Arrêt 2 » : un seul lieu, l'arrêt principal en tête.
        places: dict[str, Candidate] = {}
        for c in sorted(scored, key=lambda c: (-c.score, c.name.endswith("Arrêt 2"), c.stop_id)):
            base = self.base_name[c.stop_id]
            if base not in places:
                places[base] = c
            elif places[base].platform_2 is None and c.name.endswith("Arrêt 2"):
                p = places[base]
                places[base] = Candidate(p.stop_id, p.name, p.commune, p.score, c.stop_id)
        ranked = sorted(places.values(), key=lambda c: -c.score)[:limit]
        best = ranked[0].score if ranked else 0.0
        if best < NOT_FOUND_THRESHOLD:
            return {
                "query": query,
                "status": "not_found",
                "candidates": [self._as_dict(c) for c in ranked[:3]],
                "message": "Aucun arrêt TransMobil ne correspond. Demander une autre formulation à l'usager.",
            }
        # Un nom exact l'emporte toujours (« gare Petersen » ≠ « Petersen Nord »).
        close = ranked[:1] if best >= 0.999 else [c for c in ranked if best - c.score <= self.margin]
        status = "ambiguous" if len(close) > 1 else "unique"
        out: dict[str, object] = {
            "query": query,
            "status": status,
            "candidates": [self._as_dict(c) for c in (close if status == "ambiguous" else ranked[:1])],
        }
        if status == "ambiguous":
            out["message"] = "Plusieurs arrêts correspondent. Ne pas choisir : demander à l'usager lequel il veut."
        return out

    @staticmethod
    def _as_dict(c: Candidate) -> dict[str, object]:
        d: dict[str, object] = {"stop_id": c.stop_id, "name": c.name, "commune": c.commune, "score": c.score}
        if c.platform_2:
            d["second_platform_id"] = c.platform_2
        return d
