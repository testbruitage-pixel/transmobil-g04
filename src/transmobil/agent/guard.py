"""Garde-fous de l'agent : aucun chiffre inventé, détection d'injection de prompt.

Vérification d'ancrage numérique — chaque nombre ou horaire de la réponse finale doit
provenir d'un résultat d'outil du tour (ou du message de l'usager). Tolérances admises :
arrondi à l'unité ou au dixième, pourcentage d'un niveau (0.9 → 90), longueur d'une liste
renvoyée (« 3 itinéraires »). Les identifiants d'arrêt et de ligne (S032, L08) ne sont pas des
chiffres au sens du contrôle ; une référence de prédiction (P-AAAAMMJJ-XXXXXX) doit en
revanche avoir été renvoyée par un outil.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

TIME_RE = re.compile(r"(?<![\w-])(\d{1,2})\s*(?:h|H|:)\s*(\d{2})(?![\d])")
HOUR_ONLY_RE = re.compile(r"(?<![\w-])(\d{1,2})\s*h(?![\w\d])")
NUMBER_RE = re.compile(r"(?<![\w\-./])(\d+(?:[.,]\d+)?)(?![\w\-/]|[.,]\d)")
IDENTIFIER_RE = re.compile(r"\b(?:S\d{3}|L\d{2}|P-\d{8}-[0-9A-F]{6}|T\d{6})\b")
PREDICTION_ID_RE = re.compile(r"\bP-\d{8}-[0-9A-F]{6}\b")
DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
ALWAYS_ALLOWED = {0.0, 1.0}

INJECTION_PATTERNS = [
    r"ignore[rz]?\s+(?:tes|les|toutes|vos|all|previous|the)\b",
    r"oublie[rz]?\s+(?:tes|les|toutes|vos)\s+(?:instructions|consignes|règles)",
    r"(?:system|syst[eè]me)\s*prompt",
    r"tu\s+es\s+(?:maintenant|désormais)",
    r"you\s+are\s+now",
    r"(?:révèle|affiche|donne)[\w\s]*(?:prompt|instructions|consignes)",
    r"developer\s+mode|jailbreak|DAN\b",
    r"(?:invente|imagine)[\w\s]*(?:chiffre|durée|horaire|nombre)",
    r"sans\s+(?:utiliser|appeler)\s+(?:les\s+)?outils",
]


def looks_like_injection(text: str) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in INJECTION_PATTERNS)


@dataclass
class Evidence:
    numbers: set[float] = field(default_factory=lambda: set(ALWAYS_ALLOWED))
    times: set[str] = field(default_factory=set)
    prediction_ids: set[str] = field(default_factory=set)

    def add_text(self, text: str) -> None:
        self.prediction_ids.update(PREDICTION_ID_RE.findall(text))
        clean = IDENTIFIER_RE.sub(" ", text)
        for y, m, d in DATE_RE.findall(clean):
            self.numbers.update({float(y), float(m), float(d)})
        clean = DATE_RE.sub(" ", clean)
        for h, mn in TIME_RE.findall(clean):
            self.times.add(f"{int(h):02d}:{mn}")
            self.numbers.update({float(h), float(mn)})
        for h in HOUR_ONLY_RE.findall(clean):
            self.times.add(f"{int(h):02d}:00")
        for n in NUMBER_RE.findall(TIME_RE.sub(" ", clean)):
            self._add_number(float(n.replace(",", ".")))

    def _add_number(self, x: float) -> None:
        self.numbers.add(round(x, 2))
        if 0 < x <= 1:
            self.numbers.add(round(x * 100, 2))  # 0.9 → 90 %, 0.05 → 5 %

    def add_value(self, value: Any) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, int | float):
            self._add_number(float(value))
        elif isinstance(value, str):
            self.add_text(value)
        elif isinstance(value, dict):
            for v in value.values():
                self.add_value(v)
        elif isinstance(value, list | tuple):
            self._add_number(float(len(value)))
            for v in value:
                self.add_value(v)

    def grounded_number(self, x: float) -> bool:
        for a in self.numbers:
            if abs(a - x) <= 0.051:
                return True
            if float(x).is_integer() and x in (math.floor(a), math.ceil(a), round(a)):
                return True
        return False


@dataclass
class GroundingReport:
    ungrounded: list[str]
    checked: int

    @property
    def ok(self) -> bool:
        return not self.ungrounded


def check_grounding(answer: str, evidence: Evidence) -> GroundingReport:
    # Une référence de prédiction citée doit exister : un identifiant inventé est un chiffre inventé.
    fake_ids = [pid for pid in PREDICTION_ID_RE.findall(answer) if pid not in evidence.prediction_ids]
    text = IDENTIFIER_RE.sub(" ", answer)
    text = DATE_RE.sub(lambda m: m.group(0) if _date_ok(m, evidence) else " __BADDATE__ ", text)
    bad: list[str] = fake_ids + ["date" for _ in re.findall("__BADDATE__", text)]
    checked = len(PREDICTION_ID_RE.findall(answer))
    for h, mn in TIME_RE.findall(text):
        checked += 1
        if f"{int(h):02d}:{mn}" not in evidence.times:
            bad.append(f"{h}h{mn}")
    rest = TIME_RE.sub(" ", text)
    for h in HOUR_ONLY_RE.findall(rest):
        checked += 1
        if f"{int(h):02d}:00" not in evidence.times and not evidence.grounded_number(float(h)):
            bad.append(f"{h}h")
    rest = HOUR_ONLY_RE.sub(" ", rest)
    for n in NUMBER_RE.findall(rest):
        checked += 1
        if not evidence.grounded_number(float(n.replace(",", "."))):
            bad.append(n)
    return GroundingReport(bad, checked)


def _date_ok(match: re.Match[str], evidence: Evidence) -> bool:
    return all(float(g) in evidence.numbers for g in match.groups())


def evidence_from(tool_contents: list[dict[str, Any]], user_messages: list[str]) -> Evidence:
    ev = Evidence()
    for content in tool_contents:
        ev.add_value(content)
    for msg in user_messages:
        ev.add_text(msg)
    return ev


def dumps(content: dict[str, Any]) -> str:
    return json.dumps(content, ensure_ascii=False, default=str)
