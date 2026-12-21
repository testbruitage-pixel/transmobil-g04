"""Écriture fusionnée de ``metrics.json`` au schéma imposé.

Chaque membre du binôme écrit ses propres sections (A : ``quantile_models`` ; B : ``intervals``,
``agent``) sans écraser celles de l'autre : on lit le fichier existant, on fusionne
récursivement, puis on réécrit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from transmobil import ALPHA, PROJECT_ROOT

METRICS_PATH = PROJECT_ROOT / "metrics.json"

TEMPLATE: dict[str, Any] = {
    "team": ["Yaye Dienaba SENE", "Juanito TRESOR"],
    "alpha": ALPHA,
    "quantile_models": {
        "quantreg": {"pinball_mean": None, "crossing_rate_before": None, "crossing_rate_after": None},
        "lgbm": {"pinball_mean": None, "crossing_rate_before": None, "crossing_rate_after": None},
        "third": {"name": None, "pinball_mean": None},
    },
    "intervals": {
        "naive": {"coverage": None, "mean_width": None, "winkler": None},
        "split": {"coverage": None, "mean_width": None, "winkler": None},
        "cqr": {"coverage": None, "mean_width": None, "winkler": None},
        "mondrian": {"coverage": None, "mean_width": None, "winkler": None, "worst_segment_coverage": None},
        "aci": {"coverage": None, "mean_width": None, "gamma": None, "rolling_7d_min_coverage": None},
    },
    "agent": {
        "providers": ["api_model", "ollama_model"],
        "tool_selection_accuracy": {"api_model": None, "ollama_model": None},
        "argument_accuracy": {"api_model": None, "ollama_model": None},
        "hallucinated_numbers": None,
        "traps_handled": None,
    },
    "tests": {"passed": None, "total": None},
}


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Fusion récursive : les feuilles de ``update`` remplacent celles de ``base``."""
    out = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def update_metrics(update: dict[str, Any], path: Path = METRICS_PATH) -> dict[str, Any]:
    """Fusionne ``update`` dans ``metrics.json`` (créé depuis le gabarit s'il n'existe pas)."""
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    merged = deep_merge(deep_merge(TEMPLATE, current), update)
    path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return merged
