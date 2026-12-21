from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

NOW = datetime(2026, 12, 11, 10, 0)


@pytest.fixture(scope="session")
def now() -> datetime:
    return NOW


@pytest.fixture(scope="session")
def backend():
    from transmobil.agent.backend import LocalBackend

    backend = LocalBackend.build(now=NOW)
    explainer = getattr(backend.model, "_get_explainer", None)
    if explainer is not None:  # préchauffage SHAP : les tests de latence mesurent un service chaud
        explainer()
    return backend


@pytest.fixture()
def fresh_backend(backend):
    """Même backend, mais registre de prédictions vidé (isolation des tests)."""
    backend.records.clear()
    return backend


@pytest.fixture(scope="session")
def resources():
    from transmobil.agent.session import _static_resources

    return _static_resources()


@pytest.fixture()
def executor(fresh_backend, resources):
    from transmobil.agent.tools import ToolExecutor

    resolver, conditions = resources
    return ToolExecutor(fresh_backend, resolver, conditions)


def synthetic_trips(n: int, seed: int = 0, start: str = "2025-08-01") -> pd.DataFrame:
    """Trajets synthétiques hétéroscédastiques (aucune donnée réelle) pour les tests conformes."""
    rng = np.random.default_rng(seed)
    ts = pd.Timestamp(start) + pd.to_timedelta(np.sort(rng.uniform(0, 28 * 24 * 60, n)), unit="min")
    ts = ts.floor("min")
    mode = rng.choice(["bus", "brt", "minibus"], n, p=[0.6, 0.2, 0.2])
    weather = rng.choice(["sec", "pluie_legere", "forte_pluie"], n, p=[0.8, 0.17, 0.03])
    scale = np.where(mode == "minibus", 3.0, np.where(mode == "brt", 1.0, 2.0))
    q50 = rng.uniform(10, 40, n)
    y = q50 + rng.normal(0, scale * 2, n)
    return pd.DataFrame(
        {
            "trip_id": [f"T{i:06d}" for i in range(n)],
            "departure_ts": ts,
            "mode": mode,
            "weather": weather,
            "q50": q50,
            "q05": q50 - 1.645 * scale * 2,
            "q95": q50 + 1.645 * scale * 2,
            "duration_min": y,
        }
    )


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Renseigne la section ``tests`` de metrics.json après une exécution complète de la suite."""
    stats = terminalreporter.stats
    passed = len(stats.get("passed", []))
    total = passed + len(stats.get("failed", [])) + len(stats.get("error", []))
    if total >= 100 and not config.option.keyword and not config.args[1:]:
        from transmobil.metrics.report import update_metrics

        update_metrics({"tests": {"passed": passed, "total": total}})
