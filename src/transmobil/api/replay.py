"""EF4.4 — Rejeu du flux de test des mois 10 à 12, jour par jour, dans ``/predict`` puis ``/feedback``.

    python -m transmobil.api.replay --api-url http://localhost:8000     # API lancée (make replay)
    python -m transmobil.api.replay --local                             # API en processus (démo)

Le vrai test caché n'a pas de cible : le flux est simulé par ``simulate_test_period`` (dérive
de la nouvelle ligne BRT dès octobre, saison sèche à partir de novembre). Chaque jour, on
envoie ``--trips-per-day`` trajets, on renvoie leur durée réelle, puis on lit ``/coverage`` :
l'historique montre l'ACI réagir à la dérive (``artifacts/replay_history.csv``).
"""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
from typing import Any

import numpy as np
import pandas as pd

from transmobil import ARTIFACTS, PROJECT_ROOT
from transmobil.data.dataset import DEFAULT_CONFIG, build_simulated_test

SIMULATED = PROJECT_ROOT / "data" / "processed" / "test_simulated_10_12.parquet"
PAYLOAD_COLUMNS = (
    "line_id",
    "mode",
    "origin_stop",
    "dest_stop",
    "n_stops",
    "distance_km",
    "weather",
    "event",
    "driver_experience_y",
    "vehicle_age_y",
)


def load_replay_dataframe(config_path: str = str(DEFAULT_CONFIG)) -> pd.DataFrame:
    path = SIMULATED if SIMULATED.exists() else build_simulated_test(config_path)
    df = pd.read_parquet(path)
    df["departure_ts"] = pd.to_datetime(df["departure_ts"])
    return df.sort_values("departure_ts").reset_index(drop=True)


def _client(api_url: str | None) -> AbstractContextManager[Any]:
    if api_url is None:
        from fastapi.testclient import TestClient

        from transmobil.api.main import app

        return TestClient(app)
    import httpx

    return httpx.Client(base_url=api_url, timeout=30.0)


def run_replay(
    api_url: str | None = "http://localhost:8000",
    max_days: int = 92,
    max_trips_per_day: int = 120,
    seed: int = 2026,
) -> pd.DataFrame:
    stream = load_replay_dataframe()
    stream["date"] = stream["departure_ts"].dt.date
    days = sorted(stream["date"].unique())[:max_days]
    rng = np.random.default_rng(seed)
    history: list[dict[str, Any]] = []

    with _client(api_url) as client:
        client.get("/health").raise_for_status()
        print(f"Rejeu de {len(days)} jours ({'API ' + api_url if api_url else 'API en processus'})")
        for day_idx, day in enumerate(days, start=1):
            day_df = stream[stream["date"] == day]
            if len(day_df) > max_trips_per_day:  # échantillon du jour, ordre chronologique conservé
                day_df = day_df.iloc[np.sort(rng.choice(len(day_df), max_trips_per_day, replace=False))]
            covered, widths, alphas = [], [], []
            for row in day_df.itertuples(index=False):
                payload = {c: getattr(row, c) for c in PAYLOAD_COLUMNS}
                payload["n_stops"] = int(payload["n_stops"])
                payload["departure_ts"] = row.departure_ts.isoformat()
                payload["traffic_index"] = None if pd.isna(row.traffic_index) else float(row.traffic_index)
                pred = client.post("/predict", json=payload)
                pred.raise_for_status()
                p = pred.json()
                fb = client.post(
                    "/feedback",
                    json={"prediction_id": p["prediction_id"], "actual_duration_min": float(row.duration_min)},
                )
                fb.raise_for_status()
                f = fb.json()
                covered.append(int(f["is_covered"]))
                widths.append(p["upper"] - p["lower"])
                if f["new_alpha_t"] is not None:
                    alphas.append(f["new_alpha_t"])
            cov = client.get("/coverage", params={"days": 7}).json()
            history.append(
                {
                    "day_num": day_idx,
                    "date": str(day),
                    "n_trips": len(day_df),
                    "daily_coverage": round(float(np.mean(covered)), 4),
                    "rolling_7d_coverage": cov.get("global_coverage"),
                    "mean_width": round(float(np.mean(widths)), 2),
                    "alpha_t_mean_updated": round(float(np.mean(alphas)), 4) if alphas else None,
                    "alerts": len(cov.get("alerts", [])),
                }
            )
            h = history[-1]
            print(
                f"Jour {day_idx:02d} ({day}) | couv. jour {h['daily_coverage']:.1%} | "
                f"couv. 7 j {h['rolling_7d_coverage']} | largeur {h['mean_width']} min | alertes {h['alerts']}"
            )

    out = pd.DataFrame(history)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(ARTIFACTS / "replay_history.csv", index=False)
    print(f"Historique sauvegardé : {ARTIFACTS / 'replay_history.csv'}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rejeu ACI TransMobil SA (EF4.4)")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--local", action="store_true", help="API dans le processus (sans serveur)")
    parser.add_argument("--days", type=int, default=92)
    parser.add_argument("--trips-per-day", type=int, default=120)
    args = parser.parse_args()
    run_replay(None if args.local else args.api_url, args.days, args.trips_per_day)
