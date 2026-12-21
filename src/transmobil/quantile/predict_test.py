"""T22 — Prédictions sur le test caché : ``predictions.csv`` au format imposé.

    python -m transmobil.quantile.predict_test                       # data/raw/test_cache.csv (18 déc.)
    python -m transmobil.quantile.predict_test --dry-run             # essai sur septembre (cible connue)

Format : ``trip_id, q05, q50, q95, lower, upper``. Les quantiles viennent du modèle principal
d'A ; l'intervalle est la CQR Mondrian à 90 % de B (sans retour terrain sur le test caché, l'ACI
reste à son niveau nominal : c'est exactement la CQR Mondrian calibrée sur août).
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from transmobil import ARTIFACTS, DATA_RAW, PROJECT_ROOT
from transmobil.conformal.service import ConformalService
from transmobil.data.dataset import normalize_categories
from transmobil.quantile.serving import QuantileModelAdapter

COLUMNS = ["trip_id", "q05", "q50", "q95", "lower", "upper"]


def predict_file(trips: pd.DataFrame) -> pd.DataFrame:
    service = ConformalService.load()
    model: Any
    if service.quantile_model == "reference_b":  # chaîne calibrée sans les modèles d'A (CI)
        with (ARTIFACTS / "conformal" / "reference_model.pkl").open("rb") as fh:
            model = pickle.load(fh)  # artefact local produit par make calibrate
    else:
        model = QuantileModelAdapter.load(service.quantile_model)
    df = normalize_categories(trips.drop(columns=["arrival_ts", "duration_min"], errors="ignore"))
    df["departure_ts"] = pd.to_datetime(df["departure_ts"])
    q = model.predict_quantiles(df)
    iv = service.mondrian[0.90].predict(df, q["q05"].to_numpy(), q["q95"].to_numpy())
    out = pd.DataFrame(
        {
            "trip_id": df["trip_id"].to_numpy(),
            "q05": q["q05"].to_numpy(),
            "q50": q["q50"].to_numpy(),
            "q95": q["q95"].to_numpy(),
            "lower": iv.lower,
            "upper": iv.upper,
        }
    )
    check_format(out, len(trips))
    return out.round(3)


def check_format(out: pd.DataFrame, n_expected: int) -> None:
    if list(out.columns) != COLUMNS:
        raise ValueError(f"colonnes attendues {COLUMNS}")
    if len(out) != n_expected or out["trip_id"].duplicated().any():
        raise ValueError("une ligne par trajet, sans doublon")
    values = out[COLUMNS[1:]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("valeurs non finies")
    if not ((out["q05"] <= out["q50"]) & (out["q50"] <= out["q95"]) & (out["lower"] <= out["upper"])).all():
        raise ValueError("quantiles ou bornes non ordonnés")


def main() -> None:
    parser = argparse.ArgumentParser(description="predictions.csv sur le test caché (T22)")
    parser.add_argument("--input", type=Path, default=DATA_RAW / "test_cache.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "predictions.csv")
    parser.add_argument("--dry-run", action="store_true", help="essai sur septembre et mesure de la couverture")
    args = parser.parse_args()
    if args.dry_run:
        from transmobil.conformal.datasets import load_trips, temporal_split

        valid = temporal_split(load_trips()).valid
        out = predict_file(valid)
        y = valid["duration_min"].to_numpy()
        cov = float(np.mean((y >= out["lower"]) & (y <= out["upper"])))
        width = float(np.mean(out["upper"] - out["lower"]))
        print(f"Essai sur septembre : {len(out)} lignes, couverture {cov:.4f}, largeur {width:.2f} min")
        return
    if not args.input.exists():
        raise SystemExit(f"{args.input} absent : le test caché est publié le 18 décembre (utiliser --dry-run).")
    out = predict_file(pd.read_csv(args.input))
    out.to_csv(args.output, index=False)
    print(f"{len(out)} prédictions écrites dans {args.output}")


if __name__ == "__main__":
    main()
