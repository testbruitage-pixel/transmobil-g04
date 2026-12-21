"""Service de calibration en ligne : ce que l'API (rôle A) appelle pour chaque prédiction.

Entrée : les variables d'un trajet et ses quantiles prédits par le modèle d'A.
Sortie : l'intervalle conforme au niveau de confiance demandé, la méthode utilisée et, après
retour terrain, la mise à jour de l'ACI.

* confiance 0,90 (niveau contractuel) : CQR Mondrian + ACI par segment ;
* autres niveaux : CQR Mondrian sur la paire de quantiles la plus proche
  (0,50 → q25/q75, 0,80 → q10/q90, 0,90 et plus → q05/q95), α = 1 − confiance ;
* borne haute unilatérale (outil ``latest_departure``) : q̂_τ + Q̂ avec τ ≥ 1 − risque.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from transmobil import ARTIFACTS
from transmobil.conformal.aci import OnlineACI
from transmobil.conformal.base import conformal_quantile
from transmobil.conformal.mondrian import MondrianCQR

SERVICE_PATH = ARTIFACTS / "conformal" / "service.pkl"

LEVEL_PAIRS: tuple[tuple[float, str, str], ...] = ((0.50, "q25", "q75"), (0.80, "q10", "q90"), (0.90, "q05", "q95"))
UPPER_LEVELS: tuple[tuple[float, str], ...] = ((0.75, "q75"), (0.90, "q90"), (0.95, "q95"))


@dataclass
class IntervalPrediction:
    lower: float
    upper: float
    q50: float
    confidence: float
    method: str
    segment: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConformalService:
    alpha: float
    quantile_model: str
    mondrian: dict[float, MondrianCQR]
    upper_scores: dict[float, np.ndarray]
    aci: OnlineACI
    meta: dict[str, Any] = field(default_factory=dict)

    # -- construction ---------------------------------------------------------------------------
    @classmethod
    def fit(
        cls,
        calib: pd.DataFrame,
        q_cal: pd.DataFrame,
        alpha: float,
        gamma: float,
        quantile_model: str,
        min_size: int = 200,
        window_days: int | None = None,
    ) -> ConformalService:
        y = calib["duration_min"].to_numpy(dtype=float)
        mondrian = {
            conf: MondrianCQR(1 - conf if conf != 0.90 else alpha, min_size=min_size).fit(
                calib, y, q_cal[lo].to_numpy(), q_cal[hi].to_numpy()
            )
            for conf, lo, hi in LEVEL_PAIRS
        }
        upper_scores = {tau: y - q_cal[col].to_numpy() for tau, col in UPPER_LEVELS}
        main = mondrian[0.90]
        groups = main.groups_for(calib)
        ts = calib["departure_ts"].to_numpy(dtype="datetime64[s]")
        aci = OnlineACI(
            alpha,
            gamma,
            main.group_scores_,
            {g: ts[groups == g] for g in main.group_scores_},
            window_days=window_days,
        )
        return cls(alpha, quantile_model, mondrian, upper_scores, aci, {"gamma": gamma, "n_calibration": len(calib)})

    def save(self, path: Path = SERVICE_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh)
        return path

    @staticmethod
    def load(path: Path = SERVICE_PATH) -> ConformalService:
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, ConformalService):
            raise TypeError("artefact de calibration invalide")
        return obj

    # -- prédiction -----------------------------------------------------------------------------
    def interval(self, trip: pd.DataFrame, quantiles: pd.Series, confidence: float = 0.90) -> IntervalPrediction:
        """Intervalle conforme pour un trajet (``trip`` : DataFrame d'une ligne)."""
        if not 0.5 <= confidence <= 0.99:
            raise ValueError("la confiance doit être comprise entre 0,50 et 0,99")
        segment = str(self.mondrian[0.90].groups_for(trip)[0])
        q50 = float(quantiles["q50"])
        if abs(confidence - 0.90) < 1e-9:
            lo, hi, qhat = self.aci.interval(segment, float(quantiles["q05"]), float(quantiles["q95"]))
            return IntervalPrediction(
                lo,
                hi,
                q50,
                confidence,
                "cqr_mondrian_aci",
                segment,
                {"qhat": round(qhat, 4), "alpha_t": round(self.aci.alpha_t(segment), 5)},
            )
        conf_pair, lo_col, hi_col = min(
            (p for p in LEVEL_PAIRS if p[0] <= confidence + 1e-9), key=lambda p: confidence - p[0]
        )
        model = self.mondrian[conf_pair]
        q = float(model.qhat_for(trip, alpha=1 - confidence)[0])
        lo = max(float(quantiles[lo_col]) - q, 0.0)
        hi = float(quantiles[hi_col]) + q
        return IntervalPrediction(
            lo, hi, q50, confidence, f"cqr_mondrian[{lo_col},{hi_col}]", segment, {"qhat": round(q, 4)}
        )

    def upper_bound(self, quantiles: pd.Series, risk: float) -> tuple[float, str]:
        """Borne haute unilatérale : P(durée ≤ borne) ≥ 1 − risque."""
        if not 0.01 <= risk <= 0.5:
            raise ValueError("le risque accepté doit être compris entre 0,01 et 0,50")
        tau, col = min(
            (u for u in UPPER_LEVELS if u[0] >= 1 - risk - 1e-9), key=lambda u: u[0], default=UPPER_LEVELS[-1]
        )
        q = conformal_quantile(self.upper_scores[tau], risk)
        return float(quantiles[col]) + q, f"cqr_unilateral[{col}]"

    # -- retour terrain -------------------------------------------------------------------------
    def feedback(
        self,
        segment: str,
        q05: float,
        q95: float,
        y: float,
        qhat_used: float | None = None,
        ts: np.datetime64 | None = None,
    ) -> dict[str, Any]:
        """Intègre une durée réelle : met à jour α_t du segment (ACI).

        ``qhat_used`` est la correction appliquée au moment de la prédiction (conservée en base) ;
        à défaut, on prend la correction courante.
        """
        if qhat_used is None:
            qhat_used = self.aci.qhat(segment)
        if ts is not None:
            # Recalibration glissante : au premier retour d'une nouvelle journée, le réservoir de
            # scores est limité aux ``window_days`` derniers jours (comme dans le rejeu hors ligne).
            day = str(ts)[:10]
            if self.meta.get("last_refresh_day") != day:
                self.aci.refresh(np.datetime64(f"{day}T00:00:00"))
                self.meta["last_refresh_day"] = day
        before = self.aci.alpha_t(segment)
        score = max(q05 - y, y - q95)
        covered = self.aci.update(segment, score, qhat_used, ts)
        return {
            "segment": segment,
            "covered": covered,
            "alpha_before": round(before, 5),
            "alpha_after": round(self.aci.alpha_t(segment), 5),
        }
