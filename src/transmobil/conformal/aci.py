"""EF2.4 — Adaptive Conformal Inference (Gibbs et Candès, 2021).

La CQR suppose l'échangeabilité calibration/test. Quand le réseau dérive (nouvelle ligne
BRT, Magal, Tabaski), la couverture décroche. L'ACI corrige en ligne le niveau effectif :

    α_{t+1} = α_t + γ (α − err_t),     err_t = 1{y_t ∉ C_t}

Une erreur fait baisser α_t (intervalle plus large), une réussite le remonte lentement
(de γα). Sur un horizon T, |couverture − (1 − α)| ≤ (max(α_1, 1 − α_1) + γ) / (γ T) :
la couverture moyenne converge quelle que soit la dérive.

Implémentation :

* un état α_t par groupe (Mondrian × ACI) pour que la correction d'un segment en dérive ne
  pénalise pas les autres ;
* intervalle C_t = [q̂_lo − Q̂(α_t), q̂_hi + Q̂(α_t)] où Q̂(α_t) est le quantile conforme des
  scores CQR du groupe ;
* option de recalibration quotidienne : chaque jour, le réservoir de scores d'un groupe est
  limité aux ``window_days`` derniers jours (calibration + retours terrain), avec un plancher
  de ``min_pool`` scores. L'ACI corrige le résiduel intra-journalier.

Quand α_t ≤ 0, la théorie prescrit l'intervalle infini ; on le borne au plus grand score du
réservoir (``cap``) pour garder des largeurs finies dans les tableaux de bord.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from transmobil.conformal.base import conformal_quantile_sorted
from transmobil.metrics import rolling_min_coverage, winkler


@dataclass
class _GroupState:
    alpha_t: float
    sorted_scores: np.ndarray
    history_ts: list[np.datetime64] = field(default_factory=list)
    history_scores: list[float] = field(default_factory=list)
    n_updates: int = 0
    n_errors: int = 0

    @property
    def cap(self) -> float:
        return float(self.sorted_scores[-1]) if self.sorted_scores.size else math.inf


class OnlineACI:
    """ACI multi-groupes, utilisable en flux (rejeu) comme en service (``report_feedback``)."""

    def __init__(
        self,
        alpha: float,
        gamma: float,
        cal_scores: dict[str, np.ndarray],
        cal_timestamps: dict[str, np.ndarray] | None = None,
        window_days: int | None = None,
        min_pool: int = 200,
        alpha_bounds: tuple[float, float] = (-0.5, 1.0),
    ) -> None:
        if gamma < 0:
            raise ValueError("gamma doit être positif ou nul")
        self.alpha = alpha
        self.gamma = gamma
        self.window_days = window_days
        self.min_pool = min_pool
        self.alpha_bounds = alpha_bounds
        self.states: dict[str, _GroupState] = {}
        for g, s in cal_scores.items():
            scores = np.asarray(s, dtype=float)
            if cal_timestamps is not None:
                ts = np.asarray(cal_timestamps[g], dtype="datetime64[s]")
            else:
                ts = np.full(scores.size, np.datetime64("1970-01-01T00:00:00"), dtype="datetime64[s]")
            self.states[g] = _GroupState(
                alpha_t=alpha,
                sorted_scores=np.sort(scores),
                history_ts=list(ts),
                history_scores=list(scores),
            )
        self._current_day: np.datetime64 | None = None

    # -- état -----------------------------------------------------------------------------------
    def _state(self, group: str) -> _GroupState:
        if group in self.states:
            return self.states[group]
        return self.states["*"] if "*" in self.states else next(iter(self.states.values()))

    def alpha_t(self, group: str) -> float:
        return self._state(group).alpha_t

    def qhat(self, group: str) -> float:
        st = self._state(group)
        return conformal_quantile_sorted(st.sorted_scores, st.alpha_t, cap=st.cap)

    def interval(self, group: str, q_lo: float, q_hi: float) -> tuple[float, float, float]:
        """Renvoie (borne basse, borne haute, Q̂ utilisé) pour un nouveau point."""
        q = self.qhat(group)
        return max(q_lo - q, 0.0), q_hi + q, q

    # -- mise à jour ----------------------------------------------------------------------------
    def update(self, group: str, score: float, qhat_used: float, ts: np.datetime64 | None = None) -> bool:
        """Intègre l'observation réelle ; renvoie True si elle était couverte."""
        st = self._state(group)
        err = 1.0 if score > qhat_used else 0.0
        lo, hi = self.alpha_bounds
        st.alpha_t = float(min(max(st.alpha_t + self.gamma * (self.alpha - err), lo), hi))
        st.n_updates += 1
        st.n_errors += int(err)
        st.history_scores.append(float(score))
        st.history_ts.append(ts if ts is not None else np.datetime64("now", "s"))
        return err == 0.0

    def refresh(self, now: np.datetime64) -> None:
        """Recalibration glissante : ne garde que les scores des ``window_days`` derniers jours."""
        if self.window_days is None:
            return
        horizon = now - np.timedelta64(self.window_days, "D")
        for st in self.states.values():
            ts = np.asarray(st.history_ts, dtype="datetime64[s]")
            scores = np.asarray(st.history_scores, dtype=float)
            keep = ts >= horizon
            if keep.sum() < self.min_pool:
                keep = np.zeros(scores.size, dtype=bool)
                keep[-self.min_pool :] = True
            st.sorted_scores = np.sort(scores[keep])
            # Purge de l'historique trop ancien pour borner la mémoire du service.
            st.history_ts = list(ts[keep])
            st.history_scores = list(scores[keep])

    def snapshot(self) -> dict[str, dict[str, float]]:
        return {
            g: {
                "alpha_t": round(st.alpha_t, 5),
                "qhat": round(conformal_quantile_sorted(st.sorted_scores, st.alpha_t, cap=st.cap), 4),
                "n_updates": st.n_updates,
                "error_rate": round(st.n_errors / st.n_updates, 4) if st.n_updates else 0.0,
                "pool_size": int(st.sorted_scores.size),
            }
            for g, st in self.states.items()
        }


@dataclass
class ACIResult:
    gamma: float
    frame: pd.DataFrame  # ts, group, lower, upper, y, covered, alpha_t, qhat

    def summary(self, alpha: float, window: str = "7D") -> dict[str, float]:
        f = self.frame
        return {
            "gamma": self.gamma,
            "coverage": round(float(f["covered"].mean()), 6),
            "mean_width": round(float((f["upper"] - f["lower"]).mean()), 6),
            "winkler": round(winkler(f["y"], f["lower"], f["upper"], alpha), 6),
            "rolling_7d_min_coverage": round(rolling_min_coverage(f["ts"], f["covered"], window), 6),
        }


def run_aci_stream(
    timestamps: pd.Series | np.ndarray,
    groups: np.ndarray,
    y: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    cal_scores: dict[str, np.ndarray],
    alpha: float,
    gamma: float,
    cal_timestamps: dict[str, np.ndarray] | None = None,
    window_days: int | None = None,
) -> ACIResult:
    """Rejoue un flux ordonné dans le temps : prédire, observer, mettre à jour α_t.

    Avec ``gamma = 0`` et ``window_days = None``, on retrouve exactement la CQR (Mondrian)
    statique : c'est le témoin de toutes les comparaisons.
    """
    ts = pd.to_datetime(pd.Series(timestamps)).to_numpy(dtype="datetime64[s]")
    order = np.argsort(ts, kind="stable")
    aci = OnlineACI(alpha, gamma, cal_scores, cal_timestamps, window_days)
    n = order.size
    lower, upper, qhat, a_t = (np.empty(n) for _ in range(4))
    cov = np.empty(n, dtype=bool)
    y_ = np.asarray(y, float)
    lo_, hi_ = np.asarray(q_lo, float), np.asarray(q_hi, float)
    grp = np.asarray(groups, dtype=object)
    days = ts.astype("datetime64[D]")
    current_day = None
    for j, i in enumerate(order):
        if window_days is not None and days[i] != current_day:
            current_day = days[i]
            aci.refresh(current_day.astype("datetime64[s]"))
        g = grp[i]
        a_t[j] = aci.alpha_t(g)
        lower[j], upper[j], qhat[j] = aci.interval(g, lo_[i], hi_[i])
        score = max(lo_[i] - y_[i], y_[i] - hi_[i])
        cov[j] = aci.update(g, score, qhat[j], ts[i])
    frame = pd.DataFrame(
        {
            "ts": ts[order],
            "group": grp[order],
            "y": y_[order],
            "lower": lower,
            "upper": upper,
            "covered": cov,
            "alpha_t": a_t,
            "qhat": qhat,
        }
    )
    return ACIResult(gamma=gamma, frame=frame)


def select_gamma(results: list[ACIResult], alpha: float, target_min: float = 0.88) -> ACIResult:
    """Règle de choix de γ : parmi ceux dont la couverture glissante minimale atteint
    ``target_min``, le plus petit score de Winkler ; à défaut, la meilleure couverture minimale."""
    summaries = [(r, r.summary(alpha)) for r in results]
    ok = [(r, s) for r, s in summaries if s["rolling_7d_min_coverage"] >= target_min and r.gamma > 0]
    if ok:
        return min(ok, key=lambda rs: rs[1]["winkler"])[0]
    return max(summaries, key=lambda rs: rs[1]["rolling_7d_min_coverage"])[0]
