"""EF2.3 — CQR Mondrian : une correction Q̂_g par segment g (mode × pointe × météo).

La garantie devient conditionnelle au segment : P(Y ∈ C(X) | G = g) ≥ 1 − α pour chaque g,
au prix d'une calibration plus maigre dans chaque segment. Les segments de moins de
``min_size`` points de calibration sont regroupés en remontant une hiérarchie de repli :

    mode|pointe|météo  →  mode|pointe|pluie/sec  →  mode|pointe  →  mode  →  global

Chaque segment fin est rattaché au premier niveau dont le groupe atteint ``min_size`` ; ce
rattachement est figé à la calibration et réutilisé tel quel en prédiction (un segment jamais
vu suit la même hiérarchie).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from transmobil.conformal.base import IntervalArrays, conformal_quantile
from transmobil.conformal.config import load_config
from transmobil.conformal.cqr import cqr_scores
from transmobil.conformal.segments import segment_frame, segment_key


class MondrianCQR:
    def __init__(
        self,
        alpha: float = 0.10,
        min_size: int = 200,
        hierarchy: list[list[str]] | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.alpha = alpha
        self.min_size = min_size
        self.hierarchy: list[list[str]] = hierarchy or [list(h) for h in self.cfg["mondrian"]["hierarchy"]]
        if self.hierarchy[-1]:
            self.hierarchy.append([])  # le niveau global garantit qu'un groupe existe toujours
        self.group_scores_: dict[str, np.ndarray] = {}
        self.qhat_: dict[str, float] = {}
        self.assignment_: dict[str, str] = {}
        self.group_level_: dict[str, int] = {}

    # -- clés ---------------------------------------------------------------------------------
    def _level_keys(self, frame: pd.DataFrame) -> list[pd.Series]:
        return [segment_key(frame, lvl) for lvl in self.hierarchy]

    def fine_keys(self, df: pd.DataFrame) -> pd.Series:
        return segment_key(segment_frame(df, self.cfg), self.hierarchy[0])

    # -- calibration --------------------------------------------------------------------------
    def fit(self, df_cal: pd.DataFrame, y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> MondrianCQR:
        frame = segment_frame(df_cal.reset_index(drop=True), self.cfg)
        levels = self._level_keys(frame)
        scores = cqr_scores(y, q_lo, q_hi)
        fine = levels[0].to_numpy()

        # Agglomération ascendante : à chaque niveau, seuls les points pas encore rattachés sont
        # comptés ; un groupe est créé dès qu'il réunit ``min_size`` points. Le reliquat final
        # forme le groupe global « * ».
        assigned = np.full(fine.shape[0], None, dtype=object)
        self.assignment_ = {}
        self.group_level_ = {}
        for lvl_idx, lvl_keys in enumerate(levels):
            keys = lvl_keys.to_numpy()
            free = assigned == None  # noqa: E711 — comparaison élément par élément
            if not free.any():
                break
            last = lvl_idx == len(levels) - 1
            sizes = pd.Series(keys[free]).value_counts()
            for key, size in sizes.items():
                if size < self.min_size and not last:
                    continue
                members = free & (keys == key)
                assigned[members] = key
                self.group_level_[str(key)] = lvl_idx
                for fk in pd.unique(fine[members]):
                    self.assignment_[str(fk)] = str(key)

        # Partition de Mondrian : chaque point de calibration appartient à un seul groupe.
        self.group_scores_ = {g: scores[assigned == g] for g in self.group_level_}
        self.qhat_ = {g: conformal_quantile(s, self.alpha) for g, s in self.group_scores_.items()}
        return self

    # -- prédiction ---------------------------------------------------------------------------
    def groups_for(self, df: pd.DataFrame) -> np.ndarray:
        """Groupe de calibration de chaque ligne (repli hiérarchique pour les segments inédits)."""
        frame = segment_frame(df.reset_index(drop=True), self.cfg)
        levels = self._level_keys(frame)
        out = levels[0].map(self.assignment_)
        for lvl_keys in levels[1:]:
            missing = out.isna()
            if not missing.any():
                break
            candidates = lvl_keys[missing]
            known = candidates[candidates.isin(list(self.qhat_))]
            out.loc[known.index] = known
        return out.fillna("*").to_numpy(dtype=object)

    def qhat_for(self, df: pd.DataFrame, alpha: float | None = None) -> np.ndarray:
        groups = self.groups_for(df)
        if alpha is None:
            table = self.qhat_
        else:
            table = {g: conformal_quantile(s, alpha) for g, s in self.group_scores_.items()}
        return np.array([table.get(g, table.get("*", np.inf)) for g in groups], dtype=float)

    def predict(
        self, df: pd.DataFrame, q_lo: np.ndarray, q_hi: np.ndarray, alpha: float | None = None
    ) -> IntervalArrays:
        q = self.qhat_for(df, alpha)
        return IntervalArrays(np.asarray(q_lo, float) - q, np.asarray(q_hi, float) + q).clip_lower()

    def summary(self) -> pd.DataFrame:
        """Tableau des groupes de calibration : taille et correction Q̂ (pour le rapport)."""
        rows = [
            {"groupe": g, "n_calibration": int(s.size), "qhat_min": round(self.qhat_[g], 3)}
            for g, s in self.group_scores_.items()
        ]
        return pd.DataFrame(rows).sort_values("n_calibration", ascending=False).reset_index(drop=True)
