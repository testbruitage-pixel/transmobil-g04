"""EF2.6 — Expérience de validité : 100 tirages de la partition calibration / test.

À chaque tirage, on mélange un réservoir de points échangeables (le mois de calibration),
on en prend ``n`` pour calibrer et le reste pour tester. Conditionnellement à la calibration,
la couverture test suit approximativement (annexe E, Vovk 2012 ; Angelopoulos et Bates, §3) :

    couverture ~ Beta(n + 1 − l, l),   l = ⌊(n + 1) α⌋

On compare la distribution empirique des 100 couvertures à cette loi (moments, quantiles,
test de Kolmogorov–Smirnov).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from transmobil.conformal.base import conformal_quantile


@dataclass
class ValidityResult:
    method: str
    n_calibration: int
    alpha: float
    coverages: np.ndarray

    @property
    def beta_params(self) -> tuple[int, int]:
        n_plus_1 = self.n_calibration + 1
        ell = math.floor(n_plus_1 * self.alpha)
        return n_plus_1 - ell, ell

    def summary(self) -> dict[str, float]:
        a, b = self.beta_params
        theo = stats.beta(a, b)
        ks = stats.kstest(self.coverages, theo.cdf)
        return {
            "method": self.method,  # type: ignore[dict-item]
            "draws": int(self.coverages.size),
            "n_calibration": self.n_calibration,
            "empirical_mean": round(float(self.coverages.mean()), 5),
            "empirical_std": round(float(self.coverages.std(ddof=1)), 5),
            "beta_a": a,
            "beta_b": b,
            "beta_mean": round(float(theo.mean()), 5),
            "beta_std": round(float(theo.std()), 5),
            "share_below_target": round(float((self.coverages < 1 - self.alpha).mean()), 3),
            "ks_statistic": round(float(ks.statistic), 4),
            "ks_pvalue": round(float(ks.pvalue), 4),
        }


def coverage_draws(
    scores: np.ndarray, n_calibration: int, alpha: float, draws: int = 100, seed: int = 0, method: str = "cqr"
) -> ValidityResult:
    """Tirages de la partition sur un réservoir de scores de non-conformité.

    Pour la CQR comme pour le split conformal, « y couvert » ⇔ score ≤ Q̂ : il suffit donc de
    travailler sur les scores, ce qui rend l'expérience exacte et rapide.
    """
    s = np.asarray(scores, dtype=float)
    if n_calibration >= s.size:
        raise ValueError("n_calibration doit être inférieur à la taille du réservoir")
    rng = np.random.default_rng(seed)
    cov = np.empty(draws)
    for d in range(draws):
        perm = rng.permutation(s.size)
        cal, test = s[perm[:n_calibration]], s[perm[n_calibration:]]
        cov[d] = float(np.mean(test <= conformal_quantile(cal, alpha)))
    return ValidityResult(method, n_calibration, alpha, cov)


def plot_validity(results: list[ValidityResult], path: str) -> None:
    """Histogrammes des couvertures et densité Beta théorique (figure du rapport)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 3.6), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, res in zip(axes, results, strict=True):
        a, b = res.beta_params
        grid = np.linspace(res.coverages.min() - 0.02, min(res.coverages.max() + 0.02, 1.0), 400)
        ax.hist(
            res.coverages,
            bins=18,
            density=True,
            color="#1f6f78",
            alpha=0.75,
            edgecolor="white",
            label=f"{res.coverages.size} tirages",
        )
        ax.plot(grid, stats.beta(a, b).pdf(grid), color="#e07a1f", lw=2.2, label=f"Beta({a}, {b})")
        ax.axvline(1 - res.alpha, color="#333", ls="--", lw=1, label="1 − α = 0,90")
        ax.set_title(f"{res.method.upper()} — n = {res.n_calibration}")
        ax.set_xlabel("couverture empirique sur la partie test")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
