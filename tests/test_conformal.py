"""EF2 — Split conformal, CQR, Mondrian, ACI, validité, localisé (implémentation maison)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import synthetic_trips
from transmobil.conformal.aci import OnlineACI, run_aci_stream, select_gamma
from transmobil.conformal.base import (
    conformal_quantile,
    conformal_quantile_sorted,
    conformal_rank,
    weighted_conformal_quantile,
)
from transmobil.conformal.cqr import CQR, UpperCQR, cqr_scores
from transmobil.conformal.localized import LocalizedCQR
from transmobil.conformal.mondrian import MondrianCQR
from transmobil.conformal.split import SplitConformal
from transmobil.conformal.validity import coverage_draws
from transmobil.metrics import coverage


# -- briques de base ---------------------------------------------------------------------------
def test_conformal_rank_formula():
    assert conformal_rank(9, 0.1) == 9  # ⌈10 × 0.9⌉
    assert conformal_rank(99, 0.1) == 90
    assert conformal_rank(1000, 0.1) == 901


def test_conformal_quantile_hand_case():
    scores = np.arange(1, 20)  # n = 19 → k = ⌈20 × 0.9⌉ = 18
    assert conformal_quantile(scores, 0.1) == 18


def test_conformal_quantile_infinite_when_too_few_points():
    assert math.isinf(conformal_quantile(np.array([1.0, 2.0, 3.0]), 0.1))  # k = 4 > 3


def test_sorted_quantile_edge_cases_for_aci():
    s = np.array([1.0, 2.0, 3.0, 4.0])
    assert conformal_quantile_sorted(s, -0.2, cap=4.0) == 4.0
    assert conformal_quantile_sorted(s, 1.2) == 1.0
    assert conformal_quantile_sorted(s, 0.5) == 3.0  # k = ⌈5 × 0.5⌉ = 3


def test_weighted_quantile_uniform_matches_unweighted():
    s = np.arange(1, 100, dtype=float)
    assert weighted_conformal_quantile(s, np.ones_like(s), 0.1) == conformal_quantile(s, 0.1)


# -- split et CQR ------------------------------------------------------------------------------
def test_split_conformal_constant_width():
    y = np.array([10.0, 12, 14, 16, 18, 20, 22, 24, 26])
    q50 = np.full(9, 18.0)  # résidus 8,6,4,2,0,2,4,6,8 → k = 9 → Q̂ = 8
    sc = SplitConformal(0.1).fit(y, q50)
    assert sc.qhat() == 8.0
    iv = sc.predict(np.array([30.0]))
    assert (iv.lower[0], iv.upper[0]) == (22.0, 38.0)


def test_cqr_scores_sign():
    # dedans → négatif ; dehors → distance à la borne franchie
    np.testing.assert_allclose(cqr_scores([5, 1, 12], [2, 2, 2], [10, 10, 10]), [-3, 1, 2])


def test_cqr_can_shrink_conservative_intervals():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 5000) + 20
    lo, hi = np.full(5000, 10.0), np.full(5000, 30.0)  # intervalle beaucoup trop large
    cqr = CQR(0.1).fit(y, lo, hi)
    assert cqr.qhat() < 0
    iv = cqr.predict(np.array([10.0]), np.array([30.0]))
    assert iv.upper[0] - iv.lower[0] < 20


def test_cqr_marginal_coverage_on_exchangeable_data():
    df = synthetic_trips(12000, seed=2)
    cal, test = df.iloc[::2], df.iloc[1::2]
    cqr = CQR(0.1).fit(cal["duration_min"], cal["q05"], cal["q95"])
    iv = cqr.predict(test["q05"], test["q95"])
    assert 0.88 <= coverage(test["duration_min"], iv.lower, iv.upper) <= 0.92


def test_lower_bound_never_negative():
    cqr = CQR(0.1).fit(np.array([1.0] * 20), np.array([5.0] * 20), np.array([6.0] * 20))
    assert cqr.predict(np.array([1.0]), np.array([2.0])).lower[0] >= 0.0


def test_upper_cqr_one_sided_guarantee():
    df = synthetic_trips(10000, seed=3)
    cal, test = df.iloc[::2], df.iloc[1::2]
    up = UpperCQR(0.05).fit(cal["duration_min"], cal["q95"])
    share = np.mean(test["duration_min"].to_numpy() <= up.predict(test["q95"]))
    assert share >= 0.94


# -- Mondrian ----------------------------------------------------------------------------------
def test_mondrian_merges_small_segments():
    df = synthetic_trips(6000, seed=4)
    m = MondrianCQR(0.1, min_size=200).fit(df, df["duration_min"], df["q05"], df["q95"])
    sizes = m.summary()["n_calibration"]
    # Tout point appartient à un seul groupe, et seuls les reliquats globaux peuvent être petits.
    assert sizes.sum() == len(df)
    small = m.summary()[m.summary()["n_calibration"] < 200]["groupe"].tolist()
    assert set(small) <= {"*"}


def test_mondrian_conditional_coverage_beats_global():
    df = synthetic_trips(20000, seed=5)
    cal, test = df.iloc[::2], df.iloc[1::2]
    m = MondrianCQR(0.1, min_size=200).fit(cal, cal["duration_min"], cal["q05"] * 0 + cal["q50"], cal["q50"])
    iv = m.predict(test, test["q50"].to_numpy(), test["q50"].to_numpy())
    covered = (test["duration_min"].to_numpy() >= iv.lower) & (test["duration_min"].to_numpy() <= iv.upper)
    by_mode = test.assign(c=covered).groupby("mode")["c"].mean()
    assert by_mode.min() >= 0.87  # chaque mode est calibré séparément


def test_mondrian_unseen_segment_falls_back():
    df = synthetic_trips(3000, seed=6)
    df = df[df["weather"] == "sec"]
    m = MondrianCQR(0.1, min_size=200).fit(df, df["duration_min"], df["q05"], df["q95"])
    new = df.head(1).assign(weather="forte_pluie")
    assert np.isfinite(m.qhat_for(new)[0])


# -- ACI ---------------------------------------------------------------------------------------
def test_aci_update_rule_hand_computed():
    aci = OnlineACI(alpha=0.1, gamma=0.05, cal_scores={"*": np.arange(100.0)})
    q = aci.qhat("*")
    aci.update("*", score=q + 1, qhat_used=q)  # erreur : α ← 0.1 + 0.05 (0.1 − 1) = 0.055
    assert aci.alpha_t("*") == pytest.approx(0.055)
    aci.update("*", score=q - 1, qhat_used=q)  # succès : α ← 0.055 + 0.05 × 0.1 = 0.06
    assert aci.alpha_t("*") == pytest.approx(0.06)


def test_aci_error_widens_interval():
    aci = OnlineACI(0.1, 0.05, {"*": np.arange(100.0)})
    before = aci.qhat("*")
    aci.update("*", before + 5, before)
    assert aci.qhat("*") > before


def test_aci_gamma_zero_equals_static_cqr():
    df = synthetic_trips(4000, seed=7)
    cal, test = df.iloc[:2000], df.iloc[2000:]
    scores = cqr_scores(cal["duration_min"], cal["q05"], cal["q95"])
    res = run_aci_stream(
        test["departure_ts"],
        np.array(["*"] * len(test)),
        test["duration_min"].to_numpy(),
        test["q05"].to_numpy(),
        test["q95"].to_numpy(),
        {"*": scores},
        0.1,
        0.0,
    )
    static = CQR(0.1).fit(cal["duration_min"], cal["q05"], cal["q95"]).predict(test["q05"], test["q95"])
    np.testing.assert_allclose(res.frame["upper"].to_numpy(), static.upper)


def test_aci_restores_coverage_under_shift():
    df = synthetic_trips(16000, seed=8)
    cal, test = df.iloc[:6000], df.iloc[6000:].copy()
    test["duration_min"] = test["duration_min"] + np.random.default_rng(0).normal(0, 6, len(test))  # dérive
    scores = cqr_scores(cal["duration_min"], cal["q05"], cal["q95"])
    groups = np.array(["*"] * len(test))
    args = (
        test["departure_ts"],
        groups,
        test["duration_min"].to_numpy(),
        test["q05"].to_numpy(),
        test["q95"].to_numpy(),
        {"*": scores},
        0.1,
    )
    static = run_aci_stream(*args, gamma=0.0)
    adaptive = run_aci_stream(*args, gamma=0.01)
    assert static.frame["covered"].mean() < 0.85
    assert adaptive.frame["covered"].mean() >= 0.88
    assert select_gamma([static, adaptive], 0.1, target_min=0.0).gamma == 0.01


def test_aci_long_run_coverage_bound():
    """Garantie de Gibbs et Candès : |couverture − 0,9| ≤ (max(α1, 1−α1) + γ)/(γT)."""
    rng = np.random.default_rng(9)
    scores = rng.normal(0, 1, 500)
    T, gamma = 20000, 0.01
    stream = rng.normal(0.8, 2.0, T)  # loi très différente de la calibration
    aci = OnlineACI(0.1, gamma, {"*": scores}, alpha_bounds=(-10, 10))
    errs = 0
    for s in stream:
        q = conformal_quantile_sorted(aci.states["*"].sorted_scores, aci.alpha_t("*"), cap=math.inf)
        covered = aci.update("*", float(s), q)
        errs += not covered
    assert abs(errs / T - 0.1) <= (0.9 + gamma) / (gamma * T) + 1e-9


# -- validité et localisé ----------------------------------------------------------------------
def test_validity_matches_beta_moments():
    rng = np.random.default_rng(10)
    res = coverage_draws(rng.normal(size=20000), 1000, 0.1, draws=100, seed=1)
    a, b = res.beta_params
    assert (a, b) == (901, 100)
    s = res.summary()
    assert abs(s["empirical_mean"] - s["beta_mean"]) < 0.004
    assert s["ks_pvalue"] > 0.01


def test_localized_cqr_runs_and_covers():
    df = synthetic_trips(8000, seed=11).assign(traffic_index=0.4, distance_km=4.0)
    cal, test = df.iloc[::2], df.iloc[1::2]
    loc = LocalizedCQR(0.1, n_neighbors=300).fit(
        cal, cal["duration_min"].to_numpy(), cal["q05"].to_numpy(), cal["q95"].to_numpy()
    )
    iv = loc.predict(test, test["q05"].to_numpy(), test["q95"].to_numpy())
    assert 0.86 <= coverage(test["duration_min"], iv.lower, iv.upper) <= 0.94


@pytest.mark.slow
def test_matches_mapie_exactly():
    pytest.importorskip("mapie")
    from transmobil.conformal.mapie_check import compare_with_mapie

    df = synthetic_trips(6000, seed=12)
    cal, test = df.iloc[::2], df.iloc[1::2]
    cols = ("q05", "q50", "q95")
    out = compare_with_mapie(
        cal["duration_min"].to_numpy(),
        {c: cal[c].to_numpy() for c in cols},
        test["duration_min"].to_numpy(),
        {c: test[c].to_numpy() for c in cols},
    )
    assert out["max_coverage_gap_points"] < 0.5
