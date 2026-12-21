"""Pipeline hors ligne de calibration et d'évaluation conforme (rôle B).

    python -m transmobil.conformal.pipeline calibrate   # ajuste et sauvegarde le service
    python -m transmobil.conformal.pipeline evaluate    # métriques, figures, metrics.json

Le pipeline est déterministe (graine fixée dans ``config/conformal.yaml``) : relancé, il
reproduit ``metrics.json`` à l'identique, bien en deçà de la tolérance de ± 0,005.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from transmobil import ARTIFACTS, PROJECT_ROOT
from transmobil.conformal.aci import ACIResult, run_aci_stream, select_gamma
from transmobil.conformal.config import load_config
from transmobil.conformal.cqr import CQR, cqr_scores
from transmobil.conformal.datasets import Splits, load_trips, temporal_split
from transmobil.conformal.localized import LocalizedCQR
from transmobil.conformal.mondrian import MondrianCQR
from transmobil.conformal.quantile_source import available_models, load_predictions, reference_predictions
from transmobil.conformal.service import ConformalService
from transmobil.conformal.split import SplitConformal
from transmobil.conformal.stress import apply_drift
from transmobil.conformal.validity import coverage_draws, plot_validity
from transmobil.metrics import (
    coverage_by_segment,
    interval_report,
    pinball_mean,
    rolling_coverage,
)
from transmobil.metrics.report import update_metrics
from transmobil.quantile.baseline import LineSlotMeanBaseline

OUT_DIR = ARTIFACTS / "conformal"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"
SIMULATED_TEST = PROJECT_ROOT / "data" / "processed" / "test_simulated_10_12.parquet"


@dataclass
class Context:
    cfg: dict[str, Any]
    splits: Splits
    model_name: str
    q: dict[str, pd.DataFrame]  # quantiles prédits par partie : calib, valid
    reference: Any | None  # prédicteur servant les nouveaux trajets (modèle d'A ou référence de B)


def _log(msg: str) -> None:
    print(f"[conformal] {msg}", flush=True)


def build_context() -> Context:
    cfg = load_config()
    splits = temporal_split(load_trips())
    models = available_models()
    if models:
        # Modèle principal = meilleure perte pinball *sur la calibration* (le mois de validation
        # reste intouché pour l'évaluation).
        scores = {
            m: pinball_mean(splits.calib["duration_min"], load_predictions(m, "calib", splits.calib)) for m in models
        }
        name = min(scores, key=lambda m: scores[m])
        q = {p: load_predictions(name, p, getattr(splits, p)) for p in ("calib", "valid")}
        _log(f"modèles d'A détectés {scores} -> modèle principal : {name}")
        from transmobil.quantile.serving import QuantileModelAdapter

        predictor = QuantileModelAdapter.load(name) if QuantileModelAdapter.available(name) else None
        return Context(cfg, splits, name, q, predictor)
    _log("modèles d'A absents : modèle de référence de B utilisé (substitut)")
    model, q = reference_predictions(splits.train, {"calib": splits.calib, "valid": splits.valid})
    return Context(cfg, splits, model.name, q, model)


def calibrate(ctx: Context | None = None) -> ConformalService:
    ctx = ctx or build_context()
    cfg = ctx.cfg
    service = ConformalService.fit(
        ctx.splits.calib,
        ctx.q["calib"],
        alpha=cfg["alpha"],
        gamma=cfg["aci"]["selected_gamma"],
        quantile_model=ctx.model_name,
        min_size=cfg["mondrian"]["min_calibration_points"],
        window_days=cfg["aci"]["score_window_days"],
    )
    path = service.save()
    if ctx.reference is not None and ctx.model_name == "reference_b":
        import pickle

        with (OUT_DIR / "reference_model.pkl").open("wb") as fh:
            pickle.dump(ctx.reference, fh)
    _log(f"service de calibration sauvegardé : {path.relative_to(PROJECT_ROOT)}")
    return service


def _aci_streams(ctx: Context, mondrian: MondrianCQR) -> dict[str, tuple[pd.DataFrame, np.ndarray, pd.DataFrame]]:
    """Flux sur lesquels éprouver l'ACI : validation, validation avec dérive, test simulé (si A l'a livré)."""
    valid, qv = ctx.splits.valid, ctx.q["valid"]
    y = valid["duration_min"].to_numpy(dtype=float)
    streams = {"validation": (valid, y, qv), "derive_stress": (valid, apply_drift(valid, y, ctx.cfg), qv)}
    if SIMULATED_TEST.exists() and ctx.reference is not None:
        test = pd.read_parquet(SIMULATED_TEST)
        test["departure_ts"] = pd.to_datetime(test["departure_ts"])
        streams["test_simule_10_12"] = (
            test,
            test["duration_min"].to_numpy(float),
            ctx.reference.predict_quantiles(test),
        )
    return streams


def evaluate(ctx: Context | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = ctx or build_context()
    cfg, alpha = ctx.cfg, ctx.cfg["alpha"]
    sp = ctx.splits
    yc, yv = sp.calib["duration_min"].to_numpy(float), sp.valid["duration_min"].to_numpy(float)
    qc, qv = ctx.q["calib"], ctx.q["valid"]
    report: dict[str, Any] = {"quantile_model": ctx.model_name, "alpha": alpha}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # EF1.1 — baseline et intervalle naïf
    base = LineSlotMeanBaseline().fit(sp.train, sp.train["duration_min"])
    lo, hi = base.predict_interval(sp.valid)
    intervals: dict[str, dict[str, float]] = {"naive": interval_report(yv, lo, hi, alpha)}

    # EF2.1 — split conformal autour de q50
    split = SplitConformal(alpha).fit(yc, qc["q50"].to_numpy())
    iv = split.predict(qv["q50"].to_numpy())
    intervals["split"] = interval_report(yv, iv.lower, iv.upper, alpha)

    # EF2.2 — CQR sur q05/q95 (modèle principal + tous les modèles d'A disponibles)
    cqr = CQR(alpha).fit(yc, qc["q05"], qc["q95"])
    iv_cqr = cqr.predict(qv["q05"], qv["q95"])
    intervals["cqr"] = interval_report(yv, iv_cqr.lower, iv_cqr.upper, alpha)
    report["raw_quantile_interval"] = interval_report(yv, qv["q05"], qv["q95"], alpha)
    report["cqr_qhat"] = round(float(cqr.qhat_ or 0.0), 4)
    per_model = {}
    for m in available_models():
        mc, mv = load_predictions(m, "calib", sp.calib), load_predictions(m, "valid", sp.valid)
        ivm = CQR(alpha).fit(yc, mc["q05"], mc["q95"]).predict(mv["q05"], mv["q95"])
        per_model[m] = {
            "raw": interval_report(yv, mv["q05"], mv["q95"], alpha),
            "cqr": interval_report(yv, ivm.lower, ivm.upper, alpha),
        }
    report["cqr_per_model"] = per_model

    # EF2.3 — Mondrian
    mondrian = MondrianCQR(alpha, min_size=cfg["mondrian"]["min_calibration_points"]).fit(
        sp.calib, yc, qc["q05"].to_numpy(), qc["q95"].to_numpy()
    )
    iv_m = mondrian.predict(sp.valid, qv["q05"].to_numpy(), qv["q95"].to_numpy())
    groups_v = mondrian.groups_for(sp.valid)
    seg_m = coverage_by_segment(yv, iv_m.lower, iv_m.upper, groups_v)
    seg_c = coverage_by_segment(yv, iv_cqr.lower, iv_cqr.upper, groups_v)
    intervals["mondrian"] = {
        **interval_report(yv, iv_m.lower, iv_m.upper, alpha),
        "worst_segment_coverage": round(float(seg_m["coverage"].min()), 6),
    }
    report["mondrian_groups"] = mondrian.summary().to_dict(orient="records")
    report["segment_coverage"] = (
        seg_m.rename(columns={"coverage": "mondrian", "mean_width": "width_mondrian"})
        .join(seg_c[["coverage"]].rename(columns={"coverage": "cqr"}))
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )
    report["cqr_worst_segment_coverage"] = round(float(seg_c["coverage"].min()), 6)

    # EF2.4 — ACI : grille de γ sur chaque flux
    groups_c = mondrian.groups_for(sp.calib)
    ts_c = sp.calib["departure_ts"].to_numpy(dtype="datetime64[s]")
    cal_scores = {g: cqr_scores(yc, qc["q05"], qc["q95"])[groups_c == g] for g in mondrian.group_scores_}
    cal_ts = {g: ts_c[groups_c == g] for g in mondrian.group_scores_}
    window = cfg["aci"]["score_window_days"]
    aci_report: dict[str, Any] = {}
    grids: dict[str, list[ACIResult]] = {}
    for name, (df, y, q) in _aci_streams(ctx, mondrian).items():
        grp = mondrian.groups_for(df)
        grids[name] = [
            run_aci_stream(
                df["departure_ts"],
                grp,
                y,
                q["q05"].to_numpy(),
                q["q95"].to_numpy(),
                cal_scores,
                alpha,
                g,
                cal_ts,
                window if g > 0 else None,
            )
            for g in cfg["aci"]["gammas"]
        ]
        aci_report[name] = {
            "grid": [r.summary(alpha) for r in grids[name]],
            "selected_gamma": select_gamma(grids[name], alpha).gamma,
        }
    report["aci"] = aci_report
    # γ retenu sur le flux de dérive (le plus exigeant), puis appliqué tel quel au flux évalué :
    # le test simulé des mois 10–12 s'il est livré par A, sinon le flux de dérive.
    gamma = aci_report["derive_stress"]["selected_gamma"]
    stream_for_metrics = "test_simule_10_12" if "test_simule_10_12" in grids else "derive_stress"
    static = grids[stream_for_metrics][0]
    chosen = next(r for r in grids[stream_for_metrics] if r.gamma == gamma)
    s = chosen.summary(alpha)
    intervals["aci"] = {k: s[k] for k in ("coverage", "mean_width", "gamma", "rolling_7d_min_coverage")}
    report["aci_metrics_stream"] = stream_for_metrics
    _plot_aci(static, chosen, FIG_DIR / "aci_rolling_coverage.png", alpha)
    chosen.frame.to_parquet(OUT_DIR / "aci_stream.parquet")
    static.frame.to_parquet(OUT_DIR / "static_stream.parquet")

    # EF2.6 — validité (100 tirages) ; EF2.5 — MAPIE
    vcfg = cfg["validity"]
    validity = [
        coverage_draws(
            cqr_scores(yc, qc["q05"], qc["q95"]), vcfg["n_calibration"], alpha, vcfg["draws"], cfg["seed"], "cqr"
        ),
        coverage_draws(
            np.abs(yc - qc["q50"].to_numpy()), vcfg["n_calibration"], alpha, vcfg["draws"], cfg["seed"], "split"
        ),
    ]
    report["validity"] = [v.summary() for v in validity]
    plot_validity(validity, str(FIG_DIR / "validity_beta.png"))
    try:
        from transmobil.conformal.mapie_check import compare_with_mapie

        report["mapie"] = compare_with_mapie(
            yc,
            {c: qc[c].to_numpy() for c in ("q05", "q50", "q95")},
            yv,
            {c: qv[c].to_numpy() for c in ("q05", "q50", "q95")},
            alpha,
        )
    except ImportError:
        report["mapie"] = {"status": "mapie non installé"}

    # Bonus — CQR localisée
    loc = LocalizedCQR(alpha, cfg["localized"]["n_neighbors"]).fit(
        sp.calib, yc, qc["q05"].to_numpy(), qc["q95"].to_numpy()
    )
    iv_l = loc.predict(sp.valid, qv["q05"].to_numpy(), qv["q95"].to_numpy())
    seg_l = coverage_by_segment(yv, iv_l.lower, iv_l.upper, groups_v)
    report["localized"] = {
        **interval_report(yv, iv_l.lower, iv_l.upper, alpha),
        "worst_segment_coverage": round(float(seg_l["coverage"].min()), 6),
        "n_neighbors": cfg["localized"]["n_neighbors"],
    }

    report["intervals"] = intervals
    report["runtime_s"] = round(time.perf_counter() - t0, 1)
    (OUT_DIR / "report_b.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    update_metrics({"alpha": alpha, "intervals": intervals})
    _plot_segments(report["segment_coverage"], FIG_DIR / "segment_coverage.png", alpha)
    _log(f"évaluation terminée en {report['runtime_s']} s — metrics.json mis à jour")
    for k, v in intervals.items():
        _log(f"  {k:9s} {v}")
    return report


# -- figures du rapport ------------------------------------------------------------------------
def _plot_aci(static: ACIResult, aci: ACIResult, path: Path, alpha: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    for res, label, color in ((static, "CQR Mondrian statique", "#9aa5b1"), (aci, f"ACI γ = {aci.gamma}", "#0f766e")):
        roll = rolling_coverage(res.frame["ts"], res.frame["covered"], "7D")
        roll = roll[roll.index >= roll.index.min() + pd.Timedelta("1D")]
        ax1.plot(roll.index, roll.to_numpy(), color=color, lw=2, label=label)
    ax1.axhline(1 - alpha, color="#111827", ls="--", lw=1, label="cible 0,90")
    ax1.axhspan(0.0, 0.85, color="#dc2626", alpha=0.06)
    ax1.axhline(0.85, color="#dc2626", lw=0.8, ls=":", label="seuil d'alerte 0,85")
    ax1.set_ylim(0.70, 0.97)
    ax1.set_ylabel("couverture glissante 7 j")
    ax1.legend(frameon=False, ncol=4, fontsize=8, loc="lower left")
    daily = aci.frame.set_index("ts")["alpha_t"].resample("6h").mean()
    ax2.plot(daily.index, daily.to_numpy(), color="#b45309", lw=1.6)
    ax2.axhline(alpha, color="#111827", ls="--", lw=1)
    ax2.set_ylabel("α_t moyen")
    import matplotlib.dates as mdates

    ax2.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=10))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_segments(rows: list[dict[str, Any]], path: Path, alpha: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(rows).sort_values("mondrian")
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(df) + 1.2))
    y = np.arange(len(df))
    ax.scatter(df["cqr"], y, color="#9aa5b1", label="CQR globale", zorder=3)
    ax.scatter(df["mondrian"], y, color="#0f766e", label="CQR Mondrian", zorder=3)
    for i, (a, b) in enumerate(zip(df["cqr"], df["mondrian"], strict=True)):
        ax.plot([a, b], [i, i], color="#cbd5e1", lw=1.5, zorder=2)
    ax.axvline(1 - alpha, color="#111827", ls="--", lw=1)
    ax.axvline(0.85, color="#dc2626", ls=":", lw=1)
    ax.set_yticks(y, df["segment"])
    ax.set_xlabel("couverture sur la validation (septembre)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Calibration conforme TransMobil (rôle B)")
    parser.add_argument("command", choices=["calibrate", "evaluate", "all"])
    args = parser.parse_args(argv)
    ctx = build_context()
    if args.command in ("calibrate", "all"):
        calibrate(ctx)
    if args.command in ("evaluate", "all"):
        evaluate(ctx)


if __name__ == "__main__":
    main()
