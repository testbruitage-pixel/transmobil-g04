"""Onglet « Supervision Couverture » (EF4.3, rôle A — mise en page de la maquette, données réelles).

Sources, par ordre de priorité :

1. le flux de test évalué par ``make evaluate`` (``artifacts/conformal/aci_stream.parquet`` et
   ``static_stream.parquet``) : couverture glissante par mode et par segment, ACI contre CQR statique ;
2. l'API en direct (``GET /coverage``, ``GET /health``) si ``TRANSMOBIL_API_URL`` est renseignée ;
3. l'historique du rejeu (``artifacts/replay_history.csv``) produit par ``make replay``.

Aucune valeur n'est inventée : sans données, la page explique comment les produire.
"""

from __future__ import annotations

import json
import os

import altair as alt
import httpx
import pandas as pd
import streamlit as st

from transmobil import ARTIFACTS

TERRA, AMBER, BROWN, INK, GREY, GREEN, TRACK = (
    "#C2410C", "#D98E2B", "#7C2D12", "#291D18", "#8C7B70", "#3F7D58", "#F5EFE6"
)  # fmt: skip
MODES = {"brt": "BRT", "bus": "Bus", "minibus": "Minibus Tata", "reliquat": "Reliquat"}
MODE_COLORS = {"BRT": TERRA, "Bus": AMBER, "Minibus Tata": BROWN, "Reliquat": GREY}
WEATHER = {"sec": "Temps sec", "pluie_legere": "Pluie légère", "pluie_forte": "Forte pluie"}
ALERT, TARGET, MIN_RETURNS = 0.85, 0.90, 100  # même règle que l'API (fausses alertes < 5 %)
API_URL = os.environ.get("TRANSMOBIL_API_URL") or os.environ.get("API_BASE_URL")


@st.cache_data(ttl=10, show_spinner=False)
def api_get(path: str, params: dict | None = None) -> dict | None:
    if not API_URL:
        return None
    try:
        resp = httpx.get(f"{API_URL.rstrip('/')}{path}", params=params, timeout=3.0)
        return resp.json() if resp.is_success else None
    except httpx.HTTPError:
        return None


def mode_of(segment: str) -> str:
    return segment.split("|")[0] if segment != "*" else "reliquat"


def weather_of(segment: str) -> str | None:
    parts = segment.split("|")
    return parts[2] if len(parts) == 3 else None


def pretty(segment: str) -> str:
    """``minibus|pointe|pluie_legere`` → « Minibus Tata · pointe · pluie légère »."""
    if segment == "*":
        return "Reliquat (tous modes)"
    parts = segment.split("|")
    head = MODES.get(parts[0], parts[0])
    if len(parts) == 1:
        return f"{head} · reliquat"
    return " · ".join([head, parts[1], WEATHER.get(parts[2], parts[2]).lower()])


@st.cache_data(show_spinner="Lecture du flux évalué…")
def load_streams() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    aci, static = ARTIFACTS / "conformal" / "aci_stream.parquet", ARTIFACTS / "conformal" / "static_stream.parquet"
    if not (aci.exists() and static.exists()):
        return None
    frames = []
    for path in (aci, static):
        f = pd.read_parquet(path)
        f["mode"] = f["group"].map(mode_of).map(MODES)
        f["meteo"] = f["group"].map(weather_of)
        frames.append(f)
    return frames[0], frames[1]


@st.cache_data(show_spinner=False)
def selected_gamma() -> float | None:
    report = ARTIFACTS / "conformal" / "report_b.json"
    if not report.exists():
        return None
    aci = json.loads(report.read_text(encoding="utf-8")).get("aci", {})
    return aci.get(aci.get("aci_metrics_stream", "test_simule_10_12"), {}).get("selected_gamma")


def rolling_by(frame: pd.DataFrame, window: str, key: str | None = None, step: str = "6h") -> pd.DataFrame:
    """Couverture glissante (fenêtre calendaire) échantillonnée à pas fixe, globale ou par ``key``."""
    groups = [("Global", frame)] if key is None else list(frame.groupby(key))
    out = []
    for name, g in groups:
        s = g.set_index("ts")["covered"].astype(float).sort_index().rolling(window, min_periods=30).mean()
        # Même convention que metrics.json : la première fenêtre, incomplète, n'est pas jugée.
        s = s[s.index >= s.index.min() + pd.Timedelta(window)]
        s = s.resample(step).last().dropna()
        out.append(pd.DataFrame({"ts": s.index, "coverage": s.to_numpy(), "serie": name}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ts", "coverage", "serie"])


def pct(x: float) -> str:
    return f"{x * 100:.1f} %".replace(".", ",")


streams = load_streams()
health = api_get("/health")
if streams is None:
    st.info(
        "Aucun flux évalué. Lancer `make train calibrate evaluate` (ou `make replay` avec l'API) "
        "pour alimenter cette page.",
        icon=":material/info:",
    )
    st.stop()
aci_all, static_all = streams

# -- filtres (colonne de gauche) ----------------------------------------------------------------
left, main = st.columns([1, 3.7], gap="medium")
with left, st.container(border=True):
    st.markdown("**:material/tune: Filtres de supervision**")
    mode_label = st.selectbox("Mode de transport", ["Tout", "BRT", "Bus", "Minibus Tata"])
    weathers = [w for w in WEATHER if w in set(aci_all["meteo"].dropna())]
    meteo_label = st.selectbox("Conditions météo", ["Toutes"] + [WEATHER[w] for w in weathers])
    horizon = st.selectbox("Horizon glissant", [3, 7, 14], index=1, format_func=lambda d: f"{d} jours")
    st.selectbox(
        "Seuil cible d'erreur",
        ["α = 0,10 / cible 90 %"],
        disabled=True,
        help="Fixé à la calibration : intervalles à 90 %, alerte sous 85 % sur la fenêtre glissante.",
    )
    with st.container(border=True):
        gamma = selected_gamma()
        replay = ARTIFACTS / "replay_history.csv"
        st.markdown("**Adaptation conforme (ACI)**")
        st.caption(
            "Statut : actif  \n"
            f"Gamma ACI : {gamma if gamma is not None else '—'}".replace(".", ",")
            + "  \nDernier rejeu : "
            + (
                "en direct (API)"
                if health
                else pd.Timestamp(replay.stat().st_mtime, unit="s").strftime("%d/%m/%Y %H:%M")
                if replay.exists()
                else "aucun"
            )
        )



@st.cache_data(show_spinner=False, max_entries=64)
def summarize(mode_label: str, meteo_label: str, horizon: int) -> dict | None:
    """Tous les agrégats de la page pour une combinaison de filtres (recalculés une seule fois)."""
    aci, static = load_streams()
    if mode_label != "Tout":
        aci, static = aci[aci["mode"] == mode_label], static[static["mode"] == mode_label]
    if meteo_label != "Toutes":
        code = next(k for k, v in WEATHER.items() if v == meteo_label)
        aci, static = aci[aci["meteo"] == code], static[static["meteo"] == code]
    if aci.empty:
        return None

    end = aci["ts"].max()
    last = aci[aci["ts"] > end - pd.Timedelta(days=horizon)].assign(width=lambda d: d["upper"] - d["lower"])
    seg_last = (
        last.groupby("group")
        .agg(
            retours=("covered", "size"),
            couverture=("covered", "mean"),
            largeur=("width", "mean"),
            alpha_t=("alpha_t", "last"),
            borne_basse=("lower", "mean"),
            duree_reelle=("y", "mean"),
            borne_haute=("upper", "mean"),
        )
        .reset_index()
        .rename(columns={"group": "segment"})
        .sort_values("couverture")
    )
    seg_last["libelle"] = seg_last["segment"].map(pretty)
    seg_last["mode"] = seg_last["segment"].map(mode_of).map(MODES)
    seg_last["statut"] = seg_last.apply(
        lambda r: "Alerte" if r["couverture"] < ALERT and r["retours"] >= MIN_RETURNS else "Conforme", axis=1
    )
    daily = (
        aci.assign(day=aci["ts"].dt.floor("D"), width=aci["upper"] - aci["lower"])
        .groupby("day")
        .agg(couverture=("covered", "mean"), largeur=("width", "mean"))
    )
    roll = rolling_by(aci[aci["mode"] != "Reliquat"], f"{horizon}D", key="mode", step="1D")
    return {
        "start": aci["ts"].min(),
        "end": end,
        "coverage": last["covered"].mean(),
        "width": last["width"].mean(),
        "seg_last": seg_last,
        "daily": daily,
        "roll": roll[roll["ts"] > end - pd.Timedelta(days=30)],
        "roll_aci": rolling_by(aci, f"{horizon}D").assign(serie="ACI"),
        "roll_static": rolling_by(static, f"{horizon}D").assign(serie="CQR statique (sans ACI)"),
    }


view = summarize(mode_label, meteo_label, horizon)
with main:
    if view is None:
        st.warning("Aucun trajet pour cette combinaison de filtres.", icon=":material/filter_alt_off:")
        st.stop()

    end, seg_last, daily = view["end"], view["seg_last"], view["daily"]
    alerts = seg_last[seg_last["statut"] == "Alerte"]

    # -- bandeau d'alerte ----------------------------------------------------------------------
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        if len(alerts):
            worst = alerts.iloc[0]
            st.error(
                f"**ALERTE :** couverture glissante < 85 % sur le segment {worst['libelle']} "
                f"({pct(worst['couverture'])}) | seuil de tolérance non atteint",
                icon=":material/warning:",
            )
            with st.popover("Détails de l'alerte", icon=":material/info:"):
                st.dataframe(
                    alerts[["libelle", "retours", "couverture", "largeur"]],
                    hide_index=True,
                    alt="Segments en alerte",
                    column_config={
                        "libelle": "segment",
                        "couverture": st.column_config.NumberColumn("couverture", format="percent"),
                        "largeur": st.column_config.NumberColumn("largeur (min)", format="%.1f"),
                    },
                )
                st.caption("L'ACI élargit déjà les intervalles de ces segments à chaque trajet manqué.")
        else:
            st.success(
                f"Tous les segments respectent le seuil de 85 % sur les {horizon} derniers jours.",
                icon=":material/verified:",
            )

    # -- indicateurs clés ----------------------------------------------------------------------
    with st.container(horizontal=True, gap="medium"):
        with st.container(border=True):
            st.metric(
                f"Couverture globale ({horizon} jours)",
                pct(view["coverage"]),
                chart_data=daily["couverture"].tail(max(horizon, 7)).round(3).tolist(),
                chart_type="line",
            )
            st.caption("Cible nominale : 90 % (conforme Romano et al., 2019)")
        with st.container(border=True):
            delta = daily["largeur"].iloc[-1] - daily["largeur"].iloc[-2] if len(daily) > 1 else None
            st.metric(
                "Largeur moyenne d'intervalle",
                f"{view['width']:.1f} min".replace(".", ","),
                delta=None if delta is None else f"{delta:+.1f} min".replace(".", ","),
                delta_color="inverse",
                delta_description="vs veille",
            )
            st.caption("Marge adaptative ACI")
        with st.container(border=True):
            st.metric("Taux d'erreur dynamique (αₜ)", f"{seg_last['alpha_t'].mean():.3f}".replace(".", ","))
            st.caption("Cible α = 0,10 (mise à jour ACI en ligne)")

    # -- graphiques ----------------------------------------------------------------------------
    chart_left, chart_right = st.columns([1.15, 1], gap="medium")
    with chart_left, st.container(border=True, height="stretch"):
        st.markdown(f"**Évolution de la couverture empirique glissante sur {horizon} jours**")
        roll = view["roll"]
        st.caption("Couverture glissante par mode, un point par jour · 30 derniers jours du flux")
        modes = [m for m in MODE_COLORS if m in set(roll["serie"])]
        rules = pd.DataFrame({"y": [TARGET, ALERT], "serie": ["Cible 90 %", "Alerte 85 %"]})
        color = alt.Color(
            "serie:N",
            scale=alt.Scale(
                domain=modes + ["Cible 90 %", "Alerte 85 %"],
                range=[MODE_COLORS[m] for m in modes] + [GREEN, TERRA],
            ),
            legend=alt.Legend(orient="bottom", title=None, columns=3),
        )
        lines = (
            alt.Chart(roll)
            .mark_line(strokeWidth=2.4, point=alt.OverlayMarkDef(size=28, filled=True))
            .encode(
                x=alt.X("ts:T", title=None, axis=alt.Axis(format="%d %b", grid=False)),
                y=alt.Y(
                    "coverage:Q", title=None, scale=alt.Scale(domain=[0.75, 1.0]), axis=alt.Axis(format="%")
                ),
                color=color,
                tooltip=[
                    alt.Tooltip("ts:T", title="jour", format="%d/%m/%Y"),
                    alt.Tooltip("serie:N", title="mode"),
                    alt.Tooltip("coverage:Q", title="couverture", format=".1%"),
                ],
            )
        )
        ref = alt.Chart(rules).mark_rule(strokeDash=[6, 4], strokeWidth=1.6).encode(y="y:Q", color=color)
        st.altair_chart((lines + ref).properties(height=320), alt="Couverture glissante par mode de transport")

    with chart_right, st.container(border=True, height="stretch"):
        st.markdown("**Intervalles conformes par mode & segment**")
        st.caption(f"Moyennes sur {horizon} jours des intervalles calibrés (CQR + ACI) · 5 segments les moins couverts")
        top = seg_last[seg_last["retours"] >= 30].head(5)
        base = alt.Chart(top).encode(y=alt.Y("libelle:N", sort=None, title=None, axis=alt.Axis(labelLimit=240)))
        xmax = float(top["borne_haute"].max()) * 1.15 if len(top) else 60.0
        track = base.mark_bar(height=14, cornerRadius=7, color=TRACK).encode(
            x=alt.X("zero:Q", title="durée (min)", scale=alt.Scale(domain=[0, xmax])), x2="xmax:Q"
        )
        band = base.mark_bar(height=14, cornerRadius=7).encode(
            x="borne_basse:Q",
            x2="borne_haute:Q",
            color=alt.Color("mode:N", scale=alt.Scale(domain=list(MODE_COLORS), range=list(MODE_COLORS.values())), legend=None),
            tooltip=[
                alt.Tooltip("libelle:N", title="segment"),
                alt.Tooltip("borne_basse:Q", title="borne basse (min)", format=".1f"),
                alt.Tooltip("duree_reelle:Q", title="durée réelle (min)", format=".1f"),
                alt.Tooltip("borne_haute:Q", title="borne haute (min)", format=".1f"),
                alt.Tooltip("couverture:Q", format=".1%"),
            ],
        )
        dot = base.mark_point(size=110, filled=True, color="#FFFBF5", stroke=INK, strokeWidth=1.5).encode(
            x="duree_reelle:Q"
        )
        lo_txt = base.mark_text(align="right", dx=-6, fontSize=11, color=INK).encode(
            x="borne_basse:Q", text=alt.Text("borne_basse:Q", format=".0f")
        )
        hi_txt = base.mark_text(align="left", dx=6, fontSize=11, color=INK).encode(
            x="borne_haute:Q", text=alt.Text("borne_haute:Q", format=".0f")
        )
        mid_txt = base.mark_text(dy=16, fontSize=11, fontWeight="bold", color=TERRA).encode(
            x="duree_reelle:Q", text=alt.Text("duree_reelle:Q", format=".0f")
        )
        layered = (track + band + dot + lo_txt + hi_txt + mid_txt).transform_calculate(zero="0", xmax=str(xmax))
        st.altair_chart(layered.properties(height=alt.Step(52)), alt="Intervalle moyen et durée réelle par segment")
        with st.container(horizontal=True, gap="small"):
            st.badge("Borne basse → haute (90 %)", icon=":material/straighten:", color="primary")
            st.badge("Durée réelle moyenne", icon=":material/radio_button_unchecked:", color="gray")

    # -- analyse détaillée ---------------------------------------------------------------------
    with st.expander("Analyse détaillée : ACI contre CQR statique, détail par segment", icon=":material/analytics:"):
        st.caption(
            f"Flux de test {view['start']:%d/%m} → {end:%d/%m/%Y} : mois 10–12 simulés (nouvelle ligne BRT dès "
            "octobre, saison sèche en novembre), rejoués dans l'ordre avec mise à jour de l'ACI après chaque trajet."
        )
        roll_aci, roll_static = view["roll_aci"], view["roll_static"]
        with st.container(horizontal=True, gap="medium"):
            st.metric(f"Minimum glissant {horizon} j (ACI)", pct(roll_aci["coverage"].min()), border=True)
            st.metric(f"Minimum glissant {horizon} j (statique)", pct(roll_static["coverage"].min()), border=True)
            st.metric("Segments en alerte", len(alerts), border=True)
        comp = (
            alt.Chart(pd.concat([roll_aci, roll_static]))
            .mark_line(strokeWidth=2.2)
            .encode(
                x=alt.X("ts:T", title=None, axis=alt.Axis(format="%d/%m")),
                y=alt.Y("coverage:Q", title="couverture", scale=alt.Scale(domain=[0.7, 1.0]), axis=alt.Axis(format="%")),
                color=alt.Color(
                    "serie:N",
                    scale=alt.Scale(domain=["ACI", "CQR statique (sans ACI)"], range=[TERRA, GREY]),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=[alt.Tooltip("ts:T", format="%d/%m %Hh"), "serie", alt.Tooltip("coverage:Q", format=".1%")],
            )
        )
        cible = alt.Chart(rules).mark_rule(strokeDash=[5, 4], color=INK).encode(y="y:Q")
        st.altair_chart((comp + cible).properties(height=280), alt="Couverture glissante, ACI contre CQR statique")
        st.dataframe(
            seg_last[["libelle", "retours", "couverture", "largeur", "alpha_t", "statut"]],
            hide_index=True,
            alt="Couverture, largeur et αₜ par segment",
            column_config={
                "libelle": "segment",
                "couverture": st.column_config.ProgressColumn(
                    "couverture", min_value=0.0, max_value=1.0, format="percent"
                ),
                "largeur": st.column_config.NumberColumn("largeur (min)", format="%.1f"),
                "alpha_t": st.column_config.NumberColumn("αₜ", format="%.4f"),
            },
        )

    live = api_get("/coverage", {"days": horizon}) if health else None
    if live and live.get("total_evaluated"):
        with st.expander("Couverture remontée par l'API en direct", icon=":material/sensors:"):
            with st.container(horizontal=True, gap="medium"):
                st.metric(f"Couverture {horizon} j", pct(live["global_coverage"]), border=True)
                st.metric("Largeur moyenne", f"{live['mean_width']:.1f} min".replace(".", ","), border=True)
                st.metric("Retours évalués", f"{live['total_evaluated']:,}".replace(",", " "), border=True)
            for msg in live["alerts"]:
                st.error(msg, icon=":material/warning:")

    if replay.exists():
        with st.expander("Historique du rejeu via l'API (make replay)", icon=":material/replay:"):
            hist = pd.read_csv(replay)
            st.line_chart(hist.set_index("date")[["daily_coverage", "rolling_7d_coverage"]], height=240)
