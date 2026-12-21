"""Rendu des réponses de l'agent : chronologie des outils, cartes d'intervalle, itinéraires, carte.

Toutes les valeurs affichées sont lues dans les résultats d'outils : l'interface n'en calcule
aucune (même règle que l'agent).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

# Palette Teranga Terracotta (noms conservés pour ne pas toucher aux graphiques).
TEAL, AMBER, NAVY, RUST, SAND = "#C2410C", "#D98E2B", "#291D18", "#7C2D12", "#F5EFE6"
MODE_COLOR = {"brt": [194, 65, 12], "bus": [217, 142, 43], "minibus": [124, 45, 18]}
MODE_LABEL = {"brt": "BRT", "bus": "Bus", "minibus": "Minibus Tata"}

TOOL_META = {
    "resolve_stop": (":material/pin_drop:", "Recherche d'arrêt"),
    "get_conditions": (":material/partly_cloudy_day:", "Conditions du réseau"),
    "predict_trip": (":material/schedule:", "Prédiction conforme"),
    "compare_routes": (":material/alt_route:", "Comparaison d'itinéraires"),
    "latest_departure": (":material/alarm:", "Départ au plus tard"),
    "explain_prediction": (":material/insights:", "Explication"),
    "report_feedback": (":material/fact_check:", "Retour terrain"),
}


def fr(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _arg_summary(name: str, args: dict[str, Any]) -> str:
    if name == "resolve_stop":
        return f"« {args.get('query', '')} »"
    if name == "get_conditions":
        return str(args.get("datetime", "")).replace("T", " ")
    keys = ("origin_stop_id", "destination_stop_id")
    if all(k in args for k in keys):
        return f"{args['origin_stop_id']} → {args['destination_stop_id']}"
    return str(args.get("prediction_id", ""))


def _result_summary(call: dict[str, Any]) -> str:
    c = call["result"]
    if not call["ok"]:
        return f"`{c.get('error', 'ERREUR')}` — {c.get('message', '')}"
    name = call["name"]
    if name == "resolve_stop":
        names = ", ".join(f"{x['name']} ({x['stop_id']}, {fr(x['score'], 2)})" for x in c.get("candidates", []))
        return f"Statut **{c['status']}** : {names or 'aucun candidat'}"
    if name == "get_conditions":
        return f"{c['weather']} · {c['event']} · trafic {fr(c['traffic_index'], 2)} · {c['source']}"
    if name == "predict_trip":
        return f"q50 {fr(c['q50_min'])} min · [{fr(c['lower_min'])} ; {fr(c['upper_min'])}] · `{c['method']}`"
    if name == "compare_routes":
        return " · ".join(f"{r['route']} ≤ {fr(r['upper_min'])} min" for r in c["routes"])
    if name == "latest_departure":
        return f"départ au plus tard {c['latest_departure_time']} · `{c['method']}`"
    if name == "explain_prediction":
        return " · ".join(f"{f['factor']} {fr(f['effect_min'])}" for f in c["factors"][:3])
    if name == "report_feedback":
        return f"couvert : {'oui' if c['covered'] else 'non'}"
    return ""


def tool_timeline(calls: list[dict[str, Any]], latency_ms: float) -> None:
    if not calls:
        return
    label = f"{len(calls)} appel{'s' if len(calls) > 1 else ''} d'outil · {fr(latency_ms / 1000)} s"
    with st.status(label, type="compact", state="complete"):
        for call in calls:
            icon, title = TOOL_META.get(call["name"], (":material/build:", call["name"]))
            state = "complete" if call["ok"] else "error"
            step_label = (
                f"{icon} **{title}** {_arg_summary(call['name'], call['arguments'])} · {fr(call['latency_ms'], 0)} ms"
            )
            with st.status(step_label, type="step", state=state):
                st.markdown(_result_summary(call))
                st.json(call["result"], expanded=False)


# -- cartes de résultats -----------------------------------------------------------------------
def _clock(date_str: str, hhmm: str) -> datetime:
    return datetime.fromisoformat(f"{date_str[:10]}T{hhmm}")


def interval_chart(rows: list[dict[str, Any]], height: int, labels: bool = True) -> alt.Chart:
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        y=alt.Y("label:N", title=None, sort=None, axis=alt.Axis(labelLimit=260, labelFontSize=12))
    )
    band = base.mark_bar(height=16, cornerRadius=8, opacity=0.9).encode(
        x=alt.X(
            "earliest:T",
            title="heure d'arrivée",
            axis=alt.Axis(format="%H:%M", grid=True, gridOpacity=0.25, tickCount=8, labelOverlap=True),
        ),
        x2="latest:T",
        color=alt.Color(
            "kind:N", scale=alt.Scale(domain=["direct", "correspondance"], range=[TEAL, AMBER]), legend=None
        ),
        tooltip=[
            alt.Tooltip("label:N", title="itinéraire"),
            alt.Tooltip("window:N", title="arrivée (90 %)"),
            alt.Tooltip("median_txt:N", title="médiane"),
        ],
    )
    tick = base.mark_tick(color=NAVY, thickness=3, size=24).encode(x="median:T")
    if not labels:
        return (band + tick).properties(height=height)
    text = base.mark_text(align="right", dx=0, dy=-15, fontSize=11, color=NAVY).encode(x="latest:T", text="window:N")
    return (band + tick + text).properties(height=height)


def prediction_card(c: dict[str, Any]) -> None:
    with st.container(border=True):
        kind = "correspondance" if "transfer" in c else "direct"
        st.markdown(f"**{c['origin']} → {c['destination']}**  \n:gray[Ligne {c['route']} · départ {c['departure']}]")
        with st.container(horizontal=True, gap="medium"):
            st.metric("Durée médiane", f"{fr(c['q50_min'])} min", border=True)
            st.metric(
                f"Intervalle à {round(c['confidence'] * 100)} %",
                f"{fr(c['lower_min'])} – {fr(c['upper_min'])} min",
                border=True,
            )
            st.metric("Arrivée", f"{c['arrival_earliest']} – {c['arrival_latest']}", border=True)
        row = {
            "label": f"Ligne {c['route']}",
            "earliest": _clock(c["departure"], c["arrival_earliest"]),
            "latest": _clock(c["departure"], c["arrival_latest"]),
            "median": _clock(c["departure"], c["arrival_median"]),
            "window": f"{c['arrival_earliest']} – {c['arrival_latest']}",
            "median_txt": c["arrival_median"],
            "kind": kind,
        }
        st.altair_chart(interval_chart([row], 80, labels=False), alt="Fenêtre d'arrivée et médiane")
        legs = c.get("legs", [])
        if len(legs) > 1 and "transfer" in c:
            t = c["transfer"]
            st.caption(
                f":material/transfer_within_a_station: Correspondance à **{t['stop_name']}** — attente supposée "
                f"{fr(t['wait_min'], 0)} à {fr(t['wait_max'], 0)} min, incertitude propagée par Bonferroni."
            )
        st.caption(
            f"Méthode : `{c['method']}` · météo {c['conditions']['weather']} · "
            f"trafic {fr(c['conditions']['traffic_index'], 2)} ({c['conditions']['source']})"
        )


def routes_card(c: dict[str, Any]) -> None:
    with st.container(border=True):
        st.markdown(f"**Itinéraires comparés** :gray[· départ {c['departure']} · classés par borne haute]")
        rows = [
            {
                "label": f"{r['rank']}. {r['route']}" + (" · 1 corresp." if r["n_transfers"] else " · direct"),
                "earliest": _clock(r["departure"], r["arrival_earliest"]),
                "latest": _clock(r["departure"], r["arrival_latest"]),
                "median": _clock(r["departure"], r["arrival_median"]),
                "window": f"{r['arrival_earliest']} – {r['arrival_latest']}",
                "median_txt": r["arrival_median"],
                "kind": "correspondance" if r["n_transfers"] else "direct",
            }
            for r in c["routes"]
        ]
        st.altair_chart(interval_chart(rows, 70 + 46 * len(rows)), alt="Fenêtres d'arrivée par itinéraire")
        with st.container(horizontal=True):
            st.badge("Direct", color="primary", icon=":material/trending_flat:")
            st.badge("Avec correspondance", color="orange", icon=":material/transfer_within_a_station:")


def latest_card(c: dict[str, Any]) -> None:
    with st.container(border=True):
        st.markdown(f"**{c['origin']} → {c['destination']}** :gray[· ligne {c['route']}]")
        with st.container(horizontal=True, gap="medium"):
            st.metric("Partir au plus tard", c["latest_departure_time"], border=True)
            st.metric("Arrivée visée", c["arrival_target"], border=True)
            st.metric("Probabilité d'être à l'heure", f"≥ {round(c['on_time_probability_min'] * 100)} %", border=True)
        if c["status"] != "ok":
            st.warning("Cet horaire est déjà passé : la promesse ne peut plus être tenue.", icon=":material/history:")
        st.caption(f"Borne haute unilatérale conforme : `{c['method']}`")


def explain_card(c: dict[str, Any]) -> None:
    with st.container(border=True):
        st.markdown(f"**Ce qui pèse sur la durée médiane** :gray[· {fr(c['q50_min'])} min]")
        df = pd.DataFrame(c["factors"])
        df["sens"] = df["effect_min"].map(lambda v: "allonge" if v > 0 else "raccourcit")
        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadius=6)
            .encode(
                x=alt.X("effect_min:Q", title="effet sur la médiane (min)"),
                y=alt.Y(
                    "factor:N",
                    sort=None,
                    title=None,
                    axis=alt.Axis(labelLimit=320, labelOverlap=False),
                    scale=alt.Scale(paddingInner=0.35),
                ),
                color=alt.Color(
                    "sens:N",
                    scale=alt.Scale(domain=["allonge", "raccourcit"], range=[AMBER, TEAL]),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=["factor", "effect_min"],
            )
            .properties(height=alt.Step(38))
        )
        st.altair_chart(chart, alt="Contribution des facteurs à la durée médiane")
        st.caption(f"{c['method']} · référence : {c['reference']}")


def conditions_card(c: dict[str, Any]) -> None:
    with st.container(horizontal=True, gap="medium"):
        st.metric("Météo", c["weather"].replace("_", " "), border=True)
        st.metric("Événement", c["event"].replace("_", " "), border=True)
        st.metric("Indice de trafic", fr(c["traffic_index"], 2), border=True)
    st.caption(f"{c['weekday'].capitalize()} {c['date']} à {c['time']} · source : {c['source']}")


def feedback_card(c: dict[str, Any]) -> None:
    upd = c.get("aci_update") or {}
    icon = ":material/check_circle:" if c["covered"] else ":material/error:"
    with st.container(border=True):
        st.markdown(
            f"{icon} **Retour enregistré** — {fr(c['actual_duration_min'])} min, "
            f"intervalle annoncé [{fr(c['interval_min'][0])} ; {fr(c['interval_min'][1])}]"
        )
        if upd:
            st.caption(
                f"ACI · segment `{upd['segment']}` · αₜ {fr(upd['alpha_before'], 4)} → "
                f"{fr(upd['alpha_after'], 4)} ({'intervalle élargi' if not upd['covered'] else 'resserrement lent'})"
            )


def route_map(network: Any, c: dict[str, Any]) -> None:
    """Tracé des tronçons sur fond de carte (coordonnées des arrêts du jeu de données)."""
    paths, points = [], []
    for leg in c.get("legs", []):
        seq = network.sequences[leg["line_id"]]
        i, j = seq.index(leg["from"]), seq.index(leg["to"])
        stops = seq[i : j + 1] if i <= j else seq[j : i + 1][::-1]
        coords = [[float(network.stops.at[s, "lon"]), float(network.stops.at[s, "lat"])] for s in stops]
        paths.append({"path": coords, "color": MODE_COLOR.get(leg["mode"], [41, 29, 24]), "name": leg["line_id"]})
        for k, s in enumerate(stops):
            if k in (0, len(stops) - 1):
                points.append({"lon": coords[k][0], "lat": coords[k][1], "name": network.stop_name(s)})
    if not paths:
        return
    lons = [p[0] for path in paths for p in path["path"]]
    lats = [p[1] for path in paths for p in path["path"]]
    view = pdk.ViewState(longitude=sum(lons) / len(lons), latitude=sum(lats) / len(lats), zoom=11.2, pitch=35)
    layers = [
        pdk.Layer(
            "PathLayer", paths, get_path="path", get_color="color", width_min_pixels=5, rounded=True, pickable=True
        ),
        pdk.Layer(
            "ScatterplotLayer",
            points,
            get_position="[lon, lat]",
            get_fill_color=[41, 29, 24],
            get_line_color=[255, 255, 255],
            line_width_min_pixels=2,
            stroked=True,
            radius_min_pixels=6,
            pickable=True,
        ),
    ]
    st.pydeck_chart(
        pdk.Deck(layers=layers, initial_view_state=view, tooltip={"text": "{name}"}),
        height=280,
        alt="Tracé de l'itinéraire",
    )


def result_cards(calls: list[dict[str, Any]], network: Any) -> None:
    """Une carte visuelle par résultat utile (le dernier de chaque type)."""
    seen: dict[str, dict[str, Any]] = {}
    for call in calls:
        if call["ok"]:
            seen[call["name"]] = call
    if "predict_trip" in seen:
        prediction_card(seen["predict_trip"]["result"])
    if "compare_routes" in seen:
        routes_card(seen["compare_routes"]["result"])
    if "latest_departure" in seen:
        latest_card(seen["latest_departure"]["result"])
    if "explain_prediction" in seen:
        explain_card(seen["explain_prediction"]["result"])
    if "report_feedback" in seen:
        feedback_card(seen["report_feedback"]["result"])
    if "get_conditions" in seen and len(seen) == 1:
        conditions_card(seen["get_conditions"]["result"])
    map_source = seen.get("predict_trip") or seen.get("compare_routes")
    if map_source is not None and network is not None:
        c = map_source["result"]
        top = c if map_source["name"] == "predict_trip" else c["routes"][0]
        if top.get("legs") and "from" in top["legs"][0]:
            with st.expander("Tracé sur la carte", icon=":material/map:"):
                route_map(network, top)


def trust_badges(msg: dict[str, Any]) -> None:
    with st.container(horizontal=True, gap="small"):
        if msg.get("fallback_used"):
            st.badge("Réponse sécurisée : synthèse des outils", icon=":material/shield:", color="orange")
        elif msg.get("numbers_checked"):
            n = msg["numbers_checked"]
            st.badge(
                f"{n} valeur{'s' if n > 1 else ''} vérifiée{'s' if n > 1 else ''} · 0 inventée",
                icon=":material/verified:",
                color="green",
                help="Chaque nombre et horaire de la réponse a été retrouvé dans un résultat d'outil.",
            )
        if msg.get("grounding_violations") and not msg.get("fallback_used"):
            st.badge("Réponse corrigée automatiquement", icon=":material/auto_fix_high:", color="yellow")
        for pid in msg.get("prediction_ids", []):
            st.badge(pid, icon=":material/tag:", color="gray")
