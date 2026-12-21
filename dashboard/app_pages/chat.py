"""Onglet « Assistant voyageurs » (EF4.3, rôle B) : chat multi-tours avec l'agent à function calling."""

from __future__ import annotations

import os
import time

import streamlit as st
from components.chat_view import result_cards, tool_timeline, trust_badges
from components.resources import ollama_online, shared_backend, shared_network, start_warmup

from transmobil.agent.backend import LocalBackend
from transmobil.agent.providers import ProviderError
from transmobil.agent.session import build_agent

SUGGESTIONS = {
    ":material/schedule: UCAD → Gare Petersen demain 7h30": (
        "Je pars de UCAD demain à 7h30, j'arrive à Gare Petersen quand ?"
    ),
    ":material/alt_route: Parcelles U17 → Petersen": (
        "Quels itinéraires de Parcelles U17 à Gare Petersen demain à 7h30 ?"
    ),
    ":material/alarm: Être à Diamniadio à 9h": (
        "Rendez-vous à Diamniadio lundi à 9h, je pars de Colobane et je ne veux prendre aucun risque. Je pars quand ?"
    ),
    ":material/help: Lieu ambigu": "Je vais de Parcelles aux Almadies demain à 8h, combien de temps ?",
    ":material/partly_cloudy_day: Conditions de demain 18h": "Quelles conditions de circulation demain à 18h ?",
}
PROVIDERS = {"Gemini · API": "gemini", "Claude · API": "anthropic", "Qwen · local": "ollama"}


def reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.agent = None


start_warmup()
has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
has_gemini = bool(os.environ.get("GEMINI_API_KEY"))
local_ok = ollama_online()

if "messages" not in st.session_state:
    reset_conversation()
if "provider_label" not in st.session_state:
    # Priorité : Gemini (le plus rapide), puis Claude, puis le modèle local.
    st.session_state.provider_label = (
        "Gemini · API" if has_gemini else "Claude · API" if has_key or not local_ok else "Qwen · local"
    )

# -- barre latérale ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### TransMobil SA")
    st.caption("Dakar et banlieue · BRT, bus, minibus Tata")
    st.segmented_control(
        "Modèle de langage", list(PROVIDERS), key="provider_label", on_change=reset_conversation, width="stretch"
    )
    with st.container(horizontal=True, gap="small"):
        st.badge(
            "Gemini" if has_gemini else "Clé Gemini absente",
            icon=":material/key:",
            color="green" if has_gemini else "red",
        )
        st.badge(
            "Claude" if has_key else "Clé Claude absente", icon=":material/key:", color="green" if has_key else "gray"
        )
        st.badge(
            "Ollama" if local_ok else "Ollama : vérification…" if local_ok is None else "Ollama hors ligne",
            icon=":material/memory:",
            color="green" if local_ok else "gray",
        )
        api_mode = bool(os.environ.get("TRANSMOBIL_API_URL"))
        st.badge("via l'API" if api_mode else "backend local", icon=":material/hub:", color="primary")
    st.button("Nouvelle conversation", icon=":material/add_comment:", on_click=reset_conversation, width="stretch")

    st.divider()
    msgs = [m for m in st.session_state.messages if m["role"] == "assistant"]
    calls = sum(len(m.get("tool_calls", [])) for m in msgs)
    checked = sum(m.get("numbers_checked", 0) for m in msgs)
    tokens = sum(m.get("usage", {}).get("input_tokens", 0) + m.get("usage", {}).get("output_tokens", 0) for m in msgs)
    lat = [m["latency_ms"] for m in msgs if m.get("latency_ms")]
    top, bottom = st.columns(2), st.columns(2)
    top[0].metric("Tours", len(msgs), border=True)
    top[1].metric("Outils", calls, border=True)
    bottom[0].metric("Vérifiés", checked, border=True, help="Nombres et horaires retrouvés dans un résultat d'outil")
    bottom[1].metric(
        "Latence",
        f"{sum(lat) / len(lat) / 1000:.1f} s".replace(".", ",") if lat else "—",
        border=True,
        help="Latence moyenne d'un tour de conversation",
    )
    st.caption(f"{tokens:,} jetons consommés".replace(",", " "))

    backend_obj = shared_backend()
    with st.expander("Calibration adaptative (ACI)", icon=":material/tune:"):
        if isinstance(backend_obj, LocalBackend):
            snap = backend_obj.service.aci.snapshot()
        else:
            snap = {}
            st.caption("État de l'ACI tenu par l'API : voir l'onglet Couverture.")
        st.dataframe(
            [{"segment": g, "αₜ": v["alpha_t"], "Q̂": v["qhat"], "retours": v["n_updates"]} for g, v in snap.items()],
            hide_index=True,
            alt="État courant de l'ACI par segment",
        )
        st.caption(
            "Chaque durée réelle signalée met à jour αₜ de son segment : une erreur élargit les "
            "intervalles suivants, une réussite les resserre lentement."
        )

# -- en-tête ----------------------------------------------------------------------------------
st.markdown("### Assistant voyageurs")
st.markdown(
    ":gray[Des durées annoncées en **intervalles à 90 %**, calibrés par prédiction conforme et "
    "recalibrés en continu. Chaque chiffre provient d'un outil et est vérifié avant affichage.]"
)
with st.container(horizontal=True, gap="small"):
    st.badge("CQR Mondrian + ACI", icon=":material/verified_user:", color="primary")
    st.badge("7 outils · schémas stricts", icon=":material/construction:", color="gray")
    st.badge("Zéro chiffre inventé", icon=":material/shield:", color="green")
    st.badge("Correspondances : incertitude propagée", icon=":material/transfer_within_a_station:", color="orange")

network = shared_network()


def render_assistant(msg: dict) -> None:
    tool_timeline(msg.get("tool_calls", []), msg.get("latency_ms", 0.0))
    st.markdown(msg["content"])
    result_cards(msg.get("tool_calls", []), network)
    trust_badges(msg)


for msg in st.session_state.messages:
    avatar = ":material/person:" if msg["role"] == "user" else ":material/directions_bus:"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_assistant(msg)

prompt = st.chat_input("Votre trajet : départ, arrivée, jour et heure…", submit_mode="disable")
if not st.session_state.messages:
    holder = st.empty()
    picked = holder.pills("Exemples", list(SUGGESTIONS), label_visibility="collapsed")
    steps = st.empty()
    with steps.container(horizontal=True, gap="medium"):
        for icon, title, body in (
            (
                ":material/record_voice_over:",
                "Vous demandez",
                "En français libre : « Je pars de Parcelles à 7h30, j'arrive à Plateau quand ? »",
            ),
            (
                ":material/hub:",
                "L'agent interroge les outils",
                "Arrêts, conditions du réseau, modèle quantile : aucune valeur ne vient du modèle de langage.",
            ),
            (
                ":material/verified_user:",
                "Vous recevez une promesse tenue",
                "Un intervalle conforme : sur 100 trajets, au moins 90 arrivent dans la fenêtre annoncée.",
            ),
        ):
            with st.container(border=True, height="stretch"):
                st.markdown(f"#### {icon} {title}")
                st.caption(body)
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        holder.empty()
        steps.empty()

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=":material/directions_bus:"):
        slot = st.empty()
        with slot.container(), st.status(":shimmer[Analyse de la demande et appel des outils]", type="compact"):
            t0 = time.perf_counter()
            try:
                if st.session_state.agent is None:
                    st.session_state.agent = build_agent(PROVIDERS[st.session_state.provider_label], shared_backend())
                reply = st.session_state.agent.chat(prompt)
                data = reply.as_dict()
                msg = {
                    "role": "assistant",
                    "content": reply.text,
                    "tool_calls": [
                        {
                            "name": o.name,
                            "arguments": o.arguments,
                            "ok": o.ok,
                            "latency_ms": o.latency_ms,
                            "result": o.content,
                        }
                        for o in reply.tool_outcomes
                    ],
                    **{
                        k: data[k]
                        for k in (
                            "prediction_ids",
                            "latency_ms",
                            "usage",
                            "grounding_violations",
                            "fallback_used",
                            "numbers_checked",
                        )
                    },
                }
            except ProviderError as exc:
                msg = {
                    "role": "assistant",
                    "content": f"Le modèle de langage est indisponible : {exc}.",
                    "latency_ms": (time.perf_counter() - t0) * 1000,
                    "fallback_used": True,
                }
        slot.empty()
        with slot.container():
            render_assistant(msg)
    st.session_state.messages.append(msg)
    st.rerun()
