"""Tableau de bord TransMobil (EF4.3).

    streamlit run dashboard/app.py

En-tête commun puis deux onglets en haut de page :

* « Supervision Couverture (Y) » — couverture glissante et alertes (rôle A, ``app_pages/couverture.py``) ;
* « Chat Usager & Agent LLM (J) » — onglet chat (rôle B, ``app_pages/chat.py``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="TransMobil SA — Dakar", page_icon=":material/directions_bus:", layout="wide")

from components.resources import start_warmup  # noqa: E402  (après l'ajout de src au chemin)

# Modèles, calibration et connexion Gemini chargés en arrière-plan : l'onglet Chat s'ouvre ensuite sans attente.
start_warmup()


@st.cache_data(ttl=15, show_spinner=False)
def api_online() -> bool:
    url = os.environ.get("TRANSMOBIL_API_URL") or os.environ.get("API_BASE_URL")
    if not url:
        return False
    try:
        return httpx.get(f"{url.rstrip('/')}/health", timeout=2.0).is_success
    except httpx.HTTPError:
        return False


PAGES = Path(__file__).parent / "app_pages"
pages = []
if (PAGES / "couverture.py").exists():
    pages.append(st.Page(PAGES / "couverture.py", title="Supervision Couverture (Y)", icon=":material/visibility:"))
pages.append(st.Page(PAGES / "chat.py", title="Chat Usager & Agent LLM (J)", icon=":material/chat_bubble:"))
current = st.navigation(pages, position="hidden")

# En-tête de la maquette : logo, titre, état de la source, puis les onglets.
with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
    st.markdown("# :primary[:material/alt_route:]", width="content")
    with st.container(gap=None, width="stretch"):
        st.markdown("## TransMobil SA — Dakar")
        st.caption("Supervision des temps de parcours & incertitude conforme (ACI) — Dakar, Sénégal")
    if api_online():
        st.badge("En direct | API connectée", icon=":material/circle:", color="green")
    else:
        st.badge("Moteur local | flux de test évalué", icon=":material/circle:", color="orange")

with st.container(horizontal=True, gap="small"):
    for page in pages:
        st.page_link(page, width="stretch")

current.run()

st.divider()
st.caption(
    "TransMobil SA — Dakar Transit Supervision | Thème Teranga Terracotta | "
    "Conformal Quantile Regression (CQR) & Adaptive Conformal Inference (ACI)",
    text_alignment="center",
)
