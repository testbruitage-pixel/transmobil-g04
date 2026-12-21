"""Ressources lourdes partagées par les onglets, préchargées en arrière-plan dès l'ouverture.

``app.py`` appelle ``start_warmup()`` à chaque exécution : le premier appel lance, dans un fil
séparé, le chargement des modèles et de la calibration, du réseau et des données de l'agent,
puis ouvre la connexion HTTPS vers Gemini. L'onglet Supervision s'affiche pendant ce temps ;
en arrivant sur l'onglet Chat, tout est déjà prêt (ou on attend seulement la fin du chargement).
"""

from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor

import httpx
import streamlit as st

from transmobil.agent.backend import HttpBackend, LocalBackend, PredictionBackend

_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="transmobil-warmup")


def _load_dotenv() -> None:
    from transmobil import PROJECT_ROOT

    env = PROJECT_ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, _, value = line.partition("=")
                if value.strip():
                    os.environ.setdefault(key.strip(), value.strip())


def _build_backend() -> PredictionBackend:
    """Avec TRANSMOBIL_API_URL, l'agent passe par l'API (architecture cible) ; sinon moteur local."""
    api_url = os.environ.get("TRANSMOBIL_API_URL", "").strip()
    return HttpBackend(api_url) if api_url else LocalBackend.build()


def _warm_agent() -> None:
    """Données de l'agent (arrêts, conditions) et connexion Gemini, hors du chemin critique."""
    from transmobil.agent.session import _static_resources

    _static_resources()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        from transmobil.agent.providers.gemini_provider import API, shared_client

        try:  # simple lecture de métadonnées : ne consomme pas le quota de génération
            shared_client(key, 30.0).get(f"{API}/models", params={"pageSize": 1})
        except httpx.HTTPError:
            pass


@st.cache_resource(show_spinner=False)
def _jobs() -> dict[str, Future]:
    _load_dotenv()
    from transmobil.agent.network import default_network

    return {
        "backend": _POOL.submit(_build_backend),
        "network": _POOL.submit(default_network),
        "agent": _POOL.submit(_warm_agent),
    }


def start_warmup() -> None:
    _load_dotenv()
    _jobs()


def _result(name: str):
    job = _jobs()[name]
    try:
        if job.done():
            return job.result()
        with st.spinner("Chargement des modèles et de la calibration…"):
            return job.result()
    except Exception:
        _jobs.clear()  # pas d'échec mis en cache : nouvel essai à la prochaine exécution
        raise


def shared_backend() -> PredictionBackend:
    return _result("backend")


def shared_network():
    """Réseau lu une seule fois (sinon relu à chaque message de la conversation)."""
    return _result("network")


def _probe_ollama() -> bool:
    # 127.0.0.1 plutôt que localhost : sous Windows, « localhost » essaie d'abord ::1 (≈ 2 s perdues).
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").replace("//localhost", "//127.0.0.1")
    try:
        return httpx.get(f"{host.rstrip('/')}/api/version", timeout=3.0).is_success
    except httpx.HTTPError:
        return False


@st.cache_resource(ttl=120, show_spinner=False)
def _ollama_job() -> Future:
    return _POOL.submit(_probe_ollama)


def ollama_online() -> bool | None:
    """État d'Ollama sans bloquer la page : ``None`` tant que la sonde n'a pas répondu."""
    job = _ollama_job()
    return job.result() if job.done() else None
