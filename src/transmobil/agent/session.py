"""Assemblage de l'agent et service de conversation pour la route ``POST /chat``.

L'API de l'étudiante A n'a qu'à instancier ``ChatService`` et appeler
``ChatService.handle(session_id, message)`` dans sa route ``/chat`` : la réponse contient le
texte, les ``prediction_id`` utilisés et la trace des appels d'outils.
"""

from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime
from functools import lru_cache
from typing import Any

from transmobil.agent.backend import HttpBackend, LocalBackend, PredictionBackend
from transmobil.agent.conditions import ConditionsProvider
from transmobil.agent.loop import Agent
from transmobil.agent.providers import LLMProvider, make_provider
from transmobil.agent.stops import StopResolver
from transmobil.agent.tools import ToolExecutor
from transmobil.agent.tracing import TraceLogger
from transmobil.conformal.datasets import load_calendar, load_stops, load_trips, temporal_split


@lru_cache(maxsize=1)
def _static_resources() -> tuple[StopResolver, ConditionsProvider]:
    train = temporal_split(load_trips()).train
    return StopResolver(load_stops()), ConditionsProvider(load_calendar(), train)


def make_backend(now: datetime | None = None) -> PredictionBackend:
    api_url = os.environ.get("TRANSMOBIL_API_URL", "").strip()
    if api_url:
        return HttpBackend(api_url)
    return LocalBackend.build(now=now)


def build_agent(
    provider: LLMProvider | str | None = None,
    backend: PredictionBackend | None = None,
    now: datetime | None = None,
    tracer: TraceLogger | None = None,
    session_id: str | None = None,
) -> Agent:
    resolver, conditions = _static_resources()
    backend = backend or make_backend(now)
    llm = provider if isinstance(provider, LLMProvider) else make_provider(provider)
    return Agent(llm, ToolExecutor(backend, resolver, conditions, require_resolution=True), tracer, now, session_id)


class ChatService:
    """Sessions de conversation multi-tours, partagées par l'API et le tableau de bord."""

    def __init__(self, provider: LLMProvider | str | None = None, backend: PredictionBackend | None = None) -> None:
        self.provider_name = provider
        self.backend = backend or make_backend()
        self.sessions: dict[str, Agent] = {}
        self._lock = threading.Lock()

    def handle(self, session_id: str | None, message: str) -> dict[str, Any]:
        sid = session_id or uuid.uuid4().hex[:12]
        with self._lock:
            agent = self.sessions.get(sid)
            if agent is None:
                agent = build_agent(self.provider_name, self.backend, session_id=sid)
                self.sessions[sid] = agent
        reply = agent.chat(message)
        return {"session_id": sid, "provider": agent.provider.label, **reply.as_dict()}
