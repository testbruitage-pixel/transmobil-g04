"""Boucle de l'agent à function calling (multi-tours).

Pour chaque message de l'usager :

1. le LLM reçoit la transcription et les 7 outils ;
2. s'il appelle des outils, ils sont exécutés (en parallèle s'il y en a plusieurs), les
   résultats — ou les erreurs de validation, pour auto-correction — lui sont renvoyés ;
3. sa réponse finale passe le contrôle d'ancrage numérique : un chiffre absent des résultats
   d'outils déclenche une réécriture ; s'il persiste, la réponse est remplacée par une
   synthèse construite uniquement à partir des résultats d'outils ;
4. les ``prediction_id`` utilisés sont ajoutés s'ils manquent (traçabilité).

Le nombre de tours d'outils et de tentatives de correction est borné.
"""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from transmobil.agent.guard import check_grounding, dumps, evidence_from, looks_like_injection
from transmobil.agent.prompts import CORRECTION_TEMPLATE, system_blocks
from transmobil.agent.providers.base import LLMProvider, ProviderError, ToolCall
from transmobil.agent.schemas import tool_specs
from transmobil.agent.tools import ToolExecutor, ToolOutcome
from transmobil.agent.tracing import TraceLogger

MAX_TOOL_ROUNDS = 6
MAX_VALIDATION_RETRIES = 2


@dataclass
class AgentReply:
    text: str
    tool_outcomes: list[ToolOutcome]
    prediction_ids: list[str]
    latency_ms: float
    usage: dict[str, int]
    grounding_violations: list[str] = field(default_factory=list)  # avant correction
    fallback_used: bool = False
    injection_flag: bool = False
    numbers_checked: int = 0  # nombres et horaires vérifiés dans la réponse livrée
    provider_error: str | None = None  # panne ou quota du fournisseur pendant le tour

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.text,
            "prediction_ids": self.prediction_ids,
            "tool_calls": [
                {"name": o.name, "arguments": o.arguments, "ok": o.ok, "latency_ms": round(o.latency_ms, 1)}
                for o in self.tool_outcomes
            ],
            "latency_ms": round(self.latency_ms, 1),
            "usage": self.usage,
            "grounding_violations": self.grounding_violations,
            "fallback_used": self.fallback_used,
            "numbers_checked": self.numbers_checked,
        }


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        executor: ToolExecutor,
        tracer: TraceLogger | None = None,
        now: datetime | None = None,
        session_id: str | None = None,
    ) -> None:
        self.provider = provider
        self.executor = executor
        self.tracer = tracer or TraceLogger()
        self._now = now
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.messages: list[dict[str, Any]] = []
        self.user_messages: list[str] = []
        self.turn = 0
        self.tools = tool_specs()

    @property
    def now(self) -> datetime:
        return self._now or datetime.now().replace(second=0, microsecond=0)

    # -- API publique ---------------------------------------------------------------------------
    def chat(self, user_message: str) -> AgentReply:
        start = time.perf_counter()
        self.turn += 1
        self.executor.new_turn()
        self.executor.note_user_message(user_message)
        injection = looks_like_injection(user_message)
        self.messages.append({"role": "user", "content": user_message})
        self.user_messages.append(user_message)
        self._log("user", content=user_message, injection_suspected=injection)

        outcomes: list[ToolOutcome] = []
        usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}
        violations: list[str] = []
        corrected = False
        text = ""
        fallback = False
        tool_rounds = 0
        numbers_checked = 0
        provider_error: str | None = None
        system = system_blocks(self.now)

        for _ in range(MAX_TOOL_ROUNDS + 2):
            t0 = time.perf_counter()
            try:
                result = self.provider.complete(system, self.messages, self.tools)
            except ProviderError as exc:
                self._log("provider_error", error=str(exc))
                provider_error = str(exc)
                text = (
                    f"Le service de conversation est momentanément indisponible ({exc}). "
                    "Aucune estimation ne peut être donnée."
                )
                fallback = True
                break
            for k, v in result.usage.items():
                usage[k] = usage.get(k, 0) + int(v)
            self._log(
                "llm_call",
                provider=self.provider.label,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                usage=result.usage,
                stop_reason=result.stop_reason,
                tool_calls=[{"name": c.name, "arguments": c.arguments} for c in result.tool_calls],
                text=result.text,
            )

            if result.tool_calls and tool_rounds >= MAX_TOOL_ROUNDS:
                # Budget d'outils épuisé : on n'enregistre pas ces appels sans résultat.
                self._log("tool_budget_exhausted", rounds=tool_rounds)
                text = safe_answer(outcomes)
                fallback = True
                break
            if result.tool_calls:
                tool_rounds += 1
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": result.text,
                        "tool_calls": result.tool_calls,
                        "native": {self.provider.name: result.native},
                    }
                )
                round_outcomes = self._run_tools(result.tool_calls)
                outcomes.extend(round_outcomes)
                self.messages.append(
                    {
                        "role": "tool",
                        "results": [
                            {"tool_call_id": c.id, "name": c.name, "content": dumps(o.for_llm()), "is_error": not o.ok}
                            for c, o in zip(result.tool_calls, round_outcomes, strict=True)
                        ],
                    }
                )
                continue

            text = result.text
            self.messages.append(
                {"role": "assistant", "content": text, "tool_calls": [], "native": {self.provider.name: result.native}}
            )
            evidence = evidence_from(
                [o.content for o in outcomes if o.ok] + self._previous_tool_contents(), self.user_messages
            )
            report = check_grounding(text, evidence)
            numbers_checked = report.checked
            self._log("grounding_check", checked=report.checked, ungrounded=report.ungrounded, corrected=corrected)
            if report.ok:
                break
            violations.extend(report.ungrounded)
            if not corrected:
                corrected = True
                self.messages.append(
                    {"role": "user", "content": CORRECTION_TEMPLATE.format(values=", ".join(report.ungrounded))}
                )
                continue
            text = safe_answer(outcomes)
            fallback = True
            break
        else:
            text = safe_answer(outcomes)
            fallback = True

        pids = _prediction_ids(outcomes)
        missing = [p for p in pids if p not in text]
        if missing and not fallback:
            text = f"{text}\n\nRéf. : {', '.join(pids)}"
        if fallback and self.messages[-1]["role"] == "assistant":
            # La transcription reste en ajout seul : on signale le remplacement au modèle.
            self.messages.append({"role": "user", "content": f"[Contrôle automatique] Réponse remplacée par : {text}"})
        reply = AgentReply(
            text,
            outcomes,
            pids,
            (time.perf_counter() - start) * 1000,
            usage,
            violations,
            fallback,
            injection,
            numbers_checked,
            provider_error,
        )
        self._log(
            "final",
            answer=text,
            prediction_ids=pids,
            latency_ms=round(reply.latency_ms, 1),
            usage=usage,
            grounding_violations=violations,
            fallback_used=fallback,
        )
        return reply

    # -- interne --------------------------------------------------------------------------------
    def _run_tools(self, calls: list[ToolCall]) -> list[ToolOutcome]:
        def run(call: ToolCall) -> ToolOutcome:
            failures = self.executor.turn.validation_failures.get(call.name, 0)
            if failures > MAX_VALIDATION_RETRIES:
                return ToolOutcome(
                    call.name,
                    call.arguments or {},
                    False,
                    {
                        "error": "TOOL_BLOCKED",
                        "message": "Trop d'arguments invalides pour cet outil. Ne plus l'appeler : "
                        "expliquer à l'usager "
                        "l'information manquante et la lui demander.",
                    },
                    0.0,
                    "validation",
                )
            if call.arguments is None:
                self.executor.turn.validation_failures[call.name] = failures + 1
                return ToolOutcome(
                    call.name,
                    {},
                    False,
                    {"error": "INVALID_JSON", "message": "Arguments illisibles : renvoyer un objet JSON valide."},
                    0.0,
                    "validation",
                )
            return self.executor.execute(call.name, call.arguments)

        if len(calls) == 1:
            results = [run(calls[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(calls))) as pool:
                results = list(pool.map(run, calls))
        for c, o in zip(calls, results, strict=True):
            self._log(
                "tool_call",
                name=c.name,
                arguments=c.arguments,
                ok=o.ok,
                error_kind=o.error_kind,
                latency_ms=round(o.latency_ms, 1),
                result=o.content,
                parallel=len(calls) > 1,
            )
        return results

    def _previous_tool_contents(self) -> list[dict[str, Any]]:
        out = []
        for m in self.messages:
            if m["role"] == "tool":
                for r in m["results"]:
                    if not r["is_error"]:
                        out.append(json.loads(r["content"]))
        return out

    def _log(self, event: str, **payload: Any) -> None:
        self.tracer.log(self.session_id, self.turn, event, **payload)


def _prediction_ids(outcomes: list[ToolOutcome]) -> list[str]:
    ids: list[str] = []
    for o in outcomes:
        if not o.ok:
            continue
        if "prediction_id" in o.content and o.name in ("predict_trip", "explain_prediction", "report_feedback"):
            ids.append(str(o.content["prediction_id"]))
        for r in o.content.get("routes", []) if o.name == "compare_routes" else []:
            ids.append(str(r["prediction_id"]))
    return list(dict.fromkeys(ids))


def safe_answer(outcomes: list[ToolOutcome]) -> str:
    """Réponse de secours construite exclusivement à partir des résultats d'outils."""
    ok = [o for o in outcomes if o.ok]
    for o in reversed(ok):
        c = o.content
        if o.name == "predict_trip":
            return (
                f"Trajet {c['origin']} → {c['destination']} (ligne {c['route']}), départ {c['departure']} : "
                f"durée médiane {c['q50_min']} min, entre {c['lower_min']} et {c['upper_min']} min "
                f"(confiance {c['confidence']}). Arrivée entre {c['arrival_earliest']} et {c['arrival_latest']}. "
                f"Réf. : {c['prediction_id']}"
            )
        if o.name == "compare_routes":
            lines = [
                f"{r['rank']}. {r['route']} : entre {r['lower_min']} et {r['upper_min']} min, arrivée au plus tard "
                f"{r['arrival_latest']} (réf. {r['prediction_id']})"
                for r in c["routes"]
            ]
            return "Itinéraires classés par borne haute :\n" + "\n".join(lines)
        if o.name == "latest_departure":
            return (
                f"Pour arriver à {c['destination']} à {c['arrival_target']}, partez de {c['origin']} au plus tard à "
                f"{c['latest_departure_time']} (ligne {c['route']}, risque accepté {c['risk']})."
            )
        if o.name == "explain_prediction":
            facts = "; ".join(f"{f['factor']} : {f['effect_min']} min" for f in c["factors"])
            return (
                f"Principaux facteurs de la durée médiane ({c['q50_min']} min) : {facts}. Réf. : {c['prediction_id']}"
            )
        if o.name == "report_feedback":
            return f"Retour enregistré pour {c['prediction_id']} : merci. Le calibrage adaptatif a été mis à jour."
        if o.name == "get_conditions":
            return (
                f"Conditions attendues le {c['date']} à {c['time']} : météo {c['weather']}, événement {c['event']}, "
                f"indice de trafic {c['traffic_index']} ({c['source']})."
            )
    return (
        "Je ne peux pas fournir d'estimation fiable pour cette demande. Pouvez-vous préciser l'arrêt de départ, "
        "l'arrêt d'arrivée et l'heure ?"
    )
