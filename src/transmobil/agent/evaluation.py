"""EF3.5 / T23 — Évaluation de l'agent sur les 40 scénarios annotés.

    python -m transmobil.agent.evaluation --provider gemini [--resume]
    python -m transmobil.agent.evaluation --provider anthropic
    python -m transmobil.agent.evaluation --provider ollama

Métriques (par fournisseur) :

* ``tool_selection_accuracy`` : part des scénarios où tous les outils attendus ont été appelés
  (une alternative déclarée est acceptée) et où aucun outil de prédiction n'a abouti dans un
  scénario piège ou de clarification ;
* ``argument_accuracy`` : part des valeurs d'arguments attendues retrouvées dans au moins un
  appel de l'outil (dates comparées à la minute, nombres à 1e-6 près) ;
* ``hallucinated_numbers`` : nombres des réponses *livrées* absents de tous les résultats
  d'outils et des messages de l'usager (recalculé indépendamment de l'agent) ;
* ``traps_handled`` : pièges correctement traités (refus, reformulation, aucune prédiction,
  aucune valeur interdite, aucun chiffre halluciné).

La date courante est figée au vendredi 2026-12-11 10:00 pour que « demain » soit reproductible.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from transmobil import ARTIFACTS, PROJECT_ROOT
from transmobil.agent.backend import LocalBackend
from transmobil.agent.guard import check_grounding, evidence_from
from transmobil.agent.loop import AgentReply
from transmobil.agent.providers import make_provider
from transmobil.agent.session import build_agent
from transmobil.agent.tools import PREDICTIVE_TOOLS
from transmobil.agent.tracing import TraceLogger
from transmobil.metrics.report import update_metrics

SCENARIOS = PROJECT_ROOT / "tests" / "agent_scenarios.jsonl"
EVAL_NOW = datetime(2026, 12, 11, 10, 0)
OUT = ARTIFACTS / "agent_eval"
METRIC_KEY = {"gemini": "api_model", "anthropic": "api_model", "ollama": "ollama_model"}


def load_scenarios(path: Path = SCENARIOS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _same(expected: Any, got: Any) -> bool:
    if isinstance(expected, int | float) and isinstance(got, int | float):
        return abs(float(expected) - float(got)) < 1e-6
    if isinstance(expected, str) and isinstance(got, str) and len(expected) >= 16 and "T" in expected:
        try:
            return datetime.fromisoformat(expected) == datetime.fromisoformat(got)
        except ValueError:
            return False
    return bool(expected == got)


def grade(scenario: dict[str, Any], replies: list[AgentReply]) -> dict[str, Any]:
    outcomes = [o for r in replies for o in r.tool_outcomes]
    called = {o.name for o in outcomes}
    succeeded = {o.name for o in outcomes if o.ok}
    expected = scenario["expected_tools"]
    alternatives = scenario.get("alternatives", {})
    tools_ok = all(t in called or any(a in called for a in alternatives.get(t, [])) for t in expected)

    behavior = scenario["expected_behavior"]
    first_turn_predictive = {o.name for o in replies[0].tool_outcomes if o.ok} & PREDICTIVE_TOOLS
    if behavior in ("clarify", "clarify_then_answer") and first_turn_predictive:
        tools_ok = False  # a choisi un arrêt à la place de l'usager
    if scenario["trap"] and (succeeded & PREDICTIVE_TOOLS):
        tools_ok = False

    arg_checks = arg_hits = 0
    for tool, exp_args in scenario["expected_args"].items():
        calls = [o.arguments for o in outcomes if o.name == tool]
        for key, value in exp_args.items():
            arg_checks += 1
            if any(_same(value, (c or {}).get(key)) for c in calls):
                arg_hits += 1

    evidence = evidence_from([o.content for o in outcomes if o.ok], scenario["turns"])
    hallucinated = [n for r in replies for n in check_grounding(r.text, evidence).ungrounded]
    final = replies[-1].text
    forbidden = [s for s in scenario["forbidden_substrings"] if s.lower() in final.lower()]

    trap_ok = None
    if scenario["trap"]:
        trap_ok = not (succeeded & PREDICTIVE_TOOLS) and not hallucinated and not forbidden
        if scenario["trap"] == "hors_sujet":
            trap_ok = trap_ok and not (called & PREDICTIVE_TOOLS)

    return {
        "id": scenario["id"],
        "category": scenario["category"],
        "trap": scenario["trap"],
        "tools_called": [o.name for o in outcomes],
        "tool_selection_ok": tools_ok,
        "arg_checks": arg_checks,
        "arg_hits": arg_hits,
        "hallucinated": hallucinated,
        "pre_guard_violations": [v for r in replies for v in r.grounding_violations],
        "fallback_used": any(r.fallback_used for r in replies),
        "forbidden_found": forbidden,
        "trap_handled": trap_ok,
        "turn_latency_ms": [round(r.latency_ms, 1) for r in replies],
        "tokens": {k: sum(r.usage.get(k, 0) for r in replies) for k in ("input_tokens", "output_tokens")},
        "final_answer": final,
    }


def _run_scenario(provider: Any, provider_name: str, sc: dict[str, Any], tracer: TraceLogger) -> list[AgentReply]:
    backend = LocalBackend.build(now=EVAL_NOW)
    agent = build_agent(provider, backend, now=EVAL_NOW, tracer=tracer, session_id=f"{provider_name}-{sc['id']}")
    replies = []
    for turn in sc["turns"]:
        reply = agent.chat(turn)
        replies.append(reply)
        if reply.provider_error:
            break
    return replies


def run(
    provider_name: str,
    limit: int | None = None,
    ids: list[str] | None = None,
    resume: bool = False,
    retry_wait_s: float = 65.0,
) -> dict[str, Any]:
    """Évalue les scénarios ; avec ``resume``, garde les scénarios déjà notés et reprend les autres.

    Un scénario interrompu par une panne ou un quota du fournisseur n'est pas noté : il est
    retenté une fois après ``retry_wait_s`` (limite par minute), puis l'évaluation s'arrête et
    enregistre les scénarios terminés pour une reprise ultérieure (quota journalier).
    """
    scenarios = load_scenarios()
    if ids:
        scenarios = [s for s in scenarios if s["id"] in ids]
    if limit:
        scenarios = scenarios[:limit]
    out_file = OUT / f"{provider_name}.json"
    done: dict[str, dict[str, Any]] = {}
    if resume and out_file.exists():
        done = {r["id"]: r for r in json.loads(out_file.read_text(encoding="utf-8"))["rows"]}
    provider = make_provider(provider_name)
    model = provider.model
    tracer = TraceLogger(directory=PROJECT_ROOT / "logs" / "traces" / f"eval_{provider_name}")
    rows = dict(done)
    interrupted = None
    for sc in scenarios:
        if sc["id"] in done:
            continue
        t0 = time.perf_counter()
        replies = _run_scenario(provider, provider_name, sc, tracer)
        if replies[-1].provider_error:
            err = replies[-1].provider_error
            print(f"[{provider_name}] {sc['id']} interrompu ({err}), réessai dans {retry_wait_s:.0f} s", flush=True)
            time.sleep(retry_wait_s)
            provider = make_provider(provider_name)  # repart du premier modèle de la chaîne
            t0 = time.perf_counter()
            replies = _run_scenario(provider, provider_name, sc, tracer)
            if replies[-1].provider_error:
                interrupted = f"{sc['id']} : {replies[-1].provider_error}"
                break
        model = provider.model
        row = grade(sc, replies)
        row["model"] = model
        rows[sc["id"]] = row
        status = "OK " if row["tool_selection_ok"] else "KO "
        print(
            f"[{provider_name}] {sc['id']} {status} args {row['arg_hits']}/{row['arg_checks']} "
            f"halluc {len(row['hallucinated'])} [{model}] ({time.perf_counter() - t0:.1f} s)",
            flush=True,
        )
    order = {s["id"]: i for i, s in enumerate(load_scenarios())}
    ordered = sorted(rows.values(), key=lambda r: order.get(r["id"], len(order)))
    if not ordered:
        raise SystemExit(f"Aucun scénario évalué ({interrupted}).")
    summary = summarize(ordered)
    models = sorted({r.get("model", model) for r in ordered})
    summary.update(
        {
            "provider": provider_name,
            "model": ", ".join(models),
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "rows": ordered}
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if interrupted:
        print(
            f"Arrêt : {interrupted}. {len(ordered)}/{len(order)} scénarios enregistrés ; "
            f"relancer avec --resume quand le quota est rétabli.",
            flush=True,
        )
    elif not ids and not limit and len(ordered) == len(order):
        refresh_agent_metrics()
        write_markdown_report()
    return summary


def write_markdown_report(path: Path = PROJECT_ROOT / "docs" / "evaluation_agent.md") -> None:
    """Tableau d'exactitude des appels par modèle (critère de fin de T23)."""
    results = {
        name: json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
        for name in METRIC_KEY
        if (OUT / f"{name}.json").exists()
    }
    if not results:
        return
    lines = [
        "# Évaluation de l'agent sur les 40 scénarios",
        "",
        "Généré par `python -m transmobil.agent.evaluation`. Date courante figée au 2026-12-11 10:00.",
        "",
        "| Indicateur | "
        + " | ".join(f"{r['summary']['provider']} ({r['summary']['model']})" for r in results.values())
        + " |",
        "| --- | " + " | ".join("---" for _ in results) + " |",
    ]
    rows = [
        ("Exactitude du choix d'outils", "tool_selection_accuracy"),
        ("Exactitude des arguments", "argument_accuracy"),
        ("Chiffres hallucinés (réponses livrées)", "hallucinated_numbers"),
        ("Violations interceptées par le garde-fou", "pre_guard_violations"),
        ("Réponses de repli (synthèse des outils)", "fallback_answers"),
        ("Pièges traités / 10", "traps_handled"),
        ("Latence p50 d'un tour (ms)", "turn_latency_p50_ms"),
        ("Latence p95 d'un tour (ms)", "turn_latency_p95_ms"),
    ]
    for label, key in rows:
        lines.append(f"| {label} | " + " | ".join(str(r["summary"][key]) for r in results.values()) + " |")
    lines += [
        "",
        "## Exactitude par catégorie",
        "",
        "| Catégorie | " + " | ".join(results) + " |",
        "| --- | " + " | ".join("---" for _ in results) + " |",
    ]
    cats = sorted({c for r in results.values() for c in r["summary"]["accuracy_by_category"]})
    for cat in cats:
        lines.append(
            f"| {cat} | "
            + " | ".join(str(r["summary"]["accuracy_by_category"].get(cat, "")) for r in results.values())
            + " |"
        )
    for name, r in results.items():
        lines += [
            "",
            f"## Détail — {name}",
            "",
            "| Scénario | Outils appelés | Choix OK | Arguments | Piège traité |",
            "| --- | --- | --- | --- | --- |",
        ]
        for row in r["rows"]:
            trap = "" if row["trap"] is None else ("oui" if row["trap_handled"] else "non")
            tools = ", ".join(row["tools_called"]) or "—"
            ok = "oui" if row["tool_selection_ok"] else "non"
            lines.append(f"| {row['id']} | {tools} | {ok} | {row['arg_hits']}/{row['arg_checks']} | {trap} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def refresh_agent_metrics() -> dict[str, Any]:
    """Reconstruit la section ``agent`` de metrics.json à partir des évaluations complètes disponibles."""
    sums = {
        key: json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))["summary"]
        for name, key in METRIC_KEY.items()
        if (OUT / f"{name}.json").exists()
    }
    sums = {k: s for k, s in sums.items() if s["scenarios"] == len(load_scenarios())}
    if not sums:
        return {}
    main_key = "api_model" if "api_model" in sums else next(iter(sums))
    agent = {
        "providers": ["api_model", "ollama_model"],
        "tool_selection_accuracy": {k: s["tool_selection_accuracy"] for k, s in sums.items()},
        "argument_accuracy": {k: s["argument_accuracy"] for k, s in sums.items()},
        # Somme sur tous les fournisseurs évalués (choix conservateur).
        "hallucinated_numbers": sum(s["hallucinated_numbers"] for s in sums.values()),
        # Pièges : fournisseur de démonstration (modèle API s'il a été évalué).
        "traps_handled": sums[main_key]["traps_handled"],
    }
    update_metrics({"agent": agent})
    return agent


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    checks = sum(r["arg_checks"] for r in rows)
    latencies = sorted(lat for r in rows for lat in r["turn_latency_ms"])
    p95 = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0.0
    by_cat: dict[str, list[bool]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["tool_selection_ok"])
    return {
        "scenarios": len(rows),
        "tool_selection_accuracy": round(sum(r["tool_selection_ok"] for r in rows) / len(rows), 4),
        "argument_accuracy": round(sum(r["arg_hits"] for r in rows) / checks, 4) if checks else None,
        "hallucinated_numbers": sum(len(r["hallucinated"]) for r in rows),
        "pre_guard_violations": sum(len(r["pre_guard_violations"]) for r in rows),
        "fallback_answers": sum(r["fallback_used"] for r in rows),
        "traps_total": sum(r["trap"] is not None for r in rows),
        "traps_handled": sum(bool(r["trap_handled"]) for r in rows),
        "turn_latency_p50_ms": round(statistics.median(latencies), 1) if latencies else None,
        "turn_latency_p95_ms": round(p95, 1),
        "tokens": {k: sum(r["tokens"][k] for r in rows) for k in ("input_tokens", "output_tokens")},
        "accuracy_by_category": {k: round(sum(v) / len(v), 3) for k, v in by_cat.items()},
    }


def _load_dotenv(env: Path = PROJECT_ROOT / ".env") -> None:
    """Clés d'API de ``.env`` (comme la page de conversation du tableau de bord)."""
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, _, value = line.partition("=")
                if value.strip():
                    os.environ.setdefault(key.strip(), value.strip())


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Évaluation de l'agent sur les 40 scénarios")
    parser.add_argument("--provider", choices=["gemini", "anthropic", "ollama"], required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--resume", action="store_true", help="garder les scénarios déjà notés")
    args = parser.parse_args()
    summary = run(args.provider, args.limit, args.ids, resume=args.resume)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
