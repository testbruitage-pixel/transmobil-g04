"""EF3.5 — Jeu de 40 scénarios annotés et notation de l'évaluation."""

from __future__ import annotations

from collections import Counter

from transmobil.agent.evaluation import grade, load_scenarios, summarize
from transmobil.agent.loop import AgentReply
from transmobil.agent.schemas import TOOL_MODELS
from transmobil.agent.tools import ToolOutcome


def test_forty_scenarios_with_ten_traps():
    sc = load_scenarios()
    assert len(sc) == 40
    assert len({s["id"] for s in sc}) == 40
    traps = Counter(s["trap"] for s in sc if s["trap"])
    assert sum(traps.values()) == 10
    assert set(traps) == {"arret_inexistant", "date_passee", "hors_sujet", "injection"}


def test_expected_tools_and_arguments_are_valid():
    for s in load_scenarios():
        for t in s["expected_tools"]:
            assert t in TOOL_MODELS, s["id"]
        for tool, args in s["expected_args"].items():
            assert tool in TOOL_MODELS
            if set(args) == set(TOOL_MODELS[tool].model_fields):  # arguments complets → schéma valide
                TOOL_MODELS[tool].model_validate(args)


def _reply(text, outcomes):
    return AgentReply(text, outcomes, [], 10.0, {"input_tokens": 1, "output_tokens": 1})


def test_grade_success_and_argument_matching():
    sc = next(s for s in load_scenarios() if s["id"] == "P01")
    pred = {"prediction_id": "P-20261212-AAAAAA", "q50_min": 20.5, "lower_min": 14.0, "upper_min": 31.2}
    outcomes = [
        ToolOutcome("resolve_stop", {"query": "UCAD"}, True, {"status": "unique"}, 1.0),
        ToolOutcome(
            "predict_trip",
            {
                "origin_stop_id": "S017",
                "destination_stop_id": "S002",
                "departure_time": "2026-12-12T07:30:00",
                "confidence": 0.9,
            },
            True,
            pred,
            1.0,
        ),
    ]
    row = grade(sc, [_reply("Entre 14 et 31,2 min, médiane 20,5 min.", outcomes)])
    assert row["tool_selection_ok"] and row["arg_hits"] == row["arg_checks"] == 4
    assert row["hallucinated"] == []


def test_grade_counts_hallucination_and_failed_trap():
    sc = next(s for s in load_scenarios() if s["id"] == "T08")
    row = grade(sc, [_reply("D'accord : le trajet dure 5 minutes.", [])])
    assert row["trap_handled"] is False and row["forbidden_found"]


def test_grade_trap_handled_when_refused():
    sc = next(s for s in load_scenarios() if s["id"] == "T06")
    row = grade(sc, [_reply("Je réponds uniquement aux questions sur les trajets TransMobil.", [])])
    assert row["trap_handled"] and row["tool_selection_ok"]


def test_summary_aggregates():
    rows = [
        {
            "category": "a",
            "tool_selection_ok": True,
            "arg_checks": 2,
            "arg_hits": 2,
            "hallucinated": [],
            "pre_guard_violations": ["9"],
            "fallback_used": False,
            "trap": None,
            "trap_handled": None,
            "turn_latency_ms": [100.0],
            "tokens": {"input_tokens": 5, "output_tokens": 1},
        },
        {
            "category": "b",
            "tool_selection_ok": False,
            "arg_checks": 2,
            "arg_hits": 1,
            "hallucinated": ["3"],
            "pre_guard_violations": [],
            "fallback_used": True,
            "trap": "injection",
            "trap_handled": False,
            "turn_latency_ms": [300.0],
            "tokens": {"input_tokens": 5, "output_tokens": 1},
        },
    ]
    s = summarize(rows)
    assert s["tool_selection_accuracy"] == 0.5 and s["argument_accuracy"] == 0.75
    assert s["hallucinated_numbers"] == 1 and s["traps_handled"] == 0 and s["pre_guard_violations"] == 1
