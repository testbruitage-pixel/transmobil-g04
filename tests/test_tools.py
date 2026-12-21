"""EF3.1–EF3.3 / T19 — Les 7 outils, leurs schémas, erreurs et garde-fous."""

from __future__ import annotations

import pytest

from transmobil.agent.schemas import TOOL_MODELS, tool_json_schema, tool_specs

FUTURE = "2026-12-12T07:30"


# -- schémas -----------------------------------------------------------------------------------
def test_seven_tools_with_strict_schemas():
    specs = tool_specs()
    assert {s["name"] for s in specs} == {
        "resolve_stop",
        "get_conditions",
        "predict_trip",
        "compare_routes",
        "latest_departure",
        "explain_prediction",
        "report_feedback",
    }
    for s in specs:
        p = s["parameters"]
        assert p["type"] == "object" and p["additionalProperties"] is False
        assert set(p["required"]) == set(p["properties"])
        assert s["description"]


def test_enums_are_exposed_to_the_llm():
    assert tool_json_schema("predict_trip")["properties"]["confidence"]["enum"] == [0.5, 0.8, 0.9, 0.95]
    assert tool_json_schema("latest_departure")["properties"]["risk"]["enum"] == [0.05, 0.1, 0.25]


def test_pydantic_rejects_extra_and_malformed_fields():
    model = TOOL_MODELS["predict_trip"]
    with pytest.raises(ValueError):
        model.model_validate(
            {"origin_stop_id": "Parcelles", "destination_stop_id": "S002", "departure_time": FUTURE, "confidence": 0.9}
        )
    with pytest.raises(ValueError):
        model.model_validate(
            {"origin_stop_id": "S017", "destination_stop_id": "S002", "departure_time": FUTURE, "confidence": 0.7}
        )
    with pytest.raises(ValueError):
        model.model_validate(
            {
                "origin_stop_id": "S017",
                "destination_stop_id": "S002",
                "departure_time": FUTURE,
                "confidence": 0.9,
                "pirate": 1,
            }
        )


# -- chaque outil ------------------------------------------------------------------------------
def test_resolve_stop_unique(executor):
    out = executor.execute("resolve_stop", {"query": "ucad"})
    assert out.ok and out.content["status"] == "unique"
    assert out.content["candidates"][0]["stop_id"] == "S017"


def test_resolve_stop_ambiguous_lists_candidates(executor):
    out = executor.execute("resolve_stop", {"query": "Parcelles"})
    assert out.content["status"] == "ambiguous"
    assert len(out.content["candidates"]) >= 2


def test_resolve_stop_not_found(executor):
    out = executor.execute("resolve_stop", {"query": "Tour Eiffel"})
    assert out.content["status"] == "not_found"


def test_get_conditions_historical_and_simulated(executor):
    hist = executor.execute("get_conditions", {"datetime": "2025-07-15T08:00"}).content
    assert hist["source"] == "historique"
    sim = executor.execute("get_conditions", {"datetime": "2026-12-13T10:00"}).content
    assert sim["source"] == "simulée" and sim["event"] == "match"
    assert 0.0 <= sim["traffic_index"] <= 1.0


def test_predict_trip_returns_ordered_interval(executor):
    out = executor.execute(
        "predict_trip",
        {"origin_stop_id": "S017", "destination_stop_id": "S002", "departure_time": FUTURE, "confidence": 0.9},
    )
    c = out.content
    assert out.ok, c
    assert c["lower_min"] <= c["q50_min"] <= c["upper_min"]
    assert c["arrival_earliest"] <= c["arrival_median"] <= c["arrival_latest"]
    assert c["method"] == "cqr_mondrian_aci"
    assert c["prediction_id"].startswith("P-20261212-")


def test_higher_confidence_gives_wider_interval(executor):
    args = {"origin_stop_id": "S008", "destination_stop_id": "S047", "departure_time": "2026-12-12T18:00"}
    w = {}
    for conf in (0.5, 0.8, 0.9, 0.95):
        c = executor.execute("predict_trip", {**args, "confidence": conf}).content
        w[conf] = c["upper_min"] - c["lower_min"]
    assert w[0.5] < w[0.8] < w[0.95]


def test_predict_trip_without_direct_line(executor):
    out = executor.execute(
        "predict_trip",
        {"origin_stop_id": "S032", "destination_stop_id": "S002", "departure_time": FUTURE, "confidence": 0.9},
    )
    assert not out.ok and out.content["error"] == "NO_DIRECT_LINE"


def test_compare_routes_ranked_by_upper_bound(executor):
    out = executor.execute(
        "compare_routes", {"origin_stop_id": "S032", "destination_stop_id": "S002", "departure_time": FUTURE}
    )
    routes = out.content["routes"]
    assert 2 <= len(routes) <= 3
    uppers = [r["upper_min"] for r in routes]
    assert uppers == sorted(uppers)
    assert any(r["n_transfers"] == 1 for r in routes)
    assert all(r["method"].startswith("bonferroni") for r in routes if r["n_transfers"] == 1)


def test_latest_departure_is_before_arrival(executor):
    out = executor.execute(
        "latest_departure",
        {"origin_stop_id": "S017", "destination_stop_id": "S002", "arrival_time": "2026-12-12T08:30", "risk": 0.1},
    )
    c = out.content
    assert out.ok, c
    assert c["latest_departure"] < "2026-12-12 08:30"
    assert c["status"] == "ok"


def test_lower_risk_means_earlier_departure(executor):
    base = {"origin_stop_id": "S008", "destination_stop_id": "S054", "arrival_time": "2026-12-14T09:00"}
    safe = executor.execute("latest_departure", {**base, "risk": 0.05}).content
    tight = executor.execute("latest_departure", {**base, "risk": 0.25}).content
    assert safe["latest_departure"] <= tight["latest_departure"]


def test_explain_prediction_five_factors(executor):
    pid = executor.execute(
        "predict_trip",
        {
            "origin_stop_id": "S008",
            "destination_stop_id": "S047",
            "departure_time": "2026-12-12T18:00",
            "confidence": 0.9,
        },
    ).content["prediction_id"]
    out = executor.execute("explain_prediction", {"prediction_id": pid})
    assert out.ok and len(out.content["factors"]) == 5
    assert out.latency_ms < 300  # critère T21


def test_report_feedback_updates_aci(executor):
    c = executor.execute(
        "predict_trip",
        {"origin_stop_id": "S017", "destination_stop_id": "S002", "departure_time": FUTURE, "confidence": 0.9},
    ).content
    out = executor.execute(
        "report_feedback", {"prediction_id": c["prediction_id"], "actual_duration_min": c["upper_min"] + 30}
    )
    assert out.ok and out.content["covered"] is False
    upd = out.content["aci_update"]
    assert upd["alpha_after"] < upd["alpha_before"]  # erreur → intervalle plus large
    again = executor.execute("report_feedback", {"prediction_id": c["prediction_id"], "actual_duration_min": 20})
    assert again.content["error"] == "ALREADY_REPORTED"


# -- erreurs et garde-fous ---------------------------------------------------------------------
def test_past_date_is_refused(executor):
    out = executor.execute(
        "predict_trip",
        {
            "origin_stop_id": "S017",
            "destination_stop_id": "S002",
            "departure_time": "2026-12-10T08:00",
            "confidence": 0.9,
        },
    )
    assert out.content["error"] == "PAST_DATE"


def test_unknown_stop_is_refused(executor):
    out = executor.execute(
        "predict_trip",
        {"origin_stop_id": "S999", "destination_stop_id": "S002", "departure_time": FUTURE, "confidence": 0.9},
    )
    assert out.content["error"] == "UNKNOWN_STOP"


def test_out_of_service_hours(executor):
    out = executor.execute(
        "predict_trip",
        {
            "origin_stop_id": "S017",
            "destination_stop_id": "S002",
            "departure_time": "2026-12-12T02:00",
            "confidence": 0.9,
        },
    )
    assert out.content["error"] == "OUT_OF_SERVICE"


def test_validation_error_is_actionable(executor):
    out = executor.execute(
        "predict_trip",
        {"origin_stop_id": "UCAD", "destination_stop_id": "S002", "departure_time": "demain 7h", "confidence": 0.9},
    )
    assert out.error_kind == "validation"
    fields = {d["champ"] for d in out.content["details"]}
    assert {"origin_stop_id", "departure_time"} <= fields


def test_ambiguity_guard_blocks_choice_in_same_turn(executor):
    amb = executor.execute("resolve_stop", {"query": "Parcelles"}).content
    chosen = amb["candidates"][0]["stop_id"]
    out = executor.execute(
        "predict_trip",
        {"origin_stop_id": chosen, "destination_stop_id": "S025", "departure_time": FUTURE, "confidence": 0.9},
    )
    assert out.content["error"] == "AMBIGUOUS_STOP_NOT_CONFIRMED"
    executor.new_turn()  # l'usager a répondu : le choix est désormais le sien
    ok = executor.execute(
        "predict_trip",
        {"origin_stop_id": chosen, "destination_stop_id": "S025", "departure_time": FUTURE, "confidence": 0.9},
    )
    assert ok.ok


def test_unknown_tool(executor):
    assert executor.execute("book_ticket", {}).content["error"] == "UNKNOWN_TOOL"


def test_unknown_prediction_id(executor):
    out = executor.execute("explain_prediction", {"prediction_id": "P-20261212-ABCDEF"})
    assert out.content["error"] == "UNKNOWN_PREDICTION"


def test_invented_stop_ids_are_refused_in_conversation(fresh_backend, resources):
    from transmobil.agent.tools import ToolExecutor

    resolver, conditions = resources
    ex = ToolExecutor(fresh_backend, resolver, conditions, require_resolution=True)
    args = {"origin_stop_id": "S017", "destination_stop_id": "S002", "departure_time": FUTURE, "confidence": 0.9}
    assert ex.execute("predict_trip", args).content["error"] == "UNRESOLVED_STOP_ID"
    ex.execute("resolve_stop", {"query": "UCAD"})
    ex.execute("resolve_stop", {"query": "gare Petersen"})
    assert ex.execute("predict_trip", args).ok
    ex.note_user_message("de S008 à S047")  # identifiants donnés par l'usager lui-même
    out = ex.execute("predict_trip", {**args, "origin_stop_id": "S008", "destination_stop_id": "S047"})
    assert out.ok
