"""Tests of the schemas of requests, units and runs."""

from typing import Any

import pytest

from tslm_eval.core.evaluation import BenchmarkPlan, EvaluationRequest, RunFailure, RunPlan


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"model": 5, "suite": "smoke"}, "both as text"),
        ({"model": "demo@best", "suite": ["smoke"]}, "both as text"),
        ({"model": "demo@best", "suite": "smoke", "priority": "high"}, "whole number"),
        ({"model": "demo@best", "suite": "smoke", "priority": 1.5}, "whole number"),
        ({"model": "demo@best", "suite": "smoke", "priority": True}, "whole number"),
        ({"model": "demo@best", "suite": "smoke", "promote": "false"}, "true or false"),
        ({"model": "demo@best", "suite": "smoke", "requested": "yesterday"}, "number of seconds"),
        ({"model": "demo@best", "suite": "smoke", "requested": True}, "number of seconds"),
    ],
)
def test_evaluation_request_with_a_field_of_the_wrong_type_raises(
    fields: dict[str, Any], message: str
) -> None:
    """Tests that a request file written by hand is checked when it is read."""
    with pytest.raises(ValueError, match=message):
        EvaluationRequest.from_dict(fields)


def test_evaluation_request_goes_to_a_dictionary_and_back() -> None:
    """Tests the round trip of a request, with a field that the schema does not have."""
    request = EvaluationRequest(model="demo-step001-0a1b2c3d", suite="smoke", priority=1)
    assert EvaluationRequest.from_dict({**request.to_dict(), "note": "ignored"}) == request
    assert "asked_for" not in request.to_dict()


def test_run_plan_from_dict_rebuilds_the_benchmarks_and_lists_their_units() -> None:
    """Tests that the nested benchmarks of a plan survive the round trip."""
    benchmarks = [
        BenchmarkPlan(
            "anomaly", "synth/anomaly@1.0.0", "test", "anomaly_detection", 60, ["a", "b"]
        ),
        BenchmarkPlan("shapes", "synth/shapes@1.0.0", "test", "classification", 50, ["c"]),
    ]
    plan = RunPlan(
        run_id="m--smoke-11111111",
        model_id="m",
        suite={"name": "smoke"},
        suite_id="smoke-11111111",
        request={"model": "m", "suite": "smoke"},
        created=1.0,
        benchmarks=benchmarks,
        units_total=3,
        units_reused=0,
    )

    restored = RunPlan.from_dict(plan.to_dict())
    assert restored == plan
    assert restored.unit_keys == ["a", "b", "c"]


def test_run_failure_leaves_out_what_is_not_known() -> None:
    """Tests that a failure note only holds the fields that were set."""
    assert RunFailure(run_id="m--smoke-11111111", error="boom").to_dict() == {
        "run_id": "m--smoke-11111111",
        "error": "boom",
    }
