"""Tests of the evaluation requests."""

from tslm_eval.core.evaluation import EvaluationRequest, pending_requests, submit_request
from tslm_eval.core.storage import Store, layout

MODEL_ID = "demo-step001-0a1b2c3d"
"""The identifier of a checkpoint, which a request does not need to be registered."""


def test_submit_request_stores_the_identifier_and_what_was_asked_for(empty_store: Store) -> None:
    """Tests the fields of a request that a person made with a reference."""
    name = submit_request(empty_store, MODEL_ID, "full", asked_for="demo@best", promote=True)
    request = EvaluationRequest.from_dict(empty_store.read_json(layout.REQUESTS, name))

    assert (request.model, request.asked_for, request.suite) == (MODEL_ID, "demo@best", "full")
    assert (request.trigger, request.promote, request.priority) == ("manual", True, 5)
    assert request.requested is not None


def test_submit_request_without_a_reference_stores_the_identifier_as_what_was_asked_for(
    empty_store: Store,
) -> None:
    """Tests that a request by identifier says so."""
    name = submit_request(empty_store, MODEL_ID, "smoke")
    assert empty_store.read_json(layout.REQUESTS, name)["asked_for"] == MODEL_ID


def test_pending_requests_lists_the_oldest_first_and_leaves_out_the_rejected_ones(
    empty_store: Store,
) -> None:
    """Tests that only the requests that still wait to be planned are listed."""
    first = submit_request(empty_store, MODEL_ID, "smoke")
    second = submit_request(empty_store, MODEL_ID, "full")
    empty_store.write_json({}, layout.REQUESTS, layout.REJECTED, "0-set-aside.json")

    assert pending_requests(empty_store) == [first, second]
