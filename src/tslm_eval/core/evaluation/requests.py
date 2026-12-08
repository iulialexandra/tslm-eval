"""Evaluation requests: small files that ask for one model on one suite."""

import secrets
import time

from tslm_eval.core.evaluation.schemas import DEFAULT_PRIORITY, MANUAL_TRIGGER, EvaluationRequest
from tslm_eval.core.storage import Store, layout


def submit_request(
    store: Store,
    model_id: str,
    suite: str,
    asked_for: str | None = None,
    trigger: str = MANUAL_TRIGGER,
    promote: bool = False,
    priority: int = DEFAULT_PRIORITY,
) -> str:
    """Leaves a request in the store. This is all a training job has to do.

    It writes one small file and returns at once. A watcher that runs
    elsewhere picks the request up and starts the evaluation on other compute.
    The model is given as an identifier, so a name that moves later cannot
    change what was asked for.

    Args:
        store: The store to leave the request in.
        model_id: The identifier of the checkpoint to evaluate.
        suite: The name of the suite, or the path of a suite file.
        asked_for: The reference the requester used, such as `demo@best`.
            Defaults to the identifier.
        trigger: Who asks, for example `training` or `manual`.
        promote: Whether the result may move the name `best` of the training run.
        priority: The priority of the units. Lower numbers run first.

    Returns:
        The name of the request file.
    """
    request = EvaluationRequest(
        model=model_id,
        asked_for=asked_for or model_id,
        suite=suite,
        trigger=trigger,
        promote=promote,
        priority=priority,
        requested=time.time(),
    )
    name = f"{time.time_ns()}-{secrets.token_hex(2)}.json"
    store.write_json(request.to_dict(), layout.REQUESTS, name)
    return name


def pending_requests(store: Store) -> list[str]:
    """Lists the requests that are waiting to be planned.

    Args:
        store: The store to look in.

    Returns:
        The names of the request files, oldest first.
    """
    return [name for name in store.names(layout.REQUESTS) if name.endswith(".json")]
