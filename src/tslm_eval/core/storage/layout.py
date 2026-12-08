"""The names of the folders and files inside the store.

The layout is::

    datasets/<org>/<name>/<version>/   benchmark data, never changed once written
    models/<model_id>/                 one checkpoint: weights.pt and meta.json
    aliases/<run>/                     movable names for checkpoints: latest, best
    requests/                          "please evaluate model M on suite S"
    runs/<run_id>/                     one evaluation run: plan.json, records/, scores.json
    units/<key>/                       one piece of work: unit, claims, predictions, done
    queue/                             one marker per unit that still has to run
"""

DATASETS = "datasets"
"""The folder with one sub-folder per dataset version."""

MODELS = "models"
"""The folder with one sub-folder per checkpoint."""

ALIASES = "aliases"
"""The folder with the movable names of every training run."""

REQUESTS = "requests"
"""The folder with the evaluation requests that are not planned yet."""

REJECTED = "rejected"
"""The sub-folder of the requests that could not be planned."""

RUNS = "runs"
"""The folder with one sub-folder per evaluation run."""

UNITS = "units"
"""The folder with one sub-folder per unit of work."""

QUEUE = "queue"
"""The folder with one marker file per unit that is not finished."""

FOLDERS = (DATASETS, MODELS, ALIASES, REQUESTS, RUNS, UNITS, QUEUE)
"""Every top-level folder the package creates in the store."""

META = "meta.json"
"""The description of a dataset version or of a checkpoint."""

WEIGHTS = "weights.pt"
"""The weights of a checkpoint, as the `state_dict` of its model."""

HISTORY = "history.jsonl"
"""The log of every move of a name of one training run."""

PLAN = "plan.json"
"""The plan of an evaluation run."""

SCORES = "scores.json"
"""The scores of a finished evaluation run."""

FAILED = "failed.json"
"""The reason why an evaluation run could not be finished."""

UNIT = "unit.json"
"""The description of a unit of work."""

PREDICTIONS = "predictions.jsonl"
"""The replies of the model to the samples of a finished unit, one line per sample."""

RECORDS = "records"
"""The sub-folder of a finished run with the scored per-sample records of every benchmark."""

DONE = "done.json"
"""The marker and the timing of a finished unit."""

ERROR = "error.json"
"""The reason why the last attempt to run a unit failed."""

CLAIM_PREFIX = "claim-"
"""The prefix of the numbered claim files of a unit."""

HIDDEN_PREFIX = "."
"""The prefix of the entries that a listing leaves out.

They are files that are still being written, and files that a file manager
adds to a folder it has shown, such as `.DS_Store`.
"""

TEMPORARY_PREFIX = f"{HIDDEN_PREFIX}tmp-"
"""The prefix of files and folders that are still being written."""

SPLIT_META_SUFFIX = ".meta.json"
"""Ends the name of the file that describes one split of a dataset version."""

RUN_ID_SEPARATOR = "--"
"""Separates the model identifier from the suite identifier in a run identifier."""


def claim_name(attempt: int) -> str:
    """Builds the name of the claim file of an attempt to run a unit.

    Args:
        attempt: The number of the attempt, counted from zero.

    Returns:
        The file name, for example `claim-000.json`.
    """
    return f"{CLAIM_PREFIX}{attempt:03d}.json"


def claim_attempt(name: str) -> int:
    """Reads the number of the attempt out of the name of a claim file.

    Args:
        name: The name of a claim file, for example `claim-002.json`.

    Returns:
        The number of the attempt.
    """
    return int(name[len(CLAIM_PREFIX) : len(CLAIM_PREFIX) + 3])


def records_name(benchmark: str) -> str:
    """Builds the name of the file with the scored records of one benchmark of a run.

    Args:
        benchmark: The name of the benchmark in its suite.

    Returns:
        The file name, for example `anomaly.jsonl`.
    """
    return f"{benchmark}.jsonl"


def run_identifier(model_id: str, suite_id: str) -> str:
    """Builds the identifier of the run of a model on a suite.

    Args:
        model_id: The identifier of the checkpoint.
        suite_id: The identifier of the suite.

    Returns:
        The identifier of the run, which is also the name of its folder.
    """
    return f"{model_id}{RUN_ID_SEPARATOR}{suite_id}"


def queue_marker(priority: int, created: int, rank: int, key: str) -> str:
    """Builds the name of the queue marker of a unit.

    The names sort the way the units should be taken: by priority, then by
    the time they were queued, then by their rank among the units that were
    queued together.

    Args:
        priority: The priority of the request. Lower numbers run first.
        created: The time the unit was queued, in milliseconds since the epoch.
        rank: The position of the unit among the units queued with it.
        key: The key of the unit.

    Returns:
        The file name of the marker.
    """
    return f"{priority:02d}-{created}-{rank:04d}-{key}"


def marker_key(marker: str) -> str:
    """Reads the key of the unit out of the name of a queue marker.

    Args:
        marker: The name of a queue marker.

    Returns:
        The key of the unit the marker stands for.
    """
    return marker.rsplit("-", 1)[-1]
