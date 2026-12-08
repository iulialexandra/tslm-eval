"""Tests of the reports."""

import re

import pytest

from tests.tslm_eval import _utils
from tslm_eval.core import reporting
from tslm_eval.core.data.datasets import read_samples
from tslm_eval.core.evaluation import EvaluationRequest, Planner, runs
from tslm_eval.core.metrics import Record
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout
from tslm_eval.timeseries import Baseline, ToyTrainer, ToyTSLM

ANOMALY_DATASET = f"synth/anomaly@{_utils.DATA_VERSION}"
"""The reference of the dataset behind the benchmark `anomaly`."""


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory: pytest.TempPathFactory) -> Store:
    """Provides a store with a training run of three checkpoints, all evaluated.

    The reports only read the store, so one store serves every test of the module.
    """
    store = Store(tmp_path_factory.mktemp("evaluated") / "store")
    _utils.write_datasets(store)
    ToyTrainer(run="demo", epochs=3, suite="smoke").fit(ToyTSLM(), store)
    _utils.run_watcher(store)
    return store


def _anomaly_records(store: Store, model: str) -> list[Record]:
    """Reads the records of the benchmark `anomaly` of the newest smoke run of a model."""
    model_id = ModelRegistry(store).resolve(model)
    run_id = runs.newest_finished_run(store, model_id, "smoke")
    assert run_id is not None
    return runs.read_records(store, run_id, "anomaly")


def _write_scores(store: Store, model_id: str, suite_id: str, benchmarks: dict[str, float]) -> None:
    """Writes the scores of a finished run by hand, with one score per benchmark."""
    scores = {
        "suite_id": suite_id,
        "score": sum(benchmarks.values()) / len(benchmarks),
        "finished": 1.0,
        "benchmarks": {name: {"score": score} for name, score in benchmarks.items()},
    }
    run_id = layout.run_identifier(model_id, suite_id)
    store.write_json(scores, layout.RUNS, run_id, layout.SCORES)


def test_scores_lists_every_checkpoint_with_its_names(evaluated: Store) -> None:
    """Tests that the score table has one line per checkpoint and shows the names."""
    report = reporting.scores(evaluated, "demo", "smoke")
    assert report.startswith("run 'demo' on suite 'smoke'")
    assert sum(line.startswith(("1 ", "2 ", "3 ")) for line in report.splitlines()) == 3
    assert "best" in report
    assert "latest" in report
    assert "note:" not in report


def test_scores_of_a_run_without_evaluations_says_so(evaluated: Store) -> None:
    """Tests the message for a suite that no checkpoint was evaluated on."""
    assert "no finished evaluation" in reporting.scores(evaluated, "demo", "full")


def test_scores_with_runs_of_different_benchmarks_shows_a_dash_and_a_note(
    store: Store, registry: ModelRegistry
) -> None:
    """Tests the table of a suite that got a benchmark between two checkpoints."""
    first = registry.register("run", 1, Baseline())
    second = registry.register("run", 2, ToyTSLM())
    _write_scores(store, first, "tiny-aaaaaaaa", {"anomaly": 0.5})
    _write_scores(store, second, "tiny-bbbbbbbb", {"anomaly": 0.7, "shapes": 0.9})

    report = reporting.scores(store, "run", "tiny")
    header, _, first_row, second_row = report.splitlines()[2:6]
    assert header.split() == ["step", "model", "anomaly", "shapes", "score", "weights", "names"]
    assert first_row.split()[:5] == ["1", first, "0.500", "-", "0.500"]
    assert second_row.split()[:5] == ["2", second, "0.700", "0.900", "0.800"]
    assert "note: the suite file or the scorer changed" in report
    assert "tiny-aaaaaaaa, tiny-bbbbbbbb" in report


def test_trace_overview_names_the_command_for_the_next_step_down(evaluated: Store) -> None:
    """Tests that the overview lists the benchmarks and ends with the next command."""
    report = reporting.trace(evaluated, "demo@best", "smoke")
    assert "asked for as demo@best" in report
    assert "average of the 5 benchmark scores below" in report
    assert report.splitlines()[-1].startswith("next    tslm-eval trace demo@best --suite smoke")


def test_trace_overview_by_identifier_does_not_repeat_the_identifier(evaluated: Store) -> None:
    """Tests that only a reference is shown next to the identifier it stands for."""
    best = ModelRegistry(evaluated).resolve("demo@best")
    report = reporting.trace(evaluated, best, "smoke")
    assert report.splitlines()[0] == f"model   {best}"


def test_trace_overview_shows_the_extra_numbers_of_every_task(evaluated: Store) -> None:
    """Tests that a benchmark is shown with the numbers its scorer names."""
    lines = reporting.trace(evaluated, "demo@best", "smoke").splitlines()
    by_benchmark = {line.split()[0]: line for line in lines if line.strip()}
    assert re.search(r"precision \S+, recall \S+, f1 \S+", by_benchmark["anomaly"])
    assert re.search(r"mase \S+, label_accuracy \S+", by_benchmark["forecast"])
    assert re.search(r"hit_rate \S+", by_benchmark["localize"])


def test_trace_of_a_benchmark_shows_the_average_of_its_records(evaluated: Store) -> None:
    """Tests that the score of a benchmark can be recomputed from the records behind it."""
    records = _anomaly_records(evaluated, "demo@best")
    average = sum(record["score"] for record in records) / len(records)

    report = reporting.trace(evaluated, "demo@best", "smoke", "anomaly")
    assert f"score      {average:.3f}  = average over {len(records)} samples" in report


def test_trace_of_a_benchmark_breaks_the_score_down_by_tag(evaluated: Store) -> None:
    """Tests that a benchmark is shown by tag and with its lowest-scoring samples."""
    report = reporting.trace(evaluated, "demo@best", "smoke", "anomaly")
    assert "by kind" in report
    assert "by size" in report
    assert "the 5 lowest-scoring samples" in report

    only_kind = reporting.trace(evaluated, "demo@best", "smoke", "anomaly", by="kind")
    assert "by kind" in only_kind
    assert "by size" not in only_kind


def test_trace_with_a_slice_lists_only_the_samples_of_that_slice(evaluated: Store) -> None:
    """Tests that `tag=value` narrows the listed samples to one slice."""
    report = reporting.trace(evaluated, "demo@best", "smoke", "anomaly", by="kind=spike", worst=3)
    table = report.split("lowest-scoring samples\n")[1].split("\n\n")[0]
    rows = table.splitlines()[2:]
    assert len(rows) == 3
    assert all("kind=spike" in row for row in rows)


def test_trace_with_a_tag_that_the_samples_do_not_have_raises_and_names_the_tags(
    evaluated: Store,
) -> None:
    """Tests that a mistyped tag is reported and not answered with an empty breakdown."""
    with pytest.raises(LookupError, match="have no tag 'knd'; they have: .*kind"):
        reporting.trace(evaluated, "demo@best", "smoke", "anomaly", by="knd")


def test_trace_with_a_negative_number_of_samples_raises(evaluated: Store) -> None:
    """Tests that a negative number is not read as all samples but the last ones."""
    with pytest.raises(ValueError, match="cannot be negative"):
        reporting.trace(evaluated, "demo@best", "smoke", "anomaly", worst=-1)


def test_trace_with_a_slice_that_has_no_samples_names_no_next_step(evaluated: Store) -> None:
    """Tests that an empty slice ends the report without a sample to look at."""
    report = reporting.trace(evaluated, "demo@best", "smoke", "anomaly", by="kind=unheard-of")
    assert "the 0 lowest-scoring samples" in report
    assert "next " not in report


def test_sample_shows_the_prompt_the_reply_and_where_they_are_stored(evaluated: Store) -> None:
    """Tests that a sample of the second unit can be followed down to its row and its files."""
    best = ModelRegistry(evaluated).resolve("demo@best")
    run_id = runs.newest_finished_run(evaluated, best, "smoke")
    record = _anomaly_records(evaluated, "demo@best")[-1]
    dataset = read_samples(evaluated, ANOMALY_DATASET, "test", 0, _utils.N_SAMPLES)
    row = [sample["id"] for sample in dataset].index(record["sample_id"])

    view = reporting.sample(evaluated, "demo@best", "smoke", "anomaly", record["sample_id"])
    assert row >= 50
    assert f"{ANOMALY_DATASET}, row {row} of datasets/synth/anomaly/1.0.0/test.jsonl" in view
    assert f"model       {best}  (ToyTSLM, run demo, step" in view
    assert "rows 50 to 59, run by thread-" in view
    assert f"prediction  units/{record['unit']}/predictions.jsonl" in view
    assert f"record      runs/{run_id}/records/anomaly.jsonl" in view
    assert f"score     {record['score']:.3f}" in view


def test_trace_of_a_benchmark_says_where_its_records_and_the_replies_are(evaluated: Store) -> None:
    """Tests that the trace names the file of the records and the files of the predictions."""
    best = ModelRegistry(evaluated).resolve("demo@best")
    run_id = runs.newest_finished_run(evaluated, best, "smoke")
    report = reporting.trace(evaluated, "demo@best", "smoke", "anomaly")

    assert f"records    runs/{run_id}/records/anomaly.jsonl" in report
    assert "replies    2 files: units/<key>/predictions.jsonl for keys " in report


def test_diff_counts_the_samples_that_got_worse_and_better(evaluated: Store) -> None:
    """Tests that two checkpoints are compared on the samples both have seen."""
    report = reporting.diff(evaluated, "demo@step-1", "demo@step-3", "smoke", "anomaly")
    counts = re.search(r"(\d+) samples got worse, (\d+) got better, (\d+) unchanged", report)
    assert counts is not None
    assert sum(int(count) for count in counts.groups()) == _utils.N_SAMPLES
    assert f"{_utils.N_SAMPLES} samples seen by both" in report
    assert "change by tag, largest drop first" in report


def test_diff_of_a_checkpoint_with_itself_finds_no_change(evaluated: Store) -> None:
    """Tests that the same records on both sides give no drop and no gain."""
    report = reporting.diff(evaluated, "demo@best", "demo@best", "smoke", "anomaly")
    assert f"0 samples got worse, 0 got better, {_utils.N_SAMPLES} unchanged" in report
    assert "the 0 largest drops" in report


def test_status_and_models_list_the_runs_and_the_checkpoints(evaluated: Store) -> None:
    """Tests the two overviews of the store."""
    status = reporting.status(evaluated)
    assert "0 waiting to be planned, 0 rejected" in status
    assert sum("  finished  " in line for line in status.splitlines()) == 3

    models = reporting.models(evaluated, "demo")
    assert len(models.splitlines()) == 2 + 3
    assert models.splitlines()[0].split() == ["run", "step", "model", "class", "weights", "names"]
    assert "ToyTSLM" in models


def test_status_shows_an_open_run_and_then_a_failed_one(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests the state and the unit counts of a run that is not finished."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    waiting = str(_utils.UNITS_OF_SMOKE)
    assert reporting.status(store).splitlines()[-1].split() == [
        run_id,
        "open",
        "0",
        "0",
        waiting,
        "0",
        "-",
    ]

    planner.close_as_failed(run_id, "closed by the test")
    assert reporting.status(store).splitlines()[-1].split()[:2] == [run_id, "failed"]


@pytest.mark.parametrize(
    ("model", "suite", "benchmark", "message"),
    [
        ("demo@best", "full", None, "has no finished run"),
        ("demo@best", "smoke", "poetry", "has no benchmark"),
        ("demo@worst", "smoke", None, "has no name 'worst'"),
    ],
)
def test_trace_of_something_that_is_not_there_raises_and_says_what_to_do(
    evaluated: Store, model: str, suite: str, benchmark: str | None, message: str
) -> None:
    """Tests that a missing run, benchmark or name is reported with a way forward."""
    with pytest.raises(LookupError, match=message):
        reporting.trace(evaluated, model, suite, benchmark)


def test_trace_of_a_run_that_failed_says_so_and_how_to_retry(
    planner: Planner, store: Store, baseline_id: str
) -> None:
    """Tests that a failed run is not reported as a run that was never asked for."""
    run_id = planner.plan(EvaluationRequest(model=baseline_id, suite="smoke"))
    planner.close_as_failed(run_id, "closed by the test")

    with pytest.raises(LookupError) as raised:
        reporting.trace(store, "baseline@latest", "smoke")
    message = str(raised.value)
    assert f"failed: see runs/{run_id}/failed.json" in message
    assert "tslm-eval submit baseline@latest smoke" in message


def test_sample_with_an_unknown_identifier_raises(evaluated: Store) -> None:
    """Tests that a sample that is not part of the run is reported."""
    with pytest.raises(LookupError, match="has no sample"):
        reporting.sample(evaluated, "demo@best", "smoke", "anomaly", "anomaly-999999")
