"""Planning and finishing an evaluation run.

A run is one model on one suite. Planning cuts it into units of work. Finishing
scores the predictions that the workers stored for its units, keeps one record
per sample and averages the scores.

Planning and finishing can both be repeated safely. Each of them writes the
same files again, so a watcher that was killed half-way simply starts over.
"""

import dataclasses
import time
from typing import Any

from tslm_eval.core.data.datasets import stored
from tslm_eval.core.evaluation import runs, units
from tslm_eval.core.evaluation.schemas import (
    BenchmarkPlan,
    EvaluationRequest,
    RunFailure,
    RunPlan,
    Unit,
    UnitResult,
)
from tslm_eval.core.evaluation.suites import Benchmark, Suite, load_suite
from tslm_eval.core.evaluation.typings import BenchmarkScores, RunScores
from tslm_eval.core.metrics import aggregation, scoring
from tslm_eval.core.metrics.typings import Record
from tslm_eval.core.registry import ModelRegistry
from tslm_eval.core.storage import Store, layout

SCORE_DECIMALS = 4
"""The number of decimals that are kept of a score."""


class Planner:
    """Turns requests into runs of units, and the predictions of finished units into scores."""

    def __init__(self, store: Store, registry: ModelRegistry | None = None) -> None:
        """Initializes the planner.

        Args:
            store: The store that holds the runs, the units and the queue.
            registry: The model registry. Defaults to the registry of the store.
        """
        self._store = store
        self._registry = registry or ModelRegistry(store)

    def plan(self, request: EvaluationRequest) -> str:
        """Turns a request into a run.

        It writes the plan of the run and queues the units that are neither
        done nor queued. A run that was finished before is left as it is.

        Args:
            request: The request to plan.

        Returns:
            The identifier of the run.

        Raises:
            LookupError: If the model of the request is not registered.
            FileNotFoundError: If the suite, one of its datasets or the split
                of a dataset is missing, or if units would have to run and
                the weights of the model were pruned.
            ValueError: If the suite file is not valid.
        """
        model_id = self._registry.resolve(request.model)
        suite = load_suite(request.suite)
        run_id = layout.run_identifier(model_id, suite.identifier)

        if self._store.exists(layout.RUNS, run_id, layout.SCORES):
            if request.promote:
                score = runs.read_scores(self._store, run_id)["score"]
                self._registry.promote(model_id, score, suite.identifier)
            return run_id

        benchmarks, to_queue = self._plan_benchmarks(model_id, suite)
        if to_queue and self._registry.meta(model_id).pruned:
            raise FileNotFoundError(
                f"the weights of {model_id} were pruned, and {len(to_queue)} units of suite "
                f"'{suite.name}' were never run, so there are no predictions to score"
            )
        self._queue(to_queue, request.priority)
        self._store.remove(layout.RUNS, run_id, layout.FAILED)

        if not self._store.exists(layout.RUNS, run_id, layout.PLAN):
            self._write_plan(run_id, model_id, suite, request, benchmarks, len(to_queue))
        elif request.promote:
            self._allow_promotion(run_id)
        return run_id

    def finalize(self, run_id: str) -> RunScores | None:
        """Closes a run if it can be closed.

        If every unit of the run is done, its predictions are scored and the
        scores are written. If a unit was given up, the run is closed as
        failed. Otherwise nothing happens.

        Args:
            run_id: The identifier of the run.

        Returns:
            The scores of the run if it was finished by this call, else `None`.
        """
        plan = runs.read_plan(self._store, run_id)
        states = {key: units.unit_state(self._store, key) for key in plan.unit_keys}

        given_up = [key for key, state in states.items() if state == "failed"]
        if given_up:
            self.close_as_failed(
                run_id,
                f"{len(given_up)} of its {len(states)} units were given up",
                failed_units={key: self._reason(key) for key in given_up},
            )
            return None
        if any(state != "done" for state in states.values()):
            return None

        scores = self._score(plan)
        self._store.write_json(scores, layout.RUNS, run_id, layout.SCORES)
        return scores

    def close_as_failed(
        self,
        run_id: str,
        error: str,
        failed_units: dict[str, Any] | None = None,
        traceback: str | None = None,
    ) -> None:
        """Closes a run without scores and writes down why.

        Asking for the run again removes the note and retries the run.

        Args:
            run_id: The identifier of the run.
            error: What went wrong, in one sentence.
            failed_units: The reason of every unit that was given up, by its key.
            traceback: The traceback, if the run is closed because of an exception.
        """
        failure = RunFailure(
            run_id=run_id, error=error, failed_units=failed_units, traceback=traceback
        )
        self._store.write_json(failure.to_dict(), layout.RUNS, run_id, layout.FAILED)

    def _plan_benchmarks(
        self, model_id: str, suite: Suite
    ) -> tuple[list[BenchmarkPlan], list[Unit]]:
        """Cuts every benchmark of a suite into units.

        Returns:
            The planned benchmarks, and the units that still have to be queued.
        """
        queued = {layout.marker_key(marker) for marker in self._store.names(layout.QUEUE)}
        benchmarks: list[BenchmarkPlan] = []
        to_queue: list[Unit] = []
        for benchmark in suite.benchmarks:
            planned, new_units = self._plan_benchmark(model_id, suite, benchmark, queued)
            benchmarks.append(planned)
            to_queue.extend(new_units)
        return benchmarks, to_queue

    def _plan_benchmark(
        self, model_id: str, suite: Suite, benchmark: Benchmark, queued: set[str]
    ) -> tuple[BenchmarkPlan, list[Unit]]:
        """Cuts one benchmark into units and finds the ones that still have to be queued.

        The keys of the units that have to be queued are added to `queued`.
        A finished unit that has lost its description gets it back. A worker
        that outlived an emptied store can leave such a unit behind.
        """
        meta = stored.read_meta(self._store, benchmark.dataset, benchmark.split)
        n_samples = min(benchmark.limit or meta.n, meta.n)
        shard_size = benchmark.shard_size or suite.shard_size

        keys: list[str] = []
        new_units: list[Unit] = []
        for start, stop in units.shards(n_samples, shard_size):
            key = units.unit_key(model_id, benchmark.dataset, benchmark.split, start, stop)
            unit = Unit(
                model_id=model_id,
                dataset=benchmark.dataset,
                split=benchmark.split,
                start=start,
                stop=stop,
                key=key,
                task=meta.task,
                samples=stop - start,
            )
            keys.append(key)
            if self._has_to_be_queued(key, queued):
                queued.add(key)
                new_units.append(unit)
            elif not self._store.exists(layout.UNITS, key, layout.UNIT):
                self._store.write_json(unit.to_dict(), layout.UNITS, key, layout.UNIT)

        planned = BenchmarkPlan(
            name=benchmark.name,
            dataset=benchmark.dataset,
            split=benchmark.split,
            task=meta.task,
            n=n_samples,
            units=keys,
        )
        return planned, new_units

    def _has_to_be_queued(self, key: str, queued: set[str]) -> bool:
        """Checks whether a unit is neither done nor queued.

        A unit that was given up gets a fresh start on the way, because asking
        again means trying again. It is queued even if it seemed to be queued:
        a worker removes the marker of such a unit when it comes across it,
        which can happen between the listing of the queue and this check. A
        second marker for one unit does no harm.
        """
        state = units.unit_state(self._store, key)
        if state == "failed":
            units.reset(self._store, key)
            return True
        return state != "done" and key not in queued

    def _queue(self, new_units: list[Unit], priority: int) -> None:
        """Writes the units and their queue markers.

        The largest units go first, so that the workers finish at about the
        same time.
        """
        created = int(time.time() * 1000)
        ordered = sorted(new_units, key=lambda unit: -unit.samples)
        for rank, unit in enumerate(ordered):
            self._store.write_json(unit.to_dict(), layout.UNITS, unit.key, layout.UNIT)
            marker = layout.queue_marker(priority, created, rank, unit.key)
            self._store.write_json({}, layout.QUEUE, marker)

    def _write_plan(
        self,
        run_id: str,
        model_id: str,
        suite: Suite,
        request: EvaluationRequest,
        benchmarks: list[BenchmarkPlan],
        n_queued: int,
    ) -> None:
        """Writes the plan of a run that is planned for the first time."""
        total = sum(len(benchmark.units) for benchmark in benchmarks)
        plan = RunPlan(
            run_id=run_id,
            model_id=model_id,
            suite=suite.content,
            suite_id=suite.identifier,
            request=request.to_dict(),
            created=time.time(),
            benchmarks=benchmarks,
            units_total=total,
            units_reused=total - n_queued,
        )
        self._store.write_json(plan.to_dict(), layout.RUNS, run_id, layout.PLAN)

    def _allow_promotion(self, run_id: str) -> None:
        """Marks an open run as one whose result may move `best`."""
        plan = runs.read_plan(self._store, run_id)
        promoted = dataclasses.replace(plan, request={**plan.request, "promote": True})
        self._store.write_json(promoted.to_dict(), layout.RUNS, run_id, layout.PLAN)

    def _reason(self, key: str) -> dict[str, Any]:
        """Reads why the last attempt to run a unit failed."""
        if self._store.exists(layout.UNITS, key, layout.ERROR):
            return self._store.read_json(layout.UNITS, key, layout.ERROR)
        return {"error": f"{units.MAX_TRIES} workers started this unit and none finished it"}

    def _score(self, plan: RunPlan) -> RunScores:
        """Scores the predictions of a finished run and averages them into its scores.

        `best` is moved before the scores are written. If the process dies in
        between, the run is still open and both steps are simply done again.
        """
        results = [self._read_result(key) for key in plan.unit_keys]
        benchmarks = {
            benchmark.name: self._score_benchmark(plan.run_id, benchmark)
            for benchmark in plan.benchmarks
        }
        score = round(
            sum(scores["score"] for scores in benchmarks.values()) / len(benchmarks),
            SCORE_DECIMALS,
        )
        requested = plan.request.get("requested", plan.created)
        promoted = bool(plan.request.get("promote")) and self._registry.promote(
            plan.model_id, score, plan.suite_id
        )
        return {
            "run_id": plan.run_id,
            "model_id": plan.model_id,
            "suite_id": plan.suite_id,
            "score": score,
            "benchmarks": benchmarks,
            "finished": time.time(),
            "wall_seconds": round(time.time() - requested, 2),
            "compute_seconds": round(sum(result.seconds for result in results), 2),
            "workers": sorted({result.worker for result in results}),
            "units_reused": plan.units_reused,
            "promoted": promoted,
        }

    def _score_benchmark(self, run_id: str, benchmark: BenchmarkPlan) -> BenchmarkScores:
        """Scores one benchmark, keeps its records and summarises them, as a whole and by tag.

        The records are written into the folder of the run, one line per
        sample. Every number of the summary is an average over these lines.
        """
        records = [record for key in benchmark.units for record in self._score_unit(key)]
        self._store.write_jsonl(
            records, layout.RUNS, run_id, layout.RECORDS, layout.records_name(benchmark.name)
        )
        return {
            **aggregation.summarise(records),
            "by": aggregation.by_tag(records),
            "dataset": benchmark.dataset,
            "split": benchmark.split,
            "task": benchmark.task,
            "units": benchmark.units,
        }

    def _score_unit(self, key: str) -> list[Record]:
        """Scores the stored reply to every sample of a finished unit.

        The samples are read from the dataset version again, which never
        changes, and joined with the predictions row by row.

        Raises:
            ValueError: If the predictions are not those of the samples of the
                unit. The unit then no longer counts as done, so asking for
                the run again runs it again.
        """
        unit = Unit.from_dict(self._store.read_json(layout.UNITS, key, layout.UNIT))
        samples = stored.read_samples(self._store, unit.dataset, unit.split, unit.start, unit.stop)
        predictions = self._store.read_jsonl(layout.UNITS, key, layout.PREDICTIONS)
        if [row["sample_id"] for row in predictions] != [sample["id"] for sample in samples]:
            units.reopen(self._store, key)
            raise ValueError(
                f"the predictions of unit {key} do not match rows {unit.start} to "
                f"{unit.stop - 1} of {unit.dataset}, so the unit is open again"
            )
        return [
            scoring.record(sample, row["prediction"], key)
            for sample, row in zip(samples, predictions, strict=True)
        ]

    def _read_result(self, key: str) -> UnitResult:
        """Reads the marker of a finished unit."""
        return UnitResult.from_dict(self._store.read_json(layout.UNITS, key, layout.DONE))
