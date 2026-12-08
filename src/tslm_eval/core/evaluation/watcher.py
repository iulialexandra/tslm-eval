"""The watcher: the one process that turns requests into running work."""

import time
import traceback
from typing import Any

from loguru import logger

from tslm_eval.core.backends.base import Backend, BackendError
from tslm_eval.core.evaluation import runs, units
from tslm_eval.core.evaluation.planner import Planner
from tslm_eval.core.evaluation.requests import pending_requests
from tslm_eval.core.evaluation.schemas import EvaluationRequest
from tslm_eval.core.evaluation.typings import RunScores, UnitState
from tslm_eval.core.registry import BEST, ModelRegistry
from tslm_eval.core.storage import Store, layout


class Watcher:
    """Turns requests into running work by repeating three steps.

    1. Turn every new request into a planned run.
    2. Make sure enough workers are running for the units that wait.
    3. Close every run whose units are all done.

    What it knows about requests, runs and units is in the store and nowhere
    else. It can be stopped and started again at any time, and nothing is lost
    or computed twice.

    Evaluation during training and evaluation after training take the same
    path. The only difference is who writes the request: the training job
    after it has saved a checkpoint, or a person on the command line.
    """

    def __init__(
        self,
        store: Store,
        backend: Backend,
        registry: ModelRegistry | None = None,
        max_workers: int | None = None,
        prune: bool = False,
    ) -> None:
        """Initializes the watcher.

        Args:
            store: The store that holds the requests, the runs and the queue.
            backend: Where the workers run.
            registry: The model registry. Defaults to the registry of the store.
            max_workers: The largest number of workers to run at once.
                Defaults to as many as fit on the backend, and is never more
                than that.
            prune: Whether to delete the weights of the checkpoints that have
                lost against `best`, after every finished run.

        Raises:
            ValueError: If the largest number of workers is smaller than one.
        """
        if max_workers is not None and max_workers < 1:
            raise ValueError(f"a watcher runs at least one worker at once, not {max_workers}")

        self._store = store
        self._backend = backend
        self._registry = registry or ModelRegistry(store)
        self._planner = Planner(store, self._registry)
        self._max_workers = min(max_workers or backend.slots, backend.slots)
        self._prune = prune

    def watch(self, poll: float = 1.0, until_idle: float | None = None) -> None:
        """Repeats the three steps until it is interrupted.

        Args:
            poll: The seconds to wait between two rounds.
            until_idle: Stops once there has been nothing to do and nothing
                in flight for this many seconds. Defaults to never stopping.
        """
        logger.info(
            f"watching {self._store.root} "
            f"(backend {self._backend.name}, up to {self._max_workers} workers)"
        )
        idle_since = None
        try:
            while True:
                if self.tick():
                    idle_since = None
                elif until_idle is not None:
                    idle_since = idle_since or time.time()
                    if time.time() - idle_since >= until_idle:
                        return
                time.sleep(poll)
        except KeyboardInterrupt:
            logger.info(
                "stopped watching. "
                "Running workers finish their units and leave when nothing is left."
            )

    def tick(self) -> bool:
        """Runs one round of the three steps.

        Returns:
            Whether the round had a request to plan or a run to close, or
            work is still in flight after it. A watcher that is told to stop
            when idle stays as long as this holds, so a request that needs no
            work, such as one for a run that was finished before, keeps it
            from leaving while more of them arrive.
        """
        planned = self._plan_requests()
        self._ensure_workers()
        closed = self._close_runs()
        return bool(
            planned
            or closed
            or pending_requests(self._store)
            or self._store.names(layout.QUEUE)
            or runs.open_runs(self._store)
        )

    def models_in_use(self) -> set[str]:
        """Finds the checkpoints that still have an evaluation ahead of them.

        Returns:
            The identifiers of the checkpoints of the open runs and of the
            requests that are not planned yet.
        """
        in_use = {
            runs.read_plan(self._store, run_id).model_id for run_id in runs.open_runs(self._store)
        }
        for name in pending_requests(self._store):
            try:
                request = self._store.read_json(layout.REQUESTS, name)
                in_use.add(self._registry.resolve(request["model"]))
            except (LookupError, OSError, TypeError, ValueError):
                # A request that cannot be read protects nothing, and planning sets it aside.
                continue
        return in_use

    def _plan_requests(self) -> int:
        """Turns every waiting request into a planned run.

        Returns:
            The number of requests that were planned or set aside.
        """
        names = pending_requests(self._store)
        for name in names:
            self._plan_isolated(name)
        return len(names)

    def _plan_isolated(self, name: str) -> None:
        """Plans one request and keeps any failure of it away from the watcher.

        Requests are files that other processes write, so the watcher cannot
        know what is in one: a model that is not registered, a suite with a
        wrong value, or something that is not a request at all. Whatever the
        reason is, the request is set aside with it, so that it stops neither
        the watcher nor the requests behind it. This is why the catch is broad.
        """
        content: Any = None
        finished_before = None
        try:
            content = self._store.read_json(layout.REQUESTS, name)
            finished_before = self._plan_request(EvaluationRequest.from_dict(content))
        except Exception as error:
            if not self._store.exists(layout.REQUESTS, name):
                # The file is gone, so another watcher was faster. Nothing is wrong with it.
                return
            self._reject(name, content, error)
        self._store.remove(layout.REQUESTS, name)

        if finished_before and self._prune:
            self._prune_run_of(finished_before)

    def _plan_request(self, request: EvaluationRequest) -> str | None:
        """Plans one request and reports what the plan holds.

        Returns:
            The identifier of the checkpoint if its run was finished before, else `None`.
        """
        run_id = self._planner.plan(request)
        plan = runs.read_plan(self._store, run_id)
        finished_before = self._store.exists(layout.RUNS, run_id, layout.SCORES)
        if finished_before:
            summary = "finished before, nothing to do"
        else:
            summary = f"{plan.units_total} units, {plan.units_reused} reused"
        logger.info(f"planned   {run_id}: {summary} ({request.trigger})")
        return plan.model_id if finished_before else None

    def _reject(self, name: str, content: Any, error: Exception) -> None:
        """Sets a request aside, together with the reason why it could not be planned."""
        reason = str(error) or repr(error)
        fields = content if isinstance(content, dict) else {"content": content}
        self._store.write_json({**fields, "error": reason}, layout.REQUESTS, layout.REJECTED, name)

        asked_for = fields.get("asked_for", fields.get("model", name))
        logger.info(f"rejected  {asked_for} on {fields.get('suite')}: {reason}")

    def _ensure_workers(self) -> None:
        """Starts workers if units wait and fewer workers run than could.

        The backend is only asked when a unit waits, so an idle watcher does
        not keep a pool of machines alive. A backend that cannot start workers
        right now, for example because the pool was just removed, is asked
        again in the next round.
        """
        left = self._unfinished_units()
        if "waiting" not in left:
            return

        try:
            active = self._backend.active()
            wanted = min(self._max_workers, len(left))
            if wanted > active:
                self._backend.start(wanted - active, self._store)
                logger.info(
                    f"workers   {active} -> {wanted} on {self._backend.name} "
                    f"({len(left)} units left)"
                )
        except BackendError as error:
            logger.info(
                f"workers   could not be started on {self._backend.name}, will retry: {error!r}"
            )

    def _unfinished_units(self) -> list[UnitState]:
        """Reads the states of the queued units that are not finished.

        Markers of units that are done or given up are removed on the way.
        They are left behind when a worker dies before it can tidy up.
        """
        left: list[UnitState] = []
        for marker in self._store.names(layout.QUEUE):
            state = units.unit_state(self._store, layout.marker_key(marker))
            if state in ("done", "failed"):
                self._store.remove(layout.QUEUE, marker)
            else:
                left.append(state)
        return left

    def _close_runs(self) -> int:
        """Closes every open run whose units are all done or given up.

        Returns:
            The number of runs that were closed, with scores or as failed.
        """
        closed = 0
        for run_id in runs.open_runs(self._store):
            scores = self._finalize_isolated(run_id)
            if scores is None:
                if self._store.exists(layout.RUNS, run_id, layout.FAILED):
                    logger.info(f"failed    {run_id}: see runs/{run_id}/failed.json")
                    closed += 1
                continue

            closed += 1

            note = "  -> new best" if scores["promoted"] else ""
            logger.info(
                f"finished  {run_id}: score {scores['score']:.3f}, "
                f"{scores['wall_seconds']:.1f}s after the request, "
                f"{scores['compute_seconds']:.1f}s of model time{note}"
            )
            if self._prune:
                self._prune_run_of(scores["model_id"])
        return closed

    def _finalize_isolated(self, run_id: str) -> RunScores | None:
        """Finishes a run and keeps any failure of it away from the watcher.

        A run whose records cannot be read or averaged would fail in every
        round and stop all other runs. Whatever the reason is, the run is
        closed as failed, with the reason and its traceback written down. This
        is why the catch is broad.
        """
        try:
            return self._planner.finalize(run_id)
        except Exception as error:
            self._planner.close_as_failed(run_id, repr(error), traceback=traceback.format_exc())
            return None

    def _prune_run_of(self, model_id: str) -> None:
        """Deletes the weights of the training run of a checkpoint that nobody needs.

        A checkpoint is needed while an evaluation of it is ahead, and until
        it has lost against `best`.
        """
        run = self._registry.meta(model_id).run
        needed = self.models_in_use() | self._not_compared(run)
        for pruned in self._registry.prune(run, protect=needed):
            logger.info(f"pruned    weights of {pruned} (predictions and scores kept)")

    def _not_compared(self, run: str) -> set[str]:
        """Finds the checkpoints of a training run that have not lost against `best`.

        A checkpoint has lost once it has scores on the suite that `best` was
        chosen on. Without such scores it could still become the best one:
        its run may have failed and be asked for again, or `best` may have
        been removed to be chosen afresh. While a training run has no `best`,
        none of its checkpoints has lost. The same holds while `best` is a
        checkpoint without weights, which a change of the scoring code can
        lead to: the weights that are left are then the best ones there are.
        """
        checkpoints = {meta.model_id for meta in self._registry.models(run)}
        best = self._registry.aliases(run).get(BEST)
        if best is None or best.suite is None or self._registry.meta(best.model_id).pruned:
            return checkpoints
        return {
            model_id
            for model_id in checkpoints
            if not self._store.exists(
                layout.RUNS, layout.run_identifier(model_id, best.suite), layout.SCORES
            )
        }
