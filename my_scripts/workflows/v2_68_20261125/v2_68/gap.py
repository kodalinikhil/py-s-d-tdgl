"""Restartable 68x68 gap solves on the reduced twist quadrature.

One task relaxes one row along the instance's twist ladder (ordinary grids,
Anderson backtracking with cooldown), then confirms the final-grid state with
plain linear mixing under the same frozen criteria (G1b). Every iteration is
checkpointed atomically; a later instance continues an unfinished stage exactly
(``solve(restart=...)``) or starts the next stage from the last stationary gap.

Each gap evaluation inside ``tdgl.bdg.solve`` is routed through
``tdgl.vortexlattice.quadrature.reduced_evaluate``: one eigensolve per orbit of
the half-cell translation and core inversion. The reduction refuses any gap or
problem that is not invariant to 1e-9, so a broken symmetry stops the row
instead of being averaged away. The saved settings record the full ordinary
grid; the reduction is an evaluation detail and does not enter the identity.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

from .common import (ENGINE, SYMMETRY_TOLERANCE, digest, engine_identity, gap_config, read_json,
                     require, write_json)
from . import rows as R

STAGES_SCHEMA = "v2_68.gap.v1"
THREAD_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


class BudgetStop(Exception):
    """Stop before an evaluation that would not finish inside the budget."""


class Clock:
    """Wall budget enforced before every eigensolve and every gap evaluation."""

    def __init__(self, budget, margin=180.0):
        self.deadline = time.monotonic() + budget
        self.margin = margin
        self.signal_received = None
        self.eigensolves = 0
        self.eigensolve_seconds = deque(maxlen=3)
        self.evaluation_seconds = {}
        self.stop = None

    def on_signal(self, signum, frame):
        self.signal_received = int(signum)

    def remaining(self):
        return self.deadline - time.monotonic()

    def check(self, operation, estimate):
        required = self.margin + 1.5 * estimate
        if self.signal_received is not None or self.remaining() < required:
            self.stop = dict(reason="signal" if self.signal_received is not None
                             else "insufficient_remaining_budget", operation=operation,
                             remaining_seconds=self.remaining(), estimate_seconds=estimate,
                             required_seconds=required, signal_received=self.signal_received)
            raise BudgetStop()

    def snapshot(self):
        return dict(remaining_seconds=self.remaining(), signal_received=self.signal_received,
                    eigensolves=self.eigensolves, recent_eigensolve_seconds=list(self.eigensolve_seconds),
                    recent_evaluation_seconds={str(k): list(v) for k, v in self.evaluation_seconds.items()},
                    stop=self.stop)


@contextmanager
def reduced_solver(problem, arrangement, clock, key):
    """Route ``solve``'s evaluations through the symmetry-reduced quadrature."""
    from tdgl.bdg import gpu as gpu_backend
    from tdgl.bdg import self_consistency
    from tdgl.vortexlattice.quadrature import reduced_evaluate

    operations = R.generators(problem, arrangement)
    original_dense = self_consistency.dense_correlations
    original_gpu = gpu_backend.gpu_evaluate
    records = dict(evaluations=0, eigensolves=0, full_set_eigensolves=0, max_symmetry_residual=0.0,
                   symmetry_trace=[])

    def timed(original):
        def call(*args, **kwargs):
            clock.check("eigensolve", max(clock.eigensolve_seconds, default=0.0))
            started = time.monotonic()
            value = original(*args, **kwargs)
            clock.eigensolve_seconds.append(time.monotonic() - started)
            clock.eigensolves += 1
            return value
        return call

    def evaluate(target_problem, gap, *, config=None, chemical_potential=None):
        require(target_problem is problem, "Evaluation of a different problem")
        history = clock.evaluation_seconds.setdefault(key, deque(maxlen=3))
        clock.check("evaluation", max(history, default=0.0))
        started = time.monotonic()
        result = reduced_evaluate(problem, gap, operations, config=config,
                                  tolerance=SYMMETRY_TOLERANCE, chemical_potential=chemical_potential)
        history.append(time.monotonic() - started)
        if config.correlation_method == "dense_gpu":
            require(result["correlation_diagnostics"] and all(
                d.get("backend") == "cupy_cuda" and d.get("complete_spectrum") is True
                for d in result["correlation_diagnostics"]), "Evaluation did not use the CUDA dense backend")
        reduction = result["twist_reduction"]
        records["evaluations"] += 1
        records["eigensolves"] += reduction["eigensolves"]
        records["full_set_eigensolves"] += reduction["full_set_eigensolves"]
        largest = max(r["relative_residual"] for r in reduction["symmetry"])
        records["max_symmetry_residual"] = max(records["max_symmetry_residual"], largest)
        records["symmetry_trace"].append(float(largest))
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(self_consistency, "dense_correlations", timed(original_dense)))
        stack.enter_context(patch.object(gpu_backend, "gpu_evaluate", timed(original_gpu)))
        stack.enter_context(patch.object(self_consistency, "evaluate", evaluate))
        yield records


@contextmanager
def atomic_checkpoints():
    """Every checkpoint is written beside its target and renamed into place."""
    from tdgl.bdg import BdGState

    original = BdGState.save

    def save(state, path, *, problem=None, overwrite=False):
        path = Path(path)
        temporary = path.with_name(path.name + ".partial")
        temporary.unlink(missing_ok=True)
        original(state, temporary, problem=problem, overwrite=False)
        os.replace(temporary, path)

    with patch.object(BdGState, "save", save):
        yield


def plan_stages(ladder, plain, mixing="anderson"):
    require(mixing in ("anderson", "plain"), "Unknown ladder mixing " + str(mixing))
    if mixing == "plain":
        # Plain mixing on every grid; the last plain stage is the confirmation.
        require(plain, "A plain-mixing ladder ends in plain confirmation")
        return [("plain", g) for g in ladder]
    stages = [("anderson", g) for g in ladder]
    if plain:
        stages.append(("plain", ladder[-1]))
    return stages


def stage_name(index, kind, grid):
    return f"stage{index}_{kind}{grid}"


def starting_point(problem, start, stages):
    """(index of the first stage to run, initial gap, restart path or None)."""
    from tdgl.bdg import BdGState

    if start["kind"] == "seed":
        return 0, start["gap"], None
    from .common import load_state

    state = load_state(start["path"], problem)
    position = (start["stage_kind"], start["grid"])
    settings = gap_config(problem, start["grid"], plain=start["stage_kind"] == "plain",
                          method=start.get("method", "dense")).identity()
    from tdgl.bdg.results import fingerprint

    require(fingerprint(state.settings) == fingerprint(settings), "Checkpoint settings differ")
    if start.get("switch_to_plain"):
        # Declared at binding: an unfinished Anderson stage is continued by plain
        # mixing on the same grid, with a fresh history, from its last evaluated
        # gap (the iterate whose output is recorded, not an extrapolated proposal).
        require(start["stage_kind"] == "anderson" and not state.converged,
                "Only an unfinished Anderson stage switches to plain mixing")
        require(("plain", start["grid"]) in stages, "No plain stage on this grid")
        return stages.index(("plain", start["grid"])), np.asarray(state.gap), None
    if position in stages:
        index = stages.index(position)
    else:
        # A plain-confirmed endpoint of a shorter ladder seeds the next grid.
        later = [k for k, (_, grid) in enumerate(stages) if grid > start["grid"]]
        require(start["stage_kind"] == "plain" and later, "Checkpoint stage is not on this ladder")
        index = later[0] - 1
    if position not in stages:
        require(state.converged, "Only a stationary endpoint seeds a finer grid")
    if state.converged:
        require(index + 1 < len(stages), "Checkpoint already completed this ladder")
        return index + 1, np.asarray(state.gap), None
    if start.get("warm_start"):
        # Declared at binding: the stage restarts with a fresh history from the
        # pending iterate, e.g. when the backend changes and an exact
        # continuation is not possible.
        return index, np.asarray(state.mixer["next_gap"]), None
    return index, None, start["path"]


def run_stage(folder, problem, arrangement, kind, grid, clock, *, initial=None, restart=None,
              method="dense", max_iterations=None):
    from tdgl.bdg import BdGState, solve
    from tdgl.bdg.results import fingerprint

    folder.mkdir()
    checkpoint = folder / "checkpoint.h5"
    config = gap_config(problem, grid, plain=kind == "plain", method=method,
                        max_iterations=max_iterations)
    record = dict(schema=STAGES_SCHEMA, kind=kind, grid=grid, method=method, status="starting",
                  settings_hash=fingerprint(config.identity()),
                  initial_gap_hash=None if initial is None else fingerprint(initial),
                  restart_sha256=None if restart is None else digest(restart),
                  max_iterations=max_iterations, started_unix=time.time(), scientific_acceptance=False)
    if restart is not None:
        state = BdGState.load(restart, problem=problem)
        require(not state.converged and fingerprint(state.settings) == record["settings_hash"],
                "Exact restart must be an unfinished state of this stage")
        record["resumed_iteration"] = state.iteration
    write_json(folder / "stage.json", record)
    started = time.monotonic()
    key = f"{kind}{grid}"
    try:
        with reduced_solver(problem, arrangement, clock, key) as reduction, atomic_checkpoints():
            record["reduction"] = reduction
            if restart is None:
                state = solve(problem, initial=initial, config=config, checkpoint=checkpoint)
            else:
                state = solve(problem, restart=restart, config=config, checkpoint=checkpoint)
        record["status"] = "stationary" if state.converged else "iteration_budget"
    except BudgetStop:
        record["status"] = "wall_budget"
        state = BdGState.load(checkpoint, problem=problem) if checkpoint.exists() else None
    except Exception as error:
        record.update(status="error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record.update(elapsed_seconds=time.monotonic() - started, clock=clock.snapshot())
        if checkpoint.exists():
            saved = BdGState.load(checkpoint, problem=problem)
            last = saved.history[-1]
            record.update(checkpoint_sha256=digest(checkpoint), iteration=saved.iteration,
                          converged=bool(saved.converged), evaluated_gap_hash=fingerprint(saved.gap),
                          last=dict((k, last.get(k)) for k in (
                              "gap_residual", "gap_threshold", "scaled_gap_residual", "density_change",
                              "energy_change_per_site", "grand_potential", "accelerated_step",
                              "eigenpair_residual", "correlation_error_bound")))
            if saved.converged:
                record["symmetry"] = [dict(operation=r["operation"], relative_residual=r["relative_residual"])
                                      for r in R.symmetry_records(problem, saved.gap, arrangement)]
        write_json(folder / "stage.json", record)
    return record, state


def solve_row(folder, problem, start, arrangement, ladder, plain, clock, *, method="dense",
              max_iterations=None, mixing="anderson"):
    """Run the remaining stages of one row; returns the row report."""
    stages = plan_stages(ladder, plain, mixing)
    index, gap, restart = starting_point(problem, start, stages)
    report = dict(schema=STAGES_SCHEMA, ladder=list(ladder), plain_confirmation=plain, mixing=mixing,
                  first_stage=index, stages=[], status="starting", scientific_acceptance=False)
    write_json(folder / "row.json", report)
    try:
        for position in range(index, len(stages)):
            kind, grid = stages[position]
            record, state = run_stage(folder / stage_name(position, kind, grid), problem, arrangement,
                                      kind, grid, clock, initial=gap, restart=restart, method=method,
                                      max_iterations=max_iterations)
            report["stages"].append(dict(name=stage_name(position, kind, grid), **{
                k: record.get(k) for k in ("kind", "grid", "status", "iteration", "checkpoint_sha256")}))
            report["status"] = record["status"]
            write_json(folder / "row.json", report)
            if record["status"] != "stationary":
                return report
            gap, restart = np.asarray(state.gap), None
        report["status"] = "plain_confirmed" if plain else "stationary"
        return report
    finally:
        write_json(folder / "row.json", report)


# --- allocation and entry points used by the Hoffman launcher -----------------

def allocation(protocol, task):
    from threadpoolctl import threadpool_info
    from tdgl.bdg.results import _runtime_identity

    r = protocol["resources"]
    require(sys.platform == "linux"
            and re.fullmatch("[1-9][0-9]*", os.environ.get("SLURM_ARRAY_JOB_ID", ""))
            and os.environ.get("SLURM_ARRAY_TASK_ID") == str(task)
            and os.environ.get("SLURM_NTASKS") == "1"
            and os.environ.get("SLURM_CPUS_PER_TASK") == str(r["cpus"])
            and os.environ.get("SLURM_JOB_ACCOUNT") == protocol["account"],
            "Requires the assigned Hoffman Slurm task")
    require(all(os.environ.get(k) == str(r["cpus"]) for k in THREAD_KEYS),
            "Thread environment differs from the reservation")
    pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
    require(pools and all(p["num_threads"] == r["cpus"] for p in pools),
            "BLAS pools differ from the requested threads")
    return dict(array_job_id=os.environ["SLURM_ARRAY_JOB_ID"], task=task,
                job_id=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename, blas=pools,
                runtime_identity=_runtime_identity())


def instance_rows(root):
    protocol = read_json(Path(root) / "protocol.json")
    require(protocol["kind"] == "gap", "Not a gap-solve instance")
    return protocol, list(protocol["rows"])


def preflight(root, pin):
    """Input-only proof: every byte, identity, symmetry and orbit count; no eigensolve."""
    from tdgl.vortexlattice.quadrature import twist_orbits
    from .common import twists

    engine_identity()
    protocol, rows = instance_rows(root)
    out = {}
    for row in rows:
        problem, start, record = R.load_input(root, row)
        if start["kind"] == "seed":
            symmetry = R.symmetry_records(problem, start["gap"], record["arrangement"])
        else:
            from .common import load_state

            state = load_state(start["path"], problem)
            symmetry = R.symmetry_records(problem, state.gap, record["arrangement"])
        operations = R.generators(problem, record["arrangement"])
        out[row] = dict(start=start["kind"], problem_hash=record["problem_hash"],
                        symmetry=[s["relative_residual"] for s in symmetry],
                        eigensolves_per_evaluation={
                            str(g): len(twist_orbits(twists("ordinary", g), None, operations).representatives)
                            for g in protocol["ladder"]})
    return dict(passed=True, input_only=True, pin=pin, engine=ENGINE, rows=out,
                production_eigensolves=0)


def run(root, pin, task, budget):
    root = Path(root)
    engine_identity()
    protocol, rows = instance_rows(root)
    require(0 < budget <= protocol["resources"]["budget_seconds"], "Unexpected worker budget")
    clock = Clock(budget)
    runtime = allocation(protocol, task)
    row = rows[task]
    problem, start, record = R.load_input(root, row)
    folder = root / "results" / row
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "allocation.json", dict(runtime, pin=pin, row=row,
               input_provenance_sha256=digest(root / "inputs" / row / "provenance.json")))
    handlers = {s: signal.signal(s, clock.on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        report = solve_row(folder, problem, start, record["arrangement"], tuple(protocol["ladder"]),
                           protocol["plain_confirmation"], clock, method=protocol["method"],
                           max_iterations=protocol.get("max_iterations"),
                           mixing=protocol.get("mixing", "anderson"))
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    return dict(row=row, status=report["status"], stages=report["stages"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("preflight", "run"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--task", type=int)
    parser.add_argument("--budget", type=int)
    args = parser.parse_args()
    if args.action == "preflight":
        result = preflight(args.root, args.pin)
    else:
        require(args.task is not None and args.budget is not None, "run needs --task and --budget")
        result = run(args.root, args.pin, args.task, args.budget)
    print(json.dumps(result, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
