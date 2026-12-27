"""Sector stability spectra of audited v2 endpoints (gate G3, sector-split rule D3).

One spectrum row is one saved endpoint and one character (even or odd) under
each of its two reduction symmetries: the half-cell translation T and the core
inversion I. The leading eigenvalues of the linearised unmixed gap map are found
by restartable Lanczos (Arnoldi for signed or kernel interactions) at the grid
the endpoint is stationary on, on the reduced twist set. The saved gap is never
relaxed or rewritten.

Verdicts per row, with MARGIN = 10 x the Ritz tolerance (the "10 floor" of D3):
``unstable`` above 1 + MARGIN, ``stable`` below 1 - MARGIN, ``marginal``
between, ``undecided`` if the row stopped unresolved without a value above one.
Gate G3 (D3): T-even rows must be stable; T-odd (sliding) rows are recorded and
an unstable one labels the state "square, sliding-unstable".
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from .common import ENGINE, SYMMETRY_TOLERANCE, digest, gap_config, read_json, require, write_json
from . import rows as R

STEP = 2e-4
COUNT = 4
RITZ_TOLERANCE = 5e-6
MARGIN = 10 * RITZ_TOLERANCE
MAX_VECTORS = 60
CHARACTERS = dict(even=1, odd=-1)


def row_name(row, t, i):
    return f"{row}_T{t}_I{i}"


def parse(name):
    row, t, i = name.rsplit("_", 2)
    require(t[0] == "T" and i[0] == "I" and t[1:] in CHARACTERS and i[1:] in CHARACTERS,
            "Invalid spectrum row " + name)
    return row, t[1:], i[1:]


def load_endpoint(root, row):
    """(problem, gap, provenance, grid) of an audited stationary checkpoint."""
    from .common import load_state

    problem, start, record = R.load_input(root, row)
    require(start["kind"] == "checkpoint" and start.get("audited") is True,
            "Stability inputs must be audited checkpoints")
    state = load_state(start["path"], problem)
    require(state.converged and state.iteration == start["iteration"], "Endpoint is not stationary")
    expected = gap_config(problem, start["grid"], plain=start["stage_kind"] == "plain",
                          method=start.get("method", "dense")).identity()
    from tdgl.bdg.results import fingerprint

    require(fingerprint(state.settings) == fingerprint(expected), "Endpoint settings differ")
    gap = np.asarray(state.gap)
    require(fingerprint(gap) == start["gap_hash"], "Endpoint gap differs")
    return problem, gap, record, start["grid"]


def sector(problem, gap, arrangement, t, i):
    records = R.symmetry_records(problem, gap, arrangement, SYMMETRY_TOLERANCE)
    translation, inversion = R.generators(problem, arrangement)
    return [(translation, CHARACTERS[t]), (inversion, CHARACTERS[i])], records


def run_spectrum(problem, gap, sector_ops, config, folder, prior, should_stop, binding, *,
                 count=COUNT, step=STEP, tolerance=RITZ_TOLERANCE, max_vectors=MAX_VECTORS):
    """Restartable spectrum; every Krylov vector is saved before the next is formed."""
    from tdgl import bdg
    from tdgl.vortexlattice.convergence import contraction_spectrum

    folder = Path(folder)
    stats = dict(single_twist_evaluations=0, max_eigenpair_residual=0.0, backend=None)

    def twist_evaluator(value, twist):
        single = replace(config, twists=(tuple(twist),), twist_weights=(1.0,))
        out = bdg.evaluate(problem, value, config=single)
        stats["single_twist_evaluations"] += 1
        stats["max_eigenpair_residual"] = max(stats["max_eigenpair_residual"],
                                              float(out["eigenpair_residual"]))
        if config.correlation_method == "dense_gpu":
            d = out["correlation_diagnostics"][0]
            require(d.get("method") == "dense_gpu" and d.get("backend") == "cupy_cuda"
                    and d.get("matrix_dtype") == "complex128" and d.get("complete_spectrum") is True,
                    "Evaluation did not use the CUDA dense backend")
            stats["backend"] = d.get("runtime_identity")
        require(stats["max_eigenpair_residual"] <= 1e-8, "Eigenpair residual too large")
        return out["gap_update"]

    resume = None
    if prior is not None:
        with np.load(Path(prior) / "krylov.npz", allow_pickle=False) as data:
            require(json.loads(str(data["binding"])) == binding,
                    "Restart vectors belong to a different row, input or settings")
            resume = tuple(list(data[k]) for k in data["keys"])
    started = time.time()

    def checkpoint(*state):
        temporary = folder / "krylov.tmp.npz"
        keys = [f"part{k}" for k in range(len(state))]
        np.savez(temporary, keys=np.asarray(keys), binding=json.dumps(binding, sort_keys=True),
                 **{k: np.asarray(v) for k, v in zip(keys, state)})
        os.replace(temporary, folder / "krylov.npz")
        print(f"vector {len(state[1])} saved at {time.time() - started:.0f} s", flush=True)

    spectrum = contraction_spectrum(
        problem, gap, config=config, count=count, step=step, tolerance=tolerance,
        max_steps=max_vectors, sector=sector_ops, reduce_twists=True,
        twist_evaluator=twist_evaluator, checkpoint=checkpoint, resume=resume,
        should_stop=should_stop)
    np.save(folder / "modes.npy", spectrum.pop("modes"))
    spectrum.update(stats, wall_seconds=time.time() - started, modes_sha256=digest(folder / "modes.npy"))
    return spectrum


def classify(eigenvalue, resolved=True):
    if eigenvalue > 1 + MARGIN:
        return "unstable"
    if not resolved:
        return "undecided"
    if eigenvalue < 1 - MARGIN:
        return "stable"
    return "marginal"


def leading(spectrum):
    """Leading physical eigenvalue (largest real part), excluding the exact global phase."""
    if spectrum.get("krylov_method") == "arnoldi":
        return spectrum["largest_nontrivial_real_part"]
    value = spectrum["largest_nontrivial_eigenvalue"]
    return None if value != value else float(value)


def progress(spectrum):
    """(resolved, Krylov vectors) for either Krylov method."""
    if spectrum.get("krylov_method") == "arnoldi":
        return bool(spectrum["arnoldi_converged"]), int(spectrum["arnoldi_vectors"])
    return bool(spectrum["lanczos_converged"]), int(spectrum["lanczos_vectors"])


def binding_for(name, pin, gap, grid, method):
    from tdgl.bdg.results import fingerprint

    return dict(row=name, pin=pin, gap=fingerprint(gap), grid=grid, step=STEP, count=COUNT,
                ritz_tolerance=RITZ_TOLERANCE, max_vectors=MAX_VECTORS, method=method, engine=ENGINE)


def compute(root, name, folder, prior, pin, should_stop, method="dense"):
    row, t, i = parse(name)
    problem, gap, record, grid = load_endpoint(root, row)
    sector_ops, residuals = sector(problem, gap, record["arrangement"], t, i)
    config = gap_config(problem, grid, method=method)
    binding = binding_for(name, pin, gap, grid, method)
    write_json(Path(folder) / "binding.json", binding)
    spectrum = run_spectrum(problem, gap, sector_ops, config, folder, prior, should_stop, binding)
    resolved, vectors = progress(spectrum)
    terminal = resolved or vectors >= MAX_VECTORS
    report = dict(binding=binding, input=dict(row=row, grid=grid, arrangement=record["arrangement"]),
                  symmetry_residuals=[r["relative_residual"] for r in residuals], spectrum=spectrum)
    write_json(Path(folder) / ("result.json" if terminal else "partial.json"), report)
    return report


# --- Hoffman GPU entry points (launcher kind "stability"; added 9 December 2026) ---
# One array task is one spectrum row; ``protocol["rows"]`` lists spectrum rows
# and their endpoints are bound under ``inputs/<row>`` exactly as on Delta. The
# numerical path is ``compute`` above, unchanged. Each task runs once, from the
# fixed start vector; a row that runs out of budget leaves partial.json and
# krylov.npz for a later instance to resume.

STOP_RESERVE_SECONDS = 900.0  # one Krylov vector on an A100 is about 380 s


def instance_rows(root):
    protocol = read_json(Path(root) / "protocol.json")
    # Hoffman instances are built and launched with dense_gpu only (prepare.py,
    # launch.py); "dense" is accepted here for the CPU fixture test.
    require(protocol["kind"] == "stability" and protocol.get("method") in ("dense_gpu", "dense"),
            "Not a stability instance")
    for name in protocol["rows"]:
        parse(name)
    return protocol, list(protocol["rows"])


def preflight(root, pin):
    """Input-only proof per spectrum row: endpoint, sector symmetries and twist orbits; no eigensolve."""
    from tdgl.vortexlattice.quadrature import twist_orbits
    from .common import twists
    from .common import engine_identity

    engine_identity()
    protocol, names = instance_rows(root)
    out = {}
    for name in names:
        row, t, i = parse(name)
        problem, gap, record, grid = load_endpoint(root, row)
        ops, residuals = sector(problem, gap, record["arrangement"], t, i)
        require(max(r["relative_residual"] for r in residuals) <= SYMMETRY_TOLERANCE,
                "Endpoint breaks a sector symmetry: " + name)
        orbits = twist_orbits(twists("ordinary", grid), None, [o for o, _ in ops])
        out[name] = dict(grid=grid, symmetry=[r["relative_residual"] for r in residuals],
                         twists=grid * grid, twists_per_evaluation=len(orbits.representatives),
                         eigensolves_per_vector=2 * len(orbits.representatives))
    return dict(passed=True, input_only=True, pin=pin, engine=ENGINE, rows=out, production_eigensolves=0)


def run(root, pin, task, budget):
    import signal

    from .common import engine_identity
    from .gap import allocation

    root = Path(root)
    engine_identity()
    protocol, names = instance_rows(root)
    require(0 < budget <= protocol["resources"]["budget_seconds"], "Unexpected worker budget")
    require(0 <= task < len(names), "Task outside the instance rows")
    deadline = time.monotonic() + budget - STOP_RESERVE_SECONDS
    runtime = allocation(protocol, task)
    name = names[task]
    folder = root / "results" / name / f"hoffman_{runtime['array_job_id']}_{task}"
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "allocation.json", dict(runtime, pin=pin, row=name))
    requested = dict(signal=None)
    handlers = {s: signal.signal(s, lambda signum, frame: requested.update(signal=int(signum)))
                for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        report = compute(root, name, folder, None, pin,
                         lambda: time.monotonic() > deadline or requested["signal"] is not None,
                         method=protocol["method"])
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    resolved, vectors = progress(report["spectrum"])
    return dict(row=name, terminal=(folder / "result.json").exists(), resolved=resolved, vectors=vectors,
                leading=leading(report["spectrum"]), signal=requested["signal"])


def main():
    import argparse

    parser = argparse.ArgumentParser(description="v2 sector stability spectra on a Hoffman GPU")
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


def summarize(reports):
    """Per spectrum row verdicts and the per-state G3 record under D3."""
    rows, states = {}, {}
    for name, report in reports.items():
        row, t, i = parse(name)
        spectrum = report["spectrum"]
        resolved, _ = progress(spectrum)
        value = leading(spectrum)
        rows[name] = dict(row=row, T=t, I=i, leading_physical_eigenvalue=value,
                          classification=classify(value, resolved), resolved=resolved,
                          distance_per_unit_residual=(1 / (1 - value) if value is not None and value < 1 else None))
    for row in sorted({v["row"] for v in rows.values()}):
        mine = {n: v for n, v in rows.items() if v["row"] == row}
        even = [v["classification"] for v in mine.values() if v["T"] == "even"]
        odd = [v["classification"] for v in mine.values() if v["T"] == "odd"]
        states[row] = dict(
            t_even_rows=len(even), t_odd_rows=len(odd),
            t_even_gate=("pass" if even and all(c == "stable" for c in even) and len(even) == 2
                         else "fail" if any(c in ("unstable", "marginal") for c in even)
                         else "not_checked" if not even else "unknown"),
            sliding_unstable=any(c == "unstable" for c in odd),
            label=("square, sliding-unstable" if any(c == "unstable" for c in odd) else None))
    return dict(rows=rows, states=states, margin=MARGIN, scientific_acceptance=False)


if __name__ == "__main__":
    main()
