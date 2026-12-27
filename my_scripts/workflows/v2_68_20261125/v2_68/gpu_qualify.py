"""Hoffman GPU qualification (wave 0, P3): CPU/GPU parity and 68x68 timing, no pytest.

The Hoffman GPU environment (CuPy 13.6.0, Python 3.12) has no pytest, so the
71-case suite that passed on Delta (job 3675576) cannot run there. This task
checks the same thing directly, with the same tolerance (rtol = atol = 2e-10,
eigenpair residual < 2e-10), using ``tdgl.bdg.evaluate`` with the dense CPU
backend against ``dense_gpu`` on:

- four 12x12 vortex fixtures at flux +1 covering every pairing used in v2:
  on-site s, NN+diagonal d+id', NN triplet p+ip, and NN d on the t' = -0.7 band;
- the production-size 68x68 seeds shipped with the instance (one twist each),
  which also gives the production timing.

Timing: one warm-up, then two timed GPU evaluations per 68x68 row, plus one
bare ``cupy.linalg.eigh`` of the same Nambu matrix. The platform plan's rule:
at <= 30 s per eigensolve the GPU becomes a second stability lane; otherwise
it takes one gap-solve row. This task decides nothing; it records.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from .common import ENGINE, engine_identity, read_json, require, solver_config, write_json
from . import rows as R

KEYS = ("gap_update", "density", "energy", "grand_potential", "bond_currents")
TOLERANCE = 2e-10
FIXTURE_TWIST = (0.3, 0.7)
PRODUCTION_TWIST = (0.1, 0.2)
LANE_THRESHOLD_SECONDS = 30.0


def fixtures():
    """Four 12x12 flux-one vortex problems covering every v2 pairing type."""
    from tdgl import bdg
    from tdgl.vortexlattice.geometry import arrangement_coefficients

    def cell(model, sector="singlet", **couplings):
        geometry = bdg.square_lattice(12, 12, boundary="periodic")
        return bdg.BdGProblem(geometry, model, bdg.PairingInteraction(geometry, pairing_sector=sector, **couplings),
                              temperature=0.01, magnetic=bdg.MagneticField(1))

    cases = {
        "s_onsite": (cell(bdg.SquareModel(1.0, -1.5), onsite=2.0), dict(s=0.3)),
        "did_nn_diag": (cell(bdg.SquareModel(1.0, -1.5), nearest=1.7, diagonal=1.6), dict(d1=0.05, d2=0.15j)),
        "pip_triplet": (cell(bdg.SquareModel(1.0, -1.5), sector="triplet_dz", nearest=1.6), dict(px=0.1, py=0.1j)),
        "d_tprime": (cell(bdg.SquareModel(1.0, -1.7, diagonal_hopping=-0.7), nearest=0.92), dict(d1=0.08)),
    }
    out = {}
    for name, (problem, amplitudes) in cases.items():
        gap = bdg.periodic_vortex_state(problem, coefficients=arrangement_coefficients(problem, "square"),
                                        **amplitudes).gap
        out[name] = (problem, np.asarray(gap))
    return out


def parity(problem, gap, twist):
    from tdgl import bdg

    config = bdg.SelfConsistencyConfig(twists=(tuple(twist),), solver=solver_config(problem))
    started = time.monotonic()
    cpu = bdg.evaluate(problem, gap, config=config)
    cpu_seconds = time.monotonic() - started
    started = time.monotonic()
    gpu = bdg.evaluate(problem, gap, config=replace(config, correlation_method="dense_gpu"))
    gpu_seconds = time.monotonic() - started
    record = dict(cpu_seconds=cpu_seconds, gpu_seconds=gpu_seconds,
                  gpu_eigenpair_residual=float(gpu["eigenpair_residual"]),
                  diagnostics=gpu["correlation_diagnostics"][0])
    worst = {}
    for key in KEYS:
        a, b = np.asarray(gpu[key]), np.asarray(cpu[key])
        excess = np.abs(a - b) - (TOLERANCE + TOLERANCE * np.abs(b))
        worst[key] = dict(max_abs_difference=float(np.max(np.abs(a - b))), within=bool(np.all(excess <= 0)))
    record["comparison"] = worst
    record["passed"] = bool(all(v["within"] for v in worst.values())
                            and record["gpu_eigenpair_residual"] < TOLERANCE
                            and record["diagnostics"].get("backend") == "cupy_cuda"
                            and record["diagnostics"].get("complete_spectrum") is True)
    return record


def production_timing(problem, gap, twist):
    """Two timed GPU gap evaluations after a warm-up, and one bare eigh."""
    import cupy as cp
    from tdgl import bdg
    from tdgl.bdg.hamiltonian import hamiltonian
    from tdgl.bdg.self_consistency import _at_mu

    config = bdg.SelfConsistencyConfig(twists=(tuple(twist),), correlation_method="dense_gpu",
                                       solver=solver_config(problem))
    bdg.evaluate(problem, gap, config=config)
    evaluations = []
    for _ in range(2):
        started = time.monotonic()
        bdg.evaluate(problem, gap, config=config)
        evaluations.append(time.monotonic() - started)
    matrix = hamiltonian(_at_mu(problem, problem.model.chemical_potential), gap, twist=twist)
    dense = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    device = cp.asarray(dense)
    cp.cuda.Device().synchronize()
    started = time.monotonic()
    values, _ = cp.linalg.eigh(device)
    cp.cuda.Device().synchronize()
    eigh_seconds = time.monotonic() - started
    del device, values
    cp.get_default_memory_pool().free_all_blocks()
    return dict(gpu_evaluation_seconds=evaluations, bare_eigh_seconds=eigh_seconds, nambu_dimension=dense.shape[0])


def command_output(argv):
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        return dict(returncode=out.returncode, stdout=out.stdout[-20000:], stderr=out.stderr[-4000:])
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(error=repr(error))


def qualify(root, folder, *, production=True):
    from tdgl.bdg.gpu import gpu_runtime_identity

    engine_identity()
    folder = Path(folder)
    report = dict(schema="v2_68.gpu_qualification.v1", engine=ENGINE, python=platform.python_version(),
                  cuda_path=os.environ.get("CUDA_PATH"), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  nvidia_smi=command_output(["nvidia-smi"]), runtime=gpu_runtime_identity(),
                  fixtures={}, production={}, scientific_acceptance=False)
    write_json(folder / "qualification.json", report)
    for name, (problem, gap) in fixtures().items():
        report["fixtures"][name] = parity(problem, gap, FIXTURE_TWIST)
        write_json(folder / "qualification.json", report)
    if production:
        protocol = read_json(Path(root) / "protocol.json")
        for row in protocol["rows"]:
            problem, start, record = R.load_input(root, row)
            entry = parity(problem, start["gap"], PRODUCTION_TWIST)
            entry["timing"] = production_timing(problem, start["gap"], PRODUCTION_TWIST)
            report["production"][row] = entry
            write_json(folder / "qualification.json", report)
    passed = all(v["passed"] for v in report["fixtures"].values()) and all(
        v["passed"] for v in report["production"].values())
    seconds = [t for v in report["production"].values() for t in v["timing"]["gpu_evaluation_seconds"]]
    report["parity_passed"] = passed
    report["median_68_evaluation_seconds"] = float(np.median(seconds)) if seconds else None
    report["role_by_platform_rule"] = (
        None if not (passed and seconds) else
        "second stability lane" if np.median(seconds) <= LANE_THRESHOLD_SECONDS else "one gap-solve row")
    write_json(folder / "qualification.json", report)
    return report


def preflight(root, pin):
    engine_identity()
    protocol = read_json(Path(root) / "protocol.json")
    require(protocol["kind"] == "gpu_qualify", "Not a GPU qualification instance")
    rows = {}
    for row in protocol["rows"]:
        problem, start, record = R.load_input(root, row)
        require(start["kind"] == "seed", "Qualification uses shipped seeds")
        rows[row] = dict(problem_hash=record["problem_hash"], nambu_dimension=2 * problem.n_sites)
    return dict(passed=True, input_only=True, pin=pin, rows=rows, fixtures=sorted(fixtures()),
                production_eigensolves=0)


def run(root, pin, task, budget):
    from .gap import allocation

    root = Path(root)
    protocol = read_json(root / "protocol.json")
    require(protocol["kind"] == "gpu_qualify" and task == 0, "Not a GPU qualification task")
    runtime = allocation(protocol, task)
    folder = root / "results" / "gpu"
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "allocation.json", dict(runtime, pin=pin))
    report = qualify(root, folder)
    return dict(parity_passed=report["parity_passed"],
                median_68_evaluation_seconds=report["median_68_evaluation_seconds"],
                role_by_platform_rule=report["role_by_platform_rule"])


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
        result = run(args.root, args.pin, args.task, args.budget)
    print(json.dumps(result, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
