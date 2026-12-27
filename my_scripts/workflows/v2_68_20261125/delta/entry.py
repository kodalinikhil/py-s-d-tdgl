"""Delta allocation entry: CUDA gate, then one row of work; and the Mac-side check/collect.

worker <row> <attempt folder> <prior folder or -> <pin>
    Inside a ghx4 allocation only. Runs the 71-case CUDA parity suite from the
    shipped source with TDGL_REQUIRE_CUDA=1, then one row with the dense GPU
    backend. Stability instances: the spectrum of one sector; writes result.json
    when terminal (resolved or at the vector cap), partial.json otherwise;
    krylov.npz allows ``resume``. Gap instances: the row's twist ladder and plain
    confirmation (``v2_68.gap.solve_row``); row.json and one folder per stage,
    every iteration checkpointed; no resume (a new instance continues a row).
check <pin>
    Local: inputs, symmetries, reduced twist counts, and the full row path on a
    small CPU fixture (stability: an interruption and a restart; gap: a complete
    ladder and a clean stop on a signal).
collect <results folder> <pin>
    Local: stability, verdicts per row and the per-state G3 record (sector-split
    rule D3); gap, the status of each row (the gates are ``v2_gates.py --delta``).
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from shared import (ACCOUNT, CPUS, ENGINE, GATE_CASES, GATE_FILES, PARTITION, WORK_SECONDS, read,
                    require, science_path, sha, verify, write)

ROOT = Path(__file__).resolve().parent
science_path(ROOT)


def gate(attempt):
    source = ROOT / "source"
    xml = attempt / "cuda_gate.junit.xml"
    environment = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", TDGL_REQUIRE_CUDA="1")
    with (attempt / "cuda_gate.log").open("w") as log:
        code = subprocess.run([sys.executable, "-I", "-B", "-c",
                               "import sys; sys.path.insert(0, sys.argv.pop(1)); import pytest; "
                               "sys.exit(pytest.main(sys.argv[1:]))", str(source),
                               *(str(source / f) for f in GATE_FILES), "-q", "-p", "no:cacheprovider",
                               "-o", "addopts=", "--junitxml=" + str(xml)],
                              cwd=source, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
    suite = ET.parse(xml).getroot()
    cases = list(suite.iter("testcase"))
    bad = {tag: len(list(suite.iter(tag))) for tag in ("failure", "error", "skipped")}
    record = dict(returncode=code, cases=len(cases), **bad)
    write(attempt / "cuda_gate.json", record)
    require(code == 0 and len(cases) == GATE_CASES and not any(bad.values()), "CUDA gate failed")
    return record


def worker(name, attempt, prior, pin):
    from tdgl.bdg.results import code_identity
    from v2_68 import stability as S

    protocol = verify(ROOT, pin)
    require(name in protocol["rows"]
            and os.environ.get("SLURM_ARRAY_TASK_ID") == str(protocol["rows"].index(name))
            and os.environ.get("SLURM_JOB_ACCOUNT") == ACCOUNT
            and os.environ.get("SLURM_CPUS_PER_TASK") == str(CPUS)
            and os.environ.get("SLURM_JOB_PARTITION") == PARTITION, "Invalid allocation")
    require(code_identity() == ENGINE, "Shipped engine differs")
    if protocol["kind"] == "gap":
        return gap_worker(protocol, name, attempt, prior, pin)
    deadline = time.time() + WORK_SECONDS
    requested = dict(signal=None)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: requested.update(signal=int(signum)))
    gate(attempt)
    report = S.compute(ROOT, name, attempt, prior, pin,
                       lambda: time.time() > deadline or requested["signal"] is not None,
                       method="dense_gpu")
    write(attempt / "job.json", dict(job_id=os.environ["SLURM_ARRAY_JOB_ID"], row=name,
                                     terminal=(attempt / "result.json").exists()))
    return report


def gap_worker(protocol, name, attempt, prior, pin):
    """One gap row: the CUDA gate, then the row's ladder with the dense GPU backend."""
    from tdgl.bdg.results import _runtime_identity
    from v2_68 import gap as G
    from v2_68 import rows as R
    from v2_68.common import digest

    require(prior is None, "Gap rows have no in-instance resume")
    started = time.time()
    gate(attempt)
    clock = G.Clock(WORK_SECONDS - (time.time() - started))
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, clock.on_signal)
    problem, start, record = R.load_input(ROOT, name)
    write(attempt / "allocation.json", dict(
        array_job_id=os.environ["SLURM_ARRAY_JOB_ID"], task=protocol["rows"].index(name),
        job_id=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename, runtime_identity=_runtime_identity(),
        pin=pin, row=name, input_provenance_sha256=digest(ROOT / "inputs" / name / "provenance.json")))
    report = G.solve_row(attempt, problem, start, record["arrangement"], tuple(protocol["ladder"]),
                         protocol["plain_confirmation"], clock, method="dense_gpu",
                         max_iterations=protocol.get("max_iterations"), mixing=protocol.get("mixing", "anderson"))
    write(attempt / "job.json", dict(job_id=os.environ["SLURM_ARRAY_JOB_ID"], row=name, status=report["status"]))
    return report


def gap_plan(pin):
    from v2_68 import gap as G

    verify(ROOT, pin)
    return G.preflight(ROOT, pin)["rows"]


def gap_selftest():
    """The gap row path on an 8x8 square fixture with the CPU backend: a full ladder, then a signal stop."""
    import tempfile

    from tdgl import bdg
    from tdgl.vortexlattice.geometry import arrangement_coefficients
    from v2_68 import gap as G

    geometry = bdg.square_lattice(8, 8)
    problem = bdg.BdGProblem(geometry, bdg.SquareModel(1.0, -1.5),
                             bdg.PairingInteraction(geometry, onsite=3.2), temperature=0.05,
                             magnetic=bdg.MagneticField(1))
    seed = bdg.periodic_vortex_state(problem, s=0.5, coefficients=arrangement_coefficients(problem, "square"))
    start = dict(kind="seed", gap=seed.gap)
    with tempfile.TemporaryDirectory() as tmp:
        full, stopped = Path(tmp) / "full", Path(tmp) / "stopped"
        full.mkdir(), stopped.mkdir()
        done = G.solve_row(full, problem, start, "square", (2,), True, G.Clock(1e9), method="dense")
        clock = G.Clock(1e9)
        clock.signal_received = int(signal.SIGTERM)
        halted = G.solve_row(stopped, problem, start, "square", (2,), True, clock, method="dense")
    require(done["status"] == "plain_confirmed" and [s["status"] for s in done["stages"]] == ["stationary"] * 2,
            "Self-test ladder did not confirm")
    require(halted["status"] == "wall_budget", "Signal stop not honoured")
    return dict(full=[(s["name"], s["iteration"]) for s in done["stages"]], stopped=halted["status"])


def gap_collect(results, protocol, pin):
    status = {}
    for name in protocol["rows"]:
        records = sorted((results / name).glob("*/row.json"))
        if not records:
            status[name] = dict(status="missing")
            continue
        require(len(records) == 1, "Multiple attempts for " + name)
        report = read(records[0])
        status[name] = dict(attempt=records[0].parent.name, status=report["status"],
                            stages=[dict((k, s.get(k)) for k in ("name", "status", "iteration"))
                                    for s in report["stages"]])
    return dict(kind="gap", name=protocol["name"], pin=pin, status=status, scientific_acceptance=False,
                gates="python -B my_scripts/reports/v2_gates.py --delta <instance> <snapshot folder> <output>")


def plan(pin):
    from tdgl.vortexlattice.quadrature import twist_orbits
    from v2_68 import stability as S
    from v2_68.common import twists

    protocol = verify(ROOT, pin)
    rows = {}
    for name in protocol["rows"]:
        row, t, i = S.parse(name)
        problem, gap, record, grid = S.load_endpoint(ROOT, row)
        ops, residuals = S.sector(problem, gap, record["arrangement"], t, i)
        orbits = twist_orbits(twists("ordinary", grid), None, [o for o, _ in ops])
        rows[name] = dict(grid=grid, symmetry=[r["relative_residual"] for r in residuals],
                          twists=grid * grid, twists_per_evaluation=len(orbits.representatives),
                          eigensolves_per_vector=2 * len(orbits.representatives),
                          max_eigensolves=2 * len(orbits.representatives) * S.MAX_VECTORS)
    return rows


def selftest():
    """The full row path on an 8x8 fixture with the CPU backend: stop, resume, compare."""
    import tempfile

    import numpy as np
    from tdgl import bdg
    from tdgl.vortexlattice import magnetic_inversion, magnetic_translation
    from tdgl.vortexlattice.convergence import contraction_spectrum
    from tdgl.vortexlattice.geometry import arrangement_coefficients
    from v2_68 import stability as S

    geometry = bdg.square_lattice(8, 8)
    problem = bdg.BdGProblem(geometry, bdg.SquareModel(1.0, -1.5),
                             bdg.PairingInteraction(geometry, onsite=3.2), temperature=0.05,
                             magnetic=bdg.MagneticField(1))
    config = bdg.SelfConsistencyConfig(
        max_iterations=200, mixing=0.7, mixing_method="anderson", twists=np.asarray(bdg.twist_grid(4)),
        gap_atol=1e-12, gap_rtol=1e-11, density_tolerance=1e-10, energy_tolerance=1e-11)
    seed = bdg.periodic_vortex_state(problem, s=0.5, coefficients=arrangement_coefficients(problem, "square"))
    gap = bdg.solve(problem, seed, config=config).gap
    sector = [(magnetic_translation(problem, (1, 1)), 1), (magnetic_inversion(problem, (1, 1)), 1)]
    with tempfile.TemporaryDirectory() as tmp:
        first, second = Path(tmp) / "a", Path(tmp) / "b"
        first.mkdir(), second.mkdir()
        calls = [0]

        def stop():
            calls[0] += 1
            return calls[0] > 2

        binding = dict(row="selftest")
        partial = S.run_spectrum(problem, gap, sector, config, first, None, stop, binding,
                                 count=2, step=1e-3, tolerance=1e-6, max_vectors=40)
        require(partial["interrupted"], "Stop ignored")
        final = S.run_spectrum(problem, gap, sector, config, second, first, lambda: False, binding,
                               count=2, step=1e-3, tolerance=1e-6, max_vectors=40)
        full = contraction_spectrum(problem, gap, config=config, count=2, step=1e-3, tolerance=1e-6,
                                    sector=sector)
    require(final["lanczos_converged"] and final["twists_per_evaluation"] < 16,
            "Self-test spectrum did not converge on the reduced grid")
    require(np.allclose(final["eigenvalues"], full["eigenvalues"], atol=5e-6), "Reduced and full spectra differ")
    return dict(reduced=final["eigenvalues"], full_grid=full["eigenvalues"],
                twists_per_evaluation=final["twists_per_evaluation"])


def collect(results, pin):
    from v2_68 import stability as S

    protocol = verify(ROOT, pin)
    if protocol["kind"] == "gap":
        return gap_collect(results, protocol, pin)
    reports, status = {}, {}
    for name in protocol["rows"]:
        files = sorted((results / name).glob("*/result.json"))
        if not files:
            partial = sorted((results / name).glob("*/partial.json"))
            status[name] = "partial" if partial else "missing"
            continue
        require(len(files) == 1, "Multiple terminal results for " + name)
        report = read(files[0])
        folder = files[0].parent
        require(report["binding"] == read(folder / "binding.json") and report["binding"]["row"] == name
                and report["binding"]["pin"] == pin
                and sha(folder / "modes.npy") == report["spectrum"]["modes_sha256"],
                "Return identity differs for " + name)
        reports[name] = report
        status[name] = "terminal"
    summary = S.summarize(reports)
    summary.update(status=status, pin=pin, name=protocol["name"])
    return summary


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check" and read(ROOT / "protocol.json")["kind"] == "gap":
        pin = sys.argv[2]
        for name, record in gap_plan(pin).items():
            print(f"{name}: {record['start']}, eigensolves per evaluation {record['eigensolves_per_evaluation']}, "
                  f"symmetry {max(record['symmetry']):.1e}")
        print("self-test", json.dumps(gap_selftest()))
        print("All inputs and the gap row path verified")
    elif action == "check":
        pin = sys.argv[2]
        for name, record in plan(pin).items():
            print(f"{name}: grid {record['grid']}, {record['twists_per_evaluation']}/{record['twists']} "
                  f"twists, {record['eigensolves_per_vector']} eigensolves per vector")
        print("self-test", json.dumps(selftest()))
        print("All inputs and the reduced-spectrum path verified")
    elif action == "worker":
        name, path, prior, pin = sys.argv[2:]
        worker(name, Path(path), Path(prior) if prior != "-" else None, pin)
    elif action == "collect":
        target = Path(sys.argv[2])
        summary = collect(target, sys.argv[3])
        path = target / ("gap_summary.json" if summary.get("kind") == "gap" else "spectrum_summary.json")
        write(path, summary)
        print(path)
    else:
        raise ValueError(action)
