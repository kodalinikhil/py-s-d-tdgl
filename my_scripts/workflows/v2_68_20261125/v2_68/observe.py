"""Observation of an audited v2 endpoint: full maps, probe-site weights, reduced quadrature.

Grids: ordinary 24, ordinary 48 and shifted 48 (ordinary 24 is nested in
ordinary 48). Each grid is reduced by the half-cell translation and the core
inversion only, after both the gap and the problem pass their invariance
checks. A *sample* is one twist that represents at least one orbit of one grid;
the union over the three grids is computed once.

Per sample, from one dense eigensolve at the problem temperature (k_BT = 0.01):

- thermal-conductance map G_i(V) = sum_n |u_n(i)|^2 f(E_n - V)[1 - f(E_n - V)]/T
  and Lorentzian LDOS (linewidth 0.005) on every native site, 251 biases on
  [-0.25, 0.25] (the frozen probe);
- probe-site weights (Q8, adopted 25 November): |u_n(i)|^2 and |v_n(i)|^2 in
  float32 for |E_n| <= 0.45 at the symmetry-closed probe set (core, near-core,
  off-mirror triple, (100)/(010)/(110) lines through the core), with all 2N
  eigenvalues and a window check: the conductance at the probe sites recomputed
  from the float32 weights must match the full-map value to 1e-6.

The maps are not kept per sample. Each lane adds every orbit it represents,
carried to all orbit members, into partial maps per grid; the Mac sums the
lanes after checking that every orbit was counted exactly once.
"""
from __future__ import annotations

import argparse

import json
import os
from pathlib import Path
import resource
import signal
import time

import numpy as np

from .common import (BIASES, LINEWIDTH, OBSERVATION_GRIDS, SYMMETRY_TOLERANCE, WINDOW, digest,
                     engine_identity, read_json, require, solver_config, twists, write_json)
from . import rows as R

SCHEMA = "v2_68.observation.v1"
KEYS = ("ldos", "thermal_conductance")
WINDOW_CHECK = 1e-6


def probe_sites(problem, arrangement):
    """Probe sites around the first core and their closure under the reduction group."""
    from tdgl.vortexlattice.symmetry import symmetry_group

    n = problem.geometry.shape[0]
    (cx, cy), _ = R.cores(arrangement, n)
    points = [(cx, cy), (cx + 5, cy + 5), (cx + 5, cy + 2), (cx - 5, cy + 2), (cx + 2, cy + 5)]
    lines = [(x, cy) for x in range(n)] + [(cx, y) for y in range(n)] \
        + [(cx + k, cy + k) for k in range(n)]
    index = {tuple(int(round(c)) for c in p): k for k, p in enumerate(problem.geometry.positions)}
    base = []
    for x, y in points + lines:
        site = index[(x % n, y % n)]
        if site not in base:
            base.append(site)
    group = symmetry_group(R.generators(problem, arrangement))
    closed = set(base)
    for element in group:
        closed.update(int(element.site_map[s]) for s in base)
        inverse = np.argsort(element.site_map)
        closed.update(int(inverse[s]) for s in base)
    named = dict(core=index[(cx, cy)], near_core=index[(cx + 5, cy + 5)],
                 triple_p5p2=index[(cx + 5, cy + 2)], triple_m5p2=index[((cx - 5) % n, cy + 2)],
                 triple_p2p5=index[(cx + 2, cy + 5)])
    return np.asarray(sorted(closed)), np.asarray(base), named


def sample_plan(problem, arrangement):
    """Union of orbit representatives of the three grids, with each grid's orbits."""
    from tdgl.vortexlattice.quadrature import twist_orbits, _key

    operations = R.generators(problem, arrangement)
    samples, lookup, grids = [], {}, {}
    for kind, n in OBSERVATION_GRIDS:
        values = twists(kind, n)
        orbits = twist_orbits(values, None, operations)
        reps = []
        for twist in orbits.reduced_twists:
            key = _key(twist)
            if key not in lookup:
                lookup[key] = len(samples)
                samples.append(np.asarray(twist, float))
            reps.append(lookup[key])
        grids[f"{kind}{n}"] = dict(orbits=orbits, representatives=reps)
    return np.asarray(samples), grids


def eigensystem(problem, gap, mu, twist):
    from tdgl.bdg.hamiltonian import hamiltonian
    from tdgl.bdg.self_consistency import _at_mu
    from tdgl.bdg.solvers import diagonalize

    return diagonalize(hamiltonian(_at_mu(problem, mu), gap, twist=twist), solver_config(problem))


def observe_sample(problem, gap, mu, twist, probes):
    """Maps on all sites plus the probe-window record of one twist."""
    from scipy.special import expit
    from tdgl.bdg.solvers import electron_ldos

    started = time.perf_counter()
    eig = eigensystem(problem, gap, mu, twist)
    solved = time.perf_counter()
    n = problem.n_sites
    u2 = np.abs(eig.vectors[:n]) ** 2
    ldos = electron_ldos(eig, BIASES, LINEWIDTH)
    temperature = problem.temperature
    conductance = np.empty_like(ldos)
    for first in range(0, len(BIASES), 128):
        x = (eig.energies - BIASES[first:first + 128, None]) / temperature
        conductance[first:first + 128] = (expit(x) * expit(-x) / temperature) @ u2.T
    window = np.abs(eig.energies) <= WINDOW
    pu2 = u2[probes][:, window].T.astype(np.float32)
    pv2 = (np.abs(eig.vectors[n:][probes][:, window]) ** 2).T.astype(np.float32)
    x = (eig.energies[window] - BIASES[:, None]) / temperature
    recomputed = (expit(x) * expit(-x) / temperature) @ pu2.astype(np.float64)
    deviation = float(np.max(np.abs(recomputed - conductance[:, probes])))
    checks = dict(eigenpair_residual=float(eig.residual),
                  spectral_sum_rule_error=float(np.max(np.abs(u2.sum(axis=1) - 1))),
                  window_states=int(window.sum()), window_check_max_deviation=deviation,
                  eigensolve_seconds=solved - started, total_seconds=time.perf_counter() - started)
    require(checks["eigenpair_residual"] <= 1e-8 and checks["spectral_sum_rule_error"] <= 1e-10,
            "Eigensystem residual or spectral sum rule fails")
    require(deviation <= WINDOW_CHECK, f"Probe-window conductance differs by {deviation:.2e}")
    maps = dict(ldos=ldos, thermal_conductance=conductance)
    window_record = dict(eigenvalues=eig.energies, window_energies=eig.energies[window], u2=pu2, v2=pv2,
                         window_check=recomputed.astype(np.float32))
    return maps, window_record, checks


def lane_samples(count, lanes, lane, samples=None):
    """This lane's plan indices: every ``lanes``-th sample of the plan, or of an explicit list."""
    if samples is None:
        return [s for s in range(count) if s % lanes == lane]
    require(all(type(s) is int and 0 <= s < count for s in samples) and samples == sorted(set(samples)),
            "Explicit samples must be sorted, unique plan indices")
    return [s for k, s in enumerate(samples) if k % lanes == lane]


def save_npz(path, **arrays):
    """Exclusive, complete publication of one NPZ."""
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.unlink(missing_ok=True)
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    os.link(temporary, path)
    temporary.unlink()


def endpoint(root, row, timing_only=False):
    """(problem, gap, mu, provenance) of an audited endpoint, or a seed for timing only."""
    from .common import load_state

    problem, start, record = R.load_input(root, row)
    if start["kind"] == "seed":
        require(timing_only, "Observation requires an audited stationary endpoint")
        return problem, start["gap"], problem.model.chemical_potential, record
    require(start.get("audited") is True, "Observation inputs must be audited")
    state = load_state(start["path"], problem)
    require(state.converged, "Endpoint is not stationary")
    return problem, np.asarray(state.gap), state.chemical_potential, record


def run_lane(root, row, lane, lanes, folder, clock_remaining, *, timing_only=False, limit=None, samples=None):
    """Compute this lane's samples; write per-sample window files and lane partial maps.

    ``samples`` restricts the plan to an explicit list of indices (a completion
    run); the lane partial maps then count only the orbits those samples represent.
    """
    problem, gap, mu, record = endpoint(root, row, timing_only)
    arrangement = record["arrangement"]
    R.symmetry_records(problem, gap, arrangement, SYMMETRY_TOLERANCE)
    probes, base, named = probe_sites(problem, arrangement)
    plan, grids = sample_plan(problem, arrangement)
    full = lane_samples(len(plan), lanes, lane, samples)
    mine = full if limit is None else full[:limit]
    folder = Path(folder)
    (folder / "samples").mkdir(parents=True, exist_ok=False)
    partial = {g: {k: np.zeros((len(BIASES), problem.n_sites)) for k in KEYS} for g in grids}
    counted = {g: [] for g in grids}
    done, longest, measurements = [], 0.0, []
    for s in mine:
        if clock_remaining() < max(600.0, 2 * longest) + 300:
            break
        before = time.monotonic()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        maps, window, checks = observe_sample(problem, gap, mu, plan[s], probes)
        for name, grid in grids.items():
            for orbit, rep in enumerate(grid["representatives"]):
                if rep != s:
                    continue
                orbits = grid["orbits"]
                for index, element in orbits.members[orbit]:
                    operation = orbits.group[element]
                    for key in KEYS:
                        partial[name][key] += orbits.weights[index] * operation.transform_sites(maps[key])
                counted[name].append(orbit)
        save_npz(folder / "samples" / f"sample_{s:05d}.npz", twist=plan[s], probe_sites=probes, **window)
        after = resource.getrusage(resource.RUSAGE_SELF)
        longest = max(longest, time.monotonic() - before)
        measurements.append(dict(sample=s, wall_seconds=time.monotonic() - before,
                                 user_cpu_seconds=after.ru_utime - usage.ru_utime,
                                 peak_rss_bytes=int(after.ru_maxrss * (1 if os.uname().sysname == "Darwin" else 1024)),
                                 **checks))
        done.append(s)
    for name in grids:
        save_npz(folder / f"partial_{name}.npz", orbits=np.asarray(counted[name], int), **partial[name])
    report = dict(schema=SCHEMA, row=row, lane=lane, lanes=lanes, timing_only=timing_only,
                  samples_assigned=len(full), samples_attempted=len(mine), samples_done=done,
                  complete=done == full,
                  sample_count=len(plan), explicit_samples=samples is not None, probe_sites=len(probes), probe_base_sites=len(base),
                  named_probes=named, orbits_per_grid={g: len(v["representatives"]) for g, v in grids.items()},
                  measurements=measurements, scientific_acceptance=False,
                  files={p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*.npz"))})
    write_json(folder / "lane.json", report)
    return report


def combine(problem, arrangement, lane_folders):
    """Sum lane partial maps; every orbit of every grid exactly once."""
    _, grids = sample_plan(problem, arrangement)
    totals, coverage = {}, {}
    for name, grid in grids.items():
        seen = []
        total = {k: np.zeros((len(BIASES), problem.n_sites)) for k in KEYS}
        for folder in lane_folders:
            lane = read_json(Path(folder) / "lane.json")
            require(lane["complete"], "Incomplete lane " + str(folder))
            path = Path(folder) / f"partial_{name}.npz"
            require(digest(path) == lane["files"][f"partial_{name}.npz"], "Changed partial map")
            with np.load(path, allow_pickle=False) as data:
                seen.extend(data["orbits"].tolist())
                for k in KEYS:
                    total[k] += data[k]
        require(sorted(seen) == list(range(len(grid["representatives"]))),
                f"{name}: orbits missing or counted twice")
        totals[name], coverage[name] = total, len(seen)
    return totals, coverage


# --- allocation and entry points used by the Hoffman launcher -----------------

def preflight(root, pin):
    engine_identity()
    protocol = read_json(Path(root) / "protocol.json")
    require(protocol["kind"] in ("observe", "observe_timing"), "Not an observation instance")
    out = {}
    for row in protocol["rows"]:
        problem, gap, mu, record = endpoint(root, row, protocol["kind"] == "observe_timing")
        symmetry = R.symmetry_records(problem, gap, record["arrangement"])
        samples, grids = sample_plan(problem, record["arrangement"])
        probes, base, _ = probe_sites(problem, record["arrangement"])
        lane_samples(len(samples), protocol.get("lanes", 1), 0, protocol.get("samples"))
        out[row] = dict(samples=len(samples), explicit_samples=len(protocol.get("samples") or []), orbits={g: len(v["representatives"]) for g, v in grids.items()},
                        probe_sites=len(probes), probe_base_sites=len(base),
                        symmetry=[s["relative_residual"] for s in symmetry])
    return dict(passed=True, input_only=True, pin=pin, rows=out, production_eigensolves=0)


def run(root, pin, task, budget):
    from .gap import allocation

    started = time.monotonic()
    engine_identity()
    root = Path(root)
    protocol = read_json(root / "protocol.json")
    require(protocol["kind"] in ("observe", "observe_timing"), "Not an observation instance")
    require(0 < budget <= protocol["resources"]["budget_seconds"], "Unexpected worker budget")
    runtime = allocation(protocol, task)
    lanes = protocol["lanes"]
    row = protocol["rows"][task // lanes]
    lane = task % lanes
    folder = root / "results" / row / f"lane_{lane:03d}"
    folder.parent.mkdir(parents=True, exist_ok=True)
    stop = dict(signal=None)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: stop.update(signal=int(signum)))

    def remaining():
        return -1.0 if stop["signal"] else budget - (time.monotonic() - started)

    report = run_lane(root, row, lane, lanes, folder, remaining,
                      timing_only=protocol["kind"] == "observe_timing",
                      limit=protocol.get("samples_per_lane"), samples=protocol.get("samples"))
    write_json(folder / "allocation.json", dict(runtime, pin=pin, row=row, lane=lane))
    return dict(row=row, lane=lane, complete=report["complete"], done=len(report["samples_done"]))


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
