"""Wave 0 (local, bulk only): formal G1a qualification of the matched v2 parents, and the A4 U check.

qualify  For each matched parent (zero field, primitive cell, k_BT = 0.01, the solved grid-512 gap):
  1. k-grid convergence: fixed-point residual max|G(D) - D| / max|D| of the grid-512 solution
     evaluated at grids 1024 and 2048 and at half-step-shifted grids 512 and 1024. A residual r
     bounds the solution change by about r / (1 - lambda_max).
  2. Homogeneous stability: eigenvalues of the real-stacked gap-map Jacobian at the solution
     (central differences). The global-phase mode has lambda = 1 exactly; every other eigenvalue
     must have real part < 1 (no uniform direction lowers the grand potential).
  3. Conjugate control: the complex conjugate is a solution with the same grand potential
     (time reversal). For a TRSB parent it is the other domain/chirality.
  4. Finite complex perturbations: three random complex kicks of 15 % amplitude, each relaxed with
     150 plain pre-iterations and a Newton polish, must return to the parent or one of its
     symmetry partners (conjugate, global phase): same channel magnitudes and Omega to 1e-9.
  5. Competitors: the recorded competing-seed results at the matched coupling (bulk/compete_*).
ucheck   A4 on the t' = -0.7, mu = -1.70 band: add on-site repulsion U (onsite = -U) at the adopted
  NN coupling and solve the s+id, s, d and real s+d seeds; report branches, margins and d/s.

Output JSON refuses to overwrite. No vortex cell is solved; nothing remote.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tdgl.bdg import SelfConsistencyConfig, evaluate, twist_grid  # noqa: E402

from my_scripts.reports import bulk_gap_matching as bg  # noqa: E402

VERSION = "1.0.0"
BULK = ROOT / "output/production_plan_v2_20261119/bulk"
TPRIME = ROOT / "output/production_plan_v2_20261119/sid_tprime_bulk/match_rms_tp-0.7_mu-1.70_grid512.json"
PARENTS = ("A1_s", "A2_aniso", "A3_d", "A4_sid_tprime", "A5_did", "A6_pip", "B1_s_c2", "B2_sd_c2", "B3_did_c2")
GRID = 512
KICK = 0.15
PRE = 150


def shifted_config(grid):
    shift = np.pi / grid
    twists = tuple((a + shift, b + shift) for a, b in twist_grid(grid))
    return SelfConsistencyConfig(correlation_method="bulk_dense", twists=twists)


def gap_map(problem, gap, grid, shifted=False):
    cfg = shifted_config(grid) if shifted else bg.config(grid)
    return np.asarray(evaluate(problem, gap, config=cfg)["gap_update"])


def omega(problem, gap, grid=GRID):
    return float(evaluate(problem, gap, config=bg.config(grid))["grand_potential"])


def parent(name):
    """(problem, gap, label) of a matched parent, rebuilt from the saved matching records."""
    if name == "A4_sid_tprime":
        from my_scripts.reports import v2_sid_tprime_bulk as tb
        row = json.loads(TPRIME.read_text())["rows"][0]
        p = tb.problem(row["mu"], row["tp"], row["nearest"])
        ch = {k: complex(*v) for k, v in row["branches"]["s+id"]["channels"].items()}
        return p, bg.gap_from_channels(p, ch), "s+id"
    if name == "A2_aniso":
        a2 = json.loads((BULK / "a2_anisotropy.json").read_text())
        row = next(r for r in a2["rows"] if abs(r["diagonal_over_onset"] - 0.75) < 1e-9)
        p = bg.bulk_problem("standard", onsite=row["onsite"], diagonal=row["diagonal"])
        ch = row["s_state"]["channels"]
        return p, bg.gap_from_channels(p, {k: complex(*v) for k, v in ch.items()}), "anisotropic s (g2 = 0.75 g2*)"
    from my_scripts.reports import v2_gap_matching as gm
    for g in (1, 2, 3):
        m = json.loads((BULK / f"match_rms_g{g}.json").read_text())["match"]
        if name in m:
            rec = m[name]
            p = gm.problem_at(name, rec["lam"])
            ch = {k: complex(*v) for k, v in rec["final"]["channels"].items()}
            return p, bg.gap_from_channels(p, ch), name.split("_", 1)[1]
    raise KeyError(name)


def jacobian_eigenvalues(problem, gap, h=1e-6):
    x0 = bg._stack(gap)
    n = len(x0)
    jac = np.empty((n, n))
    for k in range(n):
        e = np.zeros(n)
        e[k] = h * max(1.0, abs(x0[k]))
        plus = bg._stack(gap_map(problem, bg._unstack(x0 + e), GRID))
        minus = bg._stack(gap_map(problem, bg._unstack(x0 - e), GRID))
        jac[:, k] = (plus - minus) / (2 * e[k])
    values, vectors = np.linalg.eig(jac)
    # the global-phase mode: direction i*gap
    phase = bg._stack(1j * gap)
    phase /= np.linalg.norm(phase)
    overlaps = np.abs(vectors.T.conj() @ phase) / np.linalg.norm(vectors, axis=0)
    idx = int(np.argmax(overlaps))
    rest = np.delete(values, idx)
    return dict(eigenvalues=[[float(v.real), float(v.imag)] for v in values], phase_mode=[float(values[idx].real), float(values[idx].imag)],
                phase_overlap=float(overlaps[idx]),
                largest_nonphase_real=float(np.max(rest.real)) if len(rest) else None)


def same_state(problem, a, b):
    ca, cb = bg.channels_of(problem, a), bg.channels_of(problem, b)
    mags = max(abs(abs(ca[k]) - abs(cb[k])) for k in ca)
    return mags


def qualify(name, seed=7):
    t0 = time.perf_counter()
    p, gap, label = parent(name)
    scale = float(np.max(np.abs(gap)))
    out = dict(parent=name, label=label, max_abs_gap=scale)
    res = {}
    for grid, shifted in ((GRID, False), (1024, False), (2048, False), (GRID, True), (1024, True)):
        key = f"{'shifted' if shifted else 'ordinary'}{grid}"
        res[key] = float(np.max(np.abs(gap_map(p, gap, grid, shifted) - gap)) / scale)
    out["relative_fixed_point_residual"] = res
    out["stability"] = jacobian_eigenvalues(p, gap)
    om = omega(p, gap)
    out["grand_potential"] = om
    conj = np.conj(gap)
    out["conjugate"] = dict(relative_residual=float(np.max(np.abs(gap_map(p, conj, GRID) - conj)) / scale),
                            omega_difference=omega(p, conj) - om)
    rng = np.random.default_rng(seed)
    kicks = []
    for _ in range(3):
        kick = gap + KICK * scale * (rng.normal(size=gap.shape) + 1j * rng.normal(size=gap.shape))
        sol = bg.solve_bulk(p, kick, grid=GRID, pre_iterations=PRE)
        kicks.append(dict(returned_channel_magnitude_difference=same_state(p, sol["gap"], gap),
                          omega_difference=sol["grand_potential"] - om, residual=sol["residual"],
                          normal=sol["normal"]))
    out["perturbations"] = kicks
    lam = out["stability"]["largest_nonphase_real"]
    out["gates"] = dict(
        kgrid_converged=max(res.values()) < 1e-6,
        homogeneous_stable=(lam is None) or lam < 1 - 1e-6,
        conjugate_partner=out["conjugate"]["relative_residual"] < 1e-8 and abs(out["conjugate"]["omega_difference"]) < 1e-10,
        perturbations_return=all(k["returned_channel_magnitude_difference"] < 1e-7 and abs(k["omega_difference"]) < 1e-9 for k in kicks),
    )
    out["passed"] = all(out["gates"].values())
    out["seconds"] = time.perf_counter() - t0
    print(f"{name}: passed={out['passed']} gates={out['gates']} max residual={max(res.values()):.1e} "
          f"lambda_max={lam} ({out['seconds']:.0f} s)", flush=True)
    return out


def ucheck_task(args):
    u, seed = args
    from my_scripts.reports import v2_sid_tprime_bulk as tb
    from my_scripts.reports.v2_sid_branches import classify
    row = json.loads(TPRIME.read_text())["rows"][0]
    p = tb.problem(row["mu"], row["tp"], row["nearest"], onsite=-u)
    seeds = {"s+id": dict(s0=0.0, s1=0.05, d1=0.05j), "s": dict(s1=0.08), "d": dict(d1=0.08), "s+d": dict(s1=0.05, d1=0.05)}
    sol = bg.solve_bulk(p, bg.gap_from_channels(p, seeds[seed]), grid=GRID, pre_iterations=PRE)
    ch = sol["channels"]
    fs = tb.fs_stats(p, sol["gap"], row["mu"], row["tp"])
    return dict(U=u, seed=seed, branch="normal" if sol["normal"] else classify(ch), grand_potential=sol["grand_potential"],
                condensation=sol["condensation"], residual=sol["residual"],
                channels={k: [v.real, v.imag] for k, v in ch.items()},
                d_over_s1=abs(ch["d1"]) / abs(ch["s1"]) if abs(ch["s1"]) > 1e-12 else None,
                s0_over_s1=abs(ch["s0"]) / abs(ch["s1"]) if abs(ch["s1"]) > 1e-12 else None, **fs)


def write_new(path: Path, data):
    if path.exists():
        raise SystemExit(f"{path} exists; refusing to overwrite")
    path.write_text(json.dumps(data, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("qualify")
    q.add_argument("--parents", nargs="+", default=list(PARENTS))
    q.add_argument("--procs", type=int, default=7)
    q.add_argument("--out", type=Path, required=True)
    u = sub.add_parser("ucheck")
    u.add_argument("--U", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    u.add_argument("--procs", type=int, default=7)
    u.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    meta = dict(script="my_scripts/reports/v2_wave0_bulk.py", version=VERSION, grid=GRID, temperature=bg.TEMPERATURE,
                code_identity=__import__("tdgl.bdg.results", fromlist=["code_identity"]).code_identity())
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.procs) as pool:
        if a.cmd == "qualify":
            rows = list(pool.map(qualify, a.parents))
        else:
            tasks = [(x, s) for x in a.U for s in ("s+id", "s", "d", "s+d")]
            rows = list(pool.map(ucheck_task, tasks))
            for r in rows:
                print(f"U={r['U']:.2f} seed {r['seed']:5s} -> {r['branch']:12s} Omega={r['grand_potential']:.10f} "
                      f"cond={r['condensation']:+.3e} d/s1={r['d_over_s1']} s0/s1={r['s0_over_s1']} rms={r['fs_gap_rms']:.4f}", flush=True)
    meta["seconds"] = time.perf_counter() - t0
    write_new(a.out, dict(meta=meta, rows=rows))


if __name__ == "__main__":
    main()
