"""Which homogeneous branch is the minimum for the A4 (s+id) couplings? Bulk k-space only.

Problem: standard band, on-site 0.9*lam and NN 1.85*lam (singlet), T = 0.01, primitive cell.
For each lam it solves, with plain pre-iterations then a Newton polish (bulk_gap_matching):

  s+id        s0 = 0.05, d1 = 0.03i              (declared)
  s           s0 = 0.08, s1 = 0.05               (pure extended/on-site s)
  d           d1 = 0.05
  s+d real    s0 = 0.05, d1 = 0.03
  s + i*eps d s0 = 0.06, s1 = 0.06, d1 = 0.003i  (pure s with a small imaginary d kick)

and classifies each endpoint by its channels (|d1| and |s| above 1e-6, relative phase).
It then follows the s+id branch by continuation in lam (warm start from the previous root)
and records Omega(s+id) - Omega(s) and |d1|/|s0| until the branch ends.
Output JSON refuses to overwrite. No vortex cell is solved.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from my_scripts.reports import bulk_gap_matching as bg  # noqa: E402

SEEDS = {
    "s+id": dict(s0=0.05, d1=0.03j),
    "s": dict(s0=0.08, s1=0.05),
    "d": dict(d1=0.05),
    "s+d_real": dict(s0=0.05, d1=0.03),
    "s+i_eps_d": dict(s0=0.06, s1=0.06, d1=0.003j),
}


def problem(lam):
    return bg.bulk_problem("standard", onsite=0.9 * lam, nearest=1.85 * lam)


def classify(ch):
    s = max(abs(ch["s0"]), abs(ch["s1"]))
    d = abs(ch["d1"])
    if s < 1e-6 and d < 1e-6:
        return "normal"
    if d < 1e-6:
        return "s"
    if s < 1e-6:
        return "d"
    rel = np.degrees(np.angle(ch["d1"] / (ch["s0"] if abs(ch["s0"]) > 1e-9 else ch["s1"])))
    rel = (rel + 180) % 360 - 180
    if abs(abs(rel) - 90) < 1e-3:
        return "s+id"
    if min(abs(rel), abs(abs(rel) - 180)) < 1e-3:
        return "s+d real"
    return f"mixed ({rel:.1f} deg)"


def record(p, sol):
    ch = sol["channels"]
    fs = bg.fs_gap(p, sol["gap"], "standard")
    return dict(branch=classify(ch), grand_potential=sol["grand_potential"], condensation=sol["condensation"],
                residual=sol["residual"], channels={k: [v.real, v.imag] for k, v in ch.items()},
                d_over_s0=abs(ch["d1"]) / abs(ch["s0"]) if abs(ch["s0"]) > 1e-12 else None,
                fs_gap_rms=fs["fs_gap_rms"], fs_gap_max=fs["fs_gap_max"], fs_gap_min=fs["fs_gap_min"])


def all_seeds(lam, grid, pre):
    p = problem(lam)
    out = {}
    for name, seed in SEEDS.items():
        sol = bg.solve_bulk(p, bg.gap_from_channels(p, seed), grid=grid, pre_iterations=pre)
        out[name] = record(p, sol)
        print(f"lam={lam:.5f} seed {name:10s} -> {out[name]['branch']:10s} Omega={out[name]['grand_potential']:.10f} "
              f"cond={out[name]['condensation']:+.3e} d/s0={out[name]['d_over_s0']} res={out[name]['residual']:.1e}",
              flush=True)
    best = min(out, key=lambda k: out[k]["grand_potential"])
    return dict(lam=lam, seeds=out, minimum_seed=best, minimum_branch=out[best]["branch"])


def continuation(lams, grid):
    rows = []
    gap = None
    for lam in lams:
        p = problem(lam)
        seed = gap if gap is not None else bg.gap_from_channels(p, SEEDS["s+id"])
        sol = bg.solve_bulk(p, seed, grid=grid)
        r = record(p, sol)
        s_sol = bg.solve_bulk(p, bg.gap_from_channels(p, SEEDS["s"]), grid=grid, pre_iterations=60)
        rs = record(p, s_sol)
        r.update(lam=lam, omega_minus_pure_s=r["grand_potential"] - rs["grand_potential"], pure_s=rs)
        rows.append(r)
        print(f"cont lam={lam:.4f} {r['branch']:10s} d/s0={r['d_over_s0']} Omega-Omega_s={r['omega_minus_pure_s']:+.3e}",
              flush=True)
        if r["branch"] != "s+id":
            break
        gap = sol["gap"]
    return rows


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lams", default="1.02818,1.15057")
    ap.add_argument("--grid", type=int, default=512)
    ap.add_argument("--pre", type=int, default=150)
    ap.add_argument("--cont", default="1.00,1.02,1.04,1.05,1.06,1.065,1.07,1.075,1.08,1.085,1.09,1.095,1.10,1.12,1.15057")
    ap.add_argument("--cont-grid", type=int, default=256)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    t0 = time.time()
    res = dict(script=str(Path(__file__).relative_to(ROOT)), grid=a.grid, pre_iterations=a.pre,
               matched=[all_seeds(float(x), a.grid, a.pre) for x in a.lams.split(",") if x],
               continuation=continuation([float(x) for x in a.cont.split(",") if x], a.cont_grid))
    res["seconds"] = time.time() - t0
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
