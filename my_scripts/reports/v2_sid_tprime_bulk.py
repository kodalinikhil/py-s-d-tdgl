"""Self-consistent bulk check of the large-t' s+id candidate (NN-only singlet attraction).

Band: tdgl.bdg SquareModel(hopping=1, diagonal_hopping=tp, chemical_potential=mu),
xi = -2(cos kx + cos ky) - 4 tp cos kx cos ky - mu. For tp = -0.7 the band minimum is at X, so
the Fermi surface encloses X/Y pockets; Fermi-surface averages therefore use a Gaussian-smeared
k-grid (v2_sid_band_screen), validated against the exact contour on the standard band, instead
of bulk_gap_matching.fermi_contour (rays from Gamma, t' ignored).

Interaction: NN attraction only (on-site 0), singlet, k_BT = 0.01, primitive cell. Extended s
and d_x2-y2 share the one NN coupling; the filling sets their balance. Seeds (plain
pre-iterations, then the Newton polish of bulk_gap_matching.solve_bulk):

  s+id   s1 = 0.05, d1 = 0.05i
  s      s1 = 0.08
  d      d1 = 0.08
  s+d    s1 = 0.05, d1 = 0.05 (real)

  scan   fixed NN coupling, several mu, grid 256: branches and margins.
  match  one mu, grid 512: NN coupling with the s+id Fermi-surface rms gap at the frozen target
         0.10882 (warm-started continuation, branch checked), then every competitor.
Output JSON refuses to overwrite. No vortex cell is solved.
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

from tdgl.bdg import BdGProblem, MagneticField, PairingInteraction, SquareModel, square_lattice  # noqa: E402

from my_scripts.reports import bulk_gap_matching as bg  # noqa: E402
from my_scripts.reports.v2_sid_branches import classify  # noqa: E402

VERSION = "1.0.0"
TARGET = 0.10881582808395114
PRE = 150
ETA = 0.02
NK = 1024
SEEDS = {"s+id": dict(s1=0.05, d1=0.05j), "s": dict(s1=0.08), "d": dict(d1=0.08), "s+d": dict(s1=0.05, d1=0.05)}


def problem(mu, tp, nearest, onsite=0.0):
    g = square_lattice(1, 1, boundary="periodic")
    return BdGProblem(g, SquareModel(hopping=1.0, chemical_potential=mu, diagonal_hopping=tp),
                      PairingInteraction(g, onsite=onsite, nearest=nearest, pairing_sector="singlet"),
                      temperature=bg.TEMPERATURE, magnetic=MagneticField(0))


def fs_weights(mu, tp, n=NK, eta=ETA):
    k = (np.arange(n) + 0.5) * 2 * np.pi / n - np.pi
    kx, ky = np.meshgrid(k, k, indexing="ij")
    cx, cy = np.cos(kx), np.cos(ky)
    xi = -2 * (cx + cy) - 4 * tp * cx * cy - mu
    w = np.exp(-0.5 * (xi / eta) ** 2)
    w = w / w.sum()
    vx = 2 * np.sin(kx) + 4 * tp * np.sin(kx) * cy
    vy = 2 * np.sin(ky) + 4 * tp * cx * np.sin(ky)
    return kx.ravel(), ky.ravel(), w.ravel(), float(np.sqrt(np.sum(w.ravel() * (vx ** 2 + vy ** 2).ravel())))


def fs_stats(p, gap, mu, tp):
    kx, ky, w, vrms = fs_weights(mu, tp)
    keep = w > 1e-3 * w.max()
    ks = np.stack([kx[keep], ky[keep]], axis=1)
    wk = w[keep] / w[keep].sum()
    parity = p.interaction.exchange_parity
    dk = np.zeros(len(ks), complex)
    for value, b in zip(np.asarray(gap, complex), p.interaction.bonds):
        d = np.asarray(np.rint(b.displacement), float)
        dk += value * np.exp(1j * ks @ d)
        if not b.onsite:
            dk += parity * value * np.exp(-1j * ks @ d)
    a = np.abs(dk)
    rms = float(np.sqrt(np.sum(wk * a ** 2)))
    return dict(fs_gap_rms=rms, fs_gap_max=float(a.max()), fs_gap_min=float(a.min()),
                fs_min_over_max=float(a.min() / a.max()) if a.max() > 0 else None, v_rms=vrms,
                xi0=vrms / (np.pi * rms) if rms > 1e-8 else None)


def solve_seed(mu, tp, nearest, seed, grid, warm=None):
    p = problem(mu, tp, nearest)
    start = warm if warm is not None else bg.gap_from_channels(p, SEEDS[seed])
    sol = bg.solve_bulk(p, start, grid=grid, pre_iterations=0 if warm is not None else PRE)
    ch = sol["channels"]
    r = dict(seed=seed, mu=mu, tp=tp, nearest=nearest, grid=grid, warm_start=warm is not None,
             branch="normal" if sol["normal"] else classify(ch), grand_potential=sol["grand_potential"],
             condensation=sol["condensation"], residual=sol["residual"], seconds=sol["seconds"],
             channels={k: [v.real, v.imag] for k, v in ch.items()},
             d_over_s1=abs(ch["d1"]) / abs(ch["s1"]) if abs(ch["s1"]) > 1e-12 else None,
             **fs_stats(p, sol["gap"], mu, tp))
    return r, sol["gap"]


def margins(branches):
    sid = branches.get("s+id")
    if not sid or sid["branch"] != "s+id":
        return dict(sid_exists=False)
    others = {k: v for k, v in branches.items() if k != "s+id" and v["branch"] not in ("s+id", "normal")}
    if not others:
        return dict(sid_exists=True, margin=None)
    best = min(others, key=lambda k: others[k]["grand_potential"])
    m = others[best]["grand_potential"] - sid["grand_potential"]
    return dict(sid_exists=True, best_competitor=best, best_competitor_branch=others[best]["branch"], margin=m,
                margin_over_condensation=m / abs(sid["condensation"]))


def _scan_task(a):
    mu, tp, nearest, seed, grid = a
    r, _ = solve_seed(mu, tp, nearest, seed, grid)
    return r


def scan(mus, tp, nearest, grid, procs):
    tasks = [(mu, tp, nearest, s, grid) for mu in mus for s in SEEDS]
    with ProcessPoolExecutor(procs) as pool:
        res = list(pool.map(_scan_task, tasks))
    rows = []
    for mu in mus:
        br = {r["seed"]: r for r in res if r["mu"] == mu}
        for s, r in br.items():
            print(f"scan mu={mu:+.2f} seed {s:5s} -> {r['branch']:12s} cond={r['condensation']:+.3e} "
                  f"rms={r['fs_gap_rms']:.4f} min/max={r['fs_min_over_max']} d/s1={r['d_over_s1']}", flush=True)
        rows.append(dict(mu=mu, tp=tp, nearest=nearest, branches=br, **margins(br)))
    return rows


def match(mu, tp, g0, grid=512, tol=2e-4):
    hist, g, warm = [], g0, None
    for _ in range(12):
        r, gap = solve_seed(mu, tp, g, "s+id", grid, warm=warm)
        hist.append(r)
        print(f"match mu={mu:+.2f} g1={g:.5f} {r['branch']} rms={r['fs_gap_rms']:.6f}", flush=True)
        if r["branch"] != "s+id":
            return dict(mu=mu, tp=tp, history=hist, failed=f"s+id relaxed to {r['branch']}")
        warm = gap
        if abs(r["fs_gap_rms"] / TARGET - 1) < tol:
            break
        if len(hist) >= 2:
            (x0, y0), (x1, y1) = [(1 / h["nearest"], np.log(h["fs_gap_rms"])) for h in hist[-2:]]
            g = 1 / (x1 + (np.log(TARGET) - y1) / ((y1 - y0) / (x1 - x0)))
        else:
            g *= 1 + 0.08 * np.sign(np.log(TARGET / r["fs_gap_rms"]))
    else:
        return dict(mu=mu, tp=tp, history=hist, failed="unconverged")
    gm = hist[-1]["nearest"]
    with ProcessPoolExecutor(3) as pool:
        comp = list(pool.map(_scan_task, [(mu, tp, gm, s, grid) for s in SEEDS if s != "s+id"]))
    branches = {"s+id": hist[-1], **{r["seed"]: r for r in comp}}
    for s, r in branches.items():
        print(f"match competitor {s:5s} -> {r['branch']:12s} dOmega={r['grand_potential'] - hist[-1]['grand_potential']:+.3e}",
              flush=True)
    return dict(mu=mu, tp=tp, nearest=gm, history=hist, branches=branches, **margins(branches))


def write_new(path: Path, data):
    if path.exists():
        raise SystemExit(f"{path} exists; refusing to overwrite")
    path.write_text(json.dumps(data, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--mus", type=float, nargs="+", required=True)
    s.add_argument("--tp", type=float, default=-0.7)
    s.add_argument("--nearest", type=float, required=True)
    s.add_argument("--grid", type=int, default=256)
    s.add_argument("--procs", type=int, default=7)
    s.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("match")
    m.add_argument("--mu", type=float, required=True)
    m.add_argument("--tp", type=float, default=-0.7)
    m.add_argument("--nearest", type=float, required=True, help="starting NN coupling")
    m.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    t0 = time.perf_counter()
    meta = dict(script="my_scripts/reports/v2_sid_tprime_bulk.py", version=VERSION, target=TARGET, pre_iterations=PRE,
                temperature=bg.TEMPERATURE, fs_eta=ETA, fs_nk=NK)
    if a.cmd == "scan":
        rows = scan(a.mus, a.tp, a.nearest, a.grid, a.procs)
        meta.update(grid=a.grid)
    else:
        rows = [match(a.mu, a.tp, a.nearest)]
        meta.update(grid=512)
    meta["seconds"] = time.perf_counter() - t0
    write_new(a.out, dict(meta=meta, rows=rows))
    for r in rows:
        print(f"mu={r['mu']:+.2f} sid={r.get('sid_exists')} best={r.get('best_competitor_branch')} "
              f"margin={r.get('margin')} rel={r.get('margin_over_condensation')} {r.get('failed', '')}", flush=True)


if __name__ == "__main__":
    main()
