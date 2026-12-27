"""v2 gap matching: zero-field bulk gap versus a common attraction scale for every v2 endpoint.

Small k-space calculations on the 1x1 primitive cell (see bulk_gap_matching.py). For each
endpoint the shell ratios are held at their declared base values and one common factor
``lam`` scales all attractions. Subcommands:

  curves   Fermi-surface gap (rms, max, min) of the declared state versus lam
  match    lam at which a target quantity (fs_gap_rms or fs_gap_max) equals the target,
           solved by secant on log(gap) vs 1/lam and confirmed by a final solve
  compete  at the matched lam, solve every competing seed and rank grand potentials
  onset    diagonal-shell (NNN) attraction at which the leading pair eigenvalue reaches 1
           (d_xy versus NNN s), with the onsite shell off
  tc       critical temperature at the matched lam (largest pair eigenvalue = 1)

Every output file refuses to overwrite. No engine source is modified.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from my_scripts.reports import bulk_gap_matching as bg  # noqa: E402

# Endpoint -> band, sector, base attractions, declared state seed, competing seeds.
ENDPOINTS = {
    "A1_s": dict(band="standard", sector="singlet", base=dict(onsite=1.75),
                 seed=dict(s0=0.1), compete={}),
    "A3_d": dict(band="standard", sector="singlet", base=dict(nearest=1.7),
                 seed=dict(d1=0.05), compete={"ext_s": dict(s1=0.05), "s_ext+id": dict(s1=0.03, d1=0.03j),
                                               "d+small_ext_s": dict(d1=0.05, s1=0.005)}),
    "A4_sid": dict(band="standard", sector="singlet", base=dict(onsite=0.9, nearest=1.85),
                   seed=dict(s0=0.05, d1=0.03j), compete={"s": dict(s0=0.08), "d": dict(d1=0.05),
                                                           "s+d_real": dict(s0=0.05, d1=0.03)}),
    "A5_did": dict(band="standard", sector="singlet", base=dict(nearest=1.7, diagonal=1.6),
                   seed=dict(d1=0.03, d2=0.06j), compete={"d_x2y2": dict(d1=0.05), "d_xy": dict(d2=0.06),
                                                         "d+d_real": dict(d1=0.03, d2=0.06)}),
    "A6_pip": dict(band="standard", sector="triplet_dz", base=dict(nearest=1.5),
                   seed=dict(px=0.03, py=0.03j), compete={"p_x": dict(px=0.04), "p+p_real": dict(px=0.03, py=0.03)}),
    "B1_s_c2": dict(band="c2", sector="singlet", base=dict(onsite=1.75), seed=dict(s0=0.1), compete={}),
    "B2_sd_c2": dict(band="c2", sector="singlet", base=dict(onsite=0.9, nearest=1.85),
                     seed=dict(s0=0.05, s1=0.01, d1=0.05),
                     compete={"(s+d)+id_complex": dict(s0=0.05, s1=0.01, d1=0.05j), "s": dict(s0=0.08, s1=0.01)}),
    "B3_did_c2": dict(band="c2", sector="singlet", base=dict(nearest=1.7, diagonal=1.6),
                      seed=dict(s1=0.01, d1=0.1, d2=0.05j), compete={"(s+d1)_real": dict(s1=0.01, d1=0.1)}),
}


def problem_at(name, lam, *, temperature=bg.TEMPERATURE, extra=None):
    e = ENDPOINTS[name]
    att = {k: lam * v for k, v in e["base"].items()}
    if extra:
        att.update(extra)
    return bg.bulk_problem(e["band"], sector=e["sector"], temperature=temperature, **att)


def describe(name, problem, sol):
    e = ENDPOINTS[name]
    fs = bg.fs_gap(problem, sol["gap"], e["band"])
    ch = sol["channels"]
    out = dict(residual=sol["residual"], evaluations=sol["evaluations"], seconds=sol["seconds"],
               grand_potential=sol["grand_potential"], condensation=sol["condensation"],
               channels={k: [v.real, v.imag] for k, v in ch.items()}, **fs)
    vr = bg.fs_vrms(e["band"])
    out["xi0"] = vr / (np.pi * fs["fs_gap_rms"]) if fs["fs_gap_rms"] > 1e-8 else None
    if e["sector"] == "singlet":
        x, y = ch["s1"] + ch["d1"], ch["s1"] - ch["d1"]
        out["bond_x_over_y"] = float(abs(x) / abs(y)) if abs(y) > 1e-12 else None
        major = sorted([(abs(v), k) for k, v in ch.items()])[::-1]
        out["dominant_channels"] = [k for a, k in major if a > 1e-6 * max(major[0][0], 1e-300)]
    else:
        out["bond_x_over_y"] = float(abs(ch["px"]) / abs(ch["py"])) if abs(ch["py"]) > 1e-12 else None
    a, b = (ch["d1"], ch["d2"]) if name.startswith(("A5", "B3")) else (ch.get("px"), ch.get("py"))
    if a is not None and b is not None and abs(a) > 1e-9 and abs(b) > 1e-9:
        out["relative_phase_deg"] = float(np.degrees(np.angle(b / a)))
        out["minor_over_major"] = float(min(abs(a), abs(b)) / max(abs(a), abs(b)))
    if name.startswith("A4") and abs(ch["s0"]) > 1e-9 and abs(ch["d1"]) > 1e-9:
        out["relative_phase_deg"] = float(np.degrees(np.angle(ch["d1"] / ch["s0"])))
    return out


def solve(name, lam, seed=None, grid=512, extra=None, pre_iterations=0):
    problem = problem_at(name, lam, extra=extra)
    gap = bg.gap_from_channels(problem, seed or ENDPOINTS[name]["seed"])
    sol = bg.solve_bulk(problem, gap, grid=grid, pre_iterations=pre_iterations)
    return problem, sol


def curves(name, lams, grid):
    rows = []
    seed = None
    for lam in lams:
        problem, sol = solve(name, lam, grid=grid)
        r = describe(name, problem, sol)
        r["lam"] = lam
        rows.append(r)
        print(f"{name} lam={lam:.3f} rms={r['fs_gap_rms']:.5f} max={r['fs_gap_max']:.5f} "
              f"min={r['fs_gap_min']:.5f} res={r['residual']:.1e} ({r['seconds']:.0f}s)", flush=True)
    return rows


def match(name, quantity, target, grid, lam0=1.0, tol=2e-4):
    """Secant on log(q) vs 1/lam (BCS form) until |q/target - 1| < tol."""
    hist = []
    lam = lam0
    for _ in range(8):
        problem, sol = solve(name, lam, grid=grid)
        r = describe(name, problem, sol)
        r["lam"] = lam
        hist.append(r)
        print(f"{name} {quantity} lam={lam:.5f} q={r[quantity]:.6f} target={target:.6f}", flush=True)
        if r[quantity] <= 1e-6:
            lam *= 1.3
            continue
        if abs(r[quantity] / target - 1) < tol:
            return dict(lam=lam, final=r, history=hist)
        good = [h for h in hist if h[quantity] > 1e-6]
        if len(good) >= 2:
            (x0, y0), (x1, y1) = [(1 / h["lam"], np.log(h[quantity])) for h in good[-2:]]
            slope = (y1 - y0) / (x1 - x0)
            lam = 1 / (x1 + (np.log(target) - y1) / slope)
        else:
            lam = lam * (1 + 0.15 * np.sign(np.log(target / r[quantity])))
    return dict(lam=lam, final=hist[-1], history=hist, unconverged=True)


PRE_ITERATIONS = 150


def compete(name, lam, grid, pre_iterations=PRE_ITERATIONS):
    """Declared and competing seeds, each with plain pre-iterations before the polish."""
    out = {}
    problem, sol = solve(name, lam, grid=grid, pre_iterations=pre_iterations)
    out["declared"] = describe(name, problem, sol)
    out["declared"]["normal"] = sol["normal"]
    for label, seed in ENDPOINTS[name]["compete"].items():
        problem, sol = solve(name, lam, seed=seed, grid=grid, pre_iterations=pre_iterations)
        out[label] = describe(name, problem, sol)
        out[label]["normal"] = sol["normal"]
        print(f"{name} {label}: dOmega={out[label]['grand_potential'] - out['declared']['grand_potential']:+.3e} "
              f"normal={sol['normal']} channels=" + ",".join(f"{k}:{abs(complex(*v)):.4f}" for k, v in out[label]["channels"].items() if abs(complex(*v)) > 1e-6), flush=True)
    ref = out["declared"]["grand_potential"]
    for v in out.values():
        v["omega_minus_declared"] = v["grand_potential"] - ref
    return out


def tc(name, lam, grid):
    return bg.critical_temperature(lambda T: problem_at(name, lam, temperature=T), grid)


def nnn_onset(band, grid, lo=0.2, hi=4.0):
    """Diagonal-shell attraction at which the leading (d_xy or NNN-s) pair eigenvalue hits 1."""
    from scipy.optimize import brentq
    f = lambda g: bg.leading_pair_eigenvalue(bg.bulk_problem(band, diagonal=g), grid) - 1.0  # noqa: E731
    g = float(brentq(f, lo, hi, xtol=1e-3))
    # character of the leading eigenvector at onset
    p = bg.bulk_problem(band, diagonal=g)
    n = len(p.interaction.bonds)
    base = bg.gap_map(p, np.zeros(n, complex), grid)
    cols = []
    for k in range(2 * n):
        e = np.zeros(2 * n)
        e[k] = 1e-7
        cols.append(bg._stack(bg.gap_map(p, bg._unstack(e), grid) - base) / 1e-7)
    w, v = np.linalg.eig(np.array(cols).T)
    vec = bg._unstack(np.real(v[:, int(np.argmax(w.real))]))
    ch = bg.channels_of(p, vec)
    return dict(diagonal_onset=g, leading_channels={k: abs(c) for k, c in ch.items()})


def _write(path, data):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists; refusing to overwrite")
    path.write_text(json.dumps(data, indent=1, default=float) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves"); c.add_argument("names", nargs="+"); c.add_argument("--lams", default="0.8,0.9,1.0,1.1,1.2,1.3")  # noqa: E702
    m = sub.add_parser("match"); m.add_argument("names", nargs="+"); m.add_argument("--quantity", default="fs_gap_rms")  # noqa: E702
    m.add_argument("--target", type=float, required=True)
    m.add_argument("--compete", action="store_true")
    m.add_argument("--tc", action="store_true")
    o = sub.add_parser("onset"); o.add_argument("--band", default="standard")  # noqa: E702
    k = sub.add_parser("compete"); k.add_argument("match_files", nargs="+", type=Path)  # noqa: E702
    k.add_argument("--names", default=None)
    a = sub.add_parser("aniso"); a.add_argument("--g2", default="0.25,0.5,0.75,1.0,1.25")  # noqa: E702
    a.add_argument("--onset", type=float, required=True); a.add_argument("--target", type=float, required=True)  # noqa: E702
    for s in (c, m, o, a, k):
        s.add_argument("--grid", type=int, default=512)
        s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    meta = dict(script=__file__, grid=args.grid, temperature=bg.TEMPERATURE, started=time.ctime(),
                threads=os.environ.get("VECLIB_MAXIMUM_THREADS"))
    if args.cmd == "curves":
        lams = [float(x) for x in args.lams.split(",")]
        _write(args.out, dict(meta=meta, curves={n: curves(n, lams, args.grid) for n in args.names}))
    elif args.cmd == "match":
        res = {}
        for n in args.names:
            r = match(n, args.quantity, args.target, args.grid)
            if args.compete:
                r["compete"] = compete(n, r["lam"], args.grid)
            if args.tc:
                r["tc"] = tc(n, r["lam"], args.grid)
                print(f"{n} Tc={r['tc']}", flush=True)
            res[n] = r
        _write(args.out, dict(meta=dict(meta, quantity=args.quantity, target=args.target), match=res))
    elif args.cmd == "compete":
        res = {}
        wanted = args.names.split(",") if args.names else None
        for f in args.match_files:
            for n, r in json.loads(f.read_text())["match"].items():
                if wanted and n not in wanted:
                    continue
                res[n] = dict(lam=r["lam"], source=str(f), compete=compete(n, r["lam"], args.grid))
        _write(args.out, dict(meta=dict(meta, pre_iterations=PRE_ITERATIONS), compete=res))
    elif args.cmd == "onset":
        r = nnn_onset(args.band, args.grid)
        print(r)
        _write(args.out, dict(meta=meta, onset=r))
    elif args.cmd == "aniso":
        rows = []
        for frac in [float(x) for x in args.g2.split(",")]:
            g2 = frac * args.onset
            # tune onsite to the rms target with diagonal = g2 fixed: lam scales onsite only
            ENDPOINTS["A2_tmp"] = dict(band="standard", sector="singlet", base=dict(onsite=1.75),
                                       seed=dict(s0=0.1, s2=0.0), compete={})
            hist = []
            lam = 1.0
            for _ in range(8):
                problem, sol = solve("A2_tmp", lam, grid=args.grid, extra=dict(diagonal=g2))
                d = describe("A2_tmp", problem, sol)
                d["lam_onsite"] = lam
                hist.append(d)
                if abs(d["fs_gap_rms"] / args.target - 1) < 2e-4:
                    break
                good = [h for h in hist if h["fs_gap_rms"] > 1e-6]
                if len(good) >= 2:
                    (x0, y0), (x1, y1) = [(1 / h["lam_onsite"], np.log(h["fs_gap_rms"])) for h in good[-2:]]
                    lam = 1 / (x1 + (np.log(args.target) - y1) / ((y1 - y0) / (x1 - x0)))
                else:
                    lam *= 1 + 0.1 * np.sign(np.log(args.target / d["fs_gap_rms"]))
            final = hist[-1]
            onsite = 1.75 * final["lam_onsite"]
            # competing seeds at the same couplings: d_xy admixtures, real and imaginary
            comp = {}
            for label, seed in {"s+i_dxy": dict(s0=0.1, d2=0.03j), "s+dxy_real": dict(s0=0.1, d2=0.03),
                                "dxy": dict(d2=0.06)}.items():
                problem, sol = solve("A2_tmp", final["lam_onsite"], seed=seed, grid=args.grid, extra=dict(diagonal=g2), pre_iterations=PRE_ITERATIONS)
                dd = describe("A2_tmp", problem, sol)
                dd["omega_minus_s"] = dd["grand_potential"] - final["grand_potential"]
                dd["normal"] = sol["normal"]
                comp[label] = dd
            row = dict(diagonal=g2, diagonal_over_onset=frac, onsite=onsite, s_state=final, compete=comp)
            rows.append(row)
            print(f"A2 g2={g2:.3f} onsite={onsite:.4f} min/max={final['fs_min_over_max']:.3f} "
                  f"s2/s0={final['channels']['s2'][0] / final['channels']['s0'][0]:.3f} "
                  + " ".join(f"{k}:dO={v['omega_minus_s']:.2e},d2={np.hypot(*v['channels']['d2']):.1e}" for k, v in comp.items()),
                  flush=True)
        _write(args.out, dict(meta=dict(meta, onset=args.onset, target=args.target), rows=rows))


if __name__ == "__main__":
    main()
