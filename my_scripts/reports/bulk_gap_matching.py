"""Homogeneous (zero-field) bulk gaps for the v2 gap-matching rule.

Small k-space calculations only: a 1x1 periodic primitive cell, the engine's own
``evaluate`` with ``correlation_method="bulk_dense"`` as the gap map, and a Newton-type
root solve (scipy ``hybr``) of  gap_update(gap) - gap = 0  in the real-stacked bond
vector. The engine source is not modified; its gap map, thermodynamics and conventions
are used unchanged. Every returned root is re-evaluated by the engine and its residual
reported.

Fermi-surface statistics use Delta(k) = sum_b Delta_b exp(i k.d_b) (+ parity * Delta_b
exp(-i k.d_b) for each off-site bond), on the Fermi contour found by bisection along
rays from Gamma, weighted by the density of states dl / |v_F|. For an on-site gap this is
the gap itself; ``check_against_recorded`` compares the rms with the frozen manifest's
``fs_gap_rms`` for the existing parents.

Tc (optional) is the temperature at which the largest eigenvalue of the linearised gap
map at gap -> 0 (finite differences) crosses one, found by bisection.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, root

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tdgl.bdg import BdGProblem, MagneticField, PairingInteraction, SelfConsistencyConfig, square_lattice, twist_grid  # noqa: E402
from tdgl.bdg.models import SquareModel  # noqa: E402
from tdgl.bdg.self_consistency import evaluate  # noqa: E402

BANDS = {"standard": dict(hopping=1.0, hopping_y=1.0, chemical_potential=-1.5),
         "c2": dict(hopping=1.2, hopping_y=0.8, chemical_potential=-1.5)}
TEMPERATURE = 0.01


def bulk_problem(band, *, onsite=0.0, nearest=0.0, diagonal=0.0, sector="singlet", temperature=TEMPERATURE):
    geometry = square_lattice(1, 1, boundary="periodic")
    model = SquareModel(**BANDS[band])
    return BdGProblem(geometry, model,
                      PairingInteraction(geometry, onsite=onsite, nearest=nearest, diagonal=diagonal,
                                         pairing_sector=sector),
                      temperature=temperature, magnetic=MagneticField(0))


def displacements(problem):
    return [tuple(int(c) for c in np.rint(b.displacement)) for b in problem.interaction.bonds]


def gap_from_channels(problem, channels):
    """Bond gap from channel amplitudes on the primitive cell.

    singlet: s0 (onsite), s1 (NN extended s), d1 (NN dx2-y2), s2 (NNN s), d2 (NNN dxy);
    triplet: px, py. Bond values follow the same convention as the frozen contour script:
    x = s1 + d1, y = s1 - d1, (1,1) = s2 + d2, (1,-1) = s2 - d2."""
    c = {k: complex(v) for k, v in channels.items()}
    parity = problem.interaction.exchange_parity
    if parity == -1:
        x, y, onsite, pp, pm = c.get("px", 0), c.get("py", 0), 0, 0, 0
    else:
        onsite = c.get("s0", 0)
        x, y = c.get("s1", 0) + c.get("d1", 0), c.get("s1", 0) - c.get("d1", 0)
        pp, pm = c.get("s2", 0) + c.get("d2", 0), c.get("s2", 0) - c.get("d2", 0)
    table = {(0, 0): onsite, (1, 0): x, (-1, 0): parity * x, (0, 1): y, (0, -1): parity * y,
             (1, 1): pp, (-1, -1): pp, (1, -1): pm, (-1, 1): pm}
    return np.array([table[d] for d in displacements(problem)], complex)


def channels_of(problem, gap):
    values = dict(zip(displacements(problem), np.asarray(gap, complex)))
    parity = problem.interaction.exchange_parity
    get = lambda *keys: next((values[k] for k in keys if k in values), 0.0)  # noqa: E731
    x = get((1, 0)) if (1, 0) in values else parity * get((-1, 0))
    y = get((0, 1)) if (0, 1) in values else parity * get((0, -1))
    if parity == -1:
        return dict(px=complex(x), py=complex(y))
    pp, pm = get((1, 1), (-1, -1)), get((1, -1), (-1, 1))
    return dict(s0=complex(get((0, 0))), s1=complex((x + y) / 2), d1=complex((x - y) / 2),
                s2=complex((pp + pm) / 2), d2=complex((pp - pm) / 2))


def config(grid):
    return SelfConsistencyConfig(correlation_method="bulk_dense", twists=twist_grid(grid))


def gap_map(problem, gap, grid):
    return np.asarray(evaluate(problem, gap, config=config(grid))["gap_update"])


def _stack(z):
    return np.concatenate([z.real, z.imag])


def _unstack(x):
    n = len(x) // 2
    return x[:n] + 1j * x[n:]


NORMAL_FLOOR = 1e-6


def solve_bulk(problem, seed_gap, *, grid=512, tol=1e-12, pre_iterations=0):
    """Root of gap_update(gap) = gap near ``seed_gap``.

    ``pre_iterations`` plain (unmixed) gap-map iterations run first. Plain iteration is
    repelled by the normal fixed point whenever a superconducting one exists, so it moves a
    competing seed into the basin of a stable branch before the Newton-type polish; hybr alone
    can step onto the trivial root gap = 0. The result records ``normal`` when max|gap| falls
    below NORMAL_FLOOR (a collapse that must not be read as a competing branch without a
    plain-iteration check)."""
    t0 = time.perf_counter()
    count = [0]

    def f(x):
        count[0] += 1
        g = _unstack(x)
        return _stack(gap_map(problem, g, grid) - g)

    start = np.asarray(seed_gap, complex)
    for _ in range(pre_iterations):
        start = gap_map(problem, start, grid)
        count[0] += 1
    sol = root(f, _stack(start), method="hybr", options=dict(xtol=tol))
    gap = _unstack(sol.x)
    ev = evaluate(problem, gap, config=config(grid))
    residual = float(np.max(np.abs(np.asarray(ev["gap_update"]) - gap)))
    normal = evaluate(problem, np.zeros_like(gap), config=config(grid))
    return dict(gap=gap, residual=residual, evaluations=count[0], seconds=time.perf_counter() - t0,
                grand_potential=float(ev["grand_potential"]),
                condensation=float(ev["grand_potential"] - normal["grand_potential"]),
                channels=channels_of(problem, gap), success=bool(sol.success),
                normal=bool(np.max(np.abs(gap)) < NORMAL_FLOOR), pre_iterations=pre_iterations)


def fermi_contour(band, n=720):
    """Points of the electron pocket around Gamma (bisection along rays), with DOS weights."""
    p = BANDS[band]
    tx, ty, mu = p["hopping"], p["hopping_y"], p["chemical_potential"]
    xi = lambda kx, ky: -2 * tx * np.cos(kx) - 2 * ty * np.cos(ky) - mu  # noqa: E731
    th = (np.arange(n) + 0.5) * 2 * np.pi / n
    ks = []
    for t in th:
        u = np.array([np.cos(t), np.sin(t)])
        kmax = np.pi / max(abs(u[0]), abs(u[1]))
        r = brentq(lambda r: xi(*(r * u)), 1e-9, kmax)
        ks.append(r * u)
    ks = np.array(ks)
    v = np.stack([2 * tx * np.sin(ks[:, 0]), 2 * ty * np.sin(ks[:, 1])], axis=1)
    seg = np.linalg.norm(np.roll(ks, -1, axis=0) - np.roll(ks, 1, axis=0), axis=1) / 2
    w = seg / np.linalg.norm(v, axis=1)
    return ks, w / w.sum()


def fs_gap(problem, gap, band, n=720):
    ks, w = fermi_contour(band, n)
    parity = problem.interaction.exchange_parity
    dk = np.zeros(len(ks), complex)
    for value, b in zip(np.asarray(gap, complex), problem.interaction.bonds):
        d = np.asarray(np.rint(b.displacement), float)
        dk += value * np.exp(1j * ks @ d)
        if not b.onsite:
            dk += parity * value * np.exp(-1j * ks @ d)
    a = np.abs(dk)
    return dict(fs_gap_max=float(a.max()), fs_gap_min=float(a.min()),
                fs_gap_rms=float(np.sqrt(np.sum(w * a ** 2))),
                fs_gap_mean=float(np.sum(w * a)),
                fs_min_over_max=float(a.min() / a.max()) if a.max() > 0 else None,
                fs_spread=float((a.max() - a.min()) / a.max()) if a.max() > 0 else None)


def fs_vrms(band, n=720):
    ks, w = fermi_contour(band, n)
    p = BANDS[band]
    v = np.stack([2 * p["hopping"] * np.sin(ks[:, 0]), 2 * p["hopping_y"] * np.sin(ks[:, 1])], axis=1)
    return float(np.sqrt(np.sum(w * np.sum(v ** 2, axis=1))))


def leading_pair_eigenvalue(problem, grid, eps=1e-7):
    """Largest eigenvalue of the linearised gap map at gap = 0 (real-stacked finite differences)."""
    n = len(problem.interaction.bonds)
    base = gap_map(problem, np.zeros(n, complex), grid)
    cols = []
    for k in range(2 * n):
        e = np.zeros(2 * n)
        e[k] = eps
        cols.append(_stack(gap_map(problem, _unstack(e), grid) - base) / eps)
    J = np.array(cols).T
    return float(np.max(np.linalg.eigvals(J).real))


def critical_temperature(make_problem, grid, lo=1e-3, hi=0.2, xtol=2e-4):
    """Tc from lambda_max(T) = 1; make_problem(T) builds the bulk problem at temperature T."""
    g = lambda T: leading_pair_eigenvalue(make_problem(T), grid) - 1.0  # noqa: E731
    if g(hi) > 0:
        return None
    return float(brentq(g, lo, hi, xtol=xtol))
