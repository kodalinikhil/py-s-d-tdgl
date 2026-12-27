"""Constants, settings and file helpers shared by every v2 worker.

Everything that the adopted plan (production plan v2, adopted 25 November 2026)
fixes numerically lives here, so a release pin covers it:

- engine ``fcf934...`` (pairing extensions, CPU and GH200 parity shown);
- k_BT = 0.01; frozen stationarity criteria (gap 1e-10 + 1e-8 max|D|, density
  1e-8, energy 1e-10 per site) with Anderson backtracking and a mandatory
  plain-mixing confirmation at the final grid;
- gap twist ladder 4 -> 8 -> 12 (Q9), ordinary uniform grids;
- observation: 251 biases on [-0.25, 0.25], thermal kernel at the problem
  temperature, Lorentzian LDOS linewidth 0.005; probe-site eigenstate weights
  for |E| <= 0.45 (Q8);
- twist reduction by the half-cell translation and the core inversion only,
  never by a mirror, and only after both the gap and the problem pass their
  invariance checks.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

ENGINE = "fcf934303355e0299bd99fc6e12090a8a488ff9dd845b43c27f0d4397d508f65"
TEMPERATURE = 0.01
LADDER = (4, 8, 12)
PILOT_LADDER = (4, 8)
PLAIN_MIXING = 0.5
PLAIN_MAX_ITERATIONS = 60
ANDERSON_MAX_ITERATIONS = 400
SYMMETRY_TOLERANCE = 1e-9
BIASES = np.linspace(-0.25, 0.25, 251)
LINEWIDTH = 0.005
WINDOW = 0.45
OBSERVATION_GRIDS = (("ordinary", 24), ("ordinary", 48), ("shifted", 48))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data, *, exclusive=False):
    """Atomic JSON publication; ``exclusive`` refuses an existing file."""
    path = Path(path)
    if exclusive and path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as tmp:
        json.dump(data, tmp, indent=2, sort_keys=True, allow_nan=False,
                  default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
        tmp.write("\n")
    if exclusive:
        os.link(tmp.name, path)
        os.unlink(tmp.name)
    else:
        os.replace(tmp.name, path)


def read_json(path):
    return json.loads(Path(path).read_bytes())


def engine_identity():
    from tdgl.bdg.results import code_identity

    identity = code_identity()
    require(identity == ENGINE, "Numerical core differs from the v2 engine: " + identity)
    return identity


DENSE_BUDGET = 12 * 1024**3
# S3 release scan (19 Dec): 80x80 and 96x96 cells exceed the 12 GiB policy (15.7 and 32.6 GB
# estimated); they get this budget, met only by a 96 GB GH200. Cells up to 68x68 are unchanged.
LARGE_CELL_BUDGET = 40 * 1024**3


def solver_config(problem, method="dense"):
    from tdgl.bdg import DenseSolverConfig

    # One complex Nambu matrix at 68x68 is 1.37 GB; eigh needs about three.
    # The GPU backend still checks the actual free device memory before every solve.
    estimate = 6 * 16 * (2 * problem.n_sites) ** 2
    budget = DENSE_BUDGET if estimate <= DENSE_BUDGET else LARGE_CELL_BUDGET
    require(estimate <= budget, "Dense workspace exceeds the large-cell budget")
    return DenseSolverConfig(max(1024, problem.n_sites), budget)


def twists(kind, grid):
    from tdgl.bdg import twist_grid

    base = np.asarray(twist_grid(grid), float)
    require(kind in ("ordinary", "shifted"), "Unknown twist grid " + str(kind))
    return base + (np.pi / grid if kind == "shifted" else 0.0)


def gap_config(problem, grid, *, plain=False, max_iterations=None, method="dense"):
    """Frozen stationarity criteria on the ordinary ``grid`` x ``grid`` twists."""
    from tdgl.bdg import SelfConsistencyConfig

    settings = dict(
        mixing=0.5, gap_atol=1e-10, gap_rtol=1e-8, reference_scale=1.0,
        density_tolerance=1e-8, energy_tolerance=1e-10,
        twists=tuple(map(tuple, twists("ordinary", grid))),
        solver=solver_config(problem), correlation_method=method)
    if plain:
        settings.update(mixing=PLAIN_MIXING, mixing_method="linear",
                        max_iterations=max_iterations or PLAIN_MAX_ITERATIONS)
    else:
        settings.update(mixing_method="anderson_backtracking_cooldown", anderson_depth=5,
                        max_iterations=max_iterations or ANDERSON_MAX_ITERATIONS)
    return SelfConsistencyConfig(**settings)


def load_state(path, problem):
    """A saved state read for inspection: produced by the v2 engine, on any runtime.

    ``BdGState.load`` refuses a checkpoint whose recorded BLAS/library runtime
    differs from the current one; that guards exact continuation, which still
    goes through ``solve(restart=...)``. Reading a gap on another machine (the
    Mac audit, a Delta spectrum, an observation) only needs the producing engine
    to be the v2 engine, checked here explicitly.
    """
    from tdgl.bdg import BdGState

    state = BdGState.load(path, problem=problem, require_code_identity=False)
    require(state.metadata.get("code_identity") == ENGINE, "State produced by another engine")
    return state
