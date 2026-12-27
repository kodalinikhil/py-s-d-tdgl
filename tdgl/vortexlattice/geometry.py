"""Where the vortices are, and which lattice they form.

The magnetic-periodic theta-series seed places its ``2*|flux|`` zeros according
to its coefficient vector. With the default all-ones coefficients and flux
``+-1`` both zeros sit on one line ``v = 1/2`` at ``u = 1/4, 3/4``: a
rectangular lattice of vortex *chains* with spacings ``L/2`` and ``L``.
Coefficients ``(1, i)`` instead give the centred-square lattice with nearest
neighbour distance ``L/sqrt(2)``. Self-consistent iteration preserves the
half-cell translation symmetry of its seed, so the arrangement is inherited by
every refined state. These diagnostics read the arrangement off a saved gap.
"""

from __future__ import annotations

import numpy as np

from tdgl.bdg.diagnostics import site_channels

from .symmetry import HALF_CELL_TRANSLATIONS, magnetic_translation

ARRANGEMENT_COEFFICIENTS = {
    # Theta-series coefficient vectors for flux +-1 (two pair vortices).
    "chain": (1.0, 1.0),
    "square": (1.0, 1.0j),
}
_SYMMETRY_OF = {(1, 0): "chain_x", (0, 1): "chain_y", (1, 1): "square"}


def pair_amplitude(problem, gap):
    """Gauge-invariant local pair amplitude on the (nx, ny) site grid."""
    geometry = problem.geometry
    channels = site_channels(problem, gap)
    amplitude = np.empty(tuple(geometry.shape))
    amplitude[geometry.cells[:, 0], geometry.cells[:, 1]] = channels["pair_norm"]
    return amplitude


def _subsite(values):
    """Parabolic offset of a minimum from three equally spaced samples."""
    left, centre, right = values
    curvature = left - 2 * centre + right
    if curvature <= 0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))


def vortex_cores(problem, gap, *, depth=0.5):
    """Strict local minima of the pair amplitude below ``depth * median``.

    Returns one record per core with its lattice cell, a parabolic sub-site
    estimate and the amplitude there. A core between sites is reported at the
    nearest site with a nonzero offset; the amplitude need not vanish.
    """
    if not 0 < depth < 1:
        raise ValueError("depth must lie strictly between zero and one.")
    amplitude = pair_amplitude(problem, gap)
    nx, ny = amplitude.shape
    reference = float(np.median(amplitude))
    neighbours = [
        np.roll(np.roll(amplitude, dx, axis=0), dy, axis=1)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        if (dx, dy) != (0, 0)
    ]
    minimum = np.all([amplitude <= other for other in neighbours], axis=0)
    minimum &= amplitude < depth * reference
    cores = []
    for x, y in zip(*np.nonzero(minimum)):
        ox = _subsite(amplitude[[(x - 1) % nx, x, (x + 1) % nx], y])
        oy = _subsite(amplitude[x, [(y - 1) % ny, y, (y + 1) % ny]])
        cores.append(
            dict(
                cell=(int(x), int(y)),
                position=(float(x + ox), float(y + oy)),
                amplitude=float(amplitude[x, y]),
                relative_amplitude=float(amplitude[x, y] / reference),
            )
        )
    # Adjacent equal minima describe one bond- or plaquette-centred core.
    merged = []
    for core in sorted(cores, key=lambda item: item["amplitude"]):
        for kept in merged:
            delta = np.asarray(core["cell"]) - np.asarray(kept["cell"])
            delta = (delta + np.array([nx, ny]) // 2) % np.array([nx, ny]) - np.array(
                [nx, ny]
            ) // 2
            if np.max(np.abs(delta)) <= 1:
                kept["position"] = tuple(
                    float(np.mod(p + 0.5 * d, n))
                    for p, d, n in zip(kept["position"], delta, (nx, ny))
                )
                kept["merged_sites"] = kept.get("merged_sites", 1) + 1
                break
        else:
            merged.append(core)
    return merged


def classify_vortex_lattice(problem, gap, *, tolerance=1e-6):
    """Name the vortex arrangement from exact symmetry, not from core fits.

    A state is invariant under at most one of the three half-cell magnetic
    translations when it holds two separate vortices per cell. The invariant
    translation is the vector joining the two vortices. ``tolerance`` bounds
    the relative symmetry residual for a positive identification.
    """
    residuals = {}
    for steps in HALF_CELL_TRANSLATIONS:
        try:
            translation = magnetic_translation(problem, steps)
        except ValueError as error:
            residuals[steps] = dict(unavailable=str(error))
            continue
        residuals[steps] = translation.symmetry_residual(gap)
    symmetric = [
        steps
        for steps, value in residuals.items()
        if value.get("relative_residual", np.inf) <= tolerance
    ]
    if len(symmetric) == 1:
        arrangement = _SYMMETRY_OF[symmetric[0]]
    elif len(symmetric) == 0:
        arrangement = "no_half_cell_symmetry"
    else:
        arrangement = "multiple_symmetries"
    cores = vortex_cores(problem, gap)
    separation = None
    if len(cores) == 2:
        shape = np.asarray(problem.geometry.shape, float)
        delta = np.asarray(cores[1]["position"]) - np.asarray(cores[0]["position"])
        delta = (delta + shape / 2) % shape - shape / 2
        separation = dict(
            vector=tuple(float(x) for x in delta),
            distance=float(np.hypot(*delta)),
            fraction_of_cell=tuple(float(x) for x in np.abs(delta) / shape),
        )
    return dict(
        arrangement=arrangement,
        symmetric_translation=symmetric[0] if len(symmetric) == 1 else None,
        equivalent_twist_shift=(
            magnetic_translation(problem, symmetric[0]).twist_shift
            if len(symmetric) == 1
            else None
        ),
        symmetry_residuals={str(k): v for k, v in residuals.items()},
        cores=cores,
        core_separation=separation,
        tolerance=float(tolerance),
    )


def arrangement_coefficients(problem, arrangement):
    """Theta-series coefficients selecting a vortex arrangement for flux +-1.

    Pass the result to ``tdgl.bdg.periodic_vortex_state(..., coefficients=...)``.
    ``chain`` reproduces the historical default exactly.
    """
    if abs(problem.magnetic.flux) != 1:
        raise ValueError("Arrangement presets are defined for flux +-1 h/e.")
    if arrangement not in ARRANGEMENT_COEFFICIENTS:
        raise ValueError(f"arrangement must be one of {tuple(ARRANGEMENT_COEFFICIENTS)}")
    return np.asarray(ARRANGEMENT_COEFFICIENTS[arrangement], complex)
