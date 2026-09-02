"""Topology diagnostics for two-component magnetic-periodic states.

The functions in this module depend only on the two complex order-parameter
fields.  Consequently, they are invariant under a common (possibly local)
gauge transformation of both components.  Site and plaquette arrays use the
magnetic-periodic convention ``(ny, nx)`` and all finite differences wrap on
the rectangular torus.
"""

from __future__ import annotations

import numbers
from typing import Tuple

import numpy as np

DEFAULT_DENSITY_TOLERANCE = 1e-14
DEFAULT_SINGULAR_TOLERANCE = 1e-12


def _nonnegative_finite(name: str, value: float) -> float:
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, (bool, np.bool_))
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite nonnegative real number.")
    return float(value)


def _positive_finite(name: str, value: float) -> float:
    value = _nonnegative_finite(name, value)
    if value == 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _coerce_components(
    psi1: np.ndarray, psi2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    try:
        first = np.asarray(psi1, dtype=complex)
        second = np.asarray(psi2, dtype=complex)
    except (TypeError, ValueError) as exc:
        raise TypeError("psi1 and psi2 must be numeric arrays.") from exc
    if first.ndim != 2 or second.ndim != 2:
        raise ValueError("psi1 and psi2 must be two-dimensional site arrays.")
    if first.shape != second.shape:
        raise ValueError(
            f"psi1 and psi2 must have the same shape; got {first.shape} "
            f"and {second.shape}."
        )
    if first.shape[0] < 2 or first.shape[1] < 2:
        raise ValueError("psi1 and psi2 must contain at least 2 sites per axis.")
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        raise ValueError("psi1 and psi2 must contain only finite values.")
    return first, second


def _total_density(
    first: np.ndarray,
    second: np.ndarray,
    *,
    density_tolerance: float,
) -> np.ndarray:
    tolerance = _nonnegative_finite("density_tolerance", density_tolerance)
    density = np.abs(first) ** 2 + np.abs(second) ** 2
    if np.any(density <= tolerance):
        minimum = float(np.min(density))
        raise ValueError(
            "Two-component topology is undefined where the total condensate "
            f"density vanishes (minimum density {minimum:.6g}, tolerance "
            f"{tolerance:.6g})."
        )
    return density


def _coerce_pseudospin(spin: np.ndarray, *, spin_tolerance: float) -> np.ndarray:
    tolerance = _nonnegative_finite("spin_tolerance", spin_tolerance)
    raw = np.asarray(spin)
    if np.iscomplexobj(raw):
        raise TypeError("spin must be a real array.")
    try:
        values = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("spin must be a real numeric array.") from exc
    if values.ndim != 3 or values.shape[0] != 3:
        raise ValueError("spin must have shape (3, ny, nx).")
    if values.shape[1] < 2 or values.shape[2] < 2:
        raise ValueError("spin must contain at least 2 sites per axis.")
    if not np.all(np.isfinite(values)):
        raise ValueError("spin must contain only finite values.")
    norm = np.sqrt(np.sum(values**2, axis=0))
    if np.any(norm <= tolerance):
        raise ValueError("spin direction is undefined where its norm vanishes.")
    return values / norm[np.newaxis]


def relative_phase(
    psi1: np.ndarray,
    psi2: np.ndarray,
    *,
    zero_tolerance: float = 0.0,
) -> np.ndarray:
    r"""Return the gauge-invariant phase ``arg(psi2 * conj(psi1))``.

    Values are wrapped to ``[-pi, pi]``.  A relative phase is undefined where
    either component vanishes, so those sites are returned as ``nan``.  The
    optional ``zero_tolerance`` applies to component amplitudes and can mask
    numerically negligible components as well as exact zeros.
    """
    first, second = _coerce_components(psi1, psi2)
    tolerance = _nonnegative_finite("zero_tolerance", zero_tolerance)
    phase = np.angle(second * np.conj(first))
    undefined = (np.abs(first) <= tolerance) | (np.abs(second) <= tolerance)
    if np.any(undefined):
        phase = phase.copy()
        phase[undefined] = np.nan
    return phase


def chirality(
    psi1: np.ndarray,
    psi2: np.ndarray,
    *,
    normalized: bool = True,
    density_tolerance: float = DEFAULT_DENSITY_TOLERANCE,
) -> np.ndarray:
    r"""Return the local two-component chirality.

    The unnormalized convention is

    ``2 * imag(conj(psi1) * psi2)``.

    By default this is divided by ``|psi1|**2 + |psi2|**2``.  The normalized
    chirality is the y component of :func:`pseudospin`, lies in ``[-1, 1]``,
    and is undefined when the total condensate density vanishes.
    """
    if not isinstance(normalized, (bool, np.bool_)):
        raise TypeError("normalized must be a boolean.")
    first, second = _coerce_components(psi1, psi2)
    result = 2 * np.imag(np.conj(first) * second)
    if not normalized:
        return result
    density = _total_density(first, second, density_tolerance=density_tolerance)
    return result / density


def pseudospin(
    psi1: np.ndarray,
    psi2: np.ndarray,
    *,
    density_tolerance: float = DEFAULT_DENSITY_TOLERANCE,
) -> np.ndarray:
    r"""Return ``Psi^dagger sigma Psi / (Psi^dagger Psi)``.

    Here ``Psi = (psi1, psi2)`` and the result has shape ``(3, ny, nx)``:

    ``n_x = 2 Re(psi1* psi2) / rho``

    ``n_y = 2 Im(psi1* psi2) / rho``

    ``n_z = (|psi1|**2 - |psi2|**2) / rho``

    where ``rho = |psi1|**2 + |psi2|**2``.  These Pauli-matrix and x-y
    orientation conventions fix the sign reported for the topological charge.
    """
    first, second = _coerce_components(psi1, psi2)
    density = _total_density(first, second, density_tolerance=density_tolerance)
    overlap = np.conj(first) * second
    return np.stack(
        [
            2 * np.real(overlap) / density,
            2 * np.imag(overlap) / density,
            (np.abs(first) ** 2 - np.abs(second) ** 2) / density,
        ]
    )


def smooth_topological_charge_density(
    spin: np.ndarray,
    *,
    hx: float = 1.0,
    hy: float = 1.0,
    spin_tolerance: float = DEFAULT_DENSITY_TOLERANCE,
) -> np.ndarray:
    r"""Return a smooth site-centered topological charge density.

    Periodic centered differences approximate

    ``n dot (partial_x n cross partial_y n) / (4 pi)``.

    The result is a density per unit x-y area.  Its Riemann-sum integral is
    therefore ``density.sum() * hx * hy``.  For integer classification on a
    finite grid, prefer :func:`solid_angle_topological_charge`.
    """
    hx = _positive_finite("hx", hx)
    hy = _positive_finite("hy", hy)
    unit_spin = _coerce_pseudospin(spin, spin_tolerance=spin_tolerance)
    derivative_x = (np.roll(unit_spin, -1, axis=2) - np.roll(unit_spin, 1, axis=2)) / (
        2 * hx
    )
    derivative_y = (np.roll(unit_spin, -1, axis=1) - np.roll(unit_spin, 1, axis=1)) / (
        2 * hy
    )
    cross = np.stack(
        [
            derivative_x[1] * derivative_y[2] - derivative_x[2] * derivative_y[1],
            derivative_x[2] * derivative_y[0] - derivative_x[0] * derivative_y[2],
            derivative_x[0] * derivative_y[1] - derivative_x[1] * derivative_y[0],
        ]
    )
    return np.sum(unit_spin * cross, axis=0) / (4 * np.pi)


def _oriented_solid_angle(
    first: np.ndarray,
    second: np.ndarray,
    third: np.ndarray,
    *,
    singular_tolerance: float,
) -> np.ndarray:
    cross = np.stack(
        [
            second[1] * third[2] - second[2] * third[1],
            second[2] * third[0] - second[0] * third[2],
            second[0] * third[1] - second[1] * third[0],
        ]
    )
    numerator = np.sum(first * cross, axis=0)
    denominator = 1 + np.sum(first * second, axis=0)
    denominator += np.sum(second * third, axis=0)
    denominator += np.sum(third * first, axis=0)
    if np.any(np.hypot(numerator, denominator) <= singular_tolerance):
        raise ValueError(
            "Solid-angle topological charge is undefined for a singular "
            "triangle (typically an antipodal neighboring spin pair)."
        )
    return 2 * np.arctan2(numerator, denominator)


def solid_angle_topological_charge_density(
    spin: np.ndarray,
    *,
    spin_tolerance: float = DEFAULT_DENSITY_TOLERANCE,
    singular_tolerance: float = DEFAULT_SINGULAR_TOLERANCE,
) -> np.ndarray:
    r"""Return dimensionless topological charge on each periodic plaquette.

    Every plaquette is split along its lower-left to upper-right diagonal.  The
    oriented solid angles of the two spherical triangles are divided by
    ``4*pi``.  Summing the returned array gives the robust lattice charge.
    """
    singular_tolerance = _nonnegative_finite("singular_tolerance", singular_tolerance)
    unit_spin = _coerce_pseudospin(spin, spin_tolerance=spin_tolerance)

    lower_left = unit_spin
    lower_right = np.roll(unit_spin, -1, axis=2)
    upper_left = np.roll(unit_spin, -1, axis=1)
    upper_right = np.roll(lower_right, -1, axis=1)
    first_triangle = _oriented_solid_angle(
        lower_left,
        lower_right,
        upper_right,
        singular_tolerance=singular_tolerance,
    )
    second_triangle = _oriented_solid_angle(
        lower_left,
        upper_right,
        upper_left,
        singular_tolerance=singular_tolerance,
    )
    return (first_triangle + second_triangle) / (4 * np.pi)


def solid_angle_topological_charge(
    spin: np.ndarray,
    *,
    spin_tolerance: float = DEFAULT_DENSITY_TOLERANCE,
    singular_tolerance: float = DEFAULT_SINGULAR_TOLERANCE,
) -> float:
    """Return the integrated solid-angle charge on the periodic torus."""
    density = solid_angle_topological_charge_density(
        spin,
        spin_tolerance=spin_tolerance,
        singular_tolerance=singular_tolerance,
    )
    return float(np.sum(density))


def topological_charge(
    psi1: np.ndarray,
    psi2: np.ndarray,
    *,
    density_tolerance: float = DEFAULT_DENSITY_TOLERANCE,
    singular_tolerance: float = DEFAULT_SINGULAR_TOLERANCE,
) -> float:
    """Return the robust lattice charge of a two-component order parameter."""
    spin = pseudospin(psi1, psi2, density_tolerance=density_tolerance)
    return solid_angle_topological_charge(
        spin,
        spin_tolerance=density_tolerance,
        singular_tolerance=singular_tolerance,
    )


__all__ = [
    "chirality",
    "pseudospin",
    "relative_phase",
    "smooth_topological_charge_density",
    "solid_angle_topological_charge",
    "solid_angle_topological_charge_density",
    "topological_charge",
]
