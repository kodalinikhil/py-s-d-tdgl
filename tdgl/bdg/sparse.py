"""Deterministic finite-temperature Chebyshev equilibrium correlations.

This evaluates the Fermi density matrix on the diagonal and actual pairing
and hopping bonds by probing identity columns in bounded blocks. Neither a
full correlation matrix nor eigenvectors are allocated. The grand potential
uses the same Hamiltonian and temperature as the gap equation, with no LDOS
linewidth, spectral window, stochastic trace, or Jackson damping.

Gershgorin intervals enclose the spectrum. Polynomial interpolation error is
bounded analytically on a Bernstein ellipse in |Im(E)| <= pi*T/2; sampled
scalar errors are an additional check, not a claimed global bound. Those
analytic bounds describe exact arithmetic: floating-point recurrences remain
subject to roundoff and require dense/refinement validation. Zero temperature
is deliberately unsupported. Memory is linear in sites for fixed block size;
probing all sites still has quadratic total work on finite-range lattices.
No production-size resource/scaling benchmark is claimed by this module.
"""

from dataclasses import dataclass
import numbers

import numpy as np
from numpy.polynomial.chebyshev import chebval
from scipy.fft import dct
from scipy.special import expit
import scipy.sparse as sp

from .hamiltonian import hamiltonian, normal_matrix


@dataclass(frozen=True)
class SparseCorrelationConfig:
    """Minimum/adaptive polynomial work and explicit block memory policy.

    ``tolerance`` bounds absolute density and pairing errors and electronic
    energy error *per site* in the declared energy unit, before roundoff.
    Currents have a separate hopping-scaled error bound in the diagnostics.
    ``moments`` is a starting count; failure at ``max_moments`` is an error,
    never permission to silently accept an unconverged correlation function.
    """

    moments: int = 256
    max_moments: int = 16384
    tolerance: float = 1e-10
    block_size: int = 16
    memory_budget_bytes: int = 512 * 1024**2

    def __post_init__(self):
        for name in ("moments", "max_moments", "block_size", "memory_budget_bytes"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, numbers.Integral)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")
        if not 8 <= self.moments <= self.max_moments <= 262144:
            raise ValueError("Require 8 <= moments <= max_moments <= 262144.")
        if (
            isinstance(self.tolerance, (bool, np.bool_))
            or not isinstance(self.tolerance, numbers.Real)
            or not np.isfinite(self.tolerance)
            or not 0 < self.tolerance < 1
        ):
            raise ValueError("tolerance must be finite and between zero and one.")


def spectral_bounds(matrix):
    """Outward-padded Hermitian Gershgorin enclosure without dense conversion."""
    matrix = sp.csr_matrix(matrix)
    if matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A nonempty square Hamiltonian is required.")
    if not np.isfinite(matrix.data).all():
        raise ValueError("Hamiltonian entries must be finite.")
    difference = matrix - matrix.conjugate().T
    if np.max(np.abs(difference.data), initial=0) > 1e-12 * max(
        1, np.max(np.abs(matrix.data), initial=0)
    ):
        raise ValueError("Chebyshev correlations require a Hermitian Hamiltonian.")
    diagonal = matrix.diagonal().real
    radii = np.asarray(abs(matrix).sum(axis=1)).ravel() - np.abs(matrix.diagonal())
    low, high = float(np.min(diagonal - radii)), float(np.max(diagonal + radii))
    row_count = np.max(np.diff(matrix.indptr), initial=0)
    pad = 8 * (row_count + 1) * np.finfo(float).eps * max(1.0, abs(low), abs(high))
    return np.nextafter(low - pad, -np.inf), np.nextafter(high + pad, np.inf)


def _polynomial_plan(center, radius, temperature, config):
    # f(z)=1/(1+exp(z/T)) has |f(z)|<=1 inside this strip. For
    # g(z)=-T*log(1+exp(-z/T)), g'=f. A straight path from center
    # to the ellipse gives |g| <= |g(center)| + its semi-major axis.
    log_rho = float(np.arcsinh((np.pi * temperature / 2) / radius))
    log_rho_minus_one = (
        np.log(np.expm1(log_rho))
        if log_rho < 50
        else log_rho + np.log1p(-np.exp(-log_rho))
    )
    major = np.hypot(radius, np.pi * temperature / 2)
    g_bound = temperature * np.logaddexp(0, -center / temperature) + major
    moments = config.moments
    while True:
        samples = 2 * moments
        nodes = np.cos(np.pi * (np.arange(samples) + 0.5) / samples)
        energy = center + radius * nodes
        functions = np.array(
            (
                expit(-energy / temperature),
                -temperature * np.logaddexp(0, -energy / temperature),
            )
        )
        coefficients = dct(functions, type=2, axis=1) / samples
        coefficients[:, 0] *= 0.5
        # Chebyshev-root interpolation of degree samples-1 has error at most
        # 4*M*rho**(-(samples-1))/(rho-1). Truncating that interpolation
        # polynomial adds at most the l1 norm of discarded coefficients.
        log_bound = np.log(4.0) - (samples - 1) * log_rho - log_rho_minus_one
        interpolation = np.exp(min(log_bound, 700)) * np.array([1.0, g_bound])
        truncation = np.abs(coefficients[:, moments:]).sum(axis=1)
        analytical = interpolation + truncation
        approximation = coefficients[:, :moments]
        # A bounded independent scalar-grid check also catches coding and
        # arithmetic issues; it is explicitly not the interval certificate.
        check_x = np.linspace(-1, 1, min(4097, 4 * moments + 1))
        check_e = center + radius * check_x
        exact = (
            expit(-check_e / temperature),
            -temperature * np.logaddexp(0, -check_e / temperature),
        )
        sampled = np.array(
            [
                np.max(np.abs(chebval(check_x, c) - y))
                for c, y in zip(approximation, exact)
            ]
        )
        errors = np.maximum(analytical, sampled)
        # Both spin density and the energy per physical site have two Nambu
        # contributions; individual normalized pair expectations have one.
        observable_error = float(2 * np.max(errors))
        if np.isfinite(observable_error) and observable_error <= config.tolerance:
            return approximation, {
                "moments": moments,
                "coefficient_samples": samples,
                "fermi_polynomial_error_bound": float(analytical[0]),
                "energy_polynomial_error_bound": float(analytical[1]),
                "sampled_scalar_errors": sampled.tolist(),
                "numerical_error": observable_error,
                "density_error_bound": float(2 * analytical[0]),
                "pair_expectation_error_bound": float(analytical[0]),
                "electronic_energy_error_per_site_bound": float(2 * analytical[1]),
                "error_bound_scope": "analytic interpolation/truncation in exact arithmetic; excludes recurrence roundoff",
                "scalar_grid_check_is_global_bound": False,
                "bernstein_ellipse_log_radius": log_rho,
            }
        if moments >= config.max_moments:
            raise ValueError(
                f"Chebyshev correlation accuracy was not reached at max_moments={moments} "
                f"(estimated/bounded observable error {observable_error:.3g}, requested "
                f"{config.tolerance:.3g}); increase max_moments or temperature."
            )
        moments = min(2 * moments, config.max_moments)


def sparse_evaluate(problem, gap, twist=(0.0, 0.0), config=None):
    """Return selected correlations, density, electronic Omega, and currents.

    ``bond_currents`` is dOmega/d(alpha_b) for the phase of each canonical
    normal-state hopping bond, with the gap held fixed. Units are energy;
    physical charge/hbar is not applied. The electronic grand potential
    includes Tr(h(-twist)); the interaction condensation cost is added by the
    caller. Wrapped self-image currents include that trace's phase derivative.
    """
    if problem.pairing_cutoff is not None:
        raise NotImplementedError(
            "A normal-state pairing cutoff requires dense, bulk_dense, or dense_gpu "
            "correlations; the windowed pairing block is nonlocal."
        )
    config = config or SparseCorrelationConfig()
    if not isinstance(config, SparseCorrelationConfig):
        raise TypeError("config must be a SparseCorrelationConfig.")
    temperature = problem.temperature
    if temperature <= 0:
        raise ValueError(
            "Sparse Chebyshev equilibrium correlations require positive temperature; T=0 is uncertified."
        )
    matrix = hamiltonian(problem, gap, twist)
    n, size = problem.n_sites, matrix.shape[0]
    block_size = min(config.block_size, max(1, size // 2))
    workspace = 6 * size * block_size * np.dtype(complex).itemsize
    if workspace > config.memory_budget_bytes:
        raise ValueError(
            f"Chebyshev block workspace {workspace} bytes exceeds memory_budget_bytes; reduce block_size."
        )
    low, high = spectral_bounds(matrix)
    center, radius = (high + low) / 2, (high - low) / 2
    coefficients, diagnostics = _polynomial_plan(center, radius, temperature, config)
    scaled = (matrix - center * sp.eye(size, format="csr")) / radius
    diagonal = np.empty(size, complex)
    energy_trace = 0.0j
    pairs = np.zeros(len(problem.interaction.bonds), complex)
    electron_bonds = np.zeros(len(problem.geometry.bonds), complex)
    hole_bonds = np.zeros_like(electron_bonds)
    # At most two selected matrix entries per physical bond. Image
    # phases are differentiated before reducing, including wrapped self-bonds.
    pair_rows, pair_columns, pair_indices, pair_weights = [], [], [], []
    for index, bond in enumerate(problem.interaction.bonds):
        phase = np.exp(1j * np.asarray(twist) @ bond.image)
        pair_rows.append(bond.i)
        pair_columns.append(n + bond.j)
        pair_indices.append(index)
        pair_weights.append(-phase.conjugate() / (1 if bond.onsite else 2))
        if not bond.onsite:
            pair_rows.append(bond.j)
            pair_columns.append(n + bond.i)
            pair_indices.append(index)
            pair_weights.append(-problem.interaction.exchange_parity * phase / 2)
    pair_rows = np.asarray(pair_rows, int)
    pair_columns = np.asarray(pair_columns, int)
    pair_indices = np.asarray(pair_indices, int)
    pair_weights = np.asarray(pair_weights, complex)
    bond_i = np.array([b.i for b in problem.geometry.bonds], int)
    bond_j = np.array([b.j for b in problem.geometry.bonds], int)
    for start in range(0, size, block_size):
        columns = np.arange(start, min(start + block_size, size))
        local = np.arange(len(columns))
        previous = np.zeros((size, len(columns)), complex)
        previous[columns, local] = 1
        current = scaled @ previous
        fblock = coefficients[0, 0] * previous + coefficients[0, 1] * current
        gdiagonal = coefficients[1, 0] + coefficients[1, 1] * current[columns, local]
        for order in range(2, coefficients.shape[1]):
            following = 2 * (scaled @ current) - previous
            fblock += coefficients[0, order] * following
            gdiagonal += coefficients[1, order] * following[columns, local]
            previous, current = current, following
        diagonal[columns] = fblock[columns, local]
        energy_trace += np.sum(gdiagonal)
        selected = (pair_columns >= start) & (pair_columns < start + len(columns))
        np.add.at(
            pairs,
            pair_indices[selected],
            pair_weights[selected]
            * fblock[pair_rows[selected], pair_columns[selected] - start],
        )
        selected = (bond_i >= start) & (bond_i < start + len(columns))
        electron_bonds[selected] = fblock[bond_j[selected], bond_i[selected] - start]
        selected = (n + bond_i >= start) & (n + bond_i < start + len(columns))
        hole_bonds[selected] = fblock[
            n + bond_j[selected], n + bond_i[selected] - start
        ]
    density = (diagonal[:n] + 1 - diagonal[n:]).real
    currents = np.empty(len(problem.geometry.bonds))
    max_hopping = 0.0
    for index, bond in enumerate(problem.geometry.bonds):
        hopping = problem.model.bond_hopping(bond)
        link = -hopping * problem.magnetic.link(problem.geometry, bond)
        phase = np.exp(1j * np.asarray(twist) @ bond.image)
        hp, hm = link * phase, link * phase.conjugate()
        currents[index] = -2 * np.imag(
            hp * electron_bonds[index] + hm.conjugate() * hole_bonds[index]
        )
        if bond.i == bond.j:
            currents[index] -= 2 * np.imag(hm)
        max_hopping = max(max_hopping, abs(hopping))
    normal_trace = np.real(normal_matrix(problem, -np.asarray(twist)).diagonal().sum())
    diagnostics.update(
        method="deterministic_chebyshev",
        spectral_bounds=(low, high),
        spectral_bound_method="outward-padded Hermitian Gershgorin intervals",
        block_size=block_size,
        estimated_block_workspace_bytes=workspace,
        all_identity_columns_probed=True,
        stochastic_trace=False,
        full_correlation_matrix_allocated=False,
        electronic_grand_potential_error_bound=n
        * diagnostics["electronic_energy_error_per_site_bound"],
        bond_current_error_bound=4
        * max_hopping
        * diagnostics["fermi_polynomial_error_bound"],
        trace_imaginary_residual=float(abs(energy_trace.imag)),
        recurrence_roundoff_is_certified=False,
        production_scalability_validated=False,
    )
    if not (
        np.isfinite(pairs).all()
        and np.isfinite(density).all()
        and np.isfinite(currents).all()
        and np.isfinite(energy_trace)
    ):
        raise ValueError("Chebyshev recurrence produced nonfinite correlations.")
    return {
        "pair_expectations": pairs,
        "density": density,
        "electronic_grand_potential": float(normal_trace + energy_trace.real),
        "bond_currents": currents,
        "numerical_error": diagnostics["numerical_error"],
        "approximation": diagnostics,
    }
