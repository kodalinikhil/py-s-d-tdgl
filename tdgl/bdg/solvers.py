"""Complete reduced-spin eigensystems and equilibrium correlations.

The Nambu basis is (c_up, c_down^dagger).  For D in the upper-right
block, the positive anomalous quantity entering D = g F is -f(H)_eh.
All energies, including k_B T, use the problem's declared energy unit.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.special import expit


@dataclass(frozen=True)
class DenseSolverConfig:
    """Conservative allocation guard; the estimate includes working copies."""

    max_sites: int = 1024
    memory_budget_bytes: int = 1024**3

    def __post_init__(self):
        for name in ("max_sites", "memory_budget_bytes"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")

    def check(self, num_sites, *, pairing_cutoff=False):
        estimate = 6 * 16 * (2 * num_sites) ** 2
        if pairing_cutoff:
            # Two normal eigensystems, windows, bare block and work arrays
            # for the window derivatives during link-current evaluation.
            estimate += 16 * 16 * num_sites**2
        if num_sites > self.max_sites or estimate > self.memory_budget_bytes:
            raise ValueError(
                f"Dense solve of {num_sites} sites exceeds the explicit resource policy "
                f"(estimated matrix workspace {estimate} bytes). Run a resource pilot "
                "before increasing max_sites and memory_budget_bytes."
            )
        return estimate


@dataclass
class Eigensystem:
    energies: np.ndarray
    vectors: np.ndarray
    residual: float


@dataclass
class Correlations:
    anomalous: np.ndarray
    density: np.ndarray
    occupation: np.ndarray
    electronic_grand_potential: float
    eigensystem: Eigensystem


def diagonalize(matrix, config=None):
    """Diagonalize the full Hermitian matrix, preserving electron weights."""
    config = config or DenseSolverConfig()
    if (
        len(matrix.shape) != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] % 2
    ):
        raise ValueError("A square, even-dimensional BdG matrix is required.")
    config.check(matrix.shape[0] // 2)
    array = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    if not np.all(np.isfinite(array)) or not np.allclose(
        array, array.conj().T, atol=1e-12, rtol=1e-12
    ):
        raise ValueError("BdG matrix must be finite and Hermitian.")
    values, vectors = eigh(array, check_finite=False, driver="evd")
    # A few representative columns suffice for a solve diagnostic; the tests
    # independently check complete small eigensystems and analytic limits.
    selection = np.unique(
        np.linspace(0, len(values) - 1, min(7, len(values))).astype(int)
    )
    residual = np.max(
        np.abs(
            array @ vectors[:, selection] - vectors[:, selection] * values[selection]
        )
    )
    return Eigensystem(values, vectors, float(residual))


def dense_correlations(matrix, temperature, *, normal_trace=0.0, config=None):
    """Normal/anomalous density matrix and fermionic grand potential.

    Omega_el = Tr h - T sum_n log(1 + exp(-E_n/T)). Both signs of the
    complete reduced-spin spectrum occur once; no extra spin factor is
    applied to this expression. Density includes both spins. Hartree terms
    are excluded. This counting supports both singlet and fixed-dz spinful
    triplet blocks, not a single-species spinless model. The zero-temperature
    Fermi value at E=0 is one half.
    """
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative.")
    eig = diagonalize(matrix, config)
    n = len(eig.energies) // 2
    if temperature:
        f = expit(-eig.energies / temperature)
        thermal = -temperature * np.logaddexp(0, -eig.energies / temperature).sum()
    else:
        f = np.where(eig.energies < 0, 1.0, np.where(eig.energies > 0, 0.0, 0.5))
        thermal = np.minimum(eig.energies, 0).sum()
    occupation = (eig.vectors * f) @ eig.vectors.conj().T
    diagonal = np.real(np.diag(occupation))
    return Correlations(
        anomalous=-occupation[:n, n:],
        density=diagonal[:n] + 1 - diagonal[n:],
        occupation=occupation,
        electronic_grand_potential=float(np.real(normal_trace) + thermal),
        eigensystem=eig,
    )


def electron_ldos(eigensystem, energies, broadening):
    """Absolute LDOS per physical site and spin, shape (energy, site)."""
    energies = np.asarray(energies, dtype=float)
    if energies.ndim != 1 or not len(energies) or not np.all(np.isfinite(energies)):
        raise ValueError("energies must be a finite one-dimensional array.")
    if not np.isfinite(broadening) or broadening <= 0:
        raise ValueError("broadening must be finite and positive.")
    n = len(eigensystem.energies) // 2
    weights = np.abs(eigensystem.vectors[:n]) ** 2
    result = np.empty((len(energies), n))
    for start in range(0, len(energies), 128):
        distance = energies[start : start + 128, None] - eigensystem.energies
        result[start : start + 128] = (
            broadening / (np.pi * (distance**2 + broadening**2))
        ) @ weights.T
    return result
