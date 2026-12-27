"""Deterministic selected-site resolvents for arbitrary microscopic lattices."""

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp

from .sparse import spectral_bounds


@dataclass(frozen=True)
class SparseSpectralConfig:
    tolerance: float = 1e-8
    max_moments: int = 65536
    block_size: int = 16
    memory_budget_bytes: int = 256 * 1024**2

    def __post_init__(self):
        if not np.isfinite(self.tolerance) or not 0 < self.tolerance < 1:
            raise ValueError("Spectral tolerance must lie in (0,1).")
        for name in ("max_moments", "block_size", "memory_budget_bytes"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")


def sparse_ldos(matrix, energies, broadening, *, sites=None, config=None):
    """Absolute per-spin LDOS, with Lorentzian width and bounded series tail.

    Only electron columns are probed. The zeroth moment is exactly one;
    neither window renormalization nor a supplementary damping kernel is used.
    Bounds refer to exact arithmetic; moment checks monitor floating error.
    """
    config = config or SparseSpectralConfig()
    matrix = sp.csr_matrix(matrix)
    n = matrix.shape[0] // 2
    if matrix.shape != (2 * n, 2 * n) or not n:
        raise ValueError("An even-dimensional square BdG matrix is required.")
    energies = np.asarray(energies)
    if (
        np.iscomplexobj(energies)
        or energies.ndim != 1
        or not len(energies)
        or not np.isfinite(energies).all()
    ):
        raise ValueError("energies must be a finite real vector.")
    if not np.isfinite(broadening) or broadening <= 0:
        raise ValueError("broadening must be positive.")
    sites = np.arange(n) if sites is None else np.asarray(sites)
    if (
        sites.ndim != 1
        or sites.dtype.kind not in "iu"
        or not len(sites)
        or np.any(sites < 0)
        or np.any(sites >= n)
        or len(np.unique(sites)) != len(sites)
    ):
        raise ValueError("sites must be unique in-range electron indices.")
    low, high = spectral_bounds(matrix)
    center, scale = (low + high) / 2, max(1.01 * (high - low) / 2, 1e-12)
    z = (energies + 1j * broadening - center) / scale
    root = np.sqrt(z - 1) * np.sqrt(z + 1)
    q = 1 / (z + root)
    modulus = abs(q)
    if np.any(modulus >= 1) or np.any(modulus <= 0) or not np.isfinite(q).all():
        raise ValueError("Unresolvable energy/broadening scale.")
    farthest = np.maximum(abs(energies - low), abs(energies - high))
    floor = broadening / (np.pi * (farthest**2 + broadening**2))
    target = np.minimum(config.tolerance, floor / 4)
    prefactor = 2 / (np.pi * scale * abs(root) * (1 - modulus))
    count = max(2, int(np.ceil(np.max(np.log(target / prefactor) / np.log(modulus)))))
    if count > config.max_moments:
        raise ValueError(
            f"Need {count} spectral moments; exceeds max_moments={config.max_moments}."
        )
    per_column = 5 * 16 * 2 * n + 8 * count
    block = min(
        config.block_size, len(sites), config.memory_budget_bytes // (2 * per_column)
    )
    if block < 1:
        raise ValueError("Spectral memory budget cannot hold one recurrence column.")
    energy_block = min(64, max(1, config.memory_budget_bytes // (6 * 16 * count)))
    scaled = (matrix - center * sp.eye(2 * n, format="csr")) / scale
    ldos = np.empty((len(energies), len(sites)))
    excess = imaginary = 0.0
    for start in range(0, len(sites), block):
        indices = sites[start : start + block]
        local = np.arange(len(indices))
        previous = np.zeros((2 * n, len(indices)), complex)
        previous[indices, local] = 1
        current = scaled @ previous
        moments = np.empty((count, len(indices)))
        moments[0], moments[1] = 1, current[indices, local].real
        for order in range(1, (count + 1) // 2):
            moments[2 * order] = 2 * np.sum(abs(current) ** 2, axis=0) - 1
            if 2 * order + 1 < count:
                following = 2 * (scaled @ current) - previous
                product = np.sum(current.conj() * following, axis=0)
                imaginary = max(imaginary, float(np.max(abs(2 * product.imag))))
                moments[2 * order + 1] = 2 * product.real - moments[1]
                previous, current = current, following
        excess = max(excess, float(np.max(abs(moments)) - 1))
        if not np.isfinite(moments).all() or excess > 1e-7:
            raise RuntimeError("Spectral recurrence lost its bounded-moment invariant.")
        for first in range(0, len(energies), energy_block):
            last = min(first + energy_block, len(energies))
            coefficients = -2 * np.imag(
                q[first:last, None] ** np.arange(count)[None, :]
                / (np.pi * scale * root[first:last, None])
            )
            coefficients[:, 0] *= 0.5
            ldos[first:last, start : start + len(indices)] = coefficients @ moments
    if not np.isfinite(ldos).all() or ldos.min() < -config.tolerance:
        raise RuntimeError("Nonfinite/negative spectral result despite tail bound.")
    return np.maximum(ldos, 0), {
        "method": "chebyshev",
        "moments": count,
        "absolute_ldos_tail_bound": float(np.max(prefactor * modulus**count)),
        "bound_scope": "exact arithmetic; floating-point refinement still required",
        "spectral_bounds": [low, high],
        "zeroth_moment_error": 0.0,
        "moment_bound_excess": excess,
        "moment_imaginary_residual": imaginary,
        "observed_sites": sites.tolist(),
        "recurrence_block_size": block,
        "principal_workspace_bytes": block * per_column + 3 * 16 * energy_block * count,
        "full_dense_matrix_allocated": False,
        "stochastic_trace": False,
    }
