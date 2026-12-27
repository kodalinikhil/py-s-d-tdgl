"""Square-lattice pairing kernels in the canonical undirected bond layout.

The site-frame map D sends a canonical gap to its four directed values,
multiplying by U_ij at i and parity*conj(U_ij) at j. In either direction
the result transforms with exp(2i chi_site). Thus D† V D is gauge covariant
for any Hermitian site-local channel coupling V. Each physical bond has two
ends (even an image bond folded onto one site), so K = D† V D / 2. Missing
directions on open boundaries contribute zero. No Bloch twist enters K:
the variational bond field is shared across all electronic twists.

The electronic differential is -2 Re[(delta Delta)† M F]. Since K only
mixes bonds within a shell, it commutes with the bond-counting metric M
and is Hermitian in that metric. On range(K), the interaction cost is
Delta† M K⁺ Delta. Its differential cancels the electronic differential
for every allowed variation iff Delta = K F, including signed strengths.
"""

from functools import cached_property

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr, splu

from .magnetic import MagneticField


def _site_channels(shell, sector, channels):
    """Channel names, four directed coefficients and squared normalization."""
    even = ((1, 1, 1, 1), (1, 1, -1, -1))
    odd = ((1, -1, 0, 0), (0, 0, 1, -1))
    if sector == "triplet_dz":
        names = ("even", "even", "px", "py")
    else:
        names = ("s", "d" if shell == "nearest" else "dxy", "odd", "odd")
    return [
        (channels[name], coeff, norm)
        for name, coeff, norm in zip(names, even + odd, (4, 4, 2, 2))
    ]


def channel_operators(interaction, magnetic):
    n, m = interaction.geometry.n_sites, interaction.n_bonds
    magnetic = magnetic if magnetic is not None else MagneticField()
    shell_maps = {
        "nearest": interaction.nearest_channels,
        "diagonal": interaction.diagonal_channels,
    }
    diagonal = np.zeros(m)
    # The all-equal channel case is the identity exactly, including at
    # boundaries. It needs neither Peierls links nor a numerical inverse.
    directed = {}
    for idx, bond in enumerate(interaction.bonds):
        channels = shell_maps.get(bond.shell)
        if channels is None:
            diagonal[idx] = getattr(interaction, bond.shell)
            continue
        if len(set(channels.values())) == 1:
            diagonal[idx] = next(iter(channels.values()))
            continue
        rows, cols, phases = directed.setdefault(bond.shell, ([], [], []))
        # Use primitive-cell coordinates so changing the spacing cannot
        # change the channel labels. The diagonal axes are (1,1) and (1,-1).
        displacement = (
            interaction.geometry.cells[bond.j]
            - interaction.geometry.cells[bond.i]
            + np.array(bond.image) * interaction.geometry.shape
        )
        x, y = displacement
        axis = (0 if x else 2) if bond.shell == "nearest" else (0 if x == y else 2)
        direction = axis + int((x if x else y) < 0)
        link = magnetic.link(interaction.geometry, bond)
        rows.extend((4 * bond.i + direction, 4 * bond.j + (direction ^ 1)))
        cols.extend((idx, idx))
        phases.extend((link, interaction.exchange_parity * link.conjugate()))
    current_terms = []
    geometry_index = {b: i for i, b in enumerate(interaction.geometry.bonds)}
    matrix = sp.diags(diagonal, shape=(m, m), dtype=complex, format="csr")
    for shell, (rows, cols, phases) in directed.items():
        d = sp.csr_matrix((phases, (rows, cols)), shape=(4 * n, m))
        site = np.zeros((4, 4))
        for strength, coeff, norm in _site_channels(
            shell, interaction.pairing_sector, shell_maps[shell]
        ):
            site += (strength / (2 * norm)) * np.outer(coeff, coeff)
        # Sparse multiplication sums both ends of self-image bonds.
        coupling = sp.kron(sp.eye(n), site, format="csr")
        matrix += d.getH() @ (coupling @ d)
        # Retain the directed derivative before folding i and j. For a
        # self-image bond both ends contribute to the same physical current.
        oriented = np.asarray(phases)
        oriented[::2] *= 1j
        oriented[1::2] *= -1j
        ids = [geometry_index[interaction.bonds[k]] for k in cols[::2]]
        current_terms.append(
            (d, coupling, np.asarray(rows), np.asarray(cols), oriented, ids)
        )
    matrix = ((matrix + matrix.getH()) * 0.5).tocsr()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.setflags(write=False)
    return matrix, tuple(current_terms)


def cost_currents(interaction, inverse, excluded, terms):
    """Interaction-dependent contribution to canonical Peierls currents.

    Write x=K⁺ Delta, P=K K⁺ and Q=I-P. Along a constant-rank branch we
    transport Delta into the new range as P(a) Delta. Then dDelta=Q dK x
    and dC=-x† M dK x. The moving gap also changes the electronic energy by
    -2 Re[(QF)† M dK x]; at self-consistency both terms give -F† M dK F.
    Each nonlocal shell has M=2. The two ends have opposite link derivatives.
    At a rank-changing link value this returns the local constant-rank
    expression; a two-sided derivative across ranks need not exist.
    """
    current = np.zeros(len(interaction.geometry.bonds))
    for d, coupling, rows, cols, derivative, ids in terms:
        field = coupling @ (d @ inverse)
        d_inverse = derivative * inverse[cols]
        derivative_terms = d_inverse.conj() * field[rows]
        if excluded is not None:
            excluded_field = coupling @ (d @ excluded)
            derivative_terms += (derivative * excluded[cols]).conj() * field[
                rows
            ] + d_inverse.conj() * excluded_field[rows]
        contributions = -4 * derivative_terms.real
        current[ids] = contributions[::2] + contributions[1::2]
    return current


class KernelRange:
    """Invert each independent shell at its own scale, including scalar shells."""

    def __init__(self, interaction):
        self.blocks = []
        self.full_range = True
        shells = {}
        for k, bond in enumerate(interaction.bonds):
            shells.setdefault(bond.shell, []).append(k)
        for shell, indices in shells.items():
            channels = getattr(interaction, shell + "_channels", None)
            full = (
                channels is None
                or min(channels.values()) > 0
                or max(channels.values()) < 0
            )
            indices = np.asarray(indices)
            matrix = interaction.kernel[indices, :][:, indices]
            self.blocks.append((indices, _ShellInverse(matrix, full)))
            self.full_range &= full

    def inverse_and_projection(self, gap, *, require_range=False):
        inverse, projected = np.empty_like(gap), np.empty_like(gap)
        for indices, block in self.blocks:
            inverse[indices], projected[indices] = block.inverse_and_projection(
                gap[indices]
            )
            if require_range and np.linalg.norm(gap[indices] - projected[indices]) > (
                1e-10 * np.linalg.norm(gap[indices])
            ):
                raise ValueError(
                    "gap outside the range of the pairing channel kernel; "
                    "project the seed with interaction.constrain"
                )
        return inverse, projected


class _ShellInverse:
    """Inverse on one shell's physical range; large cells use sparse storage."""

    def __init__(self, matrix, full):
        self.kernel = matrix
        self.diagonal = matrix.diagonal().real
        self.is_diagonal = (matrix - sp.diags(self.diagonal)).nnz == 0
        # For channels of one strict sign, D†D=2I guarantees full rank.
        self.full_range = full

    @cached_property
    def _factor(self):
        return splu(self.kernel.tocsc())

    @cached_property
    def _eigenspace(self):
        values, vecs = np.linalg.eigh(self.kernel.toarray())
        tol = np.finfo(float).eps * len(values) * np.max(np.abs(values))
        keep = np.abs(values) > tol
        return values[keep], vecs[:, keep]

    def inverse_and_projection(self, gap):
        """Return K⁺gap and K K⁺gap; both have the canonical bond layout."""
        if self.is_diagonal:
            keep = self.diagonal != 0
            inverse = np.zeros_like(gap)
            inverse[keep] = gap[keep] / self.diagonal[keep]
            return inverse, np.where(keep, gap, 0)
        if self.full_range:
            return self._factor.solve(gap), gap
        if len(gap) <= 384:
            values, vecs = self._eigenspace
            coeff = vecs.conj().T @ gap
            return vecs @ (coeff / values), vecs @ coeff
        # Starting from zero, least squares selects the minimum-norm inverse.
        # LSMR stop 1/2 means the backward error / normal residual converged;
        # 4/5 are the corresponding machine-precision limits.
        inverse, status, *_ = lsmr(
            self.kernel, gap, atol=2e-14, btol=2e-14, conlim=0, maxiter=8 * len(gap)
        )
        if status not in (0, 1, 2, 4, 5):
            raise ValueError(
                f"pairing kernel pseudoinverse did not converge (LSMR {status})"
            )
        return inverse, self.kernel @ inverse
