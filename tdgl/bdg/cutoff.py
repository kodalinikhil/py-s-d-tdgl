"""Variational pairing window in the normal-state electron and hole bases.

Write W+ = w(h(k)) and W− = w(h(−k)*) in the reduced Nambu basis.
The physical pairing block is W+ D W−. The adjoint of this linear map is
itself, so differentiation of the electronic grand potential pulls the
anomalous density back with the same two windows. Bond currents also include
the dependence of both windows on the normal hopping phases.
"""

import numpy as np


def _adjoint(matrix):
    return matrix.conj().swapaxes(-2, -1)


class NormalWindow:
    """Spectral window and its self-adjoint Fréchet derivative, optionally batched."""

    def __init__(self, normal, cutoff, xp=np, *, normal_energy_shift=0.0):
        self.xp = xp
        self.width = cutoff["width"]
        if normal.shape[-1] == 1:
            self.energies = normal[..., 0, :].real
            self.vectors = None
        else:
            self.energies, self.vectors = xp.linalg.eigh(normal)
        # A canonical density solve varies only the chemical potential in H.
        # The normal spectrum used by the interaction stays referenced to the
        # declared window chemical potential.
        if normal_energy_shift:
            self.energies = self.energies + normal_energy_shift
        # Smooth even window w(e) = s((E - e)/sigma) s((E + e)/sigma), with s the
        # logistic function. It is analytic in e (no cusp at the Fermi level), so
        # currents and every other first derivative are continuous when a normal
        # level crosses zero. Away from e ~ 0 and for E >> sigma it equals the
        # one-sided logistic in |e|. Its uniform form factor in the pairing block
        # is w^2 (W+ D W-), whose half-weight point lies near |e| = E - 0.88 sigma.
        upper = (cutoff["energy"] - self.energies) / self.width
        lower = (cutoff["energy"] + self.energies) / self.width
        self.upper = xp.exp(-xp.logaddexp(0.0, -upper))
        self.lower = xp.exp(-xp.logaddexp(0.0, -lower))
        self.weights = xp.exp(-xp.logaddexp(0.0, -upper) - xp.logaddexp(0.0, -lower))
        if self.vectors is None:
            self.matrix = self.weights[..., None]
        else:
            self.matrix = (self.vectors * self.weights[..., None, :]) @ _adjoint(
                self.vectors
            )

    def derivative(self, direction):
        """Apply the Hermitian matrix-function derivative in its eigenbasis.

        Daleckii-Krein divided differences (w(e_i) - w(e_j))/(e_i - e_j). The
        window is analytic, w'(e) = w (s_upper - s_lower)/sigma, which vanishes
        at e = 0. Coincident and near-coincident eigenvalues (within 1e-5 sigma,
        including degenerate eigenspaces) use the midpoint of the two analytic
        slopes, avoiding subtractive cancellation; its error is O(de^2 w''').
        """
        xp = self.xp
        e, w = self.energies, self.weights
        slopes = w * (self.upper - self.lower) / self.width
        if self.vectors is None:
            return slopes[..., None] * direction
        energy_difference = e[..., :, None] - e[..., None, :]
        weight_difference = w[..., :, None] - w[..., None, :]
        near = xp.abs(energy_difference) <= 1e-5 * self.width
        divided = xp.where(
            near,
            (slopes[..., :, None] + slopes[..., None, :]) * 0.5,
            weight_difference / xp.where(near, 1.0, energy_difference),
        )
        adjoint = _adjoint(self.vectors)
        derivative = (adjoint @ direction @ self.vectors) * divided
        return self.vectors @ derivative @ adjoint


class WindowedPairing:
    """Window assembly and thermodynamic pullbacks shared by the dense backends."""

    def __init__(
        self,
        normal,
        opposite_normal,
        pairing,
        cutoff,
        xp=np,
        *,
        normal_energy_shift=0.0
    ):
        self.electron = NormalWindow(
            normal, cutoff, xp, normal_energy_shift=normal_energy_shift
        )
        self.hole = NormalWindow(
            opposite_normal.conj(), cutoff, xp, normal_energy_shift=normal_energy_shift
        )
        self.bare = pairing
        self.block = None if pairing is None else self.apply(pairing)

    def apply(self, matrix):
        return self.electron.matrix @ matrix @ self.hole.matrix

    def current_blocks(self, occupation):
        """Effective normal-block derivatives for the link-phase currents."""
        n = self.bare.shape[-1]
        cross = occupation[..., :n, n:]
        left = cross @ _adjoint(self.bare @ self.hole.matrix)
        right = _adjoint(self.electron.matrix @ self.bare) @ cross
        # The lower BdG block is -h(-k)*, giving the opposite sign for
        # the correction to its occupation in the standard current formula.
        return (
            occupation[..., :n, :n] + self.electron.derivative(left + _adjoint(left)),
            occupation[..., n:, n:] - self.hole.derivative(right + _adjoint(right)),
        )


def real_space_window(problem, bare_pairing, twist):
    """Build both normal blocks once for a given twist and gap."""
    from .hamiltonian import normal_matrix

    normal = normal_matrix(problem, twist)
    opposite = normal_matrix(problem, -np.asarray(twist))
    window = WindowedPairing(
        normal.toarray(),
        opposite.toarray(),
        None if bare_pairing is None else bare_pairing.toarray(),
        problem.pairing_cutoff,
        normal_energy_shift=problem.pairing_window_offset,
    )
    return normal, opposite, window


def dense_cutoff_evaluate(problem, gap, *, twist, config):
    from .hamiltonian import (
        _bare_pairing_matrix,
        _bond_pairing_expectations,
        assemble_blocks,
    )
    from .solvers import dense_correlations

    config.check(problem.n_sites, pairing_cutoff=True)
    bare = _bare_pairing_matrix(problem, gap, twist)
    normal, opposite, window = real_space_window(problem, bare, twist)
    result = dense_correlations(
        assemble_blocks(normal, window.block, hole_normal=opposite),
        problem.temperature,
        normal_trace=opposite.diagonal().sum(),
        config=config,
    )
    pairs = _bond_pairing_expectations(problem, window.apply(result.anomalous), twist)
    electron, hole = window.current_blocks(result.occupation)
    currents = np.empty(len(problem.geometry.bonds))
    for i, bond in enumerate(problem.geometry.bonds):
        link = -problem.model.bond_hopping(bond) * problem.magnetic.link(
            problem.geometry, bond
        )
        phase = np.exp(1j * np.asarray(twist) @ bond.image)
        hp, hm = link * phase, link * phase.conjugate()
        currents[i] = -2 * np.imag(
            hp * electron[bond.j, bond.i] + hm.conjugate() * hole[bond.j, bond.i]
        )
        if bond.i == bond.j:
            currents[i] -= 2 * np.imag(hm)
    return dict(
        pair_expectations=pairs,
        density=result.density,
        electronic_grand_potential=result.electronic_grand_potential,
        eigenpair_residual=result.eigensystem.residual,
        bond_currents=currents,
        numerical_error=0.0,
        approximation={"method": "dense", "pairing_window": "normal_state"},
    )
