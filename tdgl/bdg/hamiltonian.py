"""Sparse reduced-spin assembly in (c_up(k), c_down†(-k)) order.

A unique offsite bond contributes both orientations with the declared exchange
parity (+1 singlet, -1 fixed-dz triplet). Bond gaps are
folded amplitudes: physical Delta(i,j+image) times the inverse electron
magnetic boundary transition at j. Consequently Delta(k)=parity*Delta(-k).T,
including magnetic seams; the hole normal block is -h(-k)*. Electron spectral
weights from this 2N basis are per site per spin.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp


def _twist(problem, twist):
    if np.iscomplexobj(twist):
        raise ValueError("twist must be real")
    twist = np.asarray(twist, dtype=float)
    if twist.shape != (2,) or not np.isfinite(twist).all():
        raise ValueError("twist must be two finite boundary angles in radians")
    if any(twist[k] != 0 and problem.geometry.boundary[k] == "open" for k in range(2)):
        raise ValueError("twists require periodic boundaries")
    return twist


def assemble_blocks(normal, pairing, *, hole_normal=None):
    """Shared assembly primitive also used by the legacy square adapter."""
    normal, pairing = sp.csr_matrix(normal), sp.csr_matrix(pairing)
    hole_normal = normal if hole_normal is None else sp.csr_matrix(hole_normal)
    if (
        normal.shape[0] != normal.shape[1]
        or pairing.shape != normal.shape
        or hole_normal.shape != normal.shape
    ):
        raise ValueError(
            "normal, pairing and hole-normal blocks must be equally sized square matrices"
        )
    matrix = sp.bmat(
        [[normal, pairing], [pairing.conjugate().T, -hole_normal.conjugate()]],
        format="csr",
    )
    matrix.eliminate_zeros()
    return matrix


def normal_matrix(problem, twist=(0.0, 0.0)):
    twist = _twist(problem, twist)
    n = problem.geometry.n_sites
    rows, columns = list(range(n)), list(range(n))
    values = list(problem.disorder - problem.model.chemical_potential)
    for bond in problem.geometry.bonds:
        hopping = problem.model.bond_hopping(bond)
        if hopping == 0:
            continue
        term = (
            -hopping
            * problem.magnetic.link(problem.geometry, bond)
            * np.exp(1j * twist @ bond.image)
        )
        rows.extend((bond.i, bond.j))
        columns.extend((bond.j, bond.i))
        values.extend((term, term.conjugate()))
    return sp.coo_matrix((values, (rows, columns)), shape=(n, n), dtype=complex).tocsr()


def _bare_pairing_matrix(problem, gap, twist):
    twist = _twist(problem, twist)
    gap = problem.interaction.validate_gap(gap)
    rows, columns, values = [], [], []
    for amplitude, bond in zip(gap, problem.interaction.bonds):
        phase = np.exp(1j * twist @ bond.image)
        rows.append(bond.i)
        columns.append(bond.j)
        values.append(amplitude * phase)
        if not bond.onsite:
            rows.append(bond.j)
            columns.append(bond.i)
            values.append(
                problem.interaction.exchange_parity * amplitude * phase.conjugate()
            )
    n = problem.geometry.n_sites
    return sp.coo_matrix((values, (rows, columns)), shape=(n, n), dtype=complex).tocsr()


def pairing_matrix(problem, gap, twist=(0.0, 0.0)):
    """Physical upper-right block, including the normal-state window if set."""
    bare = _bare_pairing_matrix(problem, gap, twist)
    if problem.pairing_cutoff is not None:
        from .cutoff import real_space_window

        _, _, window = real_space_window(problem, bare, twist)
        return sp.csr_matrix(window.block)
    return bare


def pairing_basis_matrices(problem, twist=(0.0, 0.0)):
    """Sparse derivative matrices dDelta(k)/dDelta_b, for independent checks."""
    twist = _twist(problem, twist)
    n = problem.geometry.n_sites
    matrices = []
    for bond in problem.interaction.bonds:
        phase = np.exp(1j * twist @ bond.image)
        rows, columns, values = [bond.i], [bond.j], [phase]
        if not bond.onsite:
            rows.append(bond.j)
            columns.append(bond.i)
            values.append(problem.interaction.exchange_parity * phase.conjugate())
        matrices.append(sp.coo_matrix((values, (rows, columns)), shape=(n, n)).tocsr())
    if problem.pairing_cutoff is not None:
        from .cutoff import real_space_window

        _, _, window = real_space_window(problem, None, twist)
        return tuple(sp.csr_matrix(window.apply(b.toarray())) for b in matrices)
    return tuple(matrices)


def pairing_expectations(problem, anomalous, twist=(0.0, 0.0)):
    """Metric-normalized derivative pullback; no L*N*N dense allocation."""
    if problem.pairing_cutoff is not None:
        from .cutoff import real_space_window

        _, _, window = real_space_window(problem, None, twist)
        anomalous = window.apply(anomalous)
    return _bond_pairing_expectations(problem, anomalous, twist)


def _bond_pairing_expectations(problem, anomalous, twist):
    twist = _twist(problem, twist)
    anomalous = np.asarray(anomalous, dtype=complex)
    if (
        anomalous.shape != (problem.geometry.n_sites,) * 2
        or not np.isfinite(anomalous).all()
    ):
        raise ValueError("anomalous correlation must be a finite site by site matrix")
    result = np.empty(len(problem.interaction.bonds), dtype=complex)
    for k, bond in enumerate(problem.interaction.bonds):
        phase = np.exp(1j * twist @ bond.image)
        value = phase.conjugate() * anomalous[bond.i, bond.j]
        if not bond.onsite:
            value += (
                problem.interaction.exchange_parity * phase * anomalous[bond.j, bond.i]
            )
            value /= 2
        result[k] = value
    return result


def hamiltonian(problem, gap, twist=(0.0, 0.0)):
    twist = _twist(problem, twist)
    if problem.pairing_cutoff is not None:
        from .cutoff import real_space_window

        bare = _bare_pairing_matrix(problem, gap, twist)
        normal, opposite, window = real_space_window(problem, bare, twist)
        return assemble_blocks(normal, window.block, hole_normal=opposite)
    return assemble_blocks(
        normal_matrix(problem, twist),
        pairing_matrix(problem, gap, twist),
        hole_normal=normal_matrix(problem, -twist),
    )
