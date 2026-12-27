"""Odd-parity assembly checked against analytic and explicit spin references."""

from dataclasses import replace

import numpy as np
import pytest

from tdgl.bdg import (
    BdGProblem,
    Bond,
    MagneticField,
    PairingInteraction,
    SquareModel,
    gauge_transform,
    square_lattice,
    uniform_state,
)
from tdgl.bdg.hamiltonian import (
    hamiltonian,
    pairing_basis_matrices,
    pairing_matrix,
)


def _problem(nx=2, ny=2, *, boundary="periodic", flux=0):
    geometry = square_lattice(nx, ny, boundary=boundary)
    return BdGProblem(
        geometry,
        SquareModel(hopping=1.2, hopping_y=0.8, chemical_potential=-0.63),
        PairingInteraction(geometry, nearest=1.7, pairing_sector="triplet_dz"),
        temperature=0.19,
        magnetic=MagneticField(flux=flux),
    )


def _explicit_full_spin(problem, gap, twist):
    """Independent 4N fill in (up, down, up-hole, down-hole) order.

    No production normal/pair builder or derivative basis supplies expected
    entries. Both opposite-spin pair terms are written explicitly.
    """
    n = problem.n_sites
    matrix = np.zeros((4 * n, 4 * n), complex)
    twist = np.asarray(twist)
    for spin in (0, 1):
        offset = spin * n
        for i, potential in enumerate(problem.disorder):
            xi = potential - problem.chemical_potential
            matrix[offset + i, offset + i] = xi
            matrix[2 * n + offset + i, 2 * n + offset + i] = -xi
        for bond in problem.geometry.bonds:
            hopping = -problem.model.bond_hopping(bond) * problem.magnetic.link(
                problem.geometry, bond
            )
            q = np.exp(1j * twist @ bond.image)
            a, b = offset + bond.i, offset + bond.j
            matrix[a, b] += hopping * q
            matrix[b, a] += (hopping * q).conjugate()
            matrix[2 * n + a, 2 * n + b] -= (hopping * q.conjugate()).conjugate()
            matrix[2 * n + b, 2 * n + a] -= hopping * q.conjugate()
    for eta, bond in zip(gap, problem.interaction.bonds):
        q = np.exp(1j * twist @ bond.image)
        for electron_spin, hole_spin in ((0, 1), (1, 0)):
            a = electron_spin * n + bond.i
            b = (2 + hole_spin) * n + bond.j
            matrix[a, b] += eta * q
            matrix[b, a] += (eta * q).conjugate()
            a = electron_spin * n + bond.j
            b = (2 + hole_spin) * n + bond.i
            matrix[a, b] -= eta * q.conjugate()
            matrix[b, a] -= (eta * q.conjugate()).conjugate()
    return matrix


@pytest.mark.parametrize("flux", [0, 1])
def test_full_spin_reduction_and_particle_hole_relation_at_opposite_twists(flux):
    problem = _problem(flux=flux)
    rng = np.random.default_rng(103)
    gap = 0.2 * (rng.normal(size=8) + 1j * rng.normal(size=8))
    twist = np.array([0.37, -0.59])
    reduced = hamiltonian(problem, gap, twist).toarray()
    full = _explicit_full_spin(problem, gap, twist)
    reverse = _explicit_full_spin(problem, gap, -twist)
    n = problem.n_sites
    order = np.r_[
        np.arange(n),
        np.arange(3 * n, 4 * n),
        np.arange(n, 2 * n),
        np.arange(2 * n, 3 * n),
    ]
    permuted = full[np.ix_(order, order)]
    np.testing.assert_allclose(permuted[: 2 * n, : 2 * n], reduced, atol=1e-14)
    np.testing.assert_allclose(permuted[2 * n :, 2 * n :], reduced, atol=1e-14)
    np.testing.assert_array_equal(permuted[: 2 * n, 2 * n :], 0)
    np.testing.assert_allclose(full, full.conj().T, atol=1e-14)
    exchange = np.r_[np.arange(2 * n, 4 * n), np.arange(2 * n)]
    np.testing.assert_allclose(
        full.conj()[np.ix_(exchange, exchange)], -reverse, atol=1e-14
    )
    pair = pairing_matrix(problem, gap, twist).toarray()
    opposite_pair = pairing_matrix(problem, gap, -twist).toarray()
    np.testing.assert_allclose(pair, -opposite_pair.T, atol=1e-14)
    np.testing.assert_allclose(
        full[: 2 * n, 2 * n :], -reverse[: 2 * n, 2 * n :].T, atol=1e-14
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(full), np.repeat(np.linalg.eigvalsh(reduced), 2), atol=1e-13
    )


@pytest.mark.parametrize(
    "px,py",
    [
        (0.23, 0),
        (0, 0.31),
        (0.23, 0.31),
        (0.23, -0.31),
        (0.23, 0.31j),
        (0.23, -0.31j),
        (0.23 + 0.07j, -0.11 + 0.31j),
    ],
)
@pytest.mark.parametrize("twist", [(0.37, -0.59), (0, 0), (1.2, 0.8)])
def test_primitive_image_bonds_match_independent_sine_gap_and_spectrum(px, py, twist):
    problem = _problem(1, 1)
    assert all(b.i == b.j and not b.onsite for b in problem.interaction.bonds)
    gap = uniform_state(problem, px=px, py=py).gap
    kx, ky = twist
    expected_gap = 2j * (px * np.sin(kx) + py * np.sin(ky))
    xi = -2.4 * np.cos(kx) - 1.6 * np.cos(ky) + 0.63
    energy = np.sqrt(xi**2 + abs(expected_gap) ** 2)
    np.testing.assert_allclose(
        pairing_matrix(problem, gap, twist).toarray(), [[expected_gap]], atol=1e-14
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(hamiltonian(problem, gap, twist).toarray()),
        [-energy, energy],
        atol=1e-14,
    )
    # The per-spin electron spectral weight is fixed by the 2x2 oracle.
    _, vectors = np.linalg.eigh(hamiltonian(problem, gap, twist).toarray())
    np.testing.assert_allclose(
        abs(vectors[0]) ** 2, [(1 - xi / energy) / 2, (1 + xi / energy) / 2], atol=1e-14
    )


def test_real_p_plus_p_node_and_chiral_gap_are_distinguished():
    problem = _problem(1, 1)
    # cos(k)=(-mu)/(2tx+2ty) puts (k,-k) exactly on the normal Fermi contour.
    k = np.arccos(-problem.chemical_potential / 4)
    real = uniform_state(problem, px=0.23, py=0.23)
    chiral = uniform_state(problem, px=0.23, py=0.23j)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(hamiltonian(problem, real, (k, -k)).toarray()), 0, atol=1e-14
    )
    assert (
        np.min(abs(np.linalg.eigvalsh(hamiltonian(problem, chiral, (k, -k)).toarray())))
        > 0.6
    )


@pytest.mark.parametrize("flux", [0, 1])
def test_orientation_reversal_and_nonuniform_gauge_covariance(flux):
    problem = _problem(flux=flux)
    seed = uniform_state(problem, px=0.21 + 0.09j, py=-0.13 + 0.31j)
    twist = np.array([0.31, -0.43])
    original = hamiltonian(problem, seed, twist).toarray()
    bonds = tuple(
        Bond(
            b.j,
            b.i,
            tuple(-np.asarray(b.image)),
            tuple(-np.asarray(b.displacement)),
            b.shell,
        )
        for b in problem.geometry.bonds
    )
    geometry = replace(problem.geometry, bonds=bonds)
    interaction = replace(problem.interaction, geometry=geometry)
    reversed_problem = replace(problem, geometry=geometry, interaction=interaction)
    np.testing.assert_allclose(
        hamiltonian(reversed_problem, -seed.gap, twist).toarray(), original, atol=1e-14
    )
    phases = np.array([0.17, -0.53, 0.29, 0.91])
    transformed, transformed_seed = gauge_transform(problem, seed, phases)
    unitary = np.exp(1j * np.r_[phases, -phases])
    np.testing.assert_allclose(
        hamiltonian(transformed, transformed_seed, twist).toarray(),
        unitary[:, None] * original * unitary.conj()[None, :],
        atol=1e-14,
    )


def test_two_site_bond_derivative_has_odd_exchange():
    problem = _problem(2, 1, boundary="open")
    (derivative,) = pairing_basis_matrices(problem)
    np.testing.assert_array_equal(derivative.toarray(), [[0, 1], [-1, 0]])
    eta = 0.27 + 0.19j
    np.testing.assert_array_equal(
        pairing_matrix(problem, [eta]).toarray(), [[0, eta], [-eta, 0]]
    )
    with pytest.raises(ValueError, match="onsite"):
        PairingInteraction(problem.geometry, onsite=1, pairing_sector="triplet_dz")
