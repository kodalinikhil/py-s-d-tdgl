"""Prescribed strip checks and primitive/enlarged-cell spectral equivalence."""

import numpy as np
import pytest

from tdgl.bdg import (
    BdGProblem,
    PairingInteraction,
    SquareModel,
    diagonalize,
    hamiltonian,
    square_lattice,
    uniform_state,
)


def make_problem(nx, ny, boundary="periodic"):
    geometry = square_lattice(nx, ny, boundary=boundary)
    return BdGProblem(
        geometry,
        SquareModel(chemical_potential=-1.5),
        PairingInteraction(geometry, nearest=1, pairing_sector="triplet_dz"),
    )


@pytest.mark.parametrize("eta_y", [0.3, 0.3j, -0.3j])
def test_enlarged_zero_field_cell_matches_folded_analytic_bands(eta_y):
    nx, ny = 3, 4
    problem = make_problem(nx, ny)
    twist = np.array([0.37, -0.29])
    eigen = diagonalize(
        hamiltonian(problem, uniform_state(problem, px=0.3, py=eta_y), twist)
    )
    kx, ky = np.meshgrid(
        (twist[0] + 2 * np.pi * np.arange(nx)) / nx,
        (twist[1] + 2 * np.pi * np.arange(ny)) / ny,
    )
    xi = -2 * (np.cos(kx) + np.cos(ky)) + 1.5
    delta = 2j * (0.3 * np.sin(kx) + eta_y * np.sin(ky))
    positive = np.sqrt(xi**2 + abs(delta) ** 2).ravel()
    np.testing.assert_allclose(
        eigen.energies, np.sort(np.r_[-positive, positive]), atol=4e-14
    )


@pytest.mark.parametrize("ky", [0.3, 0.5])
def test_chiral_strip_edge_dispersion_differs_from_real_nodal_state(ky):
    problem = make_problem(32, 1, boundary=("open", "periodic"))
    chiral = diagonalize(
        hamiltonian(problem, uniform_state(problem, px=0.3, py=0.3j), (0, ky))
    )
    real = diagonalize(
        hamiltonian(problem, uniform_state(problem, px=0.3, py=0.3), (0, ky))
    )
    # The semi-infinite nearest-bond chiral edge has |E|=2|eta_y sin ky|.
    # Two edges on this finite strip add an exponentially small splitting.
    chiral_indices = np.argsort(abs(chiral.energies))[:2]
    np.testing.assert_allclose(
        abs(chiral.energies[chiral_indices]), 0.6 * abs(np.sin(ky)), atol=3e-6
    )
    real_indices = np.argsort(abs(real.energies))[:2]
    assert np.max(abs(real.energies[real_indices])) < 0.003
    for eig, indices in ((chiral, chiral_indices), (real, real_indices)):
        for index in indices:
            weight = (
                abs(eig.vectors[:32, index]) ** 2 + abs(eig.vectors[32:, index]) ** 2
            )
            assert weight[:4].sum() + weight[-4:].sum() > 0.8
    # These are spectral/edge localization controls, not a Majorana count or
    # a computed topological invariant of the full two-block spinful model.
