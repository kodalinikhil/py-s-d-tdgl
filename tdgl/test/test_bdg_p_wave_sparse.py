"""Triplet selected-entry signs and error bounds, including magnetic seams."""

from dataclasses import replace

import numpy as np
import pytest

from tdgl.bdg import (
    BdGProblem,
    MagneticField,
    PairingInteraction,
    SelfConsistencyConfig,
    SparseCorrelationConfig,
    SquareModel,
    evaluate,
    gauge_transform,
    PairingState,
    square_lattice,
)


@pytest.mark.parametrize(
    "shape,flux,boundary",
    [
        ((1, 1), 0, "periodic"),
        ((1, 1), 1, "periodic"),
        ((2, 3), 1, "periodic"),
        ((3, 2), -1, "periodic"),
        ((2, 3), 0.37, "open"),
    ],
)
def test_sparse_matches_dense_equations_energy_density_currents(shape, flux, boundary):
    geometry = square_lattice(*shape, boundary=boundary)
    geometry = replace(geometry, positions=geometry.positions + [0.137, 0.091])
    p = BdGProblem(
        geometry,
        SquareModel(hopping_y=0.8, chemical_potential=-0.4),
        PairingInteraction(geometry, nearest=1.7, pairing_sector="triplet_dz"),
        temperature=0.23,
        magnetic=MagneticField(
            flux, bond_phases=np.linspace(0.02, 0.11, len(geometry.bonds))
        ),
        disorder=np.linspace(-0.12, 0.15, geometry.n_sites),
    )
    rng = np.random.default_rng(823)
    gap = 0.17 * (
        rng.normal(size=p.interaction.n_bonds)
        + 1j * rng.normal(size=p.interaction.n_bonds)
    )
    config = SelfConsistencyConfig(
        twists=((0, 0),) if boundary == "open" else ((0.37, -0.29), (-0.23, 0.41))
    )
    dense = evaluate(p, gap, config=config)
    sparse_config = replace(
        config,
        correlation_method="chebyshev",
        sparse_config=SparseCorrelationConfig(
            moments=32, tolerance=2e-10, block_size=2
        ),
    )
    sparse = evaluate(p, gap, config=sparse_config)
    for key in ("gap_update", "density", "energy", "bond_currents"):
        np.testing.assert_allclose(
            sparse[key], dense[key], rtol=0, atol=p.n_sites * 2e-10
        )
    gp, gs = gauge_transform(p, PairingState(gap), rng.normal(size=p.n_sites))
    gauged = evaluate(gp, gs, config=sparse_config)
    for key in ("density", "energy", "bond_currents"):
        np.testing.assert_allclose(
            gauged[key], sparse[key], rtol=0, atol=p.n_sites * 2e-10
        )
    factors = gs.gap / gap
    np.testing.assert_allclose(
        gauged["gap_update"], factors * sparse["gap_update"], atol=3e-10
    )
    # Independently finite-difference a magnetic hopping phase with gap fixed.
    eps = 1e-5
    direction = np.zeros(len(geometry.bonds))
    direction[-1] = eps
    energies = []
    for sign in (-1, 1):
        pp = replace(
            p,
            magnetic=replace(
                p.magnetic, bond_phases=p.magnetic.bond_phases + sign * direction
            ),
        )
        energies.append(evaluate(pp, gap, config=sparse_config)["grand_potential"])
    assert (energies[1] - energies[0]) / (2 * eps) == pytest.approx(
        sparse["bond_currents"][-1], abs=2e-7
    )
    for item in sparse["correlation_diagnostics"]:
        assert not item["full_correlation_matrix_allocated"]
        assert item["numerical_error"] <= 2e-10
