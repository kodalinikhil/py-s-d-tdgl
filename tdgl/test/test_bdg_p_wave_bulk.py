"""Independent sine-gap integration and unrestricted triplet stationarity."""

from dataclasses import replace

import numpy as np
import pytest

from tdgl.bdg import (
    BdGProblem,
    PairingInteraction,
    SelfConsistencyConfig,
    SquareModel,
    evaluate,
    solve,
    square_lattice,
    twist_grid,
    uniform_state,
)


def problem(temperature=0.12, c2=False, attraction=2.8):
    geometry = square_lattice(1, 1)
    return BdGProblem(
        geometry,
        SquareModel(
            hopping=1.2 if c2 else 1,
            hopping_y=0.8 if c2 else 1,
            chemical_potential=-1.5,
        ),
        PairingInteraction(geometry, nearest=attraction, pairing_sector="triplet_dz"),
        temperature=temperature,
    )


def analytic(p, eta, twists, weights):
    angles = np.asarray(twists)
    sine = np.sin(angles)
    xi = (
        -2 * p.model.hopping * np.cos(angles[:, 0])
        - 2 * p.model.hopping_y * np.cos(angles[:, 1])
        - p.model.chemical_potential
    )
    orbital = sine @ eta
    energy = np.sqrt(xi**2 + 4 * abs(orbital) ** 2)
    thermal = np.tanh(energy / (2 * p.temperature)) if p.temperature else 1
    kernel = thermal / energy
    update = p.interaction.nearest * (weights * orbital * kernel) @ sine
    density = weights @ (1 - xi * kernel)
    electronic = weights @ (xi - energy)
    if p.temperature:
        electronic -= (
            2 * p.temperature * (weights @ np.logaddexp(0, -energy / p.temperature))
        )
    return (
        update,
        density,
        electronic + 2 * np.sum(abs(eta) ** 2) / p.interaction.nearest,
    )


@pytest.mark.parametrize("temperature", [0.0, 0.12])
@pytest.mark.parametrize("c2", [False, True])
def test_bulk_and_dense_match_independent_sine_equation(temperature, c2):
    p = problem(temperature, c2)
    eta = np.array([0.21 + 0.09j, -0.07 + 0.16j])
    twists = np.asarray(twist_grid(7, 9)) + [0.13, -0.17]
    weights = np.arange(1, len(twists) + 1, dtype=float)
    weights /= weights.sum()
    expected = analytic(p, eta, twists, weights)
    seed = uniform_state(p, px=eta[0], py=eta[1])
    config = SelfConsistencyConfig(twists=twists, twist_weights=weights)
    dense = evaluate(p, seed, config=config)
    bulk = evaluate(p, seed, config=replace(config, correlation_method="bulk_dense"))
    for key in ("gap_update", "density", "energy", "bond_currents"):
        np.testing.assert_allclose(bulk[key], dense[key], atol=4e-14)
    np.testing.assert_allclose(
        p.interaction.project(bulk["gap_update"]).coefficients, expected[0], atol=3e-14
    )
    np.testing.assert_allclose(bulk["density"], expected[1], atol=3e-14)
    np.testing.assert_allclose(bulk["energy"], expected[2], atol=3e-14)


def test_chiral_stationarity_nested_and_shifted_grid_and_perturbation():
    # Deliberately strong enough to resolve with small local test grids. This
    # coupling is an engineering oracle, not a calibrated weak-gap parent.
    p = problem(temperature=0.08)
    config = SelfConsistencyConfig(
        twists=twist_grid(32),
        correlation_method="bulk_dense",
        mixing_method="anderson",
        max_iterations=300,
    )
    seed = uniform_state(p, px=0.3, py=0.3j)
    state = solve(p, seed, config=config)
    assert state.converged
    eta = p.interaction.project(state.gap).coefficients
    assert abs(eta[0]) > 0.05
    assert state.metadata["normalized_p_chirality"] == pytest.approx(1, abs=1e-10)
    np.testing.assert_allclose(
        analytic(p, eta, config.twists, np.asarray(config.twist_weights))[0],
        eta,
        atol=2e-8,
    )
    probe = replace(config, twists=twist_grid(64), twist_weights=None)
    shifted = replace(
        probe, twists=np.asarray(probe.twists) + np.pi / 64, twist_weights=None
    )
    for check in (probe, shifted):
        evaluation = evaluate(p, state.gap, config=check)
        np.testing.assert_allclose(evaluation["gap_update"], state.gap, atol=3e-5)
        assert abs(evaluation["energy"] - state.energy) < 3e-5
    perturbed = state.gap * [1.01 + 0.01j, 0.99 - 0.007j]
    relaxed = solve(p, perturbed, config=config)
    assert relaxed.converged
    assert relaxed.energy == pytest.approx(state.energy, abs=1e-10)
    assert relaxed.metadata["stability"] == "not_established"


def test_real_seed_is_unrestricted_and_complex_perturbation_can_change_phase():
    p = problem(temperature=0.08)
    config = SelfConsistencyConfig(
        twists=twist_grid(32),
        correlation_method="bulk_dense",
        mixing_method="linear",
        max_iterations=600,
    )
    real = solve(p, uniform_state(p, px=0.3, py=0.3, label="p+p"), config=config)
    assert real.converged
    perturbed = solve(p, real.gap + [0, 0.003j], config=config)
    assert perturbed.converged
    assert abs(perturbed.metadata["normalized_p_chirality"]) > 0.999
    assert perturbed.energy < real.energy - 1e-4
    assert not perturbed.metadata["seed_label_is_final_symmetry"]


def test_bulk_backend_rejects_nonprimitive_or_finite_flux():
    from tdgl.bdg import MagneticField, bdg_capabilities

    p = problem()
    config = SelfConsistencyConfig(correlation_method="bulk_dense")
    with pytest.raises(ValueError, match="zero-flux periodic primitive"):
        evaluate(replace(p, magnetic=MagneticField(1)), [0.2, 0.2j], config=config)
    report = bdg_capabilities(p, config=config)
    assert report["configuration_supported"]
    assert report["interactions"] == ["nearest"]
    assert report["channels"] == ["px", "py"]
    assert not bdg_capabilities(replace(p, magnetic=MagneticField(1)), config=config)[
        "configuration_supported"
    ]
