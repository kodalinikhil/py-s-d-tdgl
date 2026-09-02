import numpy as np
import pytest

from tdgl.magnetic_periodic import (
    chirality,
    pseudospin,
    relative_phase,
    smooth_topological_charge_density,
    solid_angle_topological_charge,
    solid_angle_topological_charge_density,
    topological_charge,
)


def qwz_pseudospin(size=64, mass=-1.0):
    """Smooth periodic degree-one texture on a square torus."""
    spacing = 2 * np.pi / size
    coordinate = (np.arange(size) + 0.5) * spacing
    x, y = np.meshgrid(coordinate, coordinate)
    spin = np.stack(
        [
            np.sin(x),
            np.sin(y),
            mass + np.cos(x) + np.cos(y),
        ]
    )
    return spin / np.linalg.norm(spin, axis=0), spacing


def spinor_from_pseudospin(spin):
    """Choose stable local gauges for a unit pseudospin texture."""
    first = np.empty(spin.shape[1:], dtype=complex)
    second = np.empty_like(first)
    north = spin[2] >= 0

    first[north] = np.sqrt((1 + spin[2, north]) / 2)
    second[north] = (spin[0, north] + 1j * spin[1, north]) / (2 * first[north])

    second[~north] = np.sqrt((1 - spin[2, ~north]) / 2)
    first[~north] = (spin[0, ~north] - 1j * spin[1, ~north]) / (2 * second[~north])
    return first, second


def test_relative_phase_and_chirality_are_gauge_invariant():
    ny, nx = 8, 9
    y, x = np.indices((ny, nx))
    amplitude1 = 0.7 + 0.02 * x
    amplitude2 = 0.5 + 0.03 * y
    common_phase = 0.21 * x - 0.17 * y
    phase_difference = 0.8 * np.sin(2 * np.pi * x / nx) + 0.3
    psi1 = amplitude1 * np.exp(1j * common_phase)
    psi2 = amplitude2 * np.exp(1j * (common_phase + phase_difference))
    gauge = np.exp(
        1j * (0.4 * np.cos(2 * np.pi * x / nx) - 0.2 * np.sin(2 * np.pi * y / ny))
    )

    expected_phase = np.angle(np.exp(1j * phase_difference))
    expected_chirality = (
        2
        * amplitude1
        * amplitude2
        * np.sin(phase_difference)
        / (amplitude1**2 + amplitude2**2)
    )
    assert np.allclose(relative_phase(psi1, psi2), expected_phase)
    assert np.allclose(chirality(psi1, psi2), expected_chirality)
    assert np.allclose(relative_phase(gauge * psi1, gauge * psi2), expected_phase)
    assert np.allclose(chirality(gauge * psi1, gauge * psi2), expected_chirality)
    assert np.allclose(
        chirality(psi1, psi2, normalized=False),
        2 * amplitude1 * amplitude2 * np.sin(phase_difference),
    )


def test_relative_phase_marks_component_zeros_as_undefined():
    psi1 = np.ones((4, 5), dtype=complex)
    psi2 = 1j * np.ones_like(psi1)
    psi1[1, 2] = 0
    psi2[3, 4] = 1e-8

    phase = relative_phase(psi1, psi2, zero_tolerance=1e-7)
    assert np.isnan(phase[1, 2])
    assert np.isnan(phase[3, 4])
    assert np.allclose(phase[np.isfinite(phase)], np.pi / 2)


def test_pseudospin_matches_pauli_convention_and_is_gauge_invariant():
    rng = np.random.default_rng(42)
    psi1 = rng.normal(size=(7, 8)) + 1j * rng.normal(size=(7, 8))
    psi2 = rng.normal(size=(7, 8)) + 1j * rng.normal(size=(7, 8))
    y, x = np.indices(psi1.shape)
    gauge = np.exp(1j * (0.13 * x**2 - 0.07 * y))

    spin = pseudospin(psi1, psi2)
    assert spin.shape == (3, 7, 8)
    assert np.allclose(np.linalg.norm(spin, axis=0), 1)
    assert np.allclose(pseudospin(gauge * psi1, gauge * psi2), spin)
    assert np.allclose(chirality(psi1, psi2), spin[1])

    chiral = pseudospin(np.ones((2, 2)), 1j * np.ones((2, 2)))
    assert np.allclose(chiral[0], 0)
    assert np.allclose(chiral[1], 1)
    assert np.allclose(chiral[2], 0)


def test_topology_rejects_a_vanishing_total_density():
    psi1 = np.ones((5, 6), dtype=complex)
    psi2 = 1j * np.ones_like(psi1)
    psi1[2, 3] = 0
    psi2[2, 3] = 0

    with pytest.raises(ValueError, match="total condensate density vanishes"):
        pseudospin(psi1, psi2)
    with pytest.raises(ValueError, match="total condensate density vanishes"):
        chirality(psi1, psi2)
    with pytest.raises(ValueError, match="total condensate density vanishes"):
        topological_charge(psi1, psi2)


def test_solid_angle_charge_is_integer_on_periodic_degree_one_texture():
    spin, spacing = qwz_pseudospin()
    plaquette_charge = solid_angle_topological_charge_density(spin)
    smooth_density = smooth_topological_charge_density(spin, hx=spacing, hy=spacing)

    assert plaquette_charge.shape == spin.shape[1:]
    assert np.sum(plaquette_charge) == pytest.approx(1, abs=2e-14)
    assert solid_angle_topological_charge(spin) == pytest.approx(1, abs=2e-14)
    assert np.sum(smooth_density) * spacing**2 == pytest.approx(1, abs=5e-3)


def test_spinor_charge_and_pseudospin_are_gauge_invariant():
    spin, _ = qwz_pseudospin(size=48)
    psi1, psi2 = spinor_from_pseudospin(spin)
    y, x = np.indices(psi1.shape)
    gauge = np.exp(
        1j
        * (
            0.37 * np.sin(2 * np.pi * x / psi1.shape[1])
            + 0.19 * np.cos(2 * np.pi * y / psi1.shape[0])
        )
    )

    assert np.allclose(pseudospin(psi1, psi2), spin, atol=2e-15)
    assert np.allclose(pseudospin(gauge * psi1, gauge * psi2), spin, atol=2e-15)
    assert topological_charge(psi1, psi2) == pytest.approx(1, abs=2e-14)
    assert topological_charge(gauge * psi1, gauge * psi2) == pytest.approx(1, abs=2e-14)


def test_constant_texture_is_trivial_and_singular_texture_is_rejected():
    spin = np.zeros((3, 5, 6))
    spin[2] = 1
    assert np.allclose(smooth_topological_charge_density(spin), 0)
    assert np.allclose(solid_angle_topological_charge_density(spin), 0)
    assert solid_angle_topological_charge(spin) == pytest.approx(0)

    singular = spin.copy()
    singular[:, 0, 1] = (0, 0, -1)
    with pytest.raises(ValueError, match="singular triangle"):
        solid_angle_topological_charge(singular)
