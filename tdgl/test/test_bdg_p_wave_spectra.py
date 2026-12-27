"""Independent spin weights, normal limits and thermal p-wave observations."""

import numpy as np
import pytest
from scipy.special import expit, roots_legendre

from tdgl.bdg import (
    BdGProblem,
    PairingInteraction,
    SquareModel,
    compute_spectra,
    prescribed_state,
    square_lattice,
    uniform_state,
)
from tdgl.bdg.results import compute_thermal_conductance
from tdgl.spectroscopy import ProbeModel, simulate_stm
from tdgl.spectroscopy.tunneling import (
    project_sites,
    project_cells,
    project_to_tip_grid,
)


def two_site_problem():
    geometry = square_lattice(2, 1, boundary="open")
    return BdGProblem(
        geometry,
        SquareModel(hopping=0.7, chemical_potential=-0.35),
        PairingInteraction(geometry, nearest=2.1, pairing_sector="triplet_dz"),
        temperature=0.19,
    )


def independent_full_spin(eta):
    """Explicit (up sites,down sites,up holes,down holes) spinful oracle."""
    h = np.array([[0.35, -0.7], [-0.7, 0.35]])
    d = np.array([[0, eta], [-eta, 0]])
    normal = np.kron(np.eye(2), h)
    pair = np.kron(np.array([[0, 1], [1, 0]]), d)
    return np.linalg.eigh(np.block([[normal, pair], [pair.conj().T, -normal.conj()]]))


def test_electron_weights_match_full_spin_reference_and_sum_rules():
    problem = two_site_problem()
    eta = 0.21 + 0.13j
    state = prescribed_state(problem, uniform_state(problem, px=eta))
    energies = np.linspace(-100, 100, 20001)
    width = 0.08
    spectrum = compute_spectra(problem, state, energies, width)
    eigenvalues, eigenvectors = independent_full_spin(eta)
    full_weights = abs(eigenvectors[:2]) ** 2 + abs(eigenvectors[2:4]) ** 2
    expected = (
        width
        / (np.pi * ((energies[:, None] - eigenvalues) ** 2 + width**2))
        @ full_weights.T
    )
    np.testing.assert_allclose(spectrum.spin_summed_ldos, expected, atol=2e-14)
    np.testing.assert_allclose(
        np.trapezoid(spectrum.ldos, energies, axis=0), 1, atol=6e-4
    )
    np.testing.assert_allclose(
        np.trapezoid(spectrum.spin_summed_ldos, energies, axis=0), 2, atol=1.2e-3
    )
    assert spectrum.metadata["spectral_sum_rule_error"] < 1e-14
    # BdG +/-E symmetry does not make the electron density of states even.
    assert not np.allclose(spectrum.ldos, spectrum.ldos[::-1])
    np.testing.assert_allclose(eigenvalues, -eigenvalues[::-1], atol=1e-14)


def test_normal_electron_spectrum_has_no_hole_double_counting():
    problem = two_site_problem()
    state = prescribed_state(problem, uniform_state(problem, px=0.0))
    energies = np.linspace(-2, 2, 401)
    width = 0.06
    actual = compute_spectra(problem, state, energies, width)
    normal_energies = np.array([0.35 - 0.7, 0.35 + 0.7])
    expected = np.mean(
        width / (np.pi * ((energies[:, None] - normal_energies) ** 2 + width**2)),
        axis=1,
    )
    np.testing.assert_allclose(
        actual.ldos, np.tile(expected[:, None], (1, 2)), atol=1e-14
    )


def test_triplet_selected_site_sparse_spectrum_matches_dense_weights():
    problem = two_site_problem()
    state = prescribed_state(problem, uniform_state(problem, px=0.21 + 0.13j))
    energies = np.linspace(-2, 2, 101)
    dense = compute_spectra(problem, state, energies, 0.15, sites=[1])
    sparse = compute_spectra(
        problem, state, energies, 0.15, sites=[1], method="chebyshev"
    )
    np.testing.assert_allclose(sparse.ldos, dense.ldos, atol=1e-8, rtol=0)
    assert sparse.metadata["pairing_sector"] == "triplet_dz"
    assert sparse.metadata["spectral_diagnostics"][0]["zeroth_moment_error"] == 0


@pytest.mark.parametrize("spin,factor", [("per_spin", 1), ("summed", 2)])
def test_direct_thermal_kernel_matches_full_spin_and_integrated_weight(spin, factor):
    problem = two_site_problem()
    eta = 0.24 + 0.16j
    state = prescribed_state(problem, uniform_state(problem, px=eta))
    biases = np.linspace(-8, 8, 2001)
    temperature = 0.27
    observed = compute_thermal_conductance(
        problem, state, biases, temperature, spin=spin
    )
    eigenvalues, eigenvectors = independent_full_spin(eta)
    full_weights = abs(eigenvectors[:2]) ** 2 + abs(eigenvectors[2:4]) ** 2
    expected = np.empty_like(observed.ldos)
    for i, bias in enumerate(biases):
        kernel = 1 / (
            4 * temperature * np.cosh((eigenvalues - bias) / (2 * temperature)) ** 2
        )
        expected[i] = factor / 2 * kernel @ full_weights.T
    np.testing.assert_allclose(observed.ldos, expected, atol=3e-15)
    np.testing.assert_allclose(
        np.trapezoid(observed.ldos, biases, axis=0), factor, atol=1e-10
    )
    assert observed.metadata["broadening"] == 0
    assert observed.metadata["added_dynes"] is False
    assert observed.metadata["spin_factor"] == factor
    with pytest.raises(ValueError, match="already thermal"):
        project_to_tip_grid(
            observed, [0, 1], [0], energy_scale_meV=1, reference_dos_per_meV=1
        )


def test_normal_direct_thermal_response_is_derivative_of_fermi_occupation():
    problem = two_site_problem()
    state = prescribed_state(problem, uniform_state(problem, px=0.0))
    biases = np.array([-0.3, 0.0, 0.45])
    temperature, step = 0.23, 1e-5
    actual = compute_thermal_conductance(
        problem, state, biases, temperature, spin="summed"
    )
    energies = np.array([-0.35, 1.05])
    occupancy = lambda bias: np.sum(expit((bias - energies) / temperature))
    derivative = np.array(
        [(occupancy(v + step) - occupancy(v - step)) / (2 * step) for v in biases]
    )
    np.testing.assert_allclose(
        actual.ldos, np.tile(derivative[:, None], (1, 2)), rtol=3e-10
    )
    with pytest.raises(ValueError, match="positive finite"):
        compute_thermal_conductance(problem, state, biases, temperature=0)


def test_spin_summed_projection_and_stm_normalization_survive_export(tmp_path):
    problem = two_site_problem()
    state = prescribed_state(problem, uniform_state(problem, px=0.23j))
    raw = compute_spectra(problem, state, np.linspace(-5, 5, 5001), 0.04)
    per_spin, summed = project_sites(raw), project_sites(raw, spin="summed")
    np.testing.assert_array_equal(summed.ldos, 2 * per_spin.ldos)
    assert summed.metadata["pairing_sector"] == "triplet_dz"
    np.testing.assert_array_equal(
        project_cells(raw, spin="summed").ldos, 2 * project_cells(raw).ldos
    )
    a = project_to_tip_grid(
        per_spin, [0, 1], [0], energy_scale_meV=1, reference_dos_per_meV=0.7
    )
    b = project_to_tip_grid(
        summed, [0, 1], [0], energy_scale_meV=1, reference_dos_per_meV=1.4
    )
    np.testing.assert_array_equal(a.band_ldos["lattice"], b.band_ldos["lattice"])
    assert (
        b.metadata["spin_convention"]
        == "spin_summed; reference must include both spins"
    )
    assert b.metadata["pairing_sector"] == "triplet_dz"
    path = tmp_path / "tip.h5"
    b.save(path)
    restored = type(b).load(path)
    assert restored.metadata["pairing_sector"] == "triplet_dz"
    probe = ProbeModel(temperature_K=1.0)
    observation = simulate_stm(a, [-0.3, 0, 0.2], probe)
    other = simulate_stm(b, [-0.3, 0, 0.2], probe)
    np.testing.assert_array_equal(observation.conductance, other.conductance)
    # Independent numerical integration of the already broadened LDOS.
    temp = 0.08617333262145
    nodes, weights = roots_legendre(8)
    midpoint = (raw.energies[:-1] + raw.energies[1:]) / 2
    halfwidth = np.diff(raw.energies) / 2
    integration_points = midpoint[:, None] + halfwidth[:, None] * nodes
    sampled = np.interp(integration_points, raw.energies, raw.ldos[:, 0]) / 0.7
    expected = []
    for bias in observation.biases:
        x = (integration_points - bias) / temp
        expected.append(
            np.sum(halfwidth[:, None] * weights * sampled * expit(x) * expit(-x) / temp)
        )
    np.testing.assert_allclose(observation.conductance[:, 0, 0], expected, atol=2e-12)
