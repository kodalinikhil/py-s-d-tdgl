"""Spin counting and variation checked independently of BdG gap assembly."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit, logsumexp

from tdgl.bdg import (
    BdGProblem,
    MagneticField,
    PairingInteraction,
    SelfConsistencyConfig,
    SquareModel,
    evaluate,
    square_lattice,
)
from tdgl.bdg.hamiltonian import hamiltonian
from tdgl.bdg.solvers import dense_correlations


def _fermion_annihilators(n_orbitals):
    """Occupation-bit Fock matrices, with Jordan-Wigner signs written out."""
    matrices = []
    for orbital in range(n_orbitals):
        matrix = np.zeros((2**n_orbitals, 2**n_orbitals), complex)
        for occupation in range(2**n_orbitals):
            if occupation & (1 << orbital):
                lower_occupied = bin(occupation & ((1 << orbital) - 1)).count("1")
                matrix[occupation ^ (1 << orbital), occupation] = (-1) ** lower_occupied
        matrices.append(matrix)
    return matrices


def _two_site_fock(problem, eta):
    """Physical 16-state mean-field Hamiltonian, without a Nambu basis."""
    operators = _fermion_annihilators(4)  # site 0 up, 1 up, 0 down, 1 down
    matrix = np.zeros((16, 16), complex)
    for spin in (0, 2):
        for site in (0, 1):
            operator = operators[spin + site]
            matrix += (problem.disorder[site] - problem.chemical_potential) * (
                operator.conj().T @ operator
            )
        phase = (
            0
            if problem.magnetic.bond_phases is None
            else problem.magnetic.bond_phases[0]
        )
        hopping = -problem.model.hopping * np.exp(1j * phase)
        forward = operators[spin].conj().T @ operators[spin + 1]
        matrix += hopping * forward + hopping.conjugate() * forward.conj().T
    pair_creation = operators[0].conj().T @ operators[3].conj().T
    pair_creation += operators[2].conj().T @ operators[1].conj().T
    matrix += eta * pair_creation + eta.conjugate() * pair_creation.conj().T
    cost = 2 * abs(eta) ** 2 / problem.interaction.nearest
    matrix += cost * np.eye(16)
    values, vectors = np.linalg.eigh(matrix)
    temperature = problem.temperature
    probabilities = np.exp(-values / temperature - logsumexp(-values / temperature))
    thermal = (vectors * probabilities) @ vectors.conj().T
    density = np.array(
        [
            np.trace(
                thermal
                @ (
                    operators[i].conj().T @ operators[i]
                    + operators[i + 2].conj().T @ operators[i + 2]
                )
            ).real
            for i in (0, 1)
        ]
    )
    return {
        "omega": -temperature * logsumexp(-values / temperature),
        "density": density,
        "gap_update": -problem.interaction.nearest
        / 2
        * np.trace(thermal @ pair_creation.conj().T),
    }


@pytest.mark.parametrize("temperature", [0.07, 0.41])
@pytest.mark.parametrize("eta", [0, 0.23, 0.23 + 0.31j])
def test_two_site_fock_partition_density_and_pair_expectation(temperature, eta):
    geometry = square_lattice(2, 1, boundary="open")
    problem = BdGProblem(
        geometry,
        SquareModel(hopping=0.71, chemical_potential=-0.27),
        PairingInteraction(geometry, nearest=1.9, pairing_sector="triplet_dz"),
        disorder=np.array([-0.18, 0.32]),
        magnetic=MagneticField(bond_phases=np.array([0.37])),
        temperature=temperature,
    )
    fock = _two_site_fock(problem, eta)
    result = evaluate(problem, [eta])
    assert result["grand_potential"] == pytest.approx(fock["omega"], abs=2e-14)
    assert result["condensation_cost"] == pytest.approx(2 * abs(eta) ** 2 / 1.9)
    np.testing.assert_allclose(result["density"], fock["density"], atol=2e-14)
    np.testing.assert_allclose(
        result["unconstrained_gap_update"], [fock["gap_update"]], atol=2e-14
    )
    # This is a Fock-space free-energy derivative, not two calls to evaluate.
    epsilon = 1e-5
    for direction in (1, 1j):
        derivative = (
            _two_site_fock(problem, eta + epsilon * direction)["omega"]
            - _two_site_fock(problem, eta - epsilon * direction)["omega"]
        ) / (2 * epsilon)
        expected = (
            4 / 1.9 * np.real(direction.conjugate() * (eta - result["gap_update"][0]))
        )
        assert derivative == pytest.approx(expected, abs=3e-9)


def _periodic_problem(nx, ny, flux):
    geometry = square_lattice(nx, ny)
    phases = np.linspace(-0.13, 0.29, len(geometry.bonds))
    return BdGProblem(
        geometry,
        SquareModel(hopping=1.2, hopping_y=0.8, chemical_potential=-0.73),
        PairingInteraction(geometry, nearest=1.8, pairing_sector="triplet_dz"),
        magnetic=MagneticField(flux=flux, bond_phases=phases),
        temperature=0.23,
    )


@pytest.mark.parametrize("shape,flux", [((1, 1), 0), ((2, 2), 0), ((2, 2), 1)])
def test_complex_gap_density_and_link_current_free_energy_derivatives(shape, flux):
    problem = _periodic_problem(*shape, flux)
    rng = np.random.default_rng(83)
    count = problem.interaction.n_bonds
    gap = 0.18 * (rng.normal(size=count) + 1j * rng.normal(size=count))
    config = SelfConsistencyConfig(
        twists=((0.29, -0.53), (-0.41, 0.17)), twist_weights=(0.37, 0.63)
    )
    result = evaluate(problem, gap, config=config)
    epsilon = 1e-5
    gradient = 2 * (gap - result["unconstrained_gap_update"]) / 1.8
    for index in range(count):
        for phase in (1, 1j):
            direction = np.zeros(count, complex)
            direction[index] = phase
            derivative = (
                evaluate(problem, gap + epsilon * direction, config=config)["energy"]
                - evaluate(problem, gap - epsilon * direction, config=config)["energy"]
            ) / (2 * epsilon)
            assert derivative == pytest.approx(
                2 * np.real(np.vdot(direction, gradient)), abs=5e-9
            )
    mu = problem.chemical_potential
    dmu = (
        evaluate(problem, gap, config=config, chemical_potential=mu + epsilon)["energy"]
        - evaluate(problem, gap, config=config, chemical_potential=mu - epsilon)[
            "energy"
        ]
    ) / (2 * epsilon)
    assert dmu == pytest.approx(-result["density"].sum(), abs=5e-9)
    for index, bond in enumerate(problem.geometry.bonds):
        if not problem.model.bond_hopping(bond):
            continue
        energies = []
        for sign in (1, -1):
            phases = problem.magnetic.bond_phases.copy()
            phases[index] += sign * epsilon
            shifted = replace(
                problem, magnetic=replace(problem.magnetic, bond_phases=phases)
            )
            energies.append(evaluate(shifted, gap, config=config)["energy"])
        assert (energies[0] - energies[1]) / (2 * epsilon) == pytest.approx(
            result["bond_currents"][index], abs=5e-9
        )


def test_full_spin_trace_counting_and_normal_spin_density():
    geometry = square_lattice(2, 1, boundary="open")
    temperature, mu, hopping, eta = 0.31, -0.27, 0.71, 0.23 + 0.31j
    problem = BdGProblem(
        geometry,
        SquareModel(hopping=hopping, chemical_potential=mu),
        PairingInteraction(geometry, nearest=1.9, pairing_sector="triplet_dz"),
        temperature=temperature,
    )
    # Independent orbital and spin blocks: dz sigma_x, with odd orbital D.
    h = np.array([[-mu, -hopping], [-hopping, -mu]], complex)
    d = np.array([[0, eta], [-eta, 0]], complex)
    spin_h = np.kron(np.eye(2), h)
    spin_d = np.kron(np.array([[0, 1], [1, 0]]), d)
    full = np.block([[spin_h, spin_d], [spin_d.conj().T, -spin_h.conj()]])
    full_values, full_vectors = np.linalg.eigh(full)
    reduced = dense_correlations(
        hamiltonian(problem, [eta]), temperature, normal_trace=np.trace(h)
    )
    full_omega = (
        np.trace(spin_h).real / 2
        - temperature / 2 * np.logaddexp(0, -full_values / temperature).sum()
    )
    assert reduced.electronic_grand_potential == pytest.approx(full_omega, abs=1e-14)
    occupation = (
        full_vectors * expit(-full_values / temperature)
    ) @ full_vectors.conj().T
    np.testing.assert_allclose(
        reduced.density,
        np.diag(occupation)[:2].real + np.diag(occupation)[2:4].real,
        atol=1e-14,
    )
    # Completeness gives electron weights 1/site/spin and 2/site summed.
    np.testing.assert_allclose(
        (abs(full_vectors[:2]) ** 2 + abs(full_vectors[2:4]) ** 2).sum(axis=1),
        2,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        (abs(reduced.eigensystem.vectors[:2]) ** 2).sum(axis=1), 1, atol=1e-14
    )
    values, vectors = np.linalg.eigh(h)
    expected_normal = (
        2 * np.diag((vectors * expit(-values / temperature)) @ vectors.conj().T).real
    )
    normal = evaluate(problem, [0])
    np.testing.assert_allclose(normal["density"], expected_normal, atol=1e-14)
    expected_omega = -2 * temperature * np.logaddexp(0, -values / temperature).sum()
    assert normal["energy"] == pytest.approx(expected_omega, abs=1e-14)
