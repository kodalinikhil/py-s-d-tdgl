"""Independent references for the microscopic engine.

Every expected value here is computed without calling the code under test:
closed-form momentum sums for homogeneous states, an independently assembled
Hofstadter matrix, plaquette phases, finite differences of the grand
potential and an explicit larger supercell. A convention error in the link
phases, hole block, pairing parity, twist phases or normalisation fails at
least one of them.
"""

import numpy as np
import pytest
from scipy.special import expit

from tdgl.bdg import (
    BdGProblem,
    DenseSolverConfig,
    MagneticField,
    PairingInteraction,
    PairingState,
    SelfConsistencyConfig,
    SquareModel,
    compute_spectra,
    compute_thermal_conductance,
    evaluate,
    gauge_transform,
    prescribed_state,
    square_lattice,
    time_reversal,
    twist_grid,
    uniform_state,
)
from tdgl.bdg.hamiltonian import normal_matrix

BANDS = {"standard": (1.0, 1.0), "c2": (1.2, 0.8)}
MU = -1.5


def _momentum_reference(n, tx, ty, temperature, kind, amplitude, attraction):
    k = 2 * np.pi * np.arange(n) / n
    kx, ky = np.meshgrid(k, k, indexing="ij")
    xi = -2 * tx * np.cos(kx) - 2 * ty * np.cos(ky) - MU
    form, projector, cost = {
        "s": (np.ones_like(xi), np.ones_like(xi), amplitude**2 / attraction),
        "d": (
            2 * (np.cos(kx) - np.cos(ky)),
            np.cos(kx),
            2 * 2 * amplitude**2 / attraction,
        ),
        "p+ip": (
            2j * (np.sin(kx) + 1j * np.sin(ky)),
            -1j * np.sin(kx),
            2 * 2 * amplitude**2 / attraction,
        ),
    }[kind]
    gap = amplitude * form
    energy = np.sqrt(xi**2 + abs(gap) ** 2)
    pair = gap / (2 * energy) * np.tanh(energy / (2 * temperature))
    update = attraction * (projector * pair).mean()
    density = (1 - xi / energy * np.tanh(energy / (2 * temperature))).mean()
    omega = (xi - energy - 2 * temperature * np.log1p(np.exp(-energy / temperature))).sum()
    return update, density, omega + n * n * cost


@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize(
    "kind,sector,interaction,seed,amplitude",
    [
        ("s", "singlet", dict(onsite=2.0), dict(s=0.3), 0.3),
        ("d", "singlet", dict(nearest=1.5), dict(d1=0.2), 0.2),
        ("p+ip", "triplet_dz", dict(nearest=1.5), dict(pairing="p+ip", amplitude=0.2), 0.2),
    ],
)
def test_homogeneous_gap_equation_density_and_grand_potential(
    band, kind, sector, interaction, seed, amplitude
):
    n, temperature = 10, 0.05
    tx, ty = BANDS[band]
    geometry = square_lattice(n, n)
    pairing = PairingInteraction(geometry, pairing_sector=sector, **interaction)
    problem = BdGProblem(
        geometry, SquareModel(tx, MU, ty), pairing, temperature=temperature
    )
    result = evaluate(problem, uniform_state(problem, **seed).gap)
    update, density, omega = _momentum_reference(
        n, tx, ty, temperature, kind, amplitude, next(iter(interaction.values()))
    )
    plus_x = [
        index
        for index, bond in enumerate(pairing.bonds)
        if bond.onsite or bond.displacement[0] > 0.5
    ]
    np.testing.assert_allclose(result["gap_update"][plus_x], update, atol=5e-15)
    np.testing.assert_allclose(result["density"], density, atol=5e-15)
    assert abs(result["grand_potential"] - omega) < 1e-12 * n * n


@pytest.mark.parametrize("shape,flux", [((6, 6), 1), ((6, 8), 1), ((8, 6), -1), ((12, 12), 2)])
def test_uniform_flux_through_every_plaquette_and_hofstadter_spectrum(shape, flux):
    nx, ny = shape
    geometry = square_lattice(nx, ny)
    problem = BdGProblem(
        geometry,
        SquareModel(1.0, MU),
        PairingInteraction(geometry, onsite=1.0),
        magnetic=MagneticField(flux),
    )
    h = normal_matrix(problem).toarray()

    def site(x, y):
        return (x % nx) * ny + (y % ny)

    phases = np.empty((nx, ny))
    for x in range(nx):
        for y in range(ny):
            a, b, c, d = site(x, y), site(x + 1, y), site(x + 1, y + 1), site(x, y + 1)
            phases[x, y] = np.angle(h[b, a] * h[c, b] * h[d, c] * h[a, d])
    np.testing.assert_allclose(phases, 2 * np.pi * flux / (nx * ny), atol=1e-12)

    alpha = flux / (nx * ny)
    reference = np.zeros((nx * ny, nx * ny), complex)
    for x in range(nx):
        for y in range(ny):
            reference[site(x, y + 1), site(x, y)] += -np.exp(2j * np.pi * alpha * x)
            seam = np.exp(-2j * np.pi * alpha * nx * y) if x == nx - 1 else 1.0
            reference[site(x + 1, y), site(x, y)] += -seam
    reference = reference + reference.conj().T - MU * np.eye(nx * ny)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(h), np.linalg.eigvalsh(reference), atol=1e-12
    )


@pytest.mark.parametrize(
    "sector,flux,interaction",
    [
        ("singlet", 1, dict(onsite=1.3, nearest=0.9, diagonal=0.7)),
        ("singlet", -1, dict(nearest=0.9)),
        ("triplet_dz", 1, dict(nearest=1.1)),
    ],
)
def test_gap_update_is_the_gradient_of_the_grand_potential(sector, flux, interaction):
    rng = np.random.default_rng(7)
    geometry = square_lattice(6, 6)
    pairing = PairingInteraction(geometry, pairing_sector=sector, **interaction)
    problem = BdGProblem(
        geometry,
        SquareModel(1.2, MU, 0.8),
        pairing,
        temperature=0.07,
        magnetic=MagneticField(flux),
    )
    config = SelfConsistencyConfig(twists=np.asarray(twist_grid(2)) + 0.3)
    gap = 0.2 * (rng.normal(size=pairing.n_bonds) + 1j * rng.normal(size=pairing.n_bonds))
    evaluation = evaluate(problem, gap, config=config)
    gradient = pairing.metric * (gap - evaluation["unconstrained_gap_update"]) / pairing.strengths
    for bond in rng.choice(pairing.n_bonds, 4, replace=False):
        for step in (1e-5, 1e-5j):
            plus, minus = gap.copy(), gap.copy()
            plus[bond] += step
            minus[bond] -= step
            numerical = (
                evaluate(problem, plus, config=config)["grand_potential"]
                - evaluate(problem, minus, config=config)["grand_potential"]
            ) / (2 * abs(step))
            analytic = 2 * np.real(np.conj(step / abs(step)) * gradient[bond])
            assert abs(numerical - analytic) < 5e-8


@pytest.mark.parametrize(
    "sector,interaction",
    [
        ("singlet", dict(onsite=1.0, nearest=1.2, diagonal=0.8)),
        ("triplet_dz", dict(nearest=1.2)),
    ],
)
def test_twist_average_equals_explicit_larger_supercell(sector, interaction):
    rng = np.random.default_rng(11)
    small, factor, temperature = 3, 2, 0.09
    model = SquareModel(1.2, MU, 0.8)
    cell = square_lattice(small, small)
    tiled = square_lattice(factor * small, factor * small)
    pairing = PairingInteraction(cell, pairing_sector=sector, **interaction)
    tiled_pairing = PairingInteraction(tiled, pairing_sector=sector, **interaction)
    disorder = 0.3 * rng.normal(size=small * small)
    problem = BdGProblem(cell, model, pairing, temperature=temperature, disorder=disorder)
    tiled_disorder = np.array(
        [disorder[(x % small) * small + (y % small)] for x, y in tiled.cells]
    )
    tiled_problem = BdGProblem(
        tiled, model, tiled_pairing, temperature=temperature, disorder=tiled_disorder
    )
    gap = 0.3 * (rng.normal(size=pairing.n_bonds) + 1j * rng.normal(size=pairing.n_bonds))

    def key(geometry, bond):
        x, y = geometry.cells[bond.i]
        return (x % small, y % small, tuple(np.round(bond.displacement).astype(int)))

    lookup = {}
    for bond, value in zip(pairing.bonds, gap):
        lookup[key(cell, bond)] = value
        if not bond.onsite:
            x, y = cell.cells[bond.j]
            reverse = tuple(-np.round(bond.displacement).astype(int))
            lookup[(x % small, y % small, reverse)] = pairing.exchange_parity * value
    tiled_gap = np.array([lookup[key(tiled, bond)] for bond in tiled_pairing.bonds])
    averaged = evaluate(
        problem, gap, config=SelfConsistencyConfig(twists=twist_grid(factor))
    )
    explicit = evaluate(tiled_problem, tiled_gap)
    update = dict(zip((key(cell, b) for b in pairing.bonds), averaged["unconstrained_gap_update"]))
    for bond, value in zip(tiled_pairing.bonds, explicit["unconstrained_gap_update"]):
        if key(tiled, bond) in update:
            assert abs(update[key(tiled, bond)] - value) < 1e-13
    expected_density = np.array(
        [averaged["density"][(x % small) * small + (y % small)] for x, y in tiled.cells]
    )
    np.testing.assert_allclose(explicit["density"], expected_density, atol=1e-13)
    assert abs(averaged["grand_potential"] * factor**2 - explicit["grand_potential"]) < 1e-11


@pytest.mark.parametrize(
    "sector,flux,interaction",
    [
        ("singlet", 1, dict(onsite=1.0, nearest=1.2, diagonal=0.8)),
        ("triplet_dz", -1, dict(nearest=1.2)),
    ],
)
def test_gauge_covariance_and_time_reversal_with_flux_and_twists(sector, flux, interaction):
    rng = np.random.default_rng(13)
    geometry = square_lattice(6, 6)
    pairing = PairingInteraction(geometry, pairing_sector=sector, **interaction)
    problem = BdGProblem(
        geometry, SquareModel(1.0, MU), pairing, temperature=0.05, magnetic=MagneticField(flux)
    )
    state = PairingState(
        0.3 * (rng.normal(size=pairing.n_bonds) + 1j * rng.normal(size=pairing.n_bonds))
    )
    twists = np.asarray(twist_grid(2)) + np.array([0.37, 0.11])
    reference = evaluate(problem, state.gap, config=SelfConsistencyConfig(twists=twists))
    moved_problem, moved = gauge_transform(problem, state, rng.normal(size=geometry.n_sites))
    gauged = evaluate(moved_problem, moved.gap, config=SelfConsistencyConfig(twists=twists))
    np.testing.assert_allclose(gauged["density"], reference["density"], atol=1e-13)
    np.testing.assert_allclose(gauged["bond_currents"], reference["bond_currents"], atol=1e-13)
    np.testing.assert_allclose(
        abs(gauged["unconstrained_gap_update"]),
        abs(reference["unconstrained_gap_update"]),
        atol=1e-13,
    )
    assert abs(gauged["grand_potential"] - reference["grand_potential"]) < 1e-11
    reversed_problem, reversed_state = time_reversal(problem, state)
    partner = evaluate(
        reversed_problem, reversed_state.gap, config=SelfConsistencyConfig(twists=-twists)
    )
    np.testing.assert_allclose(partner["density"], reference["density"], atol=1e-13)
    np.testing.assert_allclose(partner["bond_currents"], -reference["bond_currents"], atol=1e-13)
    np.testing.assert_allclose(
        partner["unconstrained_gap_update"],
        reference["unconstrained_gap_update"].conj(),
        atol=1e-13,
    )


def test_normal_state_ldos_and_thermal_conductance_match_momentum_sums():
    n, grid, temperature, width = 8, 4, 0.01, 0.005
    geometry = square_lattice(n, n)
    pairing = PairingInteraction(geometry, onsite=1.0)
    problem = BdGProblem(geometry, SquareModel(1.0, MU), pairing, temperature=temperature)
    solver = DenseSolverConfig(1024, 1024**3)
    state = prescribed_state(problem, PairingState(np.zeros(pairing.n_bonds)))
    energies = np.linspace(-0.25, 0.25, 51)
    k = 2 * np.pi * np.arange(grid * n) / (grid * n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    xi = -2 * np.cos(kx) - 2 * np.cos(ky) - MU
    spectra = compute_spectra(
        problem, state, energies, width, twists=twist_grid(grid), solver=solver
    )
    lorentzian = np.array(
        [(width / np.pi / ((e - xi) ** 2 + width**2)).mean() for e in energies]
    )
    assert np.max(np.abs(spectra.ldos - lorentzian[:, None])) < 1e-11
    conductance = compute_thermal_conductance(
        problem, state, energies, twists=twist_grid(grid), solver=solver
    )
    thermal = np.array(
        [
            (expit((xi - e) / temperature) * expit(-(xi - e) / temperature) / temperature).mean()
            for e in energies
        ]
    )
    assert np.max(np.abs(conductance.ldos - thermal[:, None])) < 1e-11
