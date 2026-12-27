"""Normal-state pairing-window checks E1–E5."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.special import ellipk, expit

from tdgl.bdg import (
    BdGProblem,
    KagomeModel,
    MagneticField,
    PairingInteraction,
    PairingState,
    SelfConsistencyConfig,
    SquareModel,
    compute_spectra,
    evaluate,
    gauge_transform,
    hamiltonian,
    kagome_lattice,
    periodic_vortex_state,
    prescribed_state,
    square_lattice,
    twist_grid,
)
from tdgl.bdg.hamiltonian import (
    pairing_basis_matrices,
    pairing_expectations,
    pairing_matrix,
)
from tdgl.bdg.solvers import dense_correlations
from tdgl.test.test_bdg_gpu_backend import cuda_runtime


def _fixture(size=3):
    geometry = square_lattice(size, size)
    rng = np.random.default_rng(197)
    problem = BdGProblem(
        geometry,
        SquareModel(chemical_potential=-1.5, diagonal_hopping=-0.17),
        PairingInteraction(geometry, nearest=2.3, onsite=1.2),
        temperature=0.13,
        magnetic=MagneticField(flux=1),
        disorder=rng.uniform(-0.25, 0.25, geometry.n_sites),
    )
    gap = 0.16 * (
        rng.normal(size=problem.interaction.n_bonds)
        + 1j * rng.normal(size=problem.interaction.n_bonds)
    )
    config = SelfConsistencyConfig(twists=((0.28, -0.49),))
    return problem, PairingState(gap), config


def _compare_results(one, two, tolerance):
    for key in ("gap_update", "grand_potential", "density", "bond_currents"):
        np.testing.assert_allclose(one[key], two[key], rtol=0, atol=tolerance)


def test_e1_full_band_and_absent_window():
    problem, state, config = _fixture()
    ordinary = evaluate(problem, state, config=config)
    _compare_results(
        ordinary,
        evaluate(replace(problem, pairing_cutoff=None), state, config=config),
        0,
    )
    wide = replace(problem, pairing_cutoff={"energy": 50, "width": 0.1})
    _compare_results(ordinary, evaluate(wide, state, config=config), 1e-10)


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"width": 1},
        {"energy": 1, "width": 0},
        {"energy": -2, "width": 1},
        {"energy": 3, "width": np.nan},
    ],
)
def test_cutoff_requires_positive_finite_scales(invalid):
    problem, _, _ = _fixture()
    with pytest.raises(ValueError, match="energy and width"):
        replace(problem, pairing_cutoff=invalid)


def test_sparse_and_kagome_cutoffs_rejected():
    problem, state, config = _fixture()
    cutoff = {"energy": 1.1, "width": 0.16}
    problem = replace(problem, pairing_cutoff=cutoff)
    with pytest.raises(NotImplementedError, match="dense"):
        evaluate(problem, state, config=replace(config, correlation_method="chebyshev"))
    saved = prescribed_state(problem, state)
    with pytest.raises(NotImplementedError, match="dense"):
        compute_spectra(problem, saved, [-0.1, 0.1], 0.02, method="chebyshev")
    geometry = kagome_lattice(1, 1)
    with pytest.raises(NotImplementedError, match="square"):
        BdGProblem(
            geometry,
            KagomeModel(),
            PairingInteraction(geometry, onsite=1),
            pairing_cutoff=cutoff,
        )


def test_e2_weak_coupling_instability_and_debye_scaling():
    # At Tc the slope of the onsite gap update is one. Locate each root in
    # the independent scalar BCS equation, then measure the slope with the
    # actual bulk backend at that temperature (two windows in H, two in F).
    geometry = square_lattice(1, 1)
    model = SquareModel(chemical_potential=-1.5)
    config = SelfConsistencyConfig(
        correlation_method="bulk_dense", twists=twist_grid(256)
    )
    kx, ky = np.asarray(config.twists).T
    xi = abs(-2 * (np.cos(kx) + np.cos(ky)) - model.chemical_potential)
    couplings = np.array([2.0, 2.2, 2.4, 2.6])
    density_of_states = ellipk(1 - (model.chemical_potential / 4) ** 2) / (2 * np.pi**2)
    temperatures = []
    for energy in (0.5, 0.7):
        cutoff = {"energy": energy, "width": 0.003}
        # Smooth even window w = s((E - xi)/sigma) s((E + xi)/sigma); w^4 enters
        # the linearized kernel (two windows in H, two in F).
        weights = (
            expit((energy - xi) / cutoff["width"]) * expit((energy + xi) / cutoff["width"])
        ) ** 4
        row = []
        for coupling in couplings:

            def instability(temperature):
                return (
                    coupling
                    * np.mean(weights * np.tanh(xi / (2 * temperature)) / (2 * xi))
                    - 1
                )

            tc = brentq(instability, 0.005, 0.06, xtol=1e-13)
            problem = BdGProblem(
                geometry,
                model,
                PairingInteraction(geometry, onsite=coupling),
                temperature=tc,
                pairing_cutoff=cutoff,
            )
            update = evaluate(problem, [1e-7], config=config)["gap_update"][0]
            assert update / 1e-7 == pytest.approx(1, abs=2e-8)
            row.append(tc)
        temperatures.append(row)
        exponent = np.polyfit(1 / (density_of_states * couplings), np.log(row), 1)[0]
        assert exponent == pytest.approx(-1, abs=0.02)
    np.testing.assert_allclose(np.divide(*temperatures), 0.5 / 0.7, rtol=0.025)


def test_e3_stationarity_at_vortex_solution():
    geometry = square_lattice(8, 8)
    problem = BdGProblem(
        geometry,
        SquareModel(chemical_potential=-1.5),
        PairingInteraction(geometry, onsite=5),
        temperature=0.12,
        magnetic=MagneticField(flux=1),
        pairing_cutoff={"energy": 2.5, "width": 0.3},
    )
    seed = periodic_vortex_state(problem, s=0.8)
    n = problem.n_sites

    def pack(z):
        return np.r_[z.real, z.imag]

    def objective(coordinates):
        gap = coordinates[:n] + 1j * coordinates[n:]
        result = evaluate(problem, gap)
        gradient = 2 * (gap - result["gap_update"]) / problem.interaction.onsite
        return result["grand_potential"], pack(gradient)

    fit = minimize(
        objective,
        pack(seed.gap),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-10, "ftol": 0, "maxiter": 180},
    )
    assert np.max(abs(fit.jac)) < 1e-8
    assert np.max(abs(fit.x)) > 0.1
    for index in (4, 29, n + 4, n + 29):
        step = np.zeros(2 * n)
        step[index] = 2e-4
        derivative = (objective(fit.x + step)[0] - objective(fit.x - step)[0]) / (4e-4)
        assert abs(derivative) < 1e-8


def test_e4_window_and_anomalous_pullback_are_gauge_covariant():
    problem, state, config = _fixture()
    problem = replace(problem, pairing_cutoff={"energy": 1.2, "width": 0.17})
    phases = np.random.default_rng(413).uniform(-np.pi, np.pi, problem.n_sites)
    changed, transformed = gauge_transform(problem, state, phases)
    one, two = evaluate(problem, state, config=config), evaluate(
        changed, transformed, config=config
    )
    factors = np.exp(
        1j * np.asarray([phases[b.i] + phases[b.j] for b in problem.interaction.bonds])
    )
    np.testing.assert_allclose(
        two["gap_update"], factors * one["gap_update"], rtol=0, atol=1e-12
    )
    for key in ("density", "grand_potential", "bond_currents"):
        np.testing.assert_allclose(one[key], two[key], rtol=0, atol=1e-12)
    twist = config.twists[0]
    matrix = hamiltonian(problem, state, twist)
    n = problem.n_sites
    np.testing.assert_allclose(
        matrix.toarray()[:n, n:], pairing_matrix(problem, state, twist).toarray()
    )
    bases = pairing_basis_matrices(problem, twist)
    np.testing.assert_allclose(
        sum(z * b for z, b in zip(state.gap, bases)).toarray(),
        matrix.toarray()[:n, n:],
        atol=1e-13,
    )
    physical = dense_correlations(matrix, problem.temperature).anomalous
    target = problem.interaction.strengths * pairing_expectations(
        problem, physical, twist
    )
    np.testing.assert_allclose(target, one["gap_update"], atol=1e-13)


@pytest.mark.parametrize("size,method", [(1, "bulk_dense"), (3, "dense")])
def test_cutoff_current_is_link_derivative_and_bulk_matches_dense(size, method):
    problem, state, config = _fixture(size)
    phases = np.linspace(-0.32, 0.29, len(problem.geometry.bonds))
    problem = replace(
        problem,
        magnetic=MagneticField(bond_phases=phases),
        pairing_cutoff={"energy": 0.8, "width": 0.2},
    )
    config = replace(config, correlation_method=method)
    result = evaluate(problem, state, config=config)
    _compare_results(
        result,
        evaluate(problem, state, config=replace(config, correlation_method="dense")),
        2e-13,
    )
    index = 0
    step = np.zeros_like(phases)
    step[index] = 1e-5
    energies = [
        evaluate(
            replace(problem, magnetic=MagneticField(bond_phases=phase)),
            state,
            config=config,
        )["energy"]
        for phase in (phases + step, phases - step)
    ]
    assert (energies[0] - energies[1]) / (2 * step[index]) == pytest.approx(
        result["bond_currents"][index], abs=1e-8
    )


@pytest.mark.cuda
def test_e5_real_cuda_window_parity(cuda_runtime):
    problem, state, config = _fixture(8)
    problem = replace(problem, pairing_cutoff={"energy": 1.2, "width": 0.17})
    _compare_results(
        evaluate(problem, state, config=config),
        evaluate(
            problem, state, config=replace(config, correlation_method="dense_gpu")
        ),
        2e-10,
    )


def test_window_is_smooth_through_the_fermi_level():
    # Review fix (24 Nov): w(e) = s((E-e)/sigma) s((E+e)/sigma) is even and
    # analytic, so its slope vanishes at e = 0 and matches central differences
    # on both sides of a level crossing (the old |e| form had a cusp there).
    from tdgl.bdg.cutoff import NormalWindow

    cutoff = {"energy": 0.9, "width": 0.25}
    energies = np.array([-3e-3, -1e-6, 0.0, 1e-6, 3e-3, 0.7, -1.4])
    window = NormalWindow(energies.reshape(-1, 1, 1).astype(complex), cutoff)
    slopes = window.derivative(np.ones((len(energies), 1, 1)))[:, 0, 0].real

    def w(e):
        return expit((0.9 - e) / 0.25) * expit((0.9 + e) / 0.25)

    np.testing.assert_allclose(window.weights[:, 0], w(energies), rtol=1e-14)
    h = 1e-6
    np.testing.assert_allclose(slopes, (w(energies + h) - w(energies - h)) / (2 * h), atol=1e-8)
    assert abs(slopes[2]) == 0.0
    # Matrix-function derivative agrees with finite differences for a dense h
    # whose spectrum straddles zero.
    rng = np.random.default_rng(4)
    a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    normal = (a + a.conj().T) / 4
    direction = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    direction = direction + direction.conj().T
    plus = NormalWindow(normal + h * direction, cutoff).matrix
    minus = NormalWindow(normal - h * direction, cutoff).matrix
    np.testing.assert_allclose(
        NormalWindow(normal, cutoff).derivative(direction), (plus - minus) / (2 * h), atol=1e-8
    )


def test_current_is_continuous_when_a_normal_level_crosses_zero():
    # One-site cell with a cutoff: sweep the twist so the normal level crosses
    # the Fermi level. The current (the link derivative of Omega) must not jump.
    geometry = square_lattice(1, 1)
    problem = BdGProblem(
        geometry,
        SquareModel(chemical_potential=0.0),
        PairingInteraction(geometry, onsite=1.0),
        temperature=0.05,
        pairing_cutoff={"energy": 0.6, "width": 0.2},
    )
    config = SelfConsistencyConfig(twists=((0.0, 0.0),), max_iterations=1)
    gap = [0.05]
    twists = np.linspace(np.pi / 2 - 0.02, np.pi / 2 + 0.02, 9)  # cos kx + cos ky crosses 0
    currents = []
    for t in twists:
        cfg = replace(config, twists=((t, np.pi / 2),))
        currents.append(evaluate(problem, gap, config=cfg)["bond_currents"].copy())
    steps = np.abs(np.diff(np.asarray(currents), axis=0))
    assert np.max(steps) < 5 * np.median(steps) + 1e-12


def test_fixed_density_window_offset_is_reported_and_warned():
    geometry = square_lattice(1, 1)
    problem = BdGProblem(
        geometry,
        SquareModel(chemical_potential=-1.0),
        PairingInteraction(geometry, onsite=1.0),
        temperature=0.1,
        target_density=0.5,
        pairing_cutoff={"energy": 1.0, "width": 0.1, "reference_mu": -1.0},
    )
    config = SelfConsistencyConfig(twists=twist_grid(8), max_iterations=1)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # trial chemical potentials must not warn
        result = evaluate(problem, [0.05], config=config, chemical_potential=-0.5)
    assert result["pairing_window_offset"] == pytest.approx(0.5)
    # The final state records the offset at its solved chemical potential and
    # warns when the window is not centred on the Fermi level.
    far = replace(problem, pairing_cutoff={"energy": 1.0, "width": 0.1, "reference_mu": -3.0})
    with pytest.warns(RuntimeWarning, match="reference_mu"):
        state = prescribed_state(far, [0.05], config=config)
    assert state.metadata["pairing_window_offset"] == pytest.approx(state.chemical_potential + 3.0)
    plain = replace(problem, target_density=None, pairing_cutoff={"energy": 1.0, "width": 0.1})
    assert evaluate(plain, [0.05], config=config)["pairing_window_offset"] == 0.0
