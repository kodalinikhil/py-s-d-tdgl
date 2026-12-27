"""Independent analytic, variational, gauge and restart equilibrium checks."""

from dataclasses import replace

import h5py
import numpy as np
import pytest
from scipy.optimize import brentq

from tdgl.bdg import (
    BdGProblem,
    BdGState,
    DenseSolverConfig,
    KagomeModel,
    LatticeSpectra,
    MagneticField,
    PairingInteraction,
    PairingState,
    SelfConsistencyConfig,
    SquareModel,
    compare_branches,
    compute_spectra,
    evaluate,
    gauge_transform,
    kagome_lattice,
    prescribed_state,
    solve,
    square_lattice,
    time_reversal,
    uniform_state,
)


def atomic(*, mu=0.2, temperature=0.02, target_density=None):
    geometry = square_lattice(1, 1, boundary="open")
    return BdGProblem(
        geometry,
        SquareModel(hopping=0, chemical_potential=mu),
        PairingInteraction(geometry, onsite=2),
        temperature=temperature,
        target_density=target_density,
    )


def test_atomic_gap_density_and_thermodynamic_normalization():
    problem = atomic()
    state = solve(problem, uniform_state(problem, s=0.2))
    assert state.status == "stationary"
    # At this temperature tanh(E/2T)=1 to machine precision, E=g/2=1.
    np.testing.assert_allclose(state.gap, [np.sqrt(1 - 0.2**2)], atol=2e-8)
    np.testing.assert_allclose(state.density, [1.2], atol=2e-8)
    np.testing.assert_allclose(state.energy, -0.72, atol=1e-12)
    assert state.metadata["stability"] == "not_established"


def test_extended_interactions_compose_across_backends_and_checkpoint(tmp_path):
    geometry = square_lattice(1, 1)
    problem = BdGProblem(
        geometry,
        SquareModel(chemical_potential=-0.7),
        PairingInteraction(
            geometry, onsite=-0.4, nearest_channels={"s": 1.6, "d": 0.9, "odd": 0.2}
        ),
        temperature=0.12,
        pairing_cutoff={"energy": 1.7, "width": 0.15},
    )
    seed = np.array([0.01 + 0.04j, 0.16, -0.08j])
    config = SelfConsistencyConfig(
        twists=((0.3, 0.4), (-1.2, 0.6)), max_iterations=2,
        gap_atol=1e-13, gap_rtol=1e-13,
    )
    dense = evaluate(problem, seed, config=config)
    bulk = evaluate(problem, seed, config=replace(config, correlation_method="bulk_dense"))
    for key in ("gap_update", "density", "grand_potential", "bond_currents"):
        np.testing.assert_allclose(dense[key], bulk[key], atol=2e-13, rtol=2e-13)

    checkpoint = tmp_path / "combined.h5"
    solve(problem, seed, config=config, checkpoint=checkpoint)
    continued_config = replace(config, max_iterations=4)
    resumed = solve(problem, restart=checkpoint, config=continued_config)
    uninterrupted = solve(problem, seed, config=continued_config)
    np.testing.assert_array_equal(resumed.gap, uninterrupted.gap)
    assert resumed.energy == uninterrupted.energy
    assert resumed.metadata["pairing_problem_schema_version"] == 3


@pytest.mark.filterwarnings("ignore:pairing window reference_mu:RuntimeWarning")
def test_canonical_pairing_window_keeps_number_conjugate_to_mu(tmp_path):
    problem = replace(
        atomic(mu=0.4, temperature=0.1, target_density=1.2),
        pairing_cutoff={"energy": 0.4, "width": 0.2},
    )
    assert problem.pairing_cutoff["reference_mu"] == 0.4
    trial = problem.with_chemical_potential(0.2)
    filename = tmp_path / "fixed-density.h5"
    trial.save(filename)
    restored = BdGProblem.load(filename)
    assert restored.pairing_window_offset == pytest.approx(-0.2)
    # -dOmega/dmu at fixed physical gap must give the actual spin occupation.
    gap = [0.6]
    step = 1e-5
    def omega(mu):
        return evaluate(restored, gap, chemical_potential=mu)["grand_potential"]

    number = (omega(0.2 - step) - omega(0.2 + step)) / (2 * step)
    assert number == pytest.approx(evaluate(restored, gap)["density"][0], abs=2e-9)
    # The same window is used throughout the chemical-potential search.
    state = prescribed_state(restored, gap)
    assert state.density[0] == pytest.approx(1.2, abs=1e-9)
    assert evaluate(restored, gap, chemical_potential=state.chemical_potential)[
        "energy"
    ] == pytest.approx(state.energy)


def test_uniform_square_matches_independent_bcs_gap_equation_and_temperature():
    geometry = square_lattice(3, 4)
    attraction, mu = 3.2, -0.45
    cold = BdGProblem(
        geometry,
        SquareModel(chemical_potential=mu),
        PairingInteraction(geometry, onsite=attraction),
        temperature=0.08,
    )
    warm = replace(cold, temperature=0.3)
    kx, ky = np.meshgrid(2 * np.pi * np.arange(3) / 3, 2 * np.pi * np.arange(4) / 4)
    xi = (-2 * (np.cos(kx) + np.cos(ky)) - mu).ravel()
    gaps = []
    for problem in (cold, warm):

        def equation(delta):
            energy = np.sqrt(xi**2 + delta**2)
            return (
                attraction
                * np.mean(np.tanh(energy / (2 * problem.temperature)) / (2 * energy))
                - 1
            )

        expected = brentq(equation, 1e-9, attraction)
        state = solve(
            problem,
            uniform_state(problem, s=0.3),
            config=SelfConsistencyConfig(mixing_method="anderson"),
        )
        assert state.converged
        np.testing.assert_allclose(state.gap, expected, atol=4e-8)
        gaps.append(np.abs(state.gap).mean())
    assert gaps[0] > gaps[1]


@pytest.mark.parametrize("kagome", [False, True])
def test_free_energy_derivative_matches_unmixed_gap_equation(kagome):
    geometry = kagome_lattice(1, 2) if kagome else square_lattice(2, 2)
    interaction = PairingInteraction(
        geometry,
        onsite=1.4,
        nearest=0.8,
        second=0.6 if kagome else 0,
        diagonal=0 if kagome else 0.4,
    )
    model = (
        KagomeModel(chemical_potential=-0.3)
        if kagome
        else SquareModel(chemical_potential=-0.3)
    )
    problem = BdGProblem(
        geometry, model, interaction, magnetic=MagneticField(flux=1), temperature=0.17
    )
    rng = np.random.default_rng(92)
    gap = 0.1 * (
        rng.normal(size=interaction.n_bonds) + 1j * rng.normal(size=interaction.n_bonds)
    )
    direction = rng.normal(size=gap.size) + 1j * rng.normal(size=gap.size)
    config = SelfConsistencyConfig(
        twists=((0.2, -0.3), (-0.4, 0.5)), twist_weights=(0.4, 0.6)
    )
    result = evaluate(problem, gap, config=config)
    eps = 1e-5
    derivative = (
        evaluate(problem, gap + eps * direction, config=config)["energy"]
        - evaluate(problem, gap - eps * direction, config=config)["energy"]
    ) / (2 * eps)
    gradient = (
        interaction.metric
        * (gap - result["unconstrained_gap_update"])
        / interaction.strengths
    )
    np.testing.assert_allclose(
        derivative, 2 * np.real(np.vdot(direction, gradient)), atol=2e-8
    )
    mu = problem.model.chemical_potential
    dmu = (
        evaluate(problem, gap, config=config, chemical_potential=mu + eps)["energy"]
        - evaluate(problem, gap, config=config, chemical_potential=mu - eps)["energy"]
    ) / (2 * eps)
    np.testing.assert_allclose(dmu, -result["density"].sum(), atol=2e-8)


def test_target_density_uses_bracket_and_helmholtz_energy():
    problem = atomic(mu=-0.5, target_density=0.7)
    state = solve(
        problem,
        uniform_state(problem, s=0.3),
        config=SelfConsistencyConfig(chemical_potential_bracket=(-3, 3)),
    )
    assert state.converged
    np.testing.assert_allclose(state.density, 0.7, atol=1e-9)
    np.testing.assert_allclose(state.chemical_potential, -0.3, atol=2e-8)
    np.testing.assert_allclose(state.gap, np.sqrt(1 - 0.3**2), atol=2e-8)
    evaluation = evaluate(
        problem, state.gap, chemical_potential=state.chemical_potential
    )
    assert state.energy == pytest.approx(
        evaluation["grand_potential"] + state.chemical_potential * 0.7
    )


def test_tiny_damping_cannot_claim_convergence():
    problem = atomic()
    state = solve(
        problem,
        uniform_state(problem, s=0.1),
        config=SelfConsistencyConfig(max_iterations=3, mixing=1e-12),
    )
    assert state.status == "iterating"
    assert state.history[-1]["gap_residual"] > 0.1


def test_nonuniform_gauge_preserves_constrained_updates_density_energy_and_phase():
    geometry = kagome_lattice(2, 2)
    interaction = PairingInteraction(
        geometry, onsite=1.4, nearest=0.8, constraint=("s", "d1", "d2")
    )
    problem = BdGProblem(
        geometry,
        KagomeModel(chemical_potential=-0.2),
        interaction,
        magnetic=MagneticField(flux=1),
        temperature=0.1,
    )
    initial = uniform_state(problem, s=0.2, d1=0.3, d2=0.2j)
    phases = np.random.default_rng(2).normal(size=geometry.n_sites)
    transformed, seeded = gauge_transform(problem, initial, phases)
    a = evaluate(problem, initial.gap)
    b = evaluate(transformed, seeded.gap)
    factors = np.array(
        [np.exp(1j * (phases[b.i] + phases[b.j])) for b in interaction.bonds]
    )
    np.testing.assert_allclose(b["gap_update"], factors * a["gap_update"], atol=2e-14)
    np.testing.assert_allclose(b["density"], a["density"], atol=2e-14)
    assert b["energy"] == pytest.approx(a["energy"], abs=2e-13)
    projected = transformed.interaction.project(seeded.gap)
    np.testing.assert_allclose(projected.coefficients, [0.2, 0.3, 0.2j], atol=2e-15)
    assert projected.chirality == pytest.approx(0.06)


def test_unrestricted_seed_is_not_forced_to_retain_label():
    geometry = square_lattice(2, 2)
    problem = BdGProblem(
        geometry,
        SquareModel(chemical_potential=0.2),
        PairingInteraction(geometry, onsite=4, nearest=0.01),
    )
    initial = uniform_state(problem, s=0.4, d1=0.1j, label="s+id1")
    result = solve(problem, initial)
    assert result.converged
    coefficients = result.metadata["channel_projection"]["coefficients"]
    assert abs(coefficients[0]) > 0.1
    assert abs(coefficients[1]) < 1e-7
    assert result.metadata["seed_label"] == "s+id1"
    assert result.metadata["seed_label_is_final_symmetry"] is False


@pytest.mark.parametrize("method", ["linear", "anderson"])
def test_checkpoint_continuation_reaches_identical_branch(tmp_path, method):
    problem = atomic()
    initial = uniform_state(problem, s=0.1j)
    short = SelfConsistencyConfig(max_iterations=5, mixing_method=method)
    full = replace(short, max_iterations=200)
    path = tmp_path / "checkpoint.h5"
    partial = solve(problem, initial, config=short, checkpoint=path)
    assert not partial.converged
    loaded = BdGState.load(path, problem=problem)
    np.testing.assert_array_equal(loaded.gap, partial.gap)
    restarted = solve(problem, config=full, restart=path)
    direct = solve(problem, initial, config=full)
    assert restarted.converged and direct.converged
    np.testing.assert_allclose(restarted.gap, direct.gap, atol=1e-14)
    assert restarted.iteration == direct.iteration
    assert restarted.history == direct.history
    assert restarted.metadata["restart_kind"] == "exact_continuation"
    with pytest.raises(ValueError, match="physical inputs"):
        BdGState.load(path, problem=replace(problem, temperature=0.03))
    with pytest.raises(ValueError, match="settings changed"):
        solve(problem, config=replace(full, mixing=0.4), restart=path)
    # Corruption cannot become a successful resume.
    with h5py.File(path, "r+") as output:
        output.attrs["sha256"] = "invalid"
    with pytest.raises(ValueError, match="checksum"):
        BdGState.load(path)


def test_zero_field_conjugate_degeneracy_and_branch_comparison():
    problem = atomic()
    a = solve(problem, uniform_state(problem, s=0.2 + 0.3j))
    b = solve(problem, uniform_state(problem, s=0.2 - 0.3j))
    np.testing.assert_allclose(a.gap, b.gap.conj(), atol=1e-13)
    assert a.energy == pytest.approx(b.energy, abs=1e-13)
    comparison = compare_branches(problem, [a, b])
    assert comparison["evidence"] == "lowest_energy_among_tested"
    assert not comparison["global_minimum_established"]
    with pytest.raises(ValueError, match="stationary"):
        compare_branches(problem, [prescribed_state(problem, [0.3])])


def test_prescribed_and_relaxed_spectra_persistence_and_sum_rule(tmp_path):
    problem = atomic()
    state = solve(problem, uniform_state(problem, s=0.2))
    energies = np.linspace(-100, 100, 20001)
    spectra = compute_spectra(problem, state, energies, 0.03)
    assert spectra.metadata["spectral_sum_rule_error"] < 1e-14
    np.testing.assert_allclose(
        np.trapezoid(spectra.ldos, energies, axis=0), 1, atol=2e-4
    )
    # Nonzero chemical potential makes electron LDOS asymmetric, despite +/-E.
    assert not np.allclose(spectra.ldos, spectra.ldos[::-1])
    path = tmp_path / "sites.h5"
    spectra.save(path)
    loaded = LatticeSpectra.load(path)
    np.testing.assert_array_equal(loaded.ldos, spectra.ldos)
    with pytest.raises(FileExistsError):
        spectra.save(path)


def test_dense_resource_policy_is_explicit():
    problem = atomic()
    with pytest.raises(ValueError, match="resource policy"):
        evaluate(
            problem,
            [0.1],
            config=SelfConsistencyConfig(
                solver=DenseSolverConfig(memory_budget_bytes=1)
            ),
        )


def test_independent_problem_roundtrip_and_prescribed_target_density(tmp_path):
    from tdgl.bdg.results import fingerprint

    problem = atomic(mu=-0.4, target_density=0.8)
    problem = replace(
        problem, metadata={"energy_units": "t", "nested": {"values": [1, 2]}}
    )
    path = tmp_path / "problem.h5"
    problem.save(path)
    restored = BdGProblem.load(path)
    assert fingerprint(restored) == fingerprint(problem)
    state = prescribed_state(restored, uniform_state(restored, s=0.3, label="s"))
    np.testing.assert_allclose(state.density, 0.8, atol=1e-9)
    assert state.metadata["seed_metadata"]["seed_kind"] == "uniform"
    with pytest.raises(TypeError):
        problem.metadata["nested"]["values"] = []


def test_sparse_and_dense_equilibrium_have_same_gap_density_and_energy():
    from tdgl.bdg import SparseCorrelationConfig

    problem = atomic(temperature=0.1)
    initial = uniform_state(problem, s=0.2)
    dense = solve(problem, initial)
    sparse = solve(
        problem,
        initial,
        config=SelfConsistencyConfig(
            correlation_method="chebyshev",
            sparse_config=SparseCorrelationConfig(tolerance=1e-12),
        ),
    )
    assert sparse.converged
    np.testing.assert_allclose(sparse.gap, dense.gap, atol=1e-10)
    np.testing.assert_allclose(sparse.density, dense.density, atol=1e-10)
    assert sparse.energy == pytest.approx(dense.energy, abs=1e-10)
    assert (
        sparse.metadata["correlation_diagnostics"][0][
            "full_correlation_matrix_allocated"
        ]
        is False
    )
