"""Independent dense/refinement controls for selected sparse correlations."""

from dataclasses import replace

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import expit

from tdgl.bdg.geometry import kagome_lattice, square_lattice
from tdgl.bdg.hamiltonian import hamiltonian, normal_matrix, pairing_expectations
from tdgl.bdg.magnetic import MagneticField, gauge_transform
from tdgl.bdg.models import KagomeModel, SquareModel
from tdgl.bdg.pairing import PairingInteraction
from tdgl.bdg.problem import BdGProblem, PairingState, uniform_state
from tdgl.bdg.solvers import dense_correlations
from tdgl.bdg.sparse import SparseCorrelationConfig, sparse_evaluate, spectral_bounds


def _problem(kind="square", *, magnetic=False, open_boundary=False, tiny=False):
    boundary = "open" if open_boundary else "periodic"
    if kind == "square":
        geometry = square_lattice(2, 3, boundary=boundary)
        model = SquareModel(1.0, -0.23, hopping_y=0.83, diagonal_hopping=-0.11)
        interaction = PairingInteraction(
            geometry, onsite=1.2, nearest=0.8, diagonal=0.7
        )
    else:
        geometry = kagome_lattice(1 if tiny else 2, 1, boundary=boundary)
        if tiny:
            # A translated Landau patch supplies nontrivial holonomies: the
            # two twist traces differ, exposing the Nambu normal-order term.
            geometry = replace(geometry, positions=geometry.positions + [0.137, 0.091])
        model = KagomeModel(1.0, -0.31, second_hopping=0.17)
        interaction = PairingInteraction(geometry, onsite=1.1, nearest=0.8, second=0.6)
    field = MagneticField(
        flux=(0.37 if open_boundary else 1) if magnetic else 0,
        gauge_phase=np.linspace(-0.4, 0.3, geometry.n_sites),
    )
    problem = BdGProblem(
        geometry,
        model,
        interaction,
        temperature=0.19,
        magnetic=field,
        disorder=np.linspace(-0.12, 0.21, geometry.n_sites),
    )
    seed = uniform_state(problem, s=0.21, d1=0.03 + 0.07j, d2=-0.05j)
    gap = PairingState(seed.gap * (1 + 0.13 * np.sin(np.arange(len(seed.gap)))))
    return problem, gap, ((0, 0) if open_boundary else (0.37, -0.29))


@pytest.mark.parametrize(
    "kind,magnetic,open_boundary",
    [
        ("square", False, False),
        ("square", True, False),
        ("square", True, True),
        ("kagome", False, False),
        ("kagome", True, False),
    ],
)
def test_selected_correlations_match_complete_dense_eigensystem(
    kind, magnetic, open_boundary
):
    problem, gap, twist = _problem(kind, magnetic=magnetic, open_boundary=open_boundary)
    matrix = hamiltonian(problem, gap, twist)
    trace = normal_matrix(problem, -np.asarray(twist)).diagonal().sum()
    dense = dense_correlations(matrix, problem.temperature, normal_trace=trace)
    sparse = sparse_evaluate(
        problem,
        gap,
        twist,
        SparseCorrelationConfig(moments=32, tolerance=2e-10, block_size=2),
    )
    np.testing.assert_allclose(sparse["density"], dense.density, rtol=0, atol=2e-10)
    np.testing.assert_allclose(
        sparse["pair_expectations"],
        pairing_expectations(problem, dense.anomalous, twist),
        rtol=0,
        atol=2e-10,
    )
    assert sparse["electronic_grand_potential"] == pytest.approx(
        dense.electronic_grand_potential, abs=problem.n_sites * 2e-10
    )
    n = problem.n_sites
    expected = []
    for bond in problem.geometry.bonds:
        link = -problem.model.bond_hopping(bond) * problem.magnetic.link(
            problem.geometry, bond
        )
        phase = np.exp(1j * np.asarray(twist) @ bond.image)
        hp, hm = link * phase, link * phase.conjugate()
        value = -2 * np.imag(
            hp * dense.occupation[bond.j, bond.i]
            + hm.conjugate() * dense.occupation[n + bond.j, n + bond.i]
        )
        if bond.i == bond.j:
            value -= 2 * np.imag(hm)
        expected.append(value)
    np.testing.assert_allclose(sparse["bond_currents"], expected, rtol=0, atol=2e-10)
    assert sparse["numerical_error"] <= 2e-10
    assert sparse["approximation"]["moments"] > 32
    assert "eigensystem" not in sparse


def test_tiny_magnetic_normal_state_has_both_spin_sector_free_energies():
    problem, seed, twist = _problem("kagome", magnetic=True, tiny=True)
    gap = np.zeros_like(seed.gap)
    plus, minus = [
        np.linalg.eigh(normal_matrix(problem, sign * np.asarray(twist)).toarray())
        for sign in (1, -1)
    ]
    assert abs(plus[0].sum() - minus[0].sum()) > 1e-3
    expected_energy = sum(
        -problem.temperature * np.logaddexp(0, -values / problem.temperature).sum()
        for values, _ in (plus, minus)
    )
    expected_density = sum(
        (abs(vectors) ** 2) @ expit(-values / problem.temperature)
        for values, vectors in (plus, minus)
    )
    result = sparse_evaluate(problem, gap, twist)
    np.testing.assert_allclose(result["density"], expected_density, atol=2e-11)
    assert result["electronic_grand_potential"] == pytest.approx(
        expected_energy, abs=2e-11
    )


def test_bond_currents_include_self_image_normal_ordering_derivative():
    problem, gap, twist = _problem("kagome", magnetic=True, tiny=True)
    matrix = hamiltonian(problem, gap, twist).toarray()
    trace = normal_matrix(problem, -np.asarray(twist)).diagonal().sum().real
    sparse = sparse_evaluate(problem, gap, twist)
    n = problem.n_sites
    selected = [
        next(i for i, b in enumerate(problem.geometry.bonds) if b.i != b.j),
        next(i for i, b in enumerate(problem.geometry.bonds) if b.i == b.j),
    ]
    for index in selected:
        bond = problem.geometry.bonds[index]
        link = -problem.model.bond_hopping(bond) * problem.magnetic.link(
            problem.geometry, bond
        )
        phase = np.exp(1j * np.asarray(twist) @ bond.image)
        hp, hm = link * phase, link * phase.conjugate()
        energies = []
        for step in (-1e-5, 1e-5):
            changed = matrix.copy()
            dp, dm = hp * np.expm1(1j * step), hm * np.expm1(1j * step)
            i, j = bond.i, bond.j
            changed[i, j] += dp
            changed[j, i] += dp.conjugate()
            changed[n + i, n + j] -= dm.conjugate()
            changed[n + j, n + i] -= dm
            trace_step = trace + (2 * dm.real if i == j else 0)
            energies.append(
                trace_step
                - problem.temperature
                * np.logaddexp(
                    0, -np.linalg.eigvalsh(changed) / problem.temperature
                ).sum()
            )
        derivative = (energies[1] - energies[0]) / 2e-5
        assert sparse["bond_currents"][index] == pytest.approx(derivative, abs=2e-9)


def test_gauge_covariance_including_pair_update_and_currents():
    problem, gap, twist = _problem("kagome", magnetic=True)
    phases = np.linspace(-0.51, 0.29, problem.n_sites) ** 2
    transformed, shifted = gauge_transform(problem, gap, phases)
    one, two = sparse_evaluate(problem, gap, twist), sparse_evaluate(
        transformed, shifted, twist
    )
    factors = np.array(
        [np.exp(1j * (phases[b.i] + phases[b.j])) for b in problem.interaction.bonds]
    )
    np.testing.assert_allclose(
        two["pair_expectations"], one["pair_expectations"] * factors, atol=2e-12
    )
    np.testing.assert_allclose(two["density"], one["density"], atol=2e-12)
    np.testing.assert_allclose(two["bond_currents"], one["bond_currents"], atol=2e-12)
    assert two["electronic_grand_potential"] == pytest.approx(
        one["electronic_grand_potential"], abs=2e-12
    )


def test_spectral_bounds_and_polynomial_refinement():
    from numpy.polynomial.chebyshev import chebval
    from tdgl.bdg.sparse import _polynomial_plan

    problem, gap, twist = _problem("square", magnetic=True)
    matrix = hamiltonian(problem, gap, twist)
    values = np.linalg.eigvalsh(matrix.toarray())
    low, high = spectral_bounds(matrix)
    assert low <= values.min() <= values.max() <= high
    center, radius = (high + low) / 2, (high - low) / 2
    coefficients, diagnostics = _polynomial_plan(
        center,
        radius,
        problem.temperature,
        SparseCorrelationConfig(moments=16, tolerance=1e-7),
    )
    exact = (
        expit(-values / problem.temperature),
        -problem.temperature * np.logaddexp(0, -values / problem.temperature),
    )
    for index, bound in enumerate(
        ("fermi_polynomial_error_bound", "energy_polynomial_error_bound")
    ):
        error = np.max(
            abs(chebval((values - center) / radius, coefficients[index]) - exact[index])
        )
        assert error <= diagnostics[bound] + 2e-14
    trace = normal_matrix(problem, -np.asarray(twist)).diagonal().sum()
    dense = dense_correlations(matrix, problem.temperature, normal_trace=trace)
    errors = []
    for tolerance in (1e-4, 1e-11):
        result = sparse_evaluate(
            problem,
            gap,
            twist,
            SparseCorrelationConfig(moments=16, tolerance=tolerance),
        )
        error = max(
            np.max(abs(result["density"] - dense.density)),
            abs(result["electronic_grand_potential"] - dense.electronic_grand_potential)
            / problem.n_sites,
        )
        assert error <= tolerance
        errors.append(error)
    assert errors[1] < errors[0]


def test_blocking_never_uses_dense_conversion_or_eigensolver(monkeypatch):
    problem, gap, twist = _problem("kagome", magnetic=True)
    reference = sparse_evaluate(
        problem, gap, twist, SparseCorrelationConfig(block_size=1)
    )

    def forbidden(*args, **kwargs):
        pytest.fail(
            "Sparse evaluation attempted dense matrix conversion or diagonalization"
        )

    monkeypatch.setattr(sp.csr_matrix, "toarray", forbidden)
    monkeypatch.setattr("tdgl.bdg.solvers.eigh", forbidden)
    blocked = sparse_evaluate(
        problem, gap, twist, SparseCorrelationConfig(block_size=3)
    )
    for key in ("density", "pair_expectations", "bond_currents"):
        np.testing.assert_allclose(blocked[key], reference[key], atol=2e-13)
    assert not blocked["approximation"]["full_correlation_matrix_allocated"]
    assert blocked["electronic_grand_potential"] == pytest.approx(
        reference["electronic_grand_potential"], abs=2e-13
    )


def test_uncertified_zero_temperature_and_insufficient_resources_rejected():
    problem, gap, twist = _problem()
    with pytest.raises(ValueError, match="positive temperature"):
        sparse_evaluate(replace(problem, temperature=0), gap, twist)
    with pytest.raises(ValueError, match="accuracy was not reached"):
        sparse_evaluate(
            problem, gap, twist, SparseCorrelationConfig(moments=8, max_moments=8)
        )
    with pytest.raises(ValueError, match="workspace"):
        sparse_evaluate(
            problem, gap, twist, SparseCorrelationConfig(memory_budget_bytes=1)
        )


@pytest.mark.parametrize(
    "updates",
    [
        {"moments": 1},
        {"moments": 64, "max_moments": 32},
        {"block_size": 0},
        {"tolerance": 0},
        {"tolerance": np.nan},
    ],
)
def test_sparse_configuration_validation(updates):
    with pytest.raises(ValueError):
        SparseCorrelationConfig(**updates)


def test_sparse_fixed_point_matches_dense_with_density_twists_and_gauge_currents():
    from tdgl.bdg.self_consistency import SelfConsistencyConfig, evaluate, solve

    geometry = kagome_lattice(1, 1)
    interaction = PairingInteraction(geometry, onsite=3.5, constraint=("s",))
    problem = BdGProblem(
        geometry,
        KagomeModel(0.35, -0.2, second_hopping=0.035),
        interaction,
        temperature=0.35,
        magnetic=MagneticField(flux=1),
        target_density=0.9,
    )
    seed = uniform_state(problem, s=0.7)
    config = SelfConsistencyConfig(
        max_iterations=100,
        mixing=0.65,
        gap_atol=1e-9,
        gap_rtol=1e-7,
        density_tolerance=1e-7,
        energy_tolerance=1e-8,
        twists=((0.37, -0.29), (-0.37, 0.29)),
        sparse_config=SparseCorrelationConfig(moments=32, tolerance=1e-11),
    )
    dense = solve(problem, seed, config=config)
    sparse_config = replace(config, correlation_method="chebyshev")
    sparse = solve(problem, seed, config=sparse_config)
    assert dense.converged and sparse.converged
    assert np.min(abs(sparse.gap)) > 1
    np.testing.assert_allclose(sparse.gap, dense.gap, rtol=0, atol=2e-8)
    np.testing.assert_allclose(sparse.density, dense.density, rtol=0, atol=2e-10)
    assert sparse.density.mean() == pytest.approx(0.9, abs=1e-7)
    assert sparse.chemical_potential == pytest.approx(
        dense.chemical_potential, abs=2e-10
    )
    assert sparse.energy == pytest.approx(dense.energy, abs=2e-10)
    np.testing.assert_allclose(
        sparse.metadata["bond_currents"], dense.metadata["bond_currents"], atol=2e-10
    )
    phases = np.array([0.17, -0.31, 0.24])
    transformed, shifted = gauge_transform(problem, PairingState(sparse.gap), phases)
    original = evaluate(
        problem,
        sparse.gap,
        config=sparse_config,
        chemical_potential=sparse.chemical_potential,
    )
    gauged = evaluate(
        transformed,
        shifted,
        config=sparse_config,
        chemical_potential=sparse.chemical_potential,
    )
    factors = np.array(
        [np.exp(1j * (phases[b.i] + phases[b.j])) for b in interaction.bonds]
    )
    np.testing.assert_allclose(
        gauged["gap_update"], original["gap_update"] * factors, atol=2e-11
    )
    np.testing.assert_allclose(
        gauged["bond_currents"], original["bond_currents"], atol=2e-11
    )
    np.testing.assert_allclose(gauged["density"], original["density"], atol=2e-11)
    assert gauged["energy"] == pytest.approx(original["energy"], abs=2e-11)


def test_changed_code_object_resume_rejected_and_explicit_warm_start_allowed(
    tmp_path, monkeypatch
):
    from tdgl.bdg import results, self_consistency

    problem, seed, _ = _problem()
    config = self_consistency.SelfConsistencyConfig(max_iterations=2)
    original = self_consistency.solve(problem, seed, config=config)
    checkpoint = tmp_path / "original.h5"
    original.save(checkpoint, problem=problem)
    producing_code = original.metadata["code_identity"]
    monkeypatch.setattr(results, "code_identity", lambda: "new-implementation")
    monkeypatch.setattr(self_consistency, "code_identity", lambda: "new-implementation")
    loaded = results.BdGState.load(
        checkpoint, problem=problem, require_code_identity=False
    )
    assert loaded.metadata["code_identity"] == producing_code
    with pytest.raises(ValueError, match="code identity changed"):
        self_consistency.solve(
            problem, restart=loaded, config=replace(config, max_iterations=3)
        )
    warm = self_consistency.solve(
        problem, initial=loaded.gap, config=replace(config, max_iterations=1)
    )
    assert warm.metadata["restart_kind"] == "initial_state"
    assert warm.metadata["code_identity"] == "new-implementation"
    # Re-saving a historic state must retain its producing source identity.
    copied = tmp_path / "copy.h5"
    loaded.save(copied, problem=problem)
    restored = results.BdGState.load(copied, require_code_identity=False)
    assert restored.metadata["code_identity"] == producing_code


def test_sparse_gap_preflight_still_checks_dense_final_spectrum_budget():
    from tdgl.bdg.capabilities import bdg_capabilities
    from tdgl.bdg.self_consistency import SelfConsistencyConfig
    from tdgl.bdg.solvers import DenseSolverConfig

    problem, _, _ = _problem("kagome")
    config = SelfConsistencyConfig(
        correlation_method="chebyshev", solver=DenseSolverConfig(max_sites=1)
    )
    report = bdg_capabilities(problem, mode="relax_then_spectrum", config=config)
    assert report["gap_method"] == "chebyshev"
    assert report["final_spectrum_method"] == "dense"
    assert not report["final_spectrum_resource_supported"]
    assert not report["configuration_supported"]


def test_constrained_error_bound_handles_unequal_attractions_and_near_dependent_basis():
    from tdgl.bdg.self_consistency import _gap_error_amplification

    geometry = square_lattice(2, 2)
    original = PairingInteraction(geometry, onsite=2.1, nearest=0.17)
    basis = np.zeros_like(original.basis)
    basis[:, 0] = 1
    basis[:, 1] = 1 + 1e-8 * np.linspace(-1, 1, len(basis))
    interaction = replace(original, constraint=("s", "d1"), basis_override=basis)
    amplification = _gap_error_amplification(interaction)
    assert np.isfinite(amplification)
    for phase in (0.0, 0.37, 1.2):
        error = np.exp(1j * (np.arange(len(basis)) * phase))
        propagated = interaction.constrain(interaction.strengths * error)
        assert np.max(abs(propagated)) <= amplification * (1 + 1e-7)
