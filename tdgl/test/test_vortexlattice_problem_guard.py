"""Twist reduction and symmetry sectors require an invariant PROBLEM, not only an invariant gap."""

import numpy as np
import pytest

from tdgl.bdg import (
    BdGProblem,
    MagneticField,
    PairingInteraction,
    PairingState,
    SelfConsistencyConfig,
    SquareModel,
    evaluate,
    periodic_vortex_state,
    square_lattice,
    twist_grid,
)
from tdgl.vortexlattice import magnetic_inversion, magnetic_translation, require_problem_invariant
from tdgl.vortexlattice.convergence import contraction_spectrum
from tdgl.vortexlattice.geometry import arrangement_coefficients
from tdgl.vortexlattice.quadrature import reduced_evaluate, require_symmetric, twist_orbits


def _problem(disorder=None, shape=(8, 8)):
    geometry = square_lattice(*shape)
    return BdGProblem(
        geometry, SquareModel(1.0, -1.5), PairingInteraction(geometry, onsite=1.6),
        temperature=0.05, magnetic=MagneticField(1), disorder=disorder,
    )


def _uniform_gap(problem):
    """Square-arrangement vortex gap: invariant under T(1,1) and I(1,1) of the clean problem."""
    seed = PairingState(0.2 * np.ones(problem.interaction.n_bonds, complex))
    return np.asarray(periodic_vortex_state(
        problem, seed=seed, coefficients=arrangement_coefficients(problem, "square")).gap)


def _ops(problem):
    return [magnetic_translation(problem, (1, 1)), magnetic_inversion(problem, (1, 1))]


def test_clean_problem_passes_and_reduction_matches_full_evaluation():
    problem = _problem()
    records = require_problem_invariant(_ops(problem))
    assert all(r["disorder_residual"] == 0 and not r["basis_override"] for r in records)
    gap = _uniform_gap(problem)
    config = SelfConsistencyConfig(twists=twist_grid(2))
    reduced = reduced_evaluate(problem, gap, [magnetic_translation(problem, (1, 1))], config=config)
    full = evaluate(problem, gap, config=config)
    np.testing.assert_allclose(reduced["gap_update"], full["gap_update"], atol=1e-12)


def test_symmetric_potential_is_accepted():
    problem0 = _problem()
    pos = np.asarray(problem0.geometry.positions)
    # period-4 potential: invariant under the (1/2,1/2) translation of an 8x8 cell
    v = 0.1 * np.cos(2 * np.pi * pos[:, 0] / 4) * np.cos(2 * np.pi * pos[:, 1] / 4)
    problem = _problem(disorder=v)
    require_problem_invariant([magnetic_translation(problem, (1, 1))])


def test_impurity_breaks_the_problem_symmetry_even_when_the_gap_is_symmetric():
    v = np.zeros(64)
    v[3] = 0.5  # one impurity
    problem = _problem(disorder=v)
    gap = _uniform_gap(problem)
    ops = _ops(problem)
    # The gap alone looks symmetric ...
    assert all(op.symmetry_residual(gap)["relative_residual"] < 1e-9 for op in ops)
    # ... but the Hamiltonian is not, so reduction and sectors refuse.
    with pytest.raises(ValueError, match="not invariant under"):
        require_problem_invariant(ops)
    with pytest.raises(ValueError, match="site potential"):
        require_symmetric(ops, gap)
    with pytest.raises(ValueError, match="site potential"):
        reduced_evaluate(problem, gap, ops, config=SelfConsistencyConfig(twists=twist_grid(2)))
    with pytest.raises(ValueError, match="site potential"):
        contraction_spectrum(problem, gap, config=SelfConsistencyConfig(twists=twist_grid(2)),
                             sector=[(ops[0], 1)], count=1)


def test_reduction_would_be_wrong_for_the_impure_problem():
    """Why the guard matters: with an impurity, the orbit-reduced sum differs from the full one."""
    v = np.zeros(64)
    v[3] = 0.5
    problem = _problem(disorder=v)
    gap = _uniform_gap(problem)
    config = SelfConsistencyConfig(twists=twist_grid(2))
    full = evaluate(problem, gap, config=config)["density"]
    op = magnetic_translation(problem, (1, 1))
    assert np.max(np.abs(op.transform_sites(full) - full)) > 1e-4


@pytest.mark.parametrize("cutoff", [None, {"energy": 0.7, "width": 0.15}])
def test_channel_kernel_invariance_is_checked_before_reduction_and_sector_labels(monkeypatch, cutoff):
    """C6: changing only off-diagonal kernel phases can break the problem symmetry."""
    from scipy.sparse import diags

    lattice = square_lattice(4, 4)
    problem = BdGProblem(
        lattice, SquareModel(1.0, -1.5),
        PairingInteraction(lattice, nearest_channels={"s": 1.0, "d": 2.0, "odd": 0.5}),
        temperature=0.1, magnetic=MagneticField(1), pairing_cutoff=cutoff,
    )
    op = magnetic_inversion(problem)
    kernel = problem.interaction.kernel
    assert require_problem_invariant([op])[0]["kernel_residual"] < 1e-12
    seed = np.random.default_rng(321).normal(size=kernel.shape[0])
    gap = 0.03 * (seed + op.transform_gap(seed))
    config = SelfConsistencyConfig(twists=np.asarray(twist_grid(2)) + np.pi / 2)
    reduced = reduced_evaluate(problem, gap, [op], config=config)
    full = evaluate(problem, gap, config=config)
    assert reduced["twist_reduction"]["eigensolves"] == 2
    np.testing.assert_allclose(reduced["gap_update"], full["gap_update"], atol=1e-12)
    assert reduced["grand_potential"] == pytest.approx(full["grand_potential"], abs=1e-12)
    settings = dict(config=config, sector=[(op, 1)], count=2, max_steps=6)
    full_spectrum = contraction_spectrum(problem, gap, **settings)
    reduced_spectrum = contraction_spectrum(problem, gap, reduce_twists=True, **settings)
    np.testing.assert_allclose(reduced_spectrum["eigenvalues"], full_spectrum["eigenvalues"],
                               rtol=1e-9, atol=1e-10)
    assert reduced_spectrum["eigensolves"] * 2 == full_spectrum["eigensolves"]

    # A spatial phase defect in the test kernel preserves Hermiticity, its
    # eigenvalues, all diagonal entries, and the normal-state Hamiltonian.
    phases = np.ones(kernel.shape[0], complex)
    phases[0] = 1j
    moved = diags(phases) @ kernel @ diags(phases.conj())
    monkeypatch.setattr(PairingInteraction, "kernel", property(lambda interaction: moved))
    for check in (
        lambda: require_problem_invariant([op]),
        lambda: twist_orbits(config.twists, config.twist_weights, [op]),
        lambda: reduced_evaluate(problem, gap, [op], config=config),
        lambda: contraction_spectrum(problem, gap, sector=[(op, 1)]),
    ):
        with pytest.raises(ValueError, match="pairing kernel is not invariant"):
            check()


@pytest.mark.parametrize("py,invariant", [(1.5, True), (-0.75, False)])
def test_quarter_turn_checks_the_signed_triplet_shell(py, invariant):
    from dataclasses import replace
    from tdgl.vortexlattice.symmetry import identity

    lattice = square_lattice(4, 4)
    problem = BdGProblem(
        lattice, SquareModel(1.0, -1.5),
        PairingInteraction(lattice, pairing_sector="triplet_dz",
                           nearest_channels={"px": 1.5, "py": py, "even": -0.5}),
    )
    # At zero flux and Gamma, C4 merely carries the two endpoints of a
    # directed pair. Reversing to the stored orientation contributes -1.
    lookup = {tuple(cell): i for i, cell in enumerate(lattice.cells)}
    sites = np.array([lookup[(-y % 4, x)] for x, y in lattice.cells])
    bonds = problem.interaction.bonds
    edges = {(b.i, b.j): (k, 1) for k, b in enumerate(bonds)}
    edges.update({(b.j, b.i): (k, -1) for k, b in enumerate(bonds)})
    sources = np.empty(len(bonds), int)
    factors = np.empty(len(bonds), complex)
    for old, bond in enumerate(bonds):
        new, sign = edges[(sites[bond.i], sites[bond.j])]
        sources[new], factors[new] = old, sign
    rotation = replace(identity(problem), name="C4 at Gamma", site_map=sites,
                       _gap_sources=sources, _gap_factors=factors)
    if invariant:
        assert require_problem_invariant([rotation])[0]["kernel_residual"] < 1e-12
    else:
        with pytest.raises(ValueError, match="pairing kernel is not invariant"):
            require_problem_invariant([rotation])


@pytest.mark.parametrize("cross_shell", [False, True])
def test_strong_onsite_shell_cannot_hide_weak_kernel_asymmetry(monkeypatch, cross_shell):
    from scipy.sparse import csr_matrix, diags

    lattice = square_lattice(4, 4)
    problem = BdGProblem(
        lattice, SquareModel(1, -1.5),
        PairingInteraction(lattice, onsite=1e18, nearest_channels={"s": 1, "d": 2, "odd": 0.5}),
        magnetic=MagneticField(1),
    )
    op = magnetic_inversion(problem)
    assert require_problem_invariant([op])[0]["kernel_residual"] < 1e-12
    kernel = problem.interaction.kernel
    nn = next(k for k, bond in enumerate(problem.interaction.bonds) if bond.shell == "nearest")
    if cross_shell:
        # No physical input currently requests an onsite–NN block. An
        # unexpected off-diagonal block must still participate in the guard.
        defect = csr_matrix(([1j, -1j], ([0, nn], [nn, 0])), shape=kernel.shape)
        changed = kernel + defect
    else:
        phases = np.ones(kernel.shape[0], complex)
        phases[nn] = 1j
        changed = diags(phases) @ kernel @ diags(phases.conj())
    monkeypatch.setattr(PairingInteraction, "kernel", property(lambda interaction: changed))
    with pytest.raises(ValueError, match="pairing kernel is not invariant"):
        require_problem_invariant([op])


def test_repulsive_gap_spectrum_tracks_negative_unmixed_eigenvalue():
    lattice = square_lattice(1, 1)
    problem = BdGProblem(
        lattice, SquareModel(1, -1.5), PairingInteraction(lattice, onsite=-12.0),
        temperature=0.1,
    )
    gap = np.zeros(1, complex)
    spectrum = contraction_spectrum(problem, gap, count=1, step=1e-5)
    expected = -12.0 * np.tanh(2.5 / (2 * problem.temperature)) / (2 * 2.5)
    assert spectrum["eigenvalues"][0] == pytest.approx(expected, abs=1e-9)
    assert spectrum["nontrivial_spectral_radius"] == pytest.approx(abs(expected), abs=1e-9)
    # The normal state with pure on-site repulsion is the physical ground state:
    # lambda < -1 only makes the unmixed iteration oscillate (not a saddle).
    assert spectrum["largest_nontrivial_real_part"] == pytest.approx(expected, abs=1e-9)
    assert spectrum["unstable"] is False and spectrum["unmixed_iteration_oscillatory"] is True
    assert spectrum["distance_per_unit_residual"] is None


def test_signed_arnoldi_flags_a_real_saddle_as_unstable():
    # On-site repulsion with a strong NN attraction: the normal state is a saddle
    # (a pairing eigenvalue above one), which the Arnoldi path must report exactly
    # like the Lanczos path, independent of the repulsive (negative) eigenvalue.
    lattice = square_lattice(1, 1)
    problem = BdGProblem(
        lattice, SquareModel(1, -1.5), PairingInteraction(lattice, onsite=-0.5, nearest=4.0),
        temperature=0.1,
    )
    spectrum = contraction_spectrum(problem, np.zeros(3, complex), count=3, step=1e-5)
    assert spectrum["largest_nontrivial_real_part"] > 1
    assert spectrum["unstable"] is True and spectrum["unmixed_iteration_oscillatory"] is False


def test_nonnormal_arnoldi_retains_complex_pairs_and_restarts():
    lattice = square_lattice(1, 1)
    problem = BdGProblem(lattice, SquareModel(1, -1.5), PairingInteraction(lattice, onsite=-1.0))
    gap = np.zeros(1, complex)
    matrix = np.array([[0.1, 1.0], [-3.0, 0.2]])

    def update(value):
        x, y = matrix @ np.array([value[0].real, value[0].imag])
        return np.array([x + 1j * y])

    checkpoints = []
    first = contraction_spectrum(
        problem, gap, count=2, max_steps=1, evaluator=update,
        checkpoint=lambda *state: checkpoints.append(state),
    )
    assert not first["arnoldi_converged"] and first["unstable"] is None
    final = contraction_spectrum(problem, gap, count=2, evaluator=update, resume=checkpoints[-1])
    values = np.asarray(final["eigenvalues"]) + 1j * np.asarray(final["eigenvalues_imaginary"])
    np.testing.assert_allclose(np.sort_complex(values), np.sort_complex(np.linalg.eigvals(matrix)))
    assert final["evaluations"] == 2 and final["arnoldi_converged"]
    np.testing.assert_allclose(matrix @ final["modes"], final["modes"] * values)
    marginal = contraction_spectrum(problem, gap, count=1, evaluator=lambda value: -value)
    # lambda = -1: not a saddle (real part below one); the unmixed-iteration
    # oscillation flag is undecided exactly at |lambda| = 1.
    assert marginal["arnoldi_converged"] and marginal["unstable"] is False
    assert marginal["unmixed_iteration_oscillatory"] is None


def test_channel_spectrum_only_perturbs_the_physical_range():
    lattice = square_lattice(1, 1)
    problem = BdGProblem(
        lattice, SquareModel(1.0, -1.5),
        PairingInteraction(lattice, nearest_channels={"s": 0.0, "d": 1.7, "odd": 0.0}),
    )
    interaction = problem.interaction
    def update(direction):
        np.testing.assert_allclose(direction, interaction.constrain(direction), atol=1e-13)
        return 0.75 * direction.real + 0.25j * direction.imag

    spectrum = contraction_spectrum(problem, np.zeros(interaction.n_bonds), count=2, evaluator=update)
    np.testing.assert_allclose(spectrum["eigenvalues"], [0.75, 0.25])
    assert spectrum["arnoldi_converged"] and not spectrum["unstable"]
