"""Independent analytic checks for the generic microscopic lattice core."""

import numpy as np
import pytest

from tdgl.bdg.geometry import square_lattice, kagome_lattice
from tdgl.bdg.models import SquareModel, KagomeModel
from tdgl.bdg.magnetic import MagneticField, gauge_transform, time_reversal
from tdgl.bdg.pairing import PairingInteraction
from tdgl.bdg.problem import BdGProblem, PairingState, uniform_state, vortex_state
from tdgl.bdg.hamiltonian import (
    normal_matrix,
    pairing_matrix,
    hamiltonian,
    pairing_basis_matrices,
    pairing_expectations,
)


@pytest.mark.parametrize(
    "builder,counts",
    [
        (square_lattice, {"nearest": 2, "diagonal": 2}),
        (kagome_lattice, {"nearest": 6, "second": 9}),
    ],
)
@pytest.mark.parametrize("shape", [(1, 1), (1, 3), (2, 2), (3, 4)])
def test_periodic_bond_count_includes_parallel_image_edges(builder, counts, shape):
    lattice = builder(*shape)
    for shell, per_cell in counts.items():
        assert len(lattice.shell(shell)) == per_cell * np.prod(shape)
    assert len({(b.i, b.j, b.image) for b in lattice.bonds}) == len(lattice.bonds)
    if shape == (1, 1):
        assert any(b.image != (0, 0) for b in lattice.bonds)
    assert not lattice.positions.flags.writeable


@pytest.mark.parametrize(
    "builder,model",
    [
        (
            square_lattice,
            SquareModel(
                hopping=1.1,
                hopping_y=0.7,
                diagonal_hopping=0.23,
                chemical_potential=-0.6,
            ),
        ),
        (
            kagome_lattice,
            KagomeModel(hopping=1.2, second_hopping=0.17, chemical_potential=0.3),
        ),
    ],
)
@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (3, 2)])
def test_real_space_bands_match_independent_bloch_formula(builder, model, shape):
    lattice = builder(*shape, spacing=1.3)
    problem = BdGProblem(lattice, model, PairingInteraction(lattice, onsite=1))
    twist = np.array([0.27, -0.43])
    actual = np.linalg.eigvalsh(normal_matrix(problem, twist).toarray())
    expected = []
    for mx in range(shape[0]):
        for my in range(shape[1]):
            q = (2 * np.pi * np.array([mx, my]) + twist) / np.array(shape)
            k = np.linalg.solve(lattice.bravais, q)
            expected.extend(np.linalg.eigvalsh(model.bloch_hamiltonian(k, spacing=1.3)))
    np.testing.assert_allclose(actual, np.sort(expected), atol=1e-12)


def test_kagome_flat_band_and_dirac_point():
    model = KagomeModel()
    for momentum in ([0.0, 0.0], [0.39, 0.81], [2.6, -0.7]):
        assert np.linalg.eigvalsh(model.bloch_hamiltonian(momentum))[
            -1
        ] == pytest.approx(2.0)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(model.bloch_hamiltonian([0.0, 0.0])),
        [-4.0, 2.0, 2.0],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(model.bloch_hamiltonian([4 * np.pi / 3, 0.0])),
        [-1.0, -1.0, 2.0],
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "builder,model,options",
    [
        (square_lattice, SquareModel(), {"diagonal": 0.7}),
        (kagome_lattice, KagomeModel(), {"second": 0.7}),
    ],
)
def test_singlet_particle_hole_gauge_and_time_reversal(builder, model, options):
    lattice = builder(2, 3)
    interaction = PairingInteraction(
        lattice, onsite=1.2, nearest=0.8, constraint=("s", "d1", "d2"), **options
    )
    disorder = np.random.default_rng(7).normal(size=lattice.n_sites)
    problem = BdGProblem(
        lattice, model, interaction, magnetic=MagneticField(1), disorder=disorder
    )
    state = uniform_state(problem, s=0.12, d1=0.13 + 0.07j, d2=-0.03 + 0.11j)
    twist = np.array([0.21, -0.37])
    plus = hamiltonian(problem, state, twist).toarray()
    minus = hamiltonian(problem, state, -twist).toarray()
    np.testing.assert_allclose(plus, plus.conjugate().T, atol=1e-14)
    np.testing.assert_allclose(
        pairing_matrix(problem, state, twist).toarray(),
        pairing_matrix(problem, state, -twist).toarray().T,
        atol=1e-14,
    )
    n = lattice.n_sites
    cy = np.block(
        [[np.zeros((n, n)), -1j * np.eye(n)], [1j * np.eye(n), np.zeros((n, n))]]
    )
    np.testing.assert_allclose(cy @ minus.conjugate() @ cy, -plus, atol=1e-14)
    phases = np.random.default_rng(8).normal(size=n)
    changed, changed_state = gauge_transform(problem, state, phases)
    unitary = np.diag(np.concatenate((np.exp(1j * phases), np.exp(-1j * phases))))
    np.testing.assert_allclose(
        hamiltonian(changed, changed_state, twist).toarray(),
        unitary @ plus @ unitary.conjugate().T,
        atol=2e-14,
    )
    projection = problem.interaction.project(state)
    transformed_projection = changed.interaction.project(changed_state)
    np.testing.assert_allclose(
        projection.coefficients, transformed_projection.coefficients, atol=1e-13
    )
    assert transformed_projection.chirality == pytest.approx(projection.chirality)
    trial = PairingState(
        np.random.default_rng(9).normal(size=interaction.n_bonds)
        + 1j * np.random.default_rng(10).normal(size=interaction.n_bonds)
    )
    _, changed_trial = gauge_transform(problem, trial, phases)
    constrained = PairingState(interaction.constrain(trial))
    _, expected_constrained = gauge_transform(problem, constrained, phases)
    np.testing.assert_allclose(
        changed.interaction.constrain(changed_trial),
        expected_constrained.gap,
        atol=1e-13,
    )
    p1, p2 = interaction.project(trial), changed.interaction.project(changed_trial)
    assert p1.residual_norm == pytest.approx(p2.residual_norm)
    partner, partner_state = time_reversal(problem, state)
    np.testing.assert_allclose(
        hamiltonian(partner, partner_state, -twist).toarray(),
        plus.conjugate(),
        atol=1e-14,
    )


def test_magnetic_flux_is_uniform_across_all_square_seams():
    nx, ny = 3, 4
    lattice = square_lattice(nx, ny)
    field = MagneticField(1)
    links = {}
    for bond in lattice.shell("nearest"):
        links[bond.i, bond.j, bond.image] = field.link(lattice, bond)
        links[bond.j, bond.i, tuple(-np.asarray(bond.image))] = field.link(
            lattice, bond
        ).conjugate()
    for x in range(nx):
        for y in range(ny):
            product = 1.0
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                xx, yy = (x + dx) % nx, (y + dy) % ny
                image = ((x + dx - xx) // nx, (y + dy - yy) // ny)
                product *= links[x * ny + y, xx * ny + yy, image]
                x, y = xx, yy
            np.testing.assert_allclose(
                product, np.exp(-2j * np.pi / (nx * ny)), atol=1e-14
            )


def test_pairing_pullback_and_unequal_strength_constraint_are_variational():
    lattice = kagome_lattice(1, 2)
    interaction = PairingInteraction(
        lattice, nearest=0.7, second=1.4, constraint=("s", "d1", "d2")
    )
    problem = BdGProblem(lattice, KagomeModel(), interaction)
    twist = [0.23, -0.47]
    rng = np.random.default_rng(12)
    anomalous = rng.normal(size=(lattice.n_sites,) * 2) + 1j * rng.normal(
        size=(lattice.n_sites,) * 2
    )
    pullback = pairing_expectations(problem, anomalous, twist)
    expected = [
        np.sum(matrix.toarray().conjugate() * anomalous) / weight
        for matrix, weight in zip(
            pairing_basis_matrices(problem, twist), interaction.metric
        )
    ]
    np.testing.assert_allclose(pullback, expected, atol=1e-14)
    proposal = interaction.strengths * pullback
    constrained = interaction.constrain(proposal)
    # Stationarity of the quadratic cost minus 2 Re Delta*F in each selected channel.
    gradient = interaction.metric * (constrained / interaction.strengths - pullback)
    np.testing.assert_allclose(
        interaction.basis.conjugate().T @ gradient, 0, atol=1e-13
    )


def test_square_dxy_is_diagonal_and_vortex_seed_has_no_branch_cut_sign():
    lattice = square_lattice(3, 3, boundary="open")
    interaction = PairingInteraction(lattice, nearest=1, diagonal=1)
    problem = BdGProblem(lattice, SquareModel(), interaction)
    dxy = uniform_state(problem, d2=0.3)
    assert all(
        abs(value) < 1e-14
        for bond, value in zip(interaction.bonds, dxy.gap)
        if bond.shell == "nearest"
    )
    assert all(
        abs(abs(value) - 0.3) < 1e-14
        for bond, value in zip(interaction.bonds, dxy.gap)
        if bond.shell == "diagonal"
    )
    vortex = vortex_state(problem, [(1.5, 0.5, 1)], core_size=0.1, s=1)
    # Vertical bond at x=0 straddles the negative-real-axis phase branch cut.
    selected = next(
        k
        for k, b in enumerate(interaction.bonds)
        if np.allclose(lattice.positions[b.i], [0, 0])
        and np.allclose(lattice.positions[b.j], [0, 1])
    )
    assert vortex.gap[selected].real < -0.99
    assert abs(vortex.gap[selected].imag) < 1e-14


def test_inputs_reject_unsupported_or_ambiguous_configurations():
    with pytest.raises(ValueError):
        square_lattice(True, 2)
    lattice = kagome_lattice(2, 2)
    with pytest.raises(ValueError, match="integer electron flux"):
        BdGProblem(
            lattice,
            KagomeModel(),
            PairingInteraction(lattice, onsite=1),
            magnetic=MagneticField(0.5),
        )
    with pytest.raises(ValueError, match="unavailable"):
        PairingInteraction(lattice, onsite=1, constraint=("d1",))
    with pytest.raises(ValueError, match="diagonal"):
        PairingInteraction(lattice, diagonal=1)
    problem = BdGProblem(lattice, KagomeModel(), PairingInteraction(lattice, onsite=1))
    with pytest.raises(ValueError, match="open sample"):
        vortex_state(problem, [(0, 0, 1)], s=1)
    with pytest.raises(ValueError):
        problem.disorder[0] = 1


def test_magnetic_kagome_triangle_wilson_flux_including_seams():
    lattice = kagome_lattice(2, 2)
    field = MagneticField(1)
    outgoing = {i: [] for i in range(lattice.n_sites)}
    for bond in lattice.shell("nearest"):
        outgoing[bond.i].append(
            (
                bond.j,
                np.asarray(bond.image),
                np.asarray(bond.displacement),
                field.link(lattice, bond),
            )
        )
        outgoing[bond.j].append(
            (
                bond.i,
                -np.asarray(bond.image),
                -np.asarray(bond.displacement),
                field.link(lattice, bond).conjugate(),
            )
        )
    tested, crossed_seam = 0, False
    for i, first_edges in outgoing.items():
        for j, r1, d1, p1 in first_edges:
            for k, r2, d2, p2 in outgoing[j]:
                for end, r3, d3, p3 in outgoing[k]:
                    if end != i or np.any(r1 + r2 + r3):
                        continue
                    area = np.linalg.det(np.stack((d1, d2))) / 2
                    if abs(area) < 1e-12:
                        continue
                    expected = np.exp(-2j * np.pi * field.flux * area / lattice.area)
                    np.testing.assert_allclose(p1 * p2 * p3, expected, atol=1e-14)
                    tested += 1
                    crossed_seam |= bool(np.any(r1) or np.any(r2) or np.any(r3))
    assert tested == 48
    assert crossed_seam


def test_tiny_magnetic_self_image_normal_grand_potential_and_density():
    """A translated single-site strip avoids cancellation of seam phases in Tr h.

    The generic lattice represents a periodic sample with vacancies. The
    self-image x bond has magnetic transition exp(2*pi*i/3), so +k and -k
    normal energies differ and independently expose the Nambu trace constant.
    """
    from scipy.special import expit
    from tdgl.bdg.geometry import Bond, LatticeGeometry
    from tdgl.bdg.self_consistency import evaluate, SelfConsistencyConfig

    lattice = LatticeGeometry(
        "square",
        (1, 3),
        ("periodic", "periodic"),
        np.array([[0.0, 1.0]]),
        np.array([[0, 1]]),
        np.array([0]),
        np.eye(2),
        (Bond(0, 0, (1, 0), (1.0, 0.0), "nearest"),),
    )
    temperature, mu, twist = 0.27, 0.14, 0.43
    problem = BdGProblem(
        lattice,
        SquareModel(chemical_potential=mu),
        PairingInteraction(lattice, onsite=1),
        temperature=temperature,
        magnetic=MagneticField(1),
    )
    result = evaluate(
        problem, [0.0], config=SelfConsistencyConfig(twists=((twist, 0.0),))
    )
    energies = -2 * np.cos(2 * np.pi / 3 + np.array([twist, -twist])) - mu
    expected_energy = -temperature * np.logaddexp(0, -energies / temperature).sum()
    expected_density = expit(-energies / temperature).sum()
    assert result["grand_potential"] == pytest.approx(expected_energy, abs=1e-13)
    assert result["density"][0] == pytest.approx(expected_density, abs=1e-13)


def test_seed_metadata_and_input_arrays_are_independent_immutable_copies():
    lattice = square_lattice(2, 2, boundary="open")
    source = {"nested": {"values": [1, 2]}}
    disorder = np.zeros(lattice.n_sites)
    problem = BdGProblem(
        lattice,
        SquareModel(),
        PairingInteraction(lattice, onsite=1),
        disorder=disorder,
        metadata=source,
    )
    disorder[0] = 3
    source["nested"]["values"][0] = 9
    assert problem.disorder[0] == 0
    assert problem.metadata["nested"]["values"] == (1, 2)
    with pytest.raises(TypeError):
        problem.metadata["nested"]["new"] = 2
    seed = vortex_state(problem, [(0.0, 0.0, 1)], s=0.3j)
    assert seed.metadata["vortex_windings"] == (1,)
    partner_problem, partner = time_reversal(problem, seed)
    assert partner.metadata["vortex_windings"] == (-1,)
    assert partner.metadata["bulk_coefficients"][0] == -0.3j
    changed_problem, changed_seed = gauge_transform(problem, seed, [0.1, 0.2, 0.3, 0.4])
    assert (
        changed_seed.metadata["vortex_positions"] == seed.metadata["vortex_positions"]
    )
    assert (
        changed_seed.metadata["bulk_coefficients"] == seed.metadata["bulk_coefficients"]
    )


def test_selected_bulk_channel_projection_is_gauge_covariant_and_validated():
    lattice = kagome_lattice(2, 2)
    interaction = PairingInteraction(lattice, onsite=1, nearest=1)
    problem = BdGProblem(lattice, KagomeModel(), interaction)
    rng = np.random.default_rng(86)
    seed = PairingState(
        rng.normal(size=interaction.n_bonds) + 1j * rng.normal(size=interaction.n_bonds)
    )
    selected = np.array(
        [
            k
            for k, bond in enumerate(interaction.bonds)
            if lattice.positions[bond.i, 0] < 1.0
        ]
    )
    transformed, transformed_seed = gauge_transform(
        problem, seed, rng.normal(size=lattice.n_sites)
    )
    before = interaction.project(seed, bond_indices=selected)
    after = transformed.interaction.project(transformed_seed, bond_indices=selected)
    np.testing.assert_allclose(before.coefficients, after.coefficients, atol=1e-14)
    assert before.chirality == pytest.approx(after.chirality)
    assert before.residual_norm == pytest.approx(after.residual_norm)
    np.testing.assert_array_equal(before.bond_indices, selected)
    np.testing.assert_array_equal(before.metric, interaction.metric[selected])
    mask = np.zeros(interaction.n_bonds, bool)
    mask[selected] = True
    np.testing.assert_allclose(
        before.coefficients, interaction.project(seed, bond_indices=mask).coefficients
    )
    for invalid in ([0, 0], [-1], [interaction.n_bonds], [0.5], [], [True, False]):
        with pytest.raises(ValueError):
            interaction.project(seed, bond_indices=invalid)
