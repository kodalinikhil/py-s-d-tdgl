"""Independent backend, magnetic input and representation checks."""

from dataclasses import replace
import numpy as np
import pytest
from tdgl.bdg import *
from tdgl.bdg.textures import periodic_pair_field
from tdgl.bdg.solvers import electron_ldos


@pytest.mark.parametrize("kind", ["square", "kagome"])
@pytest.mark.parametrize("temperature", [0.0, 0.02])
def test_bulk_matches_scalar_twist_integrator(kind, temperature):
    g = (square_lattice if kind == "square" else kagome_lattice)(
        1, 1, boundary="periodic"
    )
    model = (
        SquareModel(chemical_potential=0.4, diagonal_hopping=0.2)
        if kind == "square"
        else KagomeModel(chemical_potential=-0.02, second_hopping=0.1)
    )
    interaction = PairingInteraction(g, onsite=1, nearest=1)
    p = BdGProblem(
        g,
        model,
        interaction,
        temperature=temperature,
        magnetic=MagneticField(gauge_phase=np.arange(g.n_sites) * 0.2),
    )
    rng = np.random.default_rng(54)
    s = PairingState(
        rng.normal(size=len(interaction.bonds)) * 0.2
        + 1j * rng.normal(size=len(interaction.bonds)) * 0.1
    )
    c = SelfConsistencyConfig(twists=twist_grid(4, 3))
    a = evaluate(p, s, config=c)
    b = evaluate(p, s, config=replace(c, correlation_method="bulk_dense"))
    for key in ("gap_update", "density", "energy", "bond_currents"):
        np.testing.assert_allclose(a[key], b[key], atol=2e-13)


def magnetic_problem():
    g = kagome_lattice(2, 3, boundary="periodic")
    return BdGProblem(
        g, KagomeModel(), PairingInteraction(g, second=0.75), magnetic=MagneticField(1)
    )


def test_periodic_seed_boundary_gauge_and_time_reversal():
    p = magnetic_problem()
    points = np.random.default_rng(1).random((15, 2))
    values = periodic_pair_field(p, points, shift=(0.13, 0.21))
    np.testing.assert_allclose(
        periodic_pair_field(p, points + [1, 0], shift=(0.13, 0.21)),
        values * np.exp(4j * np.pi * points[:, 1]),
        atol=2e-13,
    )
    np.testing.assert_allclose(
        periodic_pair_field(p, points + [0, 1], shift=(0.13, 0.21)), values, atol=2e-13
    )
    seed = chiral_state(p)
    vortex = periodic_vortex_state(p, seed=seed)
    phases = np.random.default_rng(2).normal(size=p.n_sites)
    gp, gs = gauge_transform(p, seed, phases)
    _, expected = gauge_transform(p, vortex, phases)
    np.testing.assert_allclose(
        periodic_vortex_state(gp, seed=gs).gap, expected.gap, atol=1e-13
    )
    tp, ts = time_reversal(p, seed)
    np.testing.assert_allclose(
        periodic_vortex_state(tp, seed=ts).gap, vortex.gap.conj(), atol=1e-13
    )


def test_representation_completeness_and_gauge_covariance():
    p = magnetic_problem()
    np.testing.assert_allclose(
        representation_table().T @ representation_table(), np.eye(9), atol=1e-14
    )
    c = np.arange(9) + 1j * np.arange(9)[::-1]
    s = representation_state(p, c)
    np.testing.assert_allclose(
        project_representations(p, s)["coefficients"], c, atol=1e-13
    )
    gp, gs = gauge_transform(p, s, np.arange(p.n_sites) * 0.13)
    np.testing.assert_allclose(
        project_representations(gp, gs)["coefficients"], c, atol=1e-13
    )


def test_sparse_spectral_tail_and_selected_sites(tmp_path):
    p = magnetic_problem()
    s = periodic_vortex_state(p, seed=chiral_state(p))
    h = hamiltonian(p, s, twist=(0.4, -0.7))
    energies = np.linspace(-5, 5, 41)
    dense = electron_ldos(diagonalize(h), energies, 0.12)
    sparse, meta = sparse_ldos(h, energies, 0.12, sites=[3, 0, 8])
    assert np.max(abs(sparse - dense[:, [3, 0, 8]])) < meta["absolute_ldos_tail_bound"]
    state = prescribed_state(p, s)
    result = compute_spectra(
        p,
        state,
        energies,
        0.12,
        method="chebyshev",
        sites=[3, 0, 8],
        twists=((0.4, -0.7),),
    )
    np.testing.assert_allclose(result.ldos, sparse)
    assert result.metadata["eigenpair_residual"] is None


def test_held_fixed_feedback_uses_reference_current():
    from tdgl.test.test_spectroscopy_probe import spectrum
    from tdgl.spectroscopy import simulate_stm, ProbeModel

    reference = spectrum([-2, 0, 2], [2, 2, 2])
    measured = spectrum([-2, 0, 2], [4, 4, 4])
    probe = ProbeModel(setpoint_bias_meV=1)
    fixed = simulate_stm(measured, [0], probe, setpoint_reference=reference)
    recalculated = simulate_stm(measured, [0], probe)
    np.testing.assert_allclose(fixed.conductance[:, measured.mask], 2)
    np.testing.assert_allclose(recalculated.conductance[:, measured.mask], 1)
    assert fixed.metadata["setpoint_feedback"] == "held_fixed"


def test_local_diagnostics_and_split_seed_are_gauge_covariant():
    p = magnetic_problem()
    s = coreless_candidate(p)
    gp, gs = gauge_transform(p, s, np.arange(p.n_sites) * 0.13)
    first, second = site_channels(p, s), site_channels(gp, gs)
    np.testing.assert_allclose(
        first["normalized_d_chirality"], second["normalized_d_chirality"], atol=1e-13
    )
    np.testing.assert_allclose(first["pair_norm"], second["pair_norm"], atol=1e-13)
    assert not s.metadata["topology_verified"]


def test_charge_two_loop_winding_and_gauge():
    g = square_lattice(2, 2, boundary="open")
    p = BdGProblem(g, SquareModel(), PairingInteraction(g, onsite=1))
    # Counterclockwise physical square, independent of site enumeration.
    vertices = [
        int(np.flatnonzero(np.all(g.cells == xy, axis=1))[0])
        for xy in [(0, 0), (1, 0), (1, 1), (0, 1)]
    ]
    loop = []
    for i, j in zip(vertices, vertices[1:] + vertices[:1]):
        for k, b in enumerate(g.bonds):
            if (b.i, b.j) == (i, j):
                loop.append((k, 1))
                break
            if (b.i, b.j) == (j, i):
                loop.append((k, -1))
                break
    positions = g.positions - 0.5
    field = np.exp(1j * np.arctan2(positions[:, 1], positions[:, 0]))
    assert loop_winding(p, field, loop, enclosed_flux=0)["nearest_integer"] == 1
    phases = np.arange(p.n_sites) * 0.3
    gp, _ = gauge_transform(p, uniform_state(p, s=1), phases)
    assert (
        loop_winding(gp, field * np.exp(2j * phases), loop, enclosed_flux=0)[
            "nearest_integer"
        ]
        == 1
    )


def test_optional_link_corrections_roundtrip(tmp_path):
    p = magnetic_problem()
    p = replace(
        p,
        magnetic=MagneticField(1, bond_phases=np.arange(len(p.geometry.bonds)) * 0.01),
    )
    path = tmp_path / "problem.h5"
    p.save(path)
    restored = BdGProblem.load(path)
    np.testing.assert_allclose(
        normal_matrix(p).toarray(), normal_matrix(restored).toarray()
    )
