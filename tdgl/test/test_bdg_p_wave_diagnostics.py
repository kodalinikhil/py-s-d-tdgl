"""Odd-parity channels, explicit seeds and covariant spatial p diagnostics."""

from dataclasses import replace

import numpy as np
import pytest

from tdgl.bdg import (
    BdGProblem,
    Bond,
    MagneticField,
    PairingInteraction,
    SquareModel,
    coreless_candidate,
    domain_wall_state,
    gauge_transform,
    kagome_lattice,
    periodic_vortex_state,
    site_channels,
    square_lattice,
    time_reversal,
    uniform_state,
    vortex_state,
)


def problem(nx=4, ny=3, *, boundary="open", flux=0):
    geometry = square_lattice(nx, ny, boundary=boundary)
    return BdGProblem(
        geometry,
        SquareModel(),
        PairingInteraction(geometry, nearest=1.7, pairing_sector="triplet_dz"),
        magnetic=MagneticField(flux),
    )


def reversed_problem(p):
    bonds = tuple(
        Bond(
            b.j,
            b.i,
            tuple(-np.asarray(b.image)),
            tuple(-np.asarray(b.displacement)),
            b.shell,
        )
        for b in p.geometry.bonds
    )
    geometry = replace(p.geometry, bonds=bonds)
    return replace(
        p, geometry=geometry, interaction=replace(p.interaction, geometry=geometry)
    )


def test_sector_contract_and_primitive_image_bonds():
    p = problem(1, 1, boundary="periodic")
    interaction = p.interaction
    assert p.pairing_sector == "triplet_dz"
    assert interaction.exchange_parity == -1
    assert interaction.channel_names == ("px", "py")
    assert interaction.spin_multiplicity == 2
    np.testing.assert_array_equal(interaction.spin_pairing_matrix, [[0, 1], [1, 0]])
    assert interaction.density_normalization == "spin_summed"
    assert interaction.electron_ldos_normalization == "per_spin"
    assert interaction.n_bonds == 2
    assert all(b.i == b.j and not b.onsite for b in interaction.bonds)
    assert np.all(interaction.metric == 2)
    seed = uniform_state(p, px=0.12 + 0.07j, py=0.21j)
    for value, b in zip(seed.gap, interaction.bonds):
        x, y = np.asarray(b.displacement) / np.linalg.norm(b.displacement)
        assert value == pytest.approx((0.12 + 0.07j) * x + 0.21j * y)


@pytest.mark.parametrize("kwargs", [{"onsite": 1}, {"diagonal": 1}, {"second": 1}])
def test_triplet_rejects_unsupported_shells(kwargs):
    with pytest.raises(ValueError, match="square nearest-neighbor"):
        PairingInteraction(square_lattice(2, 2), pairing_sector="triplet_dz", **kwargs)


def test_triplet_rejects_unsupported_models_and_wrong_channel_shapes():
    with pytest.raises(ValueError, match="square nearest-neighbor"):
        PairingInteraction(kagome_lattice(1, 1), nearest=1, pairing_sector="triplet_dz")
    with pytest.raises(ValueError, match="pairing_sector"):
        PairingInteraction(square_lattice(1, 1), pairing_sector="spinless")
    p = problem()
    with pytest.raises(ValueError, match="constraint"):
        replace(p.interaction, constraint=("s",))
    with pytest.raises(ValueError, match="basis_override"):
        replace(p.interaction, basis_override=np.zeros((p.interaction.n_bonds, 3)))
    constrained = replace(p.interaction, constraint=("px",))
    seed = uniform_state(p, px=0.2j, py=0.3)
    np.testing.assert_allclose(
        constrained.constrain(seed), uniform_state(p, px=0.2j).gap
    )


@pytest.mark.parametrize(
    "alias,components,chirality",
    [
        ("p+p", (1, 1), 0),
        ("p-p", (1, -1), 0),
        ("p+ip", (1, 1j), 1),
        ("p-ip", (1, -1j), -1),
        ("px", (1, 0), 0),
        ("py", (0, 1), 0),
    ],
)
def test_aliases_preserve_orbital_amplitudes_and_chiral_convention(
    alias, components, chirality
):
    p = problem()
    amplitude = 0.17 * np.exp(0.37j)
    seed = uniform_state(p, pairing=alias, amplitude=amplitude)
    fit = p.interaction.project(seed)
    np.testing.assert_allclose(
        fit.coefficients, amplitude * np.asarray(components), atol=1e-15
    )
    assert fit.rank == 2
    assert fit.normalized_p_chirality == pytest.approx(chirality)
    assert fit.named_channels["px"] == pytest.approx(amplitude * components[0])
    plus, minus = fit.chiral_components.values()
    assert abs(plus) ** 2 + abs(minus) ** 2 == pytest.approx(
        np.sum(abs(fit.coefficients) ** 2)
    )
    if alias == "p+ip":
        assert minus == pytest.approx(0)
        assert plus == pytest.approx(np.sqrt(2) * amplitude)
    assert p.interaction.project(
        seed.conjugate()
    ).normalized_p_chirality == pytest.approx(-chirality)
    assert fit.relative_residual < 1e-14
    with pytest.raises(ValueError, match="normalized_p_chirality"):
        _ = fit.chirality


def test_seeds_reject_ambiguous_or_wrong_sector_parameters():
    p = problem()
    for kwargs in (
        {"s": 0},
        {"pairing": "p+ip", "py": 0.1},
        {"amplitude": 0.1},
        {"pairing": "d+id"},
    ):
        with pytest.raises(ValueError):
            uniform_state(p, **kwargs)
    singlet = replace(p, interaction=PairingInteraction(p.geometry, nearest=1))
    with pytest.raises(ValueError, match="sector"):
        uniform_state(singlet, px=0.1)
    with pytest.raises(ValueError, match="pairing_sector"):
        singlet.interaction.validate_gap(uniform_state(p, px=0.1))
    with pytest.raises(ValueError, match="triplet_dz"):
        uniform_state(singlet, pairing="p+p")
    with pytest.raises(ValueError, match="either a seed"):
        periodic_vortex_state(p, seed=uniform_state(p), px=0.1)
    with pytest.raises(ValueError, match="kagome singlet"):
        coreless_candidate(p)


def test_projection_retains_full_gap_residual_rank_and_amplitude_floor():
    p = problem()
    rng = np.random.default_rng(19)
    gap = rng.normal(size=p.interaction.n_bonds) + 1j * rng.normal(
        size=p.interaction.n_bonds
    )
    fit = p.interaction.project(gap)
    np.testing.assert_array_equal(fit.gap, gap)
    np.testing.assert_allclose(
        p.interaction.basis @ fit.coefficients + fit.residual, gap
    )
    # Normal equations of a least-squares fit hold to rounding error, which
    # scales with the O(1) random gap and the LAPACK build: 3e-15 was exceeded
    # by 4.7e-15 on OpenBLAS/Python 3.13.
    np.testing.assert_allclose(
        p.interaction.basis.conj().T @ (fit.metric * fit.residual), 0, atol=1e-13
    )
    assert fit.residual_norm > 0.1
    x_only = abs(p.interaction.basis[:, 0]) > 0.5
    assert p.interaction.project(gap, bond_indices=x_only).rank == 1
    tiny = uniform_state(p, px=1e-14, py=1e-14j)
    assert p.interaction.project(tiny).normalized_p_chirality == 0
    assert p.interaction.project(
        tiny, amplitude_floor=1e-16
    ).normalized_p_chirality == pytest.approx(1)


@pytest.mark.parametrize("boundary", ["open", "periodic"])
def test_local_p_fit_recovers_uniform_gap_at_both_endpoints(boundary):
    p = problem(boundary=boundary)
    seed = uniform_state(p, px=0.13 + 0.21j, py=-0.07 + 0.19j)
    fit = site_channels(p, seed)
    expected = np.array([0.13 + 0.21j, -0.07 + 0.19j])
    np.testing.assert_allclose(
        fit["coefficients"], np.tile(expected, (p.n_sites, 1)), atol=2e-16
    )
    assert np.all(fit["rank"] == 2)
    np.testing.assert_allclose(fit["fit_residual"], 0, atol=2e-16)
    rp = reversed_problem(p)
    rseed = uniform_state(rp, px=expected[0], py=expected[1])
    np.testing.assert_allclose(rseed.gap, -seed.gap)
    np.testing.assert_allclose(
        site_channels(rp, rseed)["coefficients"], fit["coefficients"], atol=2e-16
    )


def test_magnetic_vortex_local_fit_gauge_and_field_reversal():
    p = problem(5, 4, boundary="periodic", flux=1)
    seed = periodic_vortex_state(p, pairing="p+ip", amplitude=0.2, shift=(0.12, 0.19))
    phases = np.random.default_rng(46).normal(size=p.n_sites)
    gp, gs = gauge_transform(p, seed, phases)
    fit, gfit = site_channels(p, seed), site_channels(gp, gs)
    global_fit, transformed_fit = p.interaction.project(seed), gp.interaction.project(
        gs
    )
    np.testing.assert_allclose(
        global_fit.coefficients, transformed_fit.coefficients, atol=2e-15
    )
    assert global_fit.relative_residual == pytest.approx(
        transformed_fit.relative_residual
    )
    assert global_fit.normalized_p_chirality == pytest.approx(
        transformed_fit.normalized_p_chirality
    )
    np.testing.assert_allclose(
        gfit["coefficients"],
        fit["coefficients"] * np.exp(2j * phases[:, None]),
        atol=2e-15,
    )
    for key in ("normalized_p_chirality", "fit_residual", "pair_norm"):
        np.testing.assert_allclose(gfit[key], fit[key], atol=2e-15)
    seeded_after_gauge = periodic_vortex_state(
        gp, pairing="p+ip", amplitude=0.2, shift=(0.12, 0.19)
    )
    np.testing.assert_allclose(seeded_after_gauge.gap, gs.gap, atol=2e-15)
    # Simultaneous chirality and field reversal is the physical partner.
    tp, ts = time_reversal(p, seed)
    assert tp.magnetic.flux == -1
    assert ts.metadata["pairing_alias"] == "p-ip"
    np.testing.assert_allclose(
        site_channels(tp, ts)["coefficients"],
        fit["coefficients"].conjugate(),
        atol=2e-15,
    )
    np.testing.assert_allclose(
        site_channels(tp, ts)["normalized_p_chirality"],
        -fit["normalized_p_chirality"],
        atol=2e-15,
    )
    rp = reversed_problem(p)
    rs = periodic_vortex_state(rp, pairing="p+ip", amplitude=0.2, shift=(0.12, 0.19))
    np.testing.assert_allclose(rs.gap, -seed.gap, atol=2e-15)


def test_open_vortex_and_p_domain_wall_keep_both_components():
    p = problem(5, 4)
    seed = vortex_state(p, [(1.3, 1.7, 1)], pairing="p+ip", amplitude=0.2)
    assert seed.metadata["bulk_coefficients"] == (0.2, 0.2j)
    assert seed.metadata["channel_names"] == ("px", "py")
    assert seed.conjugate().metadata["vortex_windings"] == (-1,)
    outside, inside = uniform_state(p, pairing="p+ip"), uniform_state(p, pairing="p-ip")
    wall = domain_wall_state(p, outside, inside, center=(2, 1.5), radius=1, width=0.3)
    x_bonds = abs(p.interaction.basis[:, 0]) > 0.5
    np.testing.assert_allclose(wall.gap[x_bonds], outside.gap[x_bonds])
    assert np.any(abs(wall.gap[~x_bonds] - inside.gap[~x_bonds]) > 0.1)
    assert np.any(abs(wall.gap[~x_bonds] - outside.gap[~x_bonds]) > 0.1)
