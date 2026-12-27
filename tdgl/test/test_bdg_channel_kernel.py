"""Site-centred bond kernels, including image bonds and physical gap ranges."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import root

from tdgl.bdg import (
    BdGProblem,
    MagneticField,
    PairingInteraction,
    PairingState,
    SelfConsistencyConfig,
    SquareModel,
    evaluate,
    gauge_transform,
    kagome_lattice,
    periodic_vortex_state,
    solve,
    square_lattice,
    twist_grid,
    uniform_state,
)
from tdgl.test.test_bdg_gpu_backend import cuda_runtime


@pytest.mark.parametrize("size", [1, 12])
def test_equal_channels_reproduce_scalar_shells(size):
    cell = square_lattice(size, size)
    model = SquareModel(diagonal_hopping=-0.21, chemical_potential=-0.73)
    scalar = BdGProblem(
        cell,
        model,
        PairingInteraction(cell, nearest=1.2, diagonal=0.73),
        magnetic=MagneticField(float(size > 1)),
    )
    kernel = replace(
        scalar,
        interaction=PairingInteraction(
            cell,
            nearest_channels=dict(s=1.2, d=1.2, odd=1.2),
            diagonal_channels=dict(s=0.73, dxy=0.73, odd=0.73),
        ),
    )
    if size == 1:
        gap = uniform_state(scalar, s=0.1, d1=0.08j, d2=0.02).gap
        config = SelfConsistencyConfig(
            correlation_method="bulk_dense", twists=twist_grid(8)
        )
    else:
        gap = periodic_vortex_state(scalar, s=0.11, d1=0.05j, d2=0.02).gap
        config = SelfConsistencyConfig(twists=((0.26, -0.14),))
    old, new = (evaluate(p, gap, config=config) for p in (scalar, kernel))
    for key in (
        "gap_update",
        "density",
        "grand_potential",
        "condensation_cost",
        "bond_currents",
    ):
        np.testing.assert_allclose(new[key], old[key], atol=1e-14, rtol=0)


@pytest.mark.parametrize(
    "sector,boundary",
    [("singlet", "open"), ("singlet", "periodic"), ("triplet_dz", "periodic")],
)
def test_channel_kernel_gauge_covariance(sector, boundary):
    cell = square_lattice(3, 4, boundary=boundary, spacing=1.2)
    opts = (
        dict(
            nearest_channels=dict(s=-0.7, d=1.2, odd=0.33),
            diagonal_channels=dict(s=0.4, dxy=0.7, odd=-0.19),
        )
        if sector == "singlet"
        else dict(nearest_channels=dict(px=0.73, py=0.44, even=-0.22))
    )
    p = BdGProblem(
        cell,
        SquareModel(diagonal_hopping=-0.23, chemical_potential=-0.3),
        PairingInteraction(cell, pairing_sector=sector, **opts),
        magnetic=MagneticField(1),
    )
    rng = np.random.default_rng(1717)
    i = p.interaction
    trial = 0.08 * (rng.normal(size=i.n_bonds) + 1j * rng.normal(size=i.n_bonds))
    gap = i.kernel @ trial
    chi = rng.uniform(-np.pi, np.pi, size=cell.n_sites)
    transformed, state = gauge_transform(p, PairingState(gap), chi)
    factors = np.exp(1j * np.array([chi[b.i] + chi[b.j] for b in i.bonds]))
    np.testing.assert_allclose(
        transformed.interaction.kernel.toarray(),
        factors[:, None] * i.kernel.toarray() * factors.conj(),
        atol=3e-15,
    )
    twists = ((0.3, -0.23),) if boundary == "periodic" else ((0, 0),)
    cfg = SelfConsistencyConfig(twists=twists)
    a, b = evaluate(p, gap, config=cfg), evaluate(transformed, state, config=cfg)
    np.testing.assert_allclose(
        b["gap_update"], factors * a["gap_update"], atol=1e-12, rtol=0
    )
    for key in ("grand_potential", "bond_currents"):
        np.testing.assert_allclose(b[key], a[key], atol=1e-12, rtol=0)


def test_bulk_d_only_matches_global_constraint_and_rejects_excluded_gap():
    cell = square_lattice(1, 1)
    scalar = BdGProblem(
        cell,
        SquareModel(chemical_potential=-0.4),
        PairingInteraction(cell, nearest=1.3, constraint="d1"),
    )
    kernel = replace(
        scalar,
        interaction=PairingInteraction(cell, nearest_channels=dict(s=0, d=1.3, odd=0)),
    )
    gap = uniform_state(scalar, d1=0.17j).gap
    config = SelfConsistencyConfig(
        correlation_method="bulk_dense", twists=twist_grid(16)
    )
    a, b = (evaluate(p, gap, config=config) for p in (scalar, kernel))
    for k in ("gap_update", "grand_potential"):
        np.testing.assert_allclose(a[k], b[k], atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="outside the range"):
        evaluate(kernel, gap + 0.001)


def test_bulk_a4_channel_selection_from_mixed_seed():
    cell = square_lattice(1, 1)
    model = SquareModel(diagonal_hopping=-0.7, chemical_potential=-1.70)
    g = 0.921
    scalar = BdGProblem(
        cell, model, PairingInteraction(cell, nearest=g), temperature=0.01
    )
    # Independent uniform BCS reference on this exact grid. Start from its
    # s+id endpoint, then switch off s to test the relaxation to pure d.
    k = 2 * np.pi * np.arange(128) / 128
    cx = np.cos(k)[:, None]
    cy = cx.T
    xi = -2 * (cx + cy) + 2.8 * cx * cy + 1.70

    def residual(amplitudes):
        s, d = amplitudes
        delta = 2 * s * (cx + cy) + 2j * d * (cx - cy)
        energy = np.hypot(xi, abs(delta))
        anomalous = delta * np.tanh(energy / (2 * scalar.temperature)) / (2 * energy)
        return [
            s - g * np.mean(cx * anomalous.real),
            d - g * np.mean(cx * anomalous.imag),
        ]

    ref = root(residual, [0.04, 0.04], tol=1e-11)
    assert ref.success and min(ref.x) > 0.01
    mixed = uniform_state(scalar, s=ref.x[0], d1=1j * ref.x[1])
    cfg = SelfConsistencyConfig(
        correlation_method="bulk_dense",
        twists=twist_grid(128),
        mixing_method="anderson",
        mixing=0.8,
        max_iterations=100,
        gap_atol=1e-11,
        gap_rtol=1e-11,
    )
    scalar_state = solve(scalar, mixed, config=cfg)
    assert scalar_state.converged
    for s, odd in ((0, 0), (g, g)):
        p = replace(
            scalar,
            interaction=PairingInteraction(
                cell, nearest_channels=dict(s=s, d=g, odd=odd)
            ),
        )
        state = solve(p, mixed, config=cfg)
        assert state.converged
        coeff = p.interaction.project(state.gap).named_channels
        assert abs(coeff["d1"]) > 0.01
        normal = evaluate(p, np.zeros(2), config=cfg)["grand_potential"]
        assert state.energy < normal - 1e-5
        if s == 0:
            assert abs(coeff["s"]) < 1e-13
        else:
            assert abs(coeff["s"]) > 0.01
            assert abs(np.real(coeff["s"].conj() * coeff["d1"])) < 1e-11
            np.testing.assert_allclose(state.gap, scalar_state.gap, atol=1e-11, rtol=0)


def test_rank_deficient_kernel_stationary_on_range():
    cell = square_lattice(1, 1)
    p = BdGProblem(
        cell,
        SquareModel(hopping=0.1, chemical_potential=-0.3),
        PairingInteraction(cell, nearest_channels=dict(s=0, d=1.5, odd=0)),
        temperature=0.12,
    )
    cfg = SelfConsistencyConfig(
        twists=((np.pi, 0),), mixing=0.8, gap_rtol=1e-12, gap_atol=1e-12
    )
    state = solve(p, uniform_state(p, s=0.05, d1=0.1j), config=cfg)
    assert state.converged and np.linalg.norm(state.gap) > 0.1
    i = p.interaction
    direction = i.constrain(np.array([0.7 + 0.13j, -0.2 + 0.26j]))
    eps = 2e-5
    for phase in (1, 1j):
        values = [
            evaluate(p, state.gap + s * eps * phase * direction, config=cfg)[
                "grand_potential"
            ]
            for s in (1, -1)
        ]
        assert abs((values[0] - values[1]) / (2 * eps)) < 1e-8


@pytest.mark.parametrize(
    "strengths", [dict(s=0.4, d=1.1, odd=0.67), dict(s=0, d=1.1, odd=0)]
)
def test_channel_link_current_is_free_energy_derivative(strengths):
    cell = square_lattice(1, 1)
    model = SquareModel(hopping_y=0.73, chemical_potential=-0.4)
    i = PairingInteraction(cell, nearest_channels=strengths)
    phases = np.linspace(0.15, 0.52, len(cell.bonds))
    p = BdGProblem(
        cell, model, i, temperature=0.13, magnetic=MagneticField(bond_phases=phases)
    )
    gap = p.interaction.constrain(np.array([0.17j, 0.28 + 0.16j]))
    cfg = SelfConsistencyConfig(correlation_method="bulk_dense", twists=twist_grid(8))
    current = evaluate(p, gap, config=cfg)["bond_currents"]
    eps = 2e-5
    for k, b in enumerate(cell.bonds):
        if b.shell != "nearest":
            continue
        delta = np.eye(len(phases))[k] * eps
        values = []
        for sign in (1, -1):
            other = replace(
                p, magnetic=MagneticField(bond_phases=phases + sign * delta)
            )
            transported = other.interaction.constrain(gap)
            values.append(evaluate(other, transported, config=cfg)["grand_potential"])
        np.testing.assert_allclose(
            current[k], (values[0] - values[1]) / (2 * eps), atol=3e-9
        )


def test_independent_shell_scales_preserve_range():
    cell = square_lattice(3, 3)
    i = PairingInteraction(cell, onsite=1e-15, nearest_channels=dict(s=0, d=1, odd=0))
    trial = np.eye(1, i.n_bonds).ravel()
    gap = i.kernel @ trial
    np.testing.assert_array_equal(i.constrain(gap), gap)
    assert i.condensation_energy(gap) == pytest.approx(1e-15, abs=1e-28)


def test_channel_input_validation():
    cell = square_lattice(2, 2)
    for kwargs in (
        dict(nearest_channels={"s": 1, "d": 1}),
        dict(nearest=1, nearest_channels=dict(s=1, d=1, odd=1)),
        dict(constraint="d1", nearest_channels=dict(s=1, d=1, odd=1)),
        dict(nearest_channels=dict(s=1, d=1, odd=np.nan)),
        dict(pairing_sector="triplet_dz", diagonal_channels=dict(s=1, dxy=1, odd=1)),
    ):
        with pytest.raises(ValueError):
            PairingInteraction(cell, **kwargs)
    with pytest.raises(NotImplementedError, match="square"):
        PairingInteraction(kagome_lattice(1, 1), nearest_channels=dict(s=1, d=1, odd=1))


@pytest.mark.cuda
def test_channel_gpu_parity(cuda_runtime):
    cell = square_lattice(8, 8)
    p = BdGProblem(
        cell,
        SquareModel(chemical_potential=-0.6),
        PairingInteraction(cell, nearest_channels=dict(s=0.9, d=1.2, odd=0.31)),
        magnetic=MagneticField(1),
    )
    gap = periodic_vortex_state(p, s=0.08, d1=0.1j).gap
    cfg = SelfConsistencyConfig(twists=((0.31, -0.19),))
    a = evaluate(p, gap, config=cfg)
    b = evaluate(p, gap, config=replace(cfg, correlation_method="dense_gpu"))
    for key in ("gap_update", "density", "grand_potential", "bond_currents"):
        np.testing.assert_allclose(b[key], a[key], rtol=1e-11, atol=1e-11)


def test_rank_deficient_kernel_reports_null_space_pair_amplitude():
    # Review fix (24 Nov): a d-only NN kernel has no strength in s, so the
    # constraint-style excluded residual is zero by construction; the pair
    # amplitude in the null space is reported instead. A uniform d gap induces
    # no s amplitude by symmetry; a vortex texture does (induced s around cores).
    geometry = square_lattice(8, 8)
    model = SquareModel(chemical_potential=-1.5)
    field = MagneticField(1)
    config = SelfConsistencyConfig(twists=twist_grid(1), max_iterations=1)
    d_only = BdGProblem(
        geometry, model,
        PairingInteraction(geometry, nearest_channels={"s": 0.0, "d": 1.9, "odd": 0.0}),
        temperature=0.05, magnetic=field,
    )
    uniform = np.array([0.05 if b.displacement[0] else -0.05 for b in d_only.interaction.bonds], complex)
    seed = periodic_vortex_state(d_only, seed=PairingState(uniform)).gap
    gap = d_only.interaction.constrain(np.asarray(seed))
    result = evaluate(d_only, gap, config=config)
    assert result["kernel_null_space_pair_amplitude"] > 1e-4
    assert result["excluded_gap_equation_residual"] == 0.0
    full = BdGProblem(
        geometry, model,
        PairingInteraction(geometry, nearest_channels={"s": 1.9, "d": 1.9, "odd": 1.9}),
        temperature=0.05, magnetic=field,
    )
    assert "kernel_null_space_pair_amplitude" not in evaluate(full, gap, config=config)
