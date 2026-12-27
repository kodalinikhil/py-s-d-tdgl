"""Signed pairing-only interactions, induced gaps and saddle stationarity."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq, root

from tdgl.bdg import (
    BdGProblem,
    MagneticField,
    PairingInteraction,
    SelfConsistencyConfig,
    SquareModel,
    evaluate,
    solve,
    square_lattice,
    twist_grid,
)
from tdgl.test.test_bdg_gpu_backend import cuda_runtime


def test_repulsive_onsite_mixes_to_normal():
    geometry = square_lattice(1, 1)
    problem = BdGProblem(
        geometry,
        SquareModel(hopping=0),
        PairingInteraction(geometry, onsite=-1),
        temperature=0.12,
    )
    state = solve(
        problem, [0.05], config=SelfConsistencyConfig(mixing=0.3, gap_rtol=1e-11)
    )
    assert state.converged
    assert abs(state.gap[0]) < 1e-10
    assert abs(evaluate(problem, state.gap)["gap_update"][0] - state.gap[0]) < 2e-10


def test_tuv_grid128_reduces_local_pair_amplitude_leaves_d_unchanged():
    # Solve the uniform scalar BCS equations independently, then replay
    # every nonzero fixed point with the engine's full batched BdG map.
    cell = square_lattice(1, 1)
    twists = twist_grid(128)
    config = SelfConsistencyConfig(twists=twists, correlation_method="bulk_dense")
    cx, cy = np.cos(np.asarray(twists)).T
    xi = -2 * (cx + cy) + 1.5
    v, temp = 3.5, 0.01
    onsite_gaps, local_pairs, d_gaps = [], [], []
    for u in (0.1, 0.5, 1.0):
        problem = BdGProblem(
            cell,
            SquareModel(chemical_potential=-1.5),
            PairingInteraction(cell, onsite=-u, nearest=v),
            temperature=temp,
        )
        for sign in (1, -1):

            def residual(gap):
                delta = gap[0] + 2 * gap[1] * (cx + sign * cy)
                energy = np.hypot(xi, delta)
                f = delta * np.tanh(energy / (2 * temp)) / (2 * energy)
                return [gap[0] + u * np.mean(f), gap[1] - v * np.mean(cx * f)]

            result = root(residual, [-0.02 if sign == 1 else 0, 0.3], tol=1e-11)
            assert result.success and result.x[1] > 0.05
            delta0, dx = result.x
            gap = np.array(
                [delta0]
                + [
                    dx * (sign if bond.displacement[1] else 1)
                    for bond in problem.interaction.bonds[1:]
                ]
            )
            update = evaluate(problem, gap, config=config)["gap_update"]
            np.testing.assert_allclose(update, gap, atol=8e-12, rtol=0)
            if sign == 1:
                onsite_gaps.append(abs(delta0))
                local_pairs.append(abs(update[0] / -u))
                assert delta0 < 0 < (update[0] / -u).real
            else:
                assert abs(delta0) < 1e-13
                d_gaps.append(dx)
    # Δ0=-U F0 vanishes at U=0 even for F0≠0. Its magnitude can grow
    # when the local pair expectation is suppressed.
    assert np.all(np.diff(onsite_gaps) > 0)
    assert np.all(np.diff(local_pairs) < 0)
    np.testing.assert_allclose(d_gaps, d_gaps[0], atol=2e-12)


def test_signed_stationary_grand_potential_in_real_and_imaginary_directions():
    cell = square_lattice(1, 1)
    u, v, temp, mu = 0.25, 1.5, 0.1, 0.5
    problem = BdGProblem(
        cell,
        SquareModel(hopping=0, chemical_potential=mu),
        PairingInteraction(cell, onsite=-u, nearest=v),
        temperature=temp,
    )
    eff = 4 * v - u
    energy = brentq(lambda e: eff * np.tanh(e / (2 * temp)) / (2 * e) - 1, mu, eff)
    anomalous = np.sqrt(energy**2 - mu**2) / eff * np.exp(0.48j)
    gap = problem.interaction.strengths * anomalous
    np.testing.assert_allclose(evaluate(problem, gap)["gap_update"], gap, atol=1e-13)
    eps = 2e-5
    for direction in np.eye(len(gap)):
        for unit in (1, 1j):
            values = [
                evaluate(problem, gap + s * eps * unit * direction)["grand_potential"]
                for s in (1, -1)
            ]
            assert abs((values[0] - values[1]) / (2 * eps)) < 1e-8


def test_signed_and_positive_constrained_projections():
    cell = square_lattice(1, 1)
    basis = np.array([[1, 0, 0], [0.7j, 0, 0], [0.3, 0, 0]], complex)
    raw = np.array([0.2 - 0.1j, -0.3j, -0.17 + 0.6j])
    for onsite in (2, -2):
        i = PairingInteraction(
            cell, onsite=onsite, nearest=0.75, constraint="s", basis_override=basis
        )
        target = i.constrain(raw)
        v = basis[:, 0]
        w = i.metric / i.strengths
        exact = v * (np.vdot(v * w, raw) / np.vdot(v * w, v))
        np.testing.assert_allclose(target, exact, atol=1e-14, rtol=0)
        eps = 1e-5
        for unit in (1, 1j):
            costs = [
                np.sum(w * np.abs(target - raw + s * eps * unit * v) ** 2)
                for s in (1, -1)
            ]
            assert abs((costs[0] - costs[1]) / (2 * eps)) < 1e-9
    basis[:, 0] = [1, 0.5, 0.5]
    for onsite in (-1, -1.0000000000001):
        with pytest.raises(ValueError, match="ill-conditioned"):
            PairingInteraction(
                cell, onsite=onsite, nearest=1, constraint="s", basis_override=basis
            )


def test_signed_roundtrip(tmp_path):
    geometry = square_lattice(2, 2)
    problem = BdGProblem(
        geometry, SquareModel(), PairingInteraction(geometry, onsite=-1.5, nearest=1)
    )
    path = tmp_path / "signed.h5"
    problem.save(path)
    restored = BdGProblem.load(path)
    assert restored.interaction.onsite == -1.5
    np.testing.assert_array_equal(
        restored.interaction.strengths, problem.interaction.strengths
    )
    gap = np.linspace(0.1, 0.2, restored.interaction.n_bonds)
    for k in ("gap_update", "grand_potential"):
        np.testing.assert_array_equal(
            evaluate(problem, gap)[k], evaluate(restored, gap)[k]
        )


@pytest.mark.cuda
def test_signed_gpu_parity(cuda_runtime):
    cell = square_lattice(8, 8)
    problem = BdGProblem(
        cell,
        SquareModel(chemical_potential=-0.6),
        PairingInteraction(cell, onsite=-1.5, nearest=1),
        magnetic=MagneticField(1),
    )
    gap = 0.12 * np.exp(1j * np.arange(problem.interaction.n_bonds))
    config = SelfConsistencyConfig(twists=((0.31, -0.19),))
    cpu = evaluate(problem, gap, config=config)
    gpu = evaluate(problem, gap, config=replace(config, correlation_method="dense_gpu"))
    for key in ("gap_update", "density", "grand_potential", "bond_currents"):
        np.testing.assert_allclose(gpu[key], cpu[key], rtol=1e-11, atol=1e-11)
