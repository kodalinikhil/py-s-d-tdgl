"""Independent checks of the optional residual-safeguarded Anderson mixer."""

from dataclasses import replace

import numpy as np
import pytest

from tdgl.bdg import SelfConsistencyConfig, solve, uniform_state
from tdgl.bdg import self_consistency as sc
from tdgl.test.test_bdg_self_consistency import atomic


def test_backtracking_atomic_bcs_and_unchanged_convergence_thresholds():
    problem = atomic()
    config = SelfConsistencyConfig(mixing_method="anderson_backtracking")
    state = solve(problem, uniform_state(problem, s=0.2j), config=config)
    assert state.converged
    np.testing.assert_allclose(state.gap, [1j * np.sqrt(0.96)], atol=2e-8)
    np.testing.assert_allclose(state.density, [1.2], atol=2e-8)
    assert state.energy == pytest.approx(-0.72, abs=1e-12)
    assert state.history[-1]["gap_residual"] <= 1.01e-8
    assert state.history[-1]["density_change"] <= config.density_tolerance
    assert state.history[-1]["energy_change_per_site"] <= config.energy_tolerance
    assert any(row["accelerated_step"] for row in state.history)
    assert sum(row["anderson_trial_evaluations"] for row in state.history) > 0


def test_backtracking_checkpoint_sequence_matches_uninterrupted(tmp_path):
    problem = atomic()
    initial = uniform_state(problem, s=0.1j)
    short = SelfConsistencyConfig(
        max_iterations=5, mixing_method="anderson_backtracking"
    )
    full = replace(short, max_iterations=200)
    path = tmp_path / "checkpoint.h5"
    partial = solve(problem, initial, config=short, checkpoint=path)
    assert not partial.converged
    resumed = solve(problem, config=full, restart=path)
    direct = solve(problem, initial, config=full)
    assert direct.converged and resumed.converged
    np.testing.assert_array_equal(resumed.gap, direct.gap)
    assert resumed.history == direct.history
    assert resumed.iteration == direct.iteration


def test_slow_linear_mode_allows_step_beyond_old_residual_cap():
    problem = atomic()
    config = SelfConsistencyConfig(mixing_method="anderson_backtracking")
    # G(x)=0.99*x+0.01 has a root at x=1; the old 5||r|| bound
    # rejects its exact Newton/Anderson step despite its small gap-relative size.
    gap = np.array([0.9 + 0j])
    residual = np.array([0.001 + 0j])
    memory = {"gaps": [np.array([0.8 + 0j])], "residuals": [np.array([0.002 + 0j])]}

    def evaluation(value):
        return {"gap_update": 0.99 * value + 0.01, "correlation_error_bound": 0.0}

    candidate, _, accepted, details, cached = sc._backtracking_mix(
        problem, gap, residual, config, memory, evaluation, 0.0
    )
    assert accepted
    np.testing.assert_allclose(candidate, [1.0], atol=2e-15)
    assert np.linalg.norm(candidate - gap) > 5 * np.linalg.norm(residual)
    assert details["anderson_trial_evaluations"] == 1
    assert details["anderson_candidate_residual"] < 1e-14
    assert cached is not None


def test_bad_proposal_backtracks_and_resets_rejected_memory():
    problem = atomic()
    config = SelfConsistencyConfig(mixing_method="anderson_backtracking")
    gap, residual = np.array([0.9 + 0j]), np.array([0.001 + 0j])
    memory = {"gaps": [np.array([0.8 + 0j])], "residuals": [np.array([0.002 + 0j])]}

    def evaluation(value):
        return {"gap_update": value + 0.002, "correlation_error_bound": 0.0}

    candidate, updated, accepted, details, cached = sc._backtracking_mix(
        problem, gap, residual, config, memory, evaluation, 0.0
    )
    assert not accepted
    np.testing.assert_array_equal(candidate, gap + config.mixing * residual)
    assert details["anderson_trial_evaluations"] == 6
    assert len(updated["gaps"]) == 1
    assert cached is None


def test_full_step_rejection_can_accept_smaller_recomputed_step():
    problem = atomic()
    config = SelfConsistencyConfig(mixing_method="anderson_backtracking")
    gap, residual = np.array([0.9 + 0j]), np.array([0.001 + 0j])
    memory = {
        "gaps": [np.array([0.8 + 0j])],
        "residuals": [np.array([0.002 + 0j])],
    }

    def evaluation(value):
        updated = value + 0.0001 + 0.002 * ((value - 0.95) / 0.05) ** 2
        return {"gap_update": updated, "correlation_error_bound": 0.0}

    candidate, _, accepted, details, cached = sc._backtracking_mix(
        problem, gap, residual, config, memory, evaluation, 0.0
    )
    assert accepted
    np.testing.assert_allclose(candidate, [0.95], atol=2e-15)
    assert details["anderson_trial_evaluations"] == 2
    assert details["anderson_step_fraction"] == 0.5
    np.testing.assert_array_equal(
        cached["gap_update"], evaluation(candidate)["gap_update"]
    )


def test_sparse_error_allowance_cannot_certify_false_improvement():
    problem = atomic()
    config = SelfConsistencyConfig(mixing_method="anderson_backtracking")
    gap, residual = np.array([0.9 + 0j]), np.array([0.001 + 0j])
    memory = {"gaps": [np.array([0.8 + 0j])], "residuals": [np.array([0.002 + 0j])]}

    def evaluation(value):
        return {"gap_update": value, "correlation_error_bound": 0.001}

    _, _, accepted, details, cached = sc._backtracking_mix(
        problem, gap, residual, config, memory, evaluation, 0.0
    )
    assert not accepted
    assert details["anderson_trial_evaluations"] == 6
    assert cached is None


def test_nonfinite_trial_rejected_and_large_step_is_limited():
    problem = atomic()
    config = SelfConsistencyConfig(mixing_method="anderson_backtracking")
    gap, residual = np.array([0.1 + 0j]), np.array([0.001 + 0j])
    memory = {
        "gaps": [np.array([0.099 + 0j])],
        "residuals": [np.array([0.001000001 + 0j])],
    }
    trials = []

    def evaluation(value):
        trials.append(value.copy())
        return {"gap_update": np.array([np.nan + 0j]), "correlation_error_bound": 0.0}

    _, _, accepted, details, cached = sc._backtracking_mix(
        problem, gap, residual, config, memory, evaluation, 0.0
    )
    assert not accepted and cached is None
    assert details["anderson_trial_evaluations"] == 6
    assert all(
        np.linalg.norm(value - gap) <= 0.2 * np.linalg.norm(gap) + 1e-15
        for value in trials
    )


def test_accepted_trial_is_reused_for_next_iteration(monkeypatch):
    problem = atomic()
    original = sc._density_evaluation
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(sc, "_density_evaluation", counted)
    state = solve(
        problem,
        uniform_state(problem, s=0.2),
        config=SelfConsistencyConfig(
            max_iterations=8, mixing_method="anderson_backtracking"
        ),
    )
    trials = sum(row["anderson_trial_evaluations"] for row in state.history)
    reused = sum(row["accelerated_step"] for row in state.history[:-1])
    assert reused > 0
    assert len(calls) == state.iteration + trials - reused


def test_backtracking_target_density_preserves_canonical_solution():
    problem = atomic(mu=-0.5, target_density=0.7)
    state = solve(
        problem,
        uniform_state(problem, s=0.3),
        config=SelfConsistencyConfig(
            mixing_method="anderson_backtracking", chemical_potential_bracket=(-3, 3)
        ),
    )
    assert state.converged
    np.testing.assert_allclose(state.density, [0.7], atol=1e-9)
    np.testing.assert_allclose(state.gap, [np.sqrt(0.91)], atol=2e-8)
    assert state.chemical_potential == pytest.approx(-0.3, abs=2e-8)
