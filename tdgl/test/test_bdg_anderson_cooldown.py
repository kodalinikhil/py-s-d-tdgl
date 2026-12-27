"""Analytic and restart checks for opt-in fresh-history Anderson recovery.

The coupled affine map is an inexpensive numerical-method regression, not a
claim that a production vortex will converge. Its damped linear iteration is
stable but nonnormal, and a single-secant proposal repeatedly fails the actual
infinity-norm test while a refilled history resolves both coupled directions.
"""

from dataclasses import fields, replace

import numpy as np
import pytest

from tdgl.bdg import (
    BdGProblem,
    PairingInteraction,
    SelfConsistencyConfig,
    SquareModel,
    solve,
    square_lattice,
    uniform_state,
)
from tdgl.bdg import self_consistency as sc


METHOD = "anderson_backtracking_cooldown"
COUPLING = np.array([[-0.0014, 0.0038], [-0.00625, 0.0035]])
ROOT = np.array([10.0, 10.0])
INITIAL = np.array([11.5, 10.8], complex)


def _problem(size=1, *, target_density=None):
    geometry = square_lattice(size, 1, boundary="open")
    return BdGProblem(
        geometry,
        SquareModel(hopping=0, chemical_potential=0.2),
        PairingInteraction(geometry, onsite=2),
        temperature=0.02,
        target_density=target_density,
    )


def _affine_evaluation(gap, phase=None):
    phase = np.ones(2) if phase is None else phase
    residual = phase * (-COUPLING @ (gap / phase - ROOT))
    return {
        "gap_update": gap + residual,
        "correlation_error_bound": 0.0,
        "density": np.ones(2),
        "energy": 0.0,
        "grand_potential": 0.0,
        "chemical_potential": 0.2,
        "excluded_gap_equation_residual": 0.0,
        "eigenpair_residual": 0.0,
        "bond_currents": np.zeros(1),
        "correlation_diagnostics": [],
    }


def _iterate(method, *, phase=None, iterations=20):
    phase = np.ones(2) if phase is None else phase
    problem, config = _problem(2), SelfConsistencyConfig(mixing_method=method)
    mixer = (
        sc._backtracking_cooldown_mix
        if method == METHOD
        else sc._backtracking_mix
    )
    gap, memory, rows = INITIAL * phase, {}, []
    for _ in range(iterations):
        evaluation = _affine_evaluation(gap, phase)
        residual = sc._align(
            evaluation["gap_update"], gap, problem.interaction.metric
        ) - gap
        error = float(np.max(np.abs(residual)))
        if error < 1e-12:
            break
        candidate, memory, accepted, details, cached = mixer(
            problem,
            gap,
            residual,
            config,
            memory,
            lambda value: _affine_evaluation(value, phase),
            0.0,
        )
        rows.append({"error": error, "accepted": accepted, **details})
        if accepted:
            # An independent direct evaluation verifies the unchanged safeguard.
            evaluated = _affine_evaluation(candidate, phase)
            target = sc._align(
                evaluated["gap_update"], candidate, problem.interaction.metric
            )
            assert np.max(np.abs(target - candidate)) < (
                1 - 1e-4 * details["anderson_step_fraction"]
            ) * error
            np.testing.assert_array_equal(
                cached["gap_update"], evaluated["gap_update"]
            )
        gap = candidate
    return gap, rows, memory


def test_coupled_stable_map_recovers_from_genuine_repeated_rejections():
    assert np.max(abs(np.linalg.eigvals(np.eye(2) - 0.5 * COUPLING))) < 1
    old_gap, old, _ = _iterate("anderson_backtracking")
    new_gap, new, memory = _iterate(METHOD)
    assert len(old) == 20
    assert [row["anderson_trial_evaluations"] for row in old] == [0, 1] + [6] * 18
    assert old[-1]["error"] > old[2]["error"] > 0.003
    assert np.max(abs(old_gap - ROOT)) > 1
    # Floating-point cancellation in G(x)-x can require one final correction.
    assert 8 <= len(new) <= 10
    assert [row["anderson_trial_evaluations"] for row in new[:8]] == [
        0, 1, 6, 0, 0, 0, 0, 1
    ]
    assert [row["anderson_cooldown_remaining"] for row in new[:8]] == [
        0, 0, 4, 3, 2, 1, 0, 0
    ]
    assert [row["anderson_cooldown_step"] for row in new[:8]] == (
        [False] * 3 + [True] * 4 + [False]
    )
    assert new[2]["anderson_history_reset"]
    assert len(memory["gaps"]) == 6
    np.testing.assert_allclose(new_gap, ROOT, atol=2e-9, rtol=0)
    assert np.max(abs(COUPLING @ (new_gap - ROOT))) < 1e-12


def test_complex_local_phase_covariance_of_recovery():
    phase = np.exp(1j * np.array([0.71, -1.23]))
    # Compare through the first recovered full-history step. A final rounding
    # correction can differ between coordinate systems at machine precision.
    plain, rows, memory = _iterate(METHOD, iterations=8)
    transformed, phased_rows, phased_memory = _iterate(
        METHOD, phase=phase, iterations=8
    )
    np.testing.assert_allclose(transformed, phase * plain, atol=2e-8, rtol=0)
    assert [row["anderson_trial_evaluations"] for row in phased_rows] == [
        row["anderson_trial_evaluations"] for row in rows
    ]
    np.testing.assert_allclose(
        phased_memory["gaps"], np.array(memory["gaps"]) * phase, atol=2e-8, rtol=0
    )
    np.testing.assert_allclose(
        phased_memory["residuals"],
        np.array(memory["residuals"]) * phase,
        atol=1e-10,
        rtol=0,
    )


@pytest.mark.parametrize("saved_iteration", [3, 4, 6, 7, 8])
def test_exact_checkpoint_continuation_during_and_after_refill(
    monkeypatch, tmp_path, saved_iteration
):
    problem = _problem(2)
    monkeypatch.setattr(
        sc, "_density_evaluation",
        lambda problem, gap, config, mu: _affine_evaluation(gap),
    )
    config = SelfConsistencyConfig(max_iterations=20, mixing_method=METHOD)
    direct = solve(problem, INITIAL, config=config)
    path = tmp_path / "checkpoint.h5"
    partial = solve(
        problem, INITIAL,
        config=replace(config, max_iterations=saved_iteration), checkpoint=path,
    )
    assert not partial.converged
    assert partial.mixer["anderson_cooldown_remaining"] == max(0, 7 - saved_iteration)
    resumed = solve(problem, config=config, restart=path)
    assert direct.converged and resumed.converged
    assert resumed.iteration == direct.iteration
    assert resumed.history == direct.history
    np.testing.assert_array_equal(resumed.gap, direct.gap)
    np.testing.assert_array_equal(resumed.mixer["next_gap"], direct.mixer["next_gap"])
    assert (
        resumed.mixer["anderson_cooldown_remaining"]
        == direct.mixer["anderson_cooldown_remaining"]
    )
    for key in ("gaps", "residuals"):
        np.testing.assert_array_equal(resumed.mixer[key], direct.mixer[key])


@pytest.mark.parametrize("counter", [None, True, -1, 5, 1.5])
def test_invalid_restart_cooldown_state_is_rejected(monkeypatch, counter):
    problem = _problem(2)
    monkeypatch.setattr(
        sc, "_density_evaluation",
        lambda problem, gap, config, mu: _affine_evaluation(gap),
    )
    config = SelfConsistencyConfig(max_iterations=3, mixing_method=METHOD)
    partial = solve(problem, INITIAL, config=config)
    partial.mixer["anderson_cooldown_remaining"] = counter
    with pytest.raises(ValueError, match="cooldown counter"):
        solve(problem, config=replace(config, max_iterations=20), restart=partial)


def test_refill_never_evaluates_trials_and_retains_only_fresh_history():
    problem, config = _problem(), SelfConsistencyConfig(mixing_method=METHOD)
    gap, residual = np.array([0.9j]), np.array([0.001j])
    stale = np.array([0.8j])
    memory = {"gaps": [stale], "residuals": [np.array([0.002j])]}
    calls = []

    def rejected(value):
        calls.append(value.copy())
        return {"gap_update": value + 0.002j, "correlation_error_bound": 0.0}

    candidate, memory, accepted, details, cached = sc._backtracking_cooldown_mix(
        problem, gap, residual, config, memory, rejected, 0.0
    )
    assert not accepted and cached is None and len(calls) == 6
    np.testing.assert_array_equal(memory["gaps"], [gap])
    assert memory["anderson_cooldown_remaining"] == 4
    for expected in (3, 2, 1, 0):
        gap = candidate
        candidate, memory, accepted, details, cached = sc._backtracking_cooldown_mix(
            problem, gap, residual, config, memory, rejected, 0.0
        )
        assert not accepted and cached is None
        assert len(calls) == 6
        assert details["anderson_trial_evaluations"] == 0
        assert memory["anderson_cooldown_remaining"] == expected
        np.testing.assert_array_equal(candidate, gap + 0.5 * residual)
    assert len(memory["gaps"]) == 5
    assert not any(np.array_equal(value, stale) for value in memory["gaps"])


@pytest.mark.parametrize("bad", ["uncertainty", "nonfinite_density"])
def test_trial_safeguards_are_not_relaxed_by_cooldown(bad):
    problem, config = _problem(), SelfConsistencyConfig(mixing_method=METHOD)
    gap, residual = np.array([0.9 + 0j]), np.array([0.001 + 0j])
    memory = {"gaps": [np.array([0.8 + 0j])], "residuals": [np.array([0.002 + 0j])]}

    def evaluation(value):
        return {
            "gap_update": value,
            "correlation_error_bound": 0.001 if bad == "uncertainty" else 0.0,
            "density": np.array([np.nan if bad == "nonfinite_density" else 1.0]),
        }

    candidate, updated, accepted, details, cached = sc._backtracking_cooldown_mix(
        problem, gap, residual, config, memory, evaluation, 0.0
    )
    assert not accepted and cached is None
    assert details["anderson_trial_evaluations"] == 6
    assert updated["anderson_cooldown_remaining"] == 4
    np.testing.assert_array_equal(candidate, gap + config.mixing * residual)


def test_atomic_bcs_and_convergence_criteria_remain_unchanged():
    problem = _problem()
    config = SelfConsistencyConfig(mixing_method=METHOD)
    state = solve(problem, uniform_state(problem, s=0.2j), config=config)
    assert state.converged
    np.testing.assert_allclose(state.gap, [1j * np.sqrt(0.96)], atol=2e-8, rtol=0)
    np.testing.assert_allclose(state.density, [1.2], atol=2e-8, rtol=0)
    assert state.energy == pytest.approx(-0.72, abs=1e-12)
    row = state.history[-1]
    assert row["gap_threshold"] == 1.01e-8
    assert row["gap_residual"] <= row["gap_threshold"]
    assert row["density_change"] <= config.density_tolerance
    assert row["energy_change_per_site"] <= config.energy_tolerance
    assert row["anderson_trial_evaluations"] == 0
    assert not row["accelerated_step"]
    np.testing.assert_array_equal(state.mixer["next_gap"], state.gap)


def test_configuration_identity_opts_in_without_new_fields():
    default = SelfConsistencyConfig()
    original = replace(default, mixing_method="anderson_backtracking")
    opted_in = replace(default, mixing_method=METHOD)
    assert default.mixing_method == "linear"
    assert len(fields(SelfConsistencyConfig)) == 15
    original_identity, new_identity = original.identity(), opted_in.identity()
    assert new_identity.pop("mixing_method") == METHOD
    assert original_identity.pop("mixing_method") == "anderson_backtracking"
    assert new_identity == original_identity
    _, rows, memory = _iterate("anderson_backtracking", iterations=5)
    assert not any("cooldown" in key for row in rows for key in row)
    assert set(memory) == {"gaps", "residuals"}
