"""Refinement must withstand misleading coarse grids and preserve saved gaps."""

from types import SimpleNamespace
import numpy as np
import pytest
from tdgl.bdg import (
    BdGProblem,
    SquareModel,
    PairingInteraction,
    square_lattice,
    prescribed_state,
    uniform_state,
    SpectralRefinementConfig,
    refine_spectra,
)
from tdgl.bdg.results import fingerprint
import tdgl.bdg.refinement as refinement


def isolated_problem():
    geometry = square_lattice(1, 1, boundary="periodic")
    problem = BdGProblem(
        geometry,
        SquareModel(hopping=0, chemical_potential=0.1),
        PairingInteraction(geometry, onsite=1),
    )
    return problem, prescribed_state(problem, uniform_state(problem, s=0.2))


def test_atomic_limit_matches_analytic_ldos_and_keeps_input_unchanged():
    problem, state = isolated_problem()
    before = fingerprint(state)
    energies = np.linspace(-1, 1, 41)
    width = 0.08
    observed = []
    spectrum, report = refine_spectra(
        problem,
        state,
        energies,
        width,
        config=SpectralRefinementConfig(grids=(1, 2, 4), absolute_tolerance=1e-12),
        on_sample=lambda label, value: observed.append(label),
    )
    energy = np.sqrt(0.1**2 + 0.2**2)
    weights = [0.5 * (1 - 0.1 / energy), 0.5 * (1 + 0.1 / energy)]
    expected = sum(
        w * width / (np.pi * ((energies - e) ** 2 + width**2))
        for w, e in zip(weights, (energy, -energy))
    )
    np.testing.assert_allclose(spectrum.ldos[:, 0], expected, atol=1e-13)
    assert report["twist_converged"] and not report["spectrally_converged"]
    assert observed == ["grid_1", "grid_2", "grid_4", "grid_4_shifted"]
    assert before == fingerprint(state)


def test_shifted_grid_catches_coarse_aliasing_and_forces_more_work(monkeypatch):
    problem, state = isolated_problem()

    def sample(*args, twists, **kwargs):
        grid = int(round(np.sqrt(len(twists))))
        shifted = not np.allclose(twists[0], 0)
        value = 2.0 if shifted and grid == 4 else 1.0
        return SimpleNamespace(
            ldos=np.array([[value], [value]]),
            energies=np.array([-0.1, 0.1]),
            metadata={"code_identity": "test"},
        )

    monkeypatch.setattr(refinement, "compute_spectra", sample)
    _, report = refine_spectra(
        problem,
        state,
        [-0.1, 0.1],
        0.1,
        config=SpectralRefinementConfig(grids=(1, 2, 4, 8, 16)),
    )
    assert not report["history"][2]["shifted_comparison"]["passed"]
    assert report["final_grid"] == 16 and report["twist_converged"]
    assert report["history"][3]["consecutive_passes"] == 1


def test_one_apparently_good_pair_is_not_convergence(monkeypatch):
    problem, state = isolated_problem()

    def sample(*args, twists, **kwargs):
        value = {1: 1.0, 4: 1.0, 16: 2.0}[len(twists)]
        return SimpleNamespace(
            ldos=np.array([[value]]),
            energies=np.array([0.0]),
            metadata={"code_identity": "test"},
        )

    monkeypatch.setattr(refinement, "compute_spectra", sample)
    _, report = refine_spectra(
        problem,
        state,
        [-0.1, 0.1],
        0.1,
        config=SpectralRefinementConfig(grids=(1, 2, 4)),
    )
    assert not report["twist_converged"]
    assert report["stop_reason"] == "grid_budget_exhausted"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grids": (1, 2)},
        {"grids": (1, 3, 4)},
        {"grids": (1, 2, 2)},
        {"absolute_tolerance": 0},
        {"relative_tolerance": -1},
        {"shifted_check": 1},
    ],
)
def test_invalid_refinement_policy(kwargs):
    with pytest.raises(ValueError):
        SpectralRefinementConfig(**kwargs)


def test_approximation_error_cannot_masquerade_as_quadrature_convergence():
    # Identical truncated series can agree despite exceeding the requested
    # tolerance. Their independent error bounds must also fit the budget.
    sample = SimpleNamespace(
        ldos=np.ones((2, 1)),
        metadata={"spectral_diagnostics": [{"absolute_ldos_tail_bound": 0.004}]},
    )
    comparison = refinement._difference(
        sample, sample, SpectralRefinementConfig(absolute_tolerance=0.005)
    )
    assert comparison["max_absolute_difference"] == 0
    assert comparison["combined_series_tail_bound"] == 0.008
    assert not comparison["passed"]


def test_source_change_during_observation_is_not_accepted(monkeypatch):
    problem, state = isolated_problem()
    identities = iter(["before", "after"])
    monkeypatch.setattr(refinement, "code_identity", lambda: next(identities))
    with pytest.raises(RuntimeError, match="source changed"):
        refine_spectra(
            problem,
            state,
            [-0.1, 0.1],
            0.1,
            config=SpectralRefinementConfig(grids=(1, 2, 4)),
        )
