"""Empirical twist refinement of an immutable saved BdG state."""

from dataclasses import dataclass
import numpy as np

from .bulk import twist_grid
from .results import compute_spectra, fingerprint, code_identity


@dataclass(frozen=True)
class SpectralRefinementConfig:
    """Converge the quadrature at fixed gap, energies, sites and linewidth.

    Two consecutive nested-grid comparisons and an independently shifted final
    grid must pass. This is empirical evidence, not a mathematical error bound
    or a check of equilibrium, physical cell size, or linewidth dependence.
    """

    grids: tuple = (1, 2, 4, 8, 16, 32)
    absolute_tolerance: float = 0.005
    relative_tolerance: float = 0.0
    consecutive_passes: int = 2
    shifted_check: bool = True

    def __post_init__(self):
        grids = tuple(self.grids)
        if len(grids) < 2 or any(
            isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1
            for n in grids
        ):
            raise ValueError("Supply at least two positive integer grid sizes.")
        if any(b <= a or b % a for a, b in zip(grids, grids[1:])):
            raise ValueError(
                "Grids must strictly increase as nested integer multiples."
            )
        if (
            isinstance(self.consecutive_passes, bool)
            or not isinstance(self.consecutive_passes, (int, np.integer))
            or not 1 <= self.consecutive_passes < len(grids)
        ):
            raise ValueError(
                "consecutive_passes must fit the available grid comparisons."
            )
        for name in ("absolute_tolerance", "relative_tolerance"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.absolute_tolerance <= 0:
            raise ValueError("absolute_tolerance must be positive.")
        if not isinstance(self.shifted_check, bool):
            raise ValueError("shifted_check must be boolean.")
        object.__setattr__(self, "grids", grids)


def _difference(first, second, config):
    delta = np.abs(first.ldos - second.ldos)

    # Each averaged Chebyshev LDOS error is bounded by the largest per-twist
    # tail bound because all quadrature weights are nonnegative and sum to one.
    def tail_bound(sample):
        return max(
            (
                row.get("absolute_ldos_tail_bound", 0.0)
                for row in sample.metadata.get("spectral_diagnostics", [])
            ),
            default=0.0,
        )

    numerical_bound = tail_bound(first) + tail_bound(second)
    threshold = config.absolute_tolerance + config.relative_tolerance * np.maximum(
        np.abs(first.ldos), np.abs(second.ldos)
    )
    return {
        "max_absolute_difference": float(np.max(delta)),
        "rms_difference": float(np.sqrt(np.mean(delta**2))),
        "combined_series_tail_bound": float(numerical_bound),
        "max_tolerance_ratio": float(np.max((delta + numerical_bound) / threshold)),
        "passed": bool(np.all(delta + numerical_bound <= threshold)),
    }


def refine_spectra(
    problem,
    state,
    energies,
    broadening,
    *,
    config=None,
    solver=None,
    method="dense",
    sparse_config=None,
    sites=None,
    on_sample=None,
):
    """Return the finest computed spectrum and a bounded refinement report.

    ``on_sample(label, spectrum)`` can persist every computed grid without
    retaining all spectra in memory. Neither the input state nor its evidence
    labels are changed. The shifted check samples half a grid spacing away in
    each periodic direction. A failed shifted check forces further refinement.
    """
    config = config or SpectralRefinementConfig()
    if not isinstance(config, SpectralRefinementConfig):
        raise TypeError("config must be SpectralRefinementConfig.")
    if tuple(problem.geometry.boundary) != ("periodic", "periodic"):
        raise ValueError(
            "Two-dimensional twist refinement requires periodic boundaries."
        )
    source_state = fingerprint(state)
    observation_code = code_identity()
    report = {
        "schema": "tdgl.bdg.spectral_twist_refinement",
        "version": 1,
        "state_fingerprint": source_state,
        "producing_state_code_identity": state.metadata.get("code_identity"),
        "absolute_tolerance": config.absolute_tolerance,
        "relative_tolerance": config.relative_tolerance,
        "required_consecutive_passes": config.consecutive_passes,
        "shifted_check_required": config.shifted_check,
        "broadening": float(broadening),
        "history": [],
        "twist_converged": False,
        "spectrally_converged": False,
        "scope": "twist quadrature at fixed saved gap, linewidth, energies and observed sites",
        "unchecked": [
            "equilibrium quadrature",
            "energy interpolation",
            "physical finite size",
            "linewidth dependence",
            "unobserved sites",
        ],
    }
    previous = None
    streak = 0
    for grid in config.grids:
        current = compute_spectra(
            problem,
            state,
            energies,
            broadening,
            twists=twist_grid(grid),
            solver=solver,
            method=method,
            sparse_config=sparse_config,
            sites=sites,
        )
        if on_sample is not None:
            on_sample(f"grid_{grid}", current)
        row = {
            "grid": int(grid),
            "twists": int(grid**2),
            "comparison": None,
            "shifted_comparison": None,
        }
        if previous is not None:
            row["comparison"] = _difference(previous, current, config)
            streak = streak + 1 if row["comparison"]["passed"] else 0
        if streak >= config.consecutive_passes:
            if config.shifted_check:
                shifted = compute_spectra(
                    problem,
                    state,
                    energies,
                    broadening,
                    twists=np.asarray(twist_grid(grid)) + np.pi / grid,
                    solver=solver,
                    method=method,
                    sparse_config=sparse_config,
                    sites=sites,
                )
                if on_sample is not None:
                    on_sample(f"grid_{grid}_shifted", shifted)
                row["shifted_comparison"] = _difference(current, shifted, config)
                report["twist_converged"] = row["shifted_comparison"]["passed"]
                if not report["twist_converged"]:
                    streak = 0
            else:
                report["twist_converged"] = True
        row["consecutive_passes"] = streak
        report["history"].append(row)
        previous = current
        if report["twist_converged"]:
            break
    report.update(
        final_grid=int(grid),
        observed_sites=current.ldos.shape[1],
        energy_points=len(current.energies),
        energy_window=[float(current.energies[0]), float(current.energies[-1])],
        stop_reason=(
            "tolerance_passed" if report["twist_converged"] else "grid_budget_exhausted"
        ),
        observation_code_identity=current.metadata["code_identity"],
    )
    current.metadata["twist_refinement"] = report
    if code_identity() != observation_code:
        raise RuntimeError(
            "Observation source changed during refinement; results are not accepted."
        )
    if fingerprint(state) != source_state:
        raise RuntimeError("Input state changed during spectral refinement.")
    return current, report
