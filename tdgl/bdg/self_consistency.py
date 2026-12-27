"""Equilibrium gap iteration with explicit interaction and branch history."""

from dataclasses import asdict, dataclass, field, replace
from copy import deepcopy
import json

import numpy as np
from scipy.optimize import brentq

from .results import BdGState, fingerprint, canonical_json, code_identity, _decode
from .solvers import DenseSolverConfig, dense_correlations
from .sparse import SparseCorrelationConfig, sparse_evaluate


def _twists(twists, weights=None):
    twists = np.asarray(twists, float)
    if (
        twists.ndim != 2
        or twists.shape[1] != 2
        or not len(twists)
        or not np.all(np.isfinite(twists))
    ):
        raise ValueError("twists must have shape (samples, 2) in radians.")
    weights = (
        np.ones(len(twists)) / len(twists)
        if weights is None
        else np.asarray(weights, float)
    )
    if (
        weights.shape != (len(twists),)
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1, atol=1e-13, rtol=1e-13)
    ):
        raise ValueError("Twist weights must be finite, nonnegative and sum to one.")
    return tuple(map(tuple, twists)), tuple(weights)


@dataclass(frozen=True)
class SelfConsistencyConfig:
    max_iterations: int = 300
    mixing: float = 0.5
    mixing_method: str = "linear"
    anderson_depth: int = 5
    gap_atol: float = 1e-10
    gap_rtol: float = 1e-8
    reference_scale: float = 1.0
    density_tolerance: float = 1e-8
    energy_tolerance: float = 1e-10
    twists: tuple = ((0.0, 0.0),)
    twist_weights: tuple = None
    chemical_potential_bracket: tuple = None
    solver: DenseSolverConfig = field(default_factory=DenseSolverConfig)
    correlation_method: str = "dense"
    sparse_config: SparseCorrelationConfig = field(
        default_factory=lambda: SparseCorrelationConfig(tolerance=1e-12)
    )

    def __post_init__(self):
        for name in ("max_iterations", "anderson_depth"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")
        for name in (
            "mixing",
            "gap_atol",
            "gap_rtol",
            "reference_scale",
            "density_tolerance",
            "energy_tolerance",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.mixing > 1 or self.mixing_method not in (
            "linear",
            "anderson",
            "anderson_backtracking",
            "anderson_backtracking_cooldown",
        ):
            raise ValueError(
                "Use mixing in (0,1] and mixing_method linear, anderson, "
                "anderson_backtracking or anderson_backtracking_cooldown."
            )
        twists, weights = _twists(self.twists, self.twist_weights)
        object.__setattr__(self, "twists", twists)
        object.__setattr__(self, "twist_weights", weights)
        if self.chemical_potential_bracket is not None:
            bracket = np.asarray(self.chemical_potential_bracket, float)
            if (
                bracket.shape != (2,)
                or not np.all(np.isfinite(bracket))
                or bracket[0] >= bracket[1]
            ):
                raise ValueError(
                    "chemical_potential_bracket must be finite and increasing."
                )
            object.__setattr__(self, "chemical_potential_bracket", tuple(bracket))
        if not isinstance(self.solver, DenseSolverConfig):
            raise TypeError("solver must be DenseSolverConfig.")
        if self.correlation_method not in (
            "dense",
            "dense_gpu",
            "chebyshev",
            "bulk_dense",
        ):
            raise ValueError(
                "correlation_method must be dense, dense_gpu, chebyshev or bulk_dense."
            )
        if not isinstance(self.sparse_config, SparseCorrelationConfig):
            raise TypeError("sparse_config must be SparseCorrelationConfig.")

    def identity(self):
        """Physics/numerics identity permits only increased resource budgets."""
        settings = asdict(self)
        settings.pop("max_iterations")
        settings.pop("solver")
        settings["sparse_config"].pop("memory_budget_bytes")
        settings["sparse_config"].pop("max_moments")
        return settings


def _at_mu(problem, chemical_potential):
    return replace(
        problem,
        model=replace(problem.model, chemical_potential=float(chemical_potential)),
    )


def _gap_array(initial, count):
    gap = np.array(getattr(initial, "gap", initial), complex, copy=True)
    if gap.shape != (count,) or not np.all(np.isfinite(gap)):
        raise ValueError(
            "Initial gap must be a finite vector on the interaction bonds."
        )
    return gap


def evaluate(problem, gap, *, config=None, chemical_potential=None):
    """Evaluate the unmixed equation, spin-summed density and thermodynamics.

    A single bond gap is shared by every twist, whose anomalous contributions
    are reduced before the interaction update. The scalar cost is the signed
    sum of metric_l |Delta_l|^2/g_l. Channel kernels use their inverse on
    the allowed gap range. A pairing cutoff acts on the electron and hole
    normal-state Hamiltonians and on the conjugate gap derivative.
    """
    from .hamiltonian import hamiltonian, normal_matrix, pairing_expectations

    config = config or SelfConsistencyConfig()
    interaction = problem.interaction
    gap = _gap_array(interaction.validate_gap(gap), len(interaction.bonds))
    mu = (
        problem.model.chemical_potential
        if chemical_potential is None
        else chemical_potential
    )
    current = _at_mu(problem, mu)
    density = np.zeros(len(problem.geometry.positions))
    anomalous = np.zeros(len(gap), complex)
    electronic = 0.0
    residual = 0.0
    currents = np.zeros(len(problem.geometry.bonds))
    approximation_error = 0.0
    approximation_history = []
    samples = (
        ((None, 1.0),)
        if config.correlation_method == "bulk_dense"
        else zip(config.twists, config.twist_weights)
    )
    for twist, weight in samples:
        dense_cutoff = config.correlation_method == "dense" and current.pairing_cutoff is not None
        if dense_cutoff or config.correlation_method in ("chebyshev", "bulk_dense", "dense_gpu"):
            if dense_cutoff:
                from .cutoff import dense_cutoff_evaluate

                result = dense_cutoff_evaluate(current, gap, twist=twist, config=config.solver)
            elif config.correlation_method == "dense_gpu":
                from .gpu import gpu_evaluate

                result = gpu_evaluate(current, gap, twist=twist, config=config.solver)
            elif config.correlation_method == "bulk_dense":
                from .bulk import bulk_evaluate

                result = bulk_evaluate(
                    current,
                    gap,
                    config.twists,
                    config.twist_weights,
                    memory_budget_bytes=config.solver.memory_budget_bytes,
                )
            else:
                result = sparse_evaluate(
                    current, gap, twist=twist, config=config.sparse_config
                )
            anomalous += weight * result["pair_expectations"]
            density += weight * result["density"]
            electronic += weight * result["electronic_grand_potential"]
            currents += weight * result["bond_currents"]
            approximation_error += weight * result["numerical_error"]
            approximation_history.append(result["approximation"])
            residual = max(residual, result.get("eigenpair_residual", 0.0))
            continue
        normal = normal_matrix(current, twist=-np.asarray(twist))
        result = dense_correlations(
            hamiltonian(current, gap, twist=twist),
            current.temperature,
            normal_trace=normal.diagonal().sum(),
            config=config.solver,
        )
        anomalous += weight * pairing_expectations(
            current, result.anomalous, twist=twist
        )
        density += weight * result.density
        electronic += weight * result.electronic_grand_potential
        residual = max(residual, result.eigensystem.residual)
        n = len(density)
        for index, bond in enumerate(problem.geometry.bonds):
            hopping = -current.model.bond_hopping(bond) * current.magnetic.link(
                current.geometry, bond
            )
            phase = np.exp(1j * np.dot(twist, bond.image))
            currents[index] += weight * (
                -2
                * np.imag(
                    hopping * phase * result.occupation[bond.j, bond.i]
                    + (hopping * phase.conjugate()).conjugate()
                    * result.occupation[n + bond.j, n + bond.i]
                )
            )
            if bond.i == bond.j:
                currents[index] -= weight * 2 * np.imag(hopping * phase.conjugate())
    if interaction.has_channel_kernel:
        cost, interaction_currents = interaction.condensation_and_currents(gap, anomalous)
        currents += interaction_currents
        raw = interaction.kernel @ anomalous
        target = raw.copy()
    else:
        cost = float(np.sum(interaction.metric * np.abs(gap) ** 2 / interaction.strengths))
        raw = interaction.strengths * anomalous
        target = interaction.constrain(raw)
    excluded = float(np.linalg.norm(np.sqrt(interaction.metric) * (raw - target)))
    extra = {}
    if interaction.has_channel_kernel and not interaction._kernel_range.full_range:
        # The constraint path reports the drive g F lost to the projection. A
        # kernel has no strength for its null channels, so report the pair
        # amplitude F there instead (a competing-channel indicator; F units).
        null = anomalous - interaction.constrain(anomalous)
        extra["kernel_null_space_pair_amplitude"] = float(
            np.linalg.norm(np.sqrt(interaction.metric) * null)
        )
    if current.pairing_cutoff is not None:
        extra["pairing_window_offset"] = float(current.pairing_window_offset)
    omega = electronic + cost
    energy = (
        omega
        if problem.target_density is None
        else omega + mu * problem.target_density * len(density)
    )
    return {
        "gap_update": target,
        "unconstrained_gap_update": raw,
        "density": density,
        "grand_potential": omega,
        "energy": float(energy),
        "condensation_cost": cost,
        "chemical_potential": float(mu),
        "eigenpair_residual": residual,
        "bond_currents": currents,
        "excluded_gap_equation_residual": excluded,
        "correlation_error_bound": approximation_error,
        "correlation_diagnostics": approximation_history,
        **extra,
    }


def _density_evaluation(problem, gap, config, mu):
    if problem.target_density is None:
        return evaluate(problem, gap, config=config, chemical_potential=mu)
    cache = {}

    def difference(value):
        result = evaluate(problem, gap, config=config, chemical_potential=value)
        cache[float(value)] = result
        return result["density"].mean() - problem.target_density

    if config.chemical_potential_bracket is None:
        width = max(1.0, abs(mu))
        lower, upper = mu - width, mu + width
        for _ in range(30):
            if difference(lower) <= 0 <= difference(upper):
                break
            width *= 2
            lower, upper = mu - width, mu + width
        else:
            raise ValueError("Could not bracket the target density.")
    else:
        lower, upper = config.chemical_potential_bracket
    root = brentq(
        difference,
        lower,
        upper,
        xtol=min(1e-12, config.density_tolerance * 0.01),
        rtol=1e-14,
    )
    result = cache.get(float(root))
    if result is None:
        result = evaluate(problem, gap, config=config, chemical_potential=root)
    if (
        abs(result["density"].mean() - problem.target_density)
        > config.density_tolerance
    ):
        raise ValueError(
            "Density root did not reach tolerance; at T=0 a discrete normal spectrum may be discontinuous."
        )
    return result


def _align(target, gap, metric):
    overlap = np.vdot(gap * metric, target)
    if abs(overlap) > np.finfo(float).tiny:
        return target * np.exp(-1j * np.angle(overlap))
    return target


def _iteration_target(interaction, target, gap):
    # Repulsion can reverse a gap update even at nonzero amplitude. Rotating
    # that update by pi would turn an anti-fixed point into a stationary state.
    if interaction.has_repulsion:
        return target
    return _align(target, gap, interaction.metric)


def _gap_error_amplification(interaction):
    """Infinity-norm bound for the interaction plus constrained projection."""
    if interaction.has_channel_kernel:
        return float(abs(interaction.kernel).sum(axis=1).max())
    if interaction.has_repulsion:
        if interaction.constraint is None:
            return float(np.max(np.abs(interaction.strengths)))
        # Bound ||B L diag(g)|| without building a dense bond-by-bond map.
        # The positive-metric Cauchy-Schwarz bound below fails for signed W.
        basis, left = interaction.signed_projection_factors()
        row_sums = np.sum(np.abs(left * interaction.strengths), axis=1)
        return float(np.max(np.abs(basis) @ row_sums))
    if interaction.constraint is None:
        return float(np.max(interaction.strengths))
    # The constraint is an orthogonal projection in W=metric/g. Thus
    # |P g dF|_infinity <= ||g dF||_W / sqrt(min W). This avoids unstable
    # normal equations for allowed, nearly dependent diagnostic bases.
    return float(
        np.sqrt(
            np.max(interaction.strengths / interaction.metric)
            * np.sum(interaction.metric * interaction.strengths)
        )
    )


def _mix(gap, residual, config, memory):
    linear = gap + config.mixing * residual
    xs = list(memory.get("gaps", []))
    rs = list(memory.get("residuals", []))
    xs.append(gap.copy())
    rs.append(residual.copy())
    xs, rs = xs[-config.anderson_depth - 1 :], rs[-config.anderson_depth - 1 :]
    result, accelerated = linear, False
    if config.mixing_method == "anderson" and len(xs) > 1:
        dx = np.column_stack([xs[j + 1] - xs[j] for j in range(len(xs) - 1)])
        dr = np.column_stack([rs[j + 1] - rs[j] for j in range(len(rs) - 1)])
        # Real coefficients act on the real and imaginary gap together.
        matrix = np.concatenate((dr.real, dr.imag), axis=0)
        rhs = np.r_[residual.real, residual.imag]
        try:
            coeff = np.linalg.lstsq(matrix, rhs, rcond=1e-10)[0]
            proposal = linear - (dx + config.mixing * dr) @ coeff
            if np.all(np.isfinite(proposal)) and np.linalg.norm(
                proposal - gap
            ) <= 5 * max(np.linalg.norm(residual), config.gap_atol):
                result, accelerated = proposal, True
        except np.linalg.LinAlgError:
            pass
    return result, {"gaps": xs, "residuals": rs}, accelerated


def _backtracking_mix(
    problem, gap, residual, config, memory, evaluation, correlation_error
):
    """Safeguard Anderson with actual unmixed residual evaluations.

    This opt-in policy uses real least squares with an SVD cutoff of 1e-5,
    a step bound of 20% of the current gap norm, and at most six halvings
    (fractions 1 through 1/32). The norm floor is gap_atol*sqrt(n_bonds),
    not the convergence reference scale. Sparse approximation allowances
    must also permit a demonstrable decrease. Failed trials discard stale
    history and fall back to ordinary damping. No convergence tolerance is
    changed; acceptance here is only permission to try the next iterate.

    The returned evaluation corresponds exactly to the returned candidate
    and can be reused by the next iteration. It need not be checkpointed:
    restarting evaluates the saved pending gap again with the same policy.
    """
    linear = problem.interaction.constrain(gap + config.mixing * residual)
    xs = list(memory.get("gaps", [])) + [gap.copy()]
    rs = list(memory.get("residuals", [])) + [residual.copy()]
    xs, rs = xs[-config.anderson_depth - 1 :], rs[-config.anderson_depth - 1 :]
    memory = {"gaps": xs, "residuals": rs}
    details = {
        "anderson_trial_evaluations": 0,
        "anderson_candidate_residual": None,
        "anderson_candidate_error_bound": None,
        "anderson_step_fraction": None,
    }
    if len(xs) < 2:
        return linear, memory, False, details, None
    failed_memory = {"gaps": [gap.copy()], "residuals": [residual.copy()]}
    dx = np.column_stack([xs[j + 1] - xs[j] for j in range(len(xs) - 1)])
    dr = np.column_stack([rs[j + 1] - rs[j] for j in range(len(rs) - 1)])
    try:
        coeff = np.linalg.lstsq(
            np.concatenate((dr.real, dr.imag), axis=0),
            np.r_[residual.real, residual.imag],
            rcond=1e-5,
        )[0]
    except np.linalg.LinAlgError:
        return linear, failed_memory, False, details, None
    step = config.mixing * residual - (dx + config.mixing * dr) @ coeff
    step_norm = np.linalg.norm(step)
    if not np.all(np.isfinite(step)) or not np.isfinite(step_norm):
        return linear, failed_memory, False, details, None
    limit = 0.2 * max(np.linalg.norm(gap), config.gap_atol * np.sqrt(len(gap)))
    if step_norm > limit:
        step *= limit / step_norm
    amplification = _gap_error_amplification(problem.interaction)
    current_lower_bound = max(
        0.0, float(np.max(np.abs(residual))) - correlation_error * amplification
    )
    for trial in range(6):
        fraction = 0.5**trial
        candidate = problem.interaction.constrain(gap + fraction * step)
        result = evaluation(candidate)
        details["anderson_trial_evaluations"] += 1
        target = _iteration_target(problem.interaction, result["gap_update"], candidate)
        candidate_residual = float(np.max(np.abs(target - candidate)))
        candidate_bound = result["correlation_error_bound"] * amplification
        if (
            np.isfinite(candidate_residual)
            and np.isfinite(candidate_bound)
            and candidate_bound >= 0
            and all(
                np.all(np.isfinite(result[key]))
                for key in ("density", "energy", "chemical_potential")
                if key in result
            )
            and candidate_residual + candidate_bound
            < (1 - 1e-4 * fraction) * current_lower_bound
        ):
            details.update(
                anderson_candidate_residual=candidate_residual,
                anderson_candidate_error_bound=candidate_bound,
                anderson_step_fraction=fraction,
            )
            return candidate, memory, True, details, result
    return linear, failed_memory, False, details, None


def _backtracking_cooldown_mix(
    problem, gap, residual, config, memory, evaluation, correlation_error
):
    """Refill the Anderson history with fresh damped steps after rejection.

    The failed proposal's ordinary fallback is fresh linear step one. After
    another depth-1 ordinary steps, retry with depth fresh secants. No trial
    evaluations occur during this refill. The original infinity-norm decrease
    test, approximation allowance, step bound and six trial fractions apply
    unchanged. The counter is checkpointed together with the fresh history.
    This policy changes only the proposal schedule, never stationarity tests.
    """
    remaining = memory.get("anderson_cooldown_remaining", 0)
    if remaining:
        xs = list(memory.get("gaps", [])) + [gap.copy()]
        rs = list(memory.get("residuals", [])) + [residual.copy()]
        updated = {
            "gaps": xs[-config.anderson_depth - 1 :],
            "residuals": rs[-config.anderson_depth - 1 :],
            "anderson_cooldown_remaining": remaining - 1,
        }
        details = {
            "anderson_trial_evaluations": 0,
            "anderson_candidate_residual": None,
            "anderson_candidate_error_bound": None,
            "anderson_step_fraction": None,
            "anderson_cooldown_remaining": remaining - 1,
            "anderson_cooldown_step": True,
            "anderson_history_reset": False,
        }
        return (
            problem.interaction.constrain(gap + config.mixing * residual),
            updated,
            False,
            details,
            None,
        )
    candidate, updated, accepted, details, cached = _backtracking_mix(
        problem, gap, residual, config, memory, evaluation, correlation_error
    )
    # A one-point initial history has no proposal to reject. Every other
    # unsuccessful attempt (including an invalid least-squares step) resets.
    rejected = bool(memory.get("gaps")) and not accepted
    remaining = config.anderson_depth - 1 if rejected else 0
    updated["anderson_cooldown_remaining"] = remaining
    details.update(
        anderson_cooldown_remaining=remaining,
        anderson_cooldown_step=False,
        anderson_history_reset=rejected,
    )
    return candidate, updated, accepted, details, cached


def _diagnostics(problem, gap):
    from .results import has_extended_pairing, sector_metadata, _runtime_identity

    projection = problem.interaction.project(gap)
    result = {
        **sector_metadata(problem.interaction),
        "channel_projection": asdict(projection),
        "hartree": "excluded",
        "stability": "not_established",
        "constraint": problem.interaction.constraint,
        "thermodynamic_ensemble": (
            "grand_canonical" if problem.target_density is None else "canonical"
        ),
        "seed_label_is_final_symmetry": False,
    }
    if has_extended_pairing(problem):
        result["pairing_problem_schema_version"] = 3
    if problem.interaction.pairing_sector == "triplet_dz":
        result.update(
            runtime_identity=_runtime_identity(),
            normalized_p_chirality=projection.normalized_p_chirality,
            px_py_relative_phase=float(
                np.angle(
                    projection.coefficients[0].conjugate() * projection.coefficients[1]
                )
            ),
        )
    else:
        result.update(
            d_chirality=projection.chirality,
            s_d1_relative_phase=float(
                np.angle(
                    projection.coefficients[0].conjugate() * projection.coefficients[1]
                )
            ),
        )
    return result


def _backend_metadata(config):
    """Record CUDA execution separately without changing CPU identities."""
    if config.correlation_method != "dense_gpu":
        return {}
    from .gpu import gpu_runtime_identity
    from .results import _runtime_identity

    return dict(
        dense_backend="cupy_cuda",
        runtime_identity=_runtime_identity(),
        gpu_runtime_identity=gpu_runtime_identity(),
    )


def _record_pairing_window(problem, state, *, warn):
    """Record (and optionally warn about) the window offset at the solved chemical potential.

    Only problems with a pairing cutoff get the key, so default metadata is unchanged.
    The warning is issued for final states only, not for trial chemical potentials
    of the density search.
    """
    if problem.pairing_cutoff is None:
        return state
    offset = float(problem.with_chemical_potential(state.chemical_potential).pairing_window_offset)
    state.metadata["pairing_window_offset"] = offset
    if warn and abs(offset) > problem.pairing_cutoff["width"]:
        import warnings

        warnings.warn(
            "pairing window reference_mu differs from the solved chemical potential "
            f"by {offset:+.4g}, more than the window width; the window is not centred on "
            "the Fermi level (set reference_mu explicitly if that is intended).",
            RuntimeWarning,
            stacklevel=3,
        )
    return state


def prescribed_state(problem, initial, *, config=None):
    """Evaluate a declared gap without asserting self-consistency."""
    config = config or SelfConsistencyConfig()
    gap = _gap_array(
        problem.interaction.validate_gap(initial), len(problem.interaction.bonds)
    )
    evaluation = _density_evaluation(
        problem, gap, config, problem.model.chemical_potential
    )
    return _record_pairing_window(problem, BdGState(
        gap,
        evaluation["chemical_potential"],
        evaluation["density"],
        evaluation["energy"],
        "prescribed",
        0,
        [],
        fingerprint(problem),
        config.identity(),
        {},
        dict(
            _diagnostics(problem, gap),
            **_backend_metadata(config),
            bond_currents=evaluation["bond_currents"],
            seed_label=getattr(initial, "label", None),
            seed_metadata=_decode(
                json.loads(canonical_json(getattr(initial, "metadata", {})))
            ),
            run_config=asdict(config),
            code_identity=code_identity(),
            correlation_diagnostics=evaluation["correlation_diagnostics"],
            excluded_gap_equation_residual=evaluation["excluded_gap_equation_residual"],
            current_convention="dOmega/d electron link phase; energy units, canonical bond orientation; multiply by charge/hbar for electrical current",
        ),
    ), warn=True)


def solve(problem, initial=None, *, config=None, restart=None, checkpoint=None):
    """Relax a bond gap; optionally continue an exact validated checkpoint.

    max_iterations is a total iteration budget and may be increased on
    restart. A warm start for changed physics/settings is explicit: supply
    the old state's gap as initial instead of restart. Checkpoints retain the
    pending next gap plus all Anderson history, so continuation does not
    repeat or omit an update.
    """
    config = config or SelfConsistencyConfig()
    count = len(problem.interaction.bonds)
    if not count:
        raise ValueError(
            "Self-consistency requires at least one active pairing bond."
        )
    if restart is not None:
        if initial is not None:
            raise ValueError("Supply initial or restart, not both.")
        state = (
            BdGState.load(restart, problem=problem)
            if not isinstance(restart, BdGState)
            else restart
        )
        from .results import _validate_sector_metadata, validate_runtime_identity

        _validate_sector_metadata(
            state.metadata, sector=problem.interaction.pairing_sector
        )
        validate_runtime_identity(state.metadata, settings=state.settings)
        if state.metadata.get("code_identity") != code_identity():
            raise ValueError(
                "Restart code identity changed; supply initial=old_state.gap for an explicit new warm start."
            )
        if state.problem_fingerprint != fingerprint(problem) or fingerprint(
            state.settings
        ) != fingerprint(config.identity()):
            raise ValueError(
                "Restart physics, constraints, twists or numerical settings changed; use an explicit warm start."
            )
        if state.converged:
            return state
        gap = _gap_array(state.mixer.get("next_gap", state.gap), count)
        memory = {
            key: state.mixer[key] for key in ("gaps", "residuals") if key in state.mixer
        }
        if config.mixing_method == "anderson_backtracking_cooldown":
            remaining = state.mixer.get("anderson_cooldown_remaining")
            if (
                isinstance(remaining, (bool, np.bool_))
                or not isinstance(remaining, (int, np.integer))
                or not 0 <= remaining < config.anderson_depth
            ):
                raise ValueError("Restart has an invalid Anderson cooldown counter.")
            memory["anderson_cooldown_remaining"] = int(remaining)
        history = list(state.history)
        start = state.iteration
        mu = state.chemical_potential
        previous_density = state.density
        previous_energy = state.energy
        previous_correlation_error = (
            state.history[-1].get("correlation_error_bound", 0.0)
            if state.history
            else 0.0
        )
        restart_kind = (
            "exact_continuation"
            if "next_gap" in state.mixer
            else "restart_from_saved_gap"
        )
        seed_label = state.metadata.get("seed_label")
        seed_metadata = deepcopy(state.metadata.get("seed_metadata", {}))
    else:
        if initial is None:
            raise ValueError("An explicit initial pairing state is required.")
        gap = problem.interaction.constrain(
            _gap_array(problem.interaction.validate_gap(initial), count)
        )
        memory, history, start = {}, [], 0
        mu = problem.model.chemical_potential
        previous_density, previous_energy = None, None
        previous_correlation_error = 0.0
        restart_kind = "initial_state"
        seed_label = getattr(initial, "label", None)
        seed_metadata = _decode(
            json.loads(canonical_json(getattr(initial, "metadata", {})))
        )
    if start >= config.max_iterations:
        raise ValueError("The total iteration budget must exceed the saved iteration.")
    cached_evaluation = None
    for iteration in range(start + 1, config.max_iterations + 1):
        evaluation = (
            _density_evaluation(problem, gap, config, mu)
            if cached_evaluation is None
            else cached_evaluation
        )
        cached_evaluation = None
        mu = evaluation["chemical_potential"]
        target = _iteration_target(problem.interaction, evaluation["gap_update"], gap)
        residual = target - gap
        error = float(np.max(np.abs(residual)))
        scale = max(
            config.reference_scale,
            float(np.max(np.abs(gap))),
            float(np.max(np.abs(target))),
        )
        threshold = config.gap_atol + config.gap_rtol * scale
        density = evaluation["density"]
        density_error = (
            0.0
            if problem.target_density is None
            else abs(float(density.mean()) - problem.target_density)
        )
        density_change = (
            None
            if previous_density is None
            else float(np.max(np.abs(density - previous_density)))
        )
        energy_change = (
            None
            if previous_energy is None
            else abs(evaluation["energy"] - previous_energy) / len(density)
        )
        correlation_error = evaluation["correlation_error_bound"]
        # Conservative allowance for polynomial errors in two successive
        # iterates; exact-arithmetic bounds do not replace refinement tests.
        gap_error_bound = correlation_error * _gap_error_amplification(
            problem.interaction
        )
        change_error = correlation_error + previous_correlation_error
        converged = (
            error + gap_error_bound <= threshold
            and density_error + correlation_error <= config.density_tolerance
            and density_change is not None
            and density_change + change_error <= config.density_tolerance
            and energy_change + change_error <= config.energy_tolerance
        )
        mixing_details = {}
        if config.mixing_method == "anderson_backtracking_cooldown" and converged:
            # No pending update is needed once every stationarity test passes.
            next_gap, accelerated = gap.copy(), False
            memory["anderson_cooldown_remaining"] = memory.get(
                "anderson_cooldown_remaining", 0
            )
            mixing_details = {
                "anderson_trial_evaluations": 0,
                "anderson_candidate_residual": None,
                "anderson_candidate_error_bound": None,
                "anderson_step_fraction": None,
                "anderson_cooldown_remaining": memory["anderson_cooldown_remaining"],
                "anderson_cooldown_step": False,
                "anderson_history_reset": False,
            }
        elif config.mixing_method in (
            "anderson_backtracking", "anderson_backtracking_cooldown"
        ):
            mixer = (
                _backtracking_cooldown_mix
                if config.mixing_method == "anderson_backtracking_cooldown"
                else _backtracking_mix
            )
            next_gap, memory, accelerated, mixing_details, cached_evaluation = (
                mixer(
                    problem,
                    gap,
                    residual,
                    config,
                    memory,
                    lambda candidate: _density_evaluation(
                        problem, candidate, config, mu
                    ),
                    correlation_error,
                )
            )
        else:
            next_gap, memory, accelerated = _mix(gap, residual, config, memory)
            next_gap = problem.interaction.constrain(next_gap)
        row = {
            "iteration": iteration,
            "gap_residual": error,
            "gap_threshold": threshold,
            "scaled_gap_residual": error / scale,
            "density_error": density_error,
            "density_change": density_change,
            "energy_change_per_site": energy_change,
            "energy": evaluation["energy"],
            "grand_potential": evaluation["grand_potential"],
            "excluded_gap_equation_residual": evaluation[
                "excluded_gap_equation_residual"
            ],
            "chemical_potential": mu,
            "mean_density": float(density.mean()),
            "accelerated_step": accelerated,
            "eigenpair_residual": evaluation["eigenpair_residual"],
        }
        row["correlation_error_bound"] = correlation_error
        row.update(mixing_details)
        history.append(row)
        status = (
            (
                "constrained_stationary"
                if problem.interaction.constraint is not None
                else "stationary"
            )
            if converged
            else "iterating"
        )
        state = BdGState(
            gap,
            mu,
            density,
            evaluation["energy"],
            status,
            iteration,
            history,
            fingerprint(problem),
            config.identity(),
            dict(memory, next_gap=next_gap),
            dict(
                _diagnostics(problem, gap),
                **_backend_metadata(config),
                restart_kind=restart_kind,
                seed_label=seed_label,
                seed_metadata=seed_metadata,
                bond_currents=evaluation["bond_currents"],
                excluded_gap_equation_residual=evaluation[
                    "excluded_gap_equation_residual"
                ],
                current_convention="dOmega/d electron link phase; energy units, canonical bond orientation; multiply by charge/hbar for electrical current",
                total_iteration_budget=config.max_iterations,
            ),
        )
        state.metadata["run_config"] = asdict(config)
        state.metadata["code_identity"] = code_identity()
        state.metadata["correlation_diagnostics"] = evaluation[
            "correlation_diagnostics"
        ]
        _record_pairing_window(problem, state, warn=False)
        if checkpoint is not None:
            state.save(checkpoint, problem=problem, overwrite=True)
        if converged:
            return _record_pairing_window(problem, state, warn=True)
        gap = next_gap
        previous_density, previous_energy = density, evaluation["energy"]
        previous_correlation_error = correlation_error
    return _record_pairing_window(problem, state, warn=True)


def compare_branches(problem, states):
    """Rank stationary branches of one interaction, without a global-minimum claim."""
    states = tuple(states)
    if not states or any(
        not state.converged or state.problem_fingerprint != fingerprint(problem)
        for state in states
    ):
        raise ValueError(
            "Compare only stationary branches of the same microscopic problem."
        )
    if len({fingerprint(state.settings) for state in states}) != 1:
        raise ValueError("Competing branches must use the same numerical settings.")
    order = np.argsort([state.energy for state in states])
    return {
        "evidence": "lowest_energy_among_tested",
        "lowest_index": int(order[0]),
        "order": order.tolist(),
        "energies": [state.energy for state in states],
        "global_minimum_established": False,
    }
