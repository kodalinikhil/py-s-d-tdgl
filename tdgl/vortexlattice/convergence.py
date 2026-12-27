"""What a gap-equation residual does and does not say about distance.

The stationarity test bounds the residual ``r = F(gap) - gap`` of the unmixed
gap map ``F``. Near a fixed point ``gap*`` the error obeys
``r = -(1 - J)(gap - gap*)`` with ``J = dF/dgap``, so along an eigenmode with
eigenvalue ``lambda`` the distance to the solution is ``|r| / (1 - lambda)``.
A state that passes a residual bound ``tau`` can therefore sit as far as
``tau / (1 - lambda_max)`` from the fixed point, and two states that both pass
can differ by twice that. Comparing a polished endpoint against an earlier
iterate with the residual tolerance itself tests the earlier iterate's
convergence, not the stability of the solution.

For positive scalar attractions, ``J`` is self-adjoint in the weight
``metric / strength``. An eigenvalue above one is a descent direction.
With repulsion the stationary point can be a saddle by construction. Local
linear convergence of the unmixed iteration is determined by the largest
non-phase eigenvalue *modulus*. For signed couplings or a channel kernel,
Arnoldi measures this spectrum on the physical gap space without assuming
that the Jacobian is normal. Its eigenvalues alone cannot certify a distance
bound in the presence of nonorthogonal modes.
"""

from __future__ import annotations

import numpy as np
from tdgl.bdg.self_consistency import SelfConsistencyConfig, evaluate


def aligned_distance(first, second, metric=None):
    """Distance between two gaps after removing one global phase from ``second``."""
    first = np.asarray(first, complex)
    second = np.asarray(second, complex)
    if first.shape != second.shape or first.ndim != 1:
        raise ValueError("Compare two bond vectors of one layout.")
    weight = np.ones(len(first)) if metric is None else np.asarray(metric, float)
    overlap = np.vdot(first * weight, second)
    phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
    difference = second * np.conj(phase) - first
    return dict(
        max_abs=float(np.max(np.abs(difference))),
        rms=float(np.sqrt(np.mean(np.abs(difference) ** 2))),
        global_phase=float(np.angle(phase)),
    )


def _lanczos(apply, size, steps, start, *, checkpoint=None, resume=None, should_stop=None):
    """Lanczos with full reorthogonalisation; every vector can be checkpointed.

    ``checkpoint(basis, alpha, beta)`` is called after each step with the
    vectors so far, and ``resume`` accepts the same triple to continue without
    repeating an evaluation.
    """
    if resume is None:
        basis = [start / np.linalg.norm(start)]
        alpha, beta = [], []
    else:
        basis = [np.asarray(v, float) for v in resume[0]]
        alpha, beta = list(resume[1]), list(resume[2])
        if len(basis) != len(alpha) + 1 or len(beta) != len(alpha):
            raise ValueError("Inconsistent Lanczos checkpoint.")
    while len(alpha) < steps:
        if should_stop is not None and len(alpha) >= 2 and should_stop():
            break
        vector = basis[-1]
        image = apply(vector)
        alpha.append(float(vector @ image))
        image = image - alpha[-1] * vector
        if len(basis) > 1:
            image = image - beta[-1] * basis[-2]
        for _ in range(2):
            for previous in basis:
                image = image - (previous @ image) * previous
        norm = float(np.linalg.norm(image))
        beta.append(norm)
        if norm < 1e-12:
            basis.append(np.zeros_like(vector))
            if checkpoint is not None:
                checkpoint(basis, alpha, beta)
            break
        basis.append(image / norm)
        if checkpoint is not None:
            checkpoint(basis, alpha, beta)
    count = len(alpha)
    tridiagonal = np.diag(alpha) + np.diag(beta[: count - 1], 1) + np.diag(beta[: count - 1], -1)
    values, vectors = np.linalg.eigh(tridiagonal)
    ritz = np.column_stack(basis[:count]) @ vectors
    # |beta_m * last component| bounds each Ritz pair's residual.
    errors = np.abs(beta[count - 1] * vectors[-1])
    return values, ritz, errors


def _arnoldi(apply, size, steps, start, *, checkpoint=None, resume=None, should_stop=None):
    """Restartable real Arnoldi. Only the small Hessenberg problem is dense.

    Checkpoints hold the orthonormal basis, the square projected matrix, and
    its subdiagonals (including the last, which gives the Ritz residuals).
    """
    hessenberg = np.zeros((steps + 1, steps))
    if resume is None:
        basis = [start / np.linalg.norm(start)]
        subdiagonals = []
    else:
        basis = [np.asarray(v, float) for v in resume[0]]
        square = np.asarray(resume[1], float)
        subdiagonals = list(resume[2])
        previous = len(subdiagonals)
        if (square.shape != (previous, previous) or previous > steps
                or len(basis) != previous + 1 or any(v.shape != (size,) for v in basis)):
            raise ValueError("Inconsistent Arnoldi checkpoint.")
        hessenberg[:previous, :previous] = square
        if previous:
            hessenberg[previous, previous - 1] = subdiagonals[-1]

    for column in range(len(subdiagonals), steps):
        if subdiagonals and subdiagonals[-1] < 1e-12:
            break
        if should_stop is not None and column >= 2 and should_stop():
            break
        image = apply(basis[column])
        for _ in range(2):
            for row, vector in enumerate(basis):
                coefficient = vector @ image
                hessenberg[row, column] += coefficient
                image -= coefficient * vector
        norm = float(np.linalg.norm(image))
        hessenberg[column + 1, column] = norm
        subdiagonals.append(norm)
        basis.append(image / norm if norm >= 1e-12 else np.zeros_like(image))
        if checkpoint is not None:
            checkpoint(basis, hessenberg[:column + 1, :column + 1].copy(), subdiagonals)

    count = len(subdiagonals)
    values, vectors = np.linalg.eig(hessenberg[:count, :count])
    return (
        values,
        np.column_stack(basis[:count]) @ vectors,
        np.abs(subdiagonals[-1] * vectors[-1]),
    )


def contraction_spectrum(
    problem,
    gap,
    *,
    config=None,
    count=4,
    step=1e-3,
    tolerance=1e-6,
    max_steps=80,
    sector=None,
    evaluator=None,
    checkpoint=None,
    resume=None,
    reduce_twists=False,
    twist_evaluator=None,
    should_stop=None,
):
    """Largest eigenvalues of the linearised unmixed gap map at ``gap``.

    Uses central differences of ``tdgl.bdg.evaluate`` (two evaluations per
    Lanczos vector), so this is a small-cell or allocated diagnostic; it stops
    once the ``count`` largest Ritz values are resolved to ``tolerance`` or
    after ``max_steps`` vectors. ``gap`` should be converged well below
    ``step``. The exact unit eigenvalue of the global phase is identified by
    its overlap with ``i*gap`` and excluded from
    ``largest_nontrivial_eigenvalue``.

    ``sector`` optionally restricts the search to perturbations of definite
    character under symmetries of ``gap``: a sequence of
    ``(MagneticSymmetry, +1 or -1)`` pairs. ``evaluator(gap) -> gap_update``
    replaces the default evaluation, for example with a GPU configuration.
    ``checkpoint``/``resume`` pass through to the restartable Lanczos loop.

    ``reduce_twists`` evaluates one twist per orbit of the group generated by
    the sector's symmetries. A perturbation of character ``chi`` under ``g``
    has a response at ``g(theta)`` equal to ``chi`` times the carried response
    at ``theta``, so the full-grid derivative follows from the representatives
    alone. It requires a sector and a twist set closed under the group.
    ``twist_evaluator(gap, twist) -> gap_update`` replaces the default
    single-twist evaluation. ``should_stop()`` is polled before each new
    Lanczos vector; when it returns true the spectrum of the vectors so far is
    returned with ``interrupted`` set, and the checkpoint allows continuation.

    Signed interactions and channel kernels use Arnoldi. Their real and
    imaginary Ritz components are reported separately, sorted by modulus.
    For a complex Ritz vector the two stacked bond blocks describe the
    complexification of the real/imaginary gap components. Their real and
    imaginary parts span a real invariant plane.
    """
    config = config or SelfConsistencyConfig()
    interaction = problem.interaction
    arnoldi = interaction.has_channel_kernel or interaction.has_repulsion
    if interaction.constraint is not None and not arnoldi:
        raise ValueError("Requires an unconstrained interaction.")
    if count <= 0 or max_steps <= 0 or step <= 0 or tolerance <= 0:
        raise ValueError("count, max_steps, step and tolerance must be positive.")
    gap = interaction.validate_gap(gap).copy()
    size = len(gap)
    if interaction.has_channel_kernel:
        # K can be singular and nonlocal. Work directly on its range, using
        # the bond-counting norm, without forming a matrix inverse or root.
        root = np.sqrt(interaction.metric)
    elif arnoldi:
        root = np.sqrt(interaction.metric / np.abs(interaction.strengths))
    else:
        root = np.sqrt(interaction.metric / interaction.strengths)
    if evaluator is None:
        def evaluator(value):
            return evaluate(problem, value, config=config)["gap_update"]

    projectors = []
    if sector:
        from .symmetry import require_problem_invariant

        if any(symmetry.problem is not problem for symmetry, _ in sector):
            raise ValueError("Symmetry generators must belong to the evaluated problem.")
        require_problem_invariant([symmetry for symmetry, _ in sector])
    for symmetry, character in sector or ():
        if character not in (1, -1):
            raise ValueError("Sector characters must be +1 or -1.")
        record = symmetry.symmetry_residual(gap)
        if record["relative_residual"] > 1e-7:
            raise ValueError(f"The gap is not invariant under {symmetry.name}.")
        projectors.append((symmetry, character, np.exp(-1j * record["global_phase"])))

    def project(direction):
        if arnoldi and (interaction.constraint is not None or interaction.has_channel_kernel):
            direction = interaction.constrain(direction)
        for symmetry, character, phase in projectors:
            direction = 0.5 * (
                direction + character * phase * symmetry.transform_gap(direction)
            )
        return direction

    def pack(direction):
        scaled = root * direction
        return np.r_[scaled.real, scaled.imag]

    def unpack(vector):
        return (vector[:size] + 1j * vector[size:]) / root

    calls = [0]
    start_direction = project(unpack(np.random.default_rng(0).normal(size=2 * size)))
    if arnoldi and np.linalg.norm(start_direction) <= 1e-12:
        raise ValueError("The requested sector has no physical gap directions.")
    orbits = None
    if reduce_twists:
        if not projectors:
            raise ValueError("reduce_twists requires a symmetry sector.")
        from .quadrature import twist_orbits

        orbits = twist_orbits(
            config.twists, config.twist_weights, [item[0] for item in projectors]
        )
        weight = root**2 if arnoldi else interaction.metric / interaction.strengths
        norm = float(np.sum(weight * np.abs(start_direction) ** 2))
        factors = []
        for element in orbits.group:
            record = element.symmetry_residual(gap)
            phase = np.exp(-1j * record["global_phase"])
            character = (
                np.real(
                    np.vdot(
                        start_direction * weight,
                        phase * element.transform_gap(start_direction),
                    )
                )
                / norm
            )
            if abs(abs(character) - 1) > 1e-6:
                raise ValueError(
                    "The sector does not fix a character for every group element; "
                    "give a character for each generator."
                )
            factors.append(np.sign(character) * phase)
        if twist_evaluator is None:
            from dataclasses import replace

            def twist_evaluator(value, twist):
                single = replace(
                    config, twists=(tuple(twist),), twist_weights=(1.0,)
                )
                return evaluate(problem, value, config=single)["gap_update"]

    def apply(vector):
        direction = project(unpack(np.asarray(vector, float)))
        scale = step / max(np.max(np.abs(direction)), np.finfo(float).tiny)
        calls[0] += 1
        if orbits is None:
            image = (
                evaluator(gap + scale * direction) - evaluator(gap - scale * direction)
            ) / (2 * scale)
            return pack(project(image))
        image = np.zeros(size, complex)
        for twist, orbit in zip(orbits.reduced_twists, orbits.members):
            response = (
                twist_evaluator(gap + scale * direction, twist)
                - twist_evaluator(gap - scale * direction, twist)
            ) / (2 * scale)
            for index, element in orbit:
                image += (
                    orbits.weights[index]
                    * factors[element]
                    * orbits.group[element].transform_gap(response)
                )
        return pack(project(image))

    start = pack(start_direction)
    values = ritz = errors = None
    state = resume
    steps = max(count + 2, 8) if resume is None else len(resume[1])
    while True:
        steps = min(steps, max_steps, 2 * size)
        saved = {}

        def keep(basis, alpha, beta):
            saved["state"] = (list(basis), list(alpha), list(beta))
            if checkpoint is not None:
                checkpoint(basis, alpha, beta)

        solve_krylov = _arnoldi if arnoldi else _lanczos
        values, ritz, errors = solve_krylov(
            apply,
            2 * size,
            steps,
            start,
            checkpoint=keep,
            resume=state,
            should_stop=should_stop,
        )
        state = saved.get("state", state)
        sort_key = np.abs(values) if arnoldi else values
        order = np.argsort(sort_key)[::-1][:count]
        resolved = bool(len(order) == min(count, len(values)) and np.all(errors[order] <= tolerance))
        interrupted = len(values) < steps and not (state and state[2] and state[2][-1] < 1e-12)
        if resolved or steps >= min(max_steps, 2 * size) or len(values) < steps:
            break
        steps += max(4, count)
    values, vectors, errors = values[order], ritz[:, order], errors[order]
    phase_mode = pack(project(1j * gap))
    norm = np.linalg.norm(phase_mode)
    phase_index, overlap = None, 0.0
    # The global phase belongs to the fully symmetric sector. In any other
    # sector its projection is rounding or convergence error, not a mode.
    if norm > 1e-6 * np.linalg.norm(pack(1j * gap)):
        overlaps = np.abs(vectors.T.conj() @ (phase_mode / norm))
        if arnoldi:
            # Right eigenvectors of a nonnormal map can overlap strongly.
            # A global phase at stationarity must also have unit eigenvalue.
            overlaps = np.where(np.abs(values - 1) <= max(10 * tolerance, 10 * step**2), overlaps, 0.0)
        if overlaps.max() > 0.9:
            phase_index, overlap = int(np.argmax(overlaps)), float(overlaps.max())
    nontrivial = values if phase_index is None else np.delete(values, phase_index)
    modes = vectors / np.r_[root, root][:, None]
    twists_per_evaluation = len(config.twists) if orbits is None else len(orbits.representatives)
    diagnostics = dict(
        ritz_residual_bounds=errors.tolist(),
        global_phase_mode_index=phase_index,
        global_phase_overlap=overlap,
        evaluations=2 * calls[0],
        eigensolves=2 * calls[0] * twists_per_evaluation,
        twists_per_evaluation=twists_per_evaluation,
        interrupted=bool(interrupted and not resolved),
        finite_difference_step=float(step),
        sector=[(symmetry.name, character) for symmetry, character, _ in projectors],
    )
    if arnoldi:
        modes = modes / np.max(np.hypot(np.abs(modes[:size]), np.abs(modes[size:])), axis=0)
        radius = float(np.max(np.abs(nontrivial))) if len(nontrivial) else None
        # Physical stability has the same criterion as the Lanczos path for
        # attractive and repulsive shells alike: an eigenvalue with real part
        # above one is a saddle direction of the (eliminated) grand potential.
        # A spectral radius above one with all real parts below one (e.g. an
        # eigenvalue below -1) only makes the *unmixed* iteration oscillate;
        # damped mixing can still converge, so it is reported separately.
        largest_real = float(np.max(np.real(nontrivial))) if len(nontrivial) else None
        classification = None
        if resolved and largest_real is not None and abs(largest_real - 1) > 10 * tolerance:
            classification = largest_real > 1
        oscillatory = None
        if resolved and radius is not None and abs(radius - 1) > 10 * tolerance:
            oscillatory = bool(radius > 1 and not classification)
        return dict(
            krylov_method="arnoldi",
            eigenvalues=values.real.tolist(),
            eigenvalues_imaginary=values.imag.tolist(),
            nontrivial_spectral_radius=radius,
            largest_nontrivial_real_part=largest_real,
            unstable=classification,
            unmixed_iteration_oscillatory=oscillatory,
            distance_per_unit_residual=None,
            modes=modes,
            arnoldi_vectors=len(state[1]) if state else 0,
            arnoldi_converged=resolved,
            **diagnostics,
        )
    largest = float(nontrivial[0]) if len(nontrivial) else float("nan")
    modes = modes / np.max(np.abs(modes[:size] + 1j * modes[size:]), axis=0)
    return dict(
        eigenvalues=values.tolist(),
        largest_nontrivial_eigenvalue=largest,
        unstable=bool(largest > 1 + 10 * tolerance),
        distance_per_unit_residual=(
            float(1 / (1 - largest)) if largest < 1 else float("inf")
        ),
        modes=modes,
        lanczos_vectors=len(state[1]) if state else 0,
        lanczos_converged=resolved,
        **diagnostics,
    )


def reference_outlier_report(to_reference, pairwise, *, tolerance, reference_residual=None):
    """Decide from recorded distances whether a return failure is the reference's.

    ``to_reference`` maps each polished endpoint to its phase-aligned distance
    from the historical reference; ``pairwise`` maps endpoint pairs to their
    mutual distances. If the endpoints agree within ``tolerance`` while all sit
    at one common distance from the reference, the reference is the point that
    is off the solution. With the reference's own residual this also gives the
    implied slowest contraction ``1 - lambda = residual / distance``.
    """
    distances = np.array([float(v) for v in to_reference.values()])
    spread = np.array([float(v) for v in pairwise.values()])
    if not len(distances) or not len(spread):
        raise ValueError("Supply reference distances and pairwise distances.")
    offset = float(np.mean(distances))
    scatter = float(np.max(spread))
    agree = bool(scatter <= tolerance)
    within = bool(np.all(distances <= tolerance))
    # A common offset far larger than the endpoint scatter, and a triangle
    # inequality that the scatter cannot close, isolates the reference.
    outlier = bool(
        agree and not within and np.min(distances) > 5 * scatter
        and np.ptp(distances) <= 2 * scatter
    )
    report = dict(
        endpoints_agree=agree,
        reference_within_tolerance=within,
        reference_is_the_outlier=outlier,
        largest_endpoint_spread=scatter,
        implied_reference_distance=offset,
        reference_offset_over_endpoint_spread=float(offset / scatter),
        reference_offset_over_tolerance=float(offset / tolerance),
        tolerance=float(tolerance),
    )
    if reference_residual is not None:
        report["reference_residual"] = float(reference_residual)
        report["implied_one_minus_lambda"] = float(reference_residual / offset)
    return report
