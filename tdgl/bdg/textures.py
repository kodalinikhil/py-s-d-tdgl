"""Magnetic-periodic and domain-wall initial states with explicit conventions."""

import numpy as np
from .problem import PairingState, uniform_state


def periodic_pair_field(
    problem, fractional_points, *, shift=(0.0, 0.0), coefficients=None
):
    """Charge-two theta-series on the fractional magnetic torus.

    D(u+1,v)=exp(4*pi*i*flux*v)D(u,v), D(u,v+1)=D(u,v).
    There are 2|flux| zeros counting multiplicity. Coefficients, when supplied,
    have that many complex entries. This is a seed, not an optimized vortex
    lattice; the fractional Gaussian need not minimize an oblique-cell energy.
    """
    if problem.geometry.boundary != ("periodic", "periodic"):
        raise ValueError("periodic_pair_field requires a fully periodic geometry.")
    points = np.asarray(fractional_points, float)
    shift = np.asarray(shift, float)
    if (
        points.shape[-1:] != (2,)
        or not np.isfinite(points).all()
        or shift.shape != (2,)
        or not np.isfinite(shift).all()
    ):
        raise ValueError(
            "Finite fractional positions and a two-component shift are required."
        )
    flux = problem.magnetic.flux
    count = int(round(2 * abs(flux)))
    if not count:
        return np.ones(points.shape[:-1], complex)
    coefficients = (
        np.ones(count, complex)
        if coefficients is None
        else np.asarray(coefficients, complex)
    )
    if (
        coefficients.shape != (count,)
        or not np.isfinite(coefficients).all()
        or not np.any(abs(coefficients) > 0)
    ):
        raise ValueError(
            "Supply a nonzero finite coefficient vector of length 2|flux|."
        )
    # Reduce before summation, then apply the exact transition for any image.
    u, v = points[..., 0], points[..., 1]
    images = np.floor(u).astype(int)
    uu = u - images - shift[0]
    vv = v - shift[1]
    result = np.zeros_like(u, dtype=complex)
    bound = int(np.ceil(8 * np.sqrt(count))) + count + int(abs(shift[0]) * count)
    for index in range(-bound, bound + 1):
        result += coefficients[index % count] * np.exp(
            -np.pi * count * (uu - index / count) ** 2 + 2j * np.pi * index * vv
        )
    result *= np.exp(2j * np.pi * count * (shift[1] * (u - images) + images * v))
    return result if flux > 0 else result.conj()


def dress_site_texture(problem, seed, site_texture, *, metadata=None):
    """Covariant arithmetic endpoint interpolation, including magnetic seams.

    The envelope is even under endpoint reversal, so the seed retains its
    declared spatial parity (including the minus sign of triplet p bonds).
    """
    values = np.asarray(site_texture, complex)
    if values.shape != (problem.n_sites,) or not np.isfinite(values).all():
        raise ValueError("Texture must be finite with one value per site.")
    seed_gap = problem.interaction.validate_gap(seed)
    factors = []
    for bond in problem.interaction.bonds:
        link = problem.magnetic.link(problem.geometry, bond)
        # Remove endpoint gauge from the already transformed seed basis: the
        # site texture is supplied in the base Landau gauge, then transported.
        phases = problem.magnetic.gauge_phase
        if phases is not None:
            link *= np.exp(-1j * (phases[bond.i] - phases[bond.j]))
        factors.append(
            values[bond.i]
            if bond.onsite
            else (values[bond.i] * link.conjugate() + values[bond.j] * link) / 2
        )
    return PairingState(
        seed_gap * np.asarray(factors),
        seed.label,
        dict(seed.metadata, **(metadata or {})),
    )


def periodic_vortex_state(
    problem,
    *,
    seed=None,
    s=None,
    d1=None,
    d2=None,
    px=None,
    py=None,
    pairing=None,
    amplitude=None,
    shift=(0.0, 0.0),
    coefficients=None
):
    if seed is not None and any(
        value is not None for value in (s, d1, d2, px, py, pairing, amplitude)
    ):
        raise ValueError("supply either a seed or uniform channel parameters")
    seed = (
        uniform_state(
            problem,
            s=s,
            d1=d1,
            d2=d2,
            px=px,
            py=py,
            pairing=pairing,
            amplitude=amplitude,
        )
        if seed is None
        else seed
    )
    fractional = problem.geometry.positions @ np.linalg.inv(problem.geometry.supercell)
    texture = periodic_pair_field(
        problem, fractional, shift=shift, coefficients=coefficients
    )
    # One global reference; never independently normalize bonds/components.
    axis = np.arange(64) / 64
    uu, vv = np.meshgrid(axis, axis)
    scale = np.max(
        abs(
            periodic_pair_field(
                problem,
                np.stack((uu, vv), axis=-1),
                shift=shift,
                coefficients=coefficients,
            )
        )
    )
    return dress_site_texture(
        problem,
        seed,
        texture / scale,
        metadata={
            "seed_kind": "magnetic_periodic_theta",
            "net_pair_winding": int(round(2 * problem.magnetic.flux)),
            "fractional_shift": tuple(shift),
            "theta_coefficients": (
                None if coefficients is None else np.asarray(coefficients)
            ),
            "amplitude_normalization": "one global 64x64 fractional reference maximum",
        },
    )


def domain_wall_state(
    problem, outside, inside, *, center, radius, width, periodic_vortices=False
):
    """Smooth closed domain wall between full bond states; no topology claim.

    Distinct component vortices can be supplied in the two seeds to construct
    coreless candidates. The returned metadata calls this a candidate until
    gauge-invariant circulation and domain diagnostics verify the relaxed state.
    """
    if not np.isfinite([radius, width]).all() or radius <= 0 or width <= 0:
        raise ValueError("radius and width must be positive.")
    center = np.asarray(center, float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("center must be a finite Cartesian 2-vector.")
    a = problem.interaction.validate_gap(outside)
    b = problem.interaction.validate_gap(inside)
    midpoints = np.array(
        [
            problem.geometry.positions[e.i] + np.asarray(e.displacement) / 2
            for e in problem.interaction.bonds
        ]
    )
    difference = midpoints - center
    if problem.geometry.boundary == ("periodic", "periodic"):
        frac = difference @ np.linalg.inv(problem.geometry.supercell)
        # Check adjacent images in the physical oblique metric.
        candidates = np.stack(
            [
                (frac - [i, j]) @ problem.geometry.supercell
                for i in (-1, 0, 1)
                for j in (-1, 0, 1)
            ]
        )
        distance = np.sqrt(np.min(np.sum(candidates**2, axis=-1), axis=0))
    else:
        distance = np.linalg.norm(difference, axis=1)
    weight = (1 - np.tanh((distance - radius) / width)) / 2
    state = PairingState(
        (1 - weight) * a + weight * b,
        "domain_wall_candidate",
        {
            "seed_kind": "domain_wall_candidate",
            "pairing_sector": problem.pairing_sector,
            "channel_names": problem.interaction.channel_names,
            "center": center,
            "radius": radius,
            "width": width,
            "topology_verified": False,
        },
    )
    return periodic_vortex_state(problem, seed=state) if periodic_vortices else state


def coreless_candidate(
    problem,
    *,
    amplitudes=(0.1, 0.1, 0.1),
    domain=1,
    shifts=((0.0, 0.0), (0.17, 0.23), (0.31, 0.09))
):
    """Split the three E2g-copy vortex locations; relaxation must verify topology.

    Every component has the same allowed net flux and prescribed bulk domain.
    Displaced zeros can fill one another, but this alone is not a coreless or
    stable-state certificate.
    """
    if problem.pairing_sector != "singlet" or problem.geometry.kind != "kagome":
        raise ValueError(
            "coreless_candidate is validated only for kagome singlet E2g copies"
        )
    from .kagome import chiral_state

    if len(shifts) != 3 or len(amplitudes) != 3:
        raise ValueError("Supply three component amplitudes and shifts.")
    gap = np.zeros(len(problem.interaction.bonds), complex)
    for index in range(3):
        values = np.zeros(3)
        values[index] = amplitudes[index]
        seed = chiral_state(problem, amplitudes=values, domain=domain)
        gap += periodic_vortex_state(problem, seed=seed, shift=shifts[index]).gap
    return PairingState(
        gap,
        "split_component_candidate",
        {
            "seed_kind": "split_component_candidate",
            "domain": domain,
            "fractional_shifts": shifts,
            "topology_verified": False,
        },
    )
