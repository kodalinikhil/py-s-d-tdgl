"""Local gauge-covariant channel and contractible-loop diagnostics."""

import numbers

import numpy as np


def site_channels(problem, gap, *, amplitude_floor=1e-12):
    """Fit local angular channels after transport to each site's phase frame.

    Singlet returns the existing s,d1,d2 angular fit; triplet_dz returns px,py.
    At a reversed endpoint both the odd basis and transported triplet gap
    reverse sign. This includes image bonds whose two endpoints share a site
    index. Fits are diagnostics, never a truncation or topology certificate.
    The channel coefficient at site i transforms by exp(2i*chi_i); chirality,
    rank and fit residual are invariant under local electron gauge changes.
    """
    if (
        isinstance(amplitude_floor, (bool, np.bool_))
        or not isinstance(amplitude_floor, numbers.Real)
        or not np.isfinite(amplitude_floor)
        or amplitude_floor <= 0
    ):
        raise ValueError("amplitude_floor must be finite and positive")
    interaction = problem.interaction
    gap = interaction.validate_gap(gap)
    rows = [[] for _ in range(problem.n_sites)]
    values = [[] for _ in range(problem.n_sites)]
    parity = interaction.exchange_parity
    for b, value in zip(interaction.bonds, gap):
        if interaction.pairing_sector == "triplet_dz":
            basis = np.asarray(b.displacement) / np.linalg.norm(b.displacement)
        else:
            angle = np.arctan2(b.displacement[1], b.displacement[0])
            basis = np.asarray(
                [1, 0, 0] if b.onsite else [1, np.cos(2 * angle), np.sin(2 * angle)]
            )
        link = problem.magnetic.link(problem.geometry, b)
        rows[b.i].append(basis)
        values[b.i].append(value * link)
        if not b.onsite:
            rows[b.j].append(parity * basis)
            values[b.j].append(parity * value * link.conjugate())
    coefficients = np.zeros((problem.n_sites, len(interaction.channel_names)), complex)
    rank = np.zeros(problem.n_sites, int)
    residual = np.zeros(problem.n_sites)
    relative_residual = np.zeros(problem.n_sites)
    for index, (basis, local) in enumerate(zip(rows, values)):
        if not local:
            continue
        coefficients[index], _, rank[index], _ = np.linalg.lstsq(
            basis, local, rcond=None
        )
        residual[index] = np.linalg.norm(
            np.asarray(basis) @ coefficients[index] - local
        )
        relative_residual[index] = residual[index] / max(
            np.linalg.norm(local), np.finfo(float).tiny
        )
    orbital = coefficients if parity == -1 else coefficients[:, 1:]
    norm = np.sum(abs(orbital) ** 2, axis=1)
    chirality = np.divide(
        2 * np.imag(orbital[:, 0].conj() * orbital[:, 1]),
        norm,
        out=np.zeros_like(norm),
        where=norm > amplitude_floor**2,
    )
    result = dict(
        coefficients=coefficients,
        channel_names=interaction.channel_names,
        amplitude_floor=float(amplitude_floor),
        named_channels=dict(zip(interaction.channel_names, coefficients.T)),
        rank=rank,
        fit_residual=residual,
        relative_fit_residual=relative_residual,
        pair_norm=np.linalg.norm(coefficients, axis=1),
    )
    if parity == -1:
        px, py = coefficients.T
        result.update(
            normalized_p_chirality=chirality,
            chiral_components={
                "p_plus": (px - 1j * py) / np.sqrt(2),
                "p_minus": (px + 1j * py) / np.sqrt(2),
            },
            chiral_convention="p_plus=(eta_x-i eta_y)/sqrt(2); p_minus=(eta_x+i eta_y)/sqrt(2)",
        )
    else:
        result["normalized_d_chirality"] = chirality
    return result


def loop_winding(problem, field, loop, *, enclosed_flux, amplitude_floor=1e-10):
    """Charge-two winding around an explicitly ordered contractible bond loop.

    ``loop`` contains (geometry bond index, orientation +/-1). The caller
    supplies signed enclosed electron flux including any nonuniform link
    corrections. Phase increments must be resolved below pi on every edge.
    """
    field = np.asarray(field, complex)
    if field.shape != (problem.n_sites,) or not np.isfinite(field).all():
        raise ValueError("Supply one finite charge-two field value per site.")
    if (
        not loop
        or not np.isfinite(enclosed_flux)
        or not np.isfinite(amplitude_floor)
        or amplitude_floor <= 0
    ):
        raise ValueError("Require a nonempty loop, finite flux and positive floor.")
    first = previous = None
    image = np.zeros(2, int)
    increments = []
    for index, orientation in loop:
        if orientation not in (-1, 1) or not 0 <= index < len(problem.geometry.bonds):
            raise ValueError("Invalid directed bond.")
        b = problem.geometry.bonds[index]
        i, j = (b.i, b.j) if orientation == 1 else (b.j, b.i)
        if previous is not None and i != previous:
            raise ValueError("Loop edges must be ordered and connected.")
        first = i if first is None else first
        previous = j
        image += orientation * np.asarray(b.image)
        if min(abs(field[i]), abs(field[j])) <= amplitude_floor:
            raise ValueError("Loop intersects an unresolved zero.")
        link = problem.magnetic.link(problem.geometry, b) ** orientation
        increments.append(float(np.angle(field[j] * link**2 / field[i])))
    if previous != first or np.any(image):
        raise ValueError("Loop must close with zero net image displacement.")
    winding = (sum(increments) + 4 * np.pi * enclosed_flux) / (2 * np.pi)
    return {
        "winding": float(winding),
        "nearest_integer": int(round(winding)),
        "integer_residual": abs(winding - round(winding)),
        "largest_covariant_phase_step": max(abs(np.asarray(increments))),
        "sampling_certified": False,
    }
