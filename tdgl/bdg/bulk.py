"""Batched primitive-cell Brillouin-zone gap integration."""

import numpy as np
from scipy.special import expit


def twist_grid(nx, ny=None):
    ny = nx if ny is None else ny
    if any(
        isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1
        for n in (nx, ny)
    ):
        raise ValueError("Grid dimensions must be positive integers.")
    return tuple(
        (2 * np.pi * i / nx, 2 * np.pi * j / ny) for i in range(nx) for j in range(ny)
    )


def bulk_evaluate(problem, gap, twists, weights, *, memory_budget_bytes=256 * 1024**2):
    """Integrate one shared gap using bounded batches of 2x2 or 6x6 matrices.

    The basis, hole block, thermodynamic trace and bond derivatives are the
    same as the real-space backend. This requires a zero-flux primitive cell.
    """
    if (
        tuple(problem.geometry.shape) != (1, 1)
        or tuple(problem.geometry.boundary) != ("periodic", "periodic")
        or problem.magnetic.flux != 0
    ):
        raise ValueError("bulk_dense requires a zero-flux periodic primitive cell.")
    from .self_consistency import _twists

    twists, weights = _twists(twists, weights)
    twists, weights = np.asarray(twists), np.asarray(weights)
    gap = problem.interaction.validate_gap(gap)
    n = problem.geometry.n_sites
    bytes_per_twist = 12 * 16 * (2 * n) ** 2
    if problem.pairing_cutoff is not None:
        bytes_per_twist += 16 * 16 * n**2
    block = min(4096, int(memory_budget_bytes) // bytes_per_twist)
    if block < 1:
        raise MemoryError("Bulk batch memory budget cannot hold one matrix.")
    density = np.zeros(n)
    pairs = np.zeros(len(gap), complex)
    currents = np.zeros(len(problem.geometry.bonds))
    electronic = 0.0
    eigenpair_residual = 0.0
    for start in range(0, len(twists), block):
        angles, w = twists[start : start + block], weights[start : start + block]
        h = np.zeros((len(w), n, n), complex)
        h[:, np.arange(n), np.arange(n)] = (
            problem.disorder - problem.model.chemical_potential
        )
        hm = h.copy()
        links = []
        for b in problem.geometry.bonds:
            hopping = -problem.model.bond_hopping(b) * problem.magnetic.link(
                problem.geometry, b
            )
            phase = np.exp(1j * (angles @ b.image))
            hp, hn = hopping * phase, hopping * phase.conjugate()
            h[:, b.i, b.j] += hp
            h[:, b.j, b.i] += hp.conjugate()
            hm[:, b.i, b.j] += hn
            hm[:, b.j, b.i] += hn.conjugate()
            links.append((hp, hn))
        d = np.zeros_like(h)
        for value, b in zip(gap, problem.interaction.bonds):
            phase = np.exp(1j * (angles @ b.image))
            d[:, b.i, b.j] += value * phase
            if not b.onsite:
                d[:, b.j, b.i] += (
                    problem.interaction.exchange_parity * value * phase.conjugate()
                )
        if problem.pairing_cutoff is not None:
            from .cutoff import WindowedPairing

            window = WindowedPairing(
                h, hm, d, problem.pairing_cutoff,
                normal_energy_shift=problem.pairing_window_offset,
            )
            d = window.block
        matrix = np.concatenate(
            (
                np.concatenate((h, d), axis=2),
                np.concatenate(
                    (d.conjugate().transpose(0, 2, 1), -hm.conjugate()), axis=2
                ),
            ),
            axis=1,
        )
        energies, vectors = np.linalg.eigh(matrix)
        errors = np.linalg.norm(
            matrix @ vectors - vectors * energies[:, None, :], axis=(1, 2)
        ) / np.maximum(np.linalg.norm(matrix, axis=(1, 2)), 1.0)
        eigenpair_residual = max(eigenpair_residual, float(np.max(errors)))
        f = (
            expit(-energies / problem.temperature)
            if problem.temperature
            else (energies < 0) + 0.5 * (energies == 0)
        )
        occupation = (vectors * f[:, None, :]) @ vectors.conjugate().transpose(0, 2, 1)
        diag = occupation.diagonal(axis1=1, axis2=2).real
        density += w @ (diag[:, :n] + 1 - diag[:, n:])
        fermionic = (
            -problem.temperature
            * np.logaddexp(0, -energies / problem.temperature).sum(axis=1)
            if problem.temperature
            else np.minimum(energies, 0).sum(axis=1)
        )
        electronic += float(w @ (hm.trace(axis1=1, axis2=2).real + fermionic))
        pair_block = occupation[:, :n, n:]
        electron_block, hole_block = occupation[:, :n, :n], occupation[:, n:, n:]
        if problem.pairing_cutoff is not None:
            pair_block = window.apply(pair_block)
            electron_block, hole_block = window.current_blocks(occupation)
        for k, b in enumerate(problem.interaction.bonds):
            phase = np.exp(1j * (angles @ b.image))
            value = -phase.conjugate() * pair_block[:, b.i, b.j]
            if not b.onsite:
                value = (
                    value
                    - problem.interaction.exchange_parity
                    * phase
                    * pair_block[:, b.j, b.i]
                ) / 2
            pairs[k] += w @ value
        for k, (b, (hp, hn)) in enumerate(zip(problem.geometry.bonds, links)):
            value = -2 * np.imag(
                hp * electron_block[:, b.j, b.i]
                + hn.conjugate() * hole_block[:, b.j, b.i]
            )
            if b.i == b.j:
                value -= 2 * np.imag(hn)
            currents[k] += w @ value
    return dict(
        pair_expectations=pairs,
        density=density,
        bond_currents=currents,
        electronic_grand_potential=electronic,
        numerical_error=0.0,
        eigenpair_residual=eigenpair_residual,
        approximation=dict(
            method="bulk_dense",
            samples=len(twists),
            batch_size=block,
            matrix_dimension=2 * n,
        ),
    )
