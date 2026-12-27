"""Complete nine-bond singlet representations of the kagome long shell.

Patterns follow Philipsen et al., arXiv:2602.17399v1 Fig. 3. Columns are
normalized to unit Euclidean norm over the nine undirected bonds of one cell;
this explicit convention must be reconciled before comparing printed C values.
Our A,B,C correspond to the figure's green, blue, orange sites respectively.
Directions are a1, a2, a2-a1 (0,60,120 degrees), with reversed bonds identical.
"""

import numpy as np
from .problem import PairingState

REPRESENTATION_NAMES = (
    "A1g_inside",
    "A1g_outside",
    "A2g",
    "E2g_1",
    "E2g_2",
    "E2g_prime_1",
    "E2g_prime_2",
    "E2g_double_prime_1",
    "E2g_double_prime_2",
)


def representation_table():
    # Rows: A0,A60,A120,B0,B60,B120,C0,C60,C120.
    patterns = np.array(
        [
            [0, 0, 1, 0, 1, 0, 1, 0, 0],
            [1, 1, 0, 1, 0, 1, 0, 1, 1],
            [1, -1, 0, -1, 0, 1, 0, 1, -1],
            [0, 0, -1, 0, -1, 0, 2, 0, 0],
            [0, 0, -1, 0, 1, 0, 0, 0, 0],
            [0, -1, 0, 0, 0, -1, 0, 1, 1],
            [2, 1, 0, -2, 0, -1, 0, -1, 1],
            [2, -1, 0, 2, 0, -1, 0, -1, -1],
            [0, 1, 0, 0, 0, -1, 0, 1, -1],
        ],
        dtype=float,
    ).T
    return patterns / np.linalg.norm(patterns, axis=0)


def bond_types(problem):
    if problem.geometry.kind != "kagome" or any(
        b.shell != "second" for b in problem.interaction.bonds
    ):
        raise ValueError(
            "The representation model requires only the full kagome same-sublattice long shell."
        )
    inverse = np.linalg.inv(problem.geometry.bravais)
    kinds = []
    for bond in problem.interaction.bonds:
        step = np.rint(np.asarray(bond.displacement) @ inverse).astype(int)
        if tuple(step) in ((1, 0), (-1, 0)):
            direction = 0
        elif tuple(step) in ((0, 1), (0, -1)):
            direction = 1
        elif tuple(step) in ((-1, 1), (1, -1)):
            direction = 2
        else:
            raise ValueError("Unexpected longer pairing displacement.")
        kinds.append(3 * int(problem.geometry.sublattices[bond.i]) + direction)
    return np.asarray(kinds, int)


def representation_basis(problem):
    basis = representation_table()[bond_types(problem)].astype(complex)
    phases = problem.magnetic.gauge_phase
    if phases is not None:
        basis *= np.array(
            [
                np.exp(1j * (phases[b.i] + phases[b.j]))
                for b in problem.interaction.bonds
            ]
        )[:, None]
    return basis


def representation_state(problem, coefficients, *, label=None):
    coefficients = np.asarray(coefficients, complex)
    if coefficients.shape != (9,) or not np.isfinite(coefficients).all():
        raise ValueError("Supply nine finite representation coefficients.")
    return PairingState(
        representation_basis(problem) @ coefficients,
        label,
        {
            "seed_kind": "kagome_nine_representations",
            "representation_names": REPRESENTATION_NAMES,
            "representation_coefficients": coefficients,
            "normalization": "unit_euclidean_per_9_undirected_bonds",
        },
    )


def chiral_state(problem, *, amplitudes=(0.1, 0.1, 0.1), domain=1):
    if domain not in (-1, 1) or len(amplitudes) != 3:
        raise ValueError("Require three amplitudes and domain +/-1.")
    coefficients = np.zeros(9, complex)
    for index, (amplitude, sign) in enumerate(zip(amplitudes, (1, -1, 1))):
        coefficients[3 + 2 * index] = amplitude
        coefficients[4 + 2 * index] = sign * 1j * domain * amplitude
    return representation_state(
        problem, coefficients, label=f"chiral_domain_{domain:+d}"
    )


def project_representations(problem, gap, *, bond_indices=None):
    gap = problem.interaction.validate_gap(gap)
    indices = np.arange(len(gap)) if bond_indices is None else np.asarray(bond_indices)
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or not len(indices)
        or np.any(indices < 0)
        or np.any(indices >= len(gap))
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Select unique, nonempty in-range bond indices.")
    basis = representation_basis(problem)[indices]
    root = np.sqrt(problem.interaction.metric[indices])
    coefficients, _, rank, _ = np.linalg.lstsq(
        root[:, None] * basis, root * gap[indices], rcond=None
    )
    residual = gap[indices] - basis @ coefficients
    return {
        "names": REPRESENTATION_NAMES,
        "coefficients": coefficients,
        "rank": int(rank),
        "relative_residual": float(
            np.linalg.norm(root * residual)
            / max(np.linalg.norm(root * gap[indices]), 1e-30)
        ),
        "chiralities": [
            float(np.imag(coefficients[k].conjugate() * coefficients[k + 1]))
            for k in (3, 5, 7)
        ],
        "normalization": "unit_euclidean_per_9_undirected_bonds",
    }
