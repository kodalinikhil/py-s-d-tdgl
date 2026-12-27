"""Exact space-group symmetries of a square magnetic-periodic BdG problem.

A uniform flux ``Phi`` (in h/e) through the supercell gives Cooper pairs
``2*Phi`` flux quanta, so the translations that keep the folded pair boundary
condition are those through ``1/(2*Phi)`` of a supercell vector: for the
production flux ``+-1`` the three half-cell translations ``(1/2, 0)``,
``(0, 1/2)`` and ``(1/2, 1/2)``. Lattice inversion ``r -> 2c - r`` about any
centre ``c`` on the quarter-cell grid is a symmetry of the same family.

Each operation ``g`` acts on electrons as ``c_i -> exp(-i*gamma_i) c_g(i)``
and maps the Bloch twist ``theta -> s*theta + delta`` (``s = -1`` for an
inversion). A folded bond gap is carried to a twist-independent folded gap of
the image state. When a converged gap is invariant under ``g`` up to one
global phase, the spectra at ``theta`` and ``g(theta)`` coincide and the site
weights are related by the site permutation, so a twist average needs only one
eigensolve per orbit.

Nothing here modifies ``tdgl.bdg``; the numerical-core identity is unchanged.
Every operator is verified against the assembled Hamiltonian in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

HALF_CELL_TRANSLATIONS = ((1, 0), (0, 1), (1, 1))


def _require_square_torus(problem):
    geometry = problem.geometry
    if (
        geometry.kind != "square"
        or tuple(geometry.boundary) != ("periodic", "periodic")
        or len(geometry.positions) != geometry.shape[0] * geometry.shape[1]
        or min(geometry.shape) < 3
    ):
        raise ValueError(
            "Requires a fully periodic one-site-per-cell square lattice of at least 3x3."
        )
    if (
        problem.magnetic.gauge_phase is not None
        or problem.magnetic.bond_phases is not None
    ):
        raise ValueError("Requires the base Landau gauge without link corrections.")
    flux = problem.magnetic.flux
    if flux != round(flux):
        raise ValueError("Requires an integer flux in h/e.")


@dataclass(frozen=True, eq=False)
class MagneticSymmetry:
    """One symmetry operation with everything needed to apply it.

    ``site_map[i]`` is the site that ``i`` is carried to. The electron phase is
    ``gamma_i(theta) = phase0_i + wraps_i . theta'`` with ``theta'`` the image
    twist ``twist_sign*theta + twist_shift``.
    """

    name: str
    site_map: np.ndarray
    wraps: np.ndarray
    phase0: np.ndarray
    twist_sign: int
    twist_shift: tuple
    problem: object
    _gap_sources: np.ndarray
    _gap_factors: np.ndarray

    def twist(self, twist):
        """Twist of the image Hamiltonian, reduced to [0, 2*pi)."""
        value = self.twist_sign * np.asarray(twist, float) + np.asarray(
            self.twist_shift
        )
        return tuple(np.mod(value, 2 * np.pi))

    def _phases(self, twist):
        image = self.twist_sign * np.asarray(twist, float) + np.asarray(
            self.twist_shift
        )
        return self.phase0 + self.wraps @ image

    def electron_operator(self, twist):
        """Unitary D with D h(theta) D^dagger = h(image twist)."""
        n = self.problem.n_sites
        return sp.csr_matrix(
            (np.exp(-1j * self._phases(twist)), (self.site_map, np.arange(n))),
            shape=(n, n),
        )

    def bdg_operator(self, twist):
        """Unitary U with U H(theta; gap) U^dagger = H(image twist; image gap)."""
        twist = np.asarray(twist, float)
        return sp.block_diag(
            (self.electron_operator(twist), self.electron_operator(-twist).conjugate()),
            format="csr",
        )

    def transform_gap(self, gap):
        """Folded bond gap of the image state, on the same bond layout."""
        gap = self.problem.interaction.validate_gap(gap)
        return self._gap_factors * gap[self._gap_sources]

    def transform_sites(self, values, axis=-1):
        """Carry a gauge-invariant site array (density, LDOS map) along."""
        values = np.asarray(values)
        result = np.empty_like(values)
        index = [slice(None)] * values.ndim
        index[axis] = self.site_map
        result[tuple(index)] = values
        return result

    def symmetry_residual(self, gap):
        """Relative distance of ``gap`` from invariance, global phase removed.

        Zero means the state has this operation as a symmetry. The metric is
        the bond-counting metric used throughout the engine.
        """
        interaction = self.problem.interaction
        gap = interaction.validate_gap(gap)
        moved = self.transform_gap(gap)
        weight = interaction.metric
        norm = float(np.sum(weight * np.abs(gap) ** 2))
        if norm == 0:
            raise ValueError("A zero gap has no symmetry class.")
        overlap = np.vdot(gap * weight, moved)
        phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
        return dict(
            relative_residual=float(
                np.sqrt(np.sum(weight * np.abs(moved - phase * gap) ** 2) / norm)
            ),
            max_component_residual=float(np.max(np.abs(moved - phase * gap))),
            global_phase=float(np.angle(phase)),
            normalized_overlap=float(abs(overlap) / norm),
        )

    def problem_residual(self):
        """How far the PROBLEM itself (not the gap) is from invariance under this operation.

        Scalar shell strengths commute with each bond permutation. For channel
        interactions the gauge phases of the bond action also enter the test
        U K U† = K. The conjugation and residual use only sparse matrices.
        """
        disorder = np.asarray(self.problem.disorder, float)
        scale = max(1.0, float(np.max(np.abs(disorder)))) if disorder.size else 1.0
        moved = disorder[self.site_map] if disorder.size else disorder
        residual = float(np.max(np.abs(moved - disorder)) / scale) if disorder.size else 0.0
        interaction = self.problem.interaction
        record = dict(
            disorder_residual=residual,
            basis_override=interaction.basis_override is not None,
        )
        if interaction.has_channel_kernel:
            kernel = interaction.kernel
            action = sp.csr_matrix(
                (self._gap_factors, (np.arange(kernel.shape[0]), self._gap_sources)),
                shape=kernel.shape,
            )
            moved = action @ kernel @ action.getH()
            record["kernel_residual"] = _kernel_residual(kernel, moved, interaction.bonds)
        if interaction.has_repulsion and interaction.constraint is not None:
            columns = [interaction.channel_names.index(name) for name in interaction.constraint]
            basis = interaction.basis[:, columns]
            moved = self._gap_factors[:, None] * basis[self._gap_sources]
            error = moved - basis @ np.linalg.lstsq(basis, moved, rcond=None)[0]
            record["constraint_residual"] = float(np.linalg.norm(error) / np.linalg.norm(moved))
        return record

    def key(self):
        """Hashable identity of the action on sites and twists."""
        shift = np.mod(np.asarray(self.twist_shift), 2 * np.pi)
        shift[np.isclose(shift, 2 * np.pi, atol=1e-9)] = 0.0
        return (
            self.site_map.tobytes(),
            int(self.twist_sign),
            tuple(np.round(shift, 9)),
        )


PROBLEM_TOLERANCE = 1e-12


def _kernel_residual(kernel, moved, bonds):
    """Largest relative defect on an ordered pair of shells, including zero blocks.

    An independent, strongly coupled shell cannot mask a weaker shell's
    symmetry defect. A newly populated block has relative defect one.
    """
    shells, ids = np.unique([bond.shell for bond in bonds], return_inverse=True)

    def block_maxima(matrix):
        entries = matrix.tocoo(copy=False)
        maxima = np.zeros((len(shells), len(shells)))
        np.maximum.at(maxima, (ids[entries.row], ids[entries.col]), np.abs(entries.data))
        return maxima

    scale = np.maximum(block_maxima(kernel), block_maxima(moved))
    error = block_maxima(moved - kernel)
    relative = np.divide(error, scale, out=np.zeros_like(error), where=scale > 0)
    return float(relative.max(initial=0.0))


def require_problem_invariant(operations, tolerance=PROBLEM_TOLERANCE):
    """Raise unless the problem (site potential and pairing basis) is invariant under
    every operation. A symmetric gap of a non-symmetric Hamiltonian must not be used for
    twist reduction or symmetry-sector labels. Returns one record per operation."""
    records = []
    for operation in operations:
        record = operation.problem_residual()
        if record["basis_override"]:
            raise ValueError(
                f"{operation.name}: interaction.basis_override is set; invariance of a "
                "bond-dependent pairing basis is not verified, so this operation cannot be "
                "used for twist reduction or sector labels."
            )
        if record["disorder_residual"] > tolerance:
            raise ValueError(
                f"The problem is not invariant under {operation.name}: the site potential "
                f"changes by {record['disorder_residual']:.3e} (relative) > {tolerance:.1e}. "
                "A reduced quadrature or sector label would assume a symmetry the "
                "Hamiltonian does not have."
            )
        if record.get("kernel_residual", 0.0) > tolerance:
            raise ValueError(
                f"The pairing kernel is not invariant under {operation.name} "
                f"(relative residual {record['kernel_residual']:.3e})."
            )
        if record.get("constraint_residual", 0.0) > tolerance:
            raise ValueError(f"The constrained gap space is not invariant under {operation.name}.")
        records.append(dict(record, operation=operation.name))
    return records


def _finish(problem, name, site_map, wraps, phase0, twist_sign, twist_shift):
    symmetry = MagneticSymmetry(
        name,
        np.asarray(site_map, int),
        np.asarray(wraps, int),
        np.asarray(phase0, float),
        int(twist_sign),
        tuple(float(x) for x in twist_shift),
        problem,
        np.zeros(0, int),
        np.zeros(0, complex),
    )
    sources, factors = _gap_map(symmetry)
    object.__setattr__(symmetry, "_gap_sources", sources)
    object.__setattr__(symmetry, "_gap_factors", factors)
    return symmetry


def _affine(problem, sign, moves):
    """Site map and crossed images of r -> sign*r + moves (in lattice cells)."""
    geometry = problem.geometry
    shape = np.asarray(geometry.shape)
    cells = sign * geometry.cells + np.asarray(moves)
    wraps = cells // shape
    cells = cells % shape
    lookup = {tuple(cell): index for index, cell in enumerate(geometry.cells)}
    return np.array([lookup[tuple(cell)] for cell in cells]), wraps


def identity(problem):
    _require_square_torus(problem)
    n = problem.n_sites
    return _finish(
        problem, "identity", np.arange(n), np.zeros((n, 2), int), np.zeros(n), 1, (0, 0)
    )


def magnetic_translation(problem, half_steps):
    """Translation by ``half_steps / (2*|flux|)`` supercell vectors.

    For flux +-1, ``(1, 0)`` is half a cell along x, ``(0, 1)`` half a cell
    along y and ``(1, 1)`` the diagonal half-cell translation.
    """
    _require_square_torus(problem)
    flux = problem.magnetic.flux
    if flux == 0:
        raise ValueError("Requires a nonzero flux.")
    steps = tuple(int(s) for s in half_steps)
    if len(steps) != 2 or steps != tuple(half_steps):
        raise ValueError("half_steps must be two integers.")
    geometry = problem.geometry
    shape = np.asarray(geometry.shape)
    period = 2 * int(abs(round(flux)))
    moves = shape * np.asarray(steps)
    if np.any(moves % period):
        raise ValueError(
            "The lattice is not commensurate with this pair-magnetic translation; "
            f"each dimension must be divisible by {period}."
        )
    moves //= period
    site_map, wraps = _affine(problem, 1, moves)
    fractional = geometry.positions @ np.linalg.inv(geometry.supercell)
    a = moves / shape
    phase0 = (
        -2 * np.pi * flux * a[0] * fractional[:, 1]
        + 2 * np.pi * flux * wraps[:, 0] * fractional[site_map, 1]
    )
    return _finish(
        problem,
        f"translation{steps}",
        site_map,
        wraps,
        phase0,
        1,
        2 * np.pi * flux * np.array([-a[1], a[0]]),
    )


def magnetic_inversion(problem, center_quarter_steps=(0, 0)):
    """Inversion ``r -> 2c - r`` about ``c = center_quarter_steps / (4*|flux|)``.

    The centre is given in units of a quarter of the supercell for flux +-1;
    a vortex of the default seed sits at ``(1, 2)`` and one of the square
    arrangement at ``(1, 1)``. The twist is reversed and shifted.
    """
    _require_square_torus(problem)
    flux = problem.magnetic.flux
    geometry = problem.geometry
    fractional = geometry.positions @ np.linalg.inv(geometry.supercell)
    site_map, wraps = _affine(problem, -1, (0, 0))
    inversion = _finish(
        problem,
        "inversion(0, 0)",
        site_map,
        wraps,
        2 * np.pi * flux * wraps[:, 0] * fractional[site_map, 1],
        -1,
        (0.0, 0.0),
    )
    steps = tuple(int(s) for s in center_quarter_steps)
    if len(steps) != 2 or steps != tuple(center_quarter_steps):
        raise ValueError("center_quarter_steps must be two integers.")
    if steps == (0, 0) or flux == 0:
        if steps != (0, 0):
            raise ValueError("A zero-flux inversion centre must be the origin here.")
        return inversion
    return compose(
        magnetic_translation(problem, steps), inversion, name=f"inversion{steps}"
    )


def compose(second, first, *, name=None):
    """The operation ``second`` after ``first``."""
    if second.problem is not first.problem:
        raise ValueError("Compose symmetries of one problem.")
    site_map = second.site_map[first.site_map]
    sign = second.twist_sign * first.twist_sign
    shift = second.twist_sign * np.asarray(first.twist_shift) + np.asarray(
        second.twist_shift
    )
    wraps = second.twist_sign * first.wraps + second.wraps[first.site_map]
    phase0 = (
        first.phase0
        + second.phase0[first.site_map]
        - second.twist_sign * (first.wraps @ np.asarray(second.twist_shift))
    )
    return _finish(
        first.problem,
        name or f"{second.name}*{first.name}",
        site_map,
        wraps,
        phase0,
        sign,
        shift,
    )


def _gap_map(symmetry):
    """Read the folded-gap action off the transformed pairing block.

    Every unit bond gap is conjugated by the BdG operator at zero twist. The
    result must be one bond of the same layout times one phase; anything else
    is a convention error and raises.
    """
    problem = symmetry.problem
    interaction = problem.interaction
    bonds = interaction.bonds
    zero = np.zeros(2)
    image_twist = np.asarray(symmetry.twist_shift)
    left = symmetry.electron_operator(zero)
    right = symmetry.electron_operator(zero).T.tocsr()
    index = {}
    for position, bond in enumerate(bonds):
        index[(bond.i, bond.j, tuple(bond.image))] = (position, 1.0)
        if not bond.onsite:
            index[(bond.j, bond.i, tuple(-np.asarray(bond.image)))] = (
                position,
                float(interaction.exchange_parity),
            )
    count = len(bonds)
    rows = np.array([bond.i for bond in bonds])
    columns = np.array([bond.j for bond in bonds])
    # The first-orientation entry of bond b is carried to (g(i), g(j)) with
    # the product of the two endpoint phases; no dense matrix is needed.
    left_phase = np.asarray(left[symmetry.site_map, np.arange(problem.n_sites)]).ravel()
    right_phase = np.asarray(
        right[np.arange(problem.n_sites), symmetry.site_map]
    ).ravel()
    sources = np.full(count, -1)
    factors = np.zeros(count, complex)
    for position, bond in enumerate(bonds):
        i, j = symmetry.site_map[bond.i], symmetry.site_map[bond.j]
        image = tuple(
            symmetry.twist_sign * np.asarray(bond.image)
            + symmetry.wraps[bond.j]
            - symmetry.wraps[bond.i]
        )
        if (i, j, image) not in index:
            raise ValueError("Image bond is absent from the interaction layout.")
        target, sign = index[(i, j, image)]
        if sources[target] != -1:
            raise ValueError("Two bonds were carried onto one bond.")
        value = left_phase[rows[position]] * right_phase[columns[position]]
        sources[target] = position
        factors[target] = sign * value * np.exp(-1j * image_twist @ np.asarray(image))
    if np.any(sources < 0):
        raise ValueError("The operation does not permute the pairing bonds.")
    return sources, factors


def symmetry_group(generators):
    """Closure of a few generators, as a list starting with the identity."""
    generators = list(generators)
    if not generators:
        raise ValueError("Supply at least one generator.")
    elements = [identity(generators[0].problem)]
    keys = {elements[0].key()}
    frontier = list(elements)
    while frontier:
        following = []
        for element in frontier:
            for generator in generators:
                candidate = compose(generator, element)
                if candidate.key() not in keys:
                    keys.add(candidate.key())
                    elements.append(candidate)
                    following.append(candidate)
        if len(elements) > 64:
            raise ValueError("Symmetry group closure exceeds 64 elements.")
        frontier = following
    return elements
