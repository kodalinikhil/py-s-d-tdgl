"""Twist quadrature reduced by the symmetry group of a converged gap.

If a gap is invariant under an operation ``g`` up to a global phase, the
Hamiltonians at ``theta`` and ``g(theta)`` are unitarily equivalent. A twist
set that is closed under the group therefore needs one eigensolve per orbit;
the remaining members follow by carrying the result with ``g``. A Bravais
vortex lattice of two vortices per cell is invariant under one half-cell
translation and under inversion about a core, which leaves a quarter of the
twists of an even uniform grid.

The reduction is exact only for a symmetric gap. ``require_symmetric`` refuses
a state whose residual exceeds the stated tolerance, so a symmetry broken by a
perturbation or a domain structure is never averaged away silently.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from tdgl.bdg.self_consistency import SelfConsistencyConfig, evaluate

from .symmetry import require_problem_invariant, symmetry_group


def _key(twist, digits=9):
    reduced = np.mod(np.asarray(twist, float), 2 * np.pi)
    reduced[np.isclose(reduced, 2 * np.pi, atol=10.0 ** (-digits))] = 0.0
    return tuple(np.round(reduced, digits) + 0.0)


@dataclass(frozen=True, eq=False)
class TwistOrbits:
    """Representatives of a twist set and the operations reaching every member."""

    group: list
    twists: np.ndarray
    weights: np.ndarray
    representatives: np.ndarray  # indices into ``twists``
    members: tuple  # per orbit: tuple of (twist index, group element index)

    @property
    def reduced_twists(self):
        return self.twists[self.representatives]

    @property
    def reduction_factor(self):
        return len(self.twists) / len(self.representatives)

    def assemble_sites(self, per_representative):
        """Full-set weighted site average from one array per representative.

        ``per_representative[k]`` is any gauge-invariant site array (density,
        LDOS map, conductance map; sites on the last axis) computed at
        ``reduced_twists[k]``.
        """
        total = None
        for values, orbit in zip(per_representative, self.members):
            values = np.asarray(values)
            for index, element in orbit:
                part = self.weights[index] * self.group[element].transform_sites(values)
                total = part if total is None else total + part
        return total


def twist_orbits(twists, weights, generators):
    """Partition a twist set into orbits of the group spanned by ``generators``.

    Requires an invariant problem, a set closed under the group, and equal
    weights on equivalent twists. To apply the orbits to a specific gap,
    also check its symmetry with ``require_symmetric``.
    """
    twists = np.asarray(twists, float)
    weights = (
        np.full(len(twists), 1.0 / len(twists))
        if weights is None
        else np.asarray(weights, float)
    )
    if twists.ndim != 2 or twists.shape[1] != 2 or weights.shape != (len(twists),):
        raise ValueError("Require twists of shape (samples, 2) and matching weights.")
    generators = list(generators)
    require_problem_invariant(generators)
    group = symmetry_group(generators)
    lookup = {}
    for index, twist in enumerate(twists):
        key = _key(twist)
        if key in lookup:
            raise ValueError("Duplicate twist in the quadrature.")
        lookup[key] = index
    assigned = np.zeros(len(twists), bool)
    representatives, members = [], []
    for index, twist in enumerate(twists):
        if assigned[index]:
            continue
        orbit = {}
        for position, element in enumerate(group):
            image = lookup.get(_key(element.twist(twist)))
            if image is None:
                raise ValueError(
                    "The twist set is not closed under the symmetry group; use an "
                    "even uniform grid, optionally shifted by half a spacing."
                )
            orbit.setdefault(image, position)
        if not np.allclose(
            weights[list(orbit)], weights[index], rtol=1e-12, atol=0
        ):
            raise ValueError("Equivalent twists carry different quadrature weights.")
        assigned[list(orbit)] = True
        representatives.append(index)
        members.append(tuple(sorted(orbit.items())))
    return TwistOrbits(group, twists, weights, np.asarray(representatives), tuple(members))


def require_symmetric(generators, gap, tolerance=1e-9):
    """Return each generator's symmetry record, or raise if one is broken.

    The problem itself (site potential, pairing basis) must be invariant too:
    ``require_problem_invariant`` raises otherwise.
    """
    generators = list(generators)
    require_problem_invariant(generators)
    records = []
    for generator in generators:
        record = generator.symmetry_residual(gap)
        if record["relative_residual"] > tolerance:
            raise ValueError(
                f"The gap is not invariant under {generator.name} "
                f"(relative residual {record['relative_residual']:.3e} > "
                f"{tolerance:.1e}); a reduced quadrature would average a broken "
                "symmetry away."
            )
        records.append(dict(record, operation=generator.name))
    return records


def reduced_evaluate(problem, gap, generators, *, config=None, tolerance=1e-9,
                     chemical_potential=None):
    """Gap-equation evaluation with one eigensolve per symmetry orbit.

    Reproduces ``tdgl.bdg.evaluate`` for a gap that is invariant under every
    generator. Bond currents are not carried over and are returned as ``None``.
    ``correlation_diagnostics`` lists the backend record of each
    representative eigensolve, so the result can stand in for ``evaluate``
    inside ``tdgl.bdg.solve``.
    """
    config = config or SelfConsistencyConfig()
    generators = list(generators)
    if any(operation.problem is not problem for operation in generators):
        raise ValueError("Symmetry generators must belong to the evaluated problem.")
    records = require_symmetric(generators, gap, tolerance)
    orbits = twist_orbits(config.twists, config.twist_weights, generators)
    interaction = problem.interaction
    phases = [
        np.exp(-1j * element.symmetry_residual(gap)["global_phase"])
        for element in orbits.group
    ]
    raw = np.zeros(len(interaction.bonds), complex)
    density = np.zeros(problem.n_sites)
    electronic = 0.0
    residual = 0.0
    error = 0.0
    result = None
    diagnostics = []
    for twist, orbit in zip(orbits.reduced_twists, orbits.members):
        single = replace(config, twists=(tuple(twist),), twist_weights=(1.0,))
        result = evaluate(problem, gap, config=single, chemical_potential=chemical_potential)
        diagnostics.extend(result.get("correlation_diagnostics") or [])
        update = result["unconstrained_gap_update"]
        for index, element in orbit:
            weight = orbits.weights[index]
            operation = orbits.group[element]
            raw += weight * phases[element] * operation.transform_gap(update)
            density += weight * operation.transform_sites(result["density"])
            electronic += weight * (
                result["grand_potential"] - result["condensation_cost"]
            )
            error += weight * result["correlation_error_bound"]
        residual = max(residual, result["eigenpair_residual"])
    cost = result["condensation_cost"]
    # Each per-twist channel update is already K F on the physical range.
    # The kernel guard ensures the orbit actions preserve that range.
    target = raw.copy() if interaction.has_channel_kernel else interaction.constrain(raw)
    omega = electronic + cost
    mu = result["chemical_potential"]
    return {
        "gap_update": target,
        "unconstrained_gap_update": raw,
        "density": density,
        "grand_potential": omega,
        "energy": float(
            omega
            if problem.target_density is None
            else omega + mu * problem.target_density * problem.n_sites
        ),
        "condensation_cost": cost,
        "chemical_potential": mu,
        "eigenpair_residual": residual,
        "bond_currents": None,
        "excluded_gap_equation_residual": float(
            np.linalg.norm(np.sqrt(interaction.metric) * (raw - target))
        ),
        "correlation_error_bound": error,
        "correlation_diagnostics": diagnostics,
        "twist_reduction": dict(
            eigensolves=len(orbits.representatives),
            full_set_eigensolves=len(orbits.twists),
            group_order=len(orbits.group),
            symmetry=records,
        ),
    }
