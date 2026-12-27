"""Vortex-lattice analysis for magnetic-periodic BdG cells.

This package sits beside ``tdgl.bdg`` and never changes it: the numerical-core
identity hashed by ``tdgl.bdg.results.code_identity`` is unaffected.
"""

from .symmetry import (
    HALF_CELL_TRANSLATIONS,
    MagneticSymmetry,
    compose,
    identity,
    magnetic_inversion,
    magnetic_translation,
    require_problem_invariant,
    symmetry_group,
)

__all__ = [
    "HALF_CELL_TRANSLATIONS",
    "MagneticSymmetry",
    "compose",
    "identity",
    "magnetic_inversion",
    "magnetic_translation",
    "require_problem_invariant",
    "symmetry_group",
]
