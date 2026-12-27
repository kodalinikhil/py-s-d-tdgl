"""Lattice microscopic BdG, independent of TDGL evolution and STM processing.

Square and coupled-sublattice kagome models share matrix solving, gap
iteration, persistence, and absolute site spectra. Energies use a declared
model unit; temperature means k_B T in that unit. Magnetic flux is in h/e.
"""

from .geometry import Bond, LatticeGeometry, square_lattice, kagome_lattice
from .models import SquareModel, KagomeModel
from .magnetic import MagneticField, gauge_transform, time_reversal
from .pairing import PairingInteraction, PairingProjection
from .problem import BdGProblem, PairingState, uniform_state, vortex_state
from .hamiltonian import hamiltonian, normal_matrix, pairing_matrix
from .solvers import DenseSolverConfig, diagonalize, dense_correlations
from .sparse import SparseCorrelationConfig, sparse_evaluate
from .spectra import SparseSpectralConfig, sparse_ldos
from .self_consistency import (
    SelfConsistencyConfig,
    evaluate,
    prescribed_state,
    solve,
    compare_branches,
)
from .results import (
    BdGState,
    LatticeSpectra,
    compute_spectra,
    compute_thermal_conductance,
    save_problem,
    load_problem,
)
from .capabilities import bdg_capabilities

__all__ = [
    "Bond",
    "LatticeGeometry",
    "square_lattice",
    "kagome_lattice",
    "SquareModel",
    "KagomeModel",
    "MagneticField",
    "gauge_transform",
    "time_reversal",
    "PairingInteraction",
    "PairingProjection",
    "BdGProblem",
    "PairingState",
    "uniform_state",
    "vortex_state",
    "hamiltonian",
    "normal_matrix",
    "pairing_matrix",
    "DenseSolverConfig",
    "diagonalize",
    "dense_correlations",
    "SelfConsistencyConfig",
    "evaluate",
    "prescribed_state",
    "solve",
    "compare_branches",
    "BdGState",
    "LatticeSpectra",
    "compute_spectra",
    "compute_thermal_conductance",
    "save_problem",
    "load_problem",
    "bdg_capabilities",
    "SparseCorrelationConfig",
    "sparse_evaluate",
    "SparseSpectralConfig",
    "sparse_ldos",
]

from .bulk import bulk_evaluate, twist_grid
from .kagome import (
    representation_table,
    representation_basis,
    representation_state,
    chiral_state,
    project_representations,
    REPRESENTATION_NAMES,
)
from .textures import periodic_vortex_state, domain_wall_state

__all__ += [
    "bulk_evaluate",
    "twist_grid",
    "representation_table",
    "representation_basis",
    "representation_state",
    "chiral_state",
    "project_representations",
    "REPRESENTATION_NAMES",
    "periodic_vortex_state",
    "domain_wall_state",
]
from .textures import coreless_candidate
from .diagnostics import site_channels, loop_winding

__all__ += ["coreless_candidate", "site_channels", "loop_winding"]

from .refinement import SpectralRefinementConfig, refine_spectra

__all__ += ["SpectralRefinementConfig", "refine_spectra"]
