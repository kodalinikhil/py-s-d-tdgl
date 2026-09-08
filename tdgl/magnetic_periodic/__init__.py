"""Standalone structured-grid magnetic-periodic TDGL backend."""

from .cell import MagneticPeriodicCell
from .operators import MagneticPeriodicOperators
from .solution import MagneticPeriodicFrame, MagneticPeriodicSolution
from .solver import (
    MagneticPeriodicCheckpointInterrupt,
    MagneticPeriodicSolver,
    d_plus_d_prime_free_energy_density,
    magnetic_periodic_free_energy_density,
    magnetic_periodic_virial_applied_field,
    s_plus_d_free_energy_density,
    s_plus_d_virial_applied_field,
    s_plus_s_free_energy_density,
    single_band_free_energy_density,
    solve_magnetic_periodic,
)
from .topology import (
    chirality,
    pseudospin,
    relative_phase,
    smooth_topological_charge_density,
    solid_angle_topological_charge,
    solid_angle_topological_charge_density,
    topological_charge,
)

__all__ = [
    "MagneticPeriodicCell",
    "MagneticPeriodicCheckpointInterrupt",
    "MagneticPeriodicFrame",
    "MagneticPeriodicOperators",
    "MagneticPeriodicSolution",
    "MagneticPeriodicSolver",
    "d_plus_d_prime_free_energy_density",
    "chirality",
    "magnetic_periodic_free_energy_density",
    "magnetic_periodic_virial_applied_field",
    "pseudospin",
    "relative_phase",
    "single_band_free_energy_density",
    "smooth_topological_charge_density",
    "solid_angle_topological_charge",
    "solid_angle_topological_charge_density",
    "s_plus_d_free_energy_density",
    "s_plus_d_virial_applied_field",
    "s_plus_s_free_energy_density",
    "solve_magnetic_periodic",
    "topological_charge",
]
