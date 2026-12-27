"""Uniform orbital fields in an arbitrary primitive parallelogram.

``flux`` is total supercell flux in electron units h/e. One unit is two
superconducting flux quanta. Electron links use exp(-i integral A), with
A=2*pi*flux*u*dv in fractional supercell coordinates. A periodic u seam has
transition exp(2*pi*i*flux*image_u*v). Both directions periodic require
integer electron flux. No screening, Zeeman or magnetic self consistency.
"""

from __future__ import annotations
from dataclasses import dataclass
import numbers
import numpy as np
from .geometry import readonly


@dataclass(frozen=True, eq=False)
class MagneticField:
    flux: float = 0.0
    gauge_phase: np.ndarray | None = None
    bond_phases: np.ndarray | None = None

    def __post_init__(self):
        if (
            isinstance(self.flux, (bool, np.bool_))
            or not isinstance(self.flux, numbers.Real)
            or not np.isfinite(self.flux)
        ):
            raise ValueError("flux must be finite and real")
        object.__setattr__(self, "flux", float(self.flux))
        if self.gauge_phase is not None:
            if np.iscomplexobj(self.gauge_phase):
                raise ValueError("gauge_phase must be real")
            phase = readonly(self.gauge_phase, float)
            if phase.ndim != 1 or not np.isfinite(phase).all():
                raise ValueError("gauge_phase must be a finite real site vector")
            object.__setattr__(self, "gauge_phase", phase)
        if self.bond_phases is not None:
            if np.iscomplexobj(self.bond_phases):
                raise ValueError("bond_phases must be real.")
            phases = readonly(self.bond_phases, float)
            if phases.ndim != 1 or not np.isfinite(phases).all():
                raise ValueError("bond_phases must be a finite vector.")
            object.__setattr__(self, "bond_phases", phases)

    def validate(self, geometry):
        if self.bond_phases is not None and self.bond_phases.shape != (
            len(geometry.bonds),
        ):
            raise ValueError(
                "bond_phases must follow the complete geometry bond layout."
            )
        object.__setattr__(
            self,
            "_phase_lookup",
            (
                {}
                if self.bond_phases is None
                else dict(zip(geometry.bonds, self.bond_phases))
            ),
        )
        object.__setattr__(self, "_phase_geometry", geometry)
        if self.gauge_phase is not None and self.gauge_phase.shape != (
            geometry.n_sites,
        ):
            raise ValueError("gauge_phase does not match geometry")
        if self.flux and "periodic" in geometry.boundary:
            if geometry.boundary != ("periodic", "periodic"):
                raise ValueError(
                    "nonzero fields with mixed open/periodic boundaries are not supported"
                )
            if not np.isclose(self.flux, round(self.flux), rtol=0, atol=1e-10):
                raise ValueError(
                    "a magnetic torus requires integer electron flux (even superconducting flux quanta)"
                )

    def link(self, geometry, bond):
        """Electron hopping phase for a canonical oriented bond, before twist."""
        inverse = np.linalg.inv(geometry.supercell)
        u, v = geometry.positions[bond.i] @ inverse
        uj, vj = geometry.positions[bond.j] @ inverse
        p, q = bond.image
        integral = np.pi * self.flux * (u + uj + p) * (vj + q - v)
        seam = 2 * np.pi * self.flux * p * vj
        phase = -integral + seam
        if self.bond_phases is not None:
            if getattr(self, "_phase_geometry", None) is not geometry:
                self.validate(geometry)
            phase += self._phase_lookup.get(bond, 0.0)
        if self.gauge_phase is not None:
            phase += self.gauge_phase[bond.i] - self.gauge_phase[bond.j]
        return np.exp(1j * phase)

    def reversed(self):
        return MagneticField(
            -self.flux,
            None if self.gauge_phase is None else -self.gauge_phase,
            None if self.bond_phases is None else -self.bond_phases,
        )


def gauge_transform(problem, state, phases):
    """Transform links, full bond gaps and diagnostic/constraint bases together.

    Folded bond variables transform with the canonical endpoint phase sum.
    Thus relative channel phases and excluded-channel residuals are invariant.
    """
    from dataclasses import replace
    from .problem import PairingState

    if np.iscomplexobj(phases):
        raise ValueError("gauge phases must be real")
    phases = np.asarray(phases, dtype=float)
    if phases.shape != (problem.geometry.n_sites,) or not np.isfinite(phases).all():
        raise ValueError("phases must be a finite real value per site")
    factors = np.array(
        [np.exp(1j * (phases[b.i] + phases[b.j])) for b in problem.interaction.bonds]
    )
    old = problem.magnetic.gauge_phase
    field = MagneticField(
        problem.magnetic.flux,
        phases if old is None else phases + old,
        problem.magnetic.bond_phases,
    )
    interaction = replace(
        problem.interaction, basis_override=problem.interaction.basis * factors[:, None]
    )
    return replace(problem, magnetic=field, interaction=interaction), PairingState(
        state.gap * factors,
        getattr(state, "label", None),
        getattr(state, "metadata", {}),
    )


def time_reversal(problem, state):
    """Exact partner: reverse orbital inputs and conjugate the complete gap.

    A comparison of Bloch sectors must additionally reverse the twist.
    """
    from dataclasses import replace
    from .problem import PairingState

    interaction = replace(
        problem.interaction, basis_override=problem.interaction.basis.conjugate()
    )
    seed = (
        state
        if isinstance(state, PairingState)
        else PairingState(
            state.gap, getattr(state, "label", None), getattr(state, "metadata", {})
        )
    )
    return (
        replace(problem, magnetic=problem.magnetic.reversed(), interaction=interaction),
        seed.conjugate(),
    )
