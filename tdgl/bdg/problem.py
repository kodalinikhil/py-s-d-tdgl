"""Validated microscopic inputs and independently specified bond gap states."""

from __future__ import annotations
from dataclasses import dataclass, replace
from types import MappingProxyType
from collections.abc import Mapping
import numbers
import numpy as np
from .geometry import LatticeGeometry, readonly
from .magnetic import MagneticField
from .models import SquareModel, KagomeModel
from .pairing import PairingInteraction


def _immutable_metadata(value):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("metadata keys must be strings")
        return MappingProxyType(
            {key: _immutable_metadata(item) for key, item in value.items()}
        )
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufcUS" or (
            value.dtype.kind in "fc" and not np.isfinite(value).all()
        ):
            raise ValueError("metadata arrays must contain finite numbers or strings")
        return readonly(value)
    if isinstance(value, (tuple, list)):
        return tuple(_immutable_metadata(item) for item in value)
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, complex)) and np.isfinite(value):
        return value
    raise ValueError(
        "metadata must contain finite numbers, strings, arrays, lists or mappings"
    )


@dataclass(frozen=True, eq=False)
class PairingState:
    gap: np.ndarray
    label: str | None = None
    metadata: dict | None = None

    def __post_init__(self):
        gap = readonly(self.gap, complex)
        if gap.ndim != 1 or not np.isfinite(gap).all():
            raise ValueError("gap must be a finite complex bond vector")
        if self.label is not None and not isinstance(self.label, str):
            raise ValueError("label must be a string or None")
        object.__setattr__(self, "gap", gap)
        if self.metadata is not None and not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        object.__setattr__(
            self,
            "metadata",
            _immutable_metadata({} if self.metadata is None else self.metadata),
        )

    def conjugate(self):
        metadata = dict(self.metadata)
        metadata["time_reversal_conjugated"] = not metadata.get(
            "time_reversal_conjugated", False
        )
        if "bulk_coefficients" in metadata:
            metadata["bulk_coefficients"] = tuple(
                np.conjugate(metadata["bulk_coefficients"])
            )
        if metadata.get("pairing_alias") in ("p+ip", "p-ip"):
            metadata["pairing_alias"] = (
                "p-ip" if metadata["pairing_alias"] == "p+ip" else "p+ip"
            )
        if "vortex_windings" in metadata:
            metadata["vortex_windings"] = tuple(-w for w in metadata["vortex_windings"])
        return PairingState(self.gap.conjugate(), self.label, metadata)


@dataclass(frozen=True, eq=False)
class BdGProblem:
    geometry: LatticeGeometry
    model: SquareModel | KagomeModel
    interaction: PairingInteraction
    temperature: float = 0.02
    magnetic: MagneticField | None = None
    disorder: np.ndarray | None = None
    target_density: float | None = None
    metadata: dict | None = None
    pairing_cutoff: Mapping | None = None

    def __post_init__(self):
        if not isinstance(self.geometry, LatticeGeometry) or not isinstance(
            self.model, (SquareModel, KagomeModel)
        ):
            raise TypeError(
                "geometry and model must be supported microscopic input objects"
            )
        if self.model.kind != self.geometry.kind:
            raise ValueError("normal model and lattice kind do not match")
        if (
            not isinstance(self.interaction, PairingInteraction)
            or self.interaction.geometry is not self.geometry
        ):
            raise ValueError("interaction must reference this problem's geometry")
        if (
            isinstance(self.temperature, (bool, np.bool_))
            or not isinstance(self.temperature, numbers.Real)
            or not np.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError(
                "temperature (kBT in hopping energy units) must be finite and nonnegative"
            )
        object.__setattr__(self, "temperature", float(self.temperature))
        magnetic = MagneticField() if self.magnetic is None else self.magnetic
        if not isinstance(magnetic, MagneticField):
            raise TypeError("magnetic must be a MagneticField")
        magnetic.validate(self.geometry)
        object.__setattr__(self, "magnetic", magnetic)
        if self.interaction.has_channel_kernel:
            # Channel vectors parallel-transport both ends of each bond in
            # this field. Rebinding also covers replace() and gauge_transform.
            object.__setattr__(self, "interaction", self.interaction.in_field(magnetic))
        if self.pairing_cutoff is not None:
            if self.geometry.kind != "square":
                raise NotImplementedError("The pairing cutoff supports square lattices only.")
            cutoff = self.pairing_cutoff
            scales = {"energy", "width"}
            allowed = scales if self.target_density is None else scales | {"reference_mu"}
            if not isinstance(cutoff, Mapping) or not scales <= set(cutoff) <= allowed:
                raise ValueError(
                    "pairing_cutoff requires energy and width. Fixed-density problems "
                    "may also specify a reference_mu for the interaction window."
                )
            for key in scales:
                value = cutoff[key]
                if (
                    isinstance(value, (bool, np.bool_))
                    or not isinstance(value, numbers.Real)
                    or not np.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError("pairing_cutoff energy and width must be finite and positive.")
            window = {key: float(cutoff[key]) for key in ("energy", "width")}
            if self.target_density is not None:
                # Keep the physical interaction fixed when the number equation
                # varies its Lagrange multiplier. Persist this choice so spectra
                # reconstructed at the solved chemical potential use the same W.
                mu = cutoff.get("reference_mu", self.model.chemical_potential)
                if (
                    isinstance(mu, (bool, np.bool_))
                    or not isinstance(mu, numbers.Real)
                    or not np.isfinite(mu)
                ):
                    raise ValueError("pairing_cutoff reference_mu must be finite and real.")
                window["reference_mu"] = float(mu)
            object.__setattr__(self, "pairing_cutoff", MappingProxyType(window))
        disorder = (
            np.zeros(self.geometry.n_sites)
            if self.disorder is None
            else np.asarray(self.disorder)
        )
        if np.iscomplexobj(disorder) and np.any(disorder.imag != 0):
            raise ValueError("scalar disorder must be real")
        disorder = readonly(disorder.real, float)
        if (
            disorder.shape != (self.geometry.n_sites,)
            or not np.isfinite(disorder).all()
        ):
            raise ValueError("disorder must be a finite real site vector")
        object.__setattr__(self, "disorder", disorder)
        if self.target_density is not None:
            if (
                isinstance(self.target_density, (bool, np.bool_))
                or not isinstance(self.target_density, numbers.Real)
                or not np.isfinite(self.target_density)
                or not 0 < self.target_density < 2
            ):
                raise ValueError(
                    "target_density is spin-summed occupation per site and must lie strictly between 0 and 2"
                )
            object.__setattr__(self, "target_density", float(self.target_density))
        if self.metadata is not None and not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        object.__setattr__(
            self,
            "metadata",
            _immutable_metadata({} if self.metadata is None else self.metadata),
        )

    @property
    def n_sites(self):
        return self.geometry.n_sites

    @property
    def pairing_sector(self):
        return self.interaction.pairing_sector

    @property
    def chemical_potential(self):
        return self.model.chemical_potential

    @property
    def pairing_window_offset(self):
        """Offset h(mu) to the window's fixed normal-band energy reference."""
        if self.pairing_cutoff is None or self.target_density is None:
            return 0.0
        return self.model.chemical_potential - self.pairing_cutoff["reference_mu"]

    def save(self, path, *, overwrite=False):
        """Save independent versioned microscopic inputs without a gap state."""
        from .results import save_problem

        return save_problem(self, path, overwrite=overwrite)

    @classmethod
    def load(cls, path):
        """Load and validate an independent microscopic input artifact."""
        from .results import load_problem

        return load_problem(path)

    def with_chemical_potential(self, chemical_potential):
        return replace(
            self, model=replace(self.model, chemical_potential=chemical_potential)
        )


def uniform_state(
    problem,
    *,
    s=None,
    d1=None,
    d2=None,
    px=None,
    py=None,
    pairing=None,
    amplitude=None,
    label=None,
):
    """Seed the declared sector using explicit complex channel amplitudes.

    Singlet retains s,d1,d2. For triplet_dz use px,py, or a ``pairing`` alias
    (p+p, p-p, p+ip, p-ip, px, py) with an optional common ``amplitude``
    (default 1). Aliases describe orbital mixtures, not equilibrium phases.
    They cannot be mixed with explicit channel amplitudes. The p+ip convention
    is eta_y=i eta_x, so its normalized p chirality is positive.
    """
    interaction = problem.interaction
    provided = dict(s=s, d1=d1, d2=d2, px=px, py=py)
    unavailable = [
        name
        for name, value in provided.items()
        if value is not None and name not in interaction.channel_names
    ]
    if unavailable:
        raise ValueError(
            f"channels {unavailable} do not belong to sector {interaction.pairing_sector}"
        )
    if pairing is not None:
        if interaction.pairing_sector != "triplet_dz":
            raise ValueError("p-wave pairing aliases require triplet_dz")
        if px is not None or py is not None:
            raise ValueError("pairing aliases cannot be mixed with explicit px,py")
        aliases = {
            "p+p": (1, 1),
            "p-p": (1, -1),
            "p+ip": (1, 1j),
            "p-ip": (1, -1j),
            "px": (1, 0),
            "py": (0, 1),
        }
        if not isinstance(pairing, str) or pairing not in aliases:
            raise ValueError(f"pairing must be one of {tuple(aliases)}")
        amplitude = 1.0 if amplitude is None else amplitude
        if not np.isscalar(amplitude):
            raise ValueError("amplitude must be a finite scalar")
        coefficients = np.asarray(aliases[pairing], complex) * amplitude
    else:
        if amplitude is not None:
            raise ValueError("amplitude requires an explicit pairing alias")
        coefficients = np.array(
            [
                0.0 if provided[name] is None else provided[name]
                for name in interaction.channel_names
            ],
            dtype=complex,
        )
    if (
        coefficients.shape != (len(interaction.channel_names),)
        or not np.isfinite(coefficients).all()
    ):
        raise ValueError("channel amplitudes must be finite scalars")
    for index, value in enumerate(coefficients):
        if value and not np.any(interaction.basis[:, index]):
            raise ValueError(
                f"channel {interaction.channel_names[index]} is unavailable on the selected pairing bonds"
            )
    metadata = {
        "seed_kind": "uniform",
        "bulk_coefficients": tuple(coefficients),
        "pairing_sector": interaction.pairing_sector,
        "channel_names": interaction.channel_names,
    }
    if pairing is not None:
        metadata["pairing_alias"] = pairing
    return PairingState(interaction.basis @ coefficients, label, metadata)


def vortex_state(
    problem,
    vortices,
    *,
    core_size=1.0,
    s=None,
    d1=None,
    d2=None,
    px=None,
    py=None,
    pairing=None,
    amplitude=None,
    label=None,
):
    """Open-sample analytic seed with (x,y,integer winding) vortices.

    Each endpoint contributes the square root of its tanh envelope; the phase
    is evaluated at the physical bond midpoint to avoid branch-cut averaging.
    Periodic vortex textures need magnetic transition-aware input;
    this open-plane initializer rejects them instead of guessing seam phases.
    """
    if "periodic" in problem.geometry.boundary:
        raise ValueError("analytic vortex_state currently requires an open sample")
    if (
        isinstance(core_size, (bool, np.bool_))
        or not isinstance(core_size, numbers.Real)
        or not np.isfinite(core_size)
        or core_size <= 0
    ):
        raise ValueError("core_size must be finite and positive")
    if np.iscomplexobj(vortices):
        raise ValueError("vortex positions and windings must be real")
    vortices = np.asarray(vortices, dtype=float)
    if vortices.size == 0:
        vortices = vortices.reshape(0, 3)
    if (
        vortices.ndim != 2
        or vortices.shape[1] != 3
        or not np.isfinite(vortices).all()
        or np.any(vortices[:, 2] != np.round(vortices[:, 2]))
    ):
        raise ValueError("vortices must be finite (x,y,integer winding) rows")
    positions = problem.geometry.positions
    envelope = np.ones(len(positions))
    for x, y, winding in vortices:
        dx, dy = (positions - [x, y]).T
        envelope *= np.tanh(np.hypot(dx, dy) / core_size) ** abs(winding)
    state = uniform_state(
        problem,
        s=s,
        d1=d1,
        d2=d2,
        px=px,
        py=py,
        pairing=pairing,
        amplitude=amplitude,
        label=label,
    )
    texture = []
    for bond in problem.interaction.bonds:
        midpoint = (positions[bond.i] + positions[bond.j]) / 2
        phase = sum(
            w * np.arctan2(midpoint[1] - y, midpoint[0] - x) for x, y, w in vortices
        )
        texture.append(
            np.sqrt(envelope[bond.i] * envelope[bond.j]) * np.exp(1j * phase)
        )
    texture = np.asarray(texture)
    return PairingState(
        state.gap * texture,
        label,
        dict(
            state.metadata,
            seed_kind="vortex",
            vortex_positions=tuple(map(tuple, vortices[:, :2])),
            vortex_windings=tuple(int(w) for w in vortices[:, 2]),
            core_size=float(core_size),
        ),
    )
