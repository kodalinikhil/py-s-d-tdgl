"""Portable energy-resolved spectra and simulated conductance results."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import h5py
import numpy as np


def _axis(values, name, *, allow_empty=False):
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real.")
    values = np.array(values, dtype=float, copy=True)
    if values.ndim != 1 or (not allow_empty and not values.size):
        raise ValueError(f"{name} must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0):
        raise ValueError(f"{name} must be finite and strictly increasing.")
    return values


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Metadata value {type(value).__name__} is not JSON serializable.")


@dataclass
class SpectroscopyResult:
    """Scalar, angularly averaged LDOS on a rectangular real-space grid.

    Each ``band_ldos`` array has shape ``(energy, y, x)`` and is normalized
    to that band's normal-state DOS. Energies are in meV. Coordinate units
    should be supplied in ``metadata``. Outside the physical sample, all
    LDOS values are represented by NaN regardless of the incoming values.
    Tiny negative roundoff down to -1e-10 is set to zero; larger negative
    or nonfinite values inside the sample are rejected.
    """

    x: np.ndarray
    y: np.ndarray
    energies: np.ndarray
    band_ldos: Mapping[str, np.ndarray]
    mask: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.x = _axis(self.x, "x")
        self.y = _axis(self.y, "y")
        self.energies = _axis(self.energies, "energies")
        mask = np.asarray(self.mask)
        if mask.dtype.kind != "b" or mask.shape != (len(self.y), len(self.x)):
            raise ValueError("mask must be a boolean array with shape (ny, nx).")
        if not np.any(mask):
            raise ValueError("mask must include at least one sample point.")
        self.mask = mask.copy()
        if not self.band_ldos:
            raise ValueError("At least one LDOS band is required.")
        bands = {}
        shape = (len(self.energies), len(self.y), len(self.x))
        for name, values in self.band_ldos.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Band names must be nonempty strings.")
            if np.iscomplexobj(values):
                raise ValueError(f"LDOS for {name!r} must be real.")
            values = np.array(values, dtype=float, copy=True)
            if values.shape != shape:
                raise ValueError(f"LDOS for {name!r} must have shape {shape}.")
            interior = values[:, self.mask]
            if not np.all(np.isfinite(interior)):
                raise ValueError(f"LDOS for {name!r} is nonfinite inside the sample.")
            if np.any(interior < -1e-10):
                raise ValueError(f"LDOS for {name!r} is negative inside the sample.")
            values[:, self.mask] = np.maximum(interior, 0)
            values[:, ~self.mask] = np.nan
            bands[name] = values
        self.band_ldos = bands
        self.metadata = deepcopy(dict(self.metadata))
        conventions = {
            "energy_units": "meV",
            "ldos_normalization": "per_band_normal_state",
        }
        for key, value in conventions.items():
            if key in self.metadata and self.metadata[key] != value:
                raise ValueError(f"{key} must be {value!r}.")
            self.metadata[key] = value

    def save(self, path, *, overwrite=False):
        """Save a separate HDF5 artifact; refuse existing paths by default."""
        metadata = json.dumps(self.metadata, default=_json_default, allow_nan=False)
        path = Path(path)
        with h5py.File(path, "w" if overwrite else "x") as output:
            output.attrs["schema"] = "tdgl.spectroscopy.result"
            output.attrs["schema_version"] = 1
            output.attrs["metadata_json"] = metadata
            for name in ("x", "y", "energies", "mask"):
                output.create_dataset(name, data=getattr(self, name))
            bands = output.create_group("band_ldos")
            for index, (name, values) in enumerate(self.band_ldos.items()):
                dataset = bands.create_dataset(
                    str(index), data=values, compression="gzip", shuffle=True
                )
                dataset.attrs["band_name"] = name
        return path

    @classmethod
    def load(cls, path):
        """Load and validate an artifact written by :meth:`save`."""
        with h5py.File(path, "r") as source:
            if (
                source.attrs.get("schema") != "tdgl.spectroscopy.result"
                or source.attrs.get("schema_version") != 1
            ):
                raise ValueError("Not a supported TDGL spectroscopy result file.")
            bands = {}
            for dataset in source["band_ldos"].values():
                name = dataset.attrs["band_name"]
                if name in bands:
                    raise ValueError(f"Duplicate LDOS band {name!r} in result file.")
                bands[name] = dataset[...]
            return cls(
                x=source["x"][...],
                y=source["y"][...],
                energies=source["energies"][...],
                band_ldos=bands,
                mask=source["mask"][...],
                metadata=json.loads(source.attrs["metadata_json"]),
            )


@dataclass
class ConductanceResult:
    """Dimensionless conductance with axes ``(bias, y, x)``.

    Constant-height results are normalized to the weighted normal-state
    conductance. Optional setpoint normalization also gives unity for a
    constant normal LDOS. Neither convention represents an absolute current.
    """

    biases: np.ndarray
    conductance: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    x: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None

    def __post_init__(self):
        self.biases = _axis(self.biases, "biases")
        if np.iscomplexobj(self.conductance):
            raise ValueError("Conductance must be real.")
        values = np.array(self.conductance, dtype=float, copy=True)
        if (
            values.ndim != 3
            or values.shape[0] != len(self.biases)
            or not values.shape[1]
            or not values.shape[2]
        ):
            raise ValueError("Conductance must have shape (nbias, ny, nx).")
        if (self.x is None) != (self.y is None):
            raise ValueError("Supply both x and y coordinates, or neither.")
        if self.x is not None:
            self.x = _axis(self.x, "x")
            self.y = _axis(self.y, "y")
            if values.shape[1:] != (len(self.y), len(self.x)):
                raise ValueError("Conductance dimensions do not match x and y.")
        mask = (
            np.ones(values.shape[1:], dtype=bool)
            if self.mask is None
            else np.asarray(self.mask)
        )
        if mask.dtype.kind != "b" or mask.shape != values.shape[1:]:
            raise ValueError("mask must be a boolean array with shape (ny, nx).")
        if not np.any(mask):
            raise ValueError("mask must include at least one sample point.")
        interior = values[:, mask]
        if not np.all(np.isfinite(interior)):
            raise ValueError("Conductance is nonfinite inside the sample.")
        if np.any(interior < -1e-10):
            raise ValueError("Conductance is negative inside the sample.")
        values[:, mask] = np.maximum(interior, 0)
        values[:, ~mask] = np.nan
        self.conductance = values
        self.mask = mask.copy()
        self.metadata = deepcopy(dict(self.metadata))
        for name, expected in (
            ("bias_energy_units", "meV"),
            ("conductance_units", "relative_normal_state"),
        ):
            if name in self.metadata and self.metadata[name] != expected:
                raise ValueError(f"{name} must be {expected!r}.")
            self.metadata[name] = expected

    @property
    def biases_meV(self):
        return self.biases

    def save(self, path, *, overwrite=False):
        """Save conductance, spatial/bias axes, mask and probe provenance."""
        if self.x is None or self.y is None:
            raise ValueError(
                "Spatial x and y coordinates are required to save conductance."
            )
        metadata = json.dumps(self.metadata, default=_json_default, allow_nan=False)
        path = Path(path)
        with h5py.File(path, "w" if overwrite else "x") as output:
            output.attrs["schema"] = "tdgl.spectroscopy.conductance"
            output.attrs["schema_version"] = 1
            output.attrs["metadata_json"] = metadata
            for name in ("x", "y", "biases", "mask"):
                output.create_dataset(name, data=getattr(self, name))
            output.create_dataset(
                "conductance",
                data=self.conductance,
                compression="gzip",
                shuffle=True,
            )
        return path

    @classmethod
    def load(cls, path):
        """Load and validate an artifact written by :meth:`save`."""
        with h5py.File(path, "r") as source:
            if (
                source.attrs.get("schema") != "tdgl.spectroscopy.conductance"
                or source.attrs.get("schema_version") != 1
            ):
                raise ValueError("Not a supported TDGL conductance result file.")
            return cls(
                biases=source["biases"][...],
                conductance=source["conductance"][...],
                metadata=json.loads(source.attrs["metadata_json"]),
                x=source["x"][...],
                y=source["y"][...],
                mask=source["mask"][...],
            )
