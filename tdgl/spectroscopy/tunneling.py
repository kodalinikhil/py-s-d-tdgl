"""Explicit, incoherent observations of coupled-lattice site LDOS.

Projections default to absolute LDOS per spin in the source energy unit;
``spin="summed"`` explicitly includes both equivalent spin sectors.
Only :func:`project_to_tip_grid` converts energy to meV and divides by a
declared common reference DOS. Sublattices remain sites of one Hamiltonian;
they are never reinterpreted as independent electronic bands. These diagonal
LDOS kernels do not implement coherent orbital/Wannier tunneling.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np

from .result import SpectroscopyResult, _axis


@dataclass
class SiteProjection:
    """An absolute spectrum at each observation position.

    ``ldos`` has shape ``(energy, observation)``. ``site_groups`` records the
    source-site indices in each observation, including overlapping groups.
    The source ``LatticeSpectra`` is neither rescaled nor modified.
    """

    positions: np.ndarray
    energies: np.ndarray
    ldos: np.ndarray
    site_groups: Tuple[Tuple[int, ...], ...]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if np.iscomplexobj(self.positions) or np.iscomplexobj(self.ldos):
            raise ValueError("Positions and LDOS must be real.")
        self.positions = np.array(self.positions, dtype=float, copy=True)
        self.energies = _axis(self.energies, "energies")
        self.ldos = np.array(self.ldos, dtype=float, copy=True)
        if (
            self.positions.ndim != 2
            or self.positions.shape[1] != 2
            or not len(self.positions)
            or not np.all(np.isfinite(self.positions))
        ):
            raise ValueError("positions must be a finite, nonempty (n, 2) array.")
        if self.ldos.shape != (len(self.energies), len(self.positions)):
            raise ValueError("ldos must have shape (energy, observation).")
        if not np.all(np.isfinite(self.ldos)) or np.any(self.ldos < 0):
            raise ValueError("Absolute LDOS must be finite and nonnegative.")
        self.site_groups = tuple(tuple(group) for group in self.site_groups)
        if len(self.site_groups) != len(self.positions) or any(
            not group for group in self.site_groups
        ):
            raise ValueError("site_groups must identify every observation.")
        self.metadata = deepcopy(dict(self.metadata))


def _selection(spectra, sublattice):
    count = len(spectra.positions)
    if sublattice is None:
        return np.arange(count)
    indices = np.flatnonzero(np.asarray(spectra.sublattices) == sublattice)
    if not len(indices):
        raise ValueError(f"No sites belong to sublattice {sublattice!r}.")
    return indices


def _spin_metadata(spectra, spin):
    if spin not in ("per_spin", "summed"):
        raise ValueError("spin must be 'per_spin' or 'summed'.")
    return {
        "spin": spin,
        "spin_factor": 1 if spin == "per_spin" else 2,
        "pairing_sector": spectra.metadata.get("pairing_sector", "singlet"),
        "spin_normalization": "per_spin" if spin == "per_spin" else "spin_summed",
    }


def project_sites(spectra, *, sublattice=None, spin="per_spin"):
    """Observe each physical site, optionally selecting one sublattice."""
    indices = _selection(spectra, sublattice)
    spin_metadata = _spin_metadata(spectra, spin)
    return SiteProjection(
        positions=np.asarray(spectra.positions)[indices],
        energies=spectra.energies,
        ldos=spin_metadata["spin_factor"] * np.asarray(spectra.ldos)[:, indices],
        site_groups=tuple((int(index),) for index in indices),
        metadata={
            **spin_metadata,
            "observation": "physical_site",
            "sublattice": sublattice,
            "source_metadata": deepcopy(spectra.metadata),
            "ldos_normalization": "absolute_per_site_"
            + spin_metadata["spin_normalization"]
            + "_per_source_energy",
        },
    )


def project_groups(
    spectra,
    groups,
    *,
    reduction="mean",
    positions=None,
    label="group",
    spin="per_spin",
):
    """Sum or average explicitly listed site groups, e.g. paper-specific hexagons.

    Group membership is supplied by the caller; no universal definition of a
    kagome hexagon is assumed. Groups may overlap, but a site cannot occur
    twice within one group. Default positions are arithmetic site centroids.
    """
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'.")
    spin_metadata = _spin_metadata(spectra, spin)
    count = len(spectra.positions)
    checked = []
    for group in groups:
        group = np.asarray(group)
        if (
            group.ndim != 1
            or not group.size
            or group.dtype.kind not in "iu"
            or np.any(group < 0)
            or np.any(group >= count)
            or len(np.unique(group)) != len(group)
        ):
            raise ValueError(
                "Each group must contain distinct valid integer site indices."
            )
        checked.append(group)
    if not checked:
        raise ValueError("At least one observation group is required.")
    source_positions = np.asarray(spectra.positions)
    if positions is None:
        positions = np.array(
            [source_positions[group].mean(axis=0) for group in checked]
        )
    reducer = np.mean if reduction == "mean" else np.sum
    return SiteProjection(
        positions=positions,
        energies=spectra.energies,
        ldos=spin_metadata["spin_factor"]
        * np.stack(
            [reducer(np.asarray(spectra.ldos)[:, group], axis=1) for group in checked],
            axis=1,
        ),
        site_groups=tuple(tuple(int(i) for i in group) for group in checked),
        metadata={
            **spin_metadata,
            "observation": label,
            "reduction": reduction,
            "site_counts": [len(group) for group in checked],
            "source_metadata": deepcopy(spectra.metadata),
            "ldos_normalization": f"absolute_{reduction}_"
            + spin_metadata["spin_normalization"]
            + "_per_source_energy",
        },
    )


def project_cells(spectra, *, reduction="mean", sublattice=None, spin="per_spin"):
    """Observe cell sums/means, with optional sublattice selection.

    The output cell order is lexicographic in the saved integer cell IDs.
    Sum preserves total site spectral weight; mean preserves a uniform site
    spectrum. Neither operation is a coherent tunneling matrix element.
    """
    indices = _selection(spectra, sublattice)
    cells = np.asarray(spectra.cells)[indices]
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    result = project_groups(
        spectra,
        [indices[inverse == i] for i in range(len(unique))],
        reduction=reduction,
        label="unit_cell",
        spin=spin,
    )
    result.metadata.update({"cell_ids": unique.tolist(), "sublattice": sublattice})
    return result


def project_to_tip_grid(
    spectra,
    x,
    y,
    *,
    energy_scale_meV,
    reference_dos_per_meV,
    kernel="nearest",
    width=None,
    mask=None,
):
    """Convert lattice/site observations to a rectangular probe input.

    ``energy_scale_meV`` is meV per source energy unit. LDOS is divided by
    that scale to preserve its energy integral, then by the *one positive
    scalar* ``reference_dos_per_meV``. Use the same reference for every
    member of a comparison. A cell sum needs a cell-sum reference DOS.

    Coordinates, and Gaussian ``width``, use the source physical length
    unit. ``nearest`` extends the closest observation; ``gaussian`` is a
    normalized positive average over all observations, with standard
    deviation ``width``. Both kernels preserve a uniform observation but
    are not a spatial-integral-conserving remeshing. ``mask`` declares the
    tip's physical observation region, including any extrapolation limit.

    One legacy ``band_ldos['lattice']`` container holds the coupled-system
    observation solely for compatibility with :func:`simulate_stm`.
    """
    if not isinstance(spectra, SiteProjection):
        spectra = project_sites(spectra)
    if spectra.metadata.get("observation") == "thermal_conductance":
        raise ValueError(
            "This observation is already thermal conductance; do not project it "
            "as LDOS for a second STM thermal convolution."
        )
    scale = float(energy_scale_meV)
    reference = float(reference_dos_per_meV)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("energy_scale_meV must be finite and positive.")
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("reference_dos_per_meV must be finite and positive.")
    if kernel not in ("nearest", "gaussian"):
        raise ValueError("kernel must be 'nearest' or 'gaussian'.")
    if kernel == "gaussian":
        if width is None or not np.isfinite(width) or width <= 0:
            raise ValueError("Gaussian width must be finite and positive.")
        width = float(width)
    elif width is not None:
        raise ValueError("width is only meaningful for the Gaussian kernel.")
    x, y = _axis(x, "x"), _axis(y, "y")
    if mask is None:
        mask = np.ones((len(y), len(x)), dtype=bool)
    else:
        mask = np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape != (len(y), len(x)) or not np.any(mask):
        raise ValueError("mask must be a nonempty boolean tip-grid mask.")
    xx, yy = np.meshgrid(x, y)
    tips = np.column_stack((xx[mask], yy[mask]))
    projected = np.empty((len(spectra.energies), len(tips)))
    # Bound the dense kernel allocation independently of the tip-grid size.
    for start in range(0, len(tips), 512):
        distances2 = np.sum(
            (tips[start : start + 512, None, :] - spectra.positions[None, :, :]) ** 2,
            axis=-1,
        )
        if kernel == "nearest":
            values = spectra.ldos[:, np.argmin(distances2, axis=1)]
        else:
            distances2 -= distances2.min(axis=1, keepdims=True)
            weights = np.exp(-distances2 / (2 * width**2))
            weights /= weights.sum(axis=1, keepdims=True)
            values = spectra.ldos @ weights.T
        projected[:, start : start + 512] = values / scale / reference
    values = np.full((len(spectra.energies), len(y), len(x)), np.nan)
    values[:, mask] = projected
    source_metadata = spectra.metadata.get("source_metadata", {})
    spin = spectra.metadata.get("spin", "per_spin")
    if spin not in ("per_spin", "summed"):
        raise ValueError("Unrecognized projection spin normalization.")
    length_units = source_metadata.get(
        "length_units",
        source_metadata.get("coordinate_units", "source_length_unit_unspecified"),
    )
    return SpectroscopyResult(
        x=x,
        y=y,
        energies=spectra.energies * scale,
        band_ldos={"lattice": values},
        mask=mask,
        metadata={
            "backend": "lattice_bdg_projection",
            "channel_semantics": "one coupled lattice observation; not independent sublattice bands",
            "energy_scale_meV": scale,
            "normal_reference_dos_per_meV": reference,
            "coordinate_units": length_units,
            "reference_scope": "common scalar for the declared observation",
            "spin_convention": (
                "per_spin; spin degeneracy cancels against per-spin reference"
                if spin == "per_spin"
                else "spin_summed; reference must include both spins"
            ),
            "pairing_sector": spectra.metadata.get("pairing_sector", "singlet"),
            "projection": {
                "kernel": kernel,
                "width": width,
                "gaussian_normalization": (
                    "unit row sum" if kernel == "gaussian" else None
                ),
                "extrapolation": (
                    "closest observation"
                    if kernel == "nearest"
                    else "all-site Gaussian average"
                ),
                "coordinate_units": length_units,
                "source_positions": spectra.positions.tolist(),
                "site_groups": [list(group) for group in spectra.site_groups],
                "coherent_orbital_tunneling": False,
            },
            "source_metadata": deepcopy(spectra.metadata),
        },
    )
