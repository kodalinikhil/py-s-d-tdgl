"""Versioned microscopic states, raw site spectra, and atomic checkpoints.

Legacy scalar problems retain the v1 singlet or v2 triplet payload. Channel
maps and a normal-state pairing cutoff use v3, with a distinct HDF kind for
readers that check only the kind, and grouped scalar inputs for raw JSON
readers that ignore unknown keys. The new model cannot silently lose terms.
"""

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from collections.abc import Mapping
import hashlib
import json
import os
import platform
from pathlib import Path
import tempfile

import h5py
import numpy as np


def sector_metadata(interaction_or_sector):
    """The versioned spin/counting contract for a supported pairing sector."""
    sector = getattr(interaction_or_sector, "pairing_sector", interaction_or_sector)
    if sector not in ("singlet", "triplet_dz"):
        raise ValueError(f"Unknown pairing sector {sector!r}.")
    result = {
        "pairing_sector": sector,
        "exchange_parity": 1 if sector == "singlet" else -1,
        "spin_structure": (
            "singlet" if sector == "singlet" else "fixed_dz_opposite_spin_triplet"
        ),
        "nambu_basis": "(c_up(theta),c_down_dagger(-theta))",
        "spin_multiplicity": 2,
        "density_normalization": "spin_summed_per_site",
        "spectral_normalization": "absolute_per_site_per_spin",
    }
    if sector == "triplet_dz":
        result["chiral_convention"] = "chi_p=2 Im(conj(px)*py)/(|px|^2+|py|^2)"
    return result


def _validate_sector_metadata(metadata, *, sector=None, required=False):
    declared = metadata.get("pairing_sector", "singlet")
    expected = sector_metadata(declared)
    if sector is not None and declared != sector:
        raise ValueError("Pairing sector differs between the state and problem.")
    for key, value in expected.items():
        if (required and key not in metadata) or (
            key in metadata and metadata[key] != value
        ):
            raise ValueError(f"Inconsistent pairing-sector metadata: {key}.")
    return expected


def _runtime_identity():
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "h5py": h5py.__version__,
        "platform": platform.platform(),
    }


def validate_runtime_identity(metadata, *, settings=None):
    """Require the recorded numerical runtime for an exact continuation.

    Historical singlet checkpoints did not record this identity. Their existing
    source/settings validation remains unchanged; new triplet checkpoints must
    retain all runtime fields. CUDA states in either sector additionally require
    their GPU backend, library and device identity. Explicit inspection bypasses
    this check and does not authorize exact continuation across backends.
    """
    recorded = metadata.get("runtime_identity")
    gpu = (
        (settings or {}).get("correlation_method") == "dense_gpu"
        or metadata.get("run_config", {}).get("correlation_method") == "dense_gpu"
        or "gpu_runtime_identity" in metadata
        or "dense_backend" in metadata
    )
    if gpu:
        if (
            metadata.get("dense_backend") != "cupy_cuda"
            or recorded != _runtime_identity()
        ):
            raise ValueError(
                "GPU checkpoint runtime identity changed or is missing; use an explicit warm start."
            )
        from .gpu import gpu_runtime_identity

        if metadata.get("gpu_runtime_identity") != gpu_runtime_identity():
            raise ValueError(
                "GPU checkpoint device or CUDA runtime identity changed; use an explicit warm start."
            )
        return
    if recorded is None and metadata.get("pairing_sector", "singlet") == "singlet":
        return
    if recorded != _runtime_identity():
        raise ValueError(
            "Checkpoint runtime identity changed or is missing; load explicitly "
            "for inspection or a new warm start."
        )


_SHELL_COUPLINGS = ("onsite", "nearest", "diagonal", "second")
_CHANNEL_MAPS = ("nearest_channels", "diagonal_channels")
_OPTIONAL_PAIRING_FIELDS = (*_CHANNEL_MAPS, "pairing_cutoff")


def has_extended_pairing(problem):
    """Whether input decoding requires the extended (v3) problem format."""
    return problem.pairing_cutoff is not None or problem.interaction.has_channel_kernel


def _schema_kind(base, version):
    return base + ".extended_pairing" if version == 3 else base


def _supported_pairing_schema(attrs, base):
    version = attrs.get("schema_version")
    return version in (1, 2, 3) and attrs.get("schema") == _schema_kind(base, version)


def _encode(value):
    if is_dataclass(value):
        record = {
            item.name: _encode(getattr(value, item.name))
            for item in fields(value)
            # Preserve v1 identities when the optional link correction is absent.
            if not (
                type(value).__name__ == "MagneticField"
                and item.name == "bond_phases"
                and getattr(value, item.name) is None
            )
            # The default remains byte-for-byte compatible with v1 singlet
            # physical identities. Nondefault sectors always enter the hash.
            and not (
                type(value).__name__ == "PairingInteraction"
                and item.name == "pairing_sector"
                and getattr(value, item.name) == "singlet"
            )
            and not (
                item.name in _OPTIONAL_PAIRING_FIELDS
                and getattr(value, item.name) is None
                and type(value).__name__ in ("PairingInteraction", "BdGProblem")
            )
        }
        if type(value).__name__ == "BdGProblem" and has_extended_pairing(value):
            # Legacy raw-dict readers ignore extra keys and some diagnostics
            # ignore HDF schema versions. Group required inputs so neither
            # can reconstruct an extended problem as a different model.
            interaction = record["interaction"]
            interaction["shell_couplings"] = {
                key: interaction.pop(key) for key in _SHELL_COUPLINGS
            }
        return record
    if isinstance(value, np.ndarray):
        return {
            "__array__": True,
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "real": value.real.tolist(),
            "imag": value.imag.tolist() if np.iscomplexobj(value) else None,
        }
    if isinstance(value, np.generic):
        return _encode(value.item())
    if isinstance(value, complex):
        return {"__complex__": [value.real, value.imag]}
    if isinstance(value, Mapping):
        return {str(key): _encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode(item) for item in value]
    return value


def _decode(value):
    if isinstance(value, dict):
        if value.get("__array__") is True:
            array = np.asarray(value["real"])
            if value["imag"] is not None:
                array = array + 1j * np.asarray(value["imag"])
            return np.asarray(array, dtype=value["dtype"]).reshape(value["shape"])
        if "__complex__" in value:
            return complex(*value["__complex__"])
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def canonical_json(value):
    return json.dumps(
        _encode(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def code_identity():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _atomic_h5(path, writer, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    try:
        with h5py.File(temporary, "w") as output:
            writer(output)
            output.flush()
        if overwrite:
            os.replace(temporary, path)
        else:
            # Atomic create without a check-then-rename overwrite race.
            os.link(temporary, path)
            os.unlink(temporary)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def _problem_from_dict(values):
    """Rebuild validated inputs rather than trusting derived arrays in a file."""
    from .geometry import Bond, LatticeGeometry
    from .models import SquareModel, KagomeModel
    from .magnetic import MagneticField
    from .pairing import PairingInteraction
    from .problem import BdGProblem

    geometry_values = dict(values["geometry"])
    geometry_values["bonds"] = tuple(Bond(**bond) for bond in geometry_values["bonds"])
    geometry = LatticeGeometry(**geometry_values)
    model_cls = {"square": SquareModel, "kagome": KagomeModel}[geometry.kind]
    interaction_values = values["interaction"]
    has_features = values.get("pairing_cutoff") is not None or any(
        interaction_values.get(key) is not None for key in _CHANNEL_MAPS
    )
    if has_features != ("shell_couplings" in interaction_values):
        raise ValueError("Extended pairing inputs require the v3 shell_couplings record.")
    if has_features:
        couplings = interaction_values["shell_couplings"]
        if (
            not isinstance(couplings, Mapping)
            or set(couplings) != set(_SHELL_COUPLINGS)
            or any(key in interaction_values for key in _SHELL_COUPLINGS)
        ):
            raise ValueError("Invalid or duplicate v3 shell_couplings.")
    else:
        if any(key not in interaction_values for key in _SHELL_COUPLINGS):
            raise ValueError("Missing scalar pairing shell coupling.")
        couplings = {key: interaction_values[key] for key in _SHELL_COUPLINGS}
    interaction = PairingInteraction(
        geometry,
        pairing_sector=interaction_values.get("pairing_sector", "singlet"),
        constraint=interaction_values["constraint"],
        basis_override=interaction_values["basis_override"],
        **couplings,
        **{
            key: interaction_values[key] for key in _CHANNEL_MAPS
            if key in interaction_values
        },
    )
    return BdGProblem(
        geometry,
        model_cls(**values["model"]),
        interaction,
        temperature=values["temperature"],
        magnetic=MagneticField(**values["magnetic"]),
        disorder=values["disorder"],
        target_density=values["target_density"],
        metadata=values["metadata"],
        pairing_cutoff=values.get("pairing_cutoff"),
    )


def save_problem(problem, path, *, overwrite=False):
    """Persist the independently versioned full microscopic input definition."""
    payload = canonical_json(problem)
    convention = sector_metadata(problem.interaction)
    version = 1 if convention["pairing_sector"] == "singlet" else 2
    if has_extended_pairing(problem):
        version = 3

    def write(output):
        output.attrs["schema"] = _schema_kind("tdgl.bdg.problem", version)
        output.attrs["schema_version"] = version
        if version >= 2:
            output.attrs["pairing_convention_json"] = canonical_json(convention)
        output.attrs["sha256"] = hashlib.sha256(payload.encode()).hexdigest()
        output.create_dataset("payload", data=payload, dtype=h5py.string_dtype())

    return _atomic_h5(path, write, overwrite)


def load_problem(path):
    with h5py.File(path, "r") as source:
        if not _supported_pairing_schema(source.attrs, "tdgl.bdg.problem"):
            raise ValueError("Unsupported microscopic problem schema.")
        payload = source["payload"].asstr()[()]
        checksum = source.attrs.get("sha256")
        if hashlib.sha256(payload.encode()).hexdigest() != checksum:
            raise ValueError("Microscopic problem checksum mismatch.")
        version = source.attrs["schema_version"]
        values = _decode(json.loads(payload))
        sector = values["interaction"].get("pairing_sector", "singlet")
        if (version == 3) != ("shell_couplings" in values["interaction"]):
            raise ValueError("Extended pairing payload and problem schema version disagree.")
        if version == 1 and sector != "singlet":
            raise ValueError("Legacy problem schema only supports the singlet sector.")
        if version >= 2:
            if version == 2 and "pairing_sector" not in values["interaction"]:
                raise ValueError(
                    "New problem schema requires an explicit pairing sector."
                )
            convention = _decode(
                json.loads(source.attrs.get("pairing_convention_json", "{}"))
            )
            _validate_sector_metadata(convention, sector=sector, required=True)
    problem = _problem_from_dict(values)
    if fingerprint(problem) != checksum:
        raise ValueError("Microscopic problem contains inconsistent derived data.")
    return problem


@dataclass
class BdGState:
    """A prescribed or stationary bond state, never a stability certificate."""

    gap: np.ndarray
    chemical_potential: float
    density: np.ndarray
    energy: float
    status: str
    iteration: int
    history: list
    problem_fingerprint: str
    settings: dict = field(default_factory=dict)
    mixer: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.gap = np.array(self.gap, complex, copy=True)
        self.density = np.array(self.density, float, copy=True)
        if (
            self.gap.ndim != 1
            or self.density.ndim != 1
            or not np.all(np.isfinite(self.gap))
            or not np.all(np.isfinite(self.density))
        ):
            raise ValueError("State gaps and densities must be finite vectors.")
        if not np.isfinite(self.chemical_potential) or not np.isfinite(self.energy):
            raise ValueError("State chemical potential and energy must be finite.")
        if self.status not in (
            "prescribed",
            "iterating",
            "stationary",
            "constrained_stationary",
        ):
            raise ValueError("Unknown microscopic state evidence label.")
        self.metadata = dict(self.metadata)
        _validate_sector_metadata(self.metadata)

    @property
    def pairing_sector(self):
        """Legacy states retain singlet meaning without mutating their identity."""
        return self.metadata.get("pairing_sector", "singlet")

    @property
    def converged(self):
        return self.status in ("stationary", "constrained_stationary")

    def save(self, path, *, problem=None, overwrite=False):
        """Save full complex gap, mixer, physics, numerical history and checksum."""
        if problem is not None and fingerprint(problem) != self.problem_fingerprint:
            raise ValueError("State and problem fingerprints differ.")
        convention = _validate_sector_metadata(
            self.metadata,
            sector=None if problem is None else problem.interaction.pairing_sector,
        )
        version = 1 if convention["pairing_sector"] == "singlet" else 2
        if problem is not None:
            if has_extended_pairing(problem):
                self.metadata["pairing_problem_schema_version"] = 3
            elif self.metadata.get("pairing_problem_schema_version") == 3:
                raise ValueError("A v3 state requires extended pairing inputs.")
        if self.metadata.get("pairing_problem_schema_version") == 3:
            version = 3
        if version >= 2:
            self.metadata.update(convention)
            self.metadata.setdefault("runtime_identity", _runtime_identity())
        producing_code = self.metadata.get("code_identity", code_identity())
        self.metadata["code_identity"] = producing_code
        payload = canonical_json(
            {"state": self, "problem": problem, "code_identity": producing_code}
        )

        def write(output):
            output.attrs["schema"] = _schema_kind("tdgl.bdg.state", version)
            output.attrs["schema_version"] = version
            output.create_dataset("payload", data=payload, dtype=h5py.string_dtype())
            output.attrs["sha256"] = hashlib.sha256(payload.encode()).hexdigest()

        return _atomic_h5(path, write, overwrite)

    @classmethod
    def load(cls, path, *, problem=None, require_code_identity=True):
        with h5py.File(path, "r") as source:
            if not _supported_pairing_schema(source.attrs, "tdgl.bdg.state"):
                raise ValueError("Unsupported microscopic state schema.")
            payload = source["payload"].asstr()[()]
            if hashlib.sha256(payload.encode()).hexdigest() != source.attrs.get(
                "sha256"
            ):
                raise ValueError("Microscopic checkpoint checksum mismatch.")
            version = source.attrs["schema_version"]
        content = _decode(json.loads(payload))
        metadata = content["state"].get("metadata", {})
        convention = _validate_sector_metadata(metadata, required=version >= 2)
        if (version == 3) != (metadata.get("pairing_problem_schema_version") == 3):
            raise ValueError("Extended pairing metadata and state schema version disagree.")
        if version == 1 and convention["pairing_sector"] != "singlet":
            raise ValueError("Legacy state schema only supports the singlet sector.")
        stored_problem = content.get("problem")
        if stored_problem is not None:
            if (version == 3) != ("shell_couplings" in stored_problem["interaction"]):
                raise ValueError("Embedded problem and state schema version disagree.")
            if fingerprint(stored_problem) != content["state"]["problem_fingerprint"]:
                raise ValueError("Checkpoint contains inconsistent physical inputs.")
            _validate_sector_metadata(
                metadata,
                sector=stored_problem["interaction"].get("pairing_sector", "singlet"),
            )
        if require_code_identity and content["code_identity"] != code_identity():
            raise ValueError(
                "Checkpoint code identity changed; load explicitly for a new warm start."
            )
        if require_code_identity:
            validate_runtime_identity(metadata, settings=content["state"]["settings"])
        state = cls(**content["state"])
        if (
            state.metadata.get("code_identity", content["code_identity"])
            != content["code_identity"]
        ):
            raise ValueError(
                "Checkpoint contains inconsistent producing code identities."
            )
        state.metadata["code_identity"] = content["code_identity"]
        if problem is not None and fingerprint(problem) != state.problem_fingerprint:
            raise ValueError(
                "Checkpoint physical inputs differ from the requested problem."
            )
        if problem is not None:
            _validate_sector_metadata(
                metadata, sector=problem.interaction.pairing_sector
            )
        return state


@dataclass
class LatticeSpectra:
    """Absolute electron LDOS per physical site and spin, in inverse energy units."""

    positions: np.ndarray
    sublattices: np.ndarray
    cells: np.ndarray
    energies: np.ndarray
    ldos: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("positions", "energies", "ldos"):
            raw = np.asarray(getattr(self, name))
            if np.iscomplexobj(raw):
                raise ValueError(f"{name} must be real.")
            array = np.array(raw, float, copy=True)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite.")
            setattr(self, name, array)
        n = len(self.positions)
        if self.positions.shape != (n, 2) or not n:
            raise ValueError("positions must have shape (sites, 2).")
        self.sublattices = np.array(self.sublattices, copy=True)
        self.cells = np.array(self.cells, copy=True)
        if self.sublattices.shape != (n,) or self.cells.shape != (n, 2):
            raise ValueError("Site labels do not match positions.")
        if (
            self.energies.ndim != 1
            or len(self.energies) < 2
            or np.any(np.diff(self.energies) <= 0)
        ):
            raise ValueError("energies must contain at least two increasing values.")
        if self.ldos.shape != (len(self.energies), n) or np.any(self.ldos < 0):
            raise ValueError("ldos must be nonnegative with shape (energies, sites).")
        self.metadata = dict(self.metadata)
        normalization = "absolute_per_site_per_spin"
        if self.metadata.get("ldos_normalization", normalization) != normalization:
            raise ValueError(
                "Raw lattice LDOS must retain absolute per-site per-spin normalization."
            )
        self.metadata["ldos_normalization"] = normalization
        _validate_sector_metadata(self.metadata)

    @property
    def spin_summed_ldos(self):
        """Absolute electron LDOS summed over the two equivalent spin blocks."""
        return 2 * self.ldos

    def save(self, path, *, overwrite=False):
        convention = _validate_sector_metadata(self.metadata)
        version = 1 if convention["pairing_sector"] == "singlet" else 2
        if version == 2:
            self.metadata.update(convention)
        payload = canonical_json(asdict(self))

        def write(output):
            output.attrs["schema"] = "tdgl.bdg.spectra"
            output.attrs["schema_version"] = version
            output.attrs["metadata_json"] = canonical_json(self.metadata)
            output.attrs["sha256"] = hashlib.sha256(payload.encode()).hexdigest()
            for name in ("positions", "sublattices", "cells", "energies", "ldos"):
                value = getattr(self, name)
                if value.dtype.kind == "U":
                    output.create_dataset(
                        name, data=value.astype(object), dtype=h5py.string_dtype()
                    )
                else:
                    output.create_dataset(name, data=value, compression="gzip")

        return _atomic_h5(path, write, overwrite)

    @classmethod
    def load(cls, path):
        with h5py.File(path, "r") as source:
            if source.attrs.get("schema") != "tdgl.bdg.spectra" or source.attrs.get(
                "schema_version"
            ) not in (1, 2):
                raise ValueError("Unsupported lattice spectra schema.")
            values = {}
            for name in ("positions", "sublattices", "cells", "energies", "ldos"):
                dataset = source[name]
                values[name] = (
                    dataset.asstr()[...].astype(str)
                    if h5py.check_string_dtype(dataset.dtype)
                    else dataset[...]
                )
            values["metadata"] = _decode(json.loads(source.attrs["metadata_json"]))
            # Hash the raw serialized record before the constructor injects
            # normalization defaults for legacy inspection.
            if fingerprint(values) != source.attrs.get("sha256"):
                raise ValueError("Lattice spectrum checksum mismatch.")
            convention = _validate_sector_metadata(
                values["metadata"], required=source.attrs["schema_version"] == 2
            )
            if (
                source.attrs["schema_version"] == 1
                and convention["pairing_sector"] != "singlet"
            ):
                raise ValueError(
                    "Legacy spectra schema only supports the singlet sector."
                )
            result = cls(**values)
        return result


def compute_spectra(
    problem,
    state,
    energies,
    broadening,
    *,
    twists=((0.0, 0.0),),
    weights=None,
    solver=None,
    method="dense",
    sparse_config=None,
    sites=None,
):
    """One spectrum operation for prescribed and relaxed states.

    Twists here are independent of the equilibrium quadrature. Changing the
    linewidth or observation energies cannot change the saved state.
    """
    from .hamiltonian import hamiltonian
    from .self_consistency import _at_mu, _twists
    from .solvers import DenseSolverConfig, diagonalize, electron_ldos
    from .spectra import sparse_ldos

    if state.problem_fingerprint != fingerprint(problem):
        raise ValueError("State belongs to a different microscopic problem.")
    _validate_sector_metadata(state.metadata, sector=problem.interaction.pairing_sector)
    twists, weights = _twists(twists, weights)
    current = _at_mu(problem, state.chemical_potential)
    if method not in ("dense", "chebyshev"):
        raise ValueError("Spectral method must be dense or chebyshev.")
    if current.pairing_cutoff is not None:
        if method == "chebyshev":
            raise NotImplementedError("A pairing cutoff requires dense final spectra.")
        (solver or DenseSolverConfig()).check(current.n_sites, pairing_cutoff=True)
    sites = np.arange(problem.n_sites) if sites is None else np.asarray(sites)
    if (
        sites.ndim != 1
        or sites.dtype.kind not in "iu"
        or not len(sites)
        or np.any(sites < 0)
        or np.any(sites >= problem.n_sites)
        or len(np.unique(sites)) != len(sites)
    ):
        raise ValueError("sites must be unique in-range indices.")
    spectrum = np.zeros((len(energies), len(sites)))
    checks = []
    max_residual = 0.0
    sum_error = 0.0
    for twist, weight in zip(twists, weights):
        if method == "chebyshev":
            part, check = sparse_ldos(
                hamiltonian(current, state.gap, twist=twist),
                energies,
                broadening,
                sites=sites,
                config=sparse_config,
            )
            spectrum += weight * part
            checks.append(check)
            continue
        eig = diagonalize(hamiltonian(current, state.gap, twist=twist), solver)
        spectrum += weight * electron_ldos(eig, energies, broadening)[:, sites]
        max_residual = max(max_residual, eig.residual)
        sum_error = max(
            sum_error,
            float(np.max(np.abs(np.sum(np.abs(eig.vectors[sites]) ** 2, axis=1) - 1))),
        )
    geometry = problem.geometry
    return LatticeSpectra(
        geometry.positions[sites],
        geometry.sublattices[sites],
        geometry.cells[sites],
        energies,
        spectrum,
        {
            **sector_metadata(problem.interaction),
            "problem_fingerprint": state.problem_fingerprint,
            "state_fingerprint": fingerprint(state),
            "state_status": state.status,
            "twists": twists,
            "twist_weights": weights,
            "broadening": broadening,
            "energy_units": problem.metadata.get("energy_units", "model"),
            "length_units": problem.metadata.get("length_units", "model"),
            "spectral_method": method,
            "site_indices": sites,
            "spectral_diagnostics": checks,
            "spectral_sum_rule_error": sum_error,
            "eigenpair_residual": max_residual if method == "dense" else None,
            "code_identity": code_identity(),
            "runtime_identity": _runtime_identity(),
            "spectrally_converged": False,
        },
    )


def compute_thermal_conductance(
    problem,
    state,
    biases,
    temperature=None,
    *,
    twists=((0.0, 0.0),),
    weights=None,
    solver=None,
    sites=None,
    spin="per_spin",
):
    """Dense normal-tip response from exact spectral weights, without linewidth.

    Biases and positive ``temperature`` (kBT) use the problem's energy unit;
    temperature defaults to the problem temperature. The returned SiteProjection
    stores bias in ``energies`` and conductance spectral density in ``ldos`` for
    compatibility with site observation containers. Its metadata declares this
    quantity explicitly. Values omit the tip/tunneling electrical prefactor,
    have inverse-energy units, and must not undergo a second thermal convolution.
    The finite-temperature kernel is f(E-V)[1-f(E-V)]/T, with no Dynes term.
    """
    from scipy.special import expit

    from .hamiltonian import hamiltonian
    from .self_consistency import _at_mu, _twists
    from .solvers import DenseSolverConfig, diagonalize
    from ..spectroscopy.result import _axis
    from ..spectroscopy.tunneling import SiteProjection

    if state.problem_fingerprint != fingerprint(problem):
        raise ValueError("State belongs to a different microscopic problem.")
    _validate_sector_metadata(state.metadata, sector=problem.interaction.pairing_sector)
    biases = _axis(biases, "biases")
    temperature = problem.temperature if temperature is None else temperature
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Direct thermal conductance requires positive finite kBT.")
    if spin not in ("per_spin", "summed"):
        raise ValueError("spin must be 'per_spin' or 'summed'.")
    factor = 1 if spin == "per_spin" else 2
    twists, weights = _twists(twists, weights)
    current = _at_mu(problem, state.chemical_potential)
    if current.pairing_cutoff is not None:
        (solver or DenseSolverConfig()).check(current.n_sites, pairing_cutoff=True)
    sites = np.arange(problem.n_sites) if sites is None else np.asarray(sites)
    if (
        sites.ndim != 1
        or sites.dtype.kind not in "iu"
        or not len(sites)
        or np.any(sites < 0)
        or np.any(sites >= problem.n_sites)
        or len(np.unique(sites)) != len(sites)
    ):
        raise ValueError("sites must be unique in-range indices.")
    conductance = np.zeros((len(biases), len(sites)))
    for twist, weight in zip(twists, weights):
        eig = diagonalize(hamiltonian(current, state.gap, twist=twist), solver)
        electron_weights = np.abs(eig.vectors[sites]) ** 2
        for start in range(0, len(biases), 128):
            x = (eig.energies - biases[start : start + 128, None]) / temperature
            kernel = expit(x) * expit(-x) / temperature
            conductance[start : start + 128] += (
                factor * weight * kernel @ electron_weights.T
            )
    return SiteProjection(
        positions=problem.geometry.positions[sites],
        energies=biases,
        ldos=conductance,
        site_groups=tuple((int(site),) for site in sites),
        metadata={
            **sector_metadata(problem.interaction),
            "observation": "thermal_conductance",
            "quantity": "conductance_spectral_density",
            "temperature_kBT": float(temperature),
            "broadening": 0.0,
            "added_dynes": False,
            "thermal_kernel": "f(E-V)*(1-f(E-V))/kBT",
            "spectral_method": "dense_exact_electron_weights",
            "spin": spin,
            "spin_factor": factor,
            "conductance_normalization": "absolute_per_site_"
            + ("per_spin" if factor == 1 else "spin_summed"),
            "units": "inverse_source_energy; electrical tunneling prefactor omitted",
            "problem_fingerprint": state.problem_fingerprint,
            "state_fingerprint": fingerprint(state),
            "state_status": state.status,
            "twists": twists,
            "twist_weights": weights,
            "energy_units": problem.metadata.get("energy_units", "model"),
            "length_units": problem.metadata.get("length_units", "model"),
            "code_identity": code_identity(),
            "runtime_identity": _runtime_identity(),
            "spectrally_converged": False,
        },
    )
