"""Build and run a finite-film vortex-structure survey on Hoffman2.

The production plan is a zero-field-cooled, ascending-field continuation with
four order-parameter models, four simply connected films, and sixteen field
values.  That gives 16 independent continuation branches and 256 stationary
states.  The Hoffman2 workflow runs one field from every branch in each of 16
dependent array waves, so every equilibrium gets a full job allocation while
fields within a branch retain a well-defined preparation history.
The production mesh has a nominal equilateral-triangle side length of
``0.1 xi`` in the interior lattice and boundary samples at most ``0.09 xi``
apart.

The common comparison mode is a prescribed uniform vector potential.  This is
the only field treatment supported by every model in the repository: the
``DPlusDPrimeModel`` does not currently implement self-consistent screening.
Consequently the field axis is called ``B_applied / Bc2_reference``.  It is the
usual pure-component scale ``Phi0 / (2 pi xi**2)``, not a claim that every
multicomponent parameter set has the same physical, linearized upper critical
field.

Examples
--------
Create the default 256-state plan::

    python my_scripts/simulations/simulate_vortex_lattice_survey.py plan \
        --preset survey --output-directory results/vortex-lattice-survey

Run one of the sixteen continuation branches::

    python my_scripts/simulations/simulate_vortex_lattice_survey.py run-task \
        --output-directory results/vortex-lattice-survey --task-id 1

Validate all states and build CSV/JSON summaries plus an HTML gallery::

    python my_scripts/simulations/simulate_vortex_lattice_survey.py aggregate \
        --output-directory results/vortex-lattice-survey

The Hoffman2 wrappers in
``my_scripts/workflows/hoffman2/vortex_lattice_survey`` drive these commands.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import html
import importlib.metadata
import json
import math
import os
import platform
import stat
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "py-s-d-tdgl-vortex-survey-matplotlib"),
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import h5py
import tdgl
from scipy.spatial import Delaunay
from tdgl.finite_volume.mesh import Mesh


MANIFEST_NAME = "vortex_lattice_manifest.json"
MANIFEST_SCHEMA_VERSION = 1
POINT_SCHEMA_VERSION = 1
ENVIRONMENT_SCHEMA_VERSION = 1
TASK_COUNT = 16
MODEL_KEYS = ("s", "s_plus_d", "d_plus_d_prime", "s_plus_s")
GEOMETRY_KEYS = ("square", "octagon", "hexagon", "circle")
SURVEY_FIELDS = (
    0.0,
    0.1,
    0.25,
    0.375,
    0.5,
    0.625,
    0.75,
    0.875,
    1.0,
    1.04,
    1.125,
    1.26,
    1.5,
    1.75,
    2.0,
    2.5,
)
QUICK_FIELDS = (0.0, 0.5, 1.0, 1.5, 2.5)
SMOKE_FIELDS = (1.0,)
FIELD_MIN = 0.0
FIELD_MAX = 2.5
CHECKPOINT_IDENTITY = {
    "manifest_signature": "vortex_survey_manifest_signature",
    "task_signature": "vortex_survey_task_signature",
    "point_signature": "vortex_survey_point_signature",
    "task_id": "vortex_survey_task_id",
    "point_index": "vortex_survey_point_index",
    "reduced_field": "vortex_survey_reduced_field",
    "mesh_digest": "vortex_survey_mesh_digest",
}


@dataclass(frozen=True)
class NumericalPreset:
    """Mesh and relaxation controls for one survey resolution."""

    mesh_spacing: float
    boundary_spacing: float
    mesh_smoothing: int
    solve_time: float
    dt_init: float
    dt_max: float
    equilibrium_tolerance: float
    equilibrium_window: int
    equilibrium_min_time: float
    save_every: int
    progress_interval: int


PRESETS = {
    "smoke": NumericalPreset(
        mesh_spacing=0.8,
        boundary_spacing=0.8,
        mesh_smoothing=1,
        solve_time=2e-3,
        dt_init=1e-3,
        dt_max=1e-3,
        equilibrium_tolerance=1e6,
        equilibrium_window=2,
        equilibrium_min_time=0.0,
        save_every=20,
        progress_interval=20,
    ),
    "quick": NumericalPreset(
        mesh_spacing=0.4,
        boundary_spacing=0.35,
        mesh_smoothing=5,
        solve_time=50.0,
        dt_init=1e-3,
        dt_max=2e-2,
        equilibrium_tolerance=1e-4,
        equilibrium_window=250,
        equilibrium_min_time=1.0,
        save_every=2_000,
        progress_interval=2_000,
    ),
    "survey": NumericalPreset(
        mesh_spacing=0.1,
        boundary_spacing=0.09,
        mesh_smoothing=10,
        solve_time=1_500.0,
        dt_init=1e-3,
        dt_max=1e-2,
        equilibrium_tolerance=1e-5,
        equilibrium_window=4_000,
        equilibrium_min_time=25.0,
        save_every=40_000,
        progress_interval=40_000,
    ),
}


MODEL_SPECS = {
    "s": {
        "label": "s",
        "class": "SingleBandModel",
        "parameters": {"gamma": 10.0},
        "layer_u": 5.79,
        "component_labels": ["s"],
        "primary_component": "psi1",
        "provenance": {
            "kind": "published_numerical_convention",
            "citation": "Bishop-Van Horn, CPC 291, 108799 (2023)",
            "url": "https://doi.org/10.1016/j.cpc.2023.108799",
            "note": (
                "u=5.79 and gamma=10 follow the pyTDGL benchmark. gamma changes "
                "relaxation, not the static GL minimum."
            ),
        },
    },
    "s_plus_d": {
        "label": "s+d",
        "class": "SPlusDModel",
        "parameters": {
            "eta_s": 2.0,
            "eta_v": 1.0,
            "nu": -2.0,
            "tau1": 8.0 / 3.0,
            "tau3": 16.0 / 3.0,
            "tau4": 2.0,
            "beta_em": 1.0,
            "relaxation_s": 1.0,
        },
        "layer_u": 5.79,
        "component_labels": ["d", "s"],
        "primary_component": "psi2",
        "provenance": {
            "kind": "published_microscopically_motivated_finite_film_set",
            "citation": "Goncalves et al., JMP 55, 041501 (2014)",
            "url": "https://doi.org/10.1063/1.4870874",
            "microscopic_antecedent": "https://doi.org/10.1103/PhysRevLett.74.3680",
            "note": (
                "Exact coefficients used for the published 8 xi_d square-film "
                "calculation; beta_em and the dissipative clock are numerical choices."
            ),
        },
    },
    "d_plus_d_prime": {
        "label": "d+d'",
        "class": "DPlusDPrimeModel",
        "parameters": {
            "alpha": 0.5,
            "relaxation_d": 1.0,
            "relaxation_d_prime": 1.0,
            "em_coupling": 1.0,
            "zeeman_coupling": 0.0,
        },
        "layer_u": 5.79,
        "component_labels": ["d", "d_prime"],
        "primary_component": "psi1",
        "provenance": {
            "kind": "weak_coupling_functional_representative_alpha",
            "citation": "Lei, Aruna, and Wang, PRB 62, 8687 (2000)",
            "url": "https://doi.org/10.1103/PhysRevB.62.8687",
            "note": (
                "The functional is weak-coupling-derived. alpha=0.5 is a "
                "representative point in the mixed 1/3 < alpha < 1 regime, not a "
                "material fit; the unknown orbital-Zeeman coefficient is set to zero."
            ),
        },
    },
    "s_plus_s": {
        "label": "s+s",
        "class": "SPlusSModel",
        "parameters": {
            "a1": -2.0,
            "a2": 0.5,
            "b1": 2.0,
            "b2": 0.2,
            "k2_over_k1": 1.0,
            "josephson_gamma": 0.35,
            "relaxation1": 1.0,
            "relaxation2": 1.0,
            "em_coupling": 1.0,
            "phase_gamma2": 0.0,
            "density_gamma3": 0.0,
            "mixed_gradient_k12": 0.0,
            "beta_em": 1.0,
        },
        "layer_u": 5.79,
        "component_labels": ["s1", "s2"],
        "primary_component": "psi1",
        "provenance": {
            "kind": "published_phase_locked_two_band_set",
            "citation": "Babaev, Carlstrom, and Speight, PRL 105, 067003 (2010)",
            "url": "https://doi.org/10.1103/PhysRevLett.105.067003",
            "note": (
                "Exact condensate-energy map of the published alpha=0.25, "
                "beta=0.1, eta=0.35 phase-locked s+s example after multiplying "
                "the energy by two. Relaxation coefficients are numerical choices."
            ),
        },
    },
}


class UnconvergedPointError(RuntimeError):
    """Raised when a relaxation reaches its time cap without stationarity."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    return value


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        _json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Atomic-write temporary already exists: {temporary}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(_json_safe(value), stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists() and not temporary.is_symlink():
            temporary.unlink()


def _atomic_text(path: Path, value: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Atomic-write temporary already exists: {temporary}")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists() and not temporary.is_symlink():
            temporary.unlink()


def _read_json(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _is_relative_safe(path: str) -> bool:
    candidate = Path(path)
    return (
        not candidate.is_absolute() and candidate.parts and ".." not in candidate.parts
    )


def _resolve_inside(root: Path, relative: str) -> Path:
    if not _is_relative_safe(relative):
        raise ValueError(f"Unsafe relative path in manifest: {relative!r}")
    root = Path(root).resolve()
    candidate = root.joinpath(relative)
    cursor = candidate
    while cursor != root:
        if cursor.is_symlink():
            raise ValueError(f"Refusing a symlinked survey path: {cursor}")
        cursor = cursor.parent
    return candidate


def _require_private_regular(path: Path, operation: str) -> None:
    path = Path(path)
    if path.is_symlink():
        raise IOError(f"Refusing to {operation} symlink: {path}")
    if not path.exists():
        return
    metadata = os.lstat(path)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise IOError(f"Refusing to {operation} nonprivate regular file: {path}")


def _invalidate_completion_marker(path: Path) -> None:
    """Remove one exact regular completion marker before revalidation."""
    _require_private_regular(path, "invalidate completion marker")
    try:
        path.unlink()
    except FileNotFoundError:
        # Parallel branch validation may race only on the shared root marker.
        pass


def parse_fields(specification: str) -> tuple[float, ...]:
    """Parse a strictly increasing comma-separated field list in [0, 2.5]."""
    try:
        values = tuple(float(item.strip()) for item in specification.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Fields must be comma-separated numbers."
        ) from exc
    if not values or any(not math.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError("At least one finite field is required.")
    if any(value < FIELD_MIN or value > FIELD_MAX for value in values):
        raise argparse.ArgumentTypeError(
            f"Fields must lie in [{FIELD_MIN:g}, {FIELD_MAX:g}]."
        )
    if any(right <= left for left, right in zip(values, values[1:])):
        raise argparse.ArgumentTypeError(
            "Fields must be unique and strictly increasing."
        )
    return values


def default_fields(preset: str) -> tuple[float, ...]:
    return {
        "smoke": SMOKE_FIELDS,
        "quick": QUICK_FIELDS,
        "survey": SURVEY_FIELDS,
    }[preset]


def regular_polygon_vertices(sides: int, radius: float = 4.0) -> np.ndarray:
    """Return a CCW regular polygon with one vertex on the positive x axis."""
    if sides < 3:
        raise ValueError("A regular polygon requires at least three sides.")
    angles = 2 * np.pi * np.arange(sides) / sides
    return radius * np.column_stack((np.cos(angles), np.sin(angles)))


def _densify_closed_polygon(vertices: np.ndarray, target_spacing: float) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=float)
    if target_spacing <= 0:
        raise ValueError("target_spacing must be positive.")
    points = []
    for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
        segments = max(1, int(math.ceil(np.linalg.norm(end - start) / target_spacing)))
        fractions = np.arange(segments, dtype=float) / segments
        points.extend(start + fractions[:, None] * (end - start))
    return np.asarray(points)


def geometry_points(key: str, boundary_spacing: float) -> np.ndarray:
    """Return one film boundary, in units of the reference coherence length."""
    if key == "square":
        vertices = np.asarray([[-4, -4], [4, -4], [4, 4], [-4, 4]], dtype=float)
        return _densify_closed_polygon(vertices, boundary_spacing)
    if key == "octagon":
        return _densify_closed_polygon(regular_polygon_vertices(8), boundary_spacing)
    if key == "hexagon":
        return _densify_closed_polygon(regular_polygon_vertices(6), boundary_spacing)
    if key == "circle":
        count = max(64, 4 * int(math.ceil(2 * np.pi * 4 / boundary_spacing / 4)))
        return tdgl.geometry.circle(4.0, points=count)
    raise ValueError(f"Unknown geometry {key!r}.")


def model_from_key(key: str):
    spec = MODEL_SPECS[key]
    model_class = getattr(tdgl, spec["class"])
    model = model_class(**spec["parameters"])
    model.validate()
    return model


def build_device(
    geometry_key: str,
    model_key: str,
    *,
    boundary_spacing: float,
    mesh_sites: Optional[np.ndarray] = None,
    mesh_elements: Optional[np.ndarray] = None,
) -> tdgl.Device:
    """Construct a survey device, optionally attaching a preplanned mesh."""
    spec = MODEL_SPECS[model_key]
    layer = tdgl.Layer(
        coherence_length=1.0,
        london_lambda=2.0,
        thickness=0.1,
        u=float(spec["layer_u"]),
        model=model_from_key(model_key),
    )
    film = tdgl.Polygon(
        f"{geometry_key}_film", points=geometry_points(geometry_key, boundary_spacing)
    )
    device = tdgl.Device(
        f"vortex_survey_{geometry_key}_{model_key}",
        layer=layer,
        film=film,
        length_units="um",
    )
    if (mesh_sites is None) != (mesh_elements is None):
        raise ValueError("mesh_sites and mesh_elements must be supplied together.")
    if mesh_sites is not None:
        device._create_dimensionless_mesh(
            np.asarray(mesh_sites, dtype=float), np.asarray(mesh_elements, dtype=int)
        )
    return device


def make_survey_mesh(
    device: tdgl.Device,
    *,
    target_spacing: float,
    smoothing_iterations: int,
) -> None:
    """Attach a deterministic near-equilateral mesh to a convex survey film.

    ``Device.make_mesh`` enforces a maximum triangle area through MeshPy.  For
    densely sampled curved and polygonal boundaries that can create much
    shorter edges than requested, which makes the explicit TDGL integrator
    unnecessarily stiff.  Every survey geometry is convex, so a triangular
    lattice inside the film plus the exact boundary samples has a Delaunay
    triangulation whose convex hull is precisely the film.
    """
    if not math.isfinite(target_spacing) or target_spacing <= 0:
        raise ValueError("target_spacing must be finite and positive.")
    if smoothing_iterations < 0:
        raise ValueError("smoothing_iterations must be nonnegative.")

    (xmin, ymin), (xmax, ymax) = device.film.bbox
    row_spacing = target_spacing * math.sqrt(3.0) / 2.0
    y_values = np.arange(ymin + row_spacing, ymax, row_spacing)
    interior_rows = []
    for row_index, y_value in enumerate(y_values):
        x_offset = 0.5 * target_spacing if row_index % 2 else 0.0
        x_values = np.arange(xmin + target_spacing + x_offset, xmax, target_spacing)
        if len(x_values):
            interior_rows.append(
                np.column_stack((x_values, np.full_like(x_values, y_value)))
            )
    if not interior_rows:
        raise RuntimeError("The requested spacing produced no interior mesh sites.")
    candidates = np.vstack(interior_rows)
    # Keep a buffer from the explicitly sampled boundary so Delaunay does not
    # see almost coincident boundary/interior pairs.
    inside = device.film.contains_points(candidates, radius=-0.75 * target_spacing)
    interior = candidates[inside]
    boundary = np.asarray(device.film.points[:-1], dtype=float)
    sites = np.vstack((boundary, interior))
    elements = np.asarray(Delaunay(sites).simplices, dtype=np.int64)

    mesh = Mesh.from_triangulation(sites, elements, create_submesh=False)
    if smoothing_iterations:
        mesh = mesh.smooth(smoothing_iterations, create_submesh=False)
    device._create_dimensionless_mesh(mesh.sites, mesh.elements)

    if not np.all(np.isfinite(device.mesh.sites)):
        raise RuntimeError("Survey mesh contains nonfinite sites.")
    triangles = device.mesh.sites[device.mesh.elements]
    first_edges = triangles[:, 1] - triangles[:, 0]
    second_edges = triangles[:, 2] - triangles[:, 0]
    twice_signed_area = (
        first_edges[:, 0] * second_edges[:, 1] - first_edges[:, 1] * second_edges[:, 0]
    )
    triangle_area = float(0.5 * np.sum(np.abs(twice_signed_area)))
    relative_area_error = abs(triangle_area - device.film.area) / device.film.area
    if relative_area_error > 5e-10:
        raise RuntimeError(
            "Survey mesh does not reproduce the convex film area: "
            f"relative error {relative_area_error:.3e}."
        )


def _mesh_arrays_digest(sites: np.ndarray, elements: np.ndarray) -> str:
    sites = np.ascontiguousarray(sites, dtype="<f8")
    elements = np.ascontiguousarray(elements, dtype="<i8")
    digest = hashlib.sha256()
    for array in (sites, elements):
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _write_mesh(path: Path, sites: np.ndarray, elements: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Mesh temporary already exists: {temporary}")
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, sites=sites, elements=elements)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists() and not temporary.is_symlink():
            temporary.unlink()


def _load_mesh(root: Path, mesh_record: dict) -> tuple[np.ndarray, np.ndarray]:
    path = _resolve_inside(root, mesh_record["path"])
    _require_private_regular(path, "load mesh artifact")
    if not path.is_file():
        raise FileNotFoundError(f"Missing planned mesh: {path}")
    if _sha256_file(path) != mesh_record["file_sha256"]:
        raise RuntimeError(f"Planned mesh file checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        sites = np.asarray(archive["sites"], dtype=float)
        elements = np.asarray(archive["elements"], dtype=int)
    if _mesh_arrays_digest(sites, elements) != mesh_record["arrays_sha256"]:
        raise RuntimeError(f"Planned mesh array digest mismatch: {path}")
    return sites, elements


def _numerics_for_plan(
    preset: str,
    *,
    mesh_spacing: Optional[float],
    solve_time: Optional[float],
    equilibrium_tolerance: Optional[float],
) -> dict:
    values = dataclasses.asdict(PRESETS[preset])
    overrides = {
        "mesh_spacing": mesh_spacing,
        "solve_time": solve_time,
        "equilibrium_tolerance": equilibrium_tolerance,
    }
    for name, value in overrides.items():
        if value is not None:
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
            values[name] = float(value)
    if mesh_spacing is not None:
        values["boundary_spacing"] = min(
            float(values["boundary_spacing"]), float(mesh_spacing)
        )
    if float(values["equilibrium_min_time"]) > float(values["solve_time"]):
        raise ValueError("equilibrium_min_time cannot exceed solve_time.")
    return values


def _plan_science_record(preset: str, fields: Sequence[float], numerics: dict) -> dict:
    zero_field_cooled = bool(fields) and math.isclose(
        float(fields[0]), 0.0, rel_tol=0.0, abs_tol=1e-15
    )
    return {
        "preset": preset,
        "fields": [float(field) for field in fields],
        "field_axis": {
            "name": "B_applied / Bc2_reference",
            "Bc2_reference": "Phi0 / (2*pi*xi_reference**2)",
            "range": [FIELD_MIN, FIELD_MAX],
            "sampling_note": (
                "Broad 0--2.5 coverage, 0.125 spacing from 0.25 through 1.0 "
                "to resolve discrete vortex entry and rearrangement, and extra "
                "samples at 1.04, 1.125, and 1.26 from the Goncalves finite-film "
                "transition sweep."
            ),
            "normalization_caveat": (
                "For a multicomponent model this reference scale need not equal "
                "the model's physical linearized upper critical field."
            ),
        },
        "protocol": {
            "name": (
                "zero_field_cooled_ascending_continuation"
                if zero_field_cooled
                else "ascending_continuation_from_homogeneous_seed"
            ),
            "field_order": "strictly_increasing",
            "initial_seed": (
                "model-specific homogeneous state relaxed at zero field"
                if zero_field_cooled
                else "model-specific homogeneous state at the first requested field"
            ),
            "continuation_seed": (
                "previous converged point in the same geometry/model branch"
            ),
            "interpretation": (
                "Stationary local minima along a controlled field history; not a "
                "proof of the global Gibbs minimum."
            ),
        },
        "field_treatment": {
            "applied_vector_potential": "uniform_static_symmetric_gauge",
            "include_screening": False,
            "reason": (
                "Prescribed field is the only common treatment supported by all "
                "four repository models; d+d' has no self-consistent screening path."
            ),
        },
        "mesh_protocol": {
            "name": "deterministic_triangular_lattice_delaunay",
            "interior_lattice": "equilateral triangular lattice",
            "nominal_side_length": float(numerics["mesh_spacing"]),
            "maximum_boundary_sample_spacing": float(
                numerics["boundary_spacing"]
            ),
            "side_length_units": "coherence_length",
            "interior_boundary_clearance": "0.75 * mesh_spacing",
            "boundary": "exact densified film polygon",
            "triangulation": "SciPy Delaunay; valid because all survey films are convex",
            "smoothing": "boundary-fixed Laplacian smoothing",
            "refinement_cadence_note": (
                "The production equilibrium window and save/progress intervals "
                "are four times their 0.2-xi values to compensate for the "
                "approximately quadratic explicit-timestep refinement."
            ),
        },
        "layer": {
            "coherence_length": 1.0,
            "london_lambda": 2.0,
            "thickness": 0.1,
            "length_units": "um",
            "dimensionless_extents": "all films contained by [-4,4] x [-4,4]",
            "note": (
                "kappa=2 is the Goncalves benchmark and a matched-control choice; "
                "without screening it does not change the prescribed-field condensate solve."
            ),
        },
        "models": MODEL_SPECS,
        "geometries": {
            "square": {
                "description": "8 xi by 8 xi axis-aligned square",
                "bounding_box": [-4.0, -4.0, 4.0, 4.0],
            },
            "octagon": {
                "description": "regular octagon of circumradius 4 xi",
                "orientation": "one vertex on +x",
            },
            "hexagon": {
                "description": "regular hexagon of circumradius 4 xi",
                "orientation": "one vertex on +x",
            },
            "circle": {"description": "disk of radius 4 xi"},
        },
        "numerics": numerics,
    }


def _manifest_without_signature(manifest: dict) -> dict:
    return {key: value for key, value in manifest.items() if key != "signature"}


def _validate_manifest_structure(manifest: dict) -> None:
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise RuntimeError("Unsupported vortex survey manifest schema.")
    expected = _digest(_manifest_without_signature(manifest))
    if manifest.get("signature") != expected:
        raise RuntimeError("Vortex survey manifest signature mismatch.")
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != TASK_COUNT:
        raise RuntimeError(f"The survey manifest must contain {TASK_COUNT} tasks.")
    expected_ids = list(range(1, TASK_COUNT + 1))
    if [task.get("task_id") for task in tasks] != expected_ids:
        raise RuntimeError("Survey task IDs must be the ordered range 1..16.")
    fields = manifest["science"]["fields"]
    if any(right <= left for left, right in zip(fields, fields[1:])):
        raise RuntimeError("Manifest fields are not strictly increasing.")
    state_ids = []
    for task in tasks:
        if not _is_relative_safe(task["relative_directory"]):
            raise RuntimeError("Manifest contains an unsafe task directory.")
        if task.get("signature") != _digest(
            {key: value for key, value in task.items() if key != "signature"}
        ):
            raise RuntimeError(f"Task signature mismatch for task {task['task_id']}.")
        if len(task["points"]) != len(fields):
            raise RuntimeError("Every continuation task must contain every field.")
        for index, point in enumerate(task["points"]):
            if point["point_index"] != index:
                raise RuntimeError("Point indices must be zero-based and ordered.")
            if point["reduced_field"] != fields[index]:
                raise RuntimeError("Task field order differs from the science plan.")
            if not _is_relative_safe(point["relative_directory"]):
                raise RuntimeError("Manifest contains an unsafe point directory.")
            state_ids.append(point["state_id"])
    if state_ids != list(range(1, len(state_ids) + 1)):
        raise RuntimeError("Manifest state IDs must be unique and contiguous.")
    if manifest.get("state_count") != len(state_ids):
        raise RuntimeError("Manifest state_count does not match its tasks.")


def load_manifest(output_directory: Path, *, verify_meshes: bool = True) -> dict:
    root = Path(output_directory).expanduser().resolve()
    path = root / MANIFEST_NAME
    _require_private_regular(path, "load manifest")
    if not path.is_file():
        raise FileNotFoundError(f"Missing survey manifest: {path}")
    manifest = _read_json(path)
    _validate_manifest_structure(manifest)
    if verify_meshes:
        for mesh_record in manifest["meshes"].values():
            _load_mesh(root, mesh_record)
    return manifest


def _environment_fingerprint(source_digest: str) -> dict:
    package_names = (
        "cloudpickle",
        "h5py",
        "ipython",
        "joblib",
        "matplotlib",
        "meshpy",
        "numba",
        "numpy",
        "pint",
        "scipy",
        "shapely",
        "tqdm",
    )
    packages = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "schema_version": ENVIRONMENT_SCHEMA_VERSION,
        "source_digest": source_digest,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "packages": packages,
    }


def environment_command(output: Path, source_digest: str, *, check: bool) -> dict:
    payload = _environment_fingerprint(source_digest)
    record = {**payload, "fingerprint": _digest(payload)}
    output = Path(output).expanduser().resolve()
    if check:
        existing = _read_json(output)
        expected_fingerprint = existing.get("fingerprint")
        existing_payload = {
            key: value
            for key, value in existing.items()
            if key not in {"fingerprint", "created_utc"}
        }
        if expected_fingerprint != _digest(existing_payload):
            raise RuntimeError(f"Corrupt environment fingerprint: {output}")
        if existing_payload != payload:
            raise RuntimeError(
                "Dependency environment or source digest changed during the survey."
            )
        return existing
    if output.exists():
        existing = _read_json(output)
        existing_payload = {
            key: value
            for key, value in existing.items()
            if key not in {"fingerprint", "created_utc"}
        }
        if existing_payload != payload or existing.get("fingerprint") != _digest(
            existing_payload
        ):
            raise RuntimeError(f"Refusing to replace a different fingerprint: {output}")
        return existing
    record["created_utc"] = _utc_now()
    _atomic_json(output, record)
    return record


def plan_run(
    output_directory: Path,
    *,
    preset: str,
    fields: Optional[Sequence[float]] = None,
    source_digest: str = "local-unfrozen-source",
    mesh_spacing: Optional[float] = None,
    solve_time: Optional[float] = None,
    equilibrium_tolerance: Optional[float] = None,
) -> dict:
    """Create or validate a deterministic sixteen-branch survey plan."""
    root = Path(output_directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    selected_fields = tuple(default_fields(preset) if fields is None else fields)
    parse_fields(",".join(f"{field:.17g}" for field in selected_fields))
    numerics = _numerics_for_plan(
        preset,
        mesh_spacing=mesh_spacing,
        solve_time=solve_time,
        equilibrium_tolerance=equilibrium_tolerance,
    )
    manifest_path = root / MANIFEST_NAME
    if manifest_path.exists():
        manifest = load_manifest(root)
        if manifest["science"] != _plan_science_record(
            preset, selected_fields, numerics
        ):
            raise RuntimeError("Existing manifest has a different scientific plan.")
        if manifest["source_digest"] != source_digest:
            raise RuntimeError("Existing manifest has a different source digest.")
        return manifest

    meshes = {}
    for geometry_key in GEOMETRY_KEYS:
        device = build_device(
            geometry_key,
            "s",
            boundary_spacing=float(numerics["boundary_spacing"]),
        )
        make_survey_mesh(
            device,
            target_spacing=float(numerics["mesh_spacing"]),
            smoothing_iterations=int(numerics["mesh_smoothing"]),
        )
        sites = np.asarray(device.mesh.sites, dtype=float)
        elements = np.asarray(device.mesh.elements, dtype=int)
        edge_lengths = np.asarray(device.mesh.edge_mesh.edge_lengths, dtype=float)
        median_edge_length = float(np.median(edge_lengths))
        target_edge_length = float(numerics["mesh_spacing"])
        if not math.isclose(
            median_edge_length,
            target_edge_length,
            rel_tol=2e-3,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                f"The {geometry_key} mesh median edge length "
                f"{median_edge_length:.6g} does not realize the requested "
                f"side length {target_edge_length:.6g}."
            )
        relative_path = f"meshes/{geometry_key}.npz"
        mesh_path = _resolve_inside(root, relative_path)
        _write_mesh(mesh_path, sites, elements)
        (xmin, ymin), (xmax, ymax) = device.film.bbox
        meshes[geometry_key] = {
            "path": relative_path,
            "file_sha256": _sha256_file(mesh_path),
            "arrays_sha256": _mesh_arrays_digest(sites, elements),
            "num_sites": int(len(sites)),
            "num_elements": int(len(elements)),
            "film_area": float(device.film.area),
            "bounding_box": [float(xmin), float(ymin), float(xmax), float(ymax)],
            "target_edge_length": target_edge_length,
            "boundary_target_edge_length": float(numerics["boundary_spacing"]),
            "median_edge_length": median_edge_length,
            "p95_edge_length": float(np.percentile(edge_lengths, 95.0)),
            "max_edge_length": float(np.max(edge_lengths)),
            "min_edge_length": float(np.min(edge_lengths)),
        }

    science = _plan_science_record(preset, selected_fields, numerics)
    tasks = []
    state_id = 0
    for geometry_key in GEOMETRY_KEYS:
        for model_key in MODEL_KEYS:
            task_id = len(tasks) + 1
            task_slug = f"{geometry_key}-{model_key}"
            task_relative = f"tasks/task-{task_id:03d}-{task_slug}"
            points = []
            for point_index, reduced_field in enumerate(selected_fields):
                state_id += 1
                field_slug = f"{reduced_field:.6f}".replace("-", "m").replace(".", "p")
                point_relative = (
                    f"{task_relative}/points/point-{point_index:02d}-H-{field_slug}"
                )
                point_core = {
                    "schema_version": POINT_SCHEMA_VERSION,
                    "state_id": state_id,
                    "point_index": point_index,
                    "reduced_field": float(reduced_field),
                    "geometry": geometry_key,
                    "model": model_key,
                    "mesh_digest": meshes[geometry_key]["arrays_sha256"],
                    "relative_directory": point_relative,
                }
                points.append({**point_core, "signature": _digest(point_core)})
            task_core = {
                "task_id": task_id,
                "branch_id": task_slug,
                "geometry": geometry_key,
                "model": model_key,
                "relative_directory": task_relative,
                "points": points,
            }
            tasks.append({**task_core, "signature": _digest(task_core)})

    environment_path = root / "logs" / "environment.json"
    environment_fingerprint = None
    if environment_path.is_file():
        environment_fingerprint = _read_json(environment_path).get("fingerprint")
    manifest_core = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_utc": _utc_now(),
        "source_digest": source_digest,
        "environment_fingerprint": environment_fingerprint,
        "science": science,
        "meshes": meshes,
        "task_count": len(tasks),
        "state_count": state_id,
        "tasks": tasks,
    }
    manifest = {**manifest_core, "signature": _digest(manifest_core)}
    _validate_manifest_structure(manifest)
    _atomic_json(manifest_path, manifest)
    _atomic_json(
        root / "plan_summary.json",
        {
            "status": "ready",
            "manifest": MANIFEST_NAME,
            "manifest_signature": manifest["signature"],
            "preset": preset,
            "task_count": len(tasks),
            "state_count": state_id,
            "fields": list(selected_fields),
            "models": list(MODEL_KEYS),
            "geometries": list(GEOMETRY_KEYS),
            "created_utc": manifest["created_utc"],
        },
    )
    return manifest


def _task_for_id(manifest: dict, task_id: int) -> dict:
    if isinstance(task_id, bool) or not isinstance(task_id, int):
        raise TypeError("task_id must be an integer.")
    if not 1 <= task_id <= len(manifest["tasks"]):
        raise ValueError(f"task_id must be in 1..{len(manifest['tasks'])}.")
    task = manifest["tasks"][task_id - 1]
    if task["task_id"] != task_id:
        raise RuntimeError("Manifest task order is inconsistent.")
    return task


def _stamp_checkpoint(path: Path, manifest: dict, task: dict, point: dict) -> None:
    _require_private_regular(path, "identify checkpoint")
    expected = {
        "manifest_signature": manifest["signature"],
        "task_signature": task["signature"],
        "point_signature": point["signature"],
        "task_id": task["task_id"],
        "point_index": point["point_index"],
        "reduced_field": point["reduced_field"],
        "mesh_digest": point["mesh_digest"],
    }
    with h5py.File(path, "r+") as h5file:
        for name, value in expected.items():
            attribute = CHECKPOINT_IDENTITY[name]
            if attribute in h5file.attrs:
                existing = h5file.attrs[attribute]
                if isinstance(existing, bytes):
                    existing = existing.decode()
                elif isinstance(existing, np.generic):
                    existing = existing.item()
                if existing != value:
                    raise RuntimeError(f"Checkpoint identity conflict at {path}.")
            h5file.attrs[attribute] = value
        h5file.flush()
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _validate_checkpoint_identity(
    path: Path, manifest: dict, task: dict, point: dict
) -> None:
    expected = {
        "manifest_signature": manifest["signature"],
        "task_signature": task["signature"],
        "point_signature": point["signature"],
        "task_id": task["task_id"],
        "point_index": point["point_index"],
        "reduced_field": point["reduced_field"],
        "mesh_digest": point["mesh_digest"],
    }
    _require_private_regular(path, "validate checkpoint")
    with h5py.File(path, "r") as h5file:
        for name, value in expected.items():
            actual = h5file.attrs.get(CHECKPOINT_IDENTITY[name])
            if isinstance(actual, bytes):
                actual = actual.decode()
            elif isinstance(actual, np.generic):
                actual = actual.item()
            if isinstance(value, float):
                matches = actual is not None and math.isclose(
                    float(actual), value, rel_tol=0.0, abs_tol=1e-12
                )
            else:
                matches = actual == value
            if not matches:
                raise RuntimeError(f"Checkpoint identity mismatch at {path}.")


def _compact_solution(path: Path) -> dict:
    """Atomically retain only the final frame of a validated solution."""
    path = Path(path)
    _require_private_regular(path, "compact checkpoint")
    original = tdgl.Solution.from_hdf5(str(path))
    with h5py.File(path, "r") as source:
        try:
            frame_keys = [
                key for _, key in sorted((int(key), key) for key in source["data"])
            ]
        except ValueError as exc:
            raise IOError(f"Checkpoint contains nonnumeric frame keys: {path}") from exc
    if not frame_keys:
        raise IOError(f"Checkpoint contains no frames: {path}")
    if len(frame_keys) == 1:
        return {"frames_before": 1, "frames_after": 1, "compacted": False}

    temporary = path.with_name(f".{path.name}.compact.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Compaction temporary already exists: {temporary}")
    try:
        with h5py.File(path, "r") as source, h5py.File(temporary, "x") as target:
            for key, value in source.attrs.items():
                target.attrs[key] = value
            for name in source:
                if name != "data":
                    source.copy(name, target)
            data = target.create_group("data", track_order=True)
            source.copy(source["data"][frame_keys[-1]], data, name="0")
            target.flush()
        compacted = tdgl.Solution.from_hdf5(str(temporary))
        if compacted.tdgl_data.state.get("step") != original.tdgl_data.state.get(
            "step"
        ):
            raise IOError("Compaction changed the final solver step.")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists() and not temporary.is_symlink():
            temporary.unlink()
    return {
        "frames_before": len(frame_keys),
        "frames_after": 1,
        "compacted": True,
    }


def _component_fields(
    solution: tdgl.Solution, model_key: str
) -> list[tuple[str, np.ndarray]]:
    data = solution.tdgl_data
    if model_key == "s":
        return [("s", np.asarray(data.psi1))]
    if model_key == "s_plus_d":
        return [("d", np.asarray(data.psi2)), ("s", np.asarray(data.psi1))]
    if model_key == "d_plus_d_prime":
        return [("d", np.asarray(data.psi1)), ("d_prime", np.asarray(data.psi2))]
    if model_key == "s_plus_s":
        return [("s1", np.asarray(data.psi1)), ("s2", np.asarray(data.psi2))]
    raise ValueError(f"Unknown model {model_key!r}.")


def gauge_covariant_winding(
    solution: tdgl.Solution, psi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return integer phase winding and centers on oriented mesh triangles."""
    mesh = solution.device.mesh
    triangles = np.asarray(mesh.elements, dtype=int).copy()
    coordinates = mesh.sites[triangles]
    edge_1 = coordinates[:, 1] - coordinates[:, 0]
    edge_2 = coordinates[:, 2] - coordinates[:, 0]
    clockwise = edge_1[:, 0] * edge_2[:, 1] - edge_1[:, 1] * edge_2[:, 0] < 0
    triangles[clockwise, 1], triangles[clockwise, 2] = (
        triangles[clockwise, 2].copy(),
        triangles[clockwise, 1].copy(),
    )
    edge_lookup = {}
    for edge_index, (start, end) in enumerate(mesh.edge_mesh.edges):
        edge_lookup[(int(start), int(end))] = (edge_index, 1.0)
        edge_lookup[(int(end), int(start))] = (edge_index, -1.0)
    vector_potential = np.asarray(solution.tdgl_data.applied_vector_potential)
    induced = solution.tdgl_data.induced_vector_potential
    if induced is not None:
        vector_potential = vector_potential + np.asarray(induced)
    winding = np.zeros(len(triangles), dtype=int)
    for triangle_index, triangle in enumerate(triangles):
        covariant = 0.0
        flux = 0.0
        for start, end in zip(triangle, np.roll(triangle, -1)):
            edge_index, orientation = edge_lookup[(int(start), int(end))]
            line_integral = orientation * np.dot(
                vector_potential[edge_index], mesh.edge_mesh.directions[edge_index]
            )
            covariant += np.angle(
                np.conj(psi[start]) * np.exp(-1j * line_integral) * psi[end]
            )
            flux += line_integral
        winding[triangle_index] = int(np.rint((covariant + flux) / (2 * np.pi)))
    return winding, np.mean(mesh.sites[triangles], axis=1)


def _component_diagnostics(solution: tdgl.Solution, model_key: str) -> dict:
    mesh = solution.device.mesh
    weights = np.asarray(mesh.areas)
    diagnostics = {}
    fields = _component_fields(solution, model_key)
    for label, psi in fields:
        density = np.abs(psi) ** 2
        mean_density = float(np.average(density, weights=weights))
        record = {
            "mean_density": mean_density,
            "max_density": float(np.max(density)),
            "min_density": float(np.min(density)),
        }
        if mean_density >= 1e-8:
            winding, _ = gauge_covariant_winding(solution, psi)
            record.update(
                net_winding=int(np.sum(winding)),
                positive_vortices=int(np.sum(winding > 0)),
                negative_vortices=int(np.sum(winding < 0)),
            )
        else:
            record.update(
                net_winding=None,
                positive_vortices=None,
                negative_vortices=None,
            )
        diagnostics[label] = record
    if len(fields) == 2:
        psi1 = fields[0][1]
        psi2 = fields[1][1]
        valid = np.abs(psi1 * psi2) > 1e-10
        if np.any(valid):
            relative = psi2[valid] * np.conj(psi1[valid])
            phase_average = np.average(
                relative / np.maximum(np.abs(relative), np.finfo(float).eps),
                weights=weights[valid],
            )
            diagnostics["relative_phase"] = {
                "circular_mean": float(np.angle(phase_average)),
                "coherence": float(abs(phase_average)),
            }
        else:
            diagnostics["relative_phase"] = {
                "circular_mean": None,
                "coherence": None,
            }
    return diagnostics


def _plot_preview(
    solution: tdgl.Solution,
    model_key: str,
    geometry_key: str,
    reduced_field: float,
    output: Path,
) -> None:
    fields = _component_fields(solution, model_key)
    extra_relative_phase = len(fields) == 2
    columns = len(fields) + int(extra_relative_phase)
    fig, axes = plt.subplots(1, columns, figsize=(4.2 * columns, 4.0), squeeze=False)
    axes = axes[0]
    mesh = solution.device.mesh
    x, y = mesh.sites.T
    for axis, (label, psi) in zip(axes, fields):
        density = np.abs(psi) ** 2
        image = axis.tripcolor(
            x, y, mesh.elements, density, shading="gouraud", cmap="viridis"
        )
        if float(np.average(density, weights=mesh.areas)) >= 1e-8:
            winding, centers = gauge_covariant_winding(solution, psi)
            positive = winding > 0
            negative = winding < 0
            if np.any(positive):
                axis.scatter(
                    centers[positive, 0],
                    centers[positive, 1],
                    s=24,
                    facecolors="none",
                    edgecolors="white",
                    linewidths=0.9,
                )
            if np.any(negative):
                axis.scatter(
                    centers[negative, 0],
                    centers[negative, 1],
                    s=20,
                    marker="x",
                    color="red",
                    linewidths=0.8,
                )
        axis.set_title(rf"$|\psi_{{{label}}}|^2$")
        fig.colorbar(image, ax=axis, shrink=0.82)
    if extra_relative_phase:
        relative = np.angle(fields[1][1] * np.conj(fields[0][1]))
        image = axes[-1].tripcolor(
            x,
            y,
            mesh.elements,
            relative,
            shading="gouraud",
            cmap="twilight",
            vmin=-np.pi,
            vmax=np.pi,
        )
        axes[-1].set_title("relative phase")
        fig.colorbar(image, ax=axes[-1], shrink=0.82, ticks=(-np.pi, 0, np.pi))
    for axis in axes:
        axis.set_aspect("equal")
        axis.set_xlim(-4.2, 4.2)
        axis.set_ylim(-4.2, 4.2)
        axis.set_xlabel(r"$x/\xi$")
        axis.set_ylabel(r"$y/\xi$")
    fig.suptitle(
        f"{MODEL_SPECS[model_key]['label']} | {geometry_key} | "
        rf"$B_{{applied}}/B_{{c2,ref}}={reduced_field:g}$"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp.png")
    try:
        fig.savefig(temporary, dpi=140, bbox_inches="tight")
        os.replace(temporary, output)
    finally:
        plt.close(fig)
        if temporary.exists() and not temporary.is_symlink():
            temporary.unlink()


def _clean_uncommitted_point(point_dir: Path) -> None:
    """Remove only known, uncommitted products before a deterministic rerun."""
    point_dir.mkdir(parents=True, exist_ok=True)
    for path in point_dir.iterdir():
        if path.name == "metadata.json":
            continue
        if (
            path.name in {"solution.h5", "preview.png", "result.json"}
            or (path.name.startswith("solution-") and path.suffix == ".h5")
            or path.name.endswith(".tmp")
        ):
            _require_private_regular(path, "replace uncommitted point output")
            if path.exists():
                path.unlink()


def _validate_solution_mesh(solution: tdgl.Solution, expected_digest: str) -> None:
    actual = _mesh_arrays_digest(
        solution.device.mesh.sites, solution.device.mesh.elements
    )
    if actual != expected_digest:
        raise RuntimeError(f"Checkpoint mesh mismatch: {solution.path}")


def _load_committed_point(
    root: Path,
    manifest: dict,
    task: dict,
    point: dict,
    device: tdgl.Device,
    *,
    verify_checksum: bool = True,
) -> Optional[tuple[tdgl.Solution, dict]]:
    point_dir = _resolve_inside(root, point["relative_directory"])
    result_path = point_dir / "result.json"
    checkpoint = point_dir / "solution.h5"
    if not result_path.is_file():
        return None
    result = _read_json(result_path)
    if result.get("status") != "complete" or not result.get("equilibrium_reached"):
        return None
    required = {
        "manifest_signature": manifest["signature"],
        "task_signature": task["signature"],
        "point_signature": point["signature"],
        "state_id": point["state_id"],
    }
    if any(result.get(name) != value for name, value in required.items()):
        raise RuntimeError(f"Committed result identity mismatch: {result_path}")
    _validate_checkpoint_identity(checkpoint, manifest, task, point)
    if verify_checksum and _sha256_file(checkpoint) != result.get("checkpoint_sha256"):
        raise RuntimeError(f"Committed checkpoint checksum mismatch: {checkpoint}")
    solution = tdgl.Solution.from_hdf5(str(checkpoint))
    if solution.device != device:
        raise RuntimeError(f"Committed checkpoint device mismatch: {checkpoint}")
    _validate_solution_mesh(solution, point["mesh_digest"])
    if not bool(solution.tdgl_data.state.get("equilibrium_reached", False)):
        raise RuntimeError(f"Committed checkpoint is not equilibrated: {checkpoint}")
    return solution, result


def _run_point(
    root: Path,
    manifest: dict,
    task: dict,
    point: dict,
    device: tdgl.Device,
    seed_solution: Optional[tdgl.Solution],
) -> tuple[tdgl.Solution, dict]:
    point_dir = _resolve_inside(root, point["relative_directory"])
    point_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = point_dir / "metadata.json"
    expected_metadata = {
        "schema_version": POINT_SCHEMA_VERSION,
        "status": "planned",
        "manifest_signature": manifest["signature"],
        "task_signature": task["signature"],
        "point": point,
        "numerics": manifest["science"]["numerics"],
        "model_spec": manifest["science"]["models"][task["model"]],
        "field_axis": manifest["science"]["field_axis"],
        "protocol": manifest["science"]["protocol"],
    }
    if metadata_path.exists():
        if _read_json(metadata_path) != expected_metadata:
            raise RuntimeError(f"Conflicting point metadata: {metadata_path}")
    else:
        _atomic_json(metadata_path, expected_metadata)
    _clean_uncommitted_point(point_dir)
    checkpoint = point_dir / "solution.h5"
    reduced_field = float(point["reduced_field"])
    field_units = "mT"
    applied_field = reduced_field * device.Bc2.to(field_units).magnitude
    numerics = manifest["science"]["numerics"]
    options = tdgl.SolverOptions(
        solve_time=float(numerics["solve_time"]),
        dt_init=float(numerics["dt_init"]),
        dt_max=float(numerics["dt_max"]),
        adaptive=True,
        equilibrium_tolerance=float(numerics["equilibrium_tolerance"]),
        equilibrium_window=int(numerics["equilibrium_window"]),
        equilibrium_min_time=float(numerics["equilibrium_min_time"]),
        terminal_psi=None,
        include_screening=False,
        save_every=int(numerics["save_every"]),
        progress_interval=int(numerics["progress_interval"]),
        pause_on_interrupt=False,
        field_units=field_units,
        output_file=str(checkpoint),
    )
    started = _utc_now()
    solution = tdgl.solve(
        device,
        options=options,
        applied_vector_potential=tdgl.sources.ConstantField(
            applied_field,
            field_units=field_units,
            length_units=device.length_units,
        ),
        seed_solution=seed_solution,
    )
    if solution is None:
        raise RuntimeError(f"Solver produced no state for {point_dir}.")
    if Path(solution.path).resolve() != checkpoint.resolve():
        raise RuntimeError(
            "The solver versioned an output path; refusing ambiguous checkpoint "
            f"identity: {solution.path}"
        )
    _validate_solution_mesh(solution, point["mesh_digest"])
    equilibrium_reached = bool(
        solution.tdgl_data.state.get("equilibrium_reached", False)
    )
    status = "complete" if equilibrium_reached else "unconverged"
    compaction = None
    if equilibrium_reached:
        compaction = _compact_solution(checkpoint)
        solution = tdgl.Solution.from_hdf5(str(checkpoint))
    _stamp_checkpoint(checkpoint, manifest, task, point)
    diagnostics = _component_diagnostics(solution, task["model"])
    result = {
        "schema_version": POINT_SCHEMA_VERSION,
        "status": status,
        "manifest_signature": manifest["signature"],
        "task_signature": task["signature"],
        "point_signature": point["signature"],
        "state_id": point["state_id"],
        "task_id": task["task_id"],
        "point_index": point["point_index"],
        "geometry": task["geometry"],
        "model": task["model"],
        "reduced_field": reduced_field,
        "field_axis": manifest["science"]["field_axis"]["name"],
        "applied_field_mT": float(applied_field),
        "equilibrium_reached": equilibrium_reached,
        "equilibrium_error": solution.tdgl_data.state.get("equilibrium_error"),
        "equilibrium_order_parameter_error": solution.tdgl_data.state.get(
            "equilibrium_order_parameter_error"
        ),
        "actual_solve_time": solution.tdgl_data.state.get("time"),
        "accepted_steps": solution.tdgl_data.state.get("step"),
        "num_sites": int(len(solution.device.mesh.sites)),
        "mesh_digest": point["mesh_digest"],
        "checkpoint": str(Path(point["relative_directory"]) / "solution.h5"),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_compaction": compaction,
        "components": diagnostics,
        "started_utc": started,
        "completed_utc": _utc_now(),
    }
    _atomic_json(point_dir / "result.json", result)
    if not equilibrium_reached:
        raise UnconvergedPointError(
            f"State {point['state_id']} ({task['branch_id']}, "
            f"B/Bc2_ref={reduced_field:g}) reached solve_time without equilibrium."
        )
    _plot_preview(
        solution,
        task["model"],
        task["geometry"],
        reduced_field,
        point_dir / "preview.png",
    )
    return solution, result


def run_task(
    output_directory: Path,
    task_id: int,
    *,
    point_index: Optional[int] = None,
) -> dict:
    """Run a branch, or exactly one field after validating its predecessors.

    ``point_index`` is zero based.  When supplied, every earlier point must
    already be committed and equilibrated; a wave worker never silently spends
    its allocation solving a failed predecessor.  Omitting it retains the
    convenient local behavior of running the complete continuation branch.
    """
    root = Path(output_directory).expanduser().resolve()
    _invalidate_completion_marker(root / "_SUCCESS.json")
    manifest = load_manifest(root)
    task = _task_for_id(manifest, task_id)
    if point_index is not None:
        if isinstance(point_index, bool) or not isinstance(point_index, int):
            raise TypeError("point_index must be an integer or None.")
        if not 0 <= point_index < len(task["points"]):
            raise ValueError(
                f"point_index must be in 0..{len(task['points']) - 1}."
            )
    terminal_point_index = (
        len(task["points"]) - 1 if point_index is None else point_index
    )
    mesh_record = manifest["meshes"][task["geometry"]]
    sites, elements = _load_mesh(root, mesh_record)
    numerics = manifest["science"]["numerics"]
    device = build_device(
        task["geometry"],
        task["model"],
        boundary_spacing=float(numerics["boundary_spacing"]),
        mesh_sites=sites,
        mesh_elements=elements,
    )
    task_dir = _resolve_inside(root, task["relative_directory"])
    task_dir.mkdir(parents=True, exist_ok=True)
    _invalidate_completion_marker(task_dir / "_SUCCESS.json")
    task_path = task_dir / "task.json"
    task_record = {
        "manifest_signature": manifest["signature"],
        "task": task,
        "science": manifest["science"],
    }
    if task_path.exists():
        if _read_json(task_path) != task_record:
            raise RuntimeError(f"Conflicting task metadata: {task_path}")
    else:
        _atomic_json(task_path, task_record)

    seed_solution = None
    results = []
    for current_index, point in enumerate(
        task["points"][: terminal_point_index + 1]
    ):
        committed = _load_committed_point(
            root, manifest, task, point, device, verify_checksum=True
        )
        if committed is None:
            if point_index is not None and current_index < terminal_point_index:
                raise RuntimeError(
                    f"Missing committed predecessor point {current_index} for "
                    f"task {task_id}; field-wave tasks may not skip ahead."
                )
            seed_solution, result = _run_point(
                root, manifest, task, point, device, seed_solution
            )
        else:
            seed_solution, result = committed
            preview = _resolve_inside(root, point["relative_directory"]) / "preview.png"
            if not preview.is_file():
                _plot_preview(
                    seed_solution,
                    task["model"],
                    task["geometry"],
                    float(point["reduced_field"]),
                    preview,
                )
        results.append(result)
    if terminal_point_index < len(task["points"]) - 1:
        target = results[-1]
        return {
            "status": "complete",
            "scope": "point",
            "manifest_signature": manifest["signature"],
            "task_signature": task["signature"],
            "task_id": task_id,
            "branch_id": task["branch_id"],
            "point_index": terminal_point_index,
            "state_id": target["state_id"],
            "reduced_field": target["reduced_field"],
            "completed_point_count": len(results),
            "total_point_count": len(task["points"]),
            "completed_utc": _utc_now(),
        }

    success = {
        "status": "complete",
        "manifest_signature": manifest["signature"],
        "task_signature": task["signature"],
        "task_id": task_id,
        "branch_id": task["branch_id"],
        "point_count": len(results),
        "state_ids": [result["state_id"] for result in results],
        "completed_utc": _utc_now(),
    }
    _atomic_json(task_dir / "_SUCCESS.json", success)
    return success


def _validate_task_success(root: Path, manifest: dict, task: dict) -> dict:
    path = _resolve_inside(root, task["relative_directory"]) / "_SUCCESS.json"
    _require_private_regular(path, "validate task success marker")
    if not path.is_file():
        raise RuntimeError(f"Missing task success marker: {path}")
    marker = _read_json(path)
    expected = {
        "status": "complete",
        "manifest_signature": manifest["signature"],
        "task_signature": task["signature"],
        "task_id": task["task_id"],
        "point_count": len(task["points"]),
    }
    if any(marker.get(name) != value for name, value in expected.items()):
        raise RuntimeError(f"Invalid task success marker: {path}")
    return marker


def _flatten_result(result: dict, manifest: dict) -> dict:
    row = {
        key: result.get(key)
        for key in (
            "state_id",
            "task_id",
            "point_index",
            "geometry",
            "model",
            "reduced_field",
            "field_axis",
            "applied_field_mT",
            "equilibrium_reached",
            "equilibrium_error",
            "equilibrium_order_parameter_error",
            "actual_solve_time",
            "accepted_steps",
            "num_sites",
            "mesh_digest",
            "checkpoint",
            "checkpoint_sha256",
            "checkpoint_bytes",
        )
    }
    for component, values in result["components"].items():
        if component == "relative_phase":
            row["relative_phase_mean"] = values["circular_mean"]
            row["relative_phase_coherence"] = values["coherence"]
            continue
        for name, value in values.items():
            row[f"{component}_{name}"] = value
    row["model_parameters"] = json.dumps(
        manifest["science"]["models"][result["model"]]["parameters"], sort_keys=True
    )
    return row


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(_json_safe(rows))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists() and not temporary.is_symlink():
            temporary.unlink()


def _build_gallery(root: Path, manifest: dict, results: list[dict]) -> Path:
    gallery = root / "aggregate" / "gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    cards = []
    for result in results:
        preview = Path(result["checkpoint"]).parent / "preview.png"
        image_path = Path("../..") / preview
        components = result["components"]
        primary_label = _component_fields_for_key(result["model"])[0]
        primary = components[primary_label]
        winding = primary.get("net_winding")
        cards.append(
            "<article class='card'>"
            f"<a href='{html.escape(str(image_path))}'>"
            f"<img loading='lazy' src='{html.escape(str(image_path))}' "
            f"alt='state {result['state_id']}'></a>"
            f"<h3>#{result['state_id']} {html.escape(result['geometry'])} · "
            f"{html.escape(MODEL_SPECS[result['model']]['label'])}</h3>"
            f"<p>B/Bc2,ref={result['reduced_field']:g}; winding={winding}; "
            f"error={result.get('equilibrium_error')}</p></article>"
        )
    source_rows = []
    for key in MODEL_KEYS:
        provenance = manifest["science"]["models"][key]["provenance"]
        source_rows.append(
            f"<li><b>{html.escape(MODEL_SPECS[key]['label'])}</b>: "
            f"<a href='{html.escape(provenance['url'])}'>"
            f"{html.escape(provenance['citation'])}</a> — "
            f"{html.escape(provenance['note'])}</li>"
        )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vortex lattice survey</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem;background:#111;color:#eee}}
a{{color:#8cc8ff}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem}}
.card{{background:#1d1d1d;padding:.75rem;border-radius:.5rem}} img{{width:100%;height:auto;background:white}}
h1,h2{{color:white}} p,li{{line-height:1.4}} code{{color:#bfe3ff}}
</style></head><body>
<h1>Finite-film vortex-structure survey</h1>
<p>{manifest['state_count']} converged states; protocol:
<code>{html.escape(manifest['science']['protocol']['name'])}</code>. Field axis:
<code>{html.escape(manifest['science']['field_axis']['name'])}</code>.</p>
<p>{html.escape(manifest['science']['field_axis']['normalization_caveat'])}</p>
<h2>Parameter sources</h2><ul>{''.join(source_rows)}</ul>
<h2>States</h2><div class="grid">{''.join(cards)}</div>
</body></html>
"""
    index = gallery / "index.html"
    _atomic_text(index, document)
    return index


def _component_fields_for_key(model_key: str) -> tuple[str, ...]:
    if model_key == "s":
        return ("s",)
    if model_key == "s_plus_d":
        return ("d", "s")
    if model_key == "d_plus_d_prime":
        return ("d", "d_prime")
    if model_key == "s_plus_s":
        return ("s1", "s2")
    raise ValueError(model_key)


def _plot_vortex_counts(root: Path, results: list[dict]) -> Path:
    fig, axes = plt.subplots(
        len(MODEL_KEYS), len(GEOMETRY_KEYS), figsize=(14, 11), sharex=True
    )
    for model_index, model_key in enumerate(MODEL_KEYS):
        primary = _component_fields_for_key(model_key)[0]
        for geometry_index, geometry_key in enumerate(GEOMETRY_KEYS):
            axis = axes[model_index, geometry_index]
            selected = [
                result
                for result in results
                if result["model"] == model_key and result["geometry"] == geometry_key
            ]
            fields = [result["reduced_field"] for result in selected]
            winding = [
                result["components"][primary].get("net_winding") for result in selected
            ]
            axis.plot(
                fields,
                [np.nan if value is None else value for value in winding],
                marker="o",
                linewidth=1.2,
            )
            if model_index == 0:
                axis.set_title(geometry_key)
            if geometry_index == 0:
                axis.set_ylabel(MODEL_SPECS[model_key]["label"] + "\nnet winding")
            if model_index == len(MODEL_KEYS) - 1:
                axis.set_xlabel(r"$B_{applied}/B_{c2,ref}$")
            axis.grid(alpha=0.25)
    fig.suptitle("Gauge-covariant primary-component vortex count")
    output = root / "aggregate" / "vortex_counts.png"
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp.png")
    try:
        fig.savefig(temporary, dpi=180, bbox_inches="tight")
        os.replace(temporary, output)
    finally:
        plt.close(fig)
        if temporary.exists() and not temporary.is_symlink():
            temporary.unlink()
    return output


def aggregate_run(output_directory: Path, *, skip_plots: bool = False) -> dict:
    """Strictly validate every equilibrium and publish survey-level products."""
    root = Path(output_directory).expanduser().resolve()
    _invalidate_completion_marker(root / "_SUCCESS.json")
    manifest = load_manifest(root)
    results = []
    for task in manifest["tasks"]:
        _validate_task_success(root, manifest, task)
        sites, elements = _load_mesh(root, manifest["meshes"][task["geometry"]])
        device = build_device(
            task["geometry"],
            task["model"],
            boundary_spacing=float(manifest["science"]["numerics"]["boundary_spacing"]),
            mesh_sites=sites,
            mesh_elements=elements,
        )
        for point in task["points"]:
            committed = _load_committed_point(
                root, manifest, task, point, device, verify_checksum=True
            )
            if committed is None:
                raise RuntimeError(
                    f"Missing or unconverged state {point['state_id']} in task "
                    f"{task['task_id']}."
                )
            _, result = committed
            results.append(result)
    results.sort(key=lambda result: result["state_id"])
    if [result["state_id"] for result in results] != list(
        range(1, manifest["state_count"] + 1)
    ):
        raise RuntimeError("Aggregated state IDs are incomplete or duplicated.")
    aggregate = root / "aggregate"
    aggregate.mkdir(parents=True, exist_ok=True)
    _atomic_json(aggregate / "states.json", results)
    _write_csv(
        aggregate / "states.csv",
        [_flatten_result(result, manifest) for result in results],
    )
    products = {
        "states_json": "aggregate/states.json",
        "states_csv": "aggregate/states.csv",
    }
    if not skip_plots:
        gallery = _build_gallery(root, manifest, results)
        counts = _plot_vortex_counts(root, results)
        products.update(
            gallery=str(gallery.relative_to(root)),
            vortex_counts=str(counts.relative_to(root)),
        )
    status = {
        "status": "complete",
        "manifest_signature": manifest["signature"],
        "preset": manifest["science"]["preset"],
        "task_count": manifest["task_count"],
        "state_count": len(results),
        "equilibrium_count": sum(
            bool(result["equilibrium_reached"]) for result in results
        ),
        "products": products,
        "completed_utc": _utc_now(),
    }
    _atomic_json(aggregate / "status.json", status)
    _atomic_json(root / "_SUCCESS.json", status)
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    environment_parser = subparsers.add_parser(
        "environment", help="write or verify a dependency/source fingerprint"
    )
    environment_parser.add_argument("--output", required=True, type=Path)
    environment_parser.add_argument("--source-digest", required=True)
    environment_parser.add_argument("--check", action="store_true")

    plan_parser = subparsers.add_parser(
        "plan", help="create the deterministic mesh and continuation manifest"
    )
    plan_parser.add_argument("--output-directory", required=True, type=Path)
    plan_parser.add_argument("--preset", choices=tuple(PRESETS), default="survey")
    plan_parser.add_argument(
        "--fields",
        type=parse_fields,
        help=(
            "Strictly increasing comma-separated B/Bc2_reference values in [0,2.5]. "
            "The survey default has sixteen values and creates 256 states."
        ),
    )
    plan_parser.add_argument(
        "--source-digest",
        default=os.environ.get("TDGL_SOURCE_DIGEST", "local-unfrozen-source"),
    )
    plan_parser.add_argument("--mesh-spacing", type=float)
    plan_parser.add_argument("--solve-time", type=float)
    plan_parser.add_argument("--equilibrium-tolerance", type=float)

    task_parser = subparsers.add_parser(
        "run-task", help="run a geometry/model branch or one field-wave point"
    )
    task_parser.add_argument("--output-directory", required=True, type=Path)
    task_parser.add_argument("--task-id", required=True, type=int)
    task_parser.add_argument(
        "--point-index",
        type=int,
        help=(
            "Run exactly this zero-based field index after validating every "
            "committed predecessor; omit to run the complete branch."
        ),
    )

    aggregate_parser = subparsers.add_parser(
        "aggregate", help="validate all equilibria and create summaries/gallery"
    )
    aggregate_parser.add_argument("--output-directory", required=True, type=Path)
    aggregate_parser.add_argument("--skip-plots", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "environment":
        record = environment_command(
            args.output, args.source_digest, check=bool(args.check)
        )
        print(json.dumps(record, indent=2, sort_keys=True))
        return 0
    if args.command == "plan":
        manifest = plan_run(
            args.output_directory,
            preset=args.preset,
            fields=args.fields,
            source_digest=args.source_digest,
            mesh_spacing=args.mesh_spacing,
            solve_time=args.solve_time,
            equilibrium_tolerance=args.equilibrium_tolerance,
        )
        print(
            f"Planned {manifest['state_count']} states in {manifest['task_count']} "
            f"parallel continuation tasks at {Path(args.output_directory).resolve()}."
        )
        return 0
    if args.command == "run-task":
        try:
            result = run_task(
                args.output_directory,
                args.task_id,
                point_index=args.point_index,
            )
        except UnconvergedPointError as exc:
            print(str(exc), file=sys.stderr)
            return 75
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "aggregate":
        status = aggregate_run(args.output_directory, skip_plots=args.skip_plots)
        print(json.dumps(status, indent=2, sort_keys=True))
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
