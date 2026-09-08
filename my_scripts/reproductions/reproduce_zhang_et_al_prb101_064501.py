"""Reproduce Zhang et al., Phys. Rev. B 101, 064501 (2020).

The paper studies vortex lattices, skyrmionic chains, and skyrmion lattices
in an s+id Ginzburg--Landau model.  This driver uses the repository's
magnetic-periodic backend, the paper's fixed area Omega=1024 xi^2, and an
integer fixed-flux sector.  Production calculations are intentionally split
into independent continuation branches suitable for Hoffman2 UGE arrays.

Planning is deterministic and does not run a solver::

    python my_scripts/reproductions/reproduce_zhang_et_al_prb101_064501.py \
        plan --preset paper --output-directory results/zhang-2020 \
        --max-tasks 256

UGE task IDs are one based::

    python my_scripts/reproductions/reproduce_zhang_et_al_prb101_064501.py \
        run-task --output-directory results/zhang-2020 --task-id "$SGE_TASK_ID"

After every array task has succeeded::

    python my_scripts/reproductions/reproduce_zhang_et_al_prb101_064501.py \
        aggregate --output-directory results/zhang-2020

``run-shard`` is also available for fixed scheduler arrays.  All paths stored
in the manifest are relative to the selected output directory, so a planned
run can be staged through node-local scratch.  Every numerical point stores
input metadata, a final-state-only HDF5 checkpoint, and a JSON result.  The
plan enforces a default 15 GB campaign budget, and aggregation audits actual
storage before success.  Task completion and failure markers are atomic.

The source paper specifies a static gradient descent, not physical kinetic
coefficients.  Consequently ``relaxation_s=1`` and ``beta_em=1`` set only the
artificial relaxation clock and do not alter stationary free-energy minima.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import signal
import shutil
import stat
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import h5py
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import tdgl  # noqa: E402

PAPER_ID = "PhysRevB.101.064501"
PAPER_TITLE = "Skyrmionic chains and lattices in s+id superconductors"
MANIFEST_NAME = "zhang_2020_manifest.json"
MANIFEST_SCHEMA_VERSION = 2
TASK_SCHEMA_VERSION = 1
CELL_AREA = 1024.0
PAPER_KAPPA = 4.0
PAPER_GRID_SPACING = 0.1
DEFAULT_RELAXATION_S = 1.0
DEFAULT_BETA_EM = 1.0
DEFAULT_STORAGE_BUDGET_GB = 15.0
DEFAULT_RESTART_INTERVAL_SECONDS = 900.0
MAX_UGE_TASKS = 256
SEED_FAMILIES = ("composite", "chain", "split_core", "skyrmion", "random")

# Each saved s+id frame contains two complex site fields, three real link
# fields (A, supercurrent, and normal current), and one real site field.
FRAME_BYTES_PER_SITE = 2 * 16 + 3 * 2 * 8 + 8
HDF5_ESTIMATE_FACTOR = 1.20
HDF5_FILE_OVERHEAD_BYTES = 256 * 1024
NON_CHECKPOINT_RESERVE_BYTES = 1_000_000_000
CHECKPOINT_IDENTITY_ATTRIBUTES = {
    "manifest_signature": "reproduction_manifest_signature",
    "point_signature": "reproduction_point_signature",
    "branch_id": "reproduction_branch_id",
    "point_index": "reproduction_point_index",
}


@dataclass(frozen=True)
class ReproductionPreset:
    """Numerical controls and aspect-ratio sampling for one fidelity tier."""

    h: float
    dt: float
    solve_time: float
    equilibrium_tolerance: Optional[float]
    equilibrium_window: int
    equilibrium_min_time: float
    save_every: int
    aspect_ratios: tuple[float, ...]
    random_seeds: int


PRESETS = {
    "smoke": ReproductionPreset(
        h=8.0,
        dt=1e-3,
        solve_time=2e-3,
        equilibrium_tolerance=None,
        equilibrium_window=2,
        equilibrium_min_time=0.0,
        save_every=1_000_000_000,
        aspect_ratios=(1.0, 2.0, 3.0),
        random_seeds=1,
    ),
    "quick": ReproductionPreset(
        h=1.0,
        dt=1e-3,
        solve_time=20.0,
        equilibrium_tolerance=1e-4,
        equilibrium_window=250,
        equilibrium_min_time=2.0,
        save_every=1_000_000_000,
        aspect_ratios=(1.0, 1.25, 1.5, 1.8, 2.0, 2.25, 2.5, 2.75, 3.0),
        random_seeds=2,
    ),
    "paper": ReproductionPreset(
        h=PAPER_GRID_SPACING,
        dt=1e-3,
        solve_time=500.0,
        equilibrium_tolerance=1e-6,
        equilibrium_window=2000,
        equilibrium_min_time=25.0,
        save_every=1_000_000_000,
        aspect_ratios=tuple(round(1.0 + 0.1 * index, 10) for index in range(21)),
        # Together with the 22 structured branches, these independent
        # metastable starts fill a 256-way Hoffman2 array.  Each random start
        # targets one aspect ratio, cycling evenly over the paper's scan.
        random_seeds=234,
    ),
}


@dataclass(frozen=True)
class SeedFields:
    """Order parameters and periodic vector-potential correction for a seed."""

    psi_s: np.ndarray
    psi_d: np.ndarray
    vector_potential: np.ndarray


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_default(value: Any):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot encode {type(value).__name__} as JSON.")


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, default=_json_default)
        stream.write("\n")
    temporary.replace(path)


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object in {path}.")
    return value


def _digest(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=_json_default
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _finite_or_none(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def paper_model(
    alpha_s: float,
    *,
    relaxation_s: float = DEFAULT_RELAXATION_S,
    beta_em: float = DEFAULT_BETA_EM,
) -> tdgl.SPlusDModel:
    """Return the exact Eq. (1) coefficient mapping.

    ``relaxation_s`` and ``beta_em`` are static-minimization clock choices;
    neither appears in Eq. (1) or changes an equilibrium minimum.
    """
    if not math.isfinite(alpha_s):
        raise ValueError("alpha_s must be finite.")
    if not math.isfinite(relaxation_s) or relaxation_s <= 0:
        raise ValueError("relaxation_s must be finite and positive.")
    if not math.isfinite(beta_em) or beta_em <= 0:
        raise ValueError("beta_em must be finite and positive.")
    model = tdgl.SPlusDModel(
        eta_s=2.0,
        eta_v=-1.0,
        nu=2.0 * alpha_s,
        tau1=8.0 / 3.0,
        tau3=16.0 / 3.0,
        tau4=4.0 / 3.0,
        relaxation_s=relaxation_s,
        beta_em=beta_em,
    )
    model.validate()
    return model


def table_i_homogeneous_state(
    alpha_s: float, chirality: int = 1
) -> tuple[complex, complex]:
    """Return Table-I ``(psi_s, psi_d)`` in the paper's spinor order."""
    if not math.isfinite(alpha_s):
        raise ValueError("alpha_s must be finite.")
    if chirality not in (-1, 1):
        raise ValueError("chirality must be +1 or -1.")
    if alpha_s <= 2.0 / 3.0:
        return 0.0j, 1.0 + 0.0j
    if alpha_s < 1.0:
        density_s = (9.0 * alpha_s - 6.0) / 4.0
        density_d = 3.0 * (1.0 - alpha_s)
        return 1j * chirality * math.sqrt(density_s), math.sqrt(density_d) + 0j
    # The pure-s continuation meets the mixed row continuously at alpha_s=1.
    return math.sqrt(3.0 * alpha_s / 4.0) + 0j, 0.0j


def table_i_row(alpha_s: float, chirality: int = 1) -> dict:
    """Return a JSON-safe representation of the homogeneous ground state."""
    psi_s, psi_d = table_i_homogeneous_state(alpha_s, chirality)
    if alpha_s <= 2.0 / 3.0:
        phase = "pure_d"
        relative_phase = None
    elif alpha_s < 1.0:
        phase = "s_plus_id"
        relative_phase = chirality * math.pi / 2.0
    else:
        phase = "pure_s"
        relative_phase = None
    return {
        "alpha_s": float(alpha_s),
        "phase": phase,
        "density_s": float(abs(psi_s) ** 2),
        "density_d": float(abs(psi_d) ** 2),
        "relative_phase": relative_phase,
        "chirality": int(chirality),
    }


def cell_lengths(aspect_ratio: float, area: float = CELL_AREA) -> tuple[float, float]:
    """Return ``(Lx,Ly)`` with ``Lx/Ly=aspect_ratio`` and fixed area."""
    if not math.isfinite(aspect_ratio) or aspect_ratio <= 0:
        raise ValueError("aspect_ratio must be finite and positive.")
    if not math.isfinite(area) or area <= 0:
        raise ValueError("area must be finite and positive.")
    return math.sqrt(area * aspect_ratio), math.sqrt(area / aspect_ratio)


def grid_shape(lengths: Sequence[float], h: float) -> tuple[int, int]:
    """Return endpoint-excluded ``(ny,nx)`` nearest the requested spacing."""
    if len(lengths) != 2:
        raise ValueError("lengths must contain Lx and Ly.")
    if not math.isfinite(h) or h <= 0:
        raise ValueError("h must be finite and positive.")
    length_x, length_y = (float(value) for value in lengths)
    return max(3, int(round(length_y / h))), max(3, int(round(length_x / h)))


def build_paper_cell(
    alpha_s: float,
    flux_quanta: int,
    aspect_ratio: float,
    *,
    h: float = PAPER_GRID_SPACING,
    kappa: float = PAPER_KAPPA,
) -> tdgl.MagneticPeriodicCell:
    """Construct the paper's centered fixed-area rectangular torus."""
    if isinstance(flux_quanta, bool) or not isinstance(flux_quanta, int):
        raise TypeError("flux_quanta must be an integer.")
    if flux_quanta < 0:
        raise ValueError("flux_quanta must be nonnegative.")
    if not math.isfinite(kappa) or kappa <= 0:
        raise ValueError("kappa must be finite and positive.")
    lengths = cell_lengths(aspect_ratio)
    layer = tdgl.Layer(
        coherence_length=1.0,
        london_lambda=kappa,
        thickness=1.0,
        model=paper_model(alpha_s),
    )
    return tdgl.MagneticPeriodicCell(
        layer=layer,
        lengths=lengths,
        shape=grid_shape(lengths, h),
        flux_quanta=flux_quanta,
        origin=(-lengths[0] / 2.0, -lengths[1] / 2.0),
        length_units="xi",
        name="zhang_2020_fixed_area_cell",
    )


def _ordered_unique(values: Iterable[float]) -> tuple[float, ...]:
    result: list[float] = []
    for value in values:
        number = float(value)
        if not any(math.isclose(number, old, abs_tol=1e-12) for old in result):
            result.append(number)
    return tuple(result)


def _aspect_path(
    values: Sequence[float], stop: Optional[float] = None
) -> tuple[float, ...]:
    selected = [value for value in values if stop is None or value <= stop + 1e-12]
    if stop is not None:
        selected.append(stop)
    return _ordered_unique(selected)


def _branch(
    ordinal: int,
    *,
    figures: Sequence[str],
    label: str,
    alpha_s: Optional[float] = None,
    flux_quanta: Optional[int] = None,
    seed_family: Optional[str] = None,
    seed_index: int = 0,
    aspect_ratios: Sequence[float] = (),
    scan_direction: str = "forward",
    kappa: float = PAPER_KAPPA,
    include_screening: bool = True,
    kind: str = "relaxation",
    alpha_values: Sequence[float] = (),
) -> dict:
    core = {
        "kind": kind,
        "figures": list(figures),
        "label": label,
        "alpha_s": alpha_s,
        "flux_quanta": flux_quanta,
        "seed_family": seed_family,
        "seed_index": int(seed_index),
        "chirality": 1,
        "aspect_ratios": [float(value) for value in aspect_ratios],
        "scan_direction": scan_direction,
        "kappa": float(kappa),
        "include_screening": bool(include_screening),
        "alpha_values": [float(value) for value in alpha_values],
    }
    slug = label.lower().replace("_", "-").replace(" ", "-")[:34]
    core["branch_id"] = f"b{ordinal:03d}-{slug}-{_digest(core)[:8]}"
    return core


def generate_branches(preset: Union[str, ReproductionPreset]) -> list[dict]:
    """Generate deterministic continuation branches targeting Figs. 2--7."""
    if isinstance(preset, str):
        try:
            controls = PRESETS[preset]
            preset_name = preset
        except KeyError as exc:
            raise ValueError(f"Unknown preset {preset!r}.") from exc
    else:
        controls = preset
        preset_name = next(
            (name for name, value in PRESETS.items() if value == preset), "custom"
        )
    scan = controls.aspect_ratios
    specifications: list[dict] = []

    def add(**kwargs):
        specifications.append(_branch(len(specifications) + 1, **kwargs))

    add(
        figures=("control_table_i",),
        label="table_i_homogeneous",
        kind="analytic_control",
        alpha_values=(0.5, 2 / 3, 0.67, 0.71, 6 / 7, 0.86, 1.0, 1.1),
    )
    add(
        figures=("figure_2",),
        label="fig2_m1",
        alpha_s=0.67,
        flux_quanta=1,
        seed_family="composite",
        aspect_ratios=(1.0,),
    )
    add(
        figures=("figure_2",),
        label="fig2_m2_square",
        alpha_s=0.67,
        flux_quanta=2,
        seed_family="composite",
        aspect_ratios=(1.0,),
    )
    add(
        figures=("figure_3",),
        label="fig3_m1",
        alpha_s=0.71,
        flux_quanta=1,
        seed_family="composite",
        aspect_ratios=(1.0,),
    )
    add(
        figures=("figure_3",),
        label="fig3_m2_dimer",
        alpha_s=0.71,
        flux_quanta=2,
        seed_family="chain",
        aspect_ratios=(1.0,),
    )
    add(
        figures=("figure_3",),
        label="fig3_m3_chain",
        alpha_s=0.71,
        flux_quanta=3,
        seed_family="chain",
        aspect_ratios=(1.0,),
    )
    add(
        figures=("figure_3",),
        label="fig3_m3_terminated",
        alpha_s=0.71,
        flux_quanta=3,
        seed_family="chain",
        aspect_ratios=_aspect_path(scan, 1.8),
    )

    for family in ("composite", "split_core", "chain", "skyrmion"):
        add(
            figures=("figure_4",),
            label=f"fig4_m8_{family}",
            alpha_s=0.71,
            flux_quanta=8,
            seed_family=family,
            aspect_ratios=scan,
        )
    if preset_name != "smoke":
        add(
            figures=("figure_4",),
            label="fig4_m8_chain_reverse",
            alpha_s=0.71,
            flux_quanta=8,
            seed_family="chain",
            aspect_ratios=tuple(reversed(scan)),
            scan_direction="reverse",
        )

    add(
        figures=("figure_5",),
        label="fig5_m1",
        alpha_s=0.86,
        flux_quanta=1,
        seed_family="composite",
        aspect_ratios=(1.0,),
    )
    add(
        figures=("figure_5", "figure_6"),
        label="fig5_fig6_q2",
        alpha_s=0.86,
        flux_quanta=2,
        seed_family="skyrmion",
        aspect_ratios=(1.0,),
    )
    add(
        figures=("figure_5",),
        label="fig5_m4_lattice",
        alpha_s=0.86,
        flux_quanta=4,
        seed_family="skyrmion",
        aspect_ratios=_aspect_path(scan, 1.5),
    )

    for family in ("composite", "split_core", "chain", "skyrmion"):
        add(
            figures=("figure_7",),
            label=f"fig7_m16_{family}",
            alpha_s=0.86,
            flux_quanta=16,
            seed_family=family,
            aspect_ratios=scan,
        )
    for seed_index in range(controls.random_seeds):
        random_aspects = (
            (scan[seed_index % len(scan)],) if preset_name == "paper" else scan
        )
        add(
            figures=("figure_7",),
            label=f"fig7_m16_random_{seed_index:02d}",
            alpha_s=0.86,
            flux_quanta=16,
            seed_family="random",
            seed_index=seed_index,
            aspect_ratios=random_aspects,
        )
    if preset_name != "smoke":
        add(
            figures=("figure_7",),
            label="fig7_m16_skyrmion_reverse",
            alpha_s=0.86,
            flux_quanta=16,
            seed_family="skyrmion",
            aspect_ratios=tuple(reversed(scan)),
            scan_direction="reverse",
        )

    control_aspects = scan[: min(3, len(scan))]
    add(
        figures=("control_kappa_2",),
        label="control_kappa2",
        alpha_s=0.71,
        flux_quanta=8,
        seed_family="chain",
        aspect_ratios=control_aspects,
        kappa=2.0,
    )
    add(
        figures=("control_kappa_infinity",),
        label="control_kappa_infinity",
        alpha_s=0.86,
        flux_quanta=4,
        seed_family="skyrmion",
        aspect_ratios=control_aspects,
        include_screening=False,
    )
    return specifications


def resolved_numerics(preset: str, overrides: Optional[dict[str, Any]] = None) -> dict:
    """Return validated numerical settings after optional CLI overrides."""
    try:
        values = asdict(PRESETS[preset])
    except KeyError as exc:
        raise ValueError(f"Unknown preset {preset!r}.") from exc
    values.pop("aspect_ratios")
    values.pop("random_seeds")
    for key, value in (overrides or {}).items():
        if value is not None:
            if key not in values:
                raise ValueError(f"Unknown numerical override {key!r}.")
            values[key] = value
    if values["h"] <= 0 or values["dt"] <= 0 or values["solve_time"] <= 0:
        raise ValueError("h, dt, and solve_time must be positive.")
    if (
        values["equilibrium_tolerance"] is not None
        and values["equilibrium_tolerance"] <= 0
    ):
        raise ValueError("equilibrium_tolerance must be positive or None.")
    for key in ("equilibrium_window", "save_every"):
        values[key] = int(values[key])
        if values[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    if values["equilibrium_min_time"] < 0:
        raise ValueError("equilibrium_min_time must be nonnegative.")
    return values


def _estimated_hdf5_bytes(frame_bytes: int, frame_count: int) -> int:
    """Conservatively estimate one uncompressed checkpoint's on-disk size."""
    return int(
        math.ceil(frame_bytes * frame_count * HDF5_ESTIMATE_FACTOR)
        + HDF5_FILE_OVERHEAD_BYTES
    )


def estimate_manifest_storage(
    branches: Sequence[dict],
    tasks: Sequence[dict],
    numerics: dict,
    *,
    budget_gb: float = DEFAULT_STORAGE_BUDGET_GB,
) -> dict:
    """Estimate shared result storage for the planned checkpoint policy.

    Completed checkpoints are compacted to their final frame.  The peak also
    reserves one uncompressed in-flight checkpoint per UGE task, as can occur
    when every interrupted task synchronizes its current point before resume.
    """
    if not math.isfinite(budget_gb) or budget_gb <= 0:
        raise ValueError("storage budget must be finite and positive.")

    point_frames: dict[str, list[int]] = {}
    for branch in branches:
        if branch["kind"] != "relaxation":
            point_frames[branch["branch_id"]] = []
            continue
        values = []
        for aspect_ratio in branch["aspect_ratios"]:
            shape = grid_shape(cell_lengths(float(aspect_ratio)), float(numerics["h"]))
            values.append(FRAME_BYTES_PER_SITE * int(np.prod(shape)))
        point_frames[branch["branch_id"]] = values

    final_checkpoint_bytes = sum(
        _estimated_hdf5_bytes(frame_bytes, 1)
        for values in point_frames.values()
        for frame_bytes in values
    )
    maximum_steps = int(
        math.ceil(float(numerics["solve_time"]) / float(numerics["dt"]))
    )
    # Initial + final, plus a conservative extra slot for every periodic save.
    maximum_inflight_frames = 2 + maximum_steps // int(numerics["save_every"])
    in_flight_reserve_bytes = 0
    transfer_staging_reserve_bytes = 0
    for task in tasks:
        candidates = [
            frame_bytes
            for branch_id in task["branch_ids"]
            for frame_bytes in point_frames[branch_id]
        ]
        if candidates:
            frame_bytes = max(candidates)
            in_flight_bytes = _estimated_hdf5_bytes(
                frame_bytes, maximum_inflight_frames
            )
            in_flight_reserve_bytes += in_flight_bytes
            # An emergency rsync can stage a replacement beside the old
            # shared partial before atomically renaming it. The final estimate
            # already counts one retained frame for this numerical point.
            transfer_staging_reserve_bytes += in_flight_bytes - (
                _estimated_hdf5_bytes(frame_bytes, 1)
            )

    budget_bytes = int(budget_gb * 1_000_000_000)
    estimated_peak_bytes = (
        final_checkpoint_bytes
        + in_flight_reserve_bytes
        + transfer_staging_reserve_bytes
        + NON_CHECKPOINT_RESERVE_BYTES
    )
    return {
        "budget_gb": float(budget_gb),
        "budget_bytes": budget_bytes,
        "within_budget": estimated_peak_bytes <= budget_bytes,
        "checkpoint_policy": "one final frame per completed numerical point",
        "incomplete_policy": "discard an incomplete point before its replacement",
        "frame_bytes_per_site": FRAME_BYTES_PER_SITE,
        "numerical_point_count": sum(map(len, point_frames.values())),
        "maximum_inflight_frames_per_task": maximum_inflight_frames,
        "estimated_final_checkpoint_bytes": final_checkpoint_bytes,
        "estimated_in_flight_reserve_bytes": in_flight_reserve_bytes,
        "estimated_transfer_staging_reserve_bytes": transfer_staging_reserve_bytes,
        "non_checkpoint_reserve_bytes": NON_CHECKPOINT_RESERVE_BYTES,
        "estimated_peak_bytes": estimated_peak_bytes,
        "estimated_peak_gb": estimated_peak_bytes / 1_000_000_000,
    }


def build_task_manifest(
    preset: str,
    *,
    max_tasks: Optional[int] = None,
    numerics_overrides: Optional[dict[str, Any]] = None,
    storage_budget_gb: float = DEFAULT_STORAGE_BUDGET_GB,
) -> dict:
    """Build a deterministic manifest; ``max_tasks`` means exact UGE shards."""
    branches = generate_branches(preset)
    task_count = len(branches) if max_tasks is None else int(max_tasks)
    if not 1 <= task_count <= MAX_UGE_TASKS:
        raise ValueError(f"max_tasks must lie in 1..{MAX_UGE_TASKS}.")
    tasks = []
    for task_id in range(1, task_count + 1):
        assigned = [
            branch["branch_id"]
            for index, branch in enumerate(branches)
            if index % task_count == task_id - 1
        ]
        tasks.append(
            {
                "task_id": task_id,
                "branch_ids": assigned,
                "relative_directory": f"tasks/task-{task_id:04d}-shard",
            }
        )
    numerics = resolved_numerics(preset, numerics_overrides)
    storage = estimate_manifest_storage(
        branches, tasks, numerics, budget_gb=storage_budget_gb
    )
    if not storage["within_budget"]:
        raise ValueError(
            "Estimated Zhang output peak "
            f"({storage['estimated_peak_gb']:.2f} GB) exceeds the "
            f"{storage['budget_gb']:.2f} GB storage budget."
        )
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "paper": {"id": PAPER_ID, "title": PAPER_TITLE},
        "preset": preset,
        "cell": {"area": CELL_AREA, "paper_h": PAPER_GRID_SPACING},
        "model": {
            "type": "SPlusDModel",
            "eta_s": 2.0,
            "eta_v": -1.0,
            "nu": "2 * alpha_s",
            "tau1": 8.0 / 3.0,
            "tau3": 16.0 / 3.0,
            "tau4": 4.0 / 3.0,
            "relaxation_s": DEFAULT_RELAXATION_S,
            "beta_em": DEFAULT_BETA_EM,
            "kinetic_note": "artificial static-relaxation clock only",
        },
        "numerics": numerics,
        "storage": storage,
        "scientific_branch_count": len(branches),
        "task_count": task_count,
        "uge": {"index_base": 1, "task_range": f"1-{task_count}", "max_tasks": 256},
        "branches": branches,
        "tasks": tasks,
    }
    manifest = {**payload, "signature": _digest(payload), "created_utc": _utc_now()}
    return manifest


def _manifest_payload(manifest: dict) -> dict:
    return {
        key: value
        for key, value in manifest.items()
        if key not in {"signature", "created_utc"}
    }


def validate_manifest(manifest: dict) -> None:
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise RuntimeError("Unsupported Zhang reproduction manifest schema.")
    expected = _digest(_manifest_payload(manifest))
    if manifest.get("signature") != expected:
        raise RuntimeError("Manifest signature does not match its contents.")
    if manifest.get("task_count") != len(manifest.get("tasks", [])):
        raise RuntimeError("Manifest task_count is inconsistent.")


def plan_run(
    output_directory: Union[str, os.PathLike],
    *,
    preset: str,
    max_tasks: Optional[int] = None,
    numerics_overrides: Optional[dict[str, Any]] = None,
    storage_budget_gb: float = DEFAULT_STORAGE_BUDGET_GB,
) -> dict:
    """Write or idempotently validate a complete relative-path run plan."""
    root = Path(output_directory).expanduser().resolve()
    manifest = build_task_manifest(
        preset,
        max_tasks=max_tasks,
        numerics_overrides=numerics_overrides,
        storage_budget_gb=storage_budget_gb,
    )
    manifest_path = root / MANIFEST_NAME
    if manifest_path.exists():
        existing = _read_json(manifest_path)
        validate_manifest(existing)
        if existing["signature"] != manifest["signature"]:
            raise RuntimeError(
                f"Existing plan {manifest_path} is incompatible with this request."
            )
        manifest = existing
    else:
        if root.exists():
            unexpected = [path.name for path in root.iterdir() if path.name != "logs"]
            if unexpected:
                raise RuntimeError(
                    f"Output directory {root} is nonempty but has no manifest: "
                    + ", ".join(sorted(unexpected))
                )
        root.mkdir(parents=True, exist_ok=True)
        _atomic_json(manifest_path, manifest)

    branches = {branch["branch_id"]: branch for branch in manifest["branches"]}
    for task in manifest["tasks"]:
        task_dir = root / task["relative_directory"]
        _validate_output_directory_path(task_dir, root)
        task_spec = {
            "schema_version": TASK_SCHEMA_VERSION,
            "manifest_signature": manifest["signature"],
            **task,
            "branches": [branches[branch_id] for branch_id in task["branch_ids"]],
        }
        path = task_dir / "task.json"
        if path.exists() and _read_json(path) != task_spec:
            raise RuntimeError(f"Existing task specification is incompatible: {path}")
        if not path.exists():
            _atomic_json(path, task_spec)
    summary = {
        "manifest": MANIFEST_NAME,
        "signature": manifest["signature"],
        "task_count": manifest["task_count"],
        "scientific_branch_count": manifest["scientific_branch_count"],
        "uge_task_range": manifest["uge"]["task_range"],
        "storage": manifest["storage"],
    }
    _atomic_json(root / "plan_summary.json", summary)
    return summary


def _stable_rng(*parts: Any) -> np.random.Generator:
    seed = int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little")
    return np.random.default_rng(seed)


def _lattice_centers(count: int) -> np.ndarray:
    columns = max(1, int(math.ceil(math.sqrt(count))))
    rows = max(1, int(math.ceil(count / columns)))
    centers = []
    for index in range(count):
        column, row = index % columns, index // columns
        centers.append(((column + 0.5) / columns - 0.5, (row + 0.5) / rows - 0.5))
    return 0.72 * np.asarray(centers, dtype=float)


def _component_centers(
    cell: tdgl.MagneticPeriodicCell,
    family: str,
    count: int,
    seed_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    if family not in SEED_FAMILIES:
        raise ValueError(f"Unknown seed family {family!r}.")
    if count == 0:
        empty = np.empty((0, 2), dtype=float)
        return empty, empty
    length_x, length_y = cell.dimensionless_lengths
    base = _lattice_centers(count)
    if family == "random":
        rng = _stable_rng(PAPER_ID, family, count, seed_index)
        d_fraction = rng.uniform(-0.38, 0.38, size=(count, 2))
        s_fraction = rng.uniform(-0.38, 0.38, size=(count, 2))
    elif family == "chain":
        x = (np.arange(count) + 0.5) / count - 0.5
        base = np.column_stack((0.78 * x, 0.04 * (-1.0) ** np.arange(count)))
        offset = np.array([0.0, 0.045])
        d_fraction, s_fraction = base - offset, base + offset
    elif family == "split_core":
        signs = (-1.0) ** np.arange(count)
        offset = 0.045 * np.column_stack((signs, -signs))
        d_fraction, s_fraction = base - offset, base + offset
    elif family == "skyrmion" and count == 2:
        radius = 0.075
        d_fraction = radius * np.array([[-1.0, -1.0], [1.0, 1.0]])
        s_fraction = radius * np.array([[-1.0, 1.0], [1.0, -1.0]])
    elif family == "skyrmion":
        signs = (-1.0) ** np.arange(count)
        offset = 0.055 * np.column_stack((signs, signs))
        d_fraction = base - offset
        s_fraction = base + np.column_stack((-offset[:, 1], offset[:, 0]))
    else:
        d_fraction = base
        s_fraction = base.copy()
    scale = np.array([length_x, length_y])
    # The irrational grid-scale offset prevents a vortex center from landing
    # exactly on a cell-centered site while remaining deterministic.
    avoid_site = np.array([0.173 * cell.hx, 0.271 * cell.hy])
    return d_fraction * scale + avoid_site, s_fraction * scale + avoid_site


def _vortex_field(
    cell: tdgl.MagneticPeriodicCell,
    centers: np.ndarray,
    bulk: complex,
    *,
    core_radius: float = math.sqrt(2.0),
) -> np.ndarray:
    sites = cell.site_grid
    phase = np.ones(cell.shape, dtype=complex)
    core = np.ones(cell.shape, dtype=float)
    for center in centers:
        displacement = sites - center
        radius = np.linalg.norm(displacement, axis=-1)
        safe = np.maximum(radius, np.finfo(float).eps)
        phase *= (displacement[..., 0] + 1j * displacement[..., 1]) / safe
        core *= np.tanh(radius / core_radius)
    return complex(bulk) * core * phase


def make_seed(
    cell: tdgl.MagneticPeriodicCell,
    alpha_s: float,
    *,
    family: str,
    seed_index: int = 0,
    chirality: int = 1,
) -> SeedFields:
    """Return a deterministic seed in the cell's exact magnetic flux sector."""
    psi_s_bulk, psi_d_bulk = table_i_homogeneous_state(alpha_s, chirality)
    d_centers, s_centers = _component_centers(
        cell, family, cell.flux_quanta, seed_index
    )
    psi_d = _vortex_field(cell, d_centers, psi_d_bulk)
    psi_s = _vortex_field(cell, s_centers, psi_s_bulk)
    if family == "random":
        rng = _stable_rng(PAPER_ID, family, cell.flux_quanta, seed_index, cell.shape)
        noise = rng.normal(size=cell.shape)
        noise = (
            sum(
                np.roll(noise, shift, axis=(0, 1))
                for shift in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
            )
            / 5.0
        )
        phase_noise = np.exp(0.15j * noise)
        amplitude_noise = np.clip(1.0 + 0.05 * noise, 0.5, 1.5)
        psi_d *= phase_noise * amplitude_noise
        psi_s *= np.conj(phase_noise) * amplitude_noise
    vector_potential = np.zeros((2,) + cell.shape, dtype=float)
    if not (np.all(np.isfinite(psi_s)) and np.all(np.isfinite(psi_d))):
        raise RuntimeError("Generated seed contains nonfinite values.")
    operators = tdgl.MagneticPeriodicOperators(cell)
    for name, field in (("s", psi_s), ("d", psi_d)):
        if np.max(np.abs(field)) > 0:
            count = operators.vortex_count(field, vector_potential)
            if count != cell.flux_quanta:
                raise RuntimeError(
                    f"{name}-component seed has vortex count {count}, expected "
                    f"{cell.flux_quanta}."
                )
    return SeedFields(psi_s=psi_s, psi_d=psi_d, vector_potential=vector_potential)


def periodic_resample(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinearly resample a cell-centered periodic array in fractional space."""
    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError("periodic_resample expects a two-dimensional array.")
    new_ny, new_nx = (int(value) for value in shape)
    if new_ny < 2 or new_nx < 2:
        raise ValueError("target shape entries must be at least two.")
    old_ny, old_nx = array.shape
    target_y = (np.arange(new_ny) + 0.5) * old_ny / new_ny - 0.5
    target_x = (np.arange(new_nx) + 0.5) * old_nx / new_nx - 0.5
    y0 = np.floor(target_y).astype(int)
    x0 = np.floor(target_x).astype(int)
    wy = target_y - y0
    wx = target_x - x0
    y0 %= old_ny
    x0 %= old_nx
    y1 = (y0 + 1) % old_ny
    x1 = (x0 + 1) % old_nx
    return (1.0 - wy[:, None]) * (
        (1.0 - wx[None, :]) * array[np.ix_(y0, x0)]
        + wx[None, :] * array[np.ix_(y0, x1)]
    ) + wy[:, None] * (
        (1.0 - wx[None, :]) * array[np.ix_(y1, x0)]
        + wx[None, :] * array[np.ix_(y1, x1)]
    )


def continuation_seed(
    previous: tdgl.MagneticPeriodicSolution,
    target_cell: tdgl.MagneticPeriodicCell,
    *,
    alpha_s: float,
    family: str,
    seed_index: int,
    chirality: int,
) -> SeedFields:
    """Deform a converged state to the next aspect ratio in one branch.

    A target-cell magnetic seed supplies the charged reference phase.  The
    relaxed state divided by the matching source-cell reference is neutral and
    periodic, so that ratio can be resampled without crossing a gauge seam.
    This retains relative-phase/domain-wall structure while the target
    magnetic links enforce the same integer flux sector.
    """
    if previous.cell.flux_quanta != target_cell.flux_quanta:
        raise ValueError("Continuation cannot change the magnetic flux sector.")
    source_reference = make_seed(
        previous.cell,
        alpha_s,
        family=family,
        seed_index=seed_index,
        chirality=chirality,
    )
    target_reference = make_seed(
        target_cell,
        alpha_s,
        family=family,
        seed_index=seed_index,
        chirality=chirality,
    )

    def transport(field, source, target):
        floor = 1e-10 * max(1.0, float(np.max(np.abs(source))))
        denominator = np.where(np.abs(source) > floor, source, floor + 0j)
        neutral = np.asarray(field) / denominator
        # Avoid isolated extreme ratios near a nearly vanishing reference core.
        magnitude = np.abs(neutral)
        neutral = neutral / np.maximum(1.0, magnitude / 20.0)
        result = target * periodic_resample(neutral, target_cell.shape)
        return result + 1e-14 * target

    psi_s = transport(previous.psi_s, source_reference.psi_s, target_reference.psi_s)
    psi_d = transport(previous.psi_d, source_reference.psi_d, target_reference.psi_d)
    old_lx, old_ly = previous.cell.dimensionless_lengths
    new_lx, new_ly = target_cell.dimensionless_lengths
    vector_potential = np.empty((2,) + target_cell.shape, dtype=float)
    vector_potential[0] = periodic_resample(
        previous.vector_potential[0], target_cell.shape
    ) * (old_lx / new_lx)
    vector_potential[1] = periodic_resample(
        previous.vector_potential[1], target_cell.shape
    ) * (old_ly / new_ly)
    if not all(
        np.all(np.isfinite(value)) for value in (psi_s, psi_d, vector_potential)
    ):
        raise RuntimeError("Continuation produced nonfinite fields.")
    operators = tdgl.MagneticPeriodicOperators(target_cell)
    for name, field in (("s", psi_s), ("d", psi_d)):
        if np.max(np.abs(field)) > 0:
            count = operators.vortex_count(field, vector_potential)
            if count != target_cell.flux_quanta:
                raise RuntimeError(
                    f"Continued {name} field has vortex count {count}, expected "
                    f"{target_cell.flux_quanta}."
                )
    return SeedFields(psi_s, psi_d, vector_potential)


def make_solver_options(numerics: dict, output_file: Path, include_screening: bool):
    """Build static-relaxation options with only initial/final frames retained."""
    return tdgl.SolverOptions(
        solve_time=float(numerics["solve_time"]),
        dt_init=float(numerics["dt"]),
        dt_max=float(numerics["dt"]),
        # Keep the requested paper step as the ceiling, but allow rejected
        # Euler trials to back off.  Some high-gradient paper seeds violate
        # the solver's per-step change bound at dt=1e-3; disabling adaptation
        # makes those branches abort before their first accepted step.
        adaptive=True,
        max_solve_retries=10,
        adaptive_time_step_multiplier=0.25,
        equilibrium_tolerance=numerics["equilibrium_tolerance"],
        equilibrium_window=int(numerics["equilibrium_window"]),
        equilibrium_min_time=float(numerics["equilibrium_min_time"]),
        terminal_psi=None,
        include_screening=bool(include_screening),
        save_every=int(numerics["save_every"]),
        progress_interval=max(1, int(numerics["equilibrium_window"])),
        output_file=str(output_file),
        field_units="dimensionless",
    )


def _relative(path: Path, root: Path) -> str:
    return str(path.resolve().relative_to(root.resolve()))


def _validate_output_directory_path(path: Path, root: Path) -> None:
    """Reject output paths that leave ``root`` through any symlink component."""
    root = root.resolve()
    absolute = Path(os.path.abspath(os.fspath(path)))
    try:
        relative = absolute.relative_to(root)
    except ValueError as exc:
        raise RuntimeError(f"Output path escapes the run root: {absolute}") from exc
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise RuntimeError(f"Refusing symlinked output directory: {cursor}")
        if cursor.exists() and cursor.resolve() != cursor:
            raise RuntimeError(f"Output directory escapes the run root: {cursor}")
    if absolute.exists() and not absolute.is_dir():
        raise RuntimeError(f"Output directory path is not a directory: {absolute}")


def _topology_metrics(psi_s: np.ndarray, psi_d: np.ndarray) -> dict:
    """Return gauge-invariant pseudospin diagnostics through the public API."""
    try:
        spin = tdgl.magnetic_periodic.pseudospin(psi_s, psi_d)
        charge = tdgl.magnetic_periodic.solid_angle_topological_charge(spin)
        # The paper defines theta_sd = theta_s - theta_d.  The topology API
        # returns phase(component2)-phase(component1), hence the (d,s) order
        # here, while the pseudospin above retains Eq. (7)'s (s,d) spinor.
        relative = tdgl.magnetic_periodic.relative_phase(psi_d, psi_s)
        chirality = tdgl.magnetic_periodic.chirality(psi_d, psi_s)
    except (AttributeError, ValueError, FloatingPointError):
        return {
            "topological_charge": None,
            "relative_phase_mean": None,
            "relative_phase_coherence": None,
            "mean_chirality": None,
        }
    valid = np.isfinite(relative)
    phasor = np.mean(np.exp(1j * relative[valid])) if np.any(valid) else np.nan
    return {
        "topological_charge": _finite_or_none(charge),
        "relative_phase_mean": _finite_or_none(np.angle(phasor)),
        "relative_phase_coherence": _finite_or_none(abs(phasor)),
        "mean_chirality": _finite_or_none(np.nanmean(chirality)),
    }


def measure_solution(
    solution: tdgl.MagneticPeriodicSolution,
    branch: dict,
    aspect_ratio: float,
    output_root: Path,
) -> dict:
    """Measure one final state without relying on save-cadence diagnostics."""
    if solution.component_names != ("s", "d"):
        raise RuntimeError(
            f"Expected s+d components ('s','d'), found {solution.component_names!r}."
        )
    cell = solution.cell
    operators = tdgl.MagneticPeriodicOperators(cell)
    vector_potential = solution.vector_potential
    vortices = {}
    for name, field in (("s", solution.psi_s), ("d", solution.psi_d)):
        try:
            vortices[name] = int(operators.vortex_count(field, vector_potential))
        except ValueError:
            vortices[name] = None
    state = solution.state
    helmholtz = solution.free_energy_density(include_magnetic=True)
    condensate = solution.free_energy_density(include_magnetic=False)
    quality = (
        "converged"
        if state.get("equilibrium_reached", False)
        else "time_cap_or_unchecked"
    )
    return {
        "status": "complete",
        "quality": quality,
        "branch_id": branch["branch_id"],
        "figures": branch["figures"],
        "label": branch["label"],
        "alpha_s": float(branch["alpha_s"]),
        "flux_quanta": int(branch["flux_quanta"]),
        "aspect_ratio": float(aspect_ratio),
        "scan_direction": branch["scan_direction"],
        "seed_family": branch["seed_family"],
        "seed_index": int(branch["seed_index"]),
        "kappa": float(branch["kappa"]),
        "include_screening": bool(branch["include_screening"]),
        "mean_induction": float(solution.mean_induction),
        "helmholtz_free_energy_density": float(helmholtz),
        "condensate_free_energy_density": float(condensate),
        "magnetic_free_energy_density": float(helmholtz - condensate),
        "vortex_count_s": vortices["s"],
        "vortex_count_d": vortices["d"],
        **_topology_metrics(solution.psi_s, solution.psi_d),
        "equilibrium_reached": bool(state.get("equilibrium_reached", False)),
        "equilibrium_error": _finite_or_none(state.get("equilibrium_error")),
        "final_time": float(solution.final_time),
        "final_step": int(solution.final_step),
        "wall_seconds": float(solution.total_seconds),
        "cell": {
            "area": float(cell.dimensionless_area),
            "length_x": float(cell.dimensionless_lengths[0]),
            "length_y": float(cell.dimensionless_lengths[1]),
            "nx": int(cell.nx),
            "ny": int(cell.ny),
            "hx": float(cell.hx),
            "hy": float(cell.hy),
        },
        "checkpoint": _relative(Path(solution.path), output_root),
    }


STOP_REQUESTED = False
STOP_SIGNAL = None
ACTIVE_TASK_DIRECTORY: Optional[Path] = None
TASK_DEADLINE_MONOTONIC: Optional[float] = None


def request_stop(signum, _frame):
    """Record a scheduler stop without doing reentrant I/O in a signal handler."""
    global STOP_REQUESTED, STOP_SIGNAL
    STOP_REQUESTED = True
    if STOP_SIGNAL is None:
        STOP_SIGNAL = int(signum)


def _task_stop_requested() -> bool:
    return bool(
        STOP_REQUESTED
        or (
            TASK_DEADLINE_MONOTONIC is not None
            and time.monotonic() >= TASK_DEADLINE_MONOTONIC
        )
    )


def install_signal_handlers() -> None:
    """Explicitly replace signals that noninteractive Bash may mark ignored."""
    for name in ("SIGINT", "SIGTERM", "SIGUSR1", "SIGUSR2"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), request_stop)


def _point_name(index: int, aspect_ratio: float) -> str:
    aspect = f"{aspect_ratio:.6f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"point-{index:03d}-gamma-{aspect}"


def _load_manifest(root: Path, manifest_path: Optional[Path] = None) -> dict:
    path = root / MANIFEST_NAME if manifest_path is None else manifest_path.resolve()
    manifest = _read_json(path)
    validate_manifest(manifest)
    return manifest


def import_completed_points(
    output_directory: Union[str, os.PathLike],
    source_directory: Union[str, os.PathLike],
    *,
    move: bool = False,
    prune_incomplete_source: bool = False,
) -> dict:
    """Import fully validated point results from a compatible earlier run."""
    if prune_incomplete_source and not move:
        raise ValueError("prune_incomplete_source requires move=True.")
    destination_input = Path(output_directory).expanduser()
    source_input = Path(source_directory).expanduser()
    if destination_input.is_symlink() or source_input.is_symlink():
        raise RuntimeError("Import run roots must not be symlinks.")
    destination_root = destination_input.resolve()
    source_root = source_input.resolve()
    if destination_root == source_root:
        raise ValueError("Source and destination runs must be different.")
    destination_manifest = _load_manifest(destination_root)
    source_manifest = _load_manifest(source_root)
    if source_manifest["signature"] != destination_manifest["signature"]:
        raise RuntimeError("Import source has an incompatible scientific manifest.")

    branches = {
        branch["branch_id"]: branch for branch in destination_manifest["branches"]
    }
    source_tasks = {task["task_id"]: task for task in source_manifest["tasks"]}
    imported = 0
    already_present = 0
    moved = 0
    pruned_incomplete = 0

    def remove_source_point(point: Path) -> None:
        _validate_output_directory_path(point, source_root)
        if point.is_symlink() or not point.is_dir() or point.resolve() != point:
            raise RuntimeError(f"Refusing to remove unsafe import source: {point}")
        shutil.rmtree(point)

    for destination_task in destination_manifest["tasks"]:
        source_task = source_tasks[destination_task["task_id"]]
        if source_task != destination_task:
            raise RuntimeError("Import source task layout is incompatible.")
        for branch_id in destination_task["branch_ids"]:
            branch = branches[branch_id]
            if branch["kind"] != "relaxation":
                continue
            for point_index, aspect_ratio in enumerate(branch["aspect_ratios"]):
                relative_point = (
                    Path(destination_task["relative_directory"])
                    / "branches"
                    / branch_id
                    / "points"
                    / _point_name(point_index, float(aspect_ratio))
                )
                source_point = source_root / relative_point
                source_result_path = source_point / "result.json"
                if not source_result_path.is_file() or source_result_path.is_symlink():
                    if prune_incomplete_source and source_point.exists():
                        remove_source_point(source_point)
                        pruned_incomplete += 1
                    continue
                source_result = _read_json(source_result_path)
                if source_result.get("status") != "complete":
                    if prune_incomplete_source:
                        remove_source_point(source_point)
                        pruned_incomplete += 1
                    continue
                _validate_aggregate_point(
                    source_root,
                    source_manifest,
                    source_task,
                    branch,
                    source_result,
                    point_index,
                    float(aspect_ratio),
                )

                destination_point = destination_root / relative_point
                if destination_point.exists():
                    destination_result_path = destination_point / "result.json"
                    if not destination_result_path.is_file():
                        raise RuntimeError(
                            f"Import destination point is incomplete: {destination_point}"
                        )
                    destination_result = _read_json(destination_result_path)
                    _validate_aggregate_point(
                        destination_root,
                        destination_manifest,
                        destination_task,
                        branch,
                        destination_result,
                        point_index,
                        float(aspect_ratio),
                    )
                    already_present += 1
                    if move:
                        remove_source_point(source_point)
                        moved += 1
                    continue

                destination_point.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination_point.with_name(
                    destination_point.name + f".import-{os.getpid()}.tmp"
                )
                if temporary.exists() or temporary.is_symlink():
                    raise RuntimeError(
                        f"Import temporary path already exists: {temporary}"
                    )
                temporary.mkdir()
                try:
                    for filename in ("metadata.json", "result.json", "solution.h5"):
                        source_file = source_point / filename
                        _require_private_regular_checkpoint(source_file, "import")
                        if not source_file.is_file():
                            raise RuntimeError(
                                f"Completed import point is missing {filename}: {source_point}"
                            )
                        shutil.copy2(source_file, temporary / filename)
                    temporary_result = _read_json(temporary / "result.json")
                    temporary_result["checkpoint"] = str(relative_point / "solution.h5")
                    _atomic_json(temporary / "result.json", temporary_result)
                    os.replace(temporary, destination_point)
                except BaseException:
                    if temporary.is_dir() and not temporary.is_symlink():
                        shutil.rmtree(temporary)
                    raise

                destination_result = _read_json(destination_point / "result.json")
                _validate_aggregate_point(
                    destination_root,
                    destination_manifest,
                    destination_task,
                    branch,
                    destination_result,
                    point_index,
                    float(aspect_ratio),
                )
                imported += 1
                if move:
                    remove_source_point(source_point)
                    moved += 1

    summary = {
        "status": "complete",
        "source_directory": str(source_root),
        "destination_directory": str(destination_root),
        "manifest_signature": destination_manifest["signature"],
        "mode": "move" if move else "copy",
        "imported_point_count": imported,
        "already_present_point_count": already_present,
        "moved_point_count": moved,
        "pruned_incomplete_point_count": pruned_incomplete,
        "completed_utc": _utc_now(),
    }
    _atomic_json(destination_root / "import" / "completed_points.json", summary)
    return summary


def _run_analytic_branch(branch: dict, branch_dir: Path) -> dict:
    points = [table_i_row(alpha_s) for alpha_s in branch["alpha_values"]]
    result = {
        "status": "complete",
        "kind": "analytic_control",
        "branch_id": branch["branch_id"],
        "figures": branch["figures"],
        "points": points,
    }
    _atomic_json(branch_dir / "branch_result.json", result)
    return result


def _validate_loaded_checkpoint(
    solution: tdgl.MagneticPeriodicSolution,
    cell: tdgl.MagneticPeriodicCell,
) -> None:
    if solution.cell != cell:
        raise RuntimeError(f"Checkpoint cell/model mismatch: {solution.path}")
    if solution.component_names != ("s", "d"):
        raise RuntimeError(f"Checkpoint component mismatch: {solution.path}")


def _require_private_regular_checkpoint(path: Path, operation: str) -> None:
    """Reject links and nonregular files before mutation or trusted loading."""
    if path.is_symlink():
        raise IOError(f"Refusing to {operation} a symlinked checkpoint: {path}")
    if not path.exists():
        return
    metadata = os.lstat(path)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise IOError(
            f"Refusing to {operation} a nonprivate regular checkpoint: {path}"
        )


def checkpoint_is_complete(path: Path) -> bool:
    """Return whether a checkpoint has the solver's durable completion flag."""
    if path.is_symlink() or not path.exists():
        return False
    try:
        with h5py.File(path, "r") as h5file:
            return bool(h5file.attrs.get("complete", False))
    except OSError:
        return False


def discard_incomplete_checkpoint(
    path: Path, *, discard_unreadable: bool = False
) -> bool:
    """Delete an unusable interrupted checkpoint before deterministic restart."""
    _require_private_regular_checkpoint(path, "delete")
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as h5file:
            complete = bool(h5file.attrs.get("complete", False))
    except FileNotFoundError:
        return False
    except OSError as exc:
        if discard_unreadable:
            metadata = os.lstat(path)
            if not stat.S_ISREG(metadata.st_mode):
                raise IOError(
                    f"Refusing to delete a nonregular checkpoint: {path}"
                ) from exc
            path.unlink()
            return True
        raise IOError(
            f"Cannot inspect checkpoint; refusing to delete it: {path}"
        ) from exc
    if complete:
        return False
    path.unlink()
    return True


def ensure_checkpoint_identity(
    path: Path,
    *,
    manifest_signature: str,
    point_signature: str,
    branch_id: str,
    point_index: int,
) -> None:
    """Stamp immutable reproduction identity, rejecting conflicting stamps."""
    _require_private_regular_checkpoint(Path(path), "identify")
    expected = {
        "manifest_signature": str(manifest_signature),
        "point_signature": str(point_signature),
        "branch_id": str(branch_id),
        "point_index": int(point_index),
    }
    with h5py.File(path, "r+") as h5file:
        if not bool(h5file.attrs.get("complete", False)):
            raise IOError(f"Cannot identify an incomplete checkpoint: {path}")
        for name, value in expected.items():
            attribute = CHECKPOINT_IDENTITY_ATTRIBUTES[name]
            if attribute in h5file.attrs:
                existing = h5file.attrs[attribute]
                if isinstance(existing, bytes):
                    existing = existing.decode()
                elif isinstance(existing, np.generic):
                    existing = existing.item()
                if existing != value:
                    raise RuntimeError(
                        f"Checkpoint identity conflict for {attribute}: {path}"
                    )
        for name, value in expected.items():
            attribute = CHECKPOINT_IDENTITY_ATTRIBUTES[name]
            h5file.attrs[attribute] = value
        h5file.flush()
    with Path(path).open("rb") as stream:
        os.fsync(stream.fileno())


def validate_checkpoint_identity(
    path: Path,
    *,
    manifest_signature: str,
    point_signature: str,
    branch_id: str,
    point_index: int,
) -> None:
    """Require an existing checkpoint identity without modifying the file."""
    _require_private_regular_checkpoint(Path(path), "validate")
    expected = {
        "manifest_signature": str(manifest_signature),
        "point_signature": str(point_signature),
        "branch_id": str(branch_id),
        "point_index": int(point_index),
    }
    with h5py.File(path, "r") as h5file:
        for name, value in expected.items():
            existing = h5file.attrs.get(CHECKPOINT_IDENTITY_ATTRIBUTES[name])
            if isinstance(existing, bytes):
                existing = existing.decode()
            elif isinstance(existing, np.generic):
                existing = existing.item()
            if existing != value:
                raise RuntimeError(
                    "Checkpoint has missing or conflicting reproduction identity: "
                    f"{path}"
                )


def compact_completed_checkpoint(path: Path) -> dict:
    """Atomically retain only the final frame of a completed checkpoint.

    Static reproduction measurements and continuation seeds use the final
    state only.  Rewriting the file avoids retaining the equally large initial
    frame while preserving the standard ``MagneticPeriodicSolution`` schema.
    """
    path = Path(path).expanduser()
    _require_private_regular_checkpoint(path, "compact")
    path = path.resolve()
    if not checkpoint_is_complete(path):
        raise IOError(f"Cannot compact an incomplete checkpoint: {path}")
    original = tdgl.MagneticPeriodicSolution.from_hdf5(str(path))
    original_frames = original.num_frames
    original_final_step = int(original.final_step)
    original_final_time = float(original.final_time)
    before_bytes = path.stat().st_size
    temporary = path.with_name(path.name + ".compact.tmp")
    if temporary.exists():
        temporary.unlink()
    try:
        with h5py.File(path, "r") as source:
            if not all(name in source for name in ("cell", "options", "data")):
                raise IOError(f"Checkpoint is missing required groups: {path}")
            try:
                frame_keys = tuple(
                    key for _, key in sorted((int(key), key) for key in source["data"])
                )
            except ValueError as exc:
                raise IOError(f"Checkpoint has nonnumeric frame keys: {path}") from exc
            if not frame_keys:
                raise IOError(f"Checkpoint has no frames: {path}")
            if len(frame_keys) != original_frames:
                raise IOError(f"Checkpoint frame count changed while reading: {path}")
            if len(frame_keys) == 1:
                return {
                    "compacted": False,
                    "frames_before": 1,
                    "frames_after": 1,
                    "bytes_before": before_bytes,
                    "bytes_after": before_bytes,
                    "final_step": original_final_step,
                }
            with h5py.File(temporary, "x") as target:
                for key, value in source.attrs.items():
                    target.attrs[key] = value
                source.copy("cell", target)
                source.copy("options", target)
                data = target.create_group("data", track_order=True)
                source.copy(source["data"][frame_keys[-1]], data, name="0")
                target.flush()

        compacted = tdgl.MagneticPeriodicSolution.from_hdf5(str(temporary))
        if compacted.num_frames != 1:
            raise IOError(f"Compacted checkpoint retained multiple frames: {temporary}")
        final_step = int(compacted.final_step)
        if final_step != original_final_step or not math.isclose(
            float(compacted.final_time), original_final_time, rel_tol=0, abs_tol=1e-13
        ):
            raise IOError(f"Compaction changed final checkpoint metadata: {path}")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(path)
        after_bytes = path.stat().st_size
        return {
            "compacted": True,
            "frames_before": len(frame_keys),
            "frames_after": 1,
            "bytes_before": before_bytes,
            "bytes_after": after_bytes,
            "final_step": final_step,
        }
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def _run_relaxation_branch(
    branch: dict,
    branch_dir: Path,
    manifest: dict,
    output_root: Path,
) -> dict:
    numerics = manifest["numerics"]
    previous: Optional[tdgl.MagneticPeriodicSolution] = None
    points = []
    for point_index, aspect_ratio in enumerate(branch["aspect_ratios"]):
        if _task_stop_requested():
            raise tdgl.MagneticPeriodicCheckpointInterrupt(
                "Task stopped safely between numerical points."
            )
        point_dir = branch_dir / "points" / _point_name(point_index, aspect_ratio)
        _validate_output_directory_path(point_dir, output_root)
        checkpoint = point_dir / "solution.h5"
        restart_checkpoint = point_dir / "solution.resume.h5"
        point_signature = _digest(
            {
                "manifest_signature": manifest["signature"],
                "branch": branch,
                "point_index": point_index,
                "aspect_ratio": aspect_ratio,
            }
        )
        metadata = {
            "schema_version": 1,
            "status": "planned",
            "point_signature": point_signature,
            "branch": branch,
            "point_index": point_index,
            "aspect_ratio": aspect_ratio,
            "numerics": numerics,
            "checkpoint": "solution.h5",
        }
        metadata_path = point_dir / "metadata.json"
        result_path = point_dir / "result.json"
        if metadata_path.exists():
            existing_metadata = _read_json(metadata_path)
            if existing_metadata.get("point_signature") != point_signature:
                raise RuntimeError(
                    f"Incompatible existing point metadata: {metadata_path}"
                )
        else:
            _atomic_json(metadata_path, metadata)
            existing_metadata = metadata

        cell = build_paper_cell(
            float(branch["alpha_s"]),
            int(branch["flux_quanta"]),
            float(aspect_ratio),
            h=float(numerics["h"]),
            kappa=float(branch["kappa"]),
        )
        if result_path.exists():
            result = _read_json(result_path)
            if (
                result.get("point_signature") != point_signature
                or result.get("status") != "complete"
            ):
                raise RuntimeError(f"Incomplete or incompatible result: {result_path}")
            if checkpoint_is_complete(checkpoint):
                solution = tdgl.MagneticPeriodicSolution.from_hdf5(str(checkpoint))
                _validate_loaded_checkpoint(solution, cell)
                validate_checkpoint_identity(
                    checkpoint,
                    manifest_signature=manifest["signature"],
                    point_signature=point_signature,
                    branch_id=branch["branch_id"],
                    point_index=point_index,
                )
                storage = compact_completed_checkpoint(checkpoint)
                solution = tdgl.MagneticPeriodicSolution.from_hdf5(str(checkpoint))
                _validate_loaded_checkpoint(solution, cell)
                old_storage = result.get("checkpoint_storage", {})
                result["checkpoint_storage"] = {
                    "retained_frames": 1,
                    "bytes": storage["bytes_after"],
                    "compacted_from_frames": old_storage.get(
                        "compacted_from_frames", storage["frames_before"]
                    ),
                }
                _atomic_json(result_path, result)
                completed_metadata = {
                    **metadata,
                    "status": "complete",
                    "completed_utc": existing_metadata.get("completed_utc", _utc_now()),
                }
                if existing_metadata != completed_metadata:
                    _atomic_json(metadata_path, completed_metadata)
                if restart_checkpoint.exists():
                    _require_private_regular_checkpoint(
                        restart_checkpoint, "delete stale restart"
                    )
                    restart_checkpoint.unlink()
                previous = solution
                points.append(result)
                continue
            stale_result = result_path.with_name("result.incomplete.json")
            if stale_result.exists():
                stale_result.unlink()
            result_path.replace(stale_result)

        discard_incomplete_checkpoint(checkpoint, discard_unreadable=True)
        if checkpoint.exists():
            solution = tdgl.MagneticPeriodicSolution.from_hdf5(str(checkpoint))
            _validate_loaded_checkpoint(solution, cell)
        else:
            options = make_solver_options(
                numerics, checkpoint, bool(branch["include_screening"])
            )
            restart_identity = {
                "manifest_signature": manifest["signature"],
                "point_signature": point_signature,
                "branch_id": branch["branch_id"],
                "point_index": int(point_index),
            }
            solver_kwargs = {
                "restart_file": str(restart_checkpoint),
                "restart_interval_seconds": DEFAULT_RESTART_INTERVAL_SECONDS,
                "restart_identity": restart_identity,
                "stop_requested": _task_stop_requested,
            }
            if not restart_checkpoint.exists():
                if previous is None:
                    seed = make_seed(
                        cell,
                        float(branch["alpha_s"]),
                        family=branch["seed_family"],
                        seed_index=int(branch["seed_index"]),
                        chirality=int(branch["chirality"]),
                    )
                else:
                    seed = continuation_seed(
                        previous,
                        cell,
                        alpha_s=float(branch["alpha_s"]),
                        family=branch["seed_family"],
                        seed_index=int(branch["seed_index"]),
                        chirality=int(branch["chirality"]),
                    )
                solver_kwargs.update(
                    initial_psi_s=seed.psi_s,
                    initial_psi_d=seed.psi_d,
                    initial_vector_potential=seed.vector_potential,
                )
            try:
                solution = tdgl.solve_magnetic_periodic(cell, options, **solver_kwargs)
            except tdgl.MagneticPeriodicCheckpointInterrupt:
                discard_incomplete_checkpoint(checkpoint, discard_unreadable=True)
                raise
            if Path(solution.path).resolve() != checkpoint.resolve():
                raise RuntimeError(
                    "Solver selected a non-deterministic checkpoint path: "
                    f"{solution.path}"
                )
        if restart_checkpoint.exists():
            _require_private_regular_checkpoint(
                restart_checkpoint, "delete completed restart"
            )
            restart_checkpoint.unlink()
        _validate_loaded_checkpoint(solution, cell)
        ensure_checkpoint_identity(
            checkpoint,
            manifest_signature=manifest["signature"],
            point_signature=point_signature,
            branch_id=branch["branch_id"],
            point_index=point_index,
        )
        result = measure_solution(solution, branch, aspect_ratio, output_root)
        storage = compact_completed_checkpoint(checkpoint)
        solution = tdgl.MagneticPeriodicSolution.from_hdf5(str(checkpoint))
        _validate_loaded_checkpoint(solution, cell)
        result["point_signature"] = point_signature
        result["point_index"] = point_index
        result["checkpoint_storage"] = {
            "retained_frames": 1,
            "bytes": storage["bytes_after"],
            "compacted_from_frames": storage["frames_before"],
        }
        _atomic_json(result_path, result)
        completed_metadata = {
            **metadata,
            "status": "complete",
            "completed_utc": _utc_now(),
        }
        _atomic_json(metadata_path, completed_metadata)
        previous = solution
        points.append(result)

    result = {
        "status": "complete",
        "kind": "relaxation",
        "branch_id": branch["branch_id"],
        "figures": branch["figures"],
        "points": points,
    }
    _atomic_json(branch_dir / "branch_result.json", result)
    return result


def _run_branch(branch: dict, task_dir: Path, manifest: dict, root: Path) -> dict:
    branch_dir = task_dir / "branches" / branch["branch_id"]
    _validate_output_directory_path(branch_dir, root)
    result_path = branch_dir / "branch_result.json"
    if branch["kind"] == "analytic_control" and result_path.exists():
        result = _read_json(result_path)
        if (
            result.get("status") == "complete"
            and result.get("branch_id") == branch["branch_id"]
        ):
            return result
    if branch["kind"] == "analytic_control":
        return _run_analytic_branch(branch, branch_dir)
    return _run_relaxation_branch(branch, branch_dir, manifest, root)


def run_task(
    output_directory: Union[str, os.PathLike],
    task_id: int,
    *,
    manifest_path: Optional[Union[str, os.PathLike]] = None,
    wall_time_limit_seconds: Optional[float] = None,
) -> dict:
    """Run one one-based task record; repeated calls are idempotent."""
    global ACTIVE_TASK_DIRECTORY, STOP_REQUESTED, STOP_SIGNAL, TASK_DEADLINE_MONOTONIC
    root = Path(output_directory).expanduser().resolve()
    explicit = None if manifest_path is None else Path(manifest_path).expanduser()
    manifest = _load_manifest(root, explicit)
    if isinstance(task_id, bool) or not 1 <= int(task_id) <= manifest["task_count"]:
        raise ValueError(f"task_id must lie in 1..{manifest['task_count']}.")
    task = manifest["tasks"][int(task_id) - 1]
    if task["task_id"] != int(task_id):
        raise RuntimeError("Manifest task IDs are not contiguous and one based.")
    task_dir = root / task["relative_directory"]
    _validate_output_directory_path(task_dir, root)
    if wall_time_limit_seconds is not None:
        wall_time_limit_seconds = float(wall_time_limit_seconds)
        if not math.isfinite(wall_time_limit_seconds) or wall_time_limit_seconds <= 0:
            raise ValueError("wall_time_limit_seconds must be finite and positive.")
    ACTIVE_TASK_DIRECTORY = task_dir
    STOP_REQUESTED = False
    STOP_SIGNAL = None
    if wall_time_limit_seconds is None:
        TASK_DEADLINE_MONOTONIC = None
    else:
        TASK_DEADLINE_MONOTONIC = time.monotonic() + wall_time_limit_seconds
    success_path = task_dir / "_SUCCESS.json"
    failed_path = task_dir / "_FAILED.json"
    interrupted_path = task_dir / "_INTERRUPTED.json"
    branches = {branch["branch_id"]: branch for branch in manifest["branches"]}
    started = _utc_now()
    try:
        if success_path.exists():
            marker = _read_json(success_path)
            if marker.get("manifest_signature") != manifest["signature"]:
                raise RuntimeError(f"Stale success marker: {success_path}")
            if not task["branch_ids"]:
                return _read_json(task_dir / "result.json")
            # Do not trust a scheduler-staged marker by itself. Re-enter every
            # branch below so all referenced point checkpoints are revalidated.
        results = [
            _run_branch(branches[branch_id], task_dir, manifest, root)
            for branch_id in task["branch_ids"]
        ]
        result = {
            "status": "complete",
            "task_id": int(task_id),
            "manifest_signature": manifest["signature"],
            "started_utc": started,
            "completed_utc": _utc_now(),
            "branch_results": results,
        }
        _atomic_json(task_dir / "result.json", result)
        _atomic_json(
            success_path,
            {
                "status": "complete",
                "task_id": int(task_id),
                "manifest_signature": manifest["signature"],
                "completed_utc": result["completed_utc"],
            },
        )
        if failed_path.exists():
            failed_path.unlink()
        if interrupted_path.exists():
            interrupted_path.unlink()
        return result
    except BaseException as exc:
        interrupted = isinstance(exc, tdgl.MagneticPeriodicCheckpointInterrupt)
        failure = {
            "status": "interrupted" if interrupted else "failed",
            "task_id": int(task_id),
            "manifest_signature": manifest["signature"],
            "started_utc": started,
            "failed_utc": _utc_now(),
            "stop_signal": STOP_SIGNAL,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            ),
        }
        _atomic_json(task_dir / "result.json", failure)
        _atomic_json(interrupted_path if interrupted else failed_path, failure)
        raise
    finally:
        ACTIVE_TASK_DIRECTORY = None
        TASK_DEADLINE_MONOTONIC = None


def run_shard(
    output_directory: Union[str, os.PathLike],
    *,
    shard_index: int,
    shard_count: int,
    manifest_path: Optional[Union[str, os.PathLike]] = None,
) -> list[dict]:
    """Run task IDs congruent to one fixed one-based scheduler shard."""
    root = Path(output_directory).expanduser().resolve()
    manifest = _load_manifest(
        root, None if manifest_path is None else Path(manifest_path).expanduser()
    )
    if not 1 <= shard_index <= shard_count:
        raise ValueError("shard_index must lie in 1..shard_count.")
    selected = [
        task["task_id"]
        for task in manifest["tasks"]
        if (task["task_id"] - shard_index) % shard_count == 0
    ]
    return [
        run_task(root, task_id, manifest_path=manifest_path) for task_id in selected
    ]


AGGREGATE_FIELDS = (
    "task_id",
    "branch_id",
    "figures",
    "label",
    "alpha_s",
    "flux_quanta",
    "aspect_ratio",
    "scan_direction",
    "seed_family",
    "seed_index",
    "kappa",
    "include_screening",
    "quality",
    "equilibrium_reached",
    "equilibrium_error",
    "helmholtz_free_energy_density",
    "condensate_free_energy_density",
    "topological_charge",
    "vortex_count_s",
    "vortex_count_d",
    "mean_induction",
    "checkpoint",
)


def _atomic_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=AGGREGATE_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            converted = dict(row)
            converted["figures"] = ",".join(row.get("figures", ()))
            writer.writerow(converted)
    temporary.replace(path)


def _directory_file_bytes(root: Path) -> int:
    """Return the logical size of regular files below ``root``."""
    total = 0
    for directory, _, filenames in os.walk(root, followlinks=False):
        for filename in filenames:
            path = Path(directory) / filename
            try:
                total += path.stat().st_size
            except FileNotFoundError:
                # Scheduler logs can still be renamed as aggregation starts.
                continue
    return total


def _expected_checkpoint_path(
    root: Path,
    task: dict,
    branch: dict,
    point_index: int,
    aspect_ratio: float,
) -> tuple[str, Path]:
    relative = (
        Path(task["relative_directory"])
        / "branches"
        / branch["branch_id"]
        / "points"
        / _point_name(point_index, aspect_ratio)
        / "solution.h5"
    )
    return relative.as_posix(), root / relative


def _measurement_value_matches(stored: Any, measured: Any) -> bool:
    if isinstance(measured, dict):
        return isinstance(stored, dict) and all(
            key in stored and _measurement_value_matches(stored[key], value)
            for key, value in measured.items()
        )
    if isinstance(measured, (list, tuple)):
        return (
            isinstance(stored, (list, tuple))
            and len(stored) == len(measured)
            and all(
                _measurement_value_matches(old, new)
                for old, new in zip(stored, measured)
            )
        )
    if isinstance(measured, bool) or measured is None or isinstance(measured, str):
        return stored == measured
    if isinstance(measured, int):
        return (
            isinstance(stored, int)
            and not isinstance(stored, bool)
            and stored == measured
        )
    if isinstance(measured, float):
        try:
            return math.isclose(float(stored), measured, rel_tol=1e-11, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False
    return stored == measured


def _validate_aggregate_point(
    root: Path,
    manifest: dict,
    task: dict,
    branch: dict,
    point: dict,
    point_index: int,
    aspect_ratio: float,
) -> dict:
    """Validate one result row and its exact compact checkpoint."""
    if not isinstance(point, dict) or point.get("status") != "complete":
        raise RuntimeError("Point result is absent or incomplete.")
    expected_signature = _digest(
        {
            "manifest_signature": manifest["signature"],
            "branch": branch,
            "point_index": point_index,
            "aspect_ratio": aspect_ratio,
        }
    )
    if (
        point.get("point_signature") != expected_signature
        or point.get("branch_id") != branch["branch_id"]
        or point.get("point_index") != point_index
        or not math.isclose(
            float(point.get("aspect_ratio", math.nan)),
            float(aspect_ratio),
            rel_tol=0,
            abs_tol=1e-12,
        )
    ):
        raise RuntimeError("Point order, aspect ratio, or signature is invalid.")
    exact_values = {
        "flux_quanta": int(branch["flux_quanta"]),
        "scan_direction": branch["scan_direction"],
        "seed_family": branch["seed_family"],
        "seed_index": int(branch["seed_index"]),
        "include_screening": bool(branch["include_screening"]),
    }
    if any(point.get(key) != value for key, value in exact_values.items()):
        raise RuntimeError("Point metadata does not match its planned branch.")
    for key, expected in (
        ("alpha_s", branch["alpha_s"]),
        ("kappa", branch["kappa"]),
    ):
        if not math.isclose(
            float(point.get(key, math.nan)),
            float(expected),
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(f"Point {key} does not match its planned branch.")

    expected_relative, checkpoint = _expected_checkpoint_path(
        root, task, branch, point_index, aspect_ratio
    )
    if point.get("checkpoint") != expected_relative:
        raise RuntimeError("Point checkpoint path is not the planned exact path.")
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise RuntimeError("Point checkpoint is missing, nonregular, or a symlink.")
    if checkpoint.resolve(strict=True) != checkpoint:
        raise RuntimeError("Point checkpoint escapes through a symlinked parent.")

    solution = tdgl.MagneticPeriodicSolution.from_hdf5(str(checkpoint))
    expected_cell = build_paper_cell(
        float(branch["alpha_s"]),
        int(branch["flux_quanta"]),
        float(aspect_ratio),
        h=float(manifest["numerics"]["h"]),
        kappa=float(branch["kappa"]),
    )
    _validate_loaded_checkpoint(solution, expected_cell)
    if solution.num_frames != 1:
        raise RuntimeError("Completed checkpoint was not compacted to one frame.")
    validate_checkpoint_identity(
        checkpoint,
        manifest_signature=manifest["signature"],
        point_signature=expected_signature,
        branch_id=branch["branch_id"],
        point_index=point_index,
    )
    storage = point.get("checkpoint_storage")
    if (
        not isinstance(storage, dict)
        or storage.get("retained_frames") != 1
        or storage.get("bytes") != checkpoint.stat().st_size
    ):
        raise RuntimeError("Point checkpoint storage metadata is stale or invalid.")
    measured = measure_solution(solution, branch, aspect_ratio, root)
    if not _measurement_value_matches(point, measured):
        raise RuntimeError("Point measurements do not match its checkpoint.")
    return {"task_id": task["task_id"], **point, **measured}


def aggregate_run(
    output_directory: Union[str, os.PathLike],
    *,
    manifest_path: Optional[Union[str, os.PathLike]] = None,
) -> dict:
    """Aggregate a complete array, failing if any task is absent or failed."""
    root = Path(output_directory).expanduser().resolve()
    manifest = _load_manifest(
        root, None if manifest_path is None else Path(manifest_path).expanduser()
    )
    aggregate_dir = root / "aggregate"
    _atomic_json(
        aggregate_dir / "status.json",
        {
            "status": "validating",
            "manifest_signature": manifest["signature"],
            "task_count": manifest["task_count"],
            "validation_started_utc": _utc_now(),
        },
    )
    branches = {branch["branch_id"]: branch for branch in manifest["branches"]}
    incomplete = set()
    validation_errors = {}
    rows = []
    analytic = []
    for task in manifest["tasks"]:
        task_rows = []
        task_analytic = []
        try:
            relative_task = Path(task["relative_directory"])
            if relative_task.is_absolute() or ".." in relative_task.parts:
                raise RuntimeError("Task directory is not a safe relative path.")
            task_dir = root / relative_task
            if task_dir.is_symlink() or not task_dir.is_dir():
                raise RuntimeError("Task directory is missing or symlinked.")
            if task_dir.resolve(strict=True) != task_dir:
                raise RuntimeError("Task directory escapes through a symlinked parent.")
            marker_path = task_dir / "_SUCCESS.json"
            result_path = task_dir / "result.json"
            if any(
                path.is_symlink() or not path.is_file()
                for path in (marker_path, result_path)
            ):
                raise RuntimeError(
                    "Task success marker or result is missing/symlinked."
                )
            marker = _read_json(marker_path)
            result = _read_json(result_path)
            if (
                marker.get("manifest_signature") != manifest["signature"]
                or result.get("manifest_signature") != manifest["signature"]
                or marker.get("task_id") != task["task_id"]
                or result.get("task_id") != task["task_id"]
                or marker.get("status") != "complete"
                or result.get("status") != "complete"
            ):
                raise RuntimeError("Task completion metadata is incompatible.")
            branch_results = result.get("branch_results")
            if (
                not isinstance(branch_results, list)
                or [
                    item.get("branch_id") if isinstance(item, dict) else None
                    for item in branch_results
                ]
                != task["branch_ids"]
            ):
                raise RuntimeError("Task branch results are missing or out of order.")

            for branch_id, branch_result in zip(task["branch_ids"], branch_results):
                branch = branches[branch_id]
                if (
                    branch_result.get("status") != "complete"
                    or branch_result.get("kind") != branch["kind"]
                    or branch_result.get("figures") != branch["figures"]
                ):
                    raise RuntimeError(f"Branch result is incompatible: {branch_id}")
                points = branch_result.get("points")
                if not isinstance(points, list):
                    raise RuntimeError(f"Branch points are missing: {branch_id}")
                if branch["kind"] == "analytic_control":
                    expected = [table_i_row(value) for value in branch["alpha_values"]]
                    if points != expected:
                        raise RuntimeError("Analytic control rows are incomplete.")
                    task_analytic.extend(points)
                    continue
                aspects = branch["aspect_ratios"]
                if len(points) != len(aspects):
                    raise RuntimeError(f"Branch point count is incomplete: {branch_id}")
                for point_index, (point, aspect_ratio) in enumerate(
                    zip(points, aspects)
                ):
                    task_rows.append(
                        _validate_aggregate_point(
                            root,
                            manifest,
                            task,
                            branch,
                            point,
                            point_index,
                            float(aspect_ratio),
                        )
                    )
        except Exception as exc:
            incomplete.add(task["task_id"])
            validation_errors[str(task["task_id"])] = f"{type(exc).__name__}: {exc}"
            continue
        rows.extend(task_rows)
        analytic.extend(task_analytic)

    expected_numerical = int(manifest["storage"]["numerical_point_count"])
    expected_analytic = sum(
        len(branch["alpha_values"])
        for branch in manifest["branches"]
        if branch["kind"] == "analytic_control"
    )
    if not incomplete and (
        len(rows) != expected_numerical or len(analytic) != expected_analytic
    ):
        incomplete.update(task["task_id"] for task in manifest["tasks"])
        validation_errors["global"] = (
            "Validated aggregate point counts do not match the manifest."
        )

    status = {
        "status": "incomplete" if incomplete else "validating",
        "manifest_signature": manifest["signature"],
        "task_count": manifest["task_count"],
        "incomplete_task_ids": sorted(incomplete),
        "validation_errors": validation_errors,
        "numerical_point_count": len(rows),
        "expected_numerical_point_count": expected_numerical,
        "analytic_point_count": len(analytic),
        "expected_analytic_point_count": expected_analytic,
        "aggregated_utc": _utc_now(),
    }
    _atomic_json(
        aggregate_dir / "results.json",
        {"status": status, "numerical_points": rows, "analytic_controls": analytic},
    )
    _atomic_csv(aggregate_dir / "results.csv", rows)
    # status.json is the aggregate commit record and is published last.
    _atomic_json(aggregate_dir / "status.json", status)
    if incomplete:
        raise RuntimeError(
            "Cannot aggregate an incomplete UGE array; missing/failed task IDs: "
            + ", ".join(str(value) for value in sorted(incomplete))
        )

    best = {}
    for row in rows:
        energy = row.get("helmholtz_free_energy_density")
        if energy is None or not math.isfinite(float(energy)):
            continue
        for figure in row.get("figures", []):
            key = "|".join(
                (
                    figure,
                    f"alpha={row['alpha_s']}",
                    f"m={row['flux_quanta']}",
                    f"gamma={row['aspect_ratio']}",
                )
            )
            candidate_rank = (not bool(row.get("equilibrium_reached")), float(energy))
            incumbent = best.get(key)
            incumbent_rank = (
                (
                    not bool(incumbent.get("equilibrium_reached")),
                    float(incumbent["helmholtz_free_energy_density"]),
                )
                if incumbent is not None
                else None
            )
            if incumbent_rank is None or candidate_rank < incumbent_rank:
                best[key] = row
    _atomic_json(aggregate_dir / "best_states.json", best)

    # Account for the complete shared result tree, including logs and the
    # immutable source snapshot.  A small final-metadata reserve makes this a
    # conservative enforcement check rather than a merely descriptive tally.
    measured_bytes = _directory_file_bytes(root)
    final_metadata_reserve_bytes = 16 * 1024 * 1024
    enforced_bytes = measured_bytes + final_metadata_reserve_bytes
    budget_bytes = int(manifest["storage"]["budget_bytes"])
    storage_status = {
        "budget_bytes": budget_bytes,
        "budget_gb": budget_bytes / 1_000_000_000,
        "measured_before_final_status_bytes": measured_bytes,
        "final_metadata_reserve_bytes": final_metadata_reserve_bytes,
        "enforced_bytes": enforced_bytes,
        "within_budget": enforced_bytes <= budget_bytes,
    }
    status["storage"] = storage_status
    if storage_status["within_budget"]:
        status["status"] = "complete"
    else:
        status["status"] = "storage_budget_exceeded"
    _atomic_json(
        aggregate_dir / "results.json",
        {"status": status, "numerical_points": rows, "analytic_controls": analytic},
    )
    _atomic_json(aggregate_dir / "status.json", status)
    if not storage_status["within_budget"]:
        raise RuntimeError(
            "Completed output uses "
            f"{enforced_bytes / 1_000_000_000:.2f} GB including reserve, "
            f"above the {budget_bytes / 1_000_000_000:.2f} GB budget."
        )
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser(
        "plan", help="Write a deterministic run manifest."
    )
    plan_parser.add_argument("--preset", choices=tuple(PRESETS), default="quick")
    plan_parser.add_argument("--output-directory", type=Path, required=True)
    plan_parser.add_argument("--max-tasks", type=int)
    plan_parser.add_argument(
        "--storage-budget-gb", type=float, default=DEFAULT_STORAGE_BUDGET_GB
    )
    plan_parser.add_argument("--h", type=float)
    plan_parser.add_argument("--dt", type=float)
    plan_parser.add_argument("--solve-time", type=float)
    plan_parser.add_argument("--equilibrium-tolerance", type=float)
    plan_parser.add_argument("--save-every", type=int)

    task_parser = subparsers.add_parser("run-task", help="Run one one-based UGE task.")
    task_parser.add_argument("--output-directory", type=Path, required=True)
    task_parser.add_argument("--task-id", type=int, required=True)
    task_parser.add_argument("--manifest", type=Path)
    task_parser.add_argument(
        "--wall-time-limit-seconds",
        type=float,
        help="Stop safely after this wall time by publishing a restart checkpoint.",
    )
    task_parser.add_argument(
        "--resume",
        action="store_true",
        help="Accepted for workflow compatibility; execution is always idempotent.",
    )

    shard_parser = subparsers.add_parser(
        "run-shard", help="Run congruent task IDs in a fixed array shard."
    )
    shard_parser.add_argument("--output-directory", type=Path, required=True)
    shard_parser.add_argument("--manifest", type=Path)
    shard_parser.add_argument("--shard-index", type=int, required=True)
    shard_parser.add_argument("--shard-count", type=int, required=True)
    shard_parser.add_argument(
        "--resume",
        action="store_true",
        help="Accepted for workflow compatibility; execution is always idempotent.",
    )

    aggregate_parser = subparsers.add_parser(
        "aggregate", help="Validate and aggregate completed tasks."
    )
    aggregate_parser.add_argument("--output-directory", type=Path, required=True)
    aggregate_parser.add_argument("--manifest", type=Path)

    import_parser = subparsers.add_parser(
        "import-completed",
        help="Validate and import completed points from a compatible run.",
    )
    import_parser.add_argument("--output-directory", type=Path, required=True)
    import_parser.add_argument("--source-directory", type=Path, required=True)
    import_parser.add_argument(
        "--move",
        action="store_true",
        help="Remove each source point only after its imported copy validates.",
    )
    import_parser.add_argument(
        "--prune-incomplete-source",
        action="store_true",
        help="With --move, remove unusable incomplete source point directories.",
    )
    return parser


make_parser = build_parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "plan":
        overrides = {
            "h": args.h,
            "dt": args.dt,
            "solve_time": args.solve_time,
            "equilibrium_tolerance": args.equilibrium_tolerance,
            "save_every": args.save_every,
        }
        summary = plan_run(
            args.output_directory,
            preset=args.preset,
            max_tasks=args.max_tasks,
            numerics_overrides=overrides,
            storage_budget_gb=args.storage_budget_gb,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0

    if args.command == "run-task":
        install_signal_handlers()
        try:
            run_task(
                args.output_directory,
                args.task_id,
                manifest_path=args.manifest,
                wall_time_limit_seconds=args.wall_time_limit_seconds,
            )
        except tdgl.MagneticPeriodicCheckpointInterrupt as exc:
            print(f"Resumable task interruption: {exc}", file=sys.stderr)
            return 75
        return 0
    if args.command == "run-shard":
        install_signal_handlers()
        run_shard(
            args.output_directory,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            manifest_path=args.manifest,
        )
        return 0
    if args.command == "aggregate":
        aggregate_run(args.output_directory, manifest_path=args.manifest)
        return 0
    if args.command == "import-completed":
        summary = import_completed_points(
            args.output_directory,
            args.source_directory,
            move=args.move,
            prune_incomplete_source=args.prune_incomplete_source,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    raise AssertionError(f"Unhandled command {args.command!r}.")


if __name__ == "__main__":
    raise SystemExit(main())
