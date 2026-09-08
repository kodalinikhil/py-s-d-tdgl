import json
import math
import os
import signal
from pathlib import Path

import h5py
import numpy as np
import pytest
from my_scripts.reproductions import reproduce_zhang_et_al_prb101_064501 as zhang

import tdgl


def test_eq1_model_mapping_and_static_clock_are_explicit():
    model = zhang.paper_model(0.71)
    assert model.eta_s == pytest.approx(2)
    assert model.eta_v == pytest.approx(-1)
    assert model.nu == pytest.approx(1.42)
    assert model.tau1 == pytest.approx(8 / 3)
    assert model.tau3 == pytest.approx(16 / 3)
    assert model.tau4 == pytest.approx(4 / 3)
    assert model.relaxation_s == pytest.approx(1)
    assert model.beta_em == pytest.approx(1)
    with pytest.raises(ValueError, match="alpha_s"):
        zhang.paper_model(math.nan)


@pytest.mark.parametrize(
    "alpha_s,density_s,density_d,phase",
    [
        (0.5, 0.0, 1.0, "pure_d"),
        (2 / 3, 0.0, 1.0, "pure_d"),
        (0.71, (9 * 0.71 - 6) / 4, 3 * (1 - 0.71), "s_plus_id"),
        (6 / 7, 3 / 7, 3 / 7, "s_plus_id"),
        (1.0, 3 / 4, 0.0, "pure_s"),
        (1.2, 0.9, 0.0, "pure_s"),
    ],
)
def test_table_i_homogeneous_state(alpha_s, density_s, density_d, phase):
    row = zhang.table_i_row(alpha_s)
    assert row["density_s"] == pytest.approx(density_s)
    assert row["density_d"] == pytest.approx(density_d)
    assert row["phase"] == phase


def test_table_i_chiral_sign_matches_paper_theta_sd():
    psi_s, psi_d = zhang.table_i_homogeneous_state(0.86, chirality=1)
    metrics = zhang._topology_metrics(np.full((4, 5), psi_s), np.full((4, 5), psi_d))
    assert metrics["relative_phase_mean"] == pytest.approx(math.pi / 2)
    assert metrics["relative_phase_coherence"] == pytest.approx(1)
    assert metrics["mean_chirality"] > 0

    negative_s, negative_d = zhang.table_i_homogeneous_state(0.86, chirality=-1)
    negative = zhang._topology_metrics(
        np.full((4, 5), negative_s), np.full((4, 5), negative_d)
    )
    assert negative["relative_phase_mean"] == pytest.approx(-math.pi / 2)
    assert negative["mean_chirality"] < 0


def test_paper_cell_has_fixed_area_aspect_flux_and_spacing():
    cell = zhang.build_paper_cell(0.71, 8, 2.0, h=0.1)
    assert cell.dimensionless_area == pytest.approx(1024)
    assert cell.dimensionless_lengths[0] / cell.dimensionless_lengths[1] == (
        pytest.approx(2)
    )
    assert cell.mean_induction == pytest.approx(2 * math.pi * 8 / 1024)
    assert cell.kappa == pytest.approx(4)
    assert cell.origin == pytest.approx(
        (-cell.dimensionless_lengths[0] / 2, -cell.dimensionless_lengths[1] / 2)
    )
    assert cell.hx == pytest.approx(0.1, rel=2e-3)
    assert cell.hy == pytest.approx(0.1, rel=2e-3)
    square = zhang.build_paper_cell(0.71, 1, 1.0, h=0.1)
    assert square.shape == (320, 320)


@pytest.mark.parametrize("family", zhang.SEED_FAMILIES)
def test_seed_families_are_deterministic_and_in_exact_flux_sector(family):
    cell = zhang.build_paper_cell(0.86, 4, 1.5, h=4.0)
    first = zhang.make_seed(cell, 0.86, family=family, seed_index=3)
    second = zhang.make_seed(cell, 0.86, family=family, seed_index=3)
    assert first.psi_s == pytest.approx(second.psi_s)
    assert first.psi_d == pytest.approx(second.psi_d)
    assert first.vector_potential == pytest.approx(0)
    operators = tdgl.MagneticPeriodicOperators(cell)
    assert operators.vortex_count(first.psi_s, first.vector_potential) == 4
    assert operators.vortex_count(first.psi_d, first.vector_potential) == 4


def test_periodic_resample_preserves_constant_and_shape():
    values = np.full((5, 7), 2 - 3j)
    result = zhang.periodic_resample(values, (8, 11))
    assert result.shape == (8, 11)
    assert result == pytest.approx(2 - 3j)


def test_output_directory_validation_rejects_nested_symlink(tmp_path):
    root = tmp_path / "run"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "linked").symlink_to(outside, target_is_directory=True)
    with pytest.raises(RuntimeError, match="symlinked output"):
        zhang._validate_output_directory_path(root / "linked" / "point", root)


def test_figure_targets_and_paper_parallelism_are_complete():
    branches = zhang.generate_branches("paper")
    assert len(branches) == 256
    assert len({branch["branch_id"] for branch in branches}) == 256
    targets = {target for branch in branches for target in branch.get("figures", ())}
    assert {f"figure_{index}" for index in range(2, 8)} <= targets
    assert "control_table_i" in targets
    assert "control_kappa_2" in targets
    assert "control_kappa_infinity" in targets

    random_branches = [
        branch for branch in branches if branch["seed_family"] == "random"
    ]
    assert len(random_branches) == 234
    assert all(len(branch["aspect_ratios"]) == 1 for branch in random_branches)
    assert set(branch["aspect_ratios"][0] for branch in random_branches) == set(
        zhang.PRESETS["paper"].aspect_ratios
    )

    manifest = zhang.build_task_manifest("paper", max_tasks=256)
    assert manifest["task_count"] == 256
    assert manifest["scientific_branch_count"] == 256
    assert all(len(task["branch_ids"]) == 1 for task in manifest["tasks"])
    assert all(
        not Path(task["relative_directory"]).is_absolute() for task in manifest["tasks"]
    )
    storage = manifest["storage"]
    assert storage["numerical_point_count"] == 472
    assert storage["checkpoint_policy"].startswith("one final frame")
    assert storage["maximum_inflight_frames_per_task"] == 2
    assert storage["estimated_peak_bytes"] == 14_569_488_174
    assert storage["estimated_peak_bytes"] < storage["budget_bytes"]
    assert storage["budget_bytes"] == 15_000_000_000


def test_paper_plan_rejects_a_storage_budget_below_its_peak_estimate():
    with pytest.raises(ValueError, match="storage budget"):
        zhang.build_task_manifest("paper", max_tasks=256, storage_budget_gb=11)


def test_solver_options_bound_adaptive_step_and_keep_initial_final_only(tmp_path):
    numerics = zhang.resolved_numerics("paper")
    options = zhang.make_solver_options(numerics, tmp_path / "point.h5", True)
    assert options.dt_init == options.dt_max == pytest.approx(1e-3)
    assert options.adaptive is True
    assert options.max_solve_retries == 10
    assert options.adaptive_time_step_multiplier == pytest.approx(0.25)
    assert options.include_screening is True
    assert options.terminal_psi is None
    assert options.save_every == 1_000_000_000
    assert options.progress_interval == numerics["equilibrium_window"]


def test_plan_is_idempotent_preserves_logs_and_rejects_changes(tmp_path):
    output = tmp_path / "run"
    logs = output / "logs"
    logs.mkdir(parents=True)
    sentinel = logs / "scheduler.log"
    sentinel.write_text("keep", encoding="utf-8")

    first = zhang.plan_run(output, preset="smoke", max_tasks=24)
    second = zhang.plan_run(output, preset="smoke", max_tasks=24)
    assert first == second
    assert sentinel.read_text(encoding="utf-8") == "keep"
    manifest = json.loads((output / zhang.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["task_count"] == 24
    assert len(list((output / "tasks").glob("task-*-shard"))) == 24
    assert not (output / "_PLAN_READY").exists()

    with pytest.raises(RuntimeError, match="incompatible"):
        zhang.plan_run(output, preset="quick", max_tasks=24)


def test_empty_shard_is_idempotent_and_writes_success_marker(tmp_path):
    output = tmp_path / "run"
    zhang.plan_run(output, preset="smoke", max_tasks=24)
    manifest = json.loads((output / zhang.MANIFEST_NAME).read_text(encoding="utf-8"))
    empty = next(task for task in manifest["tasks"] if not task["branch_ids"])
    first = zhang.run_task(output, empty["task_id"])
    second = zhang.run_task(output, empty["task_id"])
    assert first == second
    task_dir = output / empty["relative_directory"]
    assert (task_dir / "_SUCCESS.json").is_file()
    assert not (task_dir / "_FAILED.json").exists()
    assert not (output / "_SUCCESS").exists()


def test_failure_metadata_is_durable(tmp_path, monkeypatch):
    output = tmp_path / "run"
    zhang.plan_run(output, preset="smoke", max_tasks=21)

    def fail(*_args, **_kwargs):
        raise RuntimeError("intentional test failure")

    monkeypatch.setattr(zhang, "_run_branch", fail)
    with pytest.raises(RuntimeError, match="intentional"):
        zhang.run_task(output, 1)
    task_dir = output / "tasks/task-0001-shard"
    failure = json.loads((task_dir / "_FAILED.json").read_text(encoding="utf-8"))
    assert failure["status"] == "failed"
    assert failure["error_type"] == "RuntimeError"
    assert not (task_dir / "_SUCCESS.json").exists()


def test_orderly_deadline_uses_resumable_interruption_metadata(tmp_path):
    output = tmp_path / "run"
    zhang.plan_run(output, preset="smoke", max_tasks=24)
    manifest = json.loads((output / zhang.MANIFEST_NAME).read_text(encoding="utf-8"))
    branches = {branch["branch_id"]: branch for branch in manifest["branches"]}
    task = next(
        task
        for task in manifest["tasks"]
        if task["branch_ids"]
        and branches[task["branch_ids"][0]]["kind"] == "relaxation"
    )

    with pytest.raises(tdgl.MagneticPeriodicCheckpointInterrupt):
        zhang.run_task(output, task["task_id"], wall_time_limit_seconds=1e-9)

    task_dir = output / task["relative_directory"]
    interruption = json.loads(
        (task_dir / "_INTERRUPTED.json").read_text(encoding="utf-8")
    )
    assert interruption["status"] == "interrupted"
    assert interruption["error_type"] == "MagneticPeriodicCheckpointInterrupt"
    assert not (task_dir / "_FAILED.json").exists()


def test_compatible_completed_points_can_be_imported_and_moved(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    zhang.plan_run(source, preset="smoke", max_tasks=24)
    zhang.plan_run(destination, preset="smoke", max_tasks=24)
    manifest = json.loads((source / zhang.MANIFEST_NAME).read_text(encoding="utf-8"))
    branches = {branch["branch_id"]: branch for branch in manifest["branches"]}
    task = next(
        task
        for task in manifest["tasks"]
        if task["branch_ids"]
        and branches[task["branch_ids"][0]]["kind"] == "relaxation"
    )
    branch = branches[task["branch_ids"][0]]
    zhang.run_task(source, task["task_id"])
    unfinished_task = next(
        candidate
        for candidate in manifest["tasks"]
        if candidate["task_id"] != task["task_id"]
        and candidate["branch_ids"]
        and branches[candidate["branch_ids"][0]]["kind"] == "relaxation"
    )
    unfinished_branch = branches[unfinished_task["branch_ids"][0]]
    unfinished_point = (
        source
        / unfinished_task["relative_directory"]
        / "branches"
        / unfinished_branch["branch_id"]
        / "points"
        / zhang._point_name(0, unfinished_branch["aspect_ratios"][0])
    )
    unfinished_point.mkdir(parents=True)
    (unfinished_point / "solution.h5").write_bytes(b"unusable old partial")

    summary = zhang.import_completed_points(
        destination, source, move=True, prune_incomplete_source=True
    )

    assert summary["imported_point_count"] == len(branch["aspect_ratios"])
    assert summary["moved_point_count"] == summary["imported_point_count"]
    assert summary["pruned_incomplete_point_count"] == 1
    assert not unfinished_point.exists()
    destination_task = destination / task["relative_directory"]
    source_task = source / task["relative_directory"]
    assert len(list(destination_task.glob("branches/*/points/*/result.json"))) == len(
        branch["aspect_ratios"]
    )
    assert not list(source_task.glob("branches/*/points/*/result.json"))
    result = zhang.run_task(destination, task["task_id"])
    assert result["status"] == "complete"
    assert (destination_task / "_SUCCESS.json").is_file()


def test_aggregate_rejects_incomplete_array_atomically(tmp_path):
    output = tmp_path / "run"
    zhang.plan_run(output, preset="smoke", max_tasks=24)
    manifest = json.loads((output / zhang.MANIFEST_NAME).read_text(encoding="utf-8"))
    empty = next(task for task in manifest["tasks"] if not task["branch_ids"])
    zhang.run_task(output, empty["task_id"])
    with pytest.raises(RuntimeError, match="incomplete"):
        zhang.aggregate_run(output)
    status = json.loads((output / "aggregate/status.json").read_text(encoding="utf-8"))
    assert status["status"] == "incomplete"
    assert empty["task_id"] not in status["incomplete_task_ids"]
    assert not (output / "_SUCCESS").exists()


def test_aggregate_rejects_complete_branch_with_missing_planned_points(tmp_path):
    output = tmp_path / "run"
    zhang.plan_run(output, preset="smoke", max_tasks=24)
    manifest = json.loads((output / zhang.MANIFEST_NAME).read_text(encoding="utf-8"))
    branches = {branch["branch_id"]: branch for branch in manifest["branches"]}
    task = next(
        task
        for task in manifest["tasks"]
        if len(task["branch_ids"]) == 1
        and branches[task["branch_ids"][0]]["kind"] == "relaxation"
    )
    branch = branches[task["branch_ids"][0]]
    task_dir = output / task["relative_directory"]
    branch_result = {
        "status": "complete",
        "kind": branch["kind"],
        "branch_id": branch["branch_id"],
        "figures": branch["figures"],
        "points": [],
    }
    common = {
        "status": "complete",
        "task_id": task["task_id"],
        "manifest_signature": manifest["signature"],
    }
    zhang._atomic_json(task_dir / "_SUCCESS.json", common)
    zhang._atomic_json(
        task_dir / "result.json", {**common, "branch_results": [branch_result]}
    )

    with pytest.raises(RuntimeError, match="incomplete"):
        zhang.aggregate_run(output)
    status = json.loads((output / "aggregate/status.json").read_text(encoding="utf-8"))
    assert task["task_id"] in status["incomplete_task_ids"]
    assert "point count" in status["validation_errors"][str(task["task_id"])]


def test_incomplete_checkpoint_is_discarded_for_deterministic_restart(tmp_path):
    checkpoint = tmp_path / "solution.h5"
    with h5py.File(checkpoint, "w") as h5file:
        h5file.attrs["complete"] = False
    with pytest.raises(IOError, match="incomplete"):
        zhang.compact_completed_checkpoint(checkpoint)
    assert zhang.discard_incomplete_checkpoint(checkpoint) is True
    assert not checkpoint.exists()

    with h5py.File(checkpoint, "w") as h5file:
        h5file.attrs["complete"] = True
    assert zhang.discard_incomplete_checkpoint(checkpoint) is False
    assert checkpoint.is_file()

    unreadable = tmp_path / "unreadable.h5"
    unreadable.write_bytes(b"not an HDF5 file")
    with pytest.raises(IOError, match="refusing to delete"):
        zhang.discard_incomplete_checkpoint(unreadable)
    assert unreadable.read_bytes() == b"not an HDF5 file"
    assert (
        zhang.discard_incomplete_checkpoint(unreadable, discard_unreadable=True) is True
    )
    assert not unreadable.exists()


def test_completed_checkpoint_compaction_keeps_a_loadable_final_frame(tmp_path):
    from tdgl.magnetic_periodic.solution import (
        HDF5_BACKEND,
        LATEST_HDF5_SCHEMA_VERSION,
        options_to_json,
        write_frame_components,
    )

    checkpoint = tmp_path / "solution.h5"
    cell = zhang.build_paper_cell(0.86, 2, 1.5, h=4.0)
    options = zhang.make_solver_options(
        zhang.resolved_numerics("smoke"), checkpoint, True
    )
    final_s = np.full(cell.shape, 0.25 + 0.75j)
    final_d = np.full(cell.shape, 0.5 - 0.125j)
    with h5py.File(checkpoint, "w") as h5file:
        h5file.attrs["backend"] = HDF5_BACKEND
        h5file.attrs["schema_version"] = LATEST_HDF5_SCHEMA_VERSION
        h5file.attrs["model_type"] = type(cell.layer.model).__name__
        h5file.attrs["complete"] = True
        h5file.attrs["total_seconds"] = 1.25
        h5file.attrs["final_step"] = 7
        h5file.attrs["final_time"] = 0.007
        cell.to_hdf5(h5file.create_group("cell"))
        h5file.create_group("options").attrs["json"] = options_to_json(options)
        data = h5file.create_group("data", track_order=True)
        for index, (step, time_value, psi_s, psi_d) in enumerate(
            (
                (0, 0.0, np.zeros(cell.shape), np.ones(cell.shape)),
                (7, 0.007, final_s, final_d),
            )
        ):
            frame = data.create_group(str(index))
            frame.attrs["step"] = step
            frame.attrs["time"] = time_value
            frame.attrs["dt"] = 0.0 if index == 0 else 0.001
            frame.attrs["equilibrium_reached"] = bool(index)
            write_frame_components(frame, (psi_s, psi_d), model=cell.layer.model)
            frame["vector_potential"] = np.zeros((2,) + cell.shape)
            frame["supercurrent"] = np.zeros((2,) + cell.shape)
            frame["normal_current"] = np.zeros((2,) + cell.shape)
            frame["epsilon"] = np.ones(cell.shape)

    zhang.ensure_checkpoint_identity(
        checkpoint,
        manifest_signature="manifest-digest",
        point_signature="point-digest",
        branch_id="branch-id",
        point_index=3,
    )
    malformed = tmp_path / "malformed-complete.h5"
    malformed.write_bytes(checkpoint.read_bytes())
    with h5py.File(malformed, "r+") as h5file:
        h5file.attrs["final_step"] = 999
    malformed_bytes = malformed.read_bytes()
    with pytest.raises(IOError, match="final metadata"):
        zhang.compact_completed_checkpoint(malformed)
    assert malformed.read_bytes() == malformed_bytes
    assert not malformed.with_name(malformed.name + ".compact.tmp").exists()

    before = tdgl.MagneticPeriodicSolution.from_hdf5(str(checkpoint))
    assert before.num_frames == 2
    storage = zhang.compact_completed_checkpoint(checkpoint)
    after = tdgl.MagneticPeriodicSolution.from_hdf5(str(checkpoint))
    assert storage["compacted"] is True
    assert storage["frames_before"] == 2
    assert storage["frames_after"] == 1
    assert storage["bytes_after"] < storage["bytes_before"]
    assert after.num_frames == 1
    assert after.final_step == 7
    assert after.final_time == pytest.approx(0.007)
    assert after.psi_s == pytest.approx(final_s)
    assert after.psi_d == pytest.approx(final_d)
    with h5py.File(checkpoint, "r") as h5file:
        assert h5file.attrs["reproduction_manifest_signature"] == "manifest-digest"
        assert h5file.attrs["reproduction_point_signature"] == "point-digest"
        assert h5file.attrs["reproduction_branch_id"] == "branch-id"
        assert h5file.attrs["reproduction_point_index"] == 3
    repeated = zhang.compact_completed_checkpoint(checkpoint)
    assert repeated["compacted"] is False
    assert repeated["bytes_after"] == storage["bytes_after"]
    checkpoint_bytes = checkpoint.read_bytes()
    with pytest.raises(RuntimeError, match="identity conflict"):
        zhang.ensure_checkpoint_identity(
            checkpoint,
            manifest_signature="different-manifest",
            point_signature="point-digest",
            branch_id="branch-id",
            point_index=3,
        )
    assert checkpoint.read_bytes() == checkpoint_bytes
    linked = tmp_path / "linked-solution.h5"
    linked.symlink_to(checkpoint)
    with pytest.raises(IOError, match="symlinked checkpoint"):
        zhang.compact_completed_checkpoint(linked)
    assert checkpoint.read_bytes() == checkpoint_bytes

    missing_identity = tmp_path / "missing-identity.h5"
    missing_identity.write_bytes(checkpoint_bytes)
    with h5py.File(missing_identity, "r+") as h5file:
        del h5file.attrs["reproduction_point_signature"]
    with pytest.raises(RuntimeError, match="missing or conflicting"):
        zhang.validate_checkpoint_identity(
            missing_identity,
            manifest_signature="manifest-digest",
            point_signature="point-digest",
            branch_id="branch-id",
            point_index=3,
        )

    hardlink = tmp_path / "hardlinked-solution.h5"
    os.link(checkpoint, hardlink)
    with pytest.raises(IOError, match="nonprivate regular"):
        zhang.compact_completed_checkpoint(hardlink)


def test_signal_handlers_replace_inherited_ignored_signals():
    handled = [
        getattr(signal, name)
        for name in ("SIGINT", "SIGTERM", "SIGUSR1", "SIGUSR2")
        if hasattr(signal, name)
    ]
    old = {value: signal.getsignal(value) for value in handled}
    try:
        for value in handled:
            signal.signal(value, signal.SIG_IGN)
        zhang.install_signal_handlers()
        for value in handled:
            assert signal.getsignal(value) is zhang.request_stop
    finally:
        for value, handler in old.items():
            signal.signal(value, handler)


def test_cli_contract_uses_one_based_task_and_shard_ids():
    parser = zhang.build_parser()
    plan = parser.parse_args(
        ["plan", "--preset", "paper", "--output-directory", "run", "--max-tasks", "256"]
    )
    assert plan.max_tasks == 256
    task = parser.parse_args(
        ["run-task", "--output-directory", "run", "--task-id", "17"]
    )
    assert task.task_id == 17
    shard = parser.parse_args(
        [
            "run-shard",
            "--manifest",
            "run/zhang_2020_manifest.json",
            "--output-directory",
            "run",
            "--shard-index",
            "3",
            "--shard-count",
            "256",
            "--resume",
        ]
    )
    assert shard.shard_index == 3
    assert shard.shard_count == 256
    assert shard.resume
