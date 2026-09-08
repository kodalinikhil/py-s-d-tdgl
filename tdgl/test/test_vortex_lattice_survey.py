import csv
import json
import math
from itertools import product

import h5py
import numpy as np
import pytest

from my_scripts.simulations import simulate_vortex_lattice_survey as survey


@pytest.fixture(scope="module")
def survey_plans(tmp_path_factory):
    """Build the complete production schedule in two independent roots."""
    roots = [
        tmp_path_factory.mktemp(f"vortex-survey-plan-{index}") for index in range(2)
    ]
    manifests = [
        survey.plan_run(
            root,
            preset="survey",
            source_digest="test-source-digest",
        )
        for root in roots
    ]
    return roots, manifests


@pytest.fixture(scope="module")
def completed_smoke_survey(tmp_path_factory):
    root = tmp_path_factory.mktemp("vortex-survey-smoke")
    manifest = survey.plan_run(root, preset="smoke", source_digest="test-source-digest")
    for task_id in range(1, survey.TASK_COUNT + 1):
        result = survey.run_task(root, task_id)
        assert result["status"] == "complete"
    return root, manifest


def _triangulated_area(sites, elements):
    triangles = sites[elements]
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    twice_area = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    return 0.5 * np.sum(np.abs(twice_area))


def test_survey_plan_has_256_states_and_complete_cartesian_coverage(survey_plans):
    roots, manifests = survey_plans
    root, manifest = roots[0], manifests[0]

    expected_fields = (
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
    assert manifest["science"]["preset"] == "survey"
    assert survey.SURVEY_FIELDS == expected_fields
    assert manifest["science"]["fields"] == list(survey.SURVEY_FIELDS)
    assert manifest["science"]["numerics"]["mesh_spacing"] == 0.1
    assert manifest["science"]["numerics"]["boundary_spacing"] == 0.09
    assert manifest["science"]["numerics"]["equilibrium_window"] == 4_000
    assert manifest["science"]["numerics"]["save_every"] == 40_000
    assert manifest["science"]["numerics"]["progress_interval"] == 40_000
    assert manifest["science"]["mesh_protocol"]["nominal_side_length"] == 0.1
    assert (
        manifest["science"]["mesh_protocol"]["maximum_boundary_sample_spacing"]
        == 0.09
    )
    assert manifest["task_count"] == survey.TASK_COUNT == 16
    assert manifest["state_count"] == 256
    assert len(manifest["tasks"]) == 16

    expected_branches = set(product(survey.GEOMETRY_KEYS, survey.MODEL_KEYS))
    actual_branches = {(task["geometry"], task["model"]) for task in manifest["tasks"]}
    assert actual_branches == expected_branches
    assert all(
        len(task["points"]) == len(survey.SURVEY_FIELDS) for task in manifest["tasks"]
    )

    actual_states = {
        (point["geometry"], point["model"], point["reduced_field"])
        for task in manifest["tasks"]
        for point in task["points"]
    }
    expected_states = set(
        product(survey.GEOMETRY_KEYS, survey.MODEL_KEYS, survey.SURVEY_FIELDS)
    )
    assert actual_states == expected_states
    assert [
        point["state_id"] for task in manifest["tasks"] for point in task["points"]
    ] == list(range(1, 257))

    expected_areas = {
        "square": 64.0,
        "octagon": 32.0 * math.sqrt(2.0),
        "hexagon": 24.0 * math.sqrt(3.0),
        "circle": 16.0 * math.pi,
    }
    for geometry, mesh_record in manifest["meshes"].items():
        sites, elements = survey._load_mesh(root, mesh_record)
        all_mesh_edges = np.vstack(
            (
                elements[:, (0, 1)],
                elements[:, (1, 2)],
                elements[:, (0, 2)],
            )
        )
        mesh_edges, edge_counts = np.unique(
            np.sort(all_mesh_edges, axis=1), axis=0, return_counts=True
        )
        edge_lengths = np.linalg.norm(
            sites[mesh_edges[:, 1]] - sites[mesh_edges[:, 0]], axis=1
        )
        boundary_edge_lengths = edge_lengths[edge_counts == 1]
        bounds = np.asarray(mesh_record["bounding_box"], dtype=float)
        assert np.all(bounds >= -4.0 - 1e-12)
        assert np.all(bounds <= 4.0 + 1e-12)
        assert np.all(sites >= np.array([-4.0, -4.0]) - 1e-12)
        assert np.all(sites <= np.array([4.0, 4.0]) + 1e-12)
        assert _triangulated_area(sites, elements) == pytest.approx(
            mesh_record["film_area"], rel=5e-12, abs=5e-12
        )
        tolerance = 5e-4 if geometry == "circle" else 5e-12
        assert mesh_record["film_area"] == pytest.approx(
            expected_areas[geometry], rel=tolerance
        )
        assert mesh_record["target_edge_length"] == 0.1
        assert mesh_record["boundary_target_edge_length"] == 0.09
        assert np.median(edge_lengths) == pytest.approx(0.1, rel=2e-3)
        assert np.max(boundary_edge_lengths) <= 0.09 + 1e-12
        assert mesh_record["median_edge_length"] == pytest.approx(
            np.median(edge_lengths), rel=5e-12
        )
        assert mesh_record["p95_edge_length"] == pytest.approx(
            np.percentile(edge_lengths, 95.0), rel=5e-12
        )
        assert mesh_record["min_edge_length"] == pytest.approx(
            np.min(edge_lengths), rel=5e-12
        )
        assert mesh_record["max_edge_length"] == pytest.approx(
            np.max(edge_lengths), rel=5e-12
        )
        assert np.max(edge_lengths) < 0.15

    # Planning an existing run is validation-only and must retain its identity.
    repeated = survey.plan_run(
        root,
        preset="survey",
        source_digest="test-source-digest",
    )
    assert repeated["signature"] == manifest["signature"]


def test_mesh_and_task_hashes_are_deterministic_across_output_roots(survey_plans):
    roots, manifests = survey_plans
    first, second = manifests

    assert first["science"] == second["science"]
    assert [task["signature"] for task in first["tasks"]] == [
        task["signature"] for task in second["tasks"]
    ]
    for geometry in survey.GEOMETRY_KEYS:
        first_record = first["meshes"][geometry]
        second_record = second["meshes"][geometry]
        assert first_record["arrays_sha256"] == second_record["arrays_sha256"]
        assert first_record["file_sha256"] == second_record["file_sha256"]
        first_sites, first_elements = survey._load_mesh(roots[0], first_record)
        second_sites, second_elements = survey._load_mesh(roots[1], second_record)
        assert np.array_equal(first_sites, second_sites)
        assert np.array_equal(first_elements, second_elements)


def test_manifest_tampering_is_rejected(tmp_path):
    root = tmp_path / "tampered"
    survey.plan_run(root, preset="smoke", source_digest="test-source-digest")
    path = root / survey.MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["science"]["field_axis"]["name"] = "tampered-field-axis"
    survey._atomic_json(path, manifest)

    with pytest.raises(RuntimeError, match="manifest signature mismatch"):
        survey.load_manifest(root, verify_meshes=False)


def test_smoke_task_is_idempotent_and_checkpoint_identity_is_durable(
    completed_smoke_survey, monkeypatch
):
    root, manifest = completed_smoke_survey
    task = manifest["tasks"][0]
    point = task["points"][0]
    point_dir = root / point["relative_directory"]
    checkpoint = point_dir / "solution.h5"
    result_path = point_dir / "result.json"
    original_checkpoint_digest = survey._sha256_file(checkpoint)
    original_result = result_path.read_bytes()

    survey._validate_checkpoint_identity(checkpoint, manifest, task, point)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["status"] == "complete"
    assert result["equilibrium_reached"] is True
    assert result["checkpoint_sha256"] == original_checkpoint_digest
    assert result["manifest_signature"] == manifest["signature"]
    assert result["task_signature"] == task["signature"]
    assert result["point_signature"] == point["signature"]
    with h5py.File(checkpoint, "r") as h5file:
        assert len(h5file["data"]) == 1
        assert (
            h5file.attrs[survey.CHECKPOINT_IDENTITY["manifest_signature"]]
            == manifest["signature"]
        )
        assert h5file.attrs[survey.CHECKPOINT_IDENTITY["task_id"]] == task["task_id"]

    def unexpected_solve(*_args, **_kwargs):
        raise AssertionError("an idempotent task must not invoke the solver")

    monkeypatch.setattr(survey.tdgl, "solve", unexpected_solve)
    survey._atomic_json(root / "_SUCCESS.json", {"status": "stale"})
    repeated = survey.run_task(root, task["task_id"])
    assert repeated["status"] == "complete"
    assert not (root / "_SUCCESS.json").exists()
    assert survey._sha256_file(checkpoint) == original_checkpoint_digest
    assert result_path.read_bytes() == original_result
    assert not list(point_dir.glob("solution-*.h5"))


def test_fields_in_a_branch_use_sequential_continuation(tmp_path, monkeypatch):
    root = tmp_path / "two-field-continuation"
    survey.plan_run(
        root,
        preset="smoke",
        fields=(0.0, 0.1),
        source_digest="test-source-digest",
    )
    original_solve = survey.tdgl.solve
    seeds = []

    def recording_solve(*args, **kwargs):
        seeds.append(kwargs.get("seed_solution"))
        return original_solve(*args, **kwargs)

    monkeypatch.setattr(survey.tdgl, "solve", recording_solve)
    result = survey.run_task(root, 2)

    assert result["point_count"] == 2
    assert seeds[0] is None
    assert seeds[1] is not None
    assert seeds[1].tdgl_data.state["equilibrium_reached"]


def test_field_wave_runs_exactly_one_point_and_requires_predecessor(
    tmp_path, monkeypatch
):
    root = tmp_path / "field-wave"
    manifest = survey.plan_run(
        root,
        preset="smoke",
        fields=(0.0, 0.1, 0.2),
        source_digest="test-source-digest",
    )
    task = manifest["tasks"][0]
    calls = []
    original_solve = survey.tdgl.solve

    def recording_solve(*args, **kwargs):
        calls.append(kwargs.get("seed_solution"))
        return original_solve(*args, **kwargs)

    monkeypatch.setattr(survey.tdgl, "solve", recording_solve)

    with pytest.raises(RuntimeError, match="Missing committed predecessor point 0"):
        survey.run_task(root, task["task_id"], point_index=1)
    assert calls == []

    first = survey.run_task(root, task["task_id"], point_index=0)
    assert first["scope"] == "point"
    assert first["point_index"] == 0
    assert len(calls) == 1
    assert calls[0] is None
    assert not (root / task["relative_directory"] / "_SUCCESS.json").exists()

    second = survey.run_task(root, task["task_id"], point_index=1)
    assert second["scope"] == "point"
    assert second["point_index"] == 1
    assert len(calls) == 2
    assert calls[1] is not None
    assert calls[1].tdgl_data.state["equilibrium_reached"]
    assert not (root / task["relative_directory"] / "_SUCCESS.json").exists()

    final = survey.run_task(root, task["task_id"], point_index=2)
    assert final["status"] == "complete"
    assert final["point_count"] == 3
    assert len(calls) == 3
    assert calls[2] is not None
    assert (root / task["relative_directory"] / "_SUCCESS.json").is_file()


def test_completed_smoke_survey_aggregates_all_models_and_geometries(
    completed_smoke_survey,
):
    root, manifest = completed_smoke_survey
    status = survey.aggregate_run(root, skip_plots=True)

    assert status["status"] == "complete"
    assert status["manifest_signature"] == manifest["signature"]
    assert status["task_count"] == 16
    assert status["state_count"] == 16
    assert status["equilibrium_count"] == 16
    states = json.loads(
        (root / "aggregate" / "states.json").read_text(encoding="utf-8")
    )
    assert len(states) == 16
    assert [state["state_id"] for state in states] == list(range(1, 17))
    assert {
        (state["geometry"], state["model"], state["reduced_field"]) for state in states
    } == set(product(survey.GEOMETRY_KEYS, survey.MODEL_KEYS, survey.SMOKE_FIELDS))

    with (root / "aggregate" / "states.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16
    assert {row["geometry"] for row in rows} == set(survey.GEOMETRY_KEYS)
    assert {row["model"] for row in rows} == set(survey.MODEL_KEYS)
    assert json.loads((root / "_SUCCESS.json").read_text(encoding="utf-8")) == status
