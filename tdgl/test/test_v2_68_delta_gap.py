"""Delta gap-solve instances (S3 release scan, 19 December 2026): build, check, preview, collect, gates layout.

The build needs the wave-0 parent records in the repository; it is skipped without them.
No allocation, CUDA or production numerics: ``entry.py check`` runs the row path on an 8x8 CPU fixture.
"""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "my_scripts/workflows/v2_68_20261125"), str(ROOT)]

from v2_68 import common as C, rows as R  # noqa: E402

G1A = ROOT / R.G1A_RECORDS[0]


def test_dense_budget_is_unchanged_up_to_68_and_raised_only_for_larger_cells():
    for cells, budget in ((56, C.DENSE_BUDGET), (68, C.DENSE_BUDGET), (80, C.LARGE_CELL_BUDGET),
                          (96, C.LARGE_CELL_BUDGET)):
        config = C.solver_config(SimpleNamespace(n_sites=cells * cells))
        assert config.memory_budget_bytes == budget and config.max_sites == max(1024, cells * cells)
        config.check(cells * cells)
    with pytest.raises(ValueError, match="large-cell budget"):
        C.solver_config(SimpleNamespace(n_sites=112 * 112))


def test_s3_rows_are_the_disfavored_did_chirality_in_larger_cells():
    assert R.RELEASE_SCAN == ("S3_A5p_80", "S3_A5p_96")
    for name, cells in zip(R.RELEASE_SCAN, (80, 96)):
        spec = R.ROWS[name]
        assert (spec["parent"], spec["chirality"], spec["arrangement"], spec["cells"]) == (
            "A5_did", 1, "square", cells)
        assert R.cores("square", cells) == [(cells // 4, cells // 4), (3 * cells // 4, 3 * cells // 4)]


@pytest.mark.skipif(not G1A.is_file(), reason="wave-0 parent records not in this checkout")
def test_delta_gap_instance_builds_checks_previews_and_collects(tmp_path):
    import prepare as P

    built = P.build_delta_gap("v2_gap_fixture_r1", ["S2_A1"], ladder=[8], job_name="v2_gap_fx",
                              purpose="test", output=tmp_path)
    root = tmp_path / built["name"]
    protocol = json.loads((root / "protocol.json").read_text())
    assert protocol["kind"] == "gap" and protocol["rows"] == ["S2_A1"] and protocol["method"] == "dense_gpu"
    assert (root / "release.pin").read_text().strip() == built["pin"]
    with pytest.raises(FileExistsError):
        P.build_delta_gap("v2_gap_fixture_r1", ["S2_A1"], ladder=[8], job_name="v2_gap_fx", purpose="test",
                          output=tmp_path, check=False)

    preview = subprocess.run(["bash", str(root / "stage.sh"), "preview"], capture_output=True, text=True,
                             check=True, env={"DELTA_STAGE_PYTHON": sys.executable, "PATH": "/usr/bin:/bin"})
    assert "--job-name=v2_gap_fx" in preview.stdout and "--array=0%1" in preview.stdout

    results = tmp_path / "snapshot" / "results"
    attempt = results / "S2_A1" / "1234567"
    attempt.mkdir(parents=True)
    (attempt / "row.json").write_text(json.dumps(dict(status="wall_budget", stages=[
        dict(name="stage0_anderson8", status="wall_budget", iteration=7)])))
    subprocess.run([sys.executable, "-B", str(root / "entry.py"), "collect", str(results), built["pin"]],
                   check=True, capture_output=True)
    summary = json.loads((results / "gap_summary.json").read_text())
    assert summary["kind"] == "gap" and summary["scientific_acceptance"] is False
    assert summary["status"]["S2_A1"]["status"] == "wall_budget"
    assert summary["status"]["S2_A1"]["attempt"] == "1234567"


def test_gates_delta_layout_reads_the_single_attempt(tmp_path):
    sys.path.insert(0, str(ROOT / "my_scripts/reports"))
    import v2_gates

    assert v2_gates.row_folder(tmp_path, "R", False) == tmp_path / "results" / "R"
    assert v2_gates.row_folder(tmp_path, "R", True) == tmp_path / "results" / "R"
    (tmp_path / "results" / "R" / "111").mkdir(parents=True)
    assert v2_gates.row_folder(tmp_path, "R", True) == tmp_path / "results" / "R" / "111"
    (tmp_path / "results" / "R" / "222").mkdir()
    with pytest.raises(Exception, match="one attempt"):
        v2_gates.row_folder(tmp_path, "R", True)


def test_delta_gap_bindings_must_cover_exactly_the_rows(tmp_path):
    import prepare as P

    with pytest.raises(ValueError, match="cover exactly"):
        P.build_delta_gap("v2_gap_bind_r1", ["S3_A5p_96"], ladder=[8], job_name="v2_gap_fx", purpose="test",
                          output=tmp_path, check=False, bindings={"S3_A5p_80": {}})
    assert not (tmp_path / "v2_gap_bind_r1").exists()
