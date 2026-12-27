"""v2 stage tooling: Hoffman entry points and a fixture Delta stability instance.

Nothing here contacts a cluster: Slurm commands are replaced by fakes. The
fixture instance is a 12x12 endpoint; its shipped row table gains the fixture
row and its pin is recomputed, so the instance's own CLI runs unchanged.
"""
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "my_scripts/workflows/v2_68_20261125"
sys.path[:0] = [str(HERE), str(ROOT)]

from v2_68 import gap as G, observe as O, rows as R  # noqa: E402
import prepare  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
FIXTURE = dict(parent="fixture", chirality=None, arrangement="square", cells=12, label="fixture s")


@pytest.fixture
def row(monkeypatch):
    monkeypatch.setitem(R.ROWS, "FX", dict(FIXTURE))
    return "FX"


def seed_root(root, row):
    from my_scripts.reports import bulk_gap_matching as bg

    parent = bg.bulk_problem("standard", onsite=2.6)
    problem = R.cell_problem(parent, 12, row)
    gap, _ = R.build_seed(problem, parent, bg.gap_from_channels(parent, dict(s0=0.3)), row)
    R.write_seed_input(root, row, problem, gap, dict(parent_label="fixture"))
    return problem


def fake_allocation(protocol, task):
    return dict(array_job_id="1", task=task, fake=True)


def test_gap_entry_point_runs_the_protocol_ladder(tmp_path, row, monkeypatch):
    seed_root(tmp_path, row)
    (tmp_path / "protocol.json").write_text(json.dumps(dict(
        kind="gap", rows=[row], ladder=[2], plain_confirmation=True, method="dense",
        resources=dict(budget_seconds=3600))))
    monkeypatch.setattr(G, "allocation", fake_allocation)
    result = G.run(tmp_path, "0" * 64, 0, 3600)
    assert result["status"] == "plain_confirmed"
    with pytest.raises(FileExistsError):
        G.run(tmp_path, "0" * 64, 0, 3600)  # one execution per task and instance
    assert G.preflight(tmp_path, "0" * 64)["rows"][row]["eigensolves_per_evaluation"] == {"2": 2}


def test_timing_lane_entry_point(tmp_path, row, monkeypatch):
    seed_root(tmp_path, row)
    (tmp_path / "protocol.json").write_text(json.dumps(dict(
        kind="observe_timing", rows=[row], lanes=1, samples_per_lane=2,
        resources=dict(budget_seconds=3600))))
    monkeypatch.setattr(G, "allocation", fake_allocation)
    monkeypatch.setattr(O, "OBSERVATION_GRIDS", (("ordinary", 2), ("ordinary", 4), ("shifted", 4)))
    result = O.run(tmp_path, "0" * 64, 0, 3600)
    assert result["done"] == 2 and not result["complete"]
    lane = json.loads((tmp_path / "results" / row / "lane_000" / "lane.json").read_text())
    assert lane["timing_only"] and len(lane["measurements"]) == 2
    assert all(m["peak_rss_bytes"] > 0 for m in lane["measurements"])


@pytest.fixture
def delta_instance(tmp_path, row, monkeypatch):
    problem = seed_root(tmp_path / "seed", row)
    _, start, _ = R.load_input(tmp_path / "seed", row)
    (tmp_path / "solve").mkdir()
    G.solve_row(tmp_path / "solve", problem, start, "square", (2,), True, G.Clock(1e9))
    endpoints = {row: dict(source_input=tmp_path / "seed/inputs" / row,
                           checkpoint=tmp_path / "solve/stage1_plain2/checkpoint.h5",
                           audit=dict(passed=True, note="fixture"))}
    info = prepare.build_delta("v2_fixture_delta", endpoints, [f"{row}_Teven_Ieven", f"{row}_Teven_Iodd"],
                               output=tmp_path / "out", check=False)
    root = tmp_path / "out" / "v2_fixture_delta"
    shipped = root / "source/v2_68/rows.py"
    shipped.write_text(shipped.read_text() + f"\nROWS['{row}'] = {FIXTURE!r}\n")
    frozen = json.loads((root / "frozen.json").read_text())
    frozen["source/v2_68/rows.py"] = hashlib.sha256(shipped.read_bytes()).hexdigest()
    (root / "frozen.json").write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")
    pin = hashlib.sha256((root / "frozen.json").read_bytes()).hexdigest()
    (root / "release.pin").write_text(pin + "\n")
    assert info["rows"] == [f"{row}_Teven_Ieven", f"{row}_Teven_Iodd"]
    return root, pin


def load_from(root, name):
    for entry in (str(root), str(root / "source")):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    for module in ("shared", "scheduler", "mac", "entry"):
        sys.modules.pop(module, None)
    return importlib.import_module(name)


def test_delta_instance_check_and_preview(delta_instance):
    root, pin = delta_instance
    check = subprocess.run([sys.executable, "-B", str(root / "entry.py"), "check", pin],
                           capture_output=True, text=True, timeout=900)
    assert check.returncode == 0, check.stderr[-2000:]
    assert "FX_Teven_Ieven: grid 2" in check.stdout and "All inputs" in check.stdout
    preview = subprocess.run([sys.executable, "-B", str(root / "mac.py"), "preview"],
                             capture_output=True, text=True, timeout=120, cwd=root)
    assert preview.returncode == 0, preview.stderr[-2000:]
    assert "--array=0,1%1" in preview.stdout and "/projects/project/cluster_user/v2_fixture_delta" in preview.stdout
    (root / "protocol.json").write_text((root / "protocol.json").read_text().replace("stability", "other"))
    tampered = subprocess.run([sys.executable, "-B", str(root / "entry.py"), "check", pin],
                              capture_output=True, text=True, timeout=120)
    assert tampered.returncode != 0 and "Changed release file" in tampered.stderr


class Answer:
    def __init__(self, stdout, returncode=0, stderr=""):
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr


def test_delta_submission_ledger_fails_closed(delta_instance, monkeypatch):
    root, pin = delta_instance
    scheduler = load_from(root, "scheduler")
    assert scheduler.queue_gpu_jobs("1_2|ghx4|RUNNING|gres/gpu:1\n9|cpu|PENDING|N/A\n")[0]["job_id"] == "1_2"
    assert scheduler.reserved_cpus("5_0|32\n5_1|32\n") == 64
    with pytest.raises(ValueError):
        scheduler.reserved_cpus("5_0|32\n5_0|32\n")
    monkeypatch.setattr(scheduler, "squeue", lambda *a: "")
    monkeypatch.setattr(scheduler.subprocess, "check_output", lambda *a, **k: "MaxTime=2-00:00:00 x")
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: Answer("", 1, "timeout"))
    with pytest.raises(ValueError, match="Unconfirmed submission"):
        scheduler.submit(pin)
    ticket = json.loads((root / "assignments/0001.json").read_text())
    assert "job_id" not in ticket and ticket["command"][ticket["command"].index("--array=0,1%1")]
    with pytest.raises(ValueError, match="already recorded"):
        scheduler.submit(pin)
    monkeypatch.setattr(scheduler, "squeue", lambda *a: "77_0|ghx4|RUNNING|gres/gpu:1" if any("%b" in x for x in a) else "")
    (root / "assignments/0001.json").unlink()
    with pytest.raises(ValueError, match="Another owned GPU job"):
        scheduler.submit(pin)


def test_delta_snapshot_and_mac_inventory_round_trip(delta_instance, monkeypatch, tmp_path):
    root, pin = delta_instance
    scheduler = load_from(root, "scheduler")
    (root / "assignments").mkdir()
    (root / "logs").mkdir()
    (root / "assignments/0001.json").write_text(json.dumps(dict(pin=pin, indices=[0, 1], job_id="4242")))
    attempt = root / "results/FX_Teven_Ieven/4242"
    attempt.mkdir(parents=True)
    (attempt / "partial.json").write_text("{}")
    monkeypatch.setattr(scheduler, "squeue", lambda *a: "")
    scheduler.snapshot(pin)
    archive = next((root / "returns").glob("*.tgz"))
    out = tmp_path / "snap"
    out.mkdir()
    with tarfile.open(archive) as tar:
        tar.extractall(out)
    mac = load_from(root, "mac")
    protocol = json.loads((root / "protocol.json").read_text())
    mac.inventory(out, archive.name[:-4], protocol)
    (out / "results/FX_Teven_Ieven/4242/partial.json").write_text("{\"changed\": 1}")
    with pytest.raises(ValueError, match="Changed result"):
        mac.inventory(out, archive.name[:-4], protocol)
    entry = load_from(root, "entry")
    summary = entry.collect(root / "results", pin)
    assert summary["status"] == {"FX_Teven_Ieven": "partial", "FX_Teven_Iodd": "missing"}


def test_source_pin_covers_every_shipped_file():
    names = [prepare.shipped_name(p) for p in prepare.source_files()]
    assert "v2_68/gap.py" in names and "tdgl/bdg/self_consistency.py" in names
    assert "tdgl/vortexlattice/quadrature.py" in names and not any(n.startswith("my_scripts") for n in names)
    assert len(prepare.source_pin()) == 64


def test_gate_audit_of_a_returned_gap_row(tmp_path, monkeypatch):
    from my_scripts.reports import v2_gates

    monkeypatch.setitem(R.ROWS, "FX", dict(FIXTURE, parent="A1_s"))
    seed_root(tmp_path, "FX")
    (tmp_path / "protocol.json").write_text(json.dumps(dict(
        kind="gap", rows=["FX"], ladder=[2], plain_confirmation=True, method="dense",
        resources=dict(budget_seconds=3600), release_id="fixture", source_pin="0" * 64)))
    monkeypatch.setattr(G, "allocation", fake_allocation)
    G.run(tmp_path, "0" * 64, 0, 3600)
    result = v2_gates.audit(tmp_path, tmp_path)["rows"]["FX"]
    assert result["G1b"]["passed"] and result["G5"]["passed"], result
    assert result["G2"]["bulk_identity"] == "s" and result["G2"]["passed"]
    assert result["G4"]["status"] == "checked" and result["G4"]["passed"], result["G4"]
    assert result["G4"]["relative_residual"] < 1e-12 and result["G4"]["link_relation_error"] < 1e-12
    assert result["ready_for_observation_except_G3"]
    assert result["ready_for_stability"] and result["passed"]
    checkpoint = tmp_path / result["checkpoint"]
    checkpoint.write_bytes(checkpoint.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="differs from its stage record"):
        v2_gates.audit(tmp_path, tmp_path)


def _square_seed(row, **channels):
    from my_scripts.reports import bulk_gap_matching as bg

    parent = bg.bulk_problem("standard", onsite=2.6, nearest=1.5)
    problem = R.cell_problem(parent, 12, row)
    gap, _ = R.build_seed(problem, parent, bg.gap_from_channels(parent, channels), row)
    return problem, gap


@pytest.mark.parametrize("channels,symmetric", [
    (dict(s0=0.3), True), (dict(d1=0.3), True), (dict(s0=0.3, s1=0.1, d1=0.05), True),
    (dict(s0=0.3, d1=0.2j), False),
])
def test_square_core_row_mirror_separates_sid_from_trs_states(row, channels, symmetric):
    """y -> Ly/2 - y then T fixes both square cores; s, d and real s+d are even, s+id is not."""
    from my_scripts.reports import v2_gates

    problem, gap = _square_seed(row, **channels)
    result = v2_gates.square_core_row_mirror(problem, gap)
    assert result["link_relation_error"] < 1e-12
    if symmetric:
        assert result["relative_residual"] < 1e-12, result
        noisy = gap + 1e-4 * np.random.default_rng(0).standard_normal(len(gap))
        assert v2_gates.square_core_row_mirror(problem, noisy)["relative_residual"] > v2_gates.MIRROR_ODD_BOUND
    else:
        assert result["relative_residual"] > 0.1, result


def test_square_core_row_mirror_equals_the_direct_mirror_for_onsite_pairing(row):
    """With on-site pairing only no link enters, so y -> Ly/2 - y can be written directly."""
    from my_scripts.reports import scan_identity_review as sir
    from my_scripts.reports import v2_gates
    from my_scripts.reports import bulk_gap_matching as bg

    parent = bg.bulk_problem("standard", onsite=2.6)
    problem = R.cell_problem(parent, 12, row)
    gap, _ = R.build_seed(problem, parent, bg.gap_from_channels(parent, dict(s0=0.3)), row)
    gap = problem.interaction.validate_gap(gap) * np.exp(0.3j)
    gap = gap + 1e-3 * np.random.default_rng(1).standard_normal(len(gap))
    xy = sir.site_xy(problem)
    lookup = {tuple(p): i for i, p in enumerate(xy)}
    image = np.array([lookup[(int(p[0]), int((6 - p[1]) % 12))] for p in xy])
    sites = np.array([b.i for b in problem.interaction.bonds])
    position = {s: k for k, s in enumerate(sites)}
    direct = np.empty_like(gap)
    direct[[position[image[s]] for s in sites]] = np.conj(gap)
    expected = sir.mirror_residual(problem, gap, direct, 0.0)
    result = v2_gates.square_core_row_mirror(problem, gap)
    assert abs(result["relative_residual"] - expected["relative_residual"]) < 1e-12
    assert result["relative_residual"] > 1e-4


@pytest.mark.parametrize("a,b", [(0.3, 0.3), (0.3, 0.2), (0.3, -0.3)])
def test_pip_chirality_share_of_a_vortex_seed(row, a, b):
    """p_x = a, p_y = i b gives p+ = (a + b)/sqrt2 and p- = (a - b)/sqrt2 on every site."""
    from my_scripts.reports import bulk_gap_matching as bg
    from my_scripts.reports import v2_gates

    parent = bg.bulk_problem("standard", nearest=1.5, sector="triplet_dz")
    problem = R.cell_problem(parent, 12, row)
    gap, _ = R.build_seed(problem, parent, bg.gap_from_channels(parent, dict(px=a, py=1j * b)), row)
    share = v2_gates.pip_chirality_share(problem, gap, R.cores("square", 12))
    expected = (a - b) ** 2 / (2 * (a * a + b * b))
    assert abs(share["minus"] - expected) < 1e-3 and abs(share["plus"] + share["minus"] - 1) < 1e-12, share


def test_competitor_rows_seed_from_their_bulk_branch(monkeypatch):
    import numpy as np
    from my_scripts.reports import bulk_gap_matching as bg

    path = ROOT / R.BRANCHES["A4_sid"]
    if not path.is_file():
        pytest.skip("branch record not present in this export")
    d, source = R.branch_channels(ROOT, "A4_sid", "d")
    assert source["branch"] == "d" and abs(d["d1"]) > 0.05 and abs(d["s0"]) < 1e-12 and abs(d["s1"]) < 1e-12
    s, _ = R.branch_channels(ROOT, "A4_sid", "s")
    assert abs(s["d1"]) < 1e-12 and s["s0"].real > 0.04
    # the real s+d seed relaxed to d in the bulk, so it is not a usable s+d branch
    with pytest.raises(ValueError, match="not a s\\+d_real solution"):
        R.branch_channels(ROOT, "A4_sid", "s+d_real")
    # the seed carries the competitor's channels, not the parent's
    monkeypatch.setitem(R.ROWS, "FXd", dict(FIXTURE, parent="A4_sid", seed_branch="d"))
    parent = bg.bulk_problem("standard", onsite=0.925, nearest=1.902)
    problem = R.cell_problem(parent, 12, "FXd")
    gap, channels = R.build_seed(problem, parent, bg.gap_from_channels(parent, dict(s0=0.3)), "FXd", repo=ROOT)
    assert channels == d and np.isfinite(gap).all()
    assert {"A4std", "A4std_d", "A4std_s"} <= set(R.ROWS) and R.ROWS["A4std"]["parent"] == "A4_sid"


def test_gate_audit_records_a_row_that_never_started(tmp_path, monkeypatch):
    from my_scripts.reports import v2_gates

    monkeypatch.setitem(R.ROWS, "FX", dict(FIXTURE, parent="A1_s"))
    seed_root(tmp_path, "FX")
    (tmp_path / "protocol.json").write_text(json.dumps(dict(
        kind="gap", rows=["FX"], ladder=[2], plain_confirmation=True, method="dense",
        resources=dict(budget_seconds=3600), release_id="fixture", source_pin="0" * 64)))
    result = v2_gates.audit(tmp_path, tmp_path)["rows"]["FX"]
    assert result["G1b"]["status"] == "not_run" and not result["ready_for_stability"] and not result["passed"]


def test_gpu_parity_check_accepts_agreement_and_rejects_a_difference(monkeypatch):
    from dataclasses import replace as dc_replace
    import numpy as np
    from tdgl import bdg
    from v2_68 import gpu_qualify as Q

    original = bdg.evaluate
    shift = {"value": 0.0}

    def fake(problem, gap, *, config=None, **kwargs):
        if config.correlation_method != "dense_gpu":
            return original(problem, gap, config=config, **kwargs)
        out = dict(original(problem, gap, config=dc_replace(config, correlation_method="dense"), **kwargs))
        out["gap_update"] = np.asarray(out["gap_update"]) * (1 + shift["value"])
        out["correlation_diagnostics"] = [dict(backend="cupy_cuda", complete_spectrum=True)]
        return out

    monkeypatch.setattr(bdg, "evaluate", fake)
    problem, gap = Q.fixtures()["pip_triplet"]
    assert Q.parity(problem, gap, Q.FIXTURE_TWIST)["passed"]
    shift["value"] = 1e-8
    record = Q.parity(problem, gap, Q.FIXTURE_TWIST)
    assert not record["passed"] and not record["comparison"]["gap_update"]["within"]


def test_gpu_launcher_wraps_only_gpu_instances():
    import importlib.util

    spec = importlib.util.spec_from_file_location("v2_launch", HERE / "hoffman/launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    argv = [sys.executable, "-I", "x"]
    assert launch.gpu_wrap(dict(kind="gap"), argv) == argv
    gpu = dict(python=launch.GPU_PYTHON, cuda_module="cuda/12.4")
    wrapped = launch.gpu_wrap(dict(gpu=gpu), argv)
    assert wrapped[:2] == ["bash", "-c"] and wrapped[4:7] == ["cuda/12.4", launch.GPU_PYTHON, "-I"]
    assert subprocess.run(["bash", "-n", "-c", launch.GPU_PRELUDE]).returncode == 0
    with pytest.raises(ValueError):
        launch.gpu_wrap(dict(gpu=gpu), ["/other/python", "x"])


def test_cpu_constraint_reaches_sbatch_only_for_cpu_instances():
    import importlib.util

    spec = importlib.util.spec_from_file_location("v2_launch_cpu", HERE / "hoffman/launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    protocol = dict(resources=dict(cpus=8, memory_gib=16, walltime="08:00:00", task_count=16, concurrency=16),
                    job_name="x", cpu_constraint="intel-gold-6442Y|intel-xeon6-6736P")
    argv = launch.sbatch(Path("/r"), protocol, "0" * 64, "a" * 48)
    assert "--constraint=intel-gold-6442Y|intel-xeon6-6736P" in argv and not any("gres" in a for a in argv)
    del protocol["cpu_constraint"]
    assert not any(a.startswith("--constraint") for a in launch.sbatch(Path("/r"), protocol, "0" * 64, "a" * 48))


def test_excluded_nodes_reach_sbatch_beside_the_gpu_request():
    import importlib.util

    spec = importlib.util.spec_from_file_location("v2_launch_exclude", HERE / "hoffman/launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    gpu = dict(partition="campus", gres="gpu:1", constraint="A100|H200")
    protocol = dict(resources=dict(cpus=16, memory_gib=64, walltime="12:00:00", task_count=1, concurrency=1),
                    job_name="x", gpu=gpu, exclude_nodes=["g16"])
    argv = launch.sbatch(Path("/r"), protocol, "0" * 64, "a" * 48)
    assert {"--gres=gpu:1", "--constraint=A100|H200", "--exclude=g16"} <= set(argv)
    assert argv.index("--exclude=g16") < argv.index("--cpus-per-task=16")
    del protocol["exclude_nodes"]
    assert not any(a.startswith("--exclude") for a in launch.sbatch(Path("/r"), protocol, "0" * 64, "a" * 48))


def test_unfinished_anderson_stage_switches_to_plain_mixing(tmp_path, monkeypatch):
    from tdgl.bdg.results import fingerprint
    from v2_68.common import load_state
    from my_scripts.reports import v2_gates

    assert G.plan_stages([8, 12], True, "plain") == [("plain", 8), ("plain", 12)]
    with pytest.raises(ValueError, match="ends in plain confirmation"):
        G.plan_stages([8], False, "plain")
    monkeypatch.setitem(R.ROWS, "FX", dict(FIXTURE, parent="A1_s"))
    monkeypatch.setattr(G, "allocation", fake_allocation)
    first = tmp_path / "first"
    seed_root(first, "FX")
    (first / "protocol.json").write_text(json.dumps(dict(
        kind="gap", rows=["FX"], ladder=[2], plain_confirmation=True, method="dense", max_iterations=2,
        resources=dict(budget_seconds=3600))))
    assert G.run(first, "0" * 64, 0, 3600)["status"] == "iteration_budget"
    stopped = first / "results/FX/stage0_anderson2/checkpoint.h5"
    problem, _, _ = R.load_input(first, "FX")
    stopped_gap = fingerprint(load_state(stopped, problem).gap)
    second = tmp_path / "second"
    with pytest.raises(ValueError, match="Choose one"):
        R.bind_checkpoint(second, "FX", first / "inputs/FX", stopped, audit=dict(passed=False),
                          warm_start=True, switch_to_plain=True)
    import shutil
    shutil.rmtree(second)
    R.bind_checkpoint(second, "FX", first / "inputs/FX", stopped, audit=dict(passed=False), switch_to_plain=True)
    (second / "protocol.json").write_text(json.dumps(dict(
        kind="gap", rows=["FX"], ladder=[2], plain_confirmation=True, method="dense", mixing="plain",
        max_iterations=3, resources=dict(budget_seconds=3600), release_id="fixture", source_pin="0" * 64)))
    # Plain mixing converges slowly here (about 150 iterations), so only the switch is checked.
    result = G.run(second, "0" * 64, 0, 3600)
    assert result["status"] == "iteration_budget" and [s["name"] for s in result["stages"]] == ["stage0_plain2"]
    stage = json.loads((second / "results/FX/stage0_plain2/stage.json").read_text())
    assert stage["kind"] == "plain" and stage["iteration"] == 3
    assert stage["initial_gap_hash"] == stopped_gap and stage["restart_sha256"] is None
    assert stage["max_iterations"] == 3 and len(stage["reduction"]["symmetry_trace"]) == stage["reduction"]["evaluations"]
    audit = v2_gates.audit(second, second)["rows"]["FX"]
    assert not audit["G1b"]["passed"] and audit["G1b"]["stages"][0]["settings_match"], audit["G1b"]
    # a plain checkpoint does not switch again
    third = tmp_path / "third"
    with pytest.raises(ValueError, match="Only an unfinished Anderson checkpoint"):
        R.bind_checkpoint(third, "FX", second / "inputs/FX", second / "results/FX/stage0_plain2/checkpoint.h5",
                          audit=dict(passed=False), switch_to_plain=True)


def test_hoffman_stability_entry_and_audit(tmp_path, row, monkeypatch):
    """The Hoffman stability kind: one spectrum row per task, then the Mac audit with a parity reference."""
    from v2_68 import stability as S
    from my_scripts.reports import v2_stability_hoffman_audit as A

    problem = seed_root(tmp_path / "seed", row)
    _, start, _ = R.load_input(tmp_path / "seed", row)
    (tmp_path / "solve").mkdir()
    G.solve_row(tmp_path / "solve", problem, start, "square", (2,), True, G.Clock(1e9))
    root = tmp_path / "instance"
    R.bind_checkpoint(root, row, tmp_path / "seed/inputs" / row, tmp_path / "solve/stage1_plain2/checkpoint.h5",
                      audit=dict(passed=True, note="fixture"))
    name = f"{row}_Teven_Ieven"
    (root / "protocol.json").write_text(json.dumps(dict(
        kind="stability", rows=[name], method="dense", release_id="fixture",
        resources=dict(budget_seconds=36000))))
    (root / "frozen.json").write_text("{}\n")
    pin = hashlib.sha256((root / "frozen.json").read_bytes()).hexdigest()
    assert S.preflight(root, pin)["rows"][name]["grid"] == 2
    monkeypatch.setattr(G, "allocation", fake_allocation)
    monkeypatch.setattr(S, "STOP_RESERVE_SECONDS", 0.0)
    result = S.run(root, pin, 0, 36000)
    assert result["terminal"] and result["resolved"]
    with pytest.raises(FileExistsError):
        S.run(root, pin, 0, 36000)  # one execution per task and instance
    task = root / "execution/task_0000"
    task.mkdir(parents=True)
    (task / "runtime.json").write_text(json.dumps(dict(returncode=0, stdout="{'backend': 'cupy_cuda'}")))
    (task / "terminal.json").write_text(json.dumps(dict(returncode=0, timed_out=False, elapsed_seconds=1.0,
                                                        array_job_id="1")))
    report = A.audit(root, root)
    entry = report["rows"][name]
    assert entry["status"] == "terminal" and entry["classification"] in ("stable", "marginal", "unstable")
    failed = {k for k, v in entry["checks"].items() if not v}
    assert failed <= {"grid", "method", "backend"}  # fixture: grid 2 on the CPU backend
    reference = dict(row=name, eigenvalues=entry["eigenvalues"], leading=entry["leading"],
                     classification=entry["classification"])
    assert A.parity(reference, dict(entry, passed=True))["passed"]
    shifted = dict(reference, leading=entry["leading"] + 1e-4,
                   eigenvalues=[v + 1e-4 for v in entry["eigenvalues"]])
    assert not A.parity(shifted, dict(entry, passed=True))["passed"]
    assert not A.parity(reference, dict(status="missing"))["passed"]

    # A T-odd row whose worker raised writing result.json because its leading value is >= 1
    # (the frozen code records distance_per_unit_residual as inf): rebuilt from its checkpoint.
    import shutil

    crashed = f"{row}_Todd_Iodd"
    source = next((root / "results" / name).glob("hoffman_*"))
    target = root / "results" / crashed / source.name.replace("_0", "_1")
    shutil.copytree(source, target)
    for stale in ("result.json", "job.json"):
        (target / stale).unlink(missing_ok=True)
    binding = dict(json.loads((target / "binding.json").read_text()), row=crashed)
    (target / "binding.json").write_text(json.dumps(binding))
    allocation = dict(json.loads((target / "allocation.json").read_text()), row=crashed, task=1)
    (target / "allocation.json").write_text(json.dumps(allocation))
    with np.load(target / "krylov.npz") as z:
        parts = {k: z[k] for k in z["keys"]}
    lead = A.rebuild(source)["values"][0]
    parts["part1"] = parts["part1"] + (1.05 - lead)  # T + c I: same vectors and bounds, values shifted
    np.savez(target / "krylov.npz", keys=np.asarray(list(parts)), binding=json.dumps(binding, sort_keys=True), **parts)
    (target / "tmpabc.tmp").write_text("{")
    protocol = json.loads((root / "protocol.json").read_text())
    (root / "protocol.json").write_text(json.dumps(dict(protocol, rows=[name, crashed])))
    task = root / "execution/task_0001"
    task.mkdir(parents=True)
    (task / "runtime.json").write_text(json.dumps(dict(returncode=0, stdout="{'backend': 'cupy_cuda'}")))
    (task / "terminal.json").write_text(json.dumps(dict(returncode=1, timed_out=False, elapsed_seconds=1.0,
                                                        array_job_id="1")))
    (task / "stderr.log").write_text("ValueError: " + A.INF_WRITE_ERROR + "\n")
    report = A.audit(root, root)
    entry = report["rows"][crashed]
    assert entry["status"] == "rebuilt_from_checkpoint" and entry["classification"] == "unstable"
    assert abs(entry["leading"] - 1.05) < 1e-12 and entry["partial_writes"][0]["name"] == "tmpabc.tmp"
    assert {k for k, v in entry["checks"].items() if not v} <= {"grid", "method"}
    assert report["rows"][name]["checks"]["rebuild_reproduces_saved"]
    assert report["states"][row]["sliding_unstable"] and report["states"][row]["t_odd_rows"] == 1
    # Without the inf write error the same folder is an unexplained failure, not a rebuilt row.
    (task / "stderr.log").write_text("RuntimeError: something else\n")
    assert A.audit(root, root)["rows"][crashed]["status"] == "failed"


def test_launcher_accepts_the_stability_kind_on_the_gpu_only():
    import importlib.util

    spec = importlib.util.spec_from_file_location("v2_launch_stability", HERE / "hoffman/launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    assert "stability" in launch.KINDS and "v2_68.stability" in launch.RUNTIME_GATE
    with pytest.raises(ValueError, match="GPU"):
        prepare.build_hoffman_spec(dict(release_id="x", folder="x", kind="stability", rows=["A1_Todd_Iodd"],
                                        method="dense", resources=[1, 16, 64, "12:00:00", 1, 42000],
                                        return_limit_bytes=1, job_name="x", purpose="x"),
                                   bindings={"A1": dict(audit=dict(passed=True))}, output=Path("/nonexistent"))
