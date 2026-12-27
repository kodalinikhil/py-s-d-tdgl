"""SLURM-only core counting for v2 Hoffman releases (22 December 2026; legacy login unreachable).

The scheduler and SSH are stubbed: nothing contacts a host.
"""
from contextlib import contextmanager
import fcntl
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "my_scripts/workflows/v2_68_20261125"
sys.path[:0] = [str(HERE), str(ROOT)]
import prepare as P  # noqa: E402

PIN, NONCE, NAME, OLD = "a" * 64, "b" * 48, "fixture_r2", "fixture_r1"
HELPERS = ("held_guard.py", "control_utils.py", "transport.py", "queue_guard.py")
pytestmark = pytest.mark.skipif(not (P.CONTROLS / "queue_guard.py").is_file(), reason="helper controls not here")


def load():
    spec = importlib.util.spec_from_file_location("v2_launch_slurm_only", HERE / "hoffman/launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    return launch


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """A staged fixture release on a pretend login node; ``queue`` is squeue's output."""
    launch = load()
    root = tmp_path.resolve() / NAME
    (root / "leases").mkdir(parents=True)
    for name in HELPERS:
        shutil.copyfile(P.CONTROLS / name, root / name)
    p = dict(release_id=NAME, kind="gap", core_count="slurm_only", supersedes=[OLD], login_stage="frozen_bytes",
             job_name="fx", minimum_scratch_bytes=1, resources=dict(
                 task_count=1, cpus=16, memory_gib=64, walltime="23:59:00", concurrency=1, reserved_cpus=16))
    utils = launch.module(root, "control_utils")
    state = SimpleNamespace(launch=launch, root=root, p=p, queue="", calls=[], utils=utils)
    monkeypatch.setattr(launch, "remote_only", lambda: None)
    monkeypatch.setattr(launch, "verify", lambda *a: p)
    monkeypatch.setattr(launch, "helpers", lambda *a: utils)
    (root / "leases/staged.json").write_text(json.dumps(launch.stage_receipt(root, PIN)))

    original = launch.module

    def module(where, name):
        value = original(where, name)
        if name == "queue_guard":
            value.pwd = SimpleNamespace(getpwuid=lambda uid: SimpleNamespace(pw_name=value.USER))
            value.collect_uge = lambda *a, **k: pytest.fail("legacy queue was read")

            def run(argv, **kwargs):
                return SimpleNamespace(returncode=0, stdout=state.queue, stderr="")
            collect = value.collect_slurm
            value.collect_slurm = lambda: collect(run=run)
        if name == "held_guard":
            value.account_check = lambda: dict(stub=True)
            value.held_job = lambda *a: dict(stub=True)
        return value
    monkeypatch.setattr(launch, "module", module)

    def scheduler(argv, **kwargs):
        state.calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="777\n" if argv[0] == "sbatch" else "", stderr="")
    monkeypatch.setattr(launch.subprocess, "run", scheduler)
    return state


def test_held_submit_then_release_without_the_legacy_login(remote):
    launch = remote.launch
    result = launch.guarded_mutation(remote.root, PIN, NONCE, "submit-held")
    assert result["job_id"] == "777" and result["held"] is True and result["uge_snapshot"] is None
    assert result["capacity"]["uge_cores"] is None and result["capacity"]["total_reserved_cores"] == 16
    assert "--hold" in remote.calls[-1]
    with pytest.raises(ValueError, match="Existing/ambiguous"):
        launch.guarded_mutation(remote.root, PIN, NONCE, "submit-held")
    remote.queue = "777_0|PENDING|16|cluster_user\n"
    released = launch.guarded_mutation(remote.root, PIN, NONCE, "release")
    assert released["released"] is True and remote.calls[-1] == ["scontrol", "release", "777"]


def test_slurm_ceiling_still_applies_at_both_stages(remote):
    launch = remote.launch
    remote.queue = "5_0|RUNNING|241|cluster_user\n"
    with pytest.raises(ValueError, match="256"):
        launch.guarded_mutation(remote.root, PIN, NONCE, "submit-held")
    assert not remote.calls and not (remote.root / "submission_pending.json").exists()
    remote.queue = "5_0|RUNNING|240|cluster_user\n"
    launch.guarded_mutation(remote.root, PIN, NONCE, "submit-held")
    remote.queue = "5_0|RUNNING|241|cluster_user\n777_0|PENDING|16|cluster_user\n"
    with pytest.raises(ValueError, match="256"):
        launch.guarded_mutation(remote.root, PIN, NONCE, "release")
    remote.queue = "777_0|RUNNING|16|cluster_user\n"
    with pytest.raises(ValueError, match="Held task"):
        launch.guarded_mutation(remote.root, PIN, NONCE, "release")
    assert [c[0] for c in remote.calls] == ["sbatch"]


def test_shared_lock_and_superseded_records_block_submission(remote):
    launch = remote.launch
    with (remote.root.parent / ".hoffman256.submit.lock").open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            launch.guarded_mutation(remote.root, PIN, NONCE, "submit-held")
    old = remote.root.parent / OLD
    old.mkdir()
    (old / "submission_pending.json").write_text("{}")
    with pytest.raises(ValueError, match="Superseded"):
        launch.guarded_mutation(remote.root, PIN, NONCE, "submit-held")
    assert not remote.calls


@pytest.mark.parametrize("policy,hosts", [("slurm_only", 1), (None, 2)])
def test_client_logs_in_only_where_the_policy_needs(tmp_path, monkeypatch, policy, hosts):
    launch = load()
    seen, ran = [], []

    class Stop(Exception):
        pass

    @contextmanager
    def authenticated(names):
        seen.append(names)
        if len(names) == 2:
            raise Stop
        yield {n: "sock" for n in names}
    transport = SimpleNamespace(authenticated_hosts=authenticated, slave=lambda s, h, c: [h, c],
                                record=lambda path, value: path.write_text(json.dumps(value)))
    monkeypatch.setattr(launch, "check", lambda *a: None)
    monkeypatch.setattr(launch, "verify", lambda *a: dict(core_count=policy))
    monkeypatch.setattr(launch, "remote_command", lambda root, pin, action, *extra: action)
    monkeypatch.setattr(launch, "module", lambda *a: transport)
    monkeypatch.setattr(launch.subprocess, "run", lambda argv, **k: ran.append(argv))
    if policy is None:
        with pytest.raises(Stop):
            launch.remote_guarded(tmp_path / "r", PIN, "submit-held")
        assert seen == [(launch.OLD_HOST, launch.HOST)] and not ran
    else:
        assert launch.remote_guarded(tmp_path / "r", PIN, "release")["finished"]
        assert seen == [(launch.HOST,)] and ran == [[launch.HOST, "_release"]]
        record = json.loads(next((tmp_path / "transport_attempts").glob("*/transport.json")).read_text())
        assert record["scheduler_stage_invoked"] and record["acknowledged"]
    assert len(seen[0]) == hosts
