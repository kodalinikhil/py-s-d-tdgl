"""Pinned v2 68x68 Hoffman instances: separate upload, held submit, release, prepare and fetch.

Derived byte for byte from the square-models launcher of 17 November 2026 (job
1957612 ran through every stage), with the v2 engine identity, the instance
specification fixed at build time, the instance's return bound and a runtime gate
that imports the shipped engine before any numerical work.

Only explicit CLI stages contact either login host. Numerical work requires a
matching allocated task and durable user release authorization. All expanded
SLURM tasks, including held tasks, count against the shared256CPU ceiling.
"""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import time

HOST = "cluster_user@hoffman2.oarc.ucla.edu"
OLD_HOST = "cluster_user@hoffman2.idre.ucla.edu"
PYTHON = "/u/home/c/cluster_user/.conda/envs/vortex-signatures/bin/python"
REMOTE_PARENT = "/u/scratch/c/cluster_user/py-s-d-tdgl/results"
SCHEMA = "hoffman.v2_68.v1"
CORE = "fcf934303355e0299bd99fc6e12090a8a488ff9dd845b43c27f0d4397d508f65"
SPECS = {}  # __SPECS__ (instance specification, written by prepare.py)
KINDS = ("gap", "observe", "observe_timing", "gpu_qualify", "stability")
GPU_PYTHON = "/u/scratch/c/cluster_user/py-s-d-tdgl/envs/hoffman-gpu-20261025-r1/bin/python"
GPU_MODULES = ("cuda/12.4",)
# Loads the CUDA module the GPU environment needs (as the October GPU probe did
# with cuda/12.3, no longer installed), exposes its libraries, then runs the
# command. Only the GPU interpreter runs under it; the launcher stays on the CPU
# interpreter.
GPU_PRELUDE = r'''set -eo pipefail
if ! type module >/dev/null 2>&1; then . /u/local/Modules/default/init/modules.sh; fi
module unload cuda 2>/dev/null || true
module load "$1"
shift
nvcc_real=$(readlink -f "$(command -v nvcc)")
export CUDA_PATH=$(dirname "$(dirname "$nvcc_real")")
export LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUPY_CACHE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/v2-cupy.XXXXXX")
exec "$@"
'''
THREAD_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")
RECEIPTS = ("submission_pending.json", "submission_response.json", "submission.json",
            "release_pending.json", "release_authorization.json", "release_response.json", "release.json")


def return_limit(protocol):
    limit = SPECS[protocol["release_id"]]["return_limit_bytes"]
    if protocol["return_limit_bytes"] != limit or not 0 < limit <= 64 * 1024**3:
        raise ValueError("Return bound differs from the instance specification")
    return limit


def module(root, name):
    path = Path(root) / (name + ".py")
    loader = importlib.util.spec_from_file_location("v2_68_" + name, path)
    value = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(value)
    return value


# The worker/SSH bootstrap verifies frozen.json and this launcher before entry;
# this loader also checks helper bytes before executing any sibling code.
def helpers(root, pin):
    root = Path(root).absolute()
    def read(p):
        if any(q.is_symlink() for q in (p, *p.parents)) or not p.is_file():
            raise ValueError("Missing/linked pinned control")
        return p.read_bytes()
    raw = read(root / "frozen.json")
    if not re.fullmatch(r"[a-f0-9]{64}", pin or "") or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Frozen pin mismatch")
    frozen = json.loads(raw)
    for name in ("control_utils.py", "held_guard.py", "queue_guard.py", "launch.py", "worker.sh", "transport.py"):
        raw = read(root / name)
        if hashlib.sha256(raw).hexdigest() != frozen["files"][name]["sha256"]:
            raise ValueError("Pinned control changed: " + name)
    return module(root, "control_utils")


def verify(root, pin):
    u = helpers(root, pin)
    frozen = json.loads(u.regular(root / "frozen.json").read_text())
    u.require(frozen["schema"] == SCHEMA + ".frozen" and frozen["release_id"] in SPECS,
              "Unknown frozen release")
    u.require(0 < len(frozen["files"]) <= 2500, "Unexpected frozen inventory")
    for name, record in frozen["files"].items():
        p = u.regular(root / u.safe_name(name))
        u.require(p.stat().st_size == record["bytes"] and u.digest(p) == record["sha256"],
                  "Frozen file changed: " + name)
    for directory in frozen["immutable_directories"]:
        names = set()
        for p in (root / u.safe_name(directory)).rglob("*"):
            u.unlinked(p)
            if p.is_file():
                names.add(p.relative_to(root).as_posix())
        u.require(names == {n for n in frozen["files"] if n.startswith(directory + "/")},
                  "Unlisted/missing immutable source or input")
    p = json.loads((root / "protocol.json").read_text())
    u.require(p["schema"] == SCHEMA and p["release_id"] == frozen["release_id"]
              and root.name == p["release_id"] and p["host"] == HOST and p["old_host"] == OLD_HOST
              and p["python"] == PYTHON and p["account"] == "pi_group"
              and p["scientific_acceptance"] is False, "Protocol identity differs")
    spec = SPECS[p["release_id"]]
    u.require(p["kind"] in KINDS and p["kind"] == spec["kind"] and p["rows"] == spec["rows"]
              and p["engine"] == "pairing_extensions_fcf934" and p["login_stage"] == "frozen_bytes",
              "Changed v2 instance protocol")
    r = p["resources"]
    u.require(tuple(r[k] for k in ("task_count", "cpus", "memory_gib", "walltime", "concurrency", "budget_seconds"))
              == tuple(spec["resources"]), "Resource protocol changed")
    gpu = p.get("gpu")
    u.require(gpu == spec.get("gpu") and (gpu is None or (
        p["kind"] in ("gpu_qualify", "gap", "stability") and gpu["python"] == GPU_PYTHON and gpu["cuda_module"] in GPU_MODULES
        and gpu["partition"] == "campus" and gpu["gres"] == "gpu:1" and r["concurrency"] <= 2
        and (p["kind"] not in ("gap", "stability") or p["method"] == "dense_gpu"))),
        "GPU protocol differs")
    cpu = p.get("cpu_constraint")
    u.require(cpu == spec.get("cpu_constraint") and (cpu is None or (
        gpu is None and re.fullmatch(r"[A-Za-z0-9-]+(\|[A-Za-z0-9-]+)*", cpu) is not None)),
        "CPU constraint differs")
    exclude = p.get("exclude_nodes")
    u.require(exclude == spec.get("exclude_nodes") and (exclude is None or (
        isinstance(exclude, list) and exclude and exclude == sorted(set(exclude))
        and all(re.fullmatch(r"[a-z][a-z0-9-]*", n) for n in exclude))),
        "Excluded nodes differ")
    u.require(r["reserved_cpus"] == r["task_count"] * r["cpus"] <= 256, "Reservation differs")
    # "slurm_only" (Nikhil's decision, 22 December 2026): the legacy Grid Engine login
    # is unreachable, so only SLURM cores count against the 256 ceiling.
    u.require(p.get("core_count") == spec.get("core_count") and p.get("core_count") in (None, "slurm_only"),
              "Core count policy differs")
    replaced = p.get("supersedes")
    u.require(replaced == spec.get("supersedes") and (replaced is None or (
        isinstance(replaced, list) and replaced and p["release_id"] not in replaced
        and all(re.fullmatch(r"[A-Za-z0-9_]+", n) for n in replaced))), "Superseded releases differ")
    h = hashlib.sha256()
    for path in sorted((root / "source/tdgl/bdg").glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    u.require(h.hexdigest() == CORE, "Numerical core changed")
    return p


def command(root, protocol, key, *, task=0, budget=0, pin=""):
    spec = protocol[key]
    values = dict(root=str(root), task=str(task), budget=str(budget), pin=pin, job=os.environ.get("SLURM_ARRAY_JOB_ID", ""))
    args = [a.format(**values) for a in spec["args"]]
    code = "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module(sys.argv.pop(1),run_name='__main__')"
    return [sys.executable, "-I", "-B", "-c", code, str(root / "source"), spec["module"], *args]


def check(root, pin):
    p = verify(root, pin)
    result = subprocess.run(command(root, p, "preflight", pin=pin), capture_output=True,
                            text=True, timeout=300, check=False,
                            env=dict(os.environ, **{k:"1" for k in THREAD_KEYS}))
    if result.returncode:
        raise ValueError("Input-only preflight failed:\n" + result.stdout + result.stderr)
    proof = json.loads(result.stdout)
    if proof.get("passed") is not True or proof.get("input_only") is not True:
        raise ValueError("Missing input-only proof")
    return dict(passed=True, input_only=True, release_id=p["release_id"], pin=pin, proof=proof)


def remote_only():
    if sys.platform != "linux" or os.environ.get("SLURM_JOB_ID"):
        raise ValueError("This stage requires a login host")


def stage_receipt(root, pin):
    return dict(release_id=root.name, pin=pin, frozen_files_verified=True,
                scientific_preflight_run=False, scientific_preflight_required_in_allocation=True)


def stage_inputs(root, pin):
    p = verify(root, pin)
    if p.get("login_stage") != "frozen_bytes":
        return check(root, pin)
    u = helpers(root, pin)
    with u.locked(root / ".submit.lock"):
        fresh(root, u)
        result = stage_receipt(root, pin)
        path = root / "leases/staged.json"
        if path.exists():
            u.require(json.loads(u.regular(path).read_text()) == result, "Changed stage receipt")
        else:
            u.atomic_json(path, result)
        return result


def fresh(root, u):
    for name in (*RECEIPTS, "results", "execution"):
        u.require(not (root / name).exists(), "Existing/ambiguous assignment; review " + name)


def comment(pin, nonce):
    if not re.fullmatch(r"[a-f0-9]{64}", pin) or not re.fullmatch(r"[a-f0-9]{48}", nonce):
        raise ValueError("Invalid scheduler identity")
    return "v2-68:" + pin + ":" + nonce


def sbatch(root, p, pin, nonce):
    r = p["resources"]
    g = p.get("gpu")
    extra = ["--partition=" + g["partition"], "--gres=" + g["gres"], "--constraint=" + g["constraint"]] if g else []
    if p.get("cpu_constraint"):
        extra = ["--constraint=" + p["cpu_constraint"]]
    if p.get("exclude_nodes"):
        extra = [*extra, "--exclude=" + ",".join(p["exclude_nodes"])]
    return ["sbatch", "--parsable", "--hold", "--account=pi_group", "--nodes=1", "--ntasks=1", *extra,
            "--cpus-per-task="+str(r["cpus"]), "--mem="+str(r["memory_gib"])+"G", "--time="+r["walltime"],
            "--array=0-"+str(r["task_count"]-1)+"%"+str(r["concurrency"]), "--export=NONE",
            "--comment="+comment(pin, nonce), "--job-name="+p["job_name"], "--chdir="+str(root),
            "--output="+str(root / "logs/%A_%a.out"), "--error="+str(root / "logs/%A_%a.err"),
            str(root / "worker.sh"), str(root), pin]


def mutate(root, u, filename, argv, pin):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=30, check=False)
        data = dict(returncode=r.returncode, stdout=r.stdout, stderr=r.stderr, timed_out=False)
    except subprocess.TimeoutExpired as exc:
        def text(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
        data = dict(returncode=None, stdout=text(exc.stdout), stderr=text(exc.stderr), timed_out=True)
    except OSError as exc:
        data = dict(returncode=None, stdout="", stderr=str(exc), timed_out=False)
    data.update(command=argv, pin=pin, recorded_unix=time.time())
    u.atomic_json(root / filename, data)
    u.require(data["returncode"] == 0 and not data["timed_out"],
              "Failed/ambiguous scheduler acknowledgement; durable records block retry")
    return data


def confirmed(root, pin, p, u):
    d = json.loads(u.regular(root / "submission.json").read_text())
    u.require(d["pin"] == pin and d["release_id"] == p["release_id"] and d["held"] is True
              and re.fullmatch(r"[1-9][0-9]*", d["job_id"]), "Submission identity differs")
    u.require(d["command"] == sbatch(root, p, pin, d["nonce"])
              and d["comment"] == comment(pin, d["nonce"])
              and d["response_sha256"] == u.digest(root / "submission_response.json"), "Submission binding differs")
    response = json.loads((root / "submission_response.json").read_text())
    m = re.fullmatch(r"([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?\s*", response.get("stdout", ""))
    u.require(response["returncode"] == 0 and not response["timed_out"] and response["pin"] == pin
              and response["command"] == d["command"] and m and m[1] == d["job_id"], "Scheduler receipt differs")
    return d


def release_fresh(root, pin, p, u):
    d = confirmed(root, pin, p, u)
    for n in ("submission_pending.json", "release_pending.json", "release_authorization.json",
              "release_response.json", "release.json", "results", "execution"):
        u.require(not (root / n).exists(), "Existing/ambiguous release; review " + n)
    return d


def lease(root, pin, nonce, purpose):
    remote_only(); p = verify(root, pin); u = helpers(root, pin)
    u.require(p.get("core_count") is None, "A SLURM-only release has no legacy lease")
    q = module(root, "queue_guard")
    u.require(purpose in ("submit-held", "release"), "Unknown lease purpose")
    comment(pin, nonce)
    with u.locked(root.parent / ".hoffman256.submit.lock"):
        if purpose == "submit-held": fresh(root, u)
        else: release_fresh(root, pin, p, u)
        started = time.time()
        captured = q.collect_uge()
        data = dict(schema=q.LEASE_SCHEMA, nonce=nonce, state="active", started_unix=started,
                    expires_unix=started+180, uge_snapshot=captured, pin=pin, purpose=purpose,
                    release_id=p["release_id"], host=socket.getfqdn())
        path = root / "leases" / (nonce + ".json")
        u.atomic_json(path, data)
        print(json.dumps(dict(lease_ready=True, nonce=nonce, pin=pin, purpose=purpose)), flush=True)
        try:
            select.select([sys.stdin], [], [], max(0, data["expires_unix"]-time.time()))
        finally:
            u.atomic_json(path, dict(data, state="closed"), exclusive=False)


def active_lease(root, pin, nonce, purpose, p, q, u):
    d = q.assert_locked_lease(root / "leases" / (nonce+".json"), root.parent / ".hoffman256.submit.lock", nonce)
    u.require(d["pin"] == pin and d["purpose"] == purpose and d["release_id"] == p["release_id"],
              "Queue lease identity differs")
    return d


def capacity(q, uge, slurm, p, job=None):
    r = p["resources"]
    if job is None:
        return q.capacity(uge, slurm, requested_cpus=r["reserved_cpus"], blas_threads=r["reserved_cpus"])
    a = q.validate_snapshot(uge, "uge"); b = q.validate_snapshot(slurm, "slurm")
    expected = {job+"_"+str(i) for i in range(r["task_count"])}
    actual = {j for j in b["jobs"] if j.split("_")[0] == job}
    if actual != expected or any(b["jobs"][j] != dict(state="PENDING", cores=r["cpus"], owner="cluster_user") for j in expected):
        raise ValueError("Held task reservations differ")
    if a["cores"] + b["cores"] > 256:
        raise ValueError("Shared256CPU limit exceeded; leave held")
    return dict(total_reserved_cores=a["cores"]+b["cores"], uge_cores=a["cores"], slurm_cores=b["cores"],
                held_cpus_already_counted=r["reserved_cpus"], requested_cpus=0, ceiling=256)


def slurm_capacity(q, slurm, p, job=None):
    """The 256 ceiling on SLURM cores alone; the legacy Grid Engine queue is recorded as not counted."""
    r = p["resources"]
    b = q.validate_snapshot(slurm, "slurm")
    requested = 0 if job else r["reserved_cpus"]
    if job:
        expected = {job+"_"+str(i) for i in range(r["task_count"])}
        actual = {j for j in b["jobs"] if j.split("_")[0] == job}
        if actual != expected or any(b["jobs"][j] != dict(state="PENDING", cores=r["cpus"], owner="cluster_user") for j in expected):
            raise ValueError("Held task reservations differ")
    if b["cores"] + requested > 256:
        raise ValueError("Shared256CPU limit exceeded on SLURM")
    return dict(total_reserved_cores=b["cores"]+requested, uge_cores=None, slurm_cores=b["cores"],
                requested_cpus=requested, ceiling=256, core_count="slurm_only")


def not_superseded(root, p, u):
    """No scheduler record may exist for a release this one replaces."""
    for name in p.get("supersedes") or ():
        for receipt in (*RECEIPTS, "results", "execution"):
            u.require(not (root.parent / name / receipt).exists(),
                      "Superseded release has a scheduler record; review " + name + "/" + receipt)


def guarded_mutation(root, pin, nonce, purpose):
    remote_only(); p = verify(root, pin); u = helpers(root, pin)
    q, g = module(root, "queue_guard"), module(root, "held_guard")
    legacy = p.get("core_count") is None
    with ExitStack() as locks:
        # With a legacy lease its holder keeps the shared submission lock; without
        # one this process takes the same lock itself.
        if not legacy: locks.enter_context(u.locked(root.parent / ".hoffman256.submit.lock"))
        locks.enter_context(u.locked(root / ".submit.lock"))
        not_superseded(root, p, u)
        if p.get("login_stage") == "frozen_bytes":
            u.require(json.loads(u.regular(root / "leases/staged.json").read_text()) == stage_receipt(root, pin),
                      "Separate verified staging required")
        if purpose == "submit-held": fresh(root, u); previous = None
        else: previous = release_fresh(root, pin, p, u)
        held = active_lease(root, pin, nonce, purpose, p, q, u) if legacy else dict(uge_snapshot=None)
        account = g.account_check()
        job_detail = g.held_job(root, pin, previous, p) if previous else None
        current = q.collect_slurm()
        job = previous["job_id"] if previous else None
        count = capacity(q, held["uge_snapshot"], current, p, job) if legacy else slurm_capacity(q, current, p, job)
        free = shutil.disk_usage(root).free
        u.require(free >= p["minimum_scratch_bytes"], "Insufficient scratch headroom; quota remains unverified")
        argv = ["scontrol", "release", previous["job_id"]] if previous else sbatch(root, p, pin, nonce)
        data = dict(schema=SCHEMA+".mutation", release_id=p["release_id"], pin=pin, nonce=nonce,
                    command=argv, comment=previous["comment"] if previous else comment(pin, nonce),
                    held=previous is None, capacity=count, uge_snapshot=held["uge_snapshot"], slurm_snapshot=current,
                    account=account, held_detail=job_detail, scratch_free_bytes=free,
                    recorded_unix=time.time())
        (root / "logs").mkdir(exist_ok=True)
        if legacy: active_lease(root, pin, nonce, purpose, p, q, u)
        if previous is None:
            u.atomic_json(root / "submission_pending.json", data)
            response = mutate(root, u, "submission_response.json", argv, pin)
            m = re.fullmatch(r"([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?\s*", response["stdout"])
            u.require(m is not None, "Ambiguous submission response; no retry")
            result = dict(data, job_id=m[1], response_sha256=u.digest(root / "submission_response.json"))
            u.atomic_json(root / "submission.json", result)
            (root / "submission_pending.json").unlink()
        else:
            data.update(job_id=previous["job_id"], submission_sha256=u.digest(root / "submission.json"))
            u.atomic_json(root / "release_pending.json", data)
            auth = dict(pin=pin, job_id=previous["job_id"], release_id=p["release_id"],
                        submission_sha256=data["submission_sha256"], pending_sha256=u.digest(root / "release_pending.json"))
            u.atomic_json(root / "release_authorization.json", auth)
            mutate(root, u, "release_response.json", argv, pin)
            result = dict(auth, released=True, response_sha256=u.digest(root / "release_response.json"))
            u.atomic_json(root / "release.json", result)
        return result


def worker_authorization(root, pin, p, u):
    d = confirmed(root, pin, p, u)
    auth = json.loads(u.regular(root / "release_authorization.json").read_text())
    pending = json.loads(u.regular(root / "release_pending.json").read_text())
    u.require(auth == dict(pin=pin, job_id=d["job_id"], release_id=p["release_id"],
              submission_sha256=u.digest(root / "submission.json"), pending_sha256=u.digest(root / "release_pending.json")),
              "Missing/changed explicit release authorization")
    u.require(pending["job_id"] == d["job_id"] and pending["pin"] == pin
              and pending["command"] == ["scontrol", "release", d["job_id"]], "Release action differs")
    u.require(os.environ.get("SLURM_ARRAY_JOB_ID") == d["job_id"]
              and os.environ.get("SLURM_JOB_ACCOUNT") == "pi_group"
              and os.environ.get("SLURM_CPUS_PER_TASK") == str(p["resources"]["cpus"]), "Allocation identity differs")
    task = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    u.require(re.fullmatch(r"[0-9]+", task) and int(task) < p["resources"]["task_count"], "Array index differs")
    return d, int(task)


def worker(root, pin):
    start = time.monotonic(); p = verify(root, pin); u = helpers(root, pin)
    d, task = worker_authorization(root, pin, p, u)
    r = p["resources"]
    env = dict(os.environ, **{k:str(r["cpus"]) for k in THREAD_KEYS}, PYTHONDONTWRITEBYTECODE="1")
    with u.locked(root / (".task_%04d.lock" % task)):
        folder = root / ("execution/task_%04d" % task)
        u.require(not folder.exists(), "Existing task execution; review rather than rerun")
        folder.mkdir(parents=True)
        try:
            runtime = subprocess.run(gpu_wrap(p, [sys.executable, "-I", "-B", "-c",
                RUNTIME_GATE + (GPU_GATE if p.get("gpu") else ""), str(root / "source"), CORE]),
                env=env, capture_output=True, text=True, timeout=300, check=False)
            runtime_record = dict(returncode=runtime.returncode, stdout=runtime.stdout, stderr=runtime.stderr, timed_out=False)
        except (subprocess.TimeoutExpired, OSError) as exc:
            runtime_record = dict(returncode=None, stdout="", stderr=str(exc), timed_out=isinstance(exc, subprocess.TimeoutExpired))
        u.atomic_json(folder / "runtime.json", dict(runtime_record,
            python=sys.executable, threads=r["cpus"], job_id=d["job_id"], task=task))
        if runtime_record["returncode"] != 0:
            u.atomic_json(folder / "terminal.json", dict(pin=pin, task=task, array_job_id=d["job_id"],
                runtime_gate_failed=True, scientific_work_started=False, scientific_acceptance=False))
            raise RuntimeError("Allocated CPU runtime check failed; saved failure may be fetched after inactivity")
        budget = max(1, int(r["budget_seconds"] - (time.monotonic()-start) - p.get("reduction_budget_seconds", 0)))
        argv = gpu_wrap(p, command(root, p, "worker", task=task, budget=budget, pin=pin))
        with (folder / "stdout.log").open("w") as stdout, (folder / "stderr.log").open("w") as stderr:
            try:
                result = subprocess.run(argv, env=env, stdout=stdout, stderr=stderr, timeout=budget+30, check=False)
                code, timed_out = result.returncode, False
            except subprocess.TimeoutExpired:
                code, timed_out = None, True
        terminal = dict(schema=SCHEMA+".task", pin=pin, release_id=p["release_id"], task=task,
            array_job_id=d["job_id"], protocol_sha256=u.digest(root / "protocol.json"),
            returncode=code, timed_out=timed_out, elapsed_seconds=time.monotonic()-start,
            execution_finished=True, scientific_acceptance=False)
        u.atomic_json(folder / "terminal.json", terminal)
        if code != 0:
            raise RuntimeError("Allocated task failed or timed out; terminal evidence preserved")
        return terminal


# Imports the shipped engine and v2 package and checks the engine identity
# before any numerical work; a missing module fails here, not mid-solve.
RUNTIME_GATE = (
    "import sys; sys.path.insert(0, sys.argv[1]); import numpy as n, scipy, h5py, threadpoolctl; "
    "a=n.array([[2.,1.],[1.,3.]]); w,v=n.linalg.eigh(a); assert n.max(n.abs(a@v-v*w))<1e-12; "
    "from tdgl.bdg.results import code_identity; import v2_68.gap, v2_68.observe, v2_68.stability; "
    "assert code_identity()==sys.argv[2], 'engine identity differs'; "
    "print(n.__version__, scipy.__version__, h5py.__version__, threadpoolctl.__version__, sys.version)")


GPU_GATE = "; from tdgl.bdg.gpu import gpu_runtime_identity; print(gpu_runtime_identity())"


def gpu_wrap(p, argv):
    """GPU tasks: the same command under the GPU interpreter and CUDA prelude."""
    g = p.get("gpu")
    if not g:
        return argv
    if argv[0] != sys.executable:
        raise ValueError("Unexpected worker interpreter")
    return ["bash", "-c", GPU_PRELUDE, "v2-gpu", g["cuda_module"], g["python"], *argv[1:]]


BOOTSTRAP = r'''
import hashlib,json,os,pathlib,shutil,sys,tarfile,tempfile
parent=pathlib.Path(sys.argv[1]);name=sys.argv[2];expected=sys.argv[3];pin=sys.argv[4];action=sys.argv[5]
root=parent/name;archive=parent/(name+'.tar.gz')
def sha(p):
 if any(q.is_symlink() for q in (p,*p.parents)) or not p.is_file():raise SystemExit('Missing/linked control')
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
if sha(archive)!=expected:raise SystemExit('Upload archive mismatch')
if not root.exists() and action!='_stage':raise SystemExit('Run separate stage action before scheduler stages')
if not root.exists():
 stage=pathlib.Path(tempfile.mkdtemp(prefix='.unpack-next-models-',dir=parent))
 try:
  with tarfile.open(archive,'r:gz') as tf:
   seen=set();total=0
   for m in tf:
    p=pathlib.PurePosixPath(m.name);total+=m.size
    if str(p)!=m.name or p.is_absolute() or '..' in p.parts or '\\' in m.name or p.parts[0]!=name or m.name in seen or not m.isfile() or len(seen)>2500 or total>1073741824:raise SystemExit('Unsafe upload archive')
    seen.add(m.name);out=stage/m.name;out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as f:shutil.copyfileobj(tf.extractfile(m),f)
  (stage/name/'worker.sh').chmod(0o755)
  os.rename(stage/name,root)
 finally:shutil.rmtree(stage)
if sha(root/'frozen.json')!=pin:raise SystemExit('Frozen pin mismatch')
f=json.loads((root/'frozen.json').read_text())
if sha(root/'launch.py')!=f['files']['launch.py']['sha256']:raise SystemExit('Launcher changed')
os.execv(sys.executable,[sys.executable,'-I','-B',str(root/'launch.py'),action,str(root),'--pin',pin,*sys.argv[6:]])
'''


def remote_command(root, pin, action, *extra):
    u = helpers(root, pin); p = verify(root, pin)
    archive = u.regular(root.with_name(root.name+".tar.gz"))
    receipt = json.loads(u.regular(root.parent / "release.json").read_text())
    u.require(receipt["pin"] == pin and receipt["archive_sha256"] == u.digest(archive), "Upload archive binding differs")
    return shlex.join([PYTHON, "-I", "-B", "-c", BOOTSTRAP, REMOTE_PARENT, p["release_id"],
                       receipt["archive_sha256"], pin, action, *extra])


def upload(root, pin):
    check(root, pin); remote_command(root, pin, "check")
    subprocess.run(["rsync", "-av", "--ignore-existing", "--rsync-path=mkdir -p "+REMOTE_PARENT+" && rsync",
                    str(root.with_name(root.name+".tar.gz")), HOST+":"+REMOTE_PARENT+"/"], check=True)
    return dict(uploaded=True, submitted=False)


def remote_guarded(root, pin, purpose):
    """Authenticate both hosts before starting the existing180-second lease.

    A SLURM-only release authenticates the new host alone and holds no lease."""
    check(root, pin)
    legacy = verify(root, pin).get("core_count") is None
    nonce = secrets.token_hex(24)
    lease_command = remote_command(root, pin, "_lease", "--nonce", nonce, "--purpose", purpose)
    mutation_command = remote_command(root, pin, "_submit_held" if purpose == "submit-held" else "_release", "--nonce", nonce)
    transport = module(root, "transport")
    folder = root.parent / "transport_attempts" / nonce
    folder.mkdir(parents=True, exist_ok=False)
    evidence = dict(pin=pin, purpose=purpose, nonce=nonce, scheduler_stage_invoked=False,
                    automatic_retry=False, started_unix=time.time())
    transport.record(folder / "transport.json", evidence)
    try:
        with transport.authenticated_hosts((OLD_HOST, HOST) if legacy else (HOST,)) as sockets:
            if not legacy:
                evidence['scheduler_stage_invoked'] = True
                transport.record(folder / "transport.json", evidence)
                subprocess.run(transport.slave(sockets[HOST], HOST, mutation_command), check=True, timeout=150)
                evidence['acknowledged'] = True
                return dict(stage=purpose, finished=True, automatic_next_stage=False)
            process = subprocess.Popen(transport.slave(sockets[OLD_HOST], OLD_HOST, lease_command),
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            try:
                transport.wait_ready(process, dict(lease_ready=True, nonce=nonce, pin=pin, purpose=purpose))
                evidence['scheduler_stage_invoked'] = True
                transport.record(folder / "transport.json", evidence)
                subprocess.run(transport.slave(sockets[HOST], HOST, mutation_command), check=True, timeout=150)
                evidence['acknowledged'] = True
            finally:
                transport.close_lease(process)
    except BaseException as exc:
        evidence['error'] = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        evidence['finished_unix'] = time.time()
        transport.record(folder / "transport.json", evidence)
    return dict(stage=purpose, finished=True, automatic_next_stage=False)


def prepare_return(root, pin):
    remote_only(); p = verify(root, pin); u = helpers(root, pin)
    d = confirmed(root, pin, p, u); q = module(root, "queue_guard"); snapshot = q.collect_slurm()
    u.require(not any(j.split("_")[0] == d["job_id"] for j in snapshot["allocation"]["job_ids"]),
              "Assignment active or pending; no return snapshot")
    with ExitStack() as locks:
        for i in range(p["resources"]["task_count"]): locks.enter_context(u.locked(root / (".task_%04d.lock" % i)))
        # A successful remote prepare may outlive its SSH acknowledgement.
        # Bind the snapshot to this release once so a later client retry gets
        # the same receipt, including after a disconnect.
        prepared = root / "returns/prepared.json"
        if prepared.exists():
            target = json.loads(u.regular(prepared).read_bytes())
            receipt = validate_target(target, pin, p, u)
            published = u.regular(prepared.parent / (receipt["snapshot"] + ".json"))
            packed = u.regular(prepared.parent / (receipt["snapshot"] + ".tar.gz"))
            u.require(u.digest(published) == target["receipt_sha256"] and packed.stat().st_size == receipt["bytes"]
                      and u.digest(packed) == receipt["sha256"], "Prepared snapshot changed")
            return target
        names = []
        for directory in ("results", "leases", "execution", "logs"):
            for path in (root / directory).rglob("*"):
                u.unlinked(path)
                if not path.is_file(): continue
                names.append(path.relative_to(root).as_posix())
        names += [name for name in RECEIPTS if (root / name).is_file()]
        u.require("submission.json" in names and "release_authorization.json" in names,
                  "Missing assignment or release authorization")
        files = {n:dict(bytes=u.regular(root/n).stat().st_size, sha256=u.digest(root/n)) for n in sorted(names)}
        u.require(len(files) <= 30000 and sum(r["bytes"] for r in files.values()) <= return_limit(p),
                  "Compact return exceeds bound; review remote data")
        snap = "compact-"+str(time.time_ns()); folder = root / "returns"; folder.mkdir(exist_ok=True)
        envelope = dict(schema=SCHEMA+".return", pin=pin, release_id=p["release_id"], snapshot=snap,
                        files=files, queue=snapshot, full_saved_row_outputs=True,
                        scientific_acceptance=False, reducer_run_on_login=False)
        archive = folder / (snap+".tar.gz")
        with tarfile.open(archive, "x:gz") as tf:
            raw = (json.dumps(envelope, sort_keys=True, indent=2)+"\n").encode()
            member = tarfile.TarInfo("return.json"); member.size = len(raw); tf.addfile(member, io.BytesIO(raw))
            for name, r in files.items():
                member = tarfile.TarInfo(name)
                member.size = r["bytes"]
                with u.regular(root / name).open("rb") as stream:
                    tf.addfile(member, stream)
                u.require(u.digest(root / name) == r["sha256"], "Return source changed")
        receipt = dict(schema=SCHEMA+".receipt", pin=pin, release_id=p["release_id"], snapshot=snap,
                       bytes=archive.stat().st_size, sha256=u.digest(archive))
        u.atomic_json(folder / (snap+".json"), receipt)
        target = dict(receipt=receipt, receipt_sha256=u.digest(folder / (snap+".json")))
        u.atomic_json(prepared, target)
        return target


def validate_target(target, pin, p, u):
    r = target["receipt"]
    raw = (json.dumps(r, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    u.require(hashlib.sha256(raw).hexdigest() == target["receipt_sha256"] and r["pin"] == pin
              and r["release_id"] == p["release_id"] and r["schema"] == SCHEMA+".receipt"
              and re.fullmatch(r"compact-[0-9]+", r["snapshot"]) and 0 < r["bytes"] <= return_limit(p)
              and re.fullmatch(r"[a-f0-9]{64}", r["sha256"]), "Pinned return target differs")
    return r


def verify_return(path, target, pin, p, u):
    r = validate_target(target, pin, p, u)
    u.require(path.stat().st_size == r["bytes"] and u.digest(path) == r["sha256"], "Return archive mismatch")
    with tarfile.open(path, "r|gz") as tf:
        members = iter(tf)
        first = next(members, None)
        u.require(first and first.isfile() and first.name == "return.json" and first.size <= 16*1024**2, "Invalid return envelope")
        e = json.load(tf.extractfile(first))
        u.require(e["schema"] == SCHEMA+".return" and e["pin"] == pin and e["release_id"] == p["release_id"]
                  and e["snapshot"] == r["snapshot"] and e["scientific_acceptance"] is False
                  and e["full_saved_row_outputs"] is True and e["reducer_run_on_login"] is False,
                  "Return scope differs")
        files, seen = e["files"], set()
        u.require(len(files) <= 30000 and sum(x["bytes"] for x in files.values()) <= return_limit(p), "Return exceeds bound")
        for m in members:
            name = str(u.safe_name(m.name))
            u.require(m.isfile() and name in files and name not in seen
                      and (name.startswith(("results/", "leases/", "execution/", "logs/")) or name in RECEIPTS), "Unexpected return member")
            h = hashlib.sha256()
            with tf.extractfile(m) as stream:
                for b in iter(lambda:stream.read(1024**2), b""): h.update(b)
            u.require(m.size == files[name]["bytes"] and h.hexdigest() == files[name]["sha256"], "Return member mismatch")
            seen.add(name)
        u.require(seen == set(files), "Missing return members")
    return dict(passed=True, files=len(seen), scientific_acceptance=False, scope="full checkpoint return transport integrity")


def remote_prepare(root, pin):
    p = verify(root, pin); u = helpers(root, pin)
    path = root.parent / "return_target.json"
    if path.exists():
        target = json.loads(u.regular(path).read_bytes())
        validate_target(target, pin, p, u)
        return target
    r = subprocess.run(["ssh", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6", HOST, remote_command(root, pin, "_prepare_return")], capture_output=True, text=True, check=True)
    target = json.loads(r.stdout); validate_target(target, pin, p, u)
    u.atomic_json(root.parent / "return_target.json", target, exclusive=False)
    return target


def fetch(root, pin):
    p = verify(root, pin); u = helpers(root, pin)
    target = json.loads(u.regular(root.parent / "return_target.json").read_text())
    r = validate_target(target, pin, p, u); folder = root.parent / "returned"; folder.mkdir(exist_ok=True)
    archive = folder / (r["snapshot"]+".tar.gz")
    if not archive.is_file() or archive.stat().st_size!=r["bytes"] or u.digest(archive)!=r["sha256"]:
        u.require(shutil.disk_usage(folder).free >= r["bytes"]+256*1024**2, "Insufficient local disk headroom")
        subprocess.run(["rsync", "-av", "--partial", "--checksum", HOST+":"+REMOTE_PARENT+"/"+p["release_id"]+"/returns/"+archive.name,
                        str(archive)], check=True)
    proof = verify_return(archive, target, pin, p, u)
    u.atomic_json(folder / (r["snapshot"]+".receipt.json"), target, exclusive=False)
    u.atomic_json(folder / (r["snapshot"]+".validation.json"), proof, exclusive=False)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "upload", "stage", "submit-held", "release", "prepare-return", "fetch", "_stage",
                        "_lease", "_submit_held", "_release", "_worker", "_prepare_return"))
    parser.add_argument("root", type=Path); parser.add_argument("--pin", required=True)
    parser.add_argument("--nonce"); parser.add_argument("--purpose")
    a = parser.parse_args(); root = a.root.absolute()
    if a.action == "_lease": lease(root, a.pin, a.nonce, a.purpose); return
    if a.action == "check": result = check(root, a.pin)
    elif a.action == "upload": result = upload(root, a.pin)
    elif a.action == "stage":
        check(root, a.pin)
        subprocess.run(["ssh", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6", HOST, remote_command(root, a.pin, "_stage")], check=True)
        result = dict(staged=True, submitted=False)
    elif a.action == "_stage":
        remote_only()
        result = stage_inputs(root, a.pin)
    elif a.action in ("submit-held", "release"): result = remote_guarded(root, a.pin, a.action)
    elif a.action in ("_submit_held", "_release"):
        result = guarded_mutation(root, a.pin, a.nonce, "submit-held" if a.action == "_submit_held" else "release")
    elif a.action == "_worker": result = worker(root, a.pin)
    elif a.action == "_prepare_return": result = prepare_return(root, a.pin)
    elif a.action == "prepare-return": result = remote_prepare(root, a.pin)
    else: result = fetch(root, a.pin)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
