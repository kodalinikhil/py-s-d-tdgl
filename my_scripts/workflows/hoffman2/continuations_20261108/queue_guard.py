"""Conservative CPU accounting for the Hoffman UGE/SLURM transition.

Collectors run scheduler commands only on the host on which they are invoked.
They do not connect to either cluster or submit work. Snapshots alone are not
an atomic cross-scheduler guard. The launcher must hold the existing shared
submission lock across both reads and submission, and preserve its lease.
"""
from contextlib import contextmanager
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import re
import socket
import subprocess
import time
import xml.etree.ElementTree as ET


SCHEMA = "hoffman.queue_snapshot.v1"
LEASE_SCHEMA = "hoffman.shared_queue_lease.v1"
USER = "cluster_user"
CORE_LIMIT = 256
MAX_AGE = 120
MAX_CAPTURE_SECONDS = 60
MAX_OUTPUT_BYTES = 8 * 1024 * 1024
SLURM_STATES = frozenset({
    "PENDING", "RUNNING", "SUSPENDED", "COMPLETING", "CONFIGURING",
    "RESIZING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "SIGNALING",
    "STAGE_OUT", "STOPPED", "SPECIAL_EXIT", "BOOT_FAIL", "CANCELLED",
    "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "TIMEOUT",
})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode())


def _positive(value, name):
    require(type(value) is int and value > 0, "Invalid " + name)
    return value


def _timestamp(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            "Invalid queue timestamp")
    return value


def task_count(expression):
    """Count UGE ranges without expanding them; malformed input is never zero."""
    if expression is None:
        return 1
    count = 0
    for part in expression.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)(?:-([1-9][0-9]*)(?::([1-9][0-9]*))?)?",
                             part.strip())
        require(match is not None, "Unknown UGE task allocation")
        first = int(match.group(1))
        last = int(match.group(2)) if match.group(2) else first
        step = int(match.group(3)) if match.group(3) else 1
        require(last >= first, "Reversed UGE task range")
        count += (last - first) // step + 1
    return count


def _xml(raw):
    require(isinstance(raw, str) and len(raw.encode()) <= MAX_OUTPUT_BYTES,
            "Oversized or nontext queue XML")
    require("<!DOCTYPE" not in raw.upper() and "<!ENTITY" not in raw.upper(),
            "Queue XML declarations are not allowed")
    try:
        return ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("Malformed queue XML") from exc


def _field(row, name):
    values = row.findall(name)
    require(len(values) == 1 and values[0].text is not None,
            "Missing or repeated queue field: " + name)
    return values[0].text.strip()


def _uge_rows(queue_xml, user):
    queue = _xml(queue_xml)
    require(queue.tag == "job_info" and all(child.tag in {"queue_info", "job_info"}
                                           for child in queue), "Unknown UGE queue document")
    rows = list(queue.iter("job_list"))
    require(len(list(queue.iter("JB_job_number"))) == len(rows),
            "Unknown UGE allocation structure")
    jobs = {}
    for row in rows:
        job, slots, owner = (_field(row, key) for key in ("JB_job_number", "slots", "JB_owner"))
        require(owner == user and re.fullmatch(r"[1-9][0-9]*", job)
                and re.fullmatch(r"[1-9][0-9]*", slots), "Unknown UGE job, owner or slots")
        tasks = row.findall("tasks")
        require(len(tasks) <= 1, "Repeated UGE task allocation")
        count = task_count(None if not tasks else (tasks[0].text or ""))
        state = row.get("state")
        require(state in {"running", "pending", "error", "finished", "zombie", "hold"},
                "Unknown UGE job state")
        entry = jobs.setdefault(job, dict(tasks=0, running_tasks=0, slots=0, array=False))
        entry["tasks"] += count
        if state in {"running", "error"}:
            entry["running_tasks"] += count
        entry["slots"] = max(entry["slots"], int(slots))
        entry["array"] |= bool(tasks)
    return jobs


def _uge_caps(detail_xml, arrays, user):
    caps = {job: None for job in arrays}
    if detail_xml is None:
        return caps
    document = _xml(detail_xml)
    if document.tag == "unknown_jobs":
        return caps  # Finished/racing jobs remain conservatively reserved.
    require(document.tag == "detailed_job_info" and len(document.findall("djob_info")) == 1,
            "Unknown UGE detailed-job document")
    seen = set()
    for row in document.find("djob_info"):
        require(row.tag == "element", "Unknown UGE detailed-job structure")
        job, owner = _field(row, "JB_job_number"), _field(row, "JB_owner")
        require(job in caps and job not in seen and owner == user, "UGE detailed-job identity changed")
        seen.add(job)
        values = row.findall("JB_ja_task_concurrency")
        if not values:
            continue
        value = (values[0].text or "").strip()
        require(len(values) == 1 and re.fullmatch(r"0|[1-9][0-9]*", value),
                "Malformed or repeated UGE concurrency")
        caps[job] = int(value)
    return caps


def parse_uge(queue_xml, detail_xml=None, user=USER):
    """Count running, queued, held and ambiguous work; absent caps count all tasks."""
    jobs = _uge_rows(queue_xml, user)
    arrays = {job for job, row in jobs.items() if row["array"] and row["tasks"] > 1}
    caps = _uge_caps(detail_xml, arrays, user)
    for job, row in jobs.items():
        cap = caps.get(job)
        row["task_concurrency"] = cap
        row["effective_tasks"] = row["tasks"]  # All pending/held UGE tasks reserve CPUs too.
        row["cores"] = row["effective_tasks"] * row["slots"]
        row["concurrency_source"] = ("not_needed" if job not in arrays else
                                     "unavailable_conservative" if cap is None else
                                     "unlimited" if cap == 0 else "qstat_detailed_job")
    return dict(user=user, cores=sum(row["cores"] for row in jobs.values()),
                job_ids=sorted(jobs, key=int), jobs=jobs,
                array_policy="all_tasks_reserved; no concurrency discount",
                xml_sha256=sha(queue_xml.encode()),
                concurrency_xml_sha256=None if detail_xml is None else sha(detail_xml.encode()))


def parse_slurm(text, user=USER):
    """Parse expanded %i|%T|%C|%u; reserve every task even for throttled arrays.

    The deliberately conservative SLURM policy never infers an array cap from
    one pending line. Compressed array IDs, steps and heterogeneous jobs require
    a separately tested adapter and are refused here.
    """
    require(isinstance(text, str) and len(text.encode()) <= MAX_OUTPUT_BYTES,
            "Oversized or nontext SLURM queue")
    jobs = {}
    for line in text.splitlines():
        require(bool(line.strip()), "Unexpected blank SLURM queue record")
        fields = [field.strip() for field in line.split("|")]
        require(len(fields) == 4, "Malformed SLURM queue record")
        job, state, cpus, owner = fields
        require(re.fullmatch(r"[1-9][0-9]*(?:_(?:0|[1-9][0-9]*))?", job)
                and job not in jobs, "Unknown or repeated SLURM job/task identity")
        require(owner == user, "SLURM queue owner differs")
        require(state in SLURM_STATES, "Unknown SLURM job state")
        require(re.fullmatch(r"[1-9][0-9]*", cpus), "Unknown SLURM CPU reservation")
        jobs[job] = dict(state=state, cores=int(cpus), owner=owner)
    return dict(user=user, cores=sum(row["cores"] for row in jobs.values()),
                job_ids=sorted(jobs), jobs=jobs, stdout_sha256=sha(text.encode()),
                array_policy="all_expanded_tasks_reserved; no concurrency discount")


def _command(argv, run):
    result = run(argv, check=False, capture_output=True, text=True, timeout=20)
    require(result.returncode == 0, "Queue command failed: " + argv[0])
    require(isinstance(result.stdout, str) and isinstance(result.stderr, str)
            and len(result.stdout.encode()) + len(result.stderr.encode()) <= MAX_OUTPUT_BYTES,
            "Oversized or nontext queue command result")
    return dict(argv=argv, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr,
                stdout_sha256=sha(result.stdout.encode()), stderr_sha256=sha(result.stderr.encode()))


def _command_valid(record, expected):
    require(isinstance(record, dict) and record.get("argv") == expected
            and type(record.get("returncode")) is int and record["returncode"] == 0,
            "Queue command identity or status differs")
    for field in ("stdout", "stderr"):
        text = record.get(field)
        require(isinstance(text, str) and len(text.encode()) <= MAX_OUTPUT_BYTES
                and sha(text.encode()) == record.get(field + "_sha256"), "Queue capture hash differs")


def _queue_command(scheduler, user):
    return (["qstat", "-xml", "-u", user, "-s", "a"] if scheduler == "uge" else
            ["squeue", "--me", "--array", "--noheader", "--format=%i|%T|%C|%u"])


def _collect(scheduler, user, run, clock):
    require(pwd.getpwuid(os.getuid()).pw_name == user, "Collector must run as the target queue owner")
    start = clock()
    commands = [_command(_queue_command(scheduler, user), run)]
    if scheduler == "uge":
        jobs = _uge_rows(commands[0]["stdout"], user)
        arrays = sorted((j for j, v in jobs.items() if v["array"] and v["tasks"] > 1), key=int)
        if arrays:
            commands.append(_command(["qstat", "-xml", "-j", ",".join(arrays)], run))
        allocation = parse_uge(commands[0]["stdout"],
                               commands[1]["stdout"] if arrays else None, user)
    else:
        allocation = parse_slurm(commands[0]["stdout"], user)
    result = dict(schema=SCHEMA, scheduler=scheduler, user=user, host=socket.getfqdn(),
                  started_unix=start, finished_unix=clock(), commands=commands, allocation=allocation)
    validate_snapshot(result, scheduler, now=result["finished_unix"], user=user)
    return result


def collect_uge(user=USER, *, run=None, clock=None):
    return _collect("uge", user, run or subprocess.run, clock or time.time)


def collect_slurm(user=USER, *, run=None, clock=None):
    return _collect("slurm", user, run or subprocess.run, clock or time.time)


def validate_snapshot(snapshot, scheduler, *, now=None, max_age=MAX_AGE, user=USER):
    require(scheduler in {"uge", "slurm"}, "Unknown scheduler")
    now = _timestamp(time.time() if now is None else now)
    _positive(max_age, "maximum queue age")
    require(max_age <= MAX_AGE, "Queue freshness policy cannot be weakened")
    require(isinstance(snapshot, dict), "Queue snapshot must be an object")
    require(snapshot.get("schema") == SCHEMA and snapshot.get("scheduler") == scheduler
            and snapshot.get("user") == user and isinstance(snapshot.get("host"), str)
            and bool(snapshot["host"]), "Queue snapshot identity differs")
    start, finish = _timestamp(snapshot.get("started_unix")), _timestamp(snapshot.get("finished_unix"))
    require(0 <= finish - start <= MAX_CAPTURE_SECONDS and finish <= now + 5
            and start <= now + 5 and now - start <= max_age,
            "Stale, future or excessively slow queue snapshot")
    records = snapshot.get("commands")
    require(isinstance(records, list) and len(records) in (1, 2), "Queue commands missing")
    _command_valid(records[0], _queue_command(scheduler, user))
    if scheduler == "uge":
        jobs = _uge_rows(records[0]["stdout"], user)
        arrays = sorted((j for j, v in jobs.items() if v["array"] and v["tasks"] > 1), key=int)
        require(len(records) == (2 if arrays else 1), "UGE detail capture missing or unexpected")
        if arrays:
            _command_valid(records[1], ["qstat", "-xml", "-j", ",".join(arrays)])
        actual = parse_uge(records[0]["stdout"], records[1]["stdout"] if arrays else None, user)
    else:
        require(len(records) == 1, "Unexpected SLURM queue command")
        actual = parse_slurm(records[0]["stdout"], user)
    require(snapshot.get("allocation") == actual, "Stored queue allocation differs from raw evidence")
    return actual


def capacity(uge, slurm, *, requested_cpus=8, blas_threads=8, now=None, max_age=MAX_AGE):
    """Verify captured evidence and the combined ceiling, without submitting."""
    _positive(requested_cpus, "requested CPUs")
    _positive(blas_threads, "BLAS threads")
    require(blas_threads <= requested_cpus <= CORE_LIMIT, "BLAS/requested CPUs exceed allocation or ceiling")
    now = time.time() if now is None else now
    u = validate_snapshot(uge, "uge", now=now, max_age=max_age)
    s = validate_snapshot(slurm, "slurm", now=now, max_age=max_age)
    total = u["cores"] + s["cores"] + requested_cpus
    require(total <= CORE_LIMIT, "Fresh UGE plus SLURM plus requested/BLAS cores exceeds 256")
    return dict(uge_cores=u["cores"], slurm_cores=s["cores"], requested_cpus=requested_cpus,
                blas_threads=blas_threads, total_reserved_cores=total, ceiling=CORE_LIMIT,
                uge_snapshot_sha256=fingerprint(uge), slurm_snapshot_sha256=fingerprint(slurm),
                checked_unix=now, cross_scheduler_atomic=False,
                scope="Snapshot accounting only; launcher must maintain the shared submission lock")


def _regular(path):
    path = Path(path).absolute()
    require(not any(p.is_symlink() for p in (path, *path.parents)) and path.is_file(),
            "Missing or linked guard file")
    return path


@contextmanager
def locked(path):
    """Use the same advisory flock file as the preserved UGE launchers."""
    path = Path(path).absolute()
    require(not any(p.is_symlink() for p in (path, *path.parents)), "Linked submission lock")
    descriptor = os.open(str(path), os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def assert_locked_lease(lease_path, lock_path, nonce, *, now=None, minimum_remaining=60):
    """Check a live shared lock held by the launcher's separate UGE reader.

    This is evidence of a cooperating writer lease, not a transaction with
    either scheduler. The caller rechecks immediately before sbatch and keeps
    the lease owner alive until the submission response has been recorded.
    """
    now = _timestamp(time.time() if now is None else now)
    _positive(minimum_remaining, "minimum lease lifetime")
    require(minimum_remaining >= 60, "Lease safety interval cannot be weakened")
    require(isinstance(nonce, str) and re.fullmatch(r"[0-9a-f]{32,128}", nonce), "Invalid lease nonce")
    lease_file, lock_file = _regular(lease_path), _regular(lock_path)
    require(lease_file.stat().st_size <= 2 * MAX_OUTPUT_BYTES, "Oversized queue lease")
    lease = json.loads(lease_file.read_text())
    require(isinstance(lease, dict), "Queue lease must be an object")
    require(lease.get("schema") == LEASE_SCHEMA and lease.get("nonce") == nonce
            and lease.get("state") == "active", "Inactive or mismatched queue lease")
    start, end = _timestamp(lease.get("started_unix")), _timestamp(lease.get("expires_unix"))
    require(start <= now + 5 and 0 < end - start <= 180 and end - now >= minimum_remaining,
            "Queue lease expired, future or too close to expiry")
    validate_snapshot(lease.get("uge_snapshot", {}), "uge", now=now)
    require(lease["uge_snapshot"]["started_unix"] >= start,
            "UGE snapshot predates the shared lock lease")
    descriptor = os.open(str(lock_file), os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "r+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)
            raise ValueError("UGE lease no longer holds the shared submission lock")
    return lease
