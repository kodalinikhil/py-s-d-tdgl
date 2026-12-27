"""Delta login-node stages: submission ledger, worker admission and inactive return snapshots.

Adapted from the 16 November stability release. One array per instance, one
GH200 at a time (``%1``). Submission refuses while any other owned GPU job is
queued or running, keeps the 256-CPU cap, and fails closed when sbatch's
answer is lost: the ticket stays without a job ID and blocks every later stage
until it is inspected.
"""
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from shared import (ACCOUNT, BASE, CONCURRENT, CPU_CAP, CPUS, PARTITION, PYTHON, WALL, read, require,
                    sha, verify, wall_seconds, write)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LEDGER = ROOT / "assignments"
JOB = re.compile(r"[0-9][0-9A-Za-z_+\[\],%:-]*")


def queue_gpu_jobs(output):
    jobs = []
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split("|")]
        require(len(parts) == 4 and all(parts), "Cannot interpret fresh squeue record")
        job, partition, state, resources = parts
        require(JOB.fullmatch(job), "Malformed squeue job ID")
        if PARTITION in partition.split(",") or "gpu" in resources.lower():
            jobs.append(dict(job_id=job, partition=partition, state=state, resources=resources))
    return jobs


def reserved_cpus(output):
    records = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split("|")]
        require(len(parts) == 2 and re.fullmatch(r"[0-9]+(?:_[0-9]+)?", parts[0])
                and parts[0] not in records and re.fullmatch(r"[1-9][0-9]*", parts[1]),
                "Unresolved expanded CPU queue record")
        records[parts[0]] = int(parts[1])
    return sum(records.values())


def partition_time_seconds(text):
    match = re.search(r"(?:^|\s)MaxTime=([^\s]+)", text)
    require(match is not None, "Missing fresh partition MaxTime")
    value = match.group(1)
    if value == "UNLIMITED":
        return float("inf")
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d\d):(\d\d)", value)
    require(match is not None, "Unrecognized partition MaxTime")
    days, hours, minutes, seconds = (int(x or 0) for x in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def squeue(*args):
    return subprocess.run(["squeue", "--noheader", "--user=cluster_user", *args], check=True,
                          capture_output=True, text=True, timeout=30).stdout


def empty_gpu_queue(requested):
    jobs = queue_gpu_jobs(squeue("--format=%i|%P|%T|%b"))
    require(not jobs, "Another owned GPU job is queued/running: " + json.dumps(jobs))
    reserved = reserved_cpus(squeue("--array", "--format=%i|%C"))
    require(reserved + requested <= CPU_CAP, "Delta CPU reservations would exceed 256")
    return dict(existing_reserved_cpus=reserved, requested_cpus=requested)


def assignment_inactive(job_id):
    require(re.fullmatch(r"[1-9][0-9]*", job_id), "Invalid array assignment")
    jobs = squeue("--array", "--format=%i").split()
    require(all(JOB.fullmatch(j) for j in jobs), "Cannot parse current assignment queue")
    require(not any(j == job_id or j.startswith(job_id + "_") for j in jobs),
            "Array is still active; preserve it and wait for inactivity")


def inactive():
    for path in sorted(LEDGER.glob("*.json")):
        record = read(path)
        require(record.get("job_id"), "Unconfirmed submission; inspect Slurm and preserve " + str(path))
        assignment_inactive(record["job_id"])


def command(rows, indices, pin, ticket, root=ROOT, job_name="v2_stability"):
    indices = list(indices)
    array = ",".join(str(i) for i in indices) + "%" + str(CONCURRENT)
    return ["sbatch", "--parsable", "--account=" + ACCOUNT, "--partition=" + PARTITION,
            "--constraint=projects", "--nodes=1", "--ntasks=1", "--cpus-per-task=" + str(CPUS),
            "--gpus-per-node=1", "--mem=64G", "--time=" + WALL, "--no-requeue",
            "--array=" + array, "--job-name=" + job_name, "--chdir=" + str(root),
            "--output=" + str(root / "logs/%A_%a.out"), str(root / "worker.sh"), str(root), pin, ticket]


def attempts(index, entries):
    return [r["job_id"] for r in map(read, entries) if index in r["indices"] and r.get("job_id")]


def submit(pin, resume=None):
    protocol = verify(ROOT, pin)
    rows = protocol["rows"]
    require(resume is None or protocol["kind"] == "stability",
            "Gap rows have no resume; a new instance continues an unfinished row")
    LEDGER.mkdir(exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    entries = sorted(LEDGER.glob("*.json"))
    prior = None
    if resume is None:
        require(not entries, "Initial assignment already recorded; inspect assignments")
        indices = list(range(len(rows)))
    else:
        require(resume in rows and entries, "Restart requires an existing assignment")
        inactive()
        index = rows.index(resume)
        tried = [RESULTS / resume / job for job in attempts(index, entries)]
        require(tried, "No predecessor for this row")
        require(not any((p / "result.json").exists() for p in tried), "Row already produced its terminal result")
        prior = next((p for p in reversed(tried) if (p / "krylov.npz").is_file()), None)
        indices = [index]
    capacity = empty_gpu_queue(CPUS * CONCURRENT)
    partition = subprocess.check_output(["scontrol", "show", "partition", PARTITION], text=True, timeout=30)
    require(partition_time_seconds(partition) >= wall_seconds(), "Partition time cap below the wall time")
    ticket = f"{len(entries) + 1:04d}"
    path = LEDGER / (ticket + ".json")
    require(not path.exists(), "Existing submission ticket")
    args = command(rows, indices, pin, ticket, job_name=protocol.get("job_name", "v2_stability"))
    record = dict(pin=pin, indices=indices, previous=str(prior) if prior else None,
                  previous_sha256=sha(prior / "krylov.npz") if prior else None, command=args,
                  capacity=capacity)
    write(path, record)
    answer = subprocess.run(args, capture_output=True, text=True, timeout=120,
                            env={k: v for k, v in os.environ.items() if not k.startswith("SBATCH_")})
    require(answer.returncode == 0 and re.fullmatch(r"[0-9]+(?:;[\w.-]+)?", answer.stdout.strip()),
            "Unconfirmed submission: " + answer.stderr)
    record["job_id"] = answer.stdout.strip().split(";")[0]
    write(path, record)
    print(record["job_id"])


def start(pin, ticket):
    protocol = verify(ROOT, pin)
    require(re.fullmatch(r"[0-9]{4}", ticket), "Invalid assignment")
    path = LEDGER / (ticket + ".json")
    for _ in range(60):
        record = read(path)
        if record.get("job_id"):
            break
        time.sleep(2)
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    require(record.get("job_id") == job and record["pin"] == pin and index in record["indices"],
            "Incorrect assignment")
    name = protocol["rows"][index]
    folder = RESULTS / name / job
    folder.mkdir(parents=True, exist_ok=False)
    prior = record["previous"]
    if prior:
        require(sha(Path(prior) / "krylov.npz") == record["previous_sha256"], "Restart vectors changed")
    os.execv(str(PYTHON), [str(PYTHON), "-B", str(ROOT / "entry.py"), "worker", name, str(folder),
                           prior or "-", pin])


def snapshot(pin):
    import tarfile
    import tempfile

    verify(ROOT, pin)
    require(any(LEDGER.glob("*.json")), "No assignment")
    inactive()
    target = ROOT / "returns"
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        tmp = Path(tmp)
        members, files = {}, []
        for folder in (RESULTS, LEDGER, ROOT / "logs"):
            for path in sorted(folder.rglob("*")):
                if path.is_file() and not path.name.startswith(".") and "__pycache__" not in path.parts:
                    require(path.resolve() == path, "Linked result")
                    key = path.relative_to(ROOT).as_posix()
                    members[key] = sha(path)
                    files.append((key, path))
        write(tmp / "inventory.json", dict(pin=pin, files=members))
        token = sha(tmp / "inventory.json")
        archive = target / (token + ".tgz")
        if not archive.exists():
            with tarfile.open(tmp / "return.tgz", "w:gz") as tar:
                tar.add(tmp / "inventory.json", arcname="inventory.json")
                for key, path in files:
                    tar.add(path, arcname=key)
            (tmp / "return.tgz").rename(archive)
        print(json.dumps(dict(file=archive.name, sha256=sha(archive), pin=pin)))


if __name__ == "__main__":
    action, pin, *extra = sys.argv[1:]
    protocol = verify(ROOT, pin)
    require(ROOT == BASE / protocol["name"] and getpass.getuser() == "cluster_user",
            "Unexpected release location or user")
    if action == "worker":
        start(pin, *extra)
    else:
        require(not os.environ.get("SLURM_JOB_ID"), "Use the login node for scheduler stages")
        with (BASE / ".delta_continuation_submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if action == "submit":
                submit(pin)
            elif action == "resume":
                submit(pin, *extra)
            elif action == "snapshot":
                snapshot(pin)
            else:
                raise ValueError(action)
