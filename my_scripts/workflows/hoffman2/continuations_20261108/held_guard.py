"""Read-only identity checks for the three November5 CPU releases."""
import hashlib
import importlib.util
import json
import re
import subprocess
import time
from pathlib import Path

USER = "cluster_user"
ACCOUNT = "pi_group"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def query(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
    require(result.returncode == 0, "Read-only scheduler query failed: " + result.stderr[:1000])
    require(len(result.stdout.encode()) + len(result.stderr.encode()) <= 4 * 1024**2,
            "Excessive scheduler output")
    return dict(command=command, stdout=result.stdout, stderr=result.stderr,
                returncode=0, collected_unix=time.time())


def predecessor_check(protocol, *, uge_snapshot=None, queue_guard=None):
    """Pin audited inactive predecessor receipts; never infer current inactivity."""
    old = protocol['continuation_predecessor']
    root = Path(old['root'])
    require(not any(p.is_symlink() for p in (root, *root.parents)), 'Linked predecessor')
    for name, expected in old['files'].items():
        path = root / name
        require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
                and hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'Changed predecessor: ' + name)
    snapshot = query(['squeue','--noheader','--array','--states=all','--user='+USER,'--format=%i|%512Z'])
    for line in snapshot['stdout'].splitlines():
        if not line.strip():
            continue
        values = line.strip().split('|')
        require(len(values) == 2 and re.fullmatch(r'[1-9][0-9]*(?:_[0-9]+)?', values[0]), 'Unknown queue identity')
        require(values[0].split('_')[0] != old['job_id'] and values[1].strip() != str(root),
                'Predecessor still active')
    retired_path = Path(__file__).with_name('retired_guard.py')
    spec = importlib.util.spec_from_file_location('continuation_retired_guard', retired_path)
    retired = importlib.util.module_from_spec(spec); spec.loader.exec_module(retired)
    # Includes fresh queue/accounting, original pending pin and absent authorization.
    retired_proof = retired.predecessor_check(root.parent)
    return dict(job_id=old['job_id'], inactive_verified=True, queue=snapshot,
                files=old['files'], retired_r1=retired_proof)


def records(raw):
    result = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        keys = list(re.finditer(r"(?:^|\s)([A-Za-z][A-Za-z0-9_/:]*)=", line))
        require(keys and not line[:keys[0].start()].strip(), "Malformed scontrol output")
        row = {}
        for i, match in enumerate(keys):
            key = match.group(1)
            require(key not in row, "Repeated scontrol key")
            row[key] = line[match.end():keys[i+1].start() if i+1 < len(keys) else len(line)].strip()
        require("JobId" in row, "Missing job identity")
        result.append(row)
    require(0 < len(result) <= 16, "Missing or excessive job details")
    return result


def task_ids(text, count, concurrency=None):
    match = re.fullmatch(r"([0-9,-]+)(?:%([1-9][0-9]*))?", text) if isinstance(text, str) else None
    require(match is not None, "Unknown array task notation")
    if match[2] is not None:
        require(type(concurrency) is int and concurrency > 0 and int(match[2]) == concurrency,
                "Array task throttle differs from the declared concurrency")
    text = match[1]
    result = set()
    for part in text.split(","):
        ends = part.split("-")
        require(len(ends) <= 2, "Malformed task range")
        first, last = int(ends[0]), int(ends[-1])
        require(0 <= first <= last < count, "Task outside declared array")
        segment = set(range(first, last+1))
        require(not result & segment, "Duplicate task detail")
        result |= segment
    return result


def validate_held(raw, root, pin, submission, protocol):
    r = protocol["resources"]
    job, comment = submission["job_id"], submission["comment"]
    details = records(raw)
    covered = set()
    for row in details:
        require(row.get("ArrayJobId") == job, "Held array identity differs")
        ids = task_ids(row.get("ArrayTaskId"), r["task_count"], r["concurrency"])
        if "ArrayTaskThrottle" in row:
            require(row["ArrayTaskThrottle"] == str(r["concurrency"]),
                    "ArrayTaskThrottle differs from the declared concurrency")
        require(not covered & ids, "Repeated held tasks")
        covered |= ids
        expected = dict(JobName=protocol["job_name"], Account=ACCOUNT, JobState="PENDING",
                        Reason="JobHeldUser", Priority="0", Comment=comment, RunTime="00:00:00",
                        NumCPUs=str(r["cpus"]), NumTasks="1", **{"CPUs/Task":str(r["cpus"])},
                        TimeLimit=r["walltime"], WorkDir=str(root))
        require(all(row.get(k) == v for k, v in expected.items()), "Held identity/resources/state differ")
        require(re.fullmatch(USER + r"\([0-9]+\)", row.get("UserId", "")), "Held owner differs")
        # SLURM reports the same one-node request as 1 or 1-1. Independently bind ReqTRES.
        require(row.get("NumNodes") in ("1", "1-1"), "Held node count differs")
        tres = dict(x.split("=", 1) for x in row.get("ReqTRES", "").split(",") if "=" in x)
        require(tres.get("node") == "1" and tres.get("cpu") == str(r["cpus"]), "Held TRES differs")
        gib = r["memory_gib"]
        require(row.get("MinMemoryNode") in (f"{gib}G", f"{gib*1024}M", f"{gib*1024**2}K", str(gib*1024)),
                "Held memory differs")
        require(row.get("Command") in (str(root / "worker.sh"), str(root / "worker.sh")+" "+str(root)+" "+pin),
                "Held worker command differs")
        for key, suffix in (("StdOut", "out"), ("StdErr", "err")):
            # An uninstantiated aggregate can contain even a single task.
            # NO_VAL is not a concrete child task ID; bind the aggregate job.
            aggregate = row.get("JobId") == row.get("ArrayJobId") == job
            values = ids | ({4294967294} if aggregate else set())
            pattern = re.escape(str(root / "logs")) + r"/(?:%A|"+job+r")_(?:%a|"+"|".join(map(str, sorted(values)))+r")\."+suffix
            require(re.fullmatch(pattern, row.get(key, "")), "Held log destination differs")
    require(covered == set(range(r["task_count"])), "Incomplete held task coverage")
    return dict(passed=True, task_ids=sorted(covered), details=details)


def held_job(root, pin, submission, protocol):
    record = query(["scontrol", "--oneliner", "show", "job", submission["job_id"]])
    return dict(validate_held(record["stdout"], root, pin, submission, protocol), query=record)


def account_check():
    record = query(["sacctmgr", "-nP", "show", "assoc", "user="+USER, "format=Account,QOS"])
    accounts = [line.split("|")[0].strip() for line in record["stdout"].splitlines() if line.strip()]
    require(ACCOUNT in accounts, "Required PI account missing from fresh association query")
    return record
