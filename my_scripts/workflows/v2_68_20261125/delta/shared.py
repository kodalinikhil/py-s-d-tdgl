"""Constants and file checks shared by the Mac, Delta login-node and Delta worker stages.

The instance (its kind, rows, inputs and name) is described by the pinned
``protocol.json``; everything here is common to every v2 Delta instance.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

HOST = "cluster_user@dtai-login.delta.ncsa.illinois.edu"
BASE = Path("/projects/project/cluster_user")
PYTHON = BASE / "conda/bdg-gpu-20261013-r1/bin/python"
MODULE = "python/miniforge3_pytorch/2.10.0"
ACCOUNT = "project-dtai-gh"
PARTITION = "ghx4"
ENGINE = "fcf934303355e0299bd99fc6e12090a8a488ff9dd845b43c27f0d4397d508f65"
CPUS = 32
CPU_CAP = 256
# One GH200 at a time (Q7): every array runs with a %1 throttle and is refused
# while any other owned GPU job is queued or running.
CONCURRENT = 1
WALL = "12:00:00"
WORK_SECONDS = 11 * 3600
# The CUDA parity suite that passed in job 3675576 (71 cases, 24 need CUDA). It
# runs in every allocation before an input is read; TDGL_REQUIRE_CUDA=1 turns a
# CUDA skip into a failure.
GATE_FILES = ("tdgl/test/test_bdg_gpu_backend.py", "tdgl/test/test_bdg_signed_couplings.py",
              "tdgl/test/test_bdg_channel_kernel.py", "tdgl/test/test_bdg_pairing_cutoff.py")
GATE_CASES = 71
# stability: one sector spectrum per task; gap: one row's twist ladder per task
# (v2_68.gap.solve_row with the dense GPU backend). Gap rows have no in-instance
# resume: an unfinished row continues through a new instance bound to its checkpoint.
KINDS = ("stability", "gap")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, obj):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as tmp:
        json.dump(obj, tmp, indent=2, sort_keys=True, allow_nan=False,
                  default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
        tmp.write("\n")
    os.replace(tmp.name, path)


def verify(root, pin):
    require(re.fullmatch("[0-9a-f]{64}", pin or "") and sha(root / "frozen.json") == pin,
            "Different release pin")
    for rel, digest in read(root / "frozen.json").items():
        p = root / rel
        require(p.resolve() == p and p.is_file() and sha(p) == digest, "Changed release file: " + rel)
    protocol = read(root / "protocol.json")
    require(protocol["engine"] == ENGINE and protocol["kind"] in KINDS
            and protocol["concurrent"] == CONCURRENT and root.name == protocol["name"],
            "Protocol identity differs")
    if protocol["kind"] == "gap":
        require(protocol["method"] == "dense_gpu" and protocol["release_id"] == protocol["name"],
                "Gap protocol differs")
    return protocol


def science_path(root):
    for entry in (str(root / "source"),):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def wall_seconds(text=WALL):
    return sum(int(x) * m for x, m in zip(text.split(":"), (3600, 60, 1)))
