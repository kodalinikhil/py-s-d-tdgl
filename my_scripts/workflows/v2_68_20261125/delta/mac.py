"""Mac stages for a v2 Delta instance (stability or gap). Remote actions run only when invoked.

check, preview and collect are local. upload, submit, resume and fetch contact
Delta and are run by the user only.
"""
import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from shared import BASE, HOST, MODULE, PYTHON, read, require, sha, verify, write

ROOT = Path(__file__).resolve().parent
PIN = (ROOT / "release.pin").read_text().strip()
LOCAL_ONLY = {"inventory.json", "results/spectrum_summary.json", "results/gap_summary.json"}


def remote_root(protocol):
    return BASE / protocol["name"]


def remote(args):
    command = ("module load " + MODULE + " && unset PYTHONPATH PYTHONHOME "
               "&& export PYTHONNOUSERSITE=1 && " + shlex.join(list(map(str, args))))
    return subprocess.check_output(
        ["ssh", "-o", "ServerAliveInterval=30", HOST, "bash -lc " + shlex.quote(command)], text=True)


INSTALL = """
import json,sys,hashlib,tarfile,os,tempfile,shutil
from pathlib import Path
arc,dest=map(Path,sys.argv[1:3]); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def check(p):
 if p.resolve()!=p or sha(p/'frozen.json')!=sys.argv[4]:raise ValueError('Changed release')
 for n,h in json.loads((p/'frozen.json').read_bytes()).items():
  f=p/n
  if f.resolve()!=f or sha(f)!=h:raise ValueError(n)
if sha(arc)!=sys.argv[3]:raise ValueError('Archive mismatch')
with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
 stage=Path(tmp)/'release';stage.mkdir()
 if not dest.exists():
  with tarfile.open(arc) as t:
   for m in t:
    n=Path(m.name)
    if n.is_absolute() or '..' in n.parts or not m.isfile():raise ValueError(m.name)
    p=stage/n;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as out:shutil.copyfileobj(t.extractfile(m),out)
  for name in ('worker.sh','stage.sh'):
   if (stage/name).exists():(stage/name).chmod(0o755)
  check(stage);stage.rename(dest)
 check(dest)
arc.unlink()
print('Staged',dest)
"""


def upload(protocol):
    import uuid

    landing = str(BASE / ("." + protocol["name"] + "-" + uuid.uuid4().hex + ".tgz"))
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "upload.tgz"
        with tarfile.open(archive, "w:gz") as tar:
            for name in ["frozen.json", *read(ROOT / "frozen.json")]:
                tar.add(ROOT / name, arcname=name)
        subprocess.run(["rsync", "-av", str(archive), HOST + ":" + landing], check=True)
        print(remote([PYTHON, "-I", "-B", "-c", INSTALL, landing, remote_root(protocol), sha(archive), PIN]))


def fetch(protocol):
    answer = json.loads(remote([PYTHON, "-B", remote_root(protocol) / "scheduler.py", "snapshot", PIN]))
    name = answer["file"]
    require(re.fullmatch(r"[0-9a-f]{64}\.tgz", name) and answer["pin"] == PIN, "Invalid snapshot")
    base = ROOT / "returned"
    base.mkdir(exist_ok=True)
    target = base / name[:-4]
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            tmp = Path(tmp)
            archive = tmp / name
            # one remote source per call: macOS rsync 2.6.9 accepts nothing else
            subprocess.run(["rsync", "-av", HOST + ":" + str(remote_root(protocol) / "returns" / name),
                            str(archive)], check=True)
            require(sha(archive) == answer["sha256"], "Download checksum mismatch")
            stage = tmp / "snapshot"
            stage.mkdir()
            with tarfile.open(archive) as tar:
                for member in tar:
                    relative = Path(member.name)
                    require(not relative.is_absolute() and ".." not in relative.parts and member.isfile(),
                            "Invalid snapshot member")
                    path = stage / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as out:
                        shutil.copyfileobj(tar.extractfile(member), out)
            inventory(stage, name[:-4], protocol)
            stage.rename(target)
    inventory(target, name[:-4], protocol)
    write(base / "latest.json", dict(snapshot=target.name))
    print(target)


def inventory(folder, token, protocol):
    path = folder / "inventory.json"
    require(sha(path) == token, "Inventory differs")
    listed = read(path)
    require(listed["pin"] == PIN, "Different release")
    for name, digest in listed["files"].items():
        member = folder / name
        require(member.resolve() == member and folder in member.parents and sha(member) == digest,
                "Changed result: " + name)
    assigned = {}
    for ticket in (folder / "assignments").glob("*.json"):
        record = read(ticket)
        job = record["job_id"]
        require(record["pin"] == PIN and job not in assigned and re.fullmatch("[0-9]+", job),
                "Invalid snapshot assignment")
        assigned[job] = record["indices"]
    require(assigned, "Snapshot missing assignment ledger")
    rows = protocol["rows"]
    for attempt in (folder / "results").glob("*/*"):
        require(attempt.parent.name in rows and rows.index(attempt.parent.name) in assigned.get(attempt.name, []),
                "Snapshot row does not match its Slurm assignment")
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    require(actual - set(listed["files"]) <= LOCAL_ONLY, "Unlisted snapshot payload")


if __name__ == "__main__":
    protocol = verify(ROOT, PIN)
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("stage", choices=("check", "preview", "upload", "submit", "resume", "fetch", "collect"))
    cli.add_argument("row", choices=protocol["rows"], nargs="?")
    arguments = cli.parse_args()
    require((arguments.stage == "resume") == bool(arguments.row), "Only resume takes one row")
    if arguments.stage == "check":
        subprocess.run([sys.executable, "-B", str(ROOT / "entry.py"), "check", PIN], check=True)
    elif arguments.stage == "preview":
        import scheduler

        print(shlex.join(scheduler.command(protocol["rows"], range(len(protocol["rows"])), PIN, "0001",
                                           root=remote_root(protocol),
                                           job_name=protocol.get("job_name", "v2_stability"))))
        print("rows:", ", ".join(f"{i}={row}" for i, row in enumerate(protocol["rows"])))
    elif arguments.stage == "upload":
        upload(protocol)
    elif arguments.stage in ("submit", "resume"):
        print(remote([PYTHON, "-B", remote_root(protocol) / "scheduler.py", arguments.stage, PIN,
                      *([arguments.row] if arguments.row else [])]))
    elif arguments.stage == "fetch":
        fetch(protocol)
    else:
        base = ROOT / "returned"
        token = read(base / "latest.json")["snapshot"]
        require(re.fullmatch("[0-9a-f]{64}", token), "Invalid snapshot identity")
        target = base / token
        inventory(target, token, protocol)
        (target / "results").mkdir(exist_ok=True)
        subprocess.run([sys.executable, "-B", str(ROOT / "entry.py"), "collect", str(target / "results"), PIN],
                       check=True)
