#!/bin/bash
set -euo pipefail
exec /u/home/c/cluster_user/.conda/envs/vortex-signatures/bin/python -I -B -c '
import hashlib,json,os,pathlib,sys
r=pathlib.Path(sys.argv[1]);pin=sys.argv[2]
def read(p):
 if any(q.is_symlink() for q in (p,*p.parents)) or not p.is_file():raise SystemExit("Missing/linked control")
 return p.read_bytes()
raw=read(r/"frozen.json")
if hashlib.sha256(raw).hexdigest()!=pin:raise SystemExit("Frozen pin mismatch")
f=json.loads(raw);p=r/"launch.py"
if hashlib.sha256(read(p)).hexdigest()!=f["files"]["launch.py"]["sha256"]:raise SystemExit("Launcher changed")
os.execv(sys.executable,[sys.executable,"-I","-B",str(p),"_worker",str(r),"--pin",pin])
' "$1" "$2"
