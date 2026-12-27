"""Local SSH transport repair for four exact frozen November5 releases.

Only user-invoked submit-held/release stages contact hosts. Scientific files,
remote guard code,180-second lease and scheduler mutation timeouts are unchanged.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import select
import subprocess
import sys
import tempfile
import time


SCHEMA = "hoffman.lease_transport_20261105.v1"
RELEASES = {
    "singlet": ("output/hoffman_next_models_20261105_r1/singlet/hoffman_singlet32_20261105_r1",
                "26da657e43cc6a53ac5329bf7fc957b43e1416b20e8be99ea1cc40ab719b8a8b"),
    "literature": ("output/hoffman_next_models_20261105_r1/literature/hoffman_literature_pilot_20261105_r1",
                   "d75ad1765a66c5a18dbc8c468ef70ca5ac9a1749760a2dda00300419ec29621e"),
    "pure-p": ("output/hoffman_next_models_20261105_r1/pure_p/hoffman_pure_p_slurm_20261105_r1",
               "aea28c5c6be5a22aae3ac9568578e71d60506c6f88f7fbf3185f672539673be2"),
    "matrix-atlas": ("output/hoffman_matrix_atlas_20261105_r1/release/hoffman_matrix_atlas_20261105_r1",
                     "e670cf1211b3626b33a5f805dec84d2c3e50560d064896e2dd509c264b6572a7"),
}


def say(message):
    print(message, file=sys.stderr, flush=True)


def read_regular(path):
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
        raise ValueError("Missing or linked pinned file: " + str(path))
    return path.read_bytes()


def load_release(repo, family):
    name, pin = RELEASES[family]
    root = Path(repo).absolute() / name
    raw = read_regular(root / "frozen.json")
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Frozen release pin differs")
    manifest = json.loads(raw)
    launcher = root / "launch.py"
    if hashlib.sha256(read_regular(launcher)).hexdigest() != manifest["files"]["launch.py"]["sha256"]:
        raise ValueError("Frozen launcher bytes differ")
    spec = importlib.util.spec_from_file_location("pinned_hoffman_transport_target", launcher)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify(root, pin)
    return root, pin, module


def ssh_common(socket):
    return ["ssh", "-S", str(socket), "-o", "ForwardAgent=no", "-o", "ForwardX11=no",
            "-o", "ClearAllForwardings=yes", "-o", "PermitLocalCommand=no", "-o", "RemoteCommand=none"]


def slave(socket, host, command):
    # A missing master must not fall back to a fresh authenticated connection.
    # ProxyCommand is used only on that fallback path, not by an existing mux.
    return ssh_common(socket) + ["-T", "-o", "ControlMaster=no", "-o", "BatchMode=yes",
            "-o", "ProxyCommand=/usr/bin/false", "-o", "StdinNull=no",
            "-o", "ForkAfterAuthentication=no", host, command]


@contextmanager
def authenticated_hosts(hosts):
    # Short paths avoid macOS's Unix-domain socket length limit. mkdtemp is0700.
    with tempfile.TemporaryDirectory(prefix="h2-", dir="/tmp") as folder:
        sockets = {}
        try:
            for index, host in enumerate(hosts):
                socket = Path(folder) / str(index)
                sockets[host] = socket
                say("Authenticate " + host + " (no scheduler command).")
                # No readiness/lease timer runs while the user supplies credentials.
                subprocess.run(ssh_common(socket) + ["-M", "-N", "-f", "-o", "ControlPersist=no",
                    "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=30", host], check=True)
                subprocess.run(ssh_common(socket) + ["-O", "check", host],
                               check=True, stdout=subprocess.DEVNULL, timeout=10)
            yield sockets
        finally:
            for host, socket in reversed(list(sockets.items())):
                if not socket.exists():
                    continue
                try:
                    subprocess.run(ssh_common(socket) + ["-O", "exit", host], check=False,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
                except (subprocess.TimeoutExpired, OSError):
                    say("Could not confirm private SSH master cleanup for " + host)


def wait_ready(process, expected, *, timeout=300, clock=time.monotonic, wait=select.select):
    """Read one bounded newline-terminated receipt, without blocking readline."""
    deadline = clock() + timeout
    next_notice = clock() + 15
    pending = b""
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError("Legacy readiness timed out after authentication; no scheduler command was started")
        if wait([process.stdout], [], [], min(1., remaining))[0]:
            chunk = os.read(process.stdout.fileno(), 4096)
            if not chunk:
                raise ValueError("Legacy connection closed before readiness; no scheduler command was started")
            pending += chunk
            if len(pending) > 16384:
                raise ValueError("Oversized legacy readiness response")
            if b"\n" in pending:
                line, trailing = pending.split(b"\n", 1)
                if trailing.strip():
                    raise ValueError("Unexpected output after legacy readiness")
                try:
                    response = json.loads(line)
                except (UnicodeError, ValueError) as exc:
                    raise ValueError("Malformed legacy readiness response") from exc
                if response != expected or process.poll() is not None:
                    raise ValueError("Legacy readiness identity/connection differs; no scheduler command was started")
                return response
        if clock() >= next_notice:
            say("Waiting for frozen-file verification and the legacy queue check; submission has not started.")
            next_notice = clock() + 15


def close_lease(process):
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            pass  # A lost connection must not prevent process/master cleanup.
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
    finally:
        if process.stdout is not None:
            process.stdout.close()


def record(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(temporary, path)


def execute(repo, family, purpose):
    if purpose not in ("submit-held", "release"):
        raise ValueError("Only separate submit-held or release stages are supported")
    root, pin, frozen = load_release(repo, family)
    say("Checking the unchanged frozen release and scientific inputs locally.")
    frozen.check(root, pin)
    nonce = secrets.token_hex(24)
    # Construct both exact pinned commands before opening a lease. Local archive
    # hashing must not consume the short live queue lease.
    lease_command = frozen.remote_command(root, pin, "_lease", "--nonce", nonce, "--purpose", purpose)
    mutation_command = frozen.remote_command(root, pin,
        "_submit_held" if purpose == "submit-held" else "_release", "--nonce", nonce)
    destination = Path(repo).absolute() / "output/hoffman_lease_transport_20261105_r1/attempts" / nonce
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / "transport.json"
    evidence = dict(schema=SCHEMA, family=family, purpose=purpose, pin=pin, nonce=nonce,
                    controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    started_unix=time.time(), phase="authentication", scheduler_stage_invoked=False,
                    scheduler_acceptance="not_attempted", automatic_retry=False)
    record(path, evidence)
    try:
        with authenticated_hosts((frozen.OLD_HOST, frozen.HOST)) as sockets:
            evidence["phase"] = "legacy_readiness"
            record(path, evidence)
            say("Both hosts authenticated. Checking frozen files and the legacy queue.")
            process = subprocess.Popen(slave(sockets[frozen.OLD_HOST], frozen.OLD_HOST, lease_command),
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            try:
                response = wait_ready(process, dict(lease_ready=True, nonce=nonce, pin=pin, purpose=purpose))
                evidence.update(phase="guarded_scheduler_stage", lease_response=response,
                                scheduler_stage_invoked=True, scheduler_acceptance="unknown_until_remote_receipt")
                record(path, evidence)
                say("Legacy lease ready. Running the unchanged fresh-capacity and " + purpose + " guards.")
                subprocess.run(slave(sockets[frozen.HOST], frozen.HOST, mutation_command),
                               check=True, timeout=150)
                evidence.update(phase="finished", scheduler_acceptance="acknowledged_by_frozen_controller")
            finally:
                close_lease(process)
    except BaseException as exc:
        evidence.update(error=type(exc).__name__ + ": " + str(exc), finished_unix=time.time())
        record(path, evidence)
        if evidence["scheduler_stage_invoked"]:
            say("The remote scheduler stage was invoked. Preserve pending records; review receipts before another attempt.")
        else:
            say("No scheduler mutation command was invoked by this attempt.")
        say("Saved transport evidence: " + str(path))
        raise
    evidence["finished_unix"] = time.time()
    record(path, evidence)
    return dict(family=family, stage=purpose, finished=True, automatic_next_stage=False,
                transport_evidence=str(path), frozen_pin=pin)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=tuple(RELEASES))
    p.add_argument("purpose", choices=("submit-held", "release", "check"))
    p.add_argument("--repo", type=Path, required=True)
    a = p.parse_args(argv)
    if a.purpose == "check":
        root, pin, frozen = load_release(a.repo, a.family)
        result = dict(passed=True, input_only=True, pin=pin, release_id=root.name,
                      frozen_inventory_checked=True, remote_operations=0)
    else:
        result = execute(a.repo, a.family, a.purpose)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
