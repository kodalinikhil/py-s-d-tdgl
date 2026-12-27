"""Pinned standard-library file/receipt helpers from the validated held launcher."""

from contextlib import contextmanager

import fcntl, hashlib, json, os, secrets

from pathlib import Path, PurePosixPath

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    h = hashlib.sha256()
    with regular(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def safe_name(name):
    require(isinstance(name, str) and name and "\\" not in name, "Unsafe path")
    p = PurePosixPath(name)
    require(str(p) == name and not p.is_absolute() and ".." not in p.parts, "Unsafe path")
    return p

def unlinked(path):
    path = Path(path).absolute()
    require(not any(p.is_symlink() for p in (path, *path.parents)), "Linked path")
    return path

def regular(path):
    path = unlinked(path)
    require(path.is_file(), "Missing regular file: " + str(path))
    return path

def atomic_json(path, value, exclusive=True):
    path = unlinked(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    temp = path.with_name("." + path.name + "." + secrets.token_hex(8))
    try:
        with temp.open("xb") as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        if exclusive:
            os.link(temp, path)
        else:
            os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()

@contextmanager
def locked(path):
    path = unlinked(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
