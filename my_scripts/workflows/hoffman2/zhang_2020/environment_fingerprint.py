#!/usr/bin/env python3
"""Write a deterministic fingerprint of the Hoffman2 runtime environment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

PACKAGES = (
    "cloudpickle",
    "h5py",
    "ipython",
    "joblib",
    "matplotlib",
    "meshpy",
    "numba",
    "numpy",
    "pint",
    "scipy",
    "shapely",
    "tqdm",
)


def build_fingerprint(source_digest: str) -> dict:
    package_versions = {
        name: importlib.metadata.version(name) for name in sorted(PACKAGES)
    }
    conda_records = {}
    conda_meta = Path(sys.prefix) / "conda-meta"
    for path in sorted(conda_meta.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        name = str(record.get("name", "")).lower()
        if name not in package_versions:
            continue
        conda_records[name] = {
            "version": record.get("version"),
            "build": record.get("build"),
            "channel": record.get("channel"),
        }
    return {
        "schema_version": 1,
        "source_digest": source_digest,
        "environment_prefix": str(Path(sys.prefix).resolve()),
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
        },
        "packages": package_versions,
        "conda_records": conda_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-digest", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(build_fingerprint(args.source_digest), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
