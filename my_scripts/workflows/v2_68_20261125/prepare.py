"""Build immutable v2 release instances (local and offline; nothing is uploaded).

Every instance ships the same source: the pairing-extension engine
``tdgl/bdg`` (identity fcf934...), ``tdgl/vortexlattice`` and the ``v2_68``
worker package. ``source_pin`` is the SHA-256 over those files; every instance
records it, so two instances with the same source pin ran the same code.

Hoffman CPU instances reuse the square-models launch protocol (held submission,
separate release, compact return, fetch) with the controls of
``hoffman2/continuations_20261108`` and the checked packaging helpers of
``packaging``. Each instance refuses an existing folder; a changed instance needs
a new name. The shipped ``tdgl/__init__.py`` is ``packaging/tdgl_init.py``: the
package file on main imports the finite-volume solver, which instances do not carry.

    python prepare.py source                 # print the source pin and file list
    python prepare.py gap-wave1              # A5 and A6, both chiralities, grids 4 -> 8 + plain
    python prepare.py obs-timing             # one 68x68 observation-timing lane on the A1 seed
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUTPUT = REPO / "output/v2_68_20261125"
CONTROLS = REPO / "my_scripts/workflows/hoffman2/continuations_20261108"
HELPERS = HERE / "packaging"
HELPER_SHA = dict(build="3c57ffae22a412eca5641ab9cf4c7624e4145c97784dacbb68c7373154cd0746",
                  template="01c44b3b3b31295c0f75e33f1a46c68f368e74e33230322d7a3a3d861b111885")
SCHEMA = "hoffman.v2_68.v1"
PYTHON = "/u/home/c/cluster_user/.conda/envs/vortex-signatures/bin/python"

sys.path[:0] = [str(HERE), str(REPO)]
from v2_68.common import ENGINE, PILOT_LADDER  # noqa: E402

# Instance specifications. Resources: task_count, cpus, memory_gib, walltime,
# concurrency, worker budget seconds (inside the wall time).
INSTANCES = {
    "gap-wave1": dict(
        release_id="v2_68_gap_wave1_20261125_r1", folder="hoffman_gap_wave1", kind="gap",
        rows=["A5p", "A5m", "A6p", "A6m"], ladder=list(PILOT_LADDER), plain_confirmation=True,
        method="dense", job_name="v2_gap_w1", resources=[4, 32, 24, "1-00:00:00", 4, 84000],
        return_limit_bytes=8 * 1024**3,
        purpose="Wave 1 field pilot (D6): d+id' and p+ip, both chiralities, 68x68 square, "
                "ordinary grids 4 -> 8, plain-mixing confirmation at grid 8."),
    "gap-lockcheck": dict(
        release_id="v2_68_gap_lockcheck_20261130_r1", folder="hoffman_gap_lockcheck", kind="gap",
        rows=["A5p"], ladder=[8], plain_confirmation=True, method="dense", job_name="v2_gap_lock",
        resources=[1, 32, 24, "1-00:00:00", 1, 84000], return_limit_bytes=8 * 1024**3,
        purpose="d+id' quadrature check: the chi=+1 seed relaxed directly on the ordinary grid 8, "
                "no grid-4 stage, then plain-mixing confirmation."),
    "gap-wave2": dict(
        release_id="v2_68_gap_wave2_20261130_r1", folder="hoffman_gap_wave2", kind="gap",
        rows=["A1", "A3", "A4", "B1", "B2"], ladder=[4, 8, 12], plain_confirmation=True,
        method="dense", job_name="v2_gap_w2", resources=[5, 32, 24, "1-00:00:00", 5, 84000],
        return_limit_bytes=8 * 1024**3,
        purpose="Wave 2 gap solves at 68x68: s, d, s+id (t' band), C2 s, C2 s+d; ordinary grids "
                "4 -> 8 -> 12, plain-mixing confirmation at grid 12. A2 deferred."),
    "gpu-qualify": dict(
        release_id="v2_68_gpu_qualify_20261130_r1", folder="hoffman_gpu_qualify", kind="gpu_qualify",
        rows=["A1", "A4", "A6p"], job_name="v2_gpu_q", resources=[1, 16, 64, "02:00:00", 1, 6600],
        return_limit_bytes=256 * 1024**2,
        gpu=dict(partition="campus", gres="gpu:1", constraint="A100|H200", cuda_module="cuda/12.4",
                 python="/u/scratch/c/cluster_user/py-s-d-tdgl/envs/hoffman-gpu-20261025-r1/bin/python"),
        purpose="Wave 0 Hoffman GPU qualification (P3): CPU/GPU parity at 2e-10 on four 12x12 vortex "
                "fixtures (s, d+id', p+ip, t' band) and on the 68x68 A1, A4 and A6p seeds, plus 68x68 "
                "GPU timing. No pytest in the Hoffman GPU environment, so no 71-case suite."),
    "obs-timing": dict(
        release_id="v2_68_obs_timing_20261125_r1", folder="hoffman_obs_timing_wave0",
        kind="observe_timing", rows=["A1"], lanes=1, samples_per_lane=3, job_name="v2_obs_t0",
        resources=[1, 8, 16, "04:00:00", 1, 12600], return_limit_bytes=1024**3,
        purpose="Wave 0 observation timing: three 68x68 samples of the A1 seed on 8 CPUs "
                "(seconds per sample, peak memory). Timing only; the seed is not an endpoint."),
}


def checked(path, digest):
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Changed packaging tool: " + str(path))
    return path


def source_files():
    files = [HERE / "packaging/tdgl_init.py", REPO / "tdgl/version.py"]
    for package in ("bdg", "vortexlattice"):
        files.extend(sorted((REPO / "tdgl" / package).glob("*.py")))
    files.extend(sorted((HERE / "v2_68").glob("*.py")))
    return files


def shipped_name(path):
    if path == HERE / "packaging/tdgl_init.py":
        return "tdgl/__init__.py"
    return ("v2_68/" + path.name) if path.parent == HERE / "v2_68" else path.relative_to(REPO).as_posix()


def source_pin():
    h = hashlib.sha256()
    for path in source_files():
        h.update(shipped_name(path).encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def engine_check():
    h = hashlib.sha256()
    for path in sorted((REPO / "tdgl/bdg").glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    if h.hexdigest() != ENGINE:
        raise ValueError("Working-tree engine differs from fcf934...")


def build_hoffman(key, *, output=OUTPUT):
    return build_hoffman_spec(INSTANCES[key], output=output)


def build_hoffman_spec(spec, *, bindings=None, output=OUTPUT):
    """One Hoffman instance. Without ``bindings`` every row starts from its seed;
    with them, each row starts from a returned checkpoint bound by
    ``rows.bind_checkpoint`` (an unfinished stage continues exactly; an audited
    stationary endpoint enters observation)."""
    from v2_68 import rows as R

    engine_check()
    release = spec["release_id"]
    input_rows = spec["rows"]
    if spec["kind"] == "stability":
        # Spectrum rows (e.g. A4std_Teven_Ieven) share their endpoint's input.
        from v2_68 import stability as S

        input_rows = sorted({S.parse(name)[0] for name in spec["rows"]})
        if bindings is None or any(not b["audit"].get("passed") or b.get("warm_start") or b.get("switch_to_plain")
                                   for b in bindings.values()):
            raise ValueError("Stability rows need audited endpoints, bound unchanged")
        if "gpu" not in spec or spec.get("method") != "dense_gpu":
            raise ValueError("Hoffman stability instances run on the GPU (dense_gpu)")
    if bindings is not None and sorted(bindings) != sorted(input_rows):
        raise ValueError("Bindings must cover exactly the instance rows")
    destination = output / spec["folder"]
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    pack_path = checked(HELPERS / "hoffman_packaging.py", HELPER_SHA["build"])
    template = checked(HELPERS / "stage.template", HELPER_SHA["template"])
    loader = importlib.util.spec_from_file_location("hoffman_packaging", pack_path)
    pack = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(pack)
    output.mkdir(parents=True, exist_ok=True)
    pin_of_source = source_pin()
    with tempfile.TemporaryDirectory(dir=output, prefix=".v2-instance-") as temp:
        stage = Path(temp).resolve() / "bundle"
        root = stage / release
        root.mkdir(parents=True)
        if bindings is None:
            R.build_inputs(root, spec["rows"], repo=REPO)
        else:
            for row in input_rows:
                b = bindings[row]
                R.bind_checkpoint(root, row, Path(b["source_input"]), Path(b["checkpoint"]), audit=b["audit"],
                                  warm_start=bool(b.get("warm_start", False)),
                                  switch_to_plain=bool(b.get("switch_to_plain", False)))
        for src in source_files():
            dst = root / "source" / shipped_name(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        for name in ("worker.sh", "held_guard.py", "control_utils.py", "transport.py", "queue_guard.py"):
            shutil.copyfile(CONTROLS / name, root / name)
        (root / "worker.sh").chmod(0o755)
        specs = {release: dict(kind=spec["kind"], rows=spec["rows"], resources=spec["resources"],
                               return_limit_bytes=spec["return_limit_bytes"])}
        if "gpu" in spec:
            specs[release]["gpu"] = spec["gpu"]
        for name in ("cpu_constraint", "exclude_nodes", "core_count", "supersedes"):
            if name in spec:
                specs[release][name] = spec[name]
        launcher = (HERE / "hoffman/launch.py").read_text()
        marker = "SPECS = {}  # __SPECS__ (instance specification, written by prepare.py)"
        if launcher.count(marker) != 1:
            raise ValueError("Launcher template marker missing")
        (root / "launch.py").write_text(launcher.replace(marker, "SPECS = " + json.dumps(specs, sort_keys=True)))
        task_count, cpus, memory, walltime, concurrency, budget = spec["resources"]
        module = dict(gap="v2_68.gap", gpu_qualify="v2_68.gpu_qualify",
                      stability="v2_68.stability").get(spec["kind"], "v2_68.observe")
        protocol = dict(
            schema=SCHEMA, release_id=release, kind=spec["kind"], job_name=spec["job_name"],
            host="cluster_user@hoffman2.oarc.ucla.edu", old_host="cluster_user@hoffman2.idre.ucla.edu",
            account="pi_group", python=PYTHON, engine="pairing_extensions_fcf934",
            engine_identity=ENGINE, source_pin=pin_of_source, rows=spec["rows"],
            login_stage="frozen_bytes", minimum_scratch_bytes=4 * 1024**3,
            separate_user_release=True, automatic_retry=False, scientific_acceptance=False,
            return_limit_bytes=spec["return_limit_bytes"], purpose=spec["purpose"],
            resources=dict(task_count=task_count, cpus=cpus, memory_gib=memory, walltime=walltime,
                           concurrency=concurrency, reserved_cpus=task_count * cpus, budget_seconds=budget),
            preflight=dict(module=module, args=["preflight", "{root}", "--pin", "{pin}"]),
            worker=dict(module=module, args=["run", "{root}", "--task", "{task}", "--budget",
                                             "{budget}", "--pin", "{pin}"]))
        for name in ("ladder", "plain_confirmation", "method", "lanes", "samples_per_lane", "gpu", "samples",
                     "cpu_constraint", "exclude_nodes", "mixing", "max_iterations", "parity_reference",
                     "core_count", "supersedes"):
            if name in spec:
                protocol[name] = spec[name]
        if spec["kind"] in ("observe", "observe_timing"):
            if spec["lanes"] * len(spec["rows"]) != task_count:
                raise ValueError("Observation tasks must be rows x lanes")
            if "samples" in spec and (len(spec["samples"]) < spec["lanes"]
                                      or spec["samples"] != sorted(set(spec["samples"]))):
                raise ValueError("Explicit samples must be sorted, unique and fill every lane")
        if task_count * cpus > 256:
            raise ValueError("Instance alone exceeds the shared 256-core ceiling")
        pack.write(root / "protocol.json", protocol)
        inventory = {p.relative_to(root).as_posix(): pack.record(p) for p in sorted(root.rglob("*")) if p.is_file()}
        pack.write(root / "frozen.json", dict(schema=SCHEMA + ".frozen", files=inventory, release_id=release,
                                              immutable_directories=["source", "inputs"]))
        pin = pack.digest(root / "frozen.json")
        proof = pack.module(root / "launch.py").check(root, pin)
        archive = stage / (release + ".tar.gz")
        pack.tar_gz(root, archive, [*inventory, "frozen.json"])
        pack.verify_tar(archive, release, dict(inventory, **{"frozen.json": pack.record(root / "frozen.json")}))
        receipt = dict(release_id=release, pin=pin, source_pin=pin_of_source, engine=ENGINE,
                       archive_sha256=pack.digest(archive), archive_bytes=archive.stat().st_size,
                       files=len(inventory) + 1, rows=spec["rows"], kind=spec["kind"],
                       reserved_cpus=task_count * cpus, local_check=proof,
                       uploaded=False, submitted=False, released=False)
        pack.write(stage / "release.json", receipt)
        wrapper = stage / "user_stage.sh"
        wrapper.write_text(template.read_text().replace("__RELEASE__", release).replace("__PIN__", pin)
                           .replace("__LAUNCH__", inventory["launch.py"]["sha256"]))
        wrapper.chmod(0o755)
        stage.rename(destination)
    return receipt


DELTA_FILES = ("shared.py", "entry.py", "scheduler.py", "mac.py", "worker.sh", "stage.sh")
GATE_SOURCE = ("tdgl/test/__init__.py", "tdgl/test/test_bdg_gpu_backend.py",
               "tdgl/test/test_bdg_signed_couplings.py", "tdgl/test/test_bdg_channel_kernel.py",
               "tdgl/test/test_bdg_pairing_cutoff.py", "pyproject.toml")


def build_delta(name, endpoints, rows, *, output=OUTPUT, purpose="", check=True):
    """A Delta stability instance over audited endpoints.

    ``endpoints`` maps a v2 row to dict(source_input=<the input folder it was
    solved from>, checkpoint=<returned stationary checkpoint>, audit=<Mac audit
    record with passed=True>). ``rows`` lists spectrum rows such as
    ``A5p_Teven_Ieven``; the array index is the position in this list.
    """
    from v2_68 import rows as R
    from v2_68 import stability as S

    engine_check()
    destination = output / name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    for row_name in rows:
        if S.parse(row_name)[0] not in endpoints:
            raise ValueError("Spectrum row without an endpoint: " + row_name)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".v2-delta-") as temp:
        root = Path(temp).resolve() / name
        root.mkdir()
        for file in DELTA_FILES:
            shutil.copyfile(HERE / "delta" / file, root / file)
        for file in ("worker.sh", "stage.sh"):
            (root / file).chmod(0o755)
        for src in source_files():
            dst = root / "source" / shipped_name(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        for rel in GATE_SOURCE:
            (root / "source" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / rel, root / "source" / rel)
        for row, endpoint in endpoints.items():
            R.bind_checkpoint(root, row, endpoint["source_input"], endpoint["checkpoint"], audit=endpoint["audit"])
            S.load_endpoint(root, row)
        protocol = dict(name=name, kind="stability", engine=ENGINE, source_pin=source_pin(), concurrent=1,
                        rows=list(rows), endpoints=sorted(endpoints), purpose=purpose,
                        settings=dict(step=S.STEP, count=S.COUNT, ritz_tolerance=S.RITZ_TOLERANCE,
                                      margin=S.MARGIN, max_vectors=S.MAX_VECTORS),
                        scientific_acceptance=False)
        (root / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
        files = sorted(p for p in root.rglob("*") if p.is_file())
        if any(p.is_symlink() for p in files):
            raise ValueError("Linked release file")
        frozen = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        (root / "frozen.json").write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")
        pin = hashlib.sha256((root / "frozen.json").read_bytes()).hexdigest()
        (root / "release.pin").write_text(pin + "\n")
        if check:
            import subprocess

            subprocess.run([sys.executable, "-B", str(root / "entry.py"), "check", pin], check=True)
        root.rename(destination)
    return dict(name=name, pin=pin, rows=list(rows), endpoints=sorted(endpoints), files=len(frozen) + 1)


def build_delta_gap(name, rows, *, ladder, job_name, purpose, plain_confirmation=True, output=OUTPUT,
                    check=True, max_iterations=None, mixing=None, bindings=None):
    """A Delta gap-solve instance: each row relaxes from its seed along ``ladder`` with the
    dense GPU backend (``v2_68.gap.solve_row``), then plain-mixing confirmation on the last
    grid. One GH200 at a time; no in-instance resume (an unfinished row continues through a
    new instance bound to its checkpoint). The audit is ``v2_gates.py --delta``.

    ``bindings`` (row -> source_input, checkpoint, audit and optionally warm_start or
    switch_to_plain) starts each row from a returned checkpoint through
    ``rows.bind_checkpoint``, as in ``build_hoffman_spec``; it must cover exactly ``rows``."""
    from v2_68 import rows as R

    engine_check()
    destination = output / name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not rows or len(set(rows)) != len(rows) or any(r not in R.ROWS for r in rows):
        raise ValueError("Gap rows must be distinct known v2 rows")
    if bindings is not None and sorted(bindings) != sorted(rows):
        raise ValueError("Bindings must cover exactly the instance rows")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".v2-delta-") as temp:
        root = Path(temp).resolve() / name
        root.mkdir()
        for file in DELTA_FILES:
            shutil.copyfile(HERE / "delta" / file, root / file)
        for file in ("worker.sh", "stage.sh"):
            (root / file).chmod(0o755)
        for src in source_files():
            dst = root / "source" / shipped_name(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        for rel in GATE_SOURCE:
            (root / "source" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / rel, root / "source" / rel)
        if bindings is None:
            R.build_inputs(root, rows, repo=REPO)
        else:
            for row in rows:
                b = bindings[row]
                R.bind_checkpoint(root, row, Path(b["source_input"]), Path(b["checkpoint"]), audit=b["audit"],
                                  warm_start=bool(b.get("warm_start", False)),
                                  switch_to_plain=bool(b.get("switch_to_plain", False)))
        protocol = dict(name=name, release_id=name, kind="gap", engine=ENGINE, source_pin=source_pin(),
                        concurrent=1, rows=list(rows), ladder=[int(g) for g in ladder],
                        plain_confirmation=bool(plain_confirmation), method="dense_gpu", job_name=job_name,
                        purpose=purpose, scientific_acceptance=False)
        if max_iterations is not None:
            protocol["max_iterations"] = int(max_iterations)
        if mixing is not None:
            protocol["mixing"] = mixing
        (root / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
        files = sorted(p for p in root.rglob("*") if p.is_file())
        if any(p.is_symlink() for p in files):
            raise ValueError("Linked release file")
        frozen = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        (root / "frozen.json").write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")
        pin = hashlib.sha256((root / "frozen.json").read_bytes()).hexdigest()
        (root / "release.pin").write_text(pin + "\n")
        if check:
            import subprocess

            subprocess.run([sys.executable, "-B", str(root / "entry.py"), "check", pin], check=True)
        root.rename(destination)
    return dict(name=name, pin=pin, kind="gap", rows=list(rows), source_pin=protocol["source_pin"],
                files=len(frozen) + 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("source", "stability", "delta-gap", "hoffman", *INSTANCES))
    parser.add_argument("--spec", type=Path,
                        help="stability: JSON with name, rows, endpoints, purpose; "
                             "delta-gap: JSON with name, rows, ladder, job_name, purpose; "
                             "hoffman: JSON with an instance spec (as in INSTANCES) and bindings")
    args = parser.parse_args()
    if args.what == "hoffman":
        spec = json.loads(args.spec.read_text())
        print(json.dumps(build_hoffman_spec(spec["instance"], bindings=spec.get("bindings")),
                         indent=2, default=str))
    elif args.what == "stability":
        spec = json.loads(args.spec.read_text())
        print(json.dumps(build_delta(spec["name"], spec["endpoints"], spec["rows"],
                                     purpose=spec.get("purpose", "")), indent=2))
    elif args.what == "delta-gap":
        spec = json.loads(args.spec.read_text())
        print(json.dumps(build_delta_gap(spec["name"], spec["rows"], ladder=spec["ladder"],
                                         job_name=spec["job_name"], purpose=spec["purpose"],
                                         plain_confirmation=spec.get("plain_confirmation", True),
                                         max_iterations=spec.get("max_iterations"), mixing=spec.get("mixing"),
                                         bindings=spec.get("bindings")), indent=2))
    elif args.what == "source":
        engine_check()
        print(json.dumps(dict(source_pin=source_pin(), engine=ENGINE,
                              files=[shipped_name(p) for p in source_files()]), indent=2))
    else:
        print(json.dumps(build_hoffman(args.what), indent=2, default=str))
