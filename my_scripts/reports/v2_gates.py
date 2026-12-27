"""Mac audit of returned v2 gap solves: gates G1b, G2, G4 and G5 per row (local only).

Reads a validated Hoffman gap return (the compact ``.tar.gz`` fetched by the
instance's ``user_stage.sh fetch``) together with the instance that produced it,
and writes one audit record per row. The record is what ``rows.bind_checkpoint``
takes as ``audit``: ``passed`` is true only when every gate needed for the next
hand-off passed.

- G1b stationarity: the stage chain is unbroken (each stage starts from the
  previous stage's evaluated gap), the last Anderson stage and the plain-mixing
  confirmation are stationary under the frozen criteria, and the final gap keeps
  both reduction symmetries to 1e-9.
- G2 identity: bulk-region identity (``scan_identity_review``); for chiral rows
  the declared chirality, |<sin phi>| > 0.3 and <cos 2 phi> < -0.9 between the
  two components (d+id'); for p+ip (amendment of 7 December 2026) the declared
  sign of <sin phi>, |<sin phi>| > 0.3 and at most 10 % of sum |p|^2 in the
  opposite chirality, with <cos 2 phi> reported only; for A4 the s+id domain sign and |<sin phi>| > 0.3 between s
  and d. Induced components are reported.
- G4 mirror-odd measure (TRS rows only): the M_y T-odd fraction of the gap must
  be <= 1e-6, measured by the mirror through the core row: y -> -y for chains,
  y -> Ly/2 - y for the square arrangement (``square_core_row_mirror``).
  Recorded as ``not_checked`` when the link relation fails.
- G5 arrangement: two cores at the seeded sites and the half-cell translation
  residual <= 1e-6.

G3 (stability) is measured on Delta and recorded separately. Passing a gate
grants nothing for the others; ``scientific_acceptance`` stays false.

    python v2_gates.py <instance root> <return .tar.gz> <output folder>
    python v2_gates.py --delta <instance root> <snapshot folder> <output folder>

With ``--delta`` the second argument is a Delta gap snapshot already verified
against its inventory by the instance's ``stage.sh fetch``; each row's record is
its single attempt folder ``results/<row>/<array job>/``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for entry in (str(ROOT / "my_scripts/workflows/v2_68_20261125"), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from v2_68 import rows as R  # noqa: E402
from v2_68.common import (SYMMETRY_TOLERANCE, digest, gap_config, load_state, read_json, require,  # noqa: E402
                          write_json)

TRS_PARENTS = ("A1_s", "A2_aniso", "A3_d", "B1_s_c2", "B2_sd_c2")
CHIRAL_PARENTS = ("A5_did", "A6_pip")
MIRROR_ODD_BOUND = 1e-6
PIP_OPPOSITE_SHARE = 0.10  # p+ip G2, amendment adopted 7 December 2026
TRANSLATION_BOUND = 1e-6


def extract(archive, destination, *, reuse=False):
    """Extract the return; with ``reuse``, verify an earlier extraction byte for byte instead."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=reuse)
    members = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = Path(member.name)
            require(member.isfile() and not name.is_absolute() and ".." not in name.parts,
                    "Unsafe return member " + member.name)
            target = destination / name
            data = tar.extractfile(member).read()
            members.add(name)
            if reuse:
                require(target.is_file() and target.read_bytes() == data, "Earlier extraction differs: " + member.name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as out:
                out.write(data)
    if reuse:
        found = {p.relative_to(destination) for p in destination.rglob("*") if p.is_file()}
        require(found == members, "Earlier extraction has extra or missing files")
    return destination


def stage_chain(folder, problem, arrangement):
    """G1b from the row's stage records and checkpoints."""
    from tdgl.bdg.results import fingerprint

    report = read_json(folder / "row.json")
    stages = report["stages"]
    out = dict(status=report["status"], stages=[], passed=False)
    previous = None
    final = None
    for entry in stages:
        stage = read_json(folder / entry["name"] / "stage.json")
        path = folder / entry["name"] / "checkpoint.h5"
        record = dict(name=entry["name"], status=stage["status"], iteration=stage.get("iteration"))
        if path.is_file():
            require(digest(path) == stage["checkpoint_sha256"], "Checkpoint differs from its stage record")
            state = load_state(path, problem)
            expected = gap_config(problem, stage["grid"], plain=stage["kind"] == "plain",
                                  method=stage.get("method", "dense"),
                                  max_iterations=stage.get("max_iterations")).identity()
            record.update(settings_match=fingerprint(state.settings) == fingerprint(expected),
                          converged=bool(state.converged),
                          continues_previous=(previous is None or stage.get("restart_sha256") is not None
                                              or stage["initial_gap_hash"] == previous))
            previous = fingerprint(state.gap)
            final = (entry["name"], stage, state)
        out["stages"].append(record)
    if final is None:
        return out, None
    name, stage, state = final
    symmetry = [r["relative_residual"] for r in R.symmetry_records(problem, state.gap, arrangement, 1.0)]
    last = state.history[-1]
    out.update(final_stage=stage["kind"], final_grid=stage["grid"], final_stage_name=name, symmetry=symmetry,
               final_gap_residual=last["gap_residual"], final_threshold=last["gap_threshold"],
               grand_potential=last["grand_potential"])
    out["passed"] = bool(report["status"] == "plain_confirmed" and stage["kind"] == "plain"
                         and state.converged and all(s.get("settings_match", True) for s in out["stages"])
                         and all(s.get("continues_previous", True) for s in out["stages"])
                         and max(symmetry) <= SYMMETRY_TOLERANCE)
    return out, state


def pip_chirality_share(problem, gap, cores):
    """Shares of sum |p|^2 in the bulk window carried by p+ = (p_x - i p_y)/sqrt2 and p- = (p_x + i p_y)/sqrt2.

    p+ is the chirality with <sin phi> > 0, phi = arg(p_y conj(p_x)) as in ``pair_stats``.
    """
    from my_scripts.reports import scan_identity_review as sir

    ch = sir.project_channels(problem, gap)
    mask = sir.region_masks(problem, cores)[0]["bulk"]
    px, py = ch["p_x"][mask], ch["p_y"][mask]
    plus = float(np.sum(np.abs(px - 1j * py) ** 2) / 2)
    minus = float(np.sum(np.abs(px + 1j * py) ** 2) / 2)
    return dict(plus=plus / (plus + minus), minus=minus / (plus + minus))


def identity_gate(problem, gap, record):
    from my_scripts.reports import scan_identity_review as sir

    cores = [tuple(c) for c in record["cores"]]
    analysis = sir.analyze_gap(problem, gap, cores, record["arrangement"])
    amplitudes = {c: v["bulk"]["rms"] for c, v in analysis["amplitudes"].items()}
    out = dict(bulk_identity=analysis["bulk_identity"], core_identity=analysis["core_identity"],
               bulk_rms=amplitudes)
    if record["parent"] in CHIRAL_PARENTS:
        from my_scripts.reports.chiral_field_reversal_classify import chirality

        chi = chirality(problem, gap, cores)
        bulk = chi["bulk"]
        declared = record["bulk_chirality"]
        out.update(chirality=chi["chirality"], declared_chirality=declared, sin=bulk["sin"], cos2=bulk["cos2"],
                   minor_over_major=bulk["minor_over_major_median"])
        if record["parent"] == "A6_pip":
            # Amendment adopted 7 December 2026 (policy.md): chirality share replaces the cos 2phi bound.
            share = pip_chirality_share(problem, gap, cores)
            out.update(opposite_chirality_share=share, test="chirality share (amendment 7 Dec 2026)")
            out["passed"] = bool(np.sign(bulk["sin"]) == declared and abs(bulk["sin"]) > 0.3
                                 and share[{1: "minus", -1: "plus"}[declared]] <= PIP_OPPOSITE_SHARE)
        else:
            out["passed"] = bool(chi["chirality"] == declared and abs(bulk["sin"]) > 0.3 and bulk["cos2"] < -0.9)
    elif record.get("seed_branch"):
        # A competitor seed of another row's Hamiltonian: report whether it kept its own branch.
        branch = record["seed_branch"]["branch"]
        label = analysis["bulk_identity"]
        out["expected"] = dict(d="d_x2-y2", s="s").get(branch, branch)
        out["passed"] = bool(label.startswith("d_x2-y2") if branch == "d"
                             else (label == "s" or label.startswith("s with minor")) if branch == "s" else False)
    elif record["parent"] in ("A4_sid_tprime", "A4_sid"):
        pair = analysis["pairs"].get("d_x2y2_vs_s_ext", {}).get("bulk")
        seed = record["seed_channels"]
        declared = int(np.sign((np.conj(complex(*seed["s1"])) * complex(*seed["d1"])).imag))
        sign = int(np.sign(pair["sin"])) if pair else 0
        out.update(declared_domain=declared, domain=sign, sin=pair and pair["sin"])
        out["passed"] = bool(pair and sign == declared and abs(pair["sin"]) > 0.3)
    else:
        label = analysis["bulk_identity"]
        accepted = dict(
            A1_s=lambda x: x == "s" or x.startswith("s with minor"),
            A2_aniso=lambda x: x == "s" or x.startswith("s with minor"),
            B1_s_c2=lambda x: x == "s" or x.startswith("s with minor"),
            A3_d=lambda x: x.startswith("d_x2-y2"),
            B2_sd_c2=lambda x: x in ("real s+d", "real s-d"),
        ).get(record["parent"])
        out["expected"] = dict(A3_d="d_x2-y2", B2_sd_c2="real s+d or real s-d").get(record["parent"], "s")
        out["passed"] = bool(accepted and accepted(label))
    return out


def square_core_row_mirror(problem, gap):
    """M_y T about the core rows of the square arrangement: y -> Ly/2 - y, then conjugation.

    The cores sit at rows Ly/4 and 3Ly/4, which y -> -y does not fix. This mirror is
    built from two verified pieces, so no gauge factor is derived by hand:
    ``scan_identity_review``'s M_y T about y = 0 (link relation checked on every bond)
    followed by the half-cell magnetic translation (0, 1/2) of ``tdgl.vortexlattice``
    (verified against the assembled Hamiltonian). Both cores must be fixed points.
    """
    from my_scripts.reports import scan_identity_review as sir
    from tdgl.vortexlattice import magnetic_translation

    n = int(problem.geometry.shape[1])
    gap, moved, mismatch = sir.mirror_y_time_reversal_image(problem, gap)
    if mismatch > 1e-12:
        return dict(unavailable=f"link relation fails ({mismatch:.2e}); gauge not mirror covariant")
    translation = magnetic_translation(problem, (0, 1))
    xy = sir.site_xy(problem)
    lookup = {tuple(p): i for i, p in enumerate(xy)}
    image = np.array([lookup[(int(p[0]), int(-p[1] % n))] for p in xy])
    composite = translation.site_map[image]
    for x, y in R.cores("square", n):
        site = lookup[(x, y)]
        require(composite[site] == site, "The core-row mirror does not fix a core")
    result = sir.mirror_residual(problem, gap, translation.transform_gap(moved), mismatch)
    result["mirror"] = "y -> Ly/2 - y (core rows Ly/4, 3Ly/4): M_y T about y = 0, then translation (0, 1/2)"
    return result


def mirror_gate(problem, gap, record):
    from my_scripts.reports import scan_identity_review as sir

    if record["parent"] not in TRS_PARENTS:
        return dict(status="not_applicable", passed=True)
    if record["arrangement"] == "chain":
        result = sir.mirror_y_time_reversal(problem, gap)
    elif record["arrangement"] == "square":
        result = square_core_row_mirror(problem, gap)
    else:
        return dict(status="not_checked", reason="no core-row mirror for arrangement "
                    + str(record["arrangement"]), passed=False)
    if "unavailable" in result:
        return dict(status="not_checked", reason=result["unavailable"], passed=False)
    return dict(status="checked", relative_residual=result["relative_residual"],
                passed=bool(result["relative_residual"] <= MIRROR_ODD_BOUND), **{
                    k: result[k] for k in ("odd_part_max", "link_relation_error", "global_phase")
                    if k in result}, **({"mirror": result["mirror"]} if "mirror" in result else {}))


def arrangement_gate(problem, gap, record):
    from tdgl.vortexlattice.geometry import classify_vortex_lattice

    lattice = classify_vortex_lattice(problem, gap)
    found = sorted(tuple(c["cell"]) for c in lattice["cores"])
    translation = R.generators(problem, record["arrangement"])[0].symmetry_residual(gap)["relative_residual"]
    return dict(arrangement=lattice["arrangement"], cores=found, translation_residual=translation,
                passed=bool(found == sorted(tuple(c) for c in record["cores"]) and translation <= TRANSLATION_BOUND))


def row_folder(returned, row, delta):
    folder = Path(returned) / "results" / row
    if not delta:
        return folder
    attempts = sorted(p for p in folder.glob("*") if p.is_dir()) if folder.is_dir() else []
    require(len(attempts) <= 1, "Delta gap rows have one attempt: " + row)
    return attempts[0] if attempts else folder


def audit(instance, returned, *, delta=False):
    protocol = read_json(Path(instance) / "protocol.json")
    require(protocol["kind"] == "gap", "Not a gap instance")
    out = {}
    for row in protocol["rows"]:
        problem, _, record = R.load_input(instance, row)
        folder = row_folder(returned, row, delta)
        if not (folder / "row.json").is_file():
            # A task that never started (for example cancelled while pending) returns no row record.
            out[row] = dict(row=row, G1b=dict(status="not_run", stages=[], passed=False), ready_for_stability=False,
                            ready_for_observation_except_G3=False, passed=False, scientific_acceptance=False)
            continue
        g1, state = stage_chain(folder, problem, record["arrangement"])
        entry = dict(row=row, G1b=g1)
        if state is not None:
            gap = np.asarray(state.gap)
            entry.update(G2=identity_gate(problem, gap, record), G4=mirror_gate(problem, gap, record),
                         G5=arrangement_gate(problem, gap, record))
            final = g1["final_stage_name"]
            entry["checkpoint"] = str((folder / final / "checkpoint.h5").relative_to(returned))
            entry["checkpoint_sha256"] = digest(folder / final / "checkpoint.h5")
        gates = [entry.get(g, {}).get("passed", False) for g in ("G1b", "G2", "G5")]
        entry["ready_for_stability"] = all(gates)
        entry["ready_for_observation_except_G3"] = all(gates) and entry.get("G4", {}).get("passed", False)
        entry["passed"] = entry["ready_for_stability"]
        entry["scientific_acceptance"] = False
        out[row] = entry
    return dict(instance=protocol["release_id"], source_pin=protocol["source_pin"], rows=out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instance", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse-extraction", action="store_true",
                        help="verify and reuse output/returned from an earlier interrupted audit")
    parser.add_argument("--delta", action="store_true",
                        help="archive is a verified Delta snapshot folder (stage.sh fetch), not a .tar.gz")
    args = parser.parse_args(argv)
    if args.delta:
        require(args.archive.is_dir() and (args.archive / "inventory.json").is_file(), "Not a Delta snapshot")
        result = audit(args.instance, args.archive, delta=True)
        result["snapshot"] = args.archive.name
        result["inventory_sha256"] = digest(args.archive / "inventory.json")
    else:
        returned = extract(args.archive, args.output / "returned", reuse=args.reuse_extraction)
        result = audit(args.instance, returned)
        result["archive_sha256"] = digest(args.archive)
    write_json(args.output / "gates.json", result, exclusive=True)
    for row, entry in result["rows"].items():
        print(row, {g: entry.get(g, {}).get("passed") for g in ("G1b", "G2", "G4", "G5")},
              "stability-ready" if entry["ready_for_stability"] else "not ready")


if __name__ == "__main__":
    main()
