"""The v2 rows: magnetic problems, square (or chain) vortex seeds and symmetry operations.

Every row is one matched zero-field bulk parent (qualified in wave 0, G1a) put on
a periodic cells x cells torus with flux +1 h/e (two pair vortices). The seed is
the uniform bulk gap given the vortex phase texture of the declared arrangement
(``periodic_vortex_state`` with ``arrangement_coefficients``). Chiral rows come
in both chiralities: the parent's bulk gap and its complex conjugate, each with
the +B winding. The field is +B for every row.

``build_inputs`` runs on the Mac (it needs the wave-0 records in the repository)
and writes ``problem.h5``, ``seed.npy`` and ``provenance.json`` per row.
``load_input`` runs anywhere and re-verifies every byte and identity.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from .common import (ENGINE, SYMMETRY_TOLERANCE, TEMPERATURE, digest, read_json, require,
                     write_json)

# row id -> wave-0 parent key, chirality (+1 parent, -1 conjugate, None for
# non-chiral rows), arrangement and cell size. Labels follow the adopted plan.
ROWS = {
    "A1": dict(parent="A1_s", chirality=None, arrangement="square", cells=68, label="s"),
    "A2": dict(parent="A2_aniso", chirality=None, arrangement="square", cells=68,
               label="anisotropic s (on-site 1.821, diagonal 0.784)"),
    "A3": dict(parent="A3_d", chirality=None, arrangement="square", cells=68, label="d"),
    "A4": dict(parent="A4_sid_tprime", chirality=None, arrangement="square", cells=68,
               label="s+id on the t'=-0.7, mu=-1.70 band (field-reversal case only)"),
    "A5p": dict(parent="A5_did", chirality=1, arrangement="square", cells=68,
                label="d+id', parent chirality"),
    "A5m": dict(parent="A5_did", chirality=-1, arrangement="square", cells=68,
                label="d+id', conjugate chirality"),
    "A6p": dict(parent="A6_pip", chirality=1, arrangement="square", cells=68,
                label="p+ip, parent chirality"),
    "A6m": dict(parent="A6_pip", chirality=-1, arrangement="square", cells=68,
                label="p+ip, conjugate chirality"),
    "B1": dict(parent="B1_s_c2", chirality=None, arrangement="square", cells=68, label="C2 s"),
    "B2": dict(parent="B2_sd_c2", chirality=None, arrangement="square", cells=68,
               label="C2 s+d (nodal)"),
    "S1_A1": dict(parent="A1_s", chirality=None, arrangement="chain", cells=68,
                  label="s, chain arrangement (supporting S1)"),
    "S1_A3": dict(parent="A3_d", chirality=None, arrangement="chain", cells=68,
                  label="d, chain arrangement (supporting S1)"),
    "S2_A1": dict(parent="A1_s", chirality=None, arrangement="square", cells=56,
                  label="s at 56x56 (supporting S2)"),
    "S2_A5p": dict(parent="A5_did", chirality=1, arrangement="square", cells=56,
                   label="d+id' at 56x56, parent chirality (supporting S2)"),
    "S2_A5m": dict(parent="A5_did", chirality=-1, arrangement="square", cells=56,
                   label="d+id' at 56x56, conjugate chirality (supporting S2)"),
    # S3 cell-size scan (19 Dec): the parent d+id' chirality (chi=+1) in larger cells.
    "S3_A5p_80": dict(parent="A5_did", chirality=1, arrangement="square", cells=80,
                      label="d+id' at 80x80, parent chirality (S3 release scan)"),
    "S3_A5p_96": dict(parent="A5_did", chirality=1, arrangement="square", cells=96,
                      label="d+id' at 96x96, parent chirality (S3 release scan)"),
    # Standard-band s+id identity test at 68x68 (2 Dec): the rms-matched standard-band s+id
    # Hamiltonian (on-site 0.925, NN 1.902) with its s+id parent and its d and s competitor seeds.
    "A4std": dict(parent="A4_sid", chirality=None, arrangement="square", cells=68,
                  label="s+id on the standard band (identity test at 68x68)"),
    "A4std_d": dict(parent="A4_sid", chirality=None, arrangement="square", cells=68, seed_branch="d",
                    label="d seed in the standard-band s+id Hamiltonian (competitor)"),
    "A4std_s": dict(parent="A4_sid", chirality=None, arrangement="square", cells=68, seed_branch="s",
                    label="s seed in the standard-band s+id Hamiltonian (competitor)"),
}
SID_STANDARD = ("A4std", "A4std_d", "A4std_s")
# G1a records: the wave-0 qualification, plus later single-parent qualifications.
G1A_RECORDS = ("output/production_plan_v2_20261119/wave0/g1a_qualification.json",
               "output/production_plan_v2_20261119/wave0/g1a_qualification_A4_sid_standard.json")
# Competitor branches solved in the same bulk Hamiltonian (v2_sid_branches.py, 150 plain
# pre-iterations then Newton), used as uniform seeds for the competitor rows.
BRANCHES = {"A4_sid": "output/production_plan_v2_20261119/bulk/sid_branches_lam1.02818.json"}
WAVE1 = ("A5p", "A5m", "A6p", "A6m")
WAVE2 = ("A1", "A2", "A3", "A4", "B1", "B2")
SUPPORTING = ("S1_A1", "S1_A3", "S2_A1", "S2_A5p", "S2_A5m")
RELEASE_SCAN = ("S3_A5p_80", "S3_A5p_96")
# Chiral pairs: the two components whose relative phase defines chirality.
CHIRAL_COMPONENTS = {"A5_did": ("d1", "d2"), "A6_pip": ("px", "py")}


def cores(arrangement, cells):
    q = cells // 4
    if arrangement == "square":
        return [(q, q), (3 * q, 3 * q)]
    require(arrangement == "chain", "Unknown arrangement " + str(arrangement))
    return [(q, 2 * q), (3 * q, 2 * q)]


def generators(problem, arrangement):
    """Half-cell translation and inversion about a core: the only reductions used."""
    from tdgl.vortexlattice import magnetic_inversion, magnetic_translation

    if arrangement == "square":
        return [magnetic_translation(problem, (1, 1)), magnetic_inversion(problem, (1, 1))]
    require(arrangement == "chain", "Unknown arrangement " + str(arrangement))
    return [magnetic_translation(problem, (1, 0)), magnetic_inversion(problem, (1, 2))]


def symmetry_records(problem, gap, arrangement, tolerance=SYMMETRY_TOLERANCE):
    """Problem invariance and gap symmetry under both generators (raises if broken)."""
    from tdgl.vortexlattice.quadrature import require_symmetric

    return require_symmetric(generators(problem, arrangement), gap, tolerance)


def cell_problem(parent, cells, row):
    from tdgl.bdg import BdGProblem, MagneticField, PairingInteraction, square_lattice

    require(isinstance(cells, int) and cells % 4 == 0 and cells >= 8,
            "cells must be a multiple of 4 (cores on sites)")
    geometry = square_lattice(cells, cells, boundary="periodic")
    i = parent.interaction
    require(i.basis_override is None and i.constraint is None and parent.target_density is None
            and parent.pairing_cutoff is None, "v2 rows use plain shell couplings only")
    return BdGProblem(
        geometry, parent.model,
        PairingInteraction(geometry, onsite=i.onsite, nearest=i.nearest, diagonal=i.diagonal,
                           pairing_sector=i.pairing_sector),
        temperature=parent.temperature, magnetic=MagneticField(1),
        metadata=dict(plan="production_plan_v2_20261119", row=row))


def chirality_of(parent_key, channels):
    pair = CHIRAL_COMPONENTS.get(parent_key)
    if pair is None:
        return None
    a, b = (complex(channels[k]) for k in pair)
    value = (np.conj(a) * b).imag
    require(abs(value) > 1e-6 * abs(a) * abs(b), "Parent is not chiral")
    return int(np.sign(value))


def branch_channels(repo, parent_key, branch):
    """Uniform channels of a competitor branch of the parent's bulk Hamiltonian, and their source."""
    path = Path(repo) / BRANCHES[parent_key]
    record = read_json(path)
    matched = record["matched"]
    require(len(matched) == 1, "Expected one matched coupling in the branch record")
    seed = matched[0]["seeds"][branch]
    require(seed["branch"] == branch and seed["residual"] <= 1e-12, f"Branch record is not a {branch} solution")
    channels = {k: complex(*v) for k, v in seed["channels"].items()}
    return channels, dict(record=BRANCHES[parent_key], sha256=digest(path), lam=matched[0]["lam"],
                          grand_potential=seed["grand_potential"], branch=branch)


def build_seed(problem, parent_problem, parent_gap, row, *, repo=None):
    from tdgl.bdg import PairingState, periodic_vortex_state
    from tdgl.vortexlattice.geometry import arrangement_coefficients
    from my_scripts.reports import bulk_gap_matching as bg

    spec = ROWS[row]
    if spec.get("seed_branch"):
        channels, _ = branch_channels(repo, spec["parent"], spec["seed_branch"])
    else:
        channels = bg.channels_of(parent_problem, parent_gap)
    if spec["chirality"] == -1:
        channels = {k: np.conj(v) for k, v in channels.items()}
    uniform = bg.gap_from_channels(problem, channels)
    gap = periodic_vortex_state(problem, seed=PairingState(uniform),
                                coefficients=arrangement_coefficients(problem, spec["arrangement"])).gap
    return np.asarray(gap, complex), channels


def build_inputs(root, rows, *, repo):
    """Write each row's problem, seed and provenance below ``root/inputs`` (Mac only)."""
    import sys

    from tdgl.bdg.results import fingerprint

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from my_scripts.reports import v2_wave0_bulk as w

    passed, source = {}, {}
    for relative in G1A_RECORDS:
        if not (Path(repo) / relative).is_file():
            continue
        for r in read_json(Path(repo) / relative)["rows"]:
            require(r["parent"] not in passed, "Parent qualified twice: " + r["parent"])
            passed[r["parent"]], source[r["parent"]] = r, relative
    records = {}
    for row in rows:
        spec = ROWS[row]
        require(passed.get(spec["parent"], {}).get("passed") is True,
                "Parent did not pass G1a: " + spec["parent"])
        parent_problem, parent_gap, label = w.parent(spec["parent"])
        problem = cell_problem(parent_problem, spec["cells"], row)
        gap, channels = build_seed(problem, parent_problem, parent_gap, row, repo=repo)
        extra = dict(
            parent_label=label, chirality_request=spec["chirality"],
            bulk_chirality=chirality_of(spec["parent"], channels),
            seed_channels={k: [complex(v).real, complex(v).imag] for k, v in channels.items()},
            parent_gap_hash=fingerprint(np.asarray(parent_gap)),
            parent_problem_hash=fingerprint(parent_problem),
            parent_g1a=dict(passed=True, record=source[spec["parent"]]))
        if spec.get("seed_branch"):
            extra["seed_branch"] = branch_channels(repo, spec["parent"], spec["seed_branch"])[1]
        record = write_seed_input(root, row, problem, gap, extra)
        load_input(root, row)
        records[row] = record
    return records


def write_seed_input(root, row, problem, gap, extra):
    """Write one row's problem, seed and provenance; checks symmetry and core placement."""
    from tdgl.bdg.results import fingerprint
    from tdgl.vortexlattice.geometry import classify_vortex_lattice

    spec = ROWS[row]
    folder = Path(root) / "inputs" / row
    folder.mkdir(parents=True, exist_ok=False)
    problem.save(folder / "problem.h5")
    buffer = io.BytesIO()
    np.save(buffer, gap, allow_pickle=False)
    (folder / "seed.npy").write_bytes(buffer.getvalue())
    symmetry = symmetry_records(problem, gap, spec["arrangement"])
    lattice = classify_vortex_lattice(problem, gap)
    found = sorted(tuple(c["cell"]) for c in lattice["cores"])
    require(found == sorted(cores(spec["arrangement"], spec["cells"])),
            f"{row}: seeded cores {found} differ from the declared arrangement")
    record = dict(
        row=row, label=spec["label"], parent=spec["parent"],
        arrangement=spec["arrangement"], cells=spec["cells"], flux_h_over_e=1, field="+B",
        cores=cores(spec["arrangement"], spec["cells"]),
        couplings=dict(onsite=problem.interaction.onsite, nearest=problem.interaction.nearest,
                       diagonal=problem.interaction.diagonal,
                       sector=problem.interaction.pairing_sector),
        temperature=problem.temperature, problem_hash=fingerprint(problem),
        problem_sha256=digest(folder / "problem.h5"), seed_gap_hash=fingerprint(gap),
        seed_sha256=digest(folder / "seed.npy"), engine=ENGINE,
        symmetry=[dict(operation=r["operation"], relative_residual=r["relative_residual"])
                  for r in symmetry],
        start=dict(kind="seed"), scientific_acceptance=False, **extra)
    write_json(folder / "provenance.json", record, exclusive=True)
    return record


def load_input(root, row):
    """(problem, start gap or checkpoint path, provenance), all identities re-verified."""
    from tdgl.bdg import BdGProblem
    from tdgl.bdg.results import fingerprint

    require(row in ROWS, "Unknown v2 row " + str(row))
    folder = Path(root) / "inputs" / row
    record = read_json(folder / "provenance.json")
    spec = ROWS[row]
    require(record["row"] == row and record["engine"] == ENGINE
            and record["arrangement"] == spec["arrangement"] and record["cells"] == spec["cells"]
            and record["parent"] == spec["parent"], "Row provenance differs")
    require(digest(folder / "problem.h5") == record["problem_sha256"], "Changed problem file")
    problem = BdGProblem.load(folder / "problem.h5")
    require(fingerprint(problem) == record["problem_hash"]
            and problem.geometry.shape == (spec["cells"], spec["cells"])
            and problem.magnetic.flux == 1 and problem.temperature == TEMPERATURE,
            "Magnetic problem differs")
    start = record["start"]
    if start["kind"] == "seed":
        require(digest(folder / "seed.npy") == record["seed_sha256"], "Changed seed file")
        gap = np.load(folder / "seed.npy", allow_pickle=False)
        require(gap.dtype == np.complex128 and fingerprint(gap) == record["seed_gap_hash"],
                "Seed gap differs")
        problem.interaction.validate_gap(gap)
        return problem, dict(kind="seed", gap=gap), record
    require(start["kind"] == "checkpoint", "Unknown start kind")
    path = folder / "checkpoint.h5"
    require(digest(path) == start["checkpoint_sha256"], "Changed input checkpoint")
    return problem, dict(start, path=path), record


def bind_checkpoint(root, row, source_input, checkpoint, *, audit, warm_start=False, switch_to_plain=False):
    """Bind a returned checkpoint as ``row``'s input below ``root/inputs`` (Mac only).

    ``source_input`` is the input folder the checkpoint was produced from (its
    problem file is reused byte for byte). ``audit`` is the Mac audit record of
    this checkpoint (its path and SHA-256 and the gates it passed); only an
    audited stationary checkpoint may enter stability or observation.
    ``switch_to_plain`` continues an unfinished Anderson stage by plain mixing
    on the same grid from its last evaluated gap.
    """
    import shutil

    from tdgl.bdg import BdGState
    from tdgl.bdg.results import fingerprint

    source = read_json(Path(source_input) / "provenance.json")
    require(source["row"] == row, "Checkpoint belongs to another row")
    folder = Path(root) / "inputs" / row
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(source_input) / "problem.h5", folder / "problem.h5")
    shutil.copyfile(checkpoint, folder / "checkpoint.h5")
    require(digest(folder / "problem.h5") == source["problem_sha256"], "Changed problem file")
    from tdgl.bdg import BdGProblem

    problem = BdGProblem.load(folder / "problem.h5")
    from .common import load_state

    state = load_state(folder / "checkpoint.h5", problem)
    settings = state.settings
    plain = settings["mixing_method"] == "linear"
    require(not (warm_start and switch_to_plain), "Choose one of warm start and plain switch")
    require(not switch_to_plain or (not plain and not state.converged),
            "Only an unfinished Anderson checkpoint switches to plain mixing")
    grid = int(round(np.sqrt(len(settings["twists"]))))
    start = dict(kind="checkpoint", stage_kind="plain" if plain else "anderson", grid=grid,
                 method=settings["correlation_method"], warm_start=bool(warm_start),
                 switch_to_plain=bool(switch_to_plain),
                 iteration=state.iteration, converged=bool(state.converged),
                 checkpoint_sha256=digest(folder / "checkpoint.h5"), gap_hash=fingerprint(state.gap),
                 audited=bool(audit.get("passed")) and bool(state.converged),
                 audit=audit)
    record = dict(source, start=start, bound_from=dict(
        input_provenance_sha256=digest(Path(source_input) / "provenance.json"),
        checkpoint_sha256=digest(checkpoint)))
    write_json(folder / "provenance.json", record, exclusive=True)
    load_input(root, row)
    return record
