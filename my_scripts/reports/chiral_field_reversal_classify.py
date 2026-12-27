"""Chirality retention of saved d+id' and p+ip vortex runs, and field-reversal pair classes.

Read-only. No gap equation, solve or eigensolve. tdgl/bdg is not modified.
States are loaded with ``tdgl.vortexlattice.io.load_state_for_diagnostics``
(the sid_field_reversal_tilt adapter approach). Channel projection and the
doubled-angle statistics come from ``scan_identity_review`` (validated there):

  d+id':  d1 = d_x2-y2 from NN bonds, d2 = d_xy from NNN ("diagonal") bonds,
          d_xy = (Q++ + Q-- - Q+- - Q-+)/4 after link transport Q_ab = Delta_ab link_ab.
  p+ip:   p_x = (Q+x - Q-x)/2, p_y = (Q+y - Q-y)/2 (triplet bonds antisymmetric).

Chirality chi = sign of the bulk weighted <sin phi>, phi = arg(minor_or_second conj(first)),
first = d_x2y2 or p_x, accepted only when the doubled-angle mean <cos 2 phi> <= -0.7
(a quadrature relation). chi = +1 means d_xy = +i d1 (d+id') or p_y = +i p_x (p+ip,
the engine's ``uniform_state(pairing="p+ip")`` convention).

Pair classes for runs meant to compare field directions at fixed seed chirality:
  (a) chirality followed the field: the -B state is the time-reversed +B state
      (gauge-invariant maps agree to TR_MATCH) -> spectra identical by symmetry;
  (b) minor component suppressed: bulk minor/major below SUPPRESSED, or no
      quadrature relation -> not chiral;
  (c) both chiralities survived but differ by less than the tolerance
      (needs spectra; gap-level stand-in: map difference below DISTINCT);
  (d) both survived and are distinct states: a field-reversal signal is
      allowed (spectra not yet measured).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from my_scripts.reports import scan_identity_review as sir  # noqa: E402
from tdgl.vortexlattice.io import _payload, load_state_for_diagnostics  # noqa: E402

VERSION = "1.0.0"
QUADRATURE_COS2 = -0.70
SUPPRESSED = 0.05     # bulk median minor/major below this: minor component suppressed
TR_MATCH = 1e-4       # gauge-invariant map difference (relative): same state up to T
DISTINCT = 1e-2       # above this the two states are clearly different
CHAIN = [(12, 24), (36, 24)]
SQUARE = [(12, 12), (36, 36)]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def family_of(problem):
    if problem.pairing_sector == "triplet_dz":
        return "p", ("p_x", "p_y")
    return "d", ("d_x2y2", "d_xy")


def shell_inventory(problem):
    shells = {}
    for b in problem.interaction.bonds:
        d = tuple(int(c) for c in np.rint(b.displacement))
        shells.setdefault(b.shell, set()).add(d)
    return {k: sorted(v) for k, v in shells.items()}


def chirality(problem, gap, cores, arrangement=None):
    """Chirality, minor/major ratios and quadrature quality, bulk and core."""
    fam, (first, second) = family_of(problem)
    ch = sir.project_channels(problem, gap)
    if first not in ch or second not in ch:
        return dict(family=fam, error=f"channels {first},{second} not stored", shells=shell_inventory(problem))
    masks, scale = sir.region_masks(problem, cores)
    out = dict(family=fam, channels=[first, second])
    for region, mask in masks.items():
        a, b = np.abs(ch[first][mask]), np.abs(ch[second][mask])
        major, minor = (first, second) if np.median(a) >= np.median(b) else (second, first)
        stats = sir.pair_stats(ch[first], ch[second], mask)
        ratio = float(np.median(np.minimum(a, b)) / max(np.median(np.maximum(a, b)), 1e-300))
        median_ratio = float(min(np.median(a), np.median(b)) / max(np.median(a), np.median(b), 1e-300))
        quadrature = stats is not None and stats["cos2"] <= QUADRATURE_COS2
        chi = int(np.sign(stats["sin"])) if quadrature and abs(stats["sin"]) > 0.3 else 0
        out[region] = dict(
            major=major, minor=minor, minor_over_major_median=median_ratio,
            sitewise_minor_over_major_median=ratio,
            sin=stats and stats["sin"], cos2=stats and stats["cos2"],
            doubled_axis_deg=stats and stats["doubled_axis_deg"],
            doubled_coherence=stats and stats["doubled_coherence"],
            normalized_chirality=stats and stats["normalized_chirality"],
            quadrature=bool(quadrature), chirality=chi,
            rms={first: float(np.sqrt(np.mean(np.abs(ch[first][mask]) ** 2))),
                 second: float(np.sqrt(np.mean(np.abs(ch[second][mask]) ** 2)))},
        )
    bulk = out["bulk"]
    if bulk["minor_over_major_median"] < SUPPRESSED:
        state = "minor_suppressed"
    elif not bulk["quadrature"] or bulk["chirality"] == 0:
        state = "not_chiral_or_mixed"
    else:
        state = "chiral"
    out["state"] = state
    out["chirality"] = bulk["chirality"] if state == "chiral" else 0
    if arrangement is not None and cores is not None:
        sym = sir.symmetry_checks(problem, gap, arrangement)
        out["symmetry_bound_ratio"] = {k: v.get("bound_ratio") for k, v in sym.items()}
    return out


def history_summary(path):
    st = _payload(path, "tdgl.bdg.state")["state"]
    h = st.get("history") or []
    res = [x.get("gap_residual") for x in h]
    acc = [bool(x.get("accelerated_step")) for x in h]
    s = st.get("settings", {})
    return dict(
        iteration=st.get("iteration"), status=st.get("status"),
        twists=len(s.get("twists") or []), mixing_method=s.get("mixing_method"),
        mixing=s.get("mixing"), anderson_depth=s.get("anderson_depth"),
        iterations_recorded=len(h), anderson_steps=int(sum(acc)),
        anderson_active_iterations=[int(x["iteration"]) for x in h if x.get("accelerated_step")],
        first_residual=res[0] if res else None, last_residual=res[-1] if res else None,
        residuals=res, grand_potential_last=(h[-1].get("grand_potential") if h else None),
        mixer_iterates=int(len(st.get("mixer", {}).get("gaps") or [])),
    )


def mixer_iterates(path, problem, cores):
    """Chirality of the Anderson history iterates kept in the checkpoint (last few inputs)."""
    st = _payload(path, "tdgl.bdg.state")["state"]
    gaps = st.get("mixer", {}).get("gaps")
    if gaps is None or len(gaps) == 0:
        return []
    out = []
    n = problem.interaction.n_bonds
    for g in np.asarray(gaps):
        g = np.asarray(g)
        if np.iscomplexobj(g) and g.size == n:
            gap = g
        elif g.size == 2 * n:
            gap = g[:n] + 1j * g[n:]
        else:
            out.append(dict(error=f"unrecognized mixer vector size {g.size}"))
            continue
        c = chirality(problem, gap, cores)
        out.append(dict(chirality=c["chirality"], state=c["state"], bulk_sin=c["bulk"]["sin"],
                        minor_over_major=c["bulk"]["minor_over_major_median"]))
    return out


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

SCAN = "output/scan_identity_review_20261118"
FAMILY_MANIFEST = "output/hoffman_vortex_family_starts_20261024/manifest.json"
REFINE4 = "output/hoffman_vortex_refine4_20261025_returns/hoffman_vortex_refine4_20261025_full_20261026T180758377125Z.tar.gz"
GPU_REFINE4 = "output/hoffman_gpu_refine4_20261026_returns/hoffman_gpu_refine4_20261026_full_20261027T170000190393Z.tar.gz"
GPU_DD8 = "output/hoffman_gpu_dd8_20261029_returns/hoffman_gpu_dd8_20261029_full_20261030T061440602060Z.tar.gz"
SQUARE_RETURN = "output/hoffman_square_starts_20261116/square/returned/compact-1794972215884114726.tar.gz"
CHIRAL_ROWS = (
    "dd_n170_q160_standard__dd_complex", "dd_n170_q160_standard__dd_conjugate",
    "dd_n170_q160_c2__dd_complex", "dd_n170_q160_c2__dd_conjugate",
    "triplet_g150_standard__perturbed", "triplet_g150_standard__perturbed_conjugate",
    "triplet_g150_c2__pp_complex", "triplet_g150_c2__pp_conjugate",
)


def seed_sign(rid):
    return -1 if "conjugate" in rid else +1


def runs():
    """Every saved chiral run: (id, kind, location, cores, arrangement, metadata)."""
    out = []
    manifest = json.loads((ROOT / FAMILY_MANIFEST).read_text())
    for r in manifest["rows"]:
        rid = r["id"]
        meta = dict(row=rid, field=int(r["flux"]), seed_chirality=seed_sign(rid), job="15264472",
                    stage="2x2 start", seed_construction=(
                        "fresh: separately solved " + ("conjugate " if "conjugate" in rid else "") +
                        "zero-field bulk parent lifted to 48x48 and dressed with the chain theta texture of this field sign"),
                    parent_sha256=manifest["parents"][r["parent_key"]]["state_sha256"])
        out.append(dict(id=f"{rid}__seed", kind="npz", path=f"output/hoffman_vortex_family_starts_20261024/{r['seed_file']}",
                        problem_from=f"{SCAN}/inputs/start_{rid}_grid4.h5", arrangement="chain", cores=CHAIN,
                        meta=dict(meta, stage="seed (iteration 0)")))
        out.append(dict(id=f"{rid}__2x2", kind="h5", path=f"{SCAN}/inputs/start_{rid}_grid4.h5", arrangement="chain",
                        cores=CHAIN, meta=meta))
    # warm-start refinements with per-iteration snapshots
    for archive, job, stage, rows in (
        (REFINE4, "hoffman_vortex_refine4_20261025", "grid4 (4x4) fresh-history warm start from 2x2",
         ("dd_n170_q160_standard__dd_complex_field_plus", "dd_n170_q160_c2__dd_complex_field_plus",
          "triplet_g150_standard__perturbed_field_plus", "triplet_g150_c2__pp_complex_field_plus")),
        (GPU_REFINE4, "hoffman_gpu_refine4_20261026", "grid4 (4x4) GPU fresh-history warm start from 2x2",
         ("dd_n170_q160_c2__dd_conjugate_field_plus", "triplet_g150_c2__pp_conjugate_field_plus")),
        (GPU_DD8, "hoffman_gpu_dd8_20261029", "grid8 GPU fresh-history warm start from grid4",
         ("dd_n170_q160_standard__dd_complex_field_plus",)),
    ):
        for rid in rows:
            out.append(dict(id=f"{rid}__{job}", kind="archive_series", archive=archive, row=rid, arrangement="chain",
                            cores=CHAIN, meta=dict(row=rid, field=+1, seed_chirality=seed_sign(rid), job=job, stage=stage,
                                                   seed_construction="warm start: evaluated gap of the previous stage")))
    # grid16 endpoints (15369050) and the triplet/dd grid4->grid16 sources
    for rid, eid in (("dd_n170_q160_standard__dd_complex_field_plus", "dd_standard_plus_grid16"),
                     ("triplet_g150_standard__perturbed_field_plus", "p_standard_plus_grid16"),
                     ("triplet_g150_c2__pp_complex_field_plus", "p_c2_complex_plus_grid16"),
                     ("triplet_g150_c2__pp_conjugate_field_plus", "p_c2_conjugate_plus_grid16")):
        out.append(dict(id=f"{rid}__grid16", kind="h5", path=f"output/sid_phase_identity_review_20261118/chiral_check/inputs/{rid}.h5",
                        problem=f"output/hoffman_next_workflows_20261030/hoffman_positive_refine16_20261031_r4/inputs/{rid}/problem.h5",
                        arrangement="chain", cores=CHAIN,
                        meta=dict(row=rid, field=+1, seed_chirality=seed_sign(rid), job="15369050", stage="grid16 warm start",
                                  seed_construction="warm start: evaluated gap of grid4/grid8 stage", catalog_id=eid)))
    for g in (4, 8, 16):
        out.append(dict(id=f"square_pstd__grid{g}", kind="h5", path=f"{SCAN}/inputs/square_pstd_grid{g}_1845006.h5",
                        arrangement="square", cores=SQUARE,
                        meta=dict(row="triplet_g150_standard__perturbed_field_plus (square)", field=+1, seed_chirality=+1,
                                  job="1845006", stage=f"square grid{g}",
                                  seed_construction="fresh: same qualified bulk parent, square theta coefficients (1, i)")))
    return out


def analyze_series(run, tmp: Path):
    """All per-iteration snapshots and the checkpoint of one row in an archive, read in one pass."""
    rid = run["row"]
    series = []
    with tarfile.open(ROOT / run["archive"], "r:gz") as tar:
        for member in tar:
            name = member.name
            if not name.startswith(f"results/{rid}/") or not (name.endswith(".h5")):
                continue
            leaf = name.rsplit("/", 1)[-1]
            if not (leaf.startswith("iteration_") or leaf == "checkpoint.h5"):
                continue
            data = tar.extractfile(member).read()
            path = tmp / "state.h5"
            path.write_bytes(data)
            problem, gap, record = load_state_for_diagnostics(path)
            c = chirality(problem, gap, run["cores"])
            row = dict(member=name, sha256=sha256_bytes(data), iteration=record["iteration"], status=record["status"],
                       last_gap_residual=record["last_gap_residual"], chirality=c["chirality"], state=c["state"],
                       bulk_sin=c["bulk"]["sin"], bulk_cos2=c["bulk"]["cos2"], core_sin=c["core"]["sin"],
                       minor_over_major_bulk=c["bulk"]["minor_over_major_median"],
                       minor_over_major_core=c["core"]["minor_over_major_median"])
            if leaf == "checkpoint.h5":
                row["history"] = history_summary(path)
                row["mixer_iterates"] = mixer_iterates(path, problem, run["cores"])
            series.append(row)
    series.sort(key=lambda r: (r["member"].endswith("checkpoint.h5"), r["iteration"] or 0))
    return series


def analyze_run(run, tmp: Path):
    entry = dict(id=run["id"], kind=run["kind"], arrangement=run["arrangement"], **run["meta"])
    if run["kind"] == "archive_series":
        entry["archive"] = run["archive"]
        entry["archive_sha256"] = sir.sha256(ROOT / run["archive"])
        entry["series"] = analyze_series(run, tmp)
        last = entry["series"][-1]
        entry.update(final_chirality=last["chirality"], final_state=last["state"])
        return entry
    path = (ROOT / run["path"]).resolve()
    if run["kind"] == "npz":
        problem, _, _ = load_state_for_diagnostics(ROOT / run["problem_from"])
        gap = problem.interaction.validate_gap(np.load(path)["gap"])
        record = dict(file=str(path), file_sha256=sir.sha256(path), iteration=0, status="seed")
    else:
        problem, gap, record = load_state_for_diagnostics(path, (ROOT / run["problem"]) if run.get("problem") else None)
        entry["history"] = history_summary(path)
        entry["mixer_iterates"] = mixer_iterates(path, problem, run["cores"])
    entry["record"] = record
    entry["shells"] = {k: [list(d) for d in v] for k, v in shell_inventory(problem).items()}
    entry["attractions"] = dict(onsite=problem.interaction.onsite, nearest=problem.interaction.nearest,
                                diagonal=problem.interaction.diagonal)
    entry["flux"] = float(problem.magnetic.flux)
    c = chirality(problem, gap, run["cores"], run["arrangement"])
    entry["chirality_analysis"] = c
    entry.update(final_chirality=c["chirality"], final_state=c["state"])
    return entry


# ---------------------------------------------------------------------------
# Pair classes
# ---------------------------------------------------------------------------

PAIRS = []
for base in CHIRAL_ROWS:
    PAIRS.append((f"{base}: same seed chirality, +B vs -B", f"{base}_field_plus__2x2", f"{base}_field_minus__2x2"))
PAIRS += [
    ("p std: +B (+) vs +B (-) [T-equivalent to +/-B at fixed chirality]",
     "triplet_g150_standard__perturbed_field_plus__2x2", "triplet_g150_standard__perturbed_conjugate_field_plus__2x2"),
    ("C2 complex-d: +B (+) vs +B (-)", "dd_n170_q160_c2__dd_complex_field_plus__2x2",
     "dd_n170_q160_c2__dd_conjugate_field_plus__2x2"),
    ("d std: +B (+ seed) vs +B (- seed)", "dd_n170_q160_standard__dd_complex_field_plus__2x2",
     "dd_n170_q160_standard__dd_conjugate_field_plus__2x2"),
    ("C2 p: +B (+ seed) vs +B (- seed)", "triplet_g150_c2__pp_complex_field_plus__2x2",
     "triplet_g150_c2__pp_conjugate_field_plus__2x2"),
]


def classify_pair(a, b, comparison):
    ca, cb = a["chirality_analysis"], b["chirality_analysis"]
    if "minor_suppressed" in (ca["state"], cb["state"]):
        return "(b) minor component suppressed"
    if "not_chiral_or_mixed" in (ca["state"], cb["state"]):
        return "(b) not chiral (no bulk quadrature)"
    tr = comparison["time_reversal"]
    same = comparison["identity"]
    trd = max(tr["amplitude_max_difference"], tr["relative_phase_product_max_difference"])
    idd = max(same["amplitude_max_difference"], same["relative_phase_product_max_difference"])
    if a["flux"] != b["flux"]:
        if trd < TR_MATCH:
            return "(a) chirality followed the field: -B state is the time-reversed +B state"
        if trd < DISTINCT:
            return "(c) both survived; gap maps differ by less than 1e-2 (spectra not measured)"
        return "(d) both chiralities survived as distinct states: field-reversal signal allowed"
    # same field, opposite seed chirality
    if idd < TR_MATCH:
        return "(a) both seeds relaxed to the same (field-favoured) state"
    if idd < DISTINCT:
        return "(c) distinct but differ by less than 1e-2 (spectra not measured)"
    return "(d) both chiralities are distinct stationary states at this field"


def run_all(out: Path):
    if (out / "step1_report.json").exists():
        raise SystemExit(f"{out}/step1_report.json exists; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory(dir=str(out)) as tmpd:
        tmp = Path(tmpd)
        for run in runs():
            try:
                entry = analyze_run(run, tmp)
            except Exception as error:
                entry = dict(id=run["id"], error=f"{type(error).__name__}: {error}")
            results[run["id"]] = entry
            if "series" in entry:
                seq = " ".join(f"{s['iteration']}:{s['chirality']:+d}/{s['minor_over_major_bulk']:.2f}" for s in entry["series"])
                print(f"{run['id'][:70]:70s} series {seq}", flush=True)
            else:
                c = entry.get("chirality_analysis", {})
                h = entry.get("history", {})
                print(f"{run['id'][:70]:70s} B={entry.get('flux', 0):+.0f} chi={entry.get('final_chirality')} "
                      f"state={entry.get('final_state')} minor={c.get('bulk', {}).get('minor_over_major_median', float('nan')):.3f} "
                      f"core_sin={c.get('core', {}).get('sin')} it={h.get('iteration')} anderson={h.get('anderson_steps')}"
                      f"{' ERR ' + entry['error'] if 'error' in entry else ''}", flush=True)
    pairs = []
    for label, ia, ib in PAIRS:
        a, b = results[ia], results[ib]
        pa, ga, _ = load_state_for_diagnostics(ROOT / runs_by_id()[ia]["path"])
        pb, gb, _ = load_state_for_diagnostics(ROOT / runs_by_id()[ib]["path"])
        comp = sir.compare_maps(pa, ga, pb, gb)
        cls = classify_pair(a, b, comp)
        om = (a["history"]["grand_potential_last"], b["history"]["grand_potential_last"])
        pairs.append(dict(label=label, a=ia, b=ib, comparison=comp, classification=cls,
                          chirality=(a["final_chirality"], b["final_chirality"]),
                          seed_chirality=(a["seed_chirality"], b["seed_chirality"]),
                          grand_potential=om, grand_potential_difference_per_site=(om[0] - om[1]) / 2304))
        print(f"PAIR {label[:68]:68s} -> {cls}", flush=True)
    report = dict(schema="chiral_field_reversal_classify.v1", version=VERSION,
                  script_sha256=sir.sha256(__file__), scan_script_sha256=sir.sha256(sir.__file__),
                  gap_equation_evaluations=0, eigensolves=0,
                  thresholds=dict(QUADRATURE_COS2=QUADRATURE_COS2, SUPPRESSED=SUPPRESSED, TR_MATCH=TR_MATCH,
                                  DISTINCT=DISTINCT, bulk_radius_48=sir.BULK_RADIUS_48, core_radius_48=sir.CORE_RADIUS_48),
                  runs=results, pairs=pairs)
    (out / "step1_report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    return report


def runs_by_id():
    return {r["id"]: r for r in runs()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, type=Path)
    run_all(p.parse_args(argv).out)


if __name__ == "__main__":
    main()
