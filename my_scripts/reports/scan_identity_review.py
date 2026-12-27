"""Pairing-identity, convergence and symmetry review of saved vortex states.

Read-only. No gap equation, solve or eigensolve is run. Nothing in tdgl/bdg
is modified. The loader follows sid_field_reversal_tilt_adapter.py:
``tdgl.vortexlattice.io.load_state_for_diagnostics`` verifies the payload
checksum and returns the saved evaluated gap.

Channel projection
------------------
Every directed bond a->b is transported to its starting site with the
electron link, Q_ab = Delta_ab * link_ab, and the reverse direction carries
exchange parity, Q_ba = parity * Delta_ab * conj(link_ab). This is the same
transport as ``tdgl.bdg.diagnostics.site_channels``. Channels are kept
separate by shell instead of being fitted jointly:

    s_onsite = Delta_ii
    s_ext    = (Q+x + Q-x + Q+y + Q-y) / 4          (singlet NN)
    d_x2y2   = (Q+x + Q-x - Q+y - Q-y) / 4          (singlet NN)
    s_diag   = (Q++ + Q-- + Q+- + Q-+) / 4          (singlet NNN, if stored)
    d_xy     = (Q++ + Q-- - Q+- - Q-+) / 4          (singlet NNN, if stored)
    p_x      = (Q+x - Q-x) / 2                      (triplet NN)
    p_y      = (Q+y - Q-y) / 2                      (triplet NN)

All channels at one site transform with the same factor exp(2i chi_i) under
a local gauge change, so their relative phases are gauge invariant.

Relative phases
---------------
For a channel pair (A, B) and a region, z_i = B_i conj(A_i), w_i = |z_i|,
phi_i = arg z_i. Reported: the signed weighted sine <sin phi>, the doubled-
angle mean <cos 2 phi> and its axis (1/2) arg sum w e^{2 i phi} folded into
[0, 180) degrees, the doubled-angle coherence |sum w e^{2 i phi}| / sum w,
and the weight fraction with sin phi > 0. A quadrature (time-reversal
breaking) relation has axis 90 and <cos 2 phi> near -1; its domain sign is
the sign of <sin phi>. A real relation has axis 0 and <cos 2 phi> near +1.

Symmetry checks
---------------
Half-cell magnetic translation and core inversion use tdgl.vortexlattice.
The antiunitary mirror M_y T (y -> -y about the core line, then complex
conjugation) is implemented here, with the electron-link relation verified
on every bond. Each check reports its largest bond difference after removing
one global phase, in units of the official gap bound
1e-10 + 1e-8 max(1, max|Delta|).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tdgl.vortexlattice.io import load_state_for_diagnostics  # noqa: E402
from tdgl.vortexlattice.symmetry import (  # noqa: E402
    magnetic_inversion,
    magnetic_translation,
)

VERSION = "1.0.0"
SINGLET_CHANNELS = ("s_onsite", "s_ext", "d_x2y2", "s_diag", "d_xy")
TRIPLET_CHANNELS = ("p_x", "p_y")
S_CHANNELS = ("s_onsite", "s_ext", "s_diag")

# Classification thresholds (declared before use on production data).
SIGNIFICANT = 0.10   # bulk RMS / largest bulk RMS: a component of the state ...
SIGNIFICANT_MEDIAN = 0.05  # ... and bulk median / largest bulk median (rejects a near-core ring)
MINOR = 0.02         # below SIGNIFICANT, above this: reported as admixture
QUADRATURE_COS2 = -0.70   # <cos 2 phi> at or below: quadrature relation
REAL_COS2 = 0.70          # <cos 2 phi> at or above: real relation
COHERENT_SIN = 0.70       # |<sin phi>| at or above: one coherent domain sign
CORE_RADIUS_48 = 6.0      # at L = 48; scaled with L/48
BULK_RADIUS_48 = 6.0


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def official_gap_bound(gap) -> float:
    return 1e-10 + 1e-8 * max(1.0, float(np.max(np.abs(gap))))


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def directed_values(problem, gap):
    """Site-frame values of every directed bond, keyed by integer displacement."""
    gap = problem.interaction.validate_gap(np.asarray(gap, complex))
    n = problem.n_sites
    parity = problem.interaction.exchange_parity
    onsite = None
    directed: dict = {}
    for bond, value in zip(problem.interaction.bonds, gap):
        if bond.onsite:
            if onsite is None:
                onsite = np.full(n, np.nan + 0j)
            onsite[bond.i] = value
            continue
        d = tuple(int(c) for c in np.rint(bond.displacement))
        r = (-d[0], -d[1])
        for key in (d, r):
            directed.setdefault(key, np.full(n, np.nan + 0j))
        link = problem.magnetic.link(problem.geometry, bond)
        if not np.isnan(directed[d][bond.i]) or not np.isnan(directed[r][bond.j]):
            raise ValueError(f"duplicate directed bond {bond}")
        directed[d][bond.i] = value * link
        directed[r][bond.j] = parity * value * np.conj(link)
    for key, values in directed.items():
        if np.isnan(values).any():
            raise ValueError(f"directed bond {key} not filled at every site")
    if onsite is not None and np.isnan(onsite).any():
        raise ValueError("onsite gap not filled at every site")
    return onsite, directed


def project_channels(problem, gap) -> dict:
    onsite, q = directed_values(problem, gap)
    out = {}
    parity = problem.interaction.exchange_parity
    if onsite is not None:
        out["s_onsite"] = onsite
    nn = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if all(k in q for k in nn):
        xp, xm, yp, ym = (q[k] for k in nn)
        if parity == 1:
            out["s_ext"] = (xp + xm + yp + ym) / 4
            out["d_x2y2"] = (xp + xm - yp - ym) / 4
        else:
            out["p_x"] = (xp - xm) / 2
            out["p_y"] = (yp - ym) / 2
    nnn = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
    if all(k in q for k in nnn):
        pp, mm, pm, mp = (q[k] for k in nnn)
        if parity == 1:
            out["s_diag"] = (pp + mm + pm + mp) / 4
            out["d_xy"] = (pp + mm - pm - mp) / 4
        else:
            # triplet NNN: p_x ~ (Q++ - Q-- + Q+- - Q-+)/4 etc.; not used by the scan
            out["p_x_diag"] = (pp - mm + pm - mp) / 4
            out["p_y_diag"] = (pp - mm - pm + mp) / 4
    unknown = set(q) - set(nn) - set(nnn)
    if unknown:
        raise ValueError(f"unsupported bond displacements {sorted(unknown)}")
    return out


# ---------------------------------------------------------------------------
# Regions and statistics
# ---------------------------------------------------------------------------

def site_xy(problem):
    pos = np.asarray(problem.geometry.positions, float)
    xy = np.rint(pos).astype(int)
    if not np.allclose(pos, xy):
        raise ValueError("square lattice with integer sites expected")
    return xy


def core_distance(problem, cores):
    pos = np.asarray(problem.geometry.positions, float)
    shape = np.asarray(problem.geometry.shape, float)
    dist = []
    for c in cores:
        d = pos - np.asarray(c, float)
        d -= shape * np.round(d / shape)
        dist.append(np.hypot(d[:, 0], d[:, 1]))
    return np.min(dist, axis=0)


def region_masks(problem, cores):
    if cores is None:  # homogeneous parent
        n = problem.n_sites
        return {"bulk": np.ones(n, bool)}, 1.0
    L = float(problem.geometry.shape[0])
    scale = L / 48.0
    r = core_distance(problem, cores)
    masks = {
        "core": r <= CORE_RADIUS_48 * scale,
        "bulk": r > BULK_RADIUS_48 * scale,
        "far": r > 2 * BULK_RADIUS_48 * scale,
    }
    return masks, scale


def amplitude_stats(values, mask):
    a = np.abs(values[mask])
    return dict(
        n=int(mask.sum()),
        rms=float(np.sqrt(np.mean(a**2))),
        median=float(np.median(a)),
        max=float(a.max()),
    )


def pair_stats(a, b, mask, floor=1e-14):
    """Doubled-angle statistics of phi = arg(B conj(A)), weight |A||B|."""
    z = b[mask] * np.conj(a[mask])
    w = np.abs(z)
    keep = w > floor**2
    z, w = z[keep], w[keep]
    if w.size == 0 or w.sum() == 0:
        return None
    phi = np.angle(z)
    W = w.sum()
    e2 = np.sum(w * np.exp(2j * phi)) / W
    axis = (np.rad2deg(np.angle(e2)) / 2) % 180.0
    aa, bb = np.abs(a[mask][keep]), np.abs(b[mask][keep])
    return dict(
        n=int(w.size),
        resultant_phase_deg=float(np.rad2deg(np.angle(z.sum()))),
        resultant=float(abs(z.sum()) / W),
        sin=float(np.sum(w * np.sin(phi)) / W),
        cos=float(np.sum(w * np.cos(phi)) / W),
        cos2=float(e2.real),
        doubled_axis_deg=float(axis),
        doubled_coherence=float(abs(e2)),
        positive_sin_weight_fraction=float(w[np.sin(phi) > 0].sum() / W),
        normalized_chirality=float(2 * np.sum(z.imag) / np.sum(aa**2 + bb**2)),
        abs_sin=float(np.sum(w * np.abs(np.sin(phi))) / W),
        median_ratio_b_over_a=float(np.median(bb / np.maximum(aa, 1e-300))),
    )


def relation(stats):
    """Name a relative-phase relation from pair statistics."""
    if stats is None:
        return "undetermined"
    if stats["cos2"] <= QUADRATURE_COS2:
        if stats["sin"] >= COHERENT_SIN:
            return "quadrature+"
        if stats["sin"] <= -COHERENT_SIN:
            return "quadrature-"
        return "quadrature_domains_no_net_sign"
    if stats["cos2"] >= REAL_COS2:
        return "real_in_phase" if stats["cos"] > 0 else "real_antiphase"
    return "intermediate_or_textured"


PAIRS = (
    ("s_onsite", "d_x2y2"),
    ("s_ext", "d_x2y2"),
    ("s_diag", "d_x2y2"),
    ("s_onsite", "s_ext"),
    ("d_x2y2", "d_xy"),
    ("s_onsite", "d_xy"),
    ("s_ext", "d_xy"),
    ("p_x", "p_y"),
)


def classify(amplitudes, pairs, region="bulk"):
    """Identity from bulk amplitudes and relative phases. Returns (label, detail)."""
    rms = {c: v[region]["rms"] for c, v in amplitudes.items() if region in v}
    med = {c: v[region]["median"] for c, v in amplitudes.items() if region in v}
    top = max(rms.values()) if rms else 0.0
    if top == 0.0:
        return "normal_or_zero", {}
    topm = max(med.values()) or 1.0
    frac = {c: rms[c] / top for c in rms}
    mfrac = {c: med[c] / topm for c in med}
    sig = sorted([c for c in frac if frac[c] >= SIGNIFICANT and mfrac[c] >= SIGNIFICANT_MEDIAN],
                 key=lambda c: -frac[c])
    minor = sorted([c for c in frac if c not in sig and frac[c] >= MINOR], key=lambda c: -frac[c])
    detail = dict(fraction_of_largest=frac, median_fraction_of_largest=mfrac, significant=sig, minor=minor)

    def rel(a, b):
        return relation((pairs.get(f"{b}_vs_{a}") or {}).get(region))

    if "p_x" in rms or "p_y" in rms:
        px, py = ("p_x" in sig), ("p_y" in sig)
        if px and py:
            r = rel("p_x", "p_y")
            label = {
                "quadrature+": "p+ip (chirality +)",
                "quadrature-": "p-ip (chirality -)",
                "quadrature_domains_no_net_sign": "p+-ip domains, no net chirality",
                "real_in_phase": "real px+py",
                "real_antiphase": "real px-py",
            }.get(r, "p mixture, undetermined relation")
        elif px:
            label = "pure p_x"
        elif py:
            label = "pure p_y"
        else:
            label = "undetermined"
        detail["relation_px_py"] = rel("p_x", "p_y")
        return label, detail

    s_sig = [c for c in sig if c in S_CHANNELS]
    d1 = "d_x2y2" in sig
    d2 = "d_xy" in sig
    if d1 and d2:
        r = rel("d_x2y2", "d_xy")
        base = {
            "quadrature+": "d+id' (chirality +)",
            "quadrature-": "d-id' (chirality -)",
            "quadrature_domains_no_net_sign": "d+-id' domains, no net chirality",
            "real_in_phase": "real d+d'",
            "real_antiphase": "real d-d'",
        }.get(r, "d,d' mixture, undetermined relation")
        if s_sig:
            sr = rel(s_sig[0], "d_x2y2")
            base = f"({'s+d1' if sr.startswith('real') else 's,d1 ' + sr}) with {base}"
        detail["relation_d1_d2"] = r
        return base, detail
    if s_sig and d1:
        rels = {s: rel(s, "d_x2y2") for s in s_sig}
        detail["relation_s_d1"] = rels
        r = rels[s_sig[0]]
        label = {
            "quadrature+": "s+id (domain +)",
            "quadrature-": "s-id (domain -)",
            "quadrature_domains_no_net_sign": "s+-id domains, no net sign",
            "real_in_phase": "real s+d",
            "real_antiphase": "real s-d",
        }.get(r, "s,d mixture, undetermined relation")
        if len(set(rels.values())) > 1:
            label += " (s channels disagree)"
        return label, detail
    if d1 and not s_sig:
        label = "d_x2-y2"
        if minor:
            label += " with minor " + ",".join(minor)
        return label, detail
    if d2 and not s_sig:
        return "d_xy", detail
    if s_sig and not (d1 or d2):
        label = "s"
        if len(s_sig) > 1:
            r = rel(s_sig[0], s_sig[1]) if f"{s_sig[1]}_vs_{s_sig[0]}" in pairs else rel(s_sig[1], s_sig[0])
            detail["relation_s_channels"] = r
            if r.startswith("quadrature"):
                label = "s+is (onsite/extended in quadrature)"
        if minor:
            label += " with minor " + ",".join(minor)
        return label, detail
    return "undetermined", detail


# ---------------------------------------------------------------------------
# Symmetry
# ---------------------------------------------------------------------------

def _ratio(problem, gap, residual):
    bound = official_gap_bound(gap)
    return dict(
        max_bond_difference=float(residual["max_component_residual"]),
        relative_residual=float(residual["relative_residual"]),
        official_gap_bound=bound,
        bound_ratio=float(residual["max_component_residual"] / bound),
        global_phase=float(residual["global_phase"]),
    )


def mirror_y_time_reversal(problem, gap):
    """Antiunitary M_y T: (x, y) -> (x, -y mod Ly), then complex conjugation.

    Bond orientation and exchange parity are kept explicitly. The electron
    link relation link'(image bond) = conj(link(bond)) is checked on every
    bond, so no gauge factor is omitted.
    """
    gap, moved, mismatch = mirror_y_time_reversal_image(problem, gap)
    if mismatch > 1e-12:
        return dict(unavailable=f"link relation fails ({mismatch:.2e}); gauge not mirror covariant")
    return mirror_residual(problem, gap, moved, mismatch)


def mirror_residual(problem, gap, moved, mismatch):
    """Distance of ``moved`` from ``gap`` up to one global phase, with the M_yT-odd amplitude."""
    weight = problem.interaction.metric
    overlap = np.vdot(gap * weight, moved)
    phase = overlap / abs(overlap) if abs(overlap) else 1.0
    diff = moved - phase * gap
    norm = float(np.sum(weight * abs(gap) ** 2))
    res = dict(
        max_component_residual=float(np.max(abs(diff))),
        relative_residual=float(np.sqrt(np.sum(weight * abs(diff) ** 2) / norm)),
        global_phase=float(np.angle(phase)),
    )
    out = _ratio(problem, gap, res)
    out["link_relation_error"] = float(mismatch)
    # Mirror-odd part of the gap, to quote as the M_yT-odd amplitude.
    out["odd_part_max"] = float(np.max(abs(diff)) / 2)
    return out


def mirror_y_time_reversal_image(problem, gap):
    """The M_y T image of ``gap`` (mirror y -> -y mod Ly) and the worst link-relation error.

    Returns (validated gap, image gap, link mismatch). The image is meaningful only
    when the mismatch is at round-off; ``mirror_y_time_reversal`` refuses otherwise.
    """
    gap = problem.interaction.validate_gap(np.asarray(gap, complex))
    xy = site_xy(problem)
    Ly = int(problem.geometry.shape[1])
    lookup = {tuple(p): i for i, p in enumerate(xy)}
    image = np.array([lookup[(int(p[0]), int(-p[1] % Ly))] for p in xy])
    parity = problem.interaction.exchange_parity
    bonds = problem.interaction.bonds
    index = {}
    for k, b in enumerate(bonds):
        d = tuple(int(c) for c in np.rint(b.displacement))
        index[(b.i, b.j, d)] = (k, 1.0)
        if not b.onsite:
            index[(b.j, b.i, (-d[0], -d[1]))] = (k, parity)
    moved = np.zeros_like(gap)
    filled = np.zeros(len(gap), bool)
    mismatch = 0.0
    for k, b in enumerate(bonds):
        dx, dy = (int(c) for c in np.rint(b.displacement))
        target, par = index[(image[b.i], image[b.j], (dx, -dy))]
        tb = bonds[target]
        same = tb.i == image[b.i] and tuple(int(c) for c in np.rint(tb.displacement)) == (dx, -dy)
        old = problem.magnetic.link(problem.geometry, b)
        new = problem.magnetic.link(problem.geometry, tb) ** (1 if same else -1)
        mismatch = max(mismatch, abs(new - np.conj(old)))
        moved[target] = par * np.conj(gap[k])
        filled[target] = True
    if not filled.all():
        raise ValueError("mirror did not map onto every bond")
    return gap, moved, float(mismatch)


def symmetry_checks(problem, gap, arrangement):
    out = {}
    if problem.magnetic.flux == 0:
        return out
    if arrangement == "chain":
        ops = {"half_translation_(1,0)": magnetic_translation(problem, (1, 0)),
               "core_inversion_(1,2)": magnetic_inversion(problem, (1, 2))}
    elif arrangement == "square":
        ops = {"half_translation_(1,1)": magnetic_translation(problem, (1, 1)),
               "core_inversion_(1,1)": magnetic_inversion(problem, (1, 1))}
    else:
        ops = {}
    for name, op in ops.items():
        out[name] = _ratio(problem, gap, op.symmetry_residual(gap))
    if arrangement == "chain":
        out["mirror_y_time_reversal"] = mirror_y_time_reversal(problem, gap)
    return out


# ---------------------------------------------------------------------------
# State analysis
# ---------------------------------------------------------------------------

def analyze_gap(problem, gap, cores=None, arrangement=None):
    ch = project_channels(problem, gap)
    masks, scale = region_masks(problem, cores)
    amplitudes = {c: {r: amplitude_stats(v, m) for r, m in masks.items()} for c, v in ch.items()}
    pairs = {}
    for a, b in PAIRS:
        if a in ch and b in ch:
            pairs[f"{b}_vs_{a}"] = {r: pair_stats(ch[a], ch[b], m) for r, m in masks.items()}
    label, detail = classify(amplitudes, pairs, "bulk")
    core_label = None
    if "core" in masks:
        core_label, _ = classify(amplitudes, pairs, "core")
    sym = symmetry_checks(problem, gap, arrangement) if cores is not None else {}
    return dict(
        bulk_identity=label,
        core_identity=core_label,
        classification_detail=detail,
        amplitudes=amplitudes,
        pairs=pairs,
        symmetry=sym,
        region_scale=scale,
    )


def _grand_potential(path):
    """Last recorded grand potential of a saved state (read from its payload history)."""
    from tdgl.vortexlattice.io import _payload
    try:
        history = _payload(path, "tdgl.bdg.state")["state"].get("history") or []
    except Exception:
        return None
    for item in reversed(history):
        if item.get("grand_potential") is not None:
            return float(item["grand_potential"])
    return None


def load(path, problem_path=None):
    problem, gap, record = load_state_for_diagnostics(path, problem_path)
    return problem, gap, record


def load_npz_seed(path, problem_path):
    from tdgl.vortexlattice.io import _payload
    from tdgl.bdg.results import _problem_from_dict
    try:
        problem = _problem_from_dict(_payload(problem_path, "tdgl.bdg.problem"))
    except ValueError:  # a checkpoint that embeds the seed's problem
        problem, _, _ = load_state_for_diagnostics(problem_path, None)
    gap = problem.interaction.validate_gap(np.load(path)["gap"])
    return problem, gap, dict(file=str(path), file_sha256=sha256(path), iteration=0, status="seed")


# ---------------------------------------------------------------------------
# Production inputs
# ---------------------------------------------------------------------------

POS = "output/hoffman_next_workflows_20261030/hoffman_positive_refine16_20261031_r4/inputs"
EXTRACTED = "output/sid_phase_identity_review_20261118/chiral_check/inputs"
SEEDS = "output/hoffman_vortex_starts_20261023_r1/seeds"
CHAIN = [(12, 24), (36, 24)]
SQUARE = [(12, 12), (36, 36)]


def positive_rows():
    catalog = json.loads((ROOT / "output/hoffman_positive_refine16_return_audit_20261102/endpoint_catalog.json").read_text())
    intended = {
        "s_standard_plus": "s", "s_c2_plus": "s", "sd_c2_plus": "real s+d",
        "sid_plus": "s+id", "dd_n170_q160_standard__dd_complex_field_plus": "d+id'",
        "triplet_g150_standard__perturbed_field_plus": "p+ip",
        "triplet_g150_c2__pp_complex_field_plus": "p+ip",
        "triplet_g150_c2__pp_conjugate_field_plus": "p-ip (conjugate seed)",
    }
    seeds = {"s_standard_plus": "s_standard_plus", "s_c2_plus": "s_c2_plus",
             "sd_c2_plus": "sd_c2_plus", "sid_plus": "sid_plus"}
    rows = []
    for e in catalog["endpoints"]:
        rid = e["row_id"]
        common = dict(family=e["family_id"], band=e["band"], field=+1, arrangement="chain",
                      cores=CHAIN, intended=intended[rid], row_id=rid, catalog_id=e["id"])
        problem = ROOT / e["problem_path"]
        rows.append(dict(common, id=e["id"], role="endpoint", path=str(ROOT / EXTRACTED / f"{rid}.h5"),
                         sha256=e["checkpoint_sha256"], problem=str(problem), problem_sha256=e["problem_sha256"],
                         job=e["job_id"], grid=16))
        rows.append(dict(common, id=f"{e['id']}__source", role="source", path=str(ROOT / POS / rid / "checkpoint.h5"),
                         sha256=e["source_state_sha256"], problem=str(problem), problem_sha256=e["problem_sha256"],
                         grid=e["source_grid"]))
        rows.append(dict(common, id=f"{e['id']}__bulk_parent", role="bulk_parent", cores=None, arrangement=None,
                         path=str(ROOT / e["original_bulk_checkpoint_path"]), sha256=e["original_bulk_checkpoint_sha256"],
                         problem=str(ROOT / e["original_bulk_problem_path"]), problem_sha256=e["original_bulk_problem_sha256"]))
        if rid in seeds:
            rows.append(dict(common, id=f"{e['id']}__seed", role="seed", kind="npz",
                             path=str(ROOT / SEEDS / f"{seeds[rid]}.npz"), sha256=None,
                             problem=str(problem), problem_sha256=e["problem_sha256"]))
    return rows


D3568834 = "output/delta_precision_20261110/deltaai_sid_precision10_20261110_r1_full_20261111T184956045914Z.tar.gz"
DPREFIX = "deltaai_sid_precision10_20261110_r1"
DSQ = "output/hoffman_square_starts_20261116/square/returned/compact-1794972215884114726.tar.gz"


def negative_rows():
    neg = dict(family="s_plus_id", band="standard", field=-1, arrangement="chain", cores=CHAIN, intended="s+id")
    pin = ROOT / "output/delta_precision_20261110/deltaai_sid_precision10_20261110_r1/inputs"
    rows = [
        dict(neg, id="sid_minus_iter3_reference", role="endpoint", job="3408497",
             path=str(pin / "latest/sid_refine16/checkpoint.h5"), sha256="6e16a9f4486d75f95d6343c629216e443d7fac4fd652ad5d03f30d35f5a1a1f7",
             problem=str(pin / "latest/sid_refine16/problem.h5")),
        dict(neg, id="sid_minus_polished_parent_it40", role="endpoint", job="3568834",
             path=str(ROOT / "output/deltaai_stability_spectrum_20261116_r1/inputs/sid_negative_parent/checkpoint.h5"),
             sha256="4b731dec3cab712788d5738528c9112c16d3889d7be3357124d2c58d8eaa3fb4",
             problem=str(pin / "latest/sid_refine16/problem.h5")),
    ]
    for task, name in ((1, "sid_polish_a"), (2, "sid_polish_b")):
        rows.append(dict(neg, id=f"sid_minus_{name}_3568834", role="endpoint", job="3568834",
                         archive=D3568834, member=f"{DPREFIX}/generations/0001/tasks/{task}/results/{name}/checkpoint.h5",
                         problem_member=f"{DPREFIX}/generations/0001/tasks/{task}/results/{name}/problem.h5"))
    for name in ("sid_perturb_a", "sid_perturb_b", "s_polish_a"):
        intended = "s" if name.startswith("s_") else "s+id"
        fam = "s" if name.startswith("s_") else "s_plus_id"
        prob = pin / ("s/problem.h5" if name.startswith("s_") else "latest/sid_refine16/problem.h5")
        rows.append(dict(neg, family=fam, intended=intended, id=f"{name}_3497184_latest", role="endpoint", job="3497184",
                         path=str(pin / f"latest/{name}/checkpoint.h5"), sha256=None, problem=str(prob)))
    return rows


def square_rows():
    rows = []
    intended = {"sstd": ("s", "standard", "s"), "sc2": ("s", "c2", "s"), "pstd": ("p_plus_ip", "standard", "p+ip")}
    for row, grids in (("sstd", (4,)), ("sc2", (4, 8, 16)), ("pstd", (4, 8, 16))):
        fam, band, want = intended[row]
        for g in grids:
            rows.append(dict(family=fam, band=band, field=+1, arrangement="square", cores=SQUARE, intended=want,
                             id=f"square_{row}_grid{g}_1845006", role="endpoint" if g == grids[-1] else "source",
                             job="1845006", grid=g, archive=DSQ, member=f"results/rows/{row}/grid{g}/checkpoint.h5",
                             problem_member=None))
    return rows


def c2_complex_rows():
    rows = []
    for rid, base, want in (
        ("dd_n170_q160_c2__dd_complex_field_plus", "output/hoffman_gpu_production_gate_20261025/inputs", "(s+d1)+id2"),
        ("dd_n170_q160_c2__dd_conjugate_field_plus", "output/hoffman_gpu_refine4_20261026/inputs", "(s+d1)-id2"),
    ):
        rows.append(dict(family="d_plus_idprime", band="c2", field=+1, arrangement="chain", cores=CHAIN, intended=want,
                         id=f"{rid}_grid4", role="endpoint", grid=4, gz=str(ROOT / base / rid / "checkpoint.h5.gz"),
                         problem=str(ROOT / base / rid / "problem.h5")))
    return rows


def older_negative_c2_rows():
    base = ROOT / "output/deltaai_vortex_refinement48_20261014_return"
    return [dict(family="s_plus_d", band="c2", field=-1, arrangement="chain", cores=CHAIN, intended="real s+d (C2, older)",
                 id="c2_minus_refine16_20261014", role="endpoint", grid=16,
                 path=str(base / "results/c2_refine16/checkpoint.h5"), sha256=None,
                 problem=str(base / "results/c2_refine16/problem.h5"))]


FAMILY = "output/hoffman_vortex_family_starts_20261024"
FAMILY_RETURN = ("output/hoffman_vortex_family_starts_20261024_returns/"
                 "hoffman_vortex_family_starts_20261024_full_20261025T074836615411Z.tar.gz")
SINGLET_START = "output/hoffman_vortex_starts_20261023_r1"
SINGLET_RETURN = ("output/hoffman_vortex_starts_20261023_r1_returns/"
                  "hoffman_vortex_starts_20261023_r1_full_20261024T213211543314Z.tar.gz")


def _start_intent(rid):
    band = "c2" if "_c2" in rid else "standard"
    field = -1 if rid.endswith("minus") else +1
    if rid.startswith("dd_"):
        fam, want = "d_plus_idprime", ("(s+d1)" if band == "c2" else "d") + ("+id'" if "complex" in rid else "-id'") + " seed"
    elif rid.startswith("triplet"):
        fam, want = "p_plus_ip", ("p-ip" if "conjugate" in rid else "p+ip") + " seed"
    elif rid.startswith("sid"):
        fam, want = "s_plus_id", ("s-id" if "conjugate" in rid else "s+id") + " seed"
    elif rid.startswith("sd"):
        fam, want = "s_plus_d", "real s+d"
    else:
        fam, want = "s", "s"
    return fam, band, field, want


def start_rows():
    rows = []
    for base, archive, job in ((FAMILY, FAMILY_RETURN, "15264472"), (SINGLET_START, SINGLET_RETURN, "1525xxxx")):
        manifest = json.loads((ROOT / base / "manifest.json").read_text())
        for r in manifest["rows"]:
            rid = r["id"]
            fam, band, field, want = _start_intent(rid)
            common = dict(family=fam, band=band, field=field, arrangement="chain", cores=CHAIN, intended=want, row_id=rid)
            end = dict(common, id=f"start_{rid}_grid4", role="start_endpoint", grid=4, archive=archive,
                       member=f"results/{rid}/checkpoint.h5", problem_member=None, problem_hash=r.get("problem_hash"))
            rows.append(end)
            rows.append(dict(common, id=f"start_{rid}_seed", role="seed", kind="npz", path=str(ROOT / base / r["seed_file"]),
                             sha256=None, problem_from=end["id"], problem_hash=r.get("problem_hash")))
    return rows


def negative_s_rows():
    return [dict(family="s", band="standard", field=-1, arrangement="chain", cores=CHAIN, intended="s",
                 id="s_minus_observation_parent", role="endpoint", archive="output/hoffman_vortex_observation64_20261027/source.tar.gz",
                 member="inputs/s/state.h5", problem_member="inputs/s/problem.h5",
                 expect_sha256="d6bb97f8d26d1f54cc04aff3daf9f7196f440cf099d5e7a27aa19d95a779bf7d")]


_ARCHIVE_SHA: dict = {}


def prefetch(rows, inputs: Path):
    """Extract every needed archive member in one sequential pass per archive.

    For start rows the expected checkpoint hash is read from the row's own
    result.json in the same archive.
    """
    wanted: dict = {}
    for row in rows:
        if "archive" not in row:
            continue
        need = wanted.setdefault(row["archive"], {})
        need[row["member"]] = inputs / (row["id"] + ".h5")
        if row.get("problem_member"):
            need[row["problem_member"]] = inputs / (row["id"] + "__problem.h5")
        if row.get("role") == "start_endpoint":
            need[row["member"].replace("checkpoint.h5", "result.json")] = inputs / (row["id"] + "__result.json")
    for archive, need in wanted.items():
        todo = {m: p for m, p in need.items() if not p.exists()}
        if todo:
            with tarfile.open(ROOT / archive, "r:gz") as tar:
                for member in tar:
                    if member.name in todo:
                        todo.pop(member.name).write_bytes(tar.extractfile(member).read())
                    if not todo:
                        break
            if todo:
                raise FileNotFoundError(f"{archive}: missing {sorted(todo)}")
        _ARCHIVE_SHA[archive] = sha256(ROOT / archive)
    for row in rows:
        if row.get("role") == "start_endpoint":
            result = json.loads((inputs / (row["id"] + "__result.json")).read_text())
            row["expect_sha256"] = result["checkpoint_sha256"]


def materialize(row, inputs: Path):
    """Return (state_path, problem_path) for a row (archive members prefetched)."""
    if "archive" in row:
        row["archive_sha256"] = _ARCHIVE_SHA[row["archive"]]
        pdst = inputs / (row["id"] + "__problem.h5") if row.get("problem_member") else None
        return inputs / (row["id"] + ".h5"), pdst
    if "gz" in row:
        dst = inputs / (row["id"] + ".h5")
        if not dst.exists():
            dst.write_bytes(gzip.decompress(Path(row["gz"]).read_bytes()))
        return dst, Path(row["problem"])
    return Path(row["path"]), (Path(row["problem"]) if row.get("problem") else None)


def run(out: Path):
    if out.exists() and any(out.iterdir()):
        if (out / "report.json").exists():
            raise SystemExit(f"{out}/report.json exists; refusing to overwrite")
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    rows = (positive_rows() + negative_rows() + negative_s_rows() + c2_complex_rows() + older_negative_c2_rows()
            + square_rows() + start_rows())
    prefetch(rows, inputs)
    results = []
    for row in rows:
        entry = {k: v for k, v in row.items() if k not in ("cores",)}
        entry["cores"] = row.get("cores")
        try:
            if row.get("kind") == "npz":
                prob = row.get("problem") or str(inputs / (row["problem_from"] + ".h5"))
                problem, gap, record = load_npz_seed(row["path"], prob)
            else:
                state, prob = materialize(row, inputs)
                problem, gap, record = load(state, prob)
            record["file_sha256"] = record.get("file_sha256") or sha256(record["file"])
            want = row.get("sha256") or row.get("expect_sha256")
            if want and record["file_sha256"] != want:
                raise ValueError(f"sha256 mismatch {record['file_sha256']} != {want}")
            if row.get("problem_hash"):
                from tdgl.bdg.results import fingerprint
                entry["problem_fingerprint_matches_manifest"] = fingerprint(problem) == row["problem_hash"]
            if row.get("problem") and Path(row["problem"]).exists():
                entry["problem_file_sha256"] = sha256(row["problem"])
                if row.get("problem_sha256") and entry["problem_file_sha256"] != row["problem_sha256"]:
                    raise ValueError("problem sha256 mismatch")
            entry["record"] = record
            entry["grand_potential"] = _grand_potential(record["file"]) if row.get("kind") != "npz" else None
            entry["flux_h_over_e"] = float(problem.magnetic.flux)
            entry["analysis"] = analyze_gap(problem, gap, row.get("cores"), row.get("arrangement"))
        except Exception as error:  # report, never hide
            entry["error"] = f"{type(error).__name__}: {error}"
        results.append(entry)
        a = entry.get("analysis", {})
        print(f"{row['id']:58s} {a.get('bulk_identity', entry.get('error'))!s:45s} core={a.get('core_identity')}", flush=True)
    report = dict(
        schema="scan_identity_review.v1", script=str(Path(__file__).relative_to(ROOT)), script_version=VERSION,
        script_sha256=sha256(__file__), gap_equation_evaluations=0, eigensolves=0,
        thresholds=dict(SIGNIFICANT=SIGNIFICANT, SIGNIFICANT_MEDIAN=SIGNIFICANT_MEDIAN, MINOR=MINOR, QUADRATURE_COS2=QUADRATURE_COS2, REAL_COS2=REAL_COS2,
                        COHERENT_SIN=COHERENT_SIN, CORE_RADIUS_48=CORE_RADIUS_48, BULK_RADIUS_48=BULK_RADIUS_48),
        states=results,
    )
    (out / "report_raw.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    run(args.out)


if __name__ == "__main__" and not (len(sys.argv) > 1 and sys.argv[1] == "pairs"):
    main()


# ---------------------------------------------------------------------------
# Field-reversal pair checks (gauge-invariant site maps only)
# ---------------------------------------------------------------------------

MIRROR_Y_PARITY = {"s_onsite": 1, "s_ext": 1, "d_x2y2": 1, "s_diag": 1, "d_xy": -1, "p_x": 1, "p_y": -1}

FIELD_PAIRS = [
    # (label, +B state id, -B state id)
    ("s standard: grid16 +B vs observation parent -B", "s_standard_plus_grid16", "s_minus_observation_parent"),
    ("s C2 starts", "start_s_c2_plus_grid4", "start_s_c2_minus_grid4"),
    ("'s+id' grid16 +B vs polished -B", "sid_standard_plus_grid16", "sid_minus_polished_parent_it40"),
    ("'s+id' starts, same seed domain (+)", "start_sid_plus_grid4", "start_sid_conjugate_minus_grid4"),
    ("d+id' std, same seed chirality (+)", "start_dd_n170_q160_standard__dd_complex_field_plus_grid4",
     "start_dd_n170_q160_standard__dd_complex_field_minus_grid4"),
    ("d+id' std, +B complex vs -B conjugate", "start_dd_n170_q160_standard__dd_complex_field_plus_grid4",
     "start_dd_n170_q160_standard__dd_conjugate_field_minus_grid4"),
    ("p+ip std, same seed chirality (+)", "start_triplet_g150_standard__perturbed_field_plus_grid4",
     "start_triplet_g150_standard__perturbed_field_minus_grid4"),
    ("p+ip std, +B (+) vs -B conjugate (-)", "start_triplet_g150_standard__perturbed_field_plus_grid4",
     "start_triplet_g150_standard__perturbed_conjugate_field_minus_grid4"),
    ("p+ip C2, same seed chirality (+)", "start_triplet_g150_c2__pp_complex_field_plus_grid4",
     "start_triplet_g150_c2__pp_complex_field_minus_grid4"),
    ("(s+d1)+id2 C2, same seed chirality (+)", "start_dd_n170_q160_c2__dd_complex_field_plus_grid4",
     "start_dd_n170_q160_c2__dd_complex_field_minus_grid4"),
    ("(s+d1)+id2 C2, +B complex vs -B conjugate", "start_dd_n170_q160_c2__dd_complex_field_plus_grid4",
     "start_dd_n170_q160_c2__dd_conjugate_field_minus_grid4"),
    ("p+ip C2 grid16: complex vs conjugate seed, both +B", "p_c2_complex_plus_grid16", "p_c2_conjugate_plus_grid16"),
    ("p+ip std +B: (+) seed vs (-) seed", "start_triplet_g150_standard__perturbed_field_plus_grid4",
     "start_triplet_g150_standard__perturbed_conjugate_field_plus_grid4"),
]


def _mirror_sites(problem):
    xy = site_xy(problem)
    Ly = int(problem.geometry.shape[1])
    lookup = {tuple(p): i for i, p in enumerate(xy)}
    return np.array([lookup[(int(p[0]), int(-p[1] % Ly))] for p in xy])


def compare_maps(pa, ga, pb, gb):
    """Is b the time-reversed (T) or mirrored (M_y) copy of a?  Gauge-invariant.

    T:   |X_b(r)| = |X_a(r)|,          z_b(r) = conj z_a(r)
    M_y: |X_b(r)| = |X_a(M r)|,        z_b(r) = pi_X pi_Y z_a(M r)
    where z = Y conj(X) for every channel pair. Differences are relative to
    the largest channel amplitude of a. Same field sign: identity compared.
    """
    ca, cb = project_channels(pa, ga), project_channels(pb, gb)
    keys = [k for k in ca if k in cb and k in MIRROR_Y_PARITY]
    scale = max(float(np.max(abs(ca[k]))) for k in keys)
    m = _mirror_sites(pa)
    out = {}
    for name, amp_map, z_map in (
        ("identity", lambda x: x, lambda z, k1, k2: z),
        ("time_reversal", lambda x: x, lambda z, k1, k2: np.conj(z)),
        ("mirror_y", lambda x: x[m], lambda z, k1, k2: MIRROR_Y_PARITY.get(k1, 1) * MIRROR_Y_PARITY.get(k2, 1) * z[m]),
    ):
        amp = max(float(np.max(abs(abs(amp_map(ca[k])) - abs(cb[k])))) for k in keys)
        rel = 0.0
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1:]:
                za = ca[k2] * np.conj(ca[k1])
                zb = cb[k2] * np.conj(cb[k1])
                rel = max(rel, float(np.max(abs(z_map(za, k1, k2) - zb))) / scale)
        out[name] = dict(amplitude_max_difference=amp / scale, relative_phase_product_max_difference=rel)
    return out


def run_pairs(out: Path):
    inputs = out / "inputs"
    raw = json.loads((out / "report_raw.json").read_text())
    files = {s["id"]: s["record"]["file"] for s in raw["states"] if "record" in s}
    rows = []
    for label, a, b in FIELD_PAIRS:
        pa, ga, ra = load(files[a])
        pb, gb, rb = load(files[b])
        omega = [s.get("grand_potential") for s in raw["states"] if s["id"] in (a, b)]
        rows.append(dict(label=label, a=a, b=b, flux=[pa.magnetic.flux, pb.magnetic.flux],
                         grand_potential=dict(zip((a, b), omega)), comparison=compare_maps(pa, ga, pb, gb)))
        c = rows[-1]["comparison"]
        print(f"{label:55s} T:{c['time_reversal']['amplitude_max_difference']:.1e}/{c['time_reversal']['relative_phase_product_max_difference']:.1e}"
              f"  My:{c['mirror_y']['amplitude_max_difference']:.1e}/{c['mirror_y']['relative_phase_product_max_difference']:.1e}"
              f"  Id:{c['identity']['amplitude_max_difference']:.1e}/{c['identity']['relative_phase_product_max_difference']:.1e}", flush=True)
    (out / "field_pairs.json").write_text(json.dumps(dict(script_sha256=sha256(__file__), pairs=rows), indent=1) + "\n")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "pairs":
    run_pairs(Path(sys.argv[2]))
