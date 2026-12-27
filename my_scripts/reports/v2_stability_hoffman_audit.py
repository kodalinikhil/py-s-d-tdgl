"""Audit of a returned v2 stability (G3) instance run on a Hoffman GPU.

The Hoffman analogue of ``output/v2_68_20261125/audit_stability_g12/audit_g3.py``.
From the Mac copy only (the return extracted with ``v2_gates.extract``):
- per task: runtime gate (engine and GPU identity), terminal record, allocation;
- per row: binding equals the bound endpoint (pin, gap fingerprint, grid, method,
  engine, stability settings), T(1,1)/inversion residuals, CUDA complex128 backend,
  eigenpair residual, Lanczos convergence, global-phase handling, Ritz bound of
  the leading value, modes hash;
- the per-state G3 record (rule D3) from ``stability.summarize``;
- parity: when the protocol names a ``parity_reference`` (a row already measured
  on Delta), the leading value and the four Ritz values must agree within the
  Ritz tolerance and the classification must match. Rows of an instance whose
  parity row fails, or is missing, are not usable for G3.
- checkpoint rebuild: the frozen convergence.py records distance_per_unit_residual
  as inf when the leading value is >= 1, and write_json(allow_nan=False) then
  raises before result.json exists.
  Such a row is rebuilt from its own Lanczos checkpoint (krylov.npz) with the
  tridiagonal problem and Ritz bound of the frozen _lanczos, but only when the
  task's stderr shows that error and the rebuilt leading value is >= 1. For every
  row that did write result.json the same rebuild must reproduce the saved Ritz
  values and bounds to 1e-12, which validates it.
Lanczos resolution is reported as an outcome (``resolved``), not an integrity
check: "undecided" is a legitimate D3 verdict for a row at the vector cap.
Nothing is replayed numerically; no Krylov vector is re-evaluated.

usage: python -B v2_stability_hoffman_audit.py INSTANCE_ROOT RETURNED OUT_JSON
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "my_scripts/workflows/v2_68_20261125"), str(REPO)]

from v2_68 import stability as S  # noqa: E402
from v2_68.common import ENGINE, SYMMETRY_TOLERANCE  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


INF_WRITE_ERROR = "Out of range float values are not JSON compliant: inf"
REBUILD_TOLERANCE = 1e-12


def rebuild(folder):
    """Ritz values and bounds from a Lanczos checkpoint, as the frozen _lanczos computes them."""
    with np.load(Path(folder) / "krylov.npz", allow_pickle=False) as z:
        keys = [str(k) for k in z["keys"]]
        binding = json.loads(str(z["binding"]))
        basis, alpha, beta = (z[k] for k in keys)
        n = len(alpha)
        consistent = len(keys) == 3 and basis.shape[0] == n + 1 and len(beta) == n
        t = np.diag(alpha) + np.diag(beta[: n - 1], 1) + np.diag(beta[: n - 1], -1)
        values, vectors = np.linalg.eigh(t)
        errors = np.abs(beta[n - 1] * vectors[-1])
    order = np.argsort(values)[::-1][:S.COUNT]
    return dict(binding=binding, vectors=n, consistent=bool(consistent),
                values=[float(v) for v in values[order]], errors=[float(e) for e in errors[order]],
                resolved=bool(len(order) == S.COUNT and np.all(errors[order] <= S.RITZ_TOLERANCE)))


def reproduces(rb, spectrum):
    return bool(rb["vectors"] == S.progress(spectrum)[1] and rb["resolved"] == S.progress(spectrum)[0]
                and np.max(np.abs(np.subtract(rb["values"], spectrum["eigenvalues"]))) <= REBUILD_TOLERANCE
                and np.max(np.abs(np.subtract(rb["errors"], spectrum["ritz_residual_bounds"]))) <= REBUILD_TOLERANCE)


def crashed_row(name, index, folder, attempts, task, task_folder, ep, pin, protocol):
    """A row whose worker raised writing result.json because the leading value is >= 1."""
    row, t, i = S.parse(name)
    binding = json.loads((folder / "binding.json").read_text())
    allocation = json.loads((folder / "allocation.json").read_text()) if (folder / "allocation.json").exists() else {}
    rb = rebuild(folder)
    values, errors = rb["values"], rb["errors"]
    # The global phase mode belongs to the fully symmetric sector only; elsewhere it
    # cannot sit among the Ritz values. In T-even, I-even a crashed row needs review.
    lead, lead_index = max((v, k) for k, v in enumerate(values))
    stderr = (task_folder / "stderr.log").read_text(errors="replace") if (task_folder / "stderr.log").exists() else ""
    checks = dict(
        single_attempt=len(attempts) == 1,
        task=task.get("status") == "ran" and task.get("runtime_gate") is True and task.get("returncode") not in (0, None)
        and not task.get("timed_out"),
        inf_write_error=INF_WRITE_ERROR in stderr,
        leading_at_least_one=lead >= 1,
        allocation=allocation.get("pin") == pin and allocation.get("row") == name and allocation.get("task") == index,
        checkpoint_binding=rb["binding"] == binding and rb["consistent"],
        pin=binding["pin"] == pin, engine=binding["engine"] == ENGINE, row=binding["row"] == name,
        gap=binding["gap"] == ep["gap"], grid=binding["grid"] == ep["grid"] == 12,
        method=binding["method"] == "dense_gpu" == protocol["method"],
        settings=(binding["step"], binding["count"], binding["ritz_tolerance"], binding["max_vectors"])
        == (S.STEP, S.COUNT, S.RITZ_TOLERANCE, S.MAX_VECTORS),
        vectors_within_cap=rb["vectors"] <= S.MAX_VECTORS,
        no_global_phase_in_sector=not (t == "even" and i == "even"),
        leading_bound=errors[lead_index] <= S.RITZ_TOLERANCE,
        modes_present=(folder / "modes.npy").is_file(),
    )
    spectrum = dict(eigenvalues=values, largest_nontrivial_eigenvalue=lead,
                    lanczos_converged=rb["resolved"], lanczos_vectors=rb["vectors"])
    entry = dict(
        status="rebuilt_from_checkpoint", index=index, attempt=folder.name, checks=checks,
        passed=all(checks.values()), resolved=rb["resolved"], leading=lead, leading_ritz_bound=errors[lead_index],
        gap_to_one=1 - lead, classification=S.classify(lead, rb["resolved"]), eigenvalues=values,
        ritz_bounds=errors, global_phase_mode_index=None, lanczos_vectors=rb["vectors"],
        modes_sha256=sha(folder / "modes.npy") if checks["modes_present"] else None,
        partial_writes=[dict(name=p.name, bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(folder.glob("tmp*.tmp"))],
        device=None, host=allocation.get("host"))
    return entry, dict(spectrum=spectrum)


def leading_of(spectrum):
    values = list(spectrum["eigenvalues"])
    phase = spectrum.get("global_phase_mode_index")
    others = [(v, k) for k, v in enumerate(values) if k != phase]
    lead, index = max(others)
    return lead, index, values, phase


def parity(reference, row):
    if row.get("status") != "terminal":
        return dict(passed=False, reason="parity row missing or not terminal")
    tol = S.RITZ_TOLERANCE
    diffs = [abs(a - b) for a, b in zip(row["eigenvalues"], reference["eigenvalues"])]
    out = dict(reference=reference, hoffman_leading=row["leading"],
               leading_difference=abs(row["leading"] - reference["leading"]), eigenvalue_differences=diffs,
               tolerance=tol, same_classification=row["classification"] == reference["classification"],
               hoffman_device=row["device"], reference_device=reference.get("device"))
    out["passed"] = bool(row["passed"] and out["leading_difference"] <= tol and max(diffs) <= tol
                         and out["same_classification"])
    return out


def audit(root, returned):
    from tdgl.bdg.results import fingerprint

    root, returned = Path(root), Path(returned)
    pin = sha(root / "frozen.json")
    protocol = json.loads((root / "protocol.json").read_text())
    if protocol["kind"] != "stability":
        raise ValueError("Not a stability instance")
    tasks = {}
    for index, name in enumerate(protocol["rows"]):
        folder = returned / ("execution/task_%04d" % index)
        if not folder.is_dir():
            tasks[index] = dict(status="missing")
            continue
        runtime = json.loads((folder / "runtime.json").read_text())
        terminal = json.loads((folder / "terminal.json").read_text()) if (folder / "terminal.json").exists() else {}
        tasks[index] = dict(status="ran", runtime_gate=runtime.get("returncode") == 0,
                            gpu_identity="cupy_cuda" in (runtime.get("stdout") or ""),
                            returncode=terminal.get("returncode"), timed_out=terminal.get("timed_out"),
                            elapsed_hours=(terminal.get("elapsed_seconds") or 0) / 3600,
                            array_job_id=terminal.get("array_job_id"))
    endpoints, rows, spectra = {}, {}, {}
    for index, name in enumerate(protocol["rows"]):
        row, t, i = S.parse(name)
        base = returned / "results" / name
        attempts = sorted(base.glob("hoffman_*")) if base.is_dir() else []
        if not attempts:
            rows[name] = dict(status="missing", index=index)
            continue
        if row not in endpoints:
            problem, gap, record, grid = S.load_endpoint(root, row)
            endpoints[row] = dict(gap=fingerprint(gap), grid=grid, arrangement=record["arrangement"])
        ep = endpoints[row]
        folder = attempts[-1]
        task_folder = returned / ("execution/task_%04d" % index)
        if not (folder / "result.json").exists():
            stderr = task_folder / "stderr.log"
            if ((folder / "krylov.npz").exists() and (folder / "binding.json").exists() and stderr.exists()
                    and INF_WRITE_ERROR in stderr.read_text(errors="replace")):
                rows[name], spectra[name] = crashed_row(name, index, folder, attempts, tasks.get(index, {}),
                                                        task_folder, ep, pin, protocol)
                continue
            rows[name] = dict(status="partial" if (folder / "partial.json").exists() else "failed",
                              index=index, attempt=folder.name)
            continue
        result = json.loads((folder / "result.json").read_text())
        binding = json.loads((folder / "binding.json").read_text())
        allocation = json.loads((folder / "allocation.json").read_text())
        sp, b = result["spectrum"], result["binding"]
        lead, lead_index, values, phase = leading_of(sp)
        bound = sp["ritz_residual_bounds"][lead_index]
        resolved, vectors = S.progress(sp)
        task = tasks.get(index, {})
        checks = dict(
            single_attempt=len(attempts) == 1,
            task=task.get("status") == "ran" and task.get("runtime_gate") is True and task.get("returncode") == 0
            and not task.get("timed_out"),
            allocation=allocation.get("pin") == pin and allocation.get("row") == name and allocation.get("task") == index,
            binding_file_matches=binding == b,
            pin=b["pin"] == pin, engine=b["engine"] == ENGINE,
            gap=b["gap"] == ep["gap"], grid=b["grid"] == ep["grid"] == 12,
            method=b["method"] == "dense_gpu" == protocol["method"],
            settings=(b["step"], b["count"], b["ritz_tolerance"], b["max_vectors"])
            == (S.STEP, S.COUNT, S.RITZ_TOLERANCE, S.MAX_VECTORS),
            input=result["input"] == dict(row=row, grid=ep["grid"], arrangement=ep["arrangement"]),
            symmetry=max(result["symmetry_residuals"]) <= SYMMETRY_TOLERANCE,
            sector=sp["sector"] == [["translation(1, 1)", S.CHARACTERS[t]], ["inversion(1, 1)", S.CHARACTERS[i]]],
            backend=(sp.get("backend") or {}).get("backend") == "cupy_cuda"
            and (sp.get("backend") or {}).get("matrix_dtype") == "complex128",
            eigenpairs=sp["max_eigenpair_residual"] <= 1e-8,
            not_interrupted=sp["interrupted"] is False,
            vectors_within_cap=vectors <= S.MAX_VECTORS,
            leading_matches_record=lead == S.leading(sp),
            leading_bound=bound <= S.RITZ_TOLERANCE,
            modes=sha(folder / "modes.npy") == sp["modes_sha256"],
            rebuild_reproduces_saved=(folder / "krylov.npz").exists() and reproduces(rebuild(folder), sp),
        )
        spectra[name] = dict(spectrum=sp)
        rows[name] = dict(
            status="terminal", index=index, attempt=folder.name, checks=checks, passed=all(checks.values()),
            resolved=resolved, leading=lead, leading_ritz_bound=bound, gap_to_one=1 - lead,
            classification=S.classify(lead, resolved), eigenvalues=values,
            ritz_bounds=sp["ritz_residual_bounds"], global_phase_mode_index=phase,
            global_phase_overlap=sp.get("global_phase_overlap"), lanczos_vectors=vectors,
            evaluations=sp.get("evaluations"), eigensolves=sp.get("eigensolves"),
            wall_hours=sp["wall_seconds"] / 3600, device=(sp.get("backend") or {}).get("device_name"),
            host=allocation.get("host"), symmetry_residuals=result["symmetry_residuals"])
    summary = S.summarize(spectra)
    report = dict(instance=protocol["release_id"], pin=pin, tasks=tasks, endpoints=endpoints, rows=rows,
                  states=summary["states"], margin=summary["margin"], numerical_replay=False,
                  scientific_acceptance=False)
    reference = protocol.get("parity_reference")
    if reference:
        report["parity"] = parity(reference, rows.get(reference["row"], {}))
    report["passed"] = bool(all(r.get("passed", False) for r in rows.values())
                            and (not reference or report["parity"]["passed"]))
    return report


def main(root, returned, out):
    out = Path(out)
    report = audit(root, returned)
    with out.open("x") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    print(json.dumps(dict(passed=report["passed"], parity=report.get("parity", {}).get("passed"),
                          states=report["states"],
                          rows={n: (r["status"], r.get("passed"), r.get("classification"), r.get("leading"),
                                    r.get("resolved"), r.get("lanczos_vectors"))
                                for n, r in report["rows"].items()},
                          failed_checks={n: [k for k, v in r.get("checks", {}).items() if not v]
                                         for n, r in report["rows"].items() if r.get("passed") is False}), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
