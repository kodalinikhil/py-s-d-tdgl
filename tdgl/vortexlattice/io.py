"""Read-only loading of saved states for diagnostics.

Diagnostics here never continue a solve, so a checkpoint written by another
runtime or source release is acceptable input. The embedded problem is rebuilt
from its declared inputs. Extended models also bind the supplied problem to
the checkpoint's physical fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from tdgl.bdg.results import (
    _decode, _problem_from_dict, _supported_pairing_schema, fingerprint, has_extended_pairing,
)


def _payload(path, schema):
    with h5py.File(path, "r") as source:
        if not _supported_pairing_schema(source.attrs, schema):
            raise ValueError(f"{path} uses an unsupported {schema} version.")
        payload = source["payload"].asstr()[()]
        if hashlib.sha256(payload.encode()).hexdigest() != source.attrs.get("sha256"):
            raise ValueError(f"{path} fails its payload checksum.")
    return _decode(json.loads(payload))


def load_state_for_diagnostics(state_path, problem_path=None):
    """Return ``(problem, gap, record)`` from a saved BdG state.

    ``problem_path`` is needed only when the state file does not embed its
    problem. ``record`` carries the identifying fields worth quoting in a
    report; ``gap`` is the saved evaluated gap, not a pending mixed iterate.
    """
    state_path = Path(state_path)
    content = _payload(state_path, "tdgl.bdg.state")
    state = content["state"]
    stored = content.get("problem")
    if problem_path is not None:
        stored = _payload(problem_path, "tdgl.bdg.problem")
    if stored is None:
        raise ValueError("The state embeds no problem; pass its problem file.")
    problem = _problem_from_dict(stored)
    extended_state = state.get("metadata", {}).get("pairing_problem_schema_version") == 3
    if (has_extended_pairing(problem) or extended_state) and (
        fingerprint(stored) != state.get("problem_fingerprint")
    ):
        raise ValueError("Extended pairing inputs differ from the saved state.")
    gap = problem.interaction.validate_gap(np.asarray(state["gap"], complex))
    history = state.get("history") or []
    record = dict(
        file=str(state_path),
        file_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),
        status=state.get("status"),
        iteration=state.get("iteration"),
        problem_fingerprint=state.get("problem_fingerprint"),
        producing_code_identity=content.get("code_identity"),
        last_gap_residual=history[-1].get("gap_residual") if history else None,
        shape=[int(n) for n in problem.geometry.shape],
        flux_h_over_e=problem.magnetic.flux,
        pairing_sector=problem.pairing_sector,
        attractions=dict(
            onsite=problem.interaction.onsite,
            nearest=problem.interaction.nearest,
            diagonal=problem.interaction.diagonal,
        ),
    )
    for name in ("nearest_channels", "diagonal_channels"):
        values = getattr(problem.interaction, name)
        if values is not None:
            record[name] = dict(values)
    if problem.pairing_cutoff is not None:
        record["pairing_cutoff"] = dict(problem.pairing_cutoff)
    return problem, gap, record
