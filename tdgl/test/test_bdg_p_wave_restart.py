"""Sector identities, legacy inspection and exact p-wave continuation."""

from dataclasses import replace
import hashlib
import json

import h5py
import numpy as np
import pytest

from tdgl.bdg import (
    BdGProblem,
    BdGState,
    LatticeSpectra,
    PairingInteraction,
    SelfConsistencyConfig,
    SquareModel,
    compute_spectra,
    evaluate,
    prescribed_state,
    solve,
    square_lattice,
    uniform_state,
)
from tdgl.bdg import results
from tdgl.bdg.results import canonical_json, fingerprint


def triplet_problem():
    geometry = square_lattice(2, 3, boundary="open")
    return BdGProblem(
        geometry,
        SquareModel(chemical_potential=-0.7),
        PairingInteraction(geometry, nearest=3.2, pairing_sector="triplet_dz"),
        temperature=0.13,
    )


def _rewrite_payload(path, mutate):
    with h5py.File(path, "r+") as output:
        content = json.loads(output["payload"].asstr()[()])
        mutate(content)
        payload = canonical_json(content)
        output["payload"][()] = payload
        output.attrs["sha256"] = hashlib.sha256(payload.encode()).hexdigest()


def test_triplet_roundtrips_record_sector_normalization_and_runtime(tmp_path):
    problem = triplet_problem()
    state = prescribed_state(problem, uniform_state(problem, px=0.17, py=0.23j))
    problem_path, state_path = tmp_path / "problem.h5", tmp_path / "state.h5"
    problem.save(problem_path)
    state.save(state_path, problem=problem)
    loaded_problem = BdGProblem.load(problem_path)
    loaded_state = BdGState.load(state_path, problem=loaded_problem)
    assert fingerprint(problem) == fingerprint(loaded_problem)
    assert canonical_json(state) == canonical_json(loaded_state)
    assert loaded_state.pairing_sector == "triplet_dz"
    assert loaded_state.metadata["spin_multiplicity"] == 2
    assert loaded_state.metadata["density_normalization"] == "spin_summed_per_site"
    assert "numpy" in loaded_state.metadata["runtime_identity"]
    assert "chiral_convention" in loaded_state.metadata
    spectra = compute_spectra(problem, state, [-1.0, 0.0, 1.0], 0.1)
    spectra_path = tmp_path / "spectra.h5"
    spectra.save(spectra_path)
    restored = LatticeSpectra.load(spectra_path)
    np.testing.assert_array_equal(restored.ldos, spectra.ldos)
    assert restored.metadata["pairing_sector"] == "triplet_dz"
    for path in (problem_path, state_path, spectra_path):
        with h5py.File(path) as source:
            assert source.attrs["schema_version"] == 2


def test_legacy_problem_hash_preserved_and_raw_checksum_checked_first(tmp_path):
    geometry = square_lattice(2, 2)
    problem = BdGProblem(
        geometry, SquareModel(), PairingInteraction(geometry, nearest=2)
    )
    values = json.loads(canonical_json(problem))
    assert "pairing_sector" not in values["interaction"]
    path = tmp_path / "legacy.h5"
    problem.save(path)
    with h5py.File(path) as source:
        assert source.attrs["schema_version"] == 1
        assert source.attrs["sha256"] == fingerprint(problem)
    assert fingerprint(BdGProblem.load(path)) == fingerprint(problem)
    with h5py.File(path, "r+") as output:
        values["interaction"]["pairing_sector"] = "unknown"
        output["payload"][()] = canonical_json(values)
    with pytest.raises(ValueError, match="checksum"):
        BdGProblem.load(path)


def test_unknown_or_inconsistent_sector_is_not_reinterpreted(tmp_path):
    problem = triplet_problem()
    state = prescribed_state(problem, uniform_state(problem, px=0.2, py=0.1j))
    path = tmp_path / "state.h5"
    state.save(path, problem=problem)
    _rewrite_payload(
        path,
        lambda content: content["state"]["metadata"].update(pairing_sector="spinless"),
    )
    with pytest.raises(ValueError, match="Unknown pairing sector"):
        BdGState.load(path)
    state.save(path, problem=problem, overwrite=True)
    _rewrite_payload(
        path, lambda content: content["state"]["metadata"].update(exchange_parity=1)
    )
    with pytest.raises(ValueError, match="exchange_parity"):
        BdGState.load(path)
    state.save(path, problem=problem, overwrite=True)
    singlet = replace(
        problem, interaction=replace(problem.interaction, pairing_sector="singlet")
    )
    with pytest.raises(ValueError, match="physical inputs differ"):
        BdGState.load(path, problem=singlet)
    state.metadata["pairing_sector"] = "singlet"
    with pytest.raises(ValueError, match="sector"):
        state.save(tmp_path / "mislabeled.h5", problem=problem)


def test_triplet_problem_schema_requires_explicit_convention(tmp_path):
    problem = triplet_problem()
    path = tmp_path / "problem.h5"
    problem.save(path)
    with h5py.File(path, "r+") as output:
        del output.attrs["pairing_convention_json"]
    with pytest.raises(ValueError, match="sector"):
        BdGProblem.load(path)


@pytest.mark.parametrize("operation", [evaluate, prescribed_state, solve])
@pytest.mark.parametrize("target", ["singlet", "triplet_dz"])
def test_tagged_gap_cannot_cross_sectors_with_identical_bond_layout(operation, target):
    triplet = triplet_problem()
    singlet = replace(
        triplet, interaction=replace(triplet.interaction, pairing_sector="singlet")
    )
    problem = triplet if target == "triplet_dz" else singlet
    wrong = (
        uniform_state(singlet, d1=0.2)
        if target == "triplet_dz"
        else uniform_state(triplet, px=0.2)
    )
    assert wrong.gap.shape == (problem.interaction.n_bonds,)
    with pytest.raises(ValueError, match="pairing_sector"):
        operation(problem, wrong)


@pytest.mark.parametrize("mixing", ["linear", "anderson", "anderson_backtracking"])
def test_pending_gap_and_mixer_continue_exactly(tmp_path, mixing):
    problem = triplet_problem()
    seed = uniform_state(problem, px=0.17 + 0.02j, py=0.04 + 0.13j)
    short = SelfConsistencyConfig(max_iterations=4, mixing_method=mixing)
    full = replace(short, max_iterations=9)
    path = tmp_path / "continue.h5"
    partial = solve(problem, seed, config=short, checkpoint=path)
    assert not partial.converged
    assert "next_gap" in partial.mixer
    if mixing != "linear":
        assert len(partial.mixer["gaps"]) > 0
        assert len(partial.mixer["residuals"]) > 0
    continued = solve(problem, config=full, restart=path)
    direct = solve(problem, seed, config=full)
    assert continued.metadata["restart_kind"] == "exact_continuation"
    assert continued.history == direct.history
    np.testing.assert_array_equal(continued.gap, direct.gap)
    np.testing.assert_array_equal(continued.density, direct.density)
    assert canonical_json(continued.mixer) == canonical_json(direct.mixer)


def test_inspection_never_weakens_source_identity(tmp_path, monkeypatch):
    problem = triplet_problem()
    state = prescribed_state(problem, uniform_state(problem, px=0.2, py=0.2j))
    path = tmp_path / "state.h5"
    state.save(path, problem=problem)
    producer = state.metadata["code_identity"]
    monkeypatch.setattr(results, "code_identity", lambda: "different-engine")
    with pytest.raises(ValueError, match="code identity"):
        BdGState.load(path, problem=problem)
    inspected = BdGState.load(path, problem=problem, require_code_identity=False)
    assert inspected.metadata["code_identity"] == producer
    from tdgl.bdg import self_consistency

    monkeypatch.setattr(self_consistency, "code_identity", lambda: "different-engine")
    with pytest.raises(ValueError, match="code identity"):
        solve(problem, restart=inspected)


@pytest.mark.parametrize("changed", ["numpy", "scipy", "platform"])
def test_runtime_mismatch_requires_explicit_inspection_or_warm_start(tmp_path, changed):
    problem = triplet_problem()
    state = solve(
        problem,
        uniform_state(problem, px=0.2, py=0.1j),
        config=SelfConsistencyConfig(max_iterations=2),
    )
    assert "runtime_identity" in state.metadata
    state.metadata["runtime_identity"][changed] = "different-runtime"
    path = tmp_path / "runtime.h5"
    state.save(path, problem=problem)
    with pytest.raises(ValueError, match="runtime identity"):
        BdGState.load(path, problem=problem)
    inspected = BdGState.load(path, problem=problem, require_code_identity=False)
    assert inspected.metadata["runtime_identity"][changed] == "different-runtime"
    with pytest.raises(ValueError, match="runtime identity"):
        solve(
            problem, restart=inspected, config=SelfConsistencyConfig(max_iterations=4)
        )
    warm = solve(
        problem, initial=inspected.gap, config=SelfConsistencyConfig(max_iterations=1)
    )
    assert warm.metadata["runtime_identity"][changed] != "different-runtime"


def test_legacy_spectra_validate_raw_record_before_default_injection(tmp_path):
    values = dict(
        positions=np.array([[0.0, 0.0]]),
        sublattices=np.array([0]),
        cells=np.array([[0, 0]]),
        energies=np.array([-1.0, 1.0]),
        ldos=np.array([[0.2], [0.3]]),
        metadata={},
    )
    path = tmp_path / "legacy-spectra.h5"
    with h5py.File(path, "w") as output:
        output.attrs["schema"] = "tdgl.bdg.spectra"
        output.attrs["schema_version"] = 1
        output.attrs["sha256"] = fingerprint(values)
        output.attrs["metadata_json"] = "{}"
        for name, value in values.items():
            if name != "metadata":
                output.create_dataset(name, data=value)
    result = LatticeSpectra.load(path)
    assert result.metadata["ldos_normalization"] == "absolute_per_site_per_spin"
    with h5py.File(path, "r+") as output:
        output["ldos"][0, 0] = 0.4
    with pytest.raises(ValueError, match="checksum"):
        LatticeSpectra.load(path)
