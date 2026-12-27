"""v2 68x68 worker package on small fixture cells (CPU, a few minutes in total).

The production cell is 68x68; every path here is the same code on an 8x8 or
12x12 torus with the frozen criteria, so the reduction, restart and reduction
bookkeeping are exercised end to end without production numerics.
"""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "my_scripts/workflows/v2_68_20261125"), str(ROOT)]

from tdgl import bdg  # noqa: E402
from v2_68 import common as C, gap as G, observe as O, rows as R, stability as S  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def fixture_problem(cells=12, arrangement="square", onsite=2.6):
    from my_scripts.reports import bulk_gap_matching as bg

    parent = bg.bulk_problem("standard", onsite=onsite)
    return parent, bg.gap_from_channels(parent, dict(s0=0.3)), arrangement, cells


@pytest.fixture
def row(monkeypatch):
    monkeypatch.setitem(R.ROWS, "FX", dict(parent="fixture", chirality=None, arrangement="square",
                                           cells=12, label="fixture s"))
    return "FX"


def seed_input(root, row):
    parent, pgap, arrangement, cells = fixture_problem()
    problem = R.cell_problem(parent, cells, row)
    gap, _ = R.build_seed(problem, parent, pgap, row)
    R.write_seed_input(root, row, problem, gap, dict(parent_label="fixture"))
    return problem


def test_seed_input_round_trip_and_tamper(tmp_path, row):
    seed_input(tmp_path, row)
    problem, start, record = R.load_input(tmp_path, row)
    assert start["kind"] == "seed" and record["cores"] == [[3, 3], [9, 9]]
    assert max(s["relative_residual"] for s in record["symmetry"]) < 1e-12
    seed = tmp_path / "inputs" / row / "seed.npy"
    seed.write_bytes(seed.read_bytes()[:-8] + b"\0" * 8)
    with pytest.raises(ValueError, match="Changed seed"):
        R.load_input(tmp_path, row)


def test_gap_ladder_interrupt_resume_and_plain_confirmation(tmp_path, row):
    problem = seed_input(tmp_path / "a", row)
    _, start, _ = R.load_input(tmp_path / "a", row)
    clock = G.Clock(1e9, margin=0)
    calls = [0]
    check = clock.check

    def interrupting(operation, estimate):
        if operation == "evaluation":
            calls[0] += 1
            if calls[0] == 6:
                clock.signal_received = 15
        return check(operation, estimate)

    clock.check = interrupting
    (tmp_path / "run1").mkdir()
    first = G.solve_row(tmp_path / "run1", problem, start, "square", (2, 4), True, clock)
    assert first["status"] == "wall_budget" and len(first["stages"]) == 1
    stage = json.loads((tmp_path / "run1" / first["stages"][0]["name"] / "stage.json").read_text())
    assert stage["reduction"]["eigensolves"] < stage["reduction"]["full_set_eigensolves"]
    unfinished = tmp_path / "run1" / first["stages"][0]["name"] / "checkpoint.h5"
    restart = dict(kind="checkpoint", stage_kind="anderson", grid=2, path=unfinished)
    (tmp_path / "run2").mkdir()
    second = G.solve_row(tmp_path / "run2", problem, restart, "square", (2, 4), True, G.Clock(1e9))
    assert second["status"] == "plain_confirmed"
    assert [s["name"] for s in second["stages"]] == ["stage0_anderson2", "stage1_anderson4", "stage2_plain4"]
    final = bdg.BdGState.load(tmp_path / "run2" / "stage2_plain4" / "checkpoint.h5", problem=problem)
    assert final.converged and final.settings["mixing_method"] == "linear"
    # the unreduced reference along the same ladder
    reference = start["gap"]
    for grid in (2, 4):
        reference = bdg.solve(problem, initial=reference, config=C.gap_config(problem, grid)).gap
    reference = bdg.solve(problem, initial=reference, config=C.gap_config(problem, 4, plain=True))
    assert np.max(np.abs(final.gap - reference.gap)) < 1e-10


def endpoint_root(tmp_path, row):
    problem = seed_input(tmp_path / "seed", row)
    _, start, _ = R.load_input(tmp_path / "seed", row)
    (tmp_path / "solve").mkdir()
    report = G.solve_row(tmp_path / "solve", problem, start, "square", (2,), True, G.Clock(1e9))
    assert report["status"] == "plain_confirmed"
    checkpoint = tmp_path / "solve" / "stage1_plain2" / "checkpoint.h5"
    R.bind_checkpoint(tmp_path / "bound", row, tmp_path / "seed" / "inputs" / row, checkpoint,
                      audit=dict(passed=True, gates=["G1b"], note="fixture"))
    return tmp_path / "bound", problem


def test_bound_endpoint_sector_spectrum_matches_full_grid_and_resumes(tmp_path, row):
    root, _ = endpoint_root(tmp_path, row)
    problem, gap, record, grid = S.load_endpoint(root, row)
    assert grid == 2 and record["start"]["audited"] is True
    ops, _ = S.sector(problem, gap, "square", "even", "even")
    config = C.gap_config(problem, grid)
    binding = dict(row="fixture")
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    calls = [0]

    def stop():
        calls[0] += 1
        return calls[0] > 2

    partial = S.run_spectrum(problem, gap, ops, config, tmp_path / "a", None, stop, binding,
                             count=2, step=1e-3, tolerance=1e-6, max_vectors=40)
    assert partial["interrupted"]
    final = S.run_spectrum(problem, gap, ops, config, tmp_path / "b", tmp_path / "a", lambda: False,
                           binding, count=2, step=1e-3, tolerance=1e-6, max_vectors=40)
    from tdgl.vortexlattice.convergence import contraction_spectrum

    full = contraction_spectrum(problem, gap, config=config, count=2, step=1e-3, tolerance=1e-6, sector=ops)
    assert final["lanczos_converged"] and final["twists_per_evaluation"] < 4
    assert np.allclose(final["eigenvalues"], full["eigenvalues"], atol=5e-6)
    with pytest.raises(ValueError, match="different row"):
        S.run_spectrum(problem, gap, ops, config, tmp_path / "b", tmp_path / "a", lambda: False,
                       dict(row="other"), count=2, step=1e-3, tolerance=1e-6, max_vectors=40)
    summary = S.summarize({f"{row}_Teven_Ieven": dict(spectrum=final)})
    assert summary["rows"][f"{row}_Teven_Ieven"]["classification"] == "stable"
    assert summary["states"][row]["t_even_gate"] == "unknown"  # one of the two T-even rows only


def test_verdicts_follow_the_sector_split_rule():
    assert S.classify(1 + 2 * S.MARGIN) == "unstable"
    assert S.classify(1 + 2 * S.MARGIN, resolved=False) == "unstable"
    assert S.classify(1 - 2 * S.MARGIN) == "stable"
    assert S.classify(1 - 2 * S.MARGIN, resolved=False) == "undecided"
    assert S.classify(1.0) == "marginal"

    def spec(value):
        return dict(spectrum=dict(largest_nontrivial_eigenvalue=value, lanczos_converged=True,
                                  lanczos_vectors=10))

    summary = S.summarize({"X_Teven_Ieven": spec(0.9), "X_Teven_Iodd": spec(0.95),
                           "X_Todd_Ieven": spec(1.01), "X_Todd_Iodd": spec(0.99)})
    state = summary["states"]["X"]
    assert state["t_even_gate"] == "pass" and state["label"] == "square, sliding-unstable"


def test_observation_lanes_reproduce_the_full_grid_and_probe_window(tmp_path, row, monkeypatch):
    monkeypatch.setattr(O, "OBSERVATION_GRIDS", (("ordinary", 2), ("ordinary", 4), ("shifted", 4)))
    root, _ = endpoint_root(tmp_path, row)
    problem, gap, mu, record = O.endpoint(root, row)
    probes, base, named = O.probe_sites(problem, "square")
    assert set(base) <= set(probes) and named["core"] in base
    lanes = []
    for lane in range(2):
        folder = tmp_path / f"lane{lane}"
        report = O.run_lane(root, row, lane, 2, folder, lambda: 1e9)
        assert report["complete"]
        assert max(m["window_check_max_deviation"] for m in report["measurements"]) <= O.WINDOW_CHECK
        lanes.append(folder)
    totals, coverage = O.combine(problem, "square", lanes)
    for kind, n in O.OBSERVATION_GRIDS:
        direct = {k: 0.0 for k in O.KEYS}
        values = C.twists(kind, n)
        for twist in values:
            maps, _, _ = O.observe_sample(problem, gap, mu, twist, probes)
            for k in O.KEYS:
                direct[k] = direct[k] + maps[k] / len(values)
        for k in O.KEYS:
            assert np.max(np.abs(totals[f"{kind}{n}"][k] - direct[k])) < 1e-10
    with np.load(next((tmp_path / "lane0" / "samples").glob("*.npz"))) as sample:
        assert sample["u2"].dtype == np.float32 and sample["u2"].shape[1] == len(probes)
        assert np.all(np.abs(sample["window_energies"]) <= C.WINDOW)


def test_combine_refuses_missing_lanes(tmp_path, row, monkeypatch):
    monkeypatch.setattr(O, "OBSERVATION_GRIDS", (("ordinary", 2), ("ordinary", 4), ("shifted", 4)))
    root, _ = endpoint_root(tmp_path, row)
    problem, *_ = O.endpoint(root, row)
    O.run_lane(root, row, 0, 2, tmp_path / "lane0", lambda: 1e9)
    with pytest.raises(ValueError, match="orbits missing"):
        O.combine(problem, "square", [tmp_path / "lane0"])


def test_observation_refuses_unaudited_or_seed_inputs(tmp_path, row):
    seed_input(tmp_path, row)
    with pytest.raises(ValueError, match="audited stationary"):
        O.endpoint(tmp_path, row)
    assert O.endpoint(tmp_path, row, timing_only=True)[0].n_sites == 144


@pytest.fixture
def numpy_cupy(monkeypatch):
    """Run the real ``gpu_evaluate`` code path with NumPy standing in for CuPy."""
    import contextlib
    import types
    from tdgl.bdg import gpu

    class Shim:
        complex128 = np.complex128

        def __getattr__(self, name):
            return getattr(np, name)

        @staticmethod
        def asnumpy(value):
            return np.asarray(value)

        @staticmethod
        def get_default_memory_pool():
            return types.SimpleNamespace(total_bytes=lambda: 0, used_bytes=lambda: 0)

    class Tracker(contextlib.nullcontext):
        peak = 1

    identity = dict(backend="cupy_cuda", device_name="numpy-shim")
    cupyx = types.SimpleNamespace(errstate=lambda **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(gpu, "_load_cupy", lambda: (Shim(), cupyx))
    monkeypatch.setattr(gpu, "_memory_guard", lambda cp, estimate: {})
    monkeypatch.setattr(gpu, "_runtime_identity", lambda cp: dict(identity))
    monkeypatch.setattr(gpu, "_memory_tracker", lambda cp: Tracker())
    monkeypatch.setattr(gpu, "gpu_runtime_identity", lambda: dict(identity))


def test_gpu_gap_mode_matches_cpu_and_binds_with_its_method(tmp_path, row, numpy_cupy):
    from my_scripts.reports import v2_gates

    problem = seed_input(tmp_path / "seed", row)
    _, start, _ = R.load_input(tmp_path / "seed", row)
    clock = G.Clock(1e9)
    (tmp_path / "gpu").mkdir()
    report = G.solve_row(tmp_path / "gpu", problem, start, "square", (2,), True, clock, method="dense_gpu")
    assert report["status"] == "plain_confirmed" and clock.eigensolves > 0
    stage = json.loads((tmp_path / "gpu/stage1_plain2/stage.json").read_text())
    assert stage["method"] == "dense_gpu"
    final = C.load_state(tmp_path / "gpu/stage1_plain2/checkpoint.h5", problem)
    assert final.metadata["dense_backend"] == "cupy_cuda"
    (tmp_path / "cpu").mkdir()
    G.solve_row(tmp_path / "cpu", problem, start, "square", (2,), True, G.Clock(1e9))
    reference = C.load_state(tmp_path / "cpu/stage1_plain2/checkpoint.h5", problem)
    assert np.max(np.abs(final.gap - reference.gap)) < 1e-10
    R.bind_checkpoint(tmp_path / "bound", row, tmp_path / "seed/inputs" / row,
                      tmp_path / "gpu/stage1_plain2/checkpoint.h5", audit=dict(passed=True))
    _, gap, record, grid = S.load_endpoint(tmp_path / "bound", row)
    assert record["start"]["method"] == "dense_gpu" and grid == 2
    chain, _ = v2_gates.stage_chain(tmp_path / "gpu", problem, "square")
    assert chain["passed"] and all(s["settings_match"] for s in chain["stages"])


def test_warm_start_restarts_an_unfinished_stage_with_fresh_history(tmp_path, row):
    problem = seed_input(tmp_path / "seed", row)
    _, start, _ = R.load_input(tmp_path / "seed", row)
    clock = G.Clock(1e9, margin=0)
    calls = [0]
    check = clock.check

    def interrupting(operation, estimate):
        if operation == "evaluation":
            calls[0] += 1
            if calls[0] == 4:
                clock.signal_received = 15
        return check(operation, estimate)

    clock.check = interrupting
    (tmp_path / "run").mkdir()
    G.solve_row(tmp_path / "run", problem, start, "square", (2,), True, clock)
    unfinished = tmp_path / "run/stage0_anderson2/checkpoint.h5"
    for warm in (False, True):
        R.bind_checkpoint(tmp_path / f"bound{warm}", row, tmp_path / "seed/inputs" / row, unfinished,
                          audit=dict(passed=False), warm_start=warm)
        _, bound, _ = R.load_input(tmp_path / f"bound{warm}", row)
        index, gap, restart = G.starting_point(problem, bound, G.plan_stages((2,), True))
        assert index == 0 and (restart is None) == warm and (gap is not None) == warm
    state = C.load_state(unfinished, problem)
    assert np.array_equal(gap, state.mixer["next_gap"])


def test_plain_confirmed_endpoint_seeds_the_next_grid(tmp_path, row):
    root, problem = endpoint_root(tmp_path, row)
    _, start, _ = R.load_input(root, row)
    stages = G.plan_stages((2, 4), True)
    index, gap, restart = G.starting_point(problem, start, stages)
    assert stages[index] == ("anderson", 4) and gap is not None and restart is None
    index, _, _ = G.starting_point(problem, start, G.plan_stages((4,), True))
    assert index == 0
    with pytest.raises(ValueError, match="completed this ladder"):
        G.starting_point(problem, start, G.plan_stages((2,), True))


def test_completion_lanes_with_explicit_samples_fill_a_stopped_run(tmp_path, row, monkeypatch):
    """A run stopped part-way plus a completion over the missing samples gives the full maps."""
    monkeypatch.setattr(O, "OBSERVATION_GRIDS", (("ordinary", 2), ("ordinary", 4), ("shifted", 4)))
    root, _ = endpoint_root(tmp_path, row)
    problem, *_ = O.endpoint(root, row)
    plan, grids = O.sample_plan(problem, "square")
    stopped = O.run_lane(root, row, 0, 1, tmp_path / "first", lambda: 1e9, limit=2)
    assert stopped["samples_done"] == [0, 1] and not stopped["complete"]
    missing = list(range(2, len(plan)))
    assert O.lane_samples(len(plan), 2, 1, missing) == missing[1::2]
    with pytest.raises(ValueError, match="sorted, unique"):
        O.lane_samples(len(plan), 2, 0, [3, 2])
    parts = [tmp_path / "first"]
    for lane in range(2):
        report = O.run_lane(root, row, lane, 2, tmp_path / f"done{lane}", lambda: 1e9, samples=missing)
        assert report["complete"] and report["explicit_samples"]
        parts.append(tmp_path / f"done{lane}")
    full = [tmp_path / "full"]
    O.run_lane(root, row, 0, 1, full[0], lambda: 1e9)
    totals, _ = O.combine(problem, "square", full)
    for name, grid in grids.items():
        seen, merged = [], {k: 0.0 for k in O.KEYS}
        for folder in parts:
            with np.load(folder / f"partial_{name}.npz") as data:
                seen.extend(data["orbits"].tolist())
                for k in O.KEYS:
                    merged[k] = merged[k] + data[k]
        assert sorted(seen) == list(range(len(grid["representatives"])))
        for k in O.KEYS:
            assert np.max(np.abs(merged[k] - totals[name][k])) < 1e-12
