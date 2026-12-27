"""CUDA correctness gates and CPU-only dependency/resource guard checks.

Numerical CUDA tests skip explicitly without a working GPU. Set
TDGL_REQUIRE_CUDA=1 on a GPU allocation to turn missing CUDA into a failure.
No NumPy-backed CUDA imitation is used to claim accelerator validation.
"""

from dataclasses import replace
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from tdgl.bdg import (
    BdGProblem,
    DenseSolverConfig,
    KagomeModel,
    MagneticField,
    PairingInteraction,
    PairingState,
    SelfConsistencyConfig,
    SquareModel,
    evaluate,
    gauge_transform,
    kagome_lattice,
    prescribed_state,
    solve,
    square_lattice,
)
from tdgl.bdg import gpu


def _problem(
    kind="square",
    *,
    sector="singlet",
    shape=(2, 3),
    boundary="periodic",
    temperature=0.19,
):
    geometry = (
        square_lattice(*shape, boundary=boundary)
        if kind == "square"
        else kagome_lattice(*shape, boundary=boundary)
    )
    geometry = replace(geometry, positions=geometry.positions + [0.137, 0.091])
    model = (
        SquareModel(chemical_potential=-0.41, hopping_y=0.83, diagonal_hopping=-0.12)
        if kind == "square"
        else KagomeModel(chemical_potential=-0.31, second_hopping=0.17)
    )
    if sector == "triplet_dz":
        interaction = PairingInteraction(geometry, nearest=1.7, pairing_sector=sector)
    elif kind == "square":
        interaction = PairingInteraction(
            geometry, onsite=1.2, nearest=0.8, diagonal=0.7
        )
    else:
        interaction = PairingInteraction(geometry, onsite=1.1, nearest=0.8, second=0.6)
    problem = BdGProblem(
        geometry,
        model,
        interaction,
        temperature=temperature,
        magnetic=MagneticField(
            flux=0.37 if boundary == "open" else -1,
            gauge_phase=np.linspace(-0.4, 0.3, geometry.n_sites),
            bond_phases=np.linspace(0.02, 0.11, len(geometry.bonds)),
        ),
        disorder=np.linspace(-0.12, 0.21, geometry.n_sites),
    )
    rng = np.random.default_rng(823)
    gap = 0.17 * (
        rng.normal(size=interaction.n_bonds) + 1j * rng.normal(size=interaction.n_bonds)
    )
    twist = (0.0, 0.0) if boundary == "open" else (0.37, -0.29)
    return problem, gap, twist


def test_importing_bdg_modules_does_not_import_cupy():
    # The historical parent TDGL package probes optional CuPy on import. Load it
    # first so this checks only the new microscopic backend's import boundary.
    script = """
import tdgl
import builtins
import importlib
original = builtins.__import__
original_module = importlib.import_module
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('cupy', 'cupyx'):
        raise AssertionError('eager CUDA import')
    return original(name, *args, **kwargs)
def guarded_module(name, *args, **kwargs):
    if name.split('.')[0] in ('cupy', 'cupyx'):
        raise AssertionError('eager CUDA import')
    return original_module(name, *args, **kwargs)
builtins.__import__ = guarded
importlib.import_module = guarded_module
import tdgl.bdg
import tdgl.bdg.gpu
"""
    subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    )


def test_missing_cupy_is_explicit_and_never_calls_cpu_eigensolver(monkeypatch):
    problem, gap, twist = _problem()
    original = gpu.importlib.import_module

    def missing(name):
        if name == "cupy":
            raise ModuleNotFoundError("test missing CuPy")
        return original(name)

    def forbidden(*args, **kwargs):
        pytest.fail("dense_gpu silently used a CPU eigensolver")

    monkeypatch.setattr(gpu.importlib, "import_module", missing)
    monkeypatch.setattr("tdgl.bdg.solvers.eigh", forbidden)
    with pytest.raises(RuntimeError, match="CuPy installation.*no CPU fallback"):
        gpu.gpu_evaluate(problem, gap, twist=twist)


@pytest.mark.parametrize("failure", ["missing_device", "driver_error", "hip"])
def test_unavailable_cuda_is_clear_failure(monkeypatch, failure):
    def count():
        if failure == "driver_error":
            raise RuntimeError("incompatible test driver")
        return 0

    fake = SimpleNamespace(
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(is_hip=failure == "hip", getDeviceCount=count)
        )
    )
    monkeypatch.setattr(gpu.importlib, "import_module", lambda name: fake)
    with pytest.raises(RuntimeError, match="could not initialize a CUDA GPU"):
        gpu.gpu_runtime_identity()


@pytest.mark.parametrize(
    "config", [DenseSolverConfig(max_sites=1), DenseSolverConfig(memory_budget_bytes=1)]
)
def test_site_and_workspace_policy_apply_before_cuda_or_dense_allocation(
    monkeypatch, config
):
    problem, gap, twist = _problem()

    def forbidden(*args, **kwargs):
        pytest.fail("resource policy checked after CUDA or dense allocation")

    monkeypatch.setattr(gpu, "_load_cupy", forbidden)
    monkeypatch.setattr(sp.csr_matrix, "toarray", forbidden)
    with pytest.raises(ValueError, match="resource policy"):
        gpu.gpu_evaluate(problem, gap, twist=twist, config=config)


@pytest.mark.parametrize("invalid", ["config", "twist", "gap"])
def test_invalid_inputs_rejected_before_cuda(monkeypatch, invalid):
    problem, gap, twist = _problem()

    def forbidden(*args, **kwargs):
        pytest.fail("invalid inputs reached CUDA")

    monkeypatch.setattr(gpu, "_load_cupy", forbidden)
    with pytest.raises((TypeError, ValueError)):
        gpu.gpu_evaluate(
            problem,
            gap[:-1] if invalid == "gap" else gap,
            twist=(np.nan, 0) if invalid == "twist" else twist,
            config={} if invalid == "config" else None,
        )


def _memory_device(*, free=2**30, total=2**30, cached=0, used=0, limit=0):
    pool = SimpleNamespace(
        free_bytes=lambda: cached,
        used_bytes=lambda: used,
        get_limit=lambda: limit,
    )
    return SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (free, total))),
        get_default_memory_pool=lambda: pool,
    )


def test_memory_guard_reserves_headroom_and_counts_reusable_pool_blocks():
    low = _memory_device(free=70 * 1024**2)
    with pytest.raises(ValueError, match="available GPU allocation budget"):
        gpu._memory_guard(low, 10 * 1024**2)
    cached = _memory_device(free=70 * 1024**2, cached=100 * 1024**2)
    data = gpu._memory_guard(cached, 80 * 1024**2)
    assert data["gpu_memory_reserve_bytes"] == 64 * 1024**2
    assert data["gpu_available_budget_bytes"] == 106 * 1024**2
    assert not data["memory_estimate_is_hard_bound"]


def test_memory_guard_honors_cupy_pool_limit():
    cp = _memory_device(used=30 * 1024**2, limit=40 * 1024**2)
    with pytest.raises(ValueError, match="available GPU allocation budget"):
        gpu._memory_guard(cp, 11 * 1024**2)
    assert (
        gpu._memory_guard(cp, 10 * 1024**2)["gpu_available_budget_bytes"]
        == 10 * 1024**2
    )


def test_allocation_tracker_counts_transient_reused_and_failed_allocations():
    fake = SimpleNamespace(
        cuda=SimpleNamespace(MemoryHook=object, Device=lambda: SimpleNamespace(id=0))
    )
    tracker = gpu._memory_tracker(fake)
    tracker.malloc_postprocess(device_id=0, mem_ptr=1, mem_size=512)
    tracker.malloc_postprocess(device_id=0, mem_ptr=2, mem_size=1024)
    tracker.malloc_postprocess(device_id=0, mem_ptr=0, mem_size=8192)
    tracker.malloc_postprocess(device_id=1, mem_ptr=3, mem_size=8192)
    assert tracker.peak == tracker.current == 1536
    tracker.free_postprocess(device_id=0, mem_ptr=2)
    tracker.free_postprocess(device_id=0, mem_ptr=999)
    tracker.malloc_postprocess(device_id=0, mem_ptr=2, mem_size=2048)
    assert tracker.peak == tracker.current == 2560
    tracker.free_postprocess(device_id=0, mem_ptr=1)
    tracker.free_postprocess(device_id=0, mem_ptr=2)
    assert tracker.current == 0
    assert tracker.peak == 2560


def test_runtime_identity_is_serializable_and_ignores_transient_memory_and_ordinal():
    properties = {
        "name": b"Example GPU",
        "major": 9,
        "minor": 0,
        "totalGlobalMem": 96 * 1024**3,
        "multiProcessorCount": 132,
    }
    cp = SimpleNamespace(
        __version__="test-version",
        cuda=SimpleNamespace(
            Device=lambda: SimpleNamespace(id=3),
            runtime=SimpleNamespace(
                getDeviceProperties=lambda ordinal: properties,
                runtimeGetVersion=lambda: 12080,
                driverGetVersion=lambda: 12090,
            ),
        ),
    )
    one = gpu._runtime_identity(cp)
    cp.cuda.Device = lambda: SimpleNamespace(id=7)
    assert one == gpu._runtime_identity(cp)
    assert json.loads(json.dumps(one)) == one
    assert one["device_name"] == "Example GPU"
    assert not any("free" in key or "ordinal" in key or "uuid" in key for key in one)


@pytest.fixture(scope="module")
def cuda_runtime():
    try:
        return gpu.gpu_runtime_identity()
    except RuntimeError as error:
        if os.environ.get("TDGL_REQUIRE_CUDA") == "1":
            pytest.fail(f"CUDA is required for this run: {error}")
        pytest.skip(f"Real CUDA validation requires a GPU allocation: {error}")


@pytest.mark.parametrize(
    "kind,sector,shape,boundary",
    [
        ("square", "singlet", (2, 3), "periodic"),
        ("square", "singlet", (2, 3), "open"),
        ("square", "singlet", (1, 1), "periodic"),
        ("kagome", "singlet", (1, 1), "periodic"),
        ("kagome", "singlet", (2, 1), "open"),
        ("square", "triplet_dz", (2, 3), "periodic"),
        ("square", "triplet_dz", (1, 1), "periodic"),
        ("square", "triplet_dz", (2, 3), "open"),
    ],
)
@pytest.mark.parametrize("temperature", [0.0, 0.19])
def test_real_cuda_matches_cpu_observables_and_gauge_covariance(
    cuda_runtime, kind, sector, shape, boundary, temperature
):
    problem, gap, twist = _problem(
        kind, sector=sector, shape=shape, boundary=boundary, temperature=temperature
    )
    config = SelfConsistencyConfig(twists=(twist,))
    cpu = evaluate(problem, gap, config=config)
    gpu_config = replace(config, correlation_method="dense_gpu")
    accelerated = evaluate(problem, gap, config=gpu_config)
    for key in ("gap_update", "density", "energy", "grand_potential", "bond_currents"):
        np.testing.assert_allclose(accelerated[key], cpu[key], rtol=2e-10, atol=2e-10)
    assert accelerated["eigenpair_residual"] < 2e-10
    diagnostics = accelerated["correlation_diagnostics"][0]
    assert diagnostics["runtime_identity"] == cuda_runtime
    assert diagnostics["peak_gpu_pool_allocation_bytes"] > 0
    assert diagnostics["complete_spectrum"]
    assert diagnostics["full_correlation_matrix_location"] == "gpu"
    assert not diagnostics["full_eigensystem_transferred_to_host"]
    phases = np.linspace(-0.51, 0.29, problem.n_sites) ** 2
    changed, shifted = gauge_transform(problem, PairingState(gap), phases)
    gauged = evaluate(changed, shifted, config=gpu_config)
    for key in ("density", "energy", "bond_currents"):
        np.testing.assert_allclose(
            gauged[key], accelerated[key], rtol=2e-10, atol=2e-10
        )
    factors = np.array(
        [np.exp(1j * (phases[b.i] + phases[b.j])) for b in problem.interaction.bonds]
    )
    np.testing.assert_allclose(
        gauged["gap_update"],
        factors * accelerated["gap_update"],
        rtol=2e-10,
        atol=2e-10,
    )


def test_real_cuda_zero_temperature_zero_modes_have_half_occupation(cuda_runtime):
    geometry = square_lattice(1, 1, boundary="open")
    problem = BdGProblem(
        geometry,
        SquareModel(hopping=0),
        PairingInteraction(geometry, onsite=1),
        temperature=0,
    )
    result = gpu.gpu_evaluate(problem, np.zeros(1, complex))
    np.testing.assert_array_equal(result["density"], [1.0])
    np.testing.assert_array_equal(result["pair_expectations"], [0.0j])
    assert result["electronic_grand_potential"] == 0.0
    assert result["bond_currents"].size == 0


@pytest.mark.parametrize(
    "kind,sector", [("kagome", "singlet"), ("square", "triplet_dz")]
)
def test_real_cuda_self_image_current_matches_energy_derivative(
    cuda_runtime, kind, sector
):
    problem, gap, twist = _problem(kind, sector=sector, shape=(1, 1))
    config = SelfConsistencyConfig(correlation_method="dense_gpu", twists=(twist,))
    result = evaluate(problem, gap, config=config)
    index = next(i for i, bond in enumerate(problem.geometry.bonds) if bond.i == bond.j)
    shift = np.zeros(len(problem.geometry.bonds))
    shift[index] = 1e-5
    energies = [
        evaluate(
            replace(
                problem,
                magnetic=replace(
                    problem.magnetic,
                    bond_phases=problem.magnetic.bond_phases + sign * shift,
                ),
            ),
            gap,
            config=config,
        )["grand_potential"]
        for sign in (-1, 1)
    ]
    assert (energies[1] - energies[0]) / 2e-5 == pytest.approx(
        result["bond_currents"][index], abs=2e-8
    )


@pytest.mark.parametrize("sector", ["singlet", "triplet_dz"])
def test_real_cuda_target_density_and_short_solve_match_cpu(cuda_runtime, sector):
    problem, gap, twist = _problem(sector=sector, shape=(2, 2), temperature=0.23)
    problem = replace(problem, target_density=0.83)
    cpu_config = SelfConsistencyConfig(
        twists=(twist,),
        chemical_potential_bracket=(-8, 8),
        max_iterations=3,
        mixing_method="anderson",
        gap_atol=1e-13,
        gap_rtol=1e-11,
        density_tolerance=1e-10,
    )
    gpu_config = replace(cpu_config, correlation_method="dense_gpu")
    for runner in (prescribed_state, solve):
        cpu = runner(problem, gap, config=cpu_config)
        accelerated = runner(problem, gap, config=gpu_config)
        assert accelerated.density.mean() == pytest.approx(0.83, abs=1e-10)
        for key in ("gap", "density", "energy", "chemical_potential"):
            np.testing.assert_allclose(
                getattr(accelerated, key), getattr(cpu, key), rtol=2e-9, atol=2e-10
            )
        np.testing.assert_allclose(
            accelerated.metadata["bond_currents"],
            cpu.metadata["bond_currents"],
            rtol=2e-9,
            atol=2e-10,
        )
        assert accelerated.iteration == cpu.iteration
        assert accelerated.status == cpu.status
        if runner is solve:
            assert cpu.iteration == 3
            assert not cpu.converged
            for key in ("next_gap", "gaps", "residuals"):
                np.testing.assert_allclose(
                    accelerated.mixer[key], cpu.mixer[key], rtol=2e-9, atol=2e-10
                )
