"""Optional CUDA dense correlations with reduced host transfers.

The complete complex128 Hermitian eigensystem, Fermi occupation and correlation
matrix stay on the current CUDA device. CPU sparse assembly uses the same
Hamiltonian as the reference solver. Only selected bond expectations, density,
currents and scalar diagnostics return to the host. CuPy is imported lazily and
CUDA failures never select a different numerical backend.
"""

import importlib

import numpy as np

from .hamiltonian import hamiltonian, normal_matrix
from .solvers import DenseSolverConfig


BACKEND_NAME = "cupy_cuda"


def _load_cupy():
    try:
        cp = importlib.import_module("cupy")
        cupyx = importlib.import_module("cupyx")
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "dense_gpu requires a working CUDA-compatible CuPy installation. "
            "Install CuPy in the GPU environment; no CPU fallback is performed."
        ) from error
    try:
        if cp.cuda.runtime.is_hip:
            raise RuntimeError("dense_gpu currently supports NVIDIA CUDA, not HIP.")
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA GPU is visible to this process.")
        cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    except Exception as error:
        raise RuntimeError(
            "dense_gpu could not initialize a CUDA GPU. Run on an allocated GPU "
            "node with compatible CuPy/CUDA; no CPU fallback is performed."
        ) from error
    return cp, cupyx


def _runtime_identity(cp):
    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = properties["name"]
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="replace")
    return {
        "backend": BACKEND_NAME,
        "cupy_version": str(cp.__version__),
        "cuda_runtime_version": int(cp.cuda.runtime.runtimeGetVersion()),
        "cuda_driver_version": int(cp.cuda.runtime.driverGetVersion()),
        "device_name": str(name),
        "compute_capability": [int(properties["major"]), int(properties["minor"])],
        "device_total_memory_bytes": int(properties["totalGlobalMem"]),
        "device_multiprocessor_count": int(properties["multiProcessorCount"]),
        "matrix_dtype": "complex128",
        "real_dtype": "float64",
        "eigensolver": "cupy.linalg.eigh",
    }


def gpu_runtime_identity():
    """Serializable numerical environment, excluding transient allocation state.

    The device model and capabilities are recorded instead of its physical UUID
    or local ordinal, allowing equivalent hardware on a different cluster node.
    This identity is necessary provenance, not a bitwise reproducibility claim.
    """
    cp, _ = _load_cupy()
    return _runtime_identity(cp)


def synchronize_gpu():
    """Synchronize the current CUDA device for end-to-end wall-time benchmarks."""
    cp, _ = _load_cupy()
    cp.cuda.runtime.deviceSynchronize()


def _memory_guard(cp, estimated_bytes):
    free, total = map(int, cp.cuda.runtime.memGetInfo())
    pool = cp.get_default_memory_pool()
    cached, used, limit = (
        int(pool.free_bytes()),
        int(pool.used_bytes()),
        int(pool.get_limit()),
    )
    # Cached blocks belong to this process and can satisfy subsequent solves.
    # Their presence must not make a repeated evaluation appear out of memory.
    reserve = max(64 * 1024**2, total // 20)
    available = max(0, free + cached - reserve)
    if limit:
        available = min(available, max(0, limit - used))
    if estimated_bytes > available:
        raise ValueError(
            f"dense_gpu estimated workspace {estimated_bytes} bytes exceeds "
            f"available GPU allocation budget {available} bytes after reserve. "
            "Reduce the problem or free GPU memory; no CPU fallback is performed."
        )
    return {
        "estimated_matrix_workspace_bytes": estimated_bytes,
        "gpu_free_bytes_before": free,
        "gpu_total_bytes": total,
        "gpu_pool_cached_bytes_before": cached,
        "gpu_memory_reserve_bytes": reserve,
        "gpu_available_budget_bytes": available,
        "gpu_pool_limit_bytes": limit,
        "memory_estimate_is_hard_bound": False,
    }


def _memory_tracker(cp):
    class AllocationTracker(cp.cuda.MemoryHook):
        name = "tdgl.bdg.gpu.allocations"

        def __init__(self):
            self.live = {}
            self.current = 0
            self.peak = 0
            self.device_id = cp.cuda.Device().id

        def malloc_postprocess(self, **kwargs):
            pointer = kwargs["mem_ptr"]
            if pointer and kwargs["device_id"] == self.device_id:
                size = int(kwargs["mem_size"])
                self.current += size - self.live.get(pointer, 0)
                self.live[pointer] = size
                self.peak = max(self.peak, self.current)

        def free_postprocess(self, **kwargs):
            if kwargs["device_id"] == self.device_id:
                self.current -= self.live.pop(kwargs["mem_ptr"], 0)

    return AllocationTracker()


def gpu_evaluate(problem, gap, *, twist=(0.0, 0.0), config=None):
    """Return full-spectrum equilibrium observables without host eigensystems.

    The resource policy is checked before importing CuPy or allocating a dense
    matrix. Its six-matrix workspace estimate is conservative planning, not a
    guarantee against allocator fragmentation or vendor workspace requirements.
    ``numerical_error=0`` means no polynomial/spectral truncation; roundoff is
    not certified. Representative eigenpair residuals match the CPU diagnostic.
    """
    config = DenseSolverConfig() if config is None else config
    if not isinstance(config, DenseSolverConfig):
        raise TypeError("config must be a DenseSolverConfig.")
    n = problem.n_sites
    estimate = config.check(n, pairing_cutoff=problem.pairing_cutoff is not None)
    # Assembly validates the bond gap and boundary twists before CUDA loading.
    if problem.pairing_cutoff is None:
        matrix = hamiltonian(problem, gap, twist)
    else:
        # Transfer the sparse, unwindowed blocks first. Both normal
        # eigensystems and the variational window stay on the CUDA device.
        from .hamiltonian import _bare_pairing_matrix, assemble_blocks

        matrix = assemble_blocks(
            normal_matrix(problem, twist),
            _bare_pairing_matrix(problem, gap, twist),
            hole_normal=normal_matrix(problem, -np.asarray(twist)),
        )
    difference = matrix - matrix.conjugate().T
    scale = max(1.0, float(np.max(np.abs(matrix.data), initial=0)))
    if (
        not np.isfinite(matrix.data).all()
        or np.max(np.abs(difference.data), initial=0) > 1e-12 * scale
    ):
        raise ValueError("BdG matrix must be finite and Hermitian.")
    normal_trace = float(
        normal_matrix(problem, -np.asarray(twist)).diagonal().sum().real
    )
    cp, cupyx = _load_cupy()
    diagnostics = _memory_guard(cp, estimate)
    runtime = _runtime_identity(cp)
    tracker = _memory_tracker(cp)
    with tracker:
        array = cp.asarray(matrix.toarray(), dtype=cp.complex128)
        with cupyx.errstate(linalg="raise"):
            if problem.pairing_cutoff is not None:
                from .cutoff import WindowedPairing

                window = WindowedPairing(
                    array[:n, :n], -array[n:, n:].conj(), array[:n, n:].copy(),
                    problem.pairing_cutoff, cp,
                    normal_energy_shift=problem.pairing_window_offset,
                )
                array[:n, n:] = window.block
                array[n:, :n] = window.block.conj().T
            values, vectors = cp.linalg.eigh(array, UPLO="L")
        if not bool(cp.all(cp.isfinite(values)).item()) or not bool(
            cp.all(cp.isfinite(vectors)).item()
        ):
            raise ValueError("CUDA eigensolver returned nonfinite eigenpairs.")
        size = 2 * n
        selection = cp.asarray(
            np.unique(np.linspace(0, size - 1, min(7, size)).astype(int))
        )
        residual = float(
            cp.max(
                cp.abs(
                    array @ vectors[:, selection]
                    - vectors[:, selection] * values[selection]
                )
            ).item()
        )
        residual_threshold = 1e-10 * max(1.0, float(cp.max(cp.abs(values)).item()))
        if not np.isfinite(residual) or residual > residual_threshold:
            raise ValueError(
                f"CUDA eigenpair residual {residual} exceeds {residual_threshold}."
            )
        temperature = problem.temperature
        if temperature:
            fermi = cp.exp(-cp.logaddexp(0.0, values / temperature))
            thermal = -temperature * cp.logaddexp(0.0, -values / temperature).sum()
        else:
            fermi = cp.where(values < 0, 1.0, cp.where(values > 0, 0.0, 0.5))
            thermal = cp.minimum(values, 0.0).sum()
        occupation = (vectors * fermi) @ vectors.conj().T
        diagonal = cp.diag(occupation).real
        density = diagonal[:n] + 1.0 - diagonal[n:]
        pair_block = occupation[:n, n:]
        electron_block, hole_block = occupation[:n, :n], occupation[n:, n:]
        if problem.pairing_cutoff is not None:
            pair_block = window.apply(pair_block)
            electron_block, hole_block = window.current_blocks(occupation)

        pairs = problem.interaction.bonds
        pair_i = cp.asarray(np.array([b.i for b in pairs], dtype=np.int64))
        pair_j = cp.asarray(np.array([b.j for b in pairs], dtype=np.int64))
        phase = cp.asarray(
            np.array([np.exp(1j * np.asarray(twist) @ b.image) for b in pairs])
        )
        offsite = cp.asarray(np.array([not b.onsite for b in pairs], dtype=bool))
        expectations = -phase.conj() * pair_block[pair_i, pair_j]
        expectations[offsite] -= (
            problem.interaction.exchange_parity
            * phase[offsite]
            * pair_block[pair_j[offsite], pair_i[offsite]]
        )
        expectations[offsite] /= 2

        bonds = problem.geometry.bonds
        bond_i = cp.asarray(np.array([b.i for b in bonds], dtype=np.int64))
        bond_j = cp.asarray(np.array([b.j for b in bonds], dtype=np.int64))
        phase = cp.asarray(
            np.array([np.exp(1j * np.asarray(twist) @ b.image) for b in bonds])
        )
        link = cp.asarray(
            np.array(
                [
                    -problem.model.bond_hopping(b)
                    * problem.magnetic.link(problem.geometry, b)
                    for b in bonds
                ],
                dtype=np.complex128,
            )
        )
        hp, hm = link * phase, link * phase.conj()
        currents = -2 * cp.imag(
            hp * electron_block[bond_j, bond_i]
            + hm.conj() * hole_block[bond_j, bond_i]
        )
        currents -= 2 * cp.imag(hm) * (bond_i == bond_j)
        electronic = float((normal_trace + thermal).item())
        result = {
            "pair_expectations": cp.asnumpy(expectations),
            "density": cp.asnumpy(density),
            "bond_currents": cp.asnumpy(currents),
            "electronic_grand_potential": electronic,
            "eigenpair_residual": residual,
            "numerical_error": 0.0,
        }
        # MemoryHook observes transient allocations too, including reusable pool
        # blocks. Vendor/context allocations bypassing the pool are outside it.
        diagnostics.update(
            method="dense_gpu",
            backend=BACKEND_NAME,
            runtime_identity=runtime,
            matrix_dtype="complex128",
            real_dtype="float64",
            eigensolver="cupy.linalg.eigh",
            eigenpair_residual=residual,
            eigenpair_residual_threshold=residual_threshold,
            residual_columns_checked=int(selection.size),
            complete_spectrum=True,
            full_correlation_matrix_allocated=True,
            full_correlation_matrix_location="gpu",
            full_eigensystem_transferred_to_host=False,
            numerical_error=0.0,
            numerical_error_scope="no approximation truncation; excludes floating-point roundoff",
            peak_gpu_pool_allocation_bytes=int(tracker.peak),
            peak_gpu_memory_scope="live rounded allocations through CuPy memory pool during this evaluation; excludes context and library allocations bypassing pool",
            pool_total_bytes=int(cp.get_default_memory_pool().total_bytes()),
            pool_used_bytes=int(cp.get_default_memory_pool().used_bytes()),
            production_performance_validated=False,
        )
    if not np.isfinite(electronic) or any(
        not np.isfinite(result[key]).all()
        for key in ("pair_expectations", "density", "bond_currents")
    ):
        raise ValueError("CUDA evaluation returned nonfinite observables.")
    if problem.pairing_cutoff is not None:
        # Same provenance key as the CPU dense path.
        diagnostics = dict(diagnostics, pairing_window="normal_state")
    result["approximation"] = diagnostics
    return result
