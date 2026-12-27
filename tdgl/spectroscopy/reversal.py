"""Registered field-reversal observables with explicit Fourier conventions.

No rotations, spatial registration, symmetry averaging, or clipping are
performed implicitly. In particular, a Fourier amplitude difference is not
the magnitude of a complex Fourier difference.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from .result import ConductanceResult


@dataclass
class FourierReversal:
    """Three distinct Fourier differences on one common observation support."""

    q_vectors: np.ndarray
    positions: np.ndarray
    plus: np.ndarray
    minus: np.ndarray
    complex_difference: np.ndarray
    signed_amplitude_difference: np.ndarray
    magnitude_of_difference: np.ndarray
    mask: np.ndarray
    window: np.ndarray
    origin: np.ndarray
    metadata: Dict[str, Any]


@dataclass
class ReversalResult:
    """Conductance differences and masked, per-field bias ratios.

    ``conductance_difference`` includes all stored biases. Ratio arrays and
    ``fourier`` use ``energies_meV``. Denominator masks indicate validity,
    rather than replaced/clipped denominators; ``ratio_mask`` is their common
    intersection with the spatial mask.
    """

    biases_meV: np.ndarray
    energies_meV: np.ndarray
    conductance_difference: np.ndarray
    z_plus: np.ndarray
    z_minus: np.ndarray
    ratio_mask: np.ndarray
    denominator_mask_plus: np.ndarray
    denominator_mask_minus: np.ndarray
    fourier: FourierReversal
    metadata: Dict[str, Any]


def _coordinates(positions, q_vectors, origin):
    if any(np.iscomplexobj(a) for a in (positions, q_vectors, origin)):
        raise ValueError("Positions, q vectors and origin must be real.")
    positions = np.asarray(positions, dtype=float)
    q_vectors = np.asarray(q_vectors, dtype=float)
    origin = np.asarray(origin, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2 or not len(positions):
        raise ValueError("positions must have shape (n, 2).")
    if q_vectors.ndim < 2 or q_vectors.shape[-1] != 2 or not q_vectors.size:
        raise ValueError("q_vectors must have shape (..., 2) and contain a q vector.")
    if origin.shape != (2,):
        raise ValueError("origin must have shape (2,).")
    if not all(np.all(np.isfinite(a)) for a in (positions, q_vectors, origin)):
        raise ValueError("Fourier coordinates must be finite.")
    return positions, q_vectors, origin


def _support(shape, mask, window):
    if mask is None:
        mask = np.ones(shape, dtype=bool)
    else:
        mask = np.asarray(mask)
        if mask.dtype.kind != "b":
            raise ValueError("mask must be boolean.")
    try:
        mask = np.broadcast_to(mask, shape).copy()
    except ValueError as error:
        raise ValueError("mask must broadcast to the observation shape.") from error
    if window is None:
        window = np.ones(shape)
    if np.iscomplexobj(window):
        raise ValueError("window must be real.")
    try:
        window = np.broadcast_to(np.asarray(window, dtype=float), shape).copy()
    except ValueError as error:
        raise ValueError("window must broadcast to the observation shape.") from error
    if not np.all(np.isfinite(window)) or np.any(window < 0):
        raise ValueError("window must be finite and nonnegative.")
    return mask, window


def _transform(
    values, positions, q_vectors, origin, mask, window, background, normalization
):
    if background not in ("none", "mean"):
        raise ValueError("background must be 'none' or 'mean'.")
    if normalization not in ("mean", "sum"):
        raise ValueError("normalization must be 'mean' or 'sum'.")
    if not np.all(np.isfinite(values[mask])):
        raise ValueError("Observations must be finite inside the common mask.")
    weights = np.where(mask, window, 0)
    total = weights.sum(axis=-1, keepdims=True)
    weighted = np.where(mask, values, 0) * weights
    with np.errstate(divide="ignore", invalid="ignore"):
        if background == "mean":
            average = weighted.sum(axis=-1, keepdims=True) / total
            weighted -= np.where(mask, average, 0) * weights
    # Actual site offsets retain sublattice phases exp(-i q . r_alpha).
    phase = np.exp(-1j * ((positions - origin) @ q_vectors.reshape(-1, 2).T))
    result = weighted.reshape(-1, len(positions)) @ phase
    result = result.reshape(values.shape[:-1] + q_vectors.shape[:-1])
    totals = total.reshape(values.shape[:-1] + (1,) * (q_vectors.ndim - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        if normalization == "mean":
            result /= totals
    return np.where(totals > 0, result, complex(np.nan, np.nan))


def site_fourier(
    values,
    positions,
    q_vectors,
    *,
    mask=None,
    window=None,
    origin=(0.0, 0.0),
    background="none",
    normalization="mean",
):
    """Evaluate sum_j w_j f_j exp[-i q.(r_j-origin)] at physical q.

    ``values`` ends in a site/pixel dimension; arbitrary leading dimensions
    are retained. ``q_vectors`` are Cartesian radians per source length
    unit, so reciprocal-lattice coordinates must be converted explicitly.
    ``mean`` normalization divides by sum_j w_j; ``sum`` retains total
    weight. Background ``mean`` subtracts the window-weighted spatial mean
    before transforming. An empty support produces recorded NaN values.
    """
    values = np.asarray(values)
    positions, q_vectors, origin = _coordinates(positions, q_vectors, origin)
    if values.ndim < 1 or values.shape[-1] != len(positions):
        raise ValueError("The last value dimension must match positions.")
    mask, window = _support(values.shape, mask, window)
    return _transform(
        values, positions, q_vectors, origin, mask, window, background, normalization
    )


def fourier_reversal(
    plus,
    minus,
    positions,
    q_vectors,
    *,
    mask=None,
    window=None,
    origin=(0.0, 0.0),
    background="none",
    normalization="mean",
):
    """Transform registered observations using the same mask, window and origin.

    ``plus`` and ``minus`` end in the site/pixel dimension. A caller must
    register corresponding positions before calling. Unsymmetrized complex
    differences, signed amplitude differences and unsigned magnitudes are
    all retained; none is used as a replacement for another.
    """
    plus, minus = np.asarray(plus), np.asarray(minus)
    positions, q_vectors, origin = _coordinates(positions, q_vectors, origin)
    if plus.shape != minus.shape or plus.ndim < 1 or plus.shape[-1] != len(positions):
        raise ValueError("Both observations must share shape (..., n_positions).")
    mask, window = _support(plus.shape, mask, window)
    fp, fm = [
        _transform(
            v, positions, q_vectors, origin, mask, window, background, normalization
        )
        for v in (plus, minus)
    ]
    delta = fp - fm
    return FourierReversal(
        q_vectors=q_vectors.copy(),
        positions=positions.copy(),
        plus=fp,
        minus=fm,
        complex_difference=delta,
        signed_amplitude_difference=np.abs(fp) - np.abs(fm),
        magnitude_of_difference=np.abs(delta),
        mask=mask,
        window=window,
        origin=origin.copy(),
        metadata={
            "fourier_definition": "sum_j w_j f_j exp(-i q dot (r_j-origin))",
            "q_units": "radians_per_source_length",
            "normalization": normalization,
            "background": background,
            "mask_convention": "one common mask for both fields at each observation energy",
            "window_convention": "same explicit nonnegative window for both fields",
            "registration": "caller-supplied identical physical positions",
            "symmetrization": "none",
            "empty_support": "NaN; no Fourier observation is defined",
            "complex_difference": "F(plus)-F(minus)=F(plus-minus)",
            "signed_amplitude_difference": "abs(F(plus))-abs(F(minus))",
            "magnitude_of_difference": "abs(F(plus)-F(minus))",
        },
    )


def _same_conventions(plus, minus):
    keys = (
        "temperature_K",
        "lockin_amplitude_meV",
        "lockin_amplitude_convention",
        "normalized_band_weights",
        "measurement_mode",
        "setpoint_bias_meV",
        "setpoint_feedback",
        "setpoint_reference_id",
        "tip_model",
    )
    for key in keys:
        if plus.metadata.get(key) != minus.metadata.get(key):
            raise ValueError(
                f"The two fields use different measurement conventions: {key}."
            )
    sources = [r.metadata.get("source_metadata", {}) for r in (plus, minus)]
    for key in (
        "normal_reference_dos_per_meV",
        "energy_scale_meV",
        "coordinate_units",
        "projection",
    ):
        if sources[0].get(key) != sources[1].get(key):
            raise ValueError(f"The two fields must share the same {key}.")
    observations = [source.get("source_metadata", {}) for source in sources]
    for key in (
        "observation",
        "reduction",
        "site_counts",
        "sublattice",
        "ldos_normalization",
    ):
        if observations[0].get(key) != observations[1].get(key):
            raise ValueError(
                f"The two fields use different lattice observations: {key}."
            )


def conductance_reversal(
    plus: ConductanceResult,
    minus: ConductanceResult,
    energies_meV,
    q_vectors,
    *,
    denominator_floor=1e-12,
    mask=None,
    window=None,
    origin=(0.0, 0.0),
    background="none",
    normalization="mean",
):
    """Compare conductance and Z(r,E)=g(r,+E)/g(r,-E) on identical grids.

    Positive/negative biases must exist in the stored axes (no implicit
    interpolation). Denominators must be strictly greater than the declared
    absolute ``denominator_floor`` in normalized conductance units. Both
    fields' validity masks are intersected *before* any Fourier operation.
    At zero bias Z is exactly one wherever defined. Empty masks remain NaN.

    The existing probe recomputes its setpoint independently per result;
    this is recorded as ``recalculated_per_field`` unless the source declares
    another feedback protocol. This function does not calculate feedback.
    """
    for name in ("x", "y", "biases", "mask"):
        a, b = getattr(plus, name), getattr(minus, name)
        if a is None or b is None or not np.array_equal(a, b):
            raise ValueError(f"Field data require registered, identical {name} arrays.")
    _same_conventions(plus, minus)
    floor = float(denominator_floor)
    if not np.isfinite(floor) or floor < 0:
        raise ValueError("denominator_floor must be finite and nonnegative.")
    if np.iscomplexobj(energies_meV):
        raise ValueError("Ratio energies must be real.")
    energies = np.atleast_1d(np.asarray(energies_meV, dtype=float))
    if energies.ndim != 1 or not energies.size or not np.all(np.isfinite(energies)):
        raise ValueError(
            "energies_meV must be a finite, nonempty one-dimensional array."
        )
    if np.any(energies < 0) or np.any(np.diff(energies) <= 0):
        raise ValueError("Ratio energies must be nonnegative and strictly increasing.")
    tolerance = 32 * np.finfo(float).eps * max(1, np.max(np.abs(plus.biases)))
    positive, negative = [], []
    for energy in energies:
        for target, indices in ((energy, positive), (-energy, negative)):
            matches = np.flatnonzero(np.abs(plus.biases - target) <= tolerance)
            if len(matches) != 1:
                raise ValueError(
                    f"An unambiguous stored bias at {target:g} meV is required."
                )
            indices.append(int(matches[0]))
    spatial = plus.mask.copy()
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype.kind != "b" or mask.shape != spatial.shape:
            raise ValueError("mask must be a boolean array on the conductance grid.")
        spatial &= mask
    gp, gm = plus.conductance, minus.conductance
    dp, dm = gp[negative], gm[negative]
    valid_plus = np.isfinite(dp) & (dp > floor) & spatial
    valid_minus = np.isfinite(dm) & (dm > floor) & spatial
    common = valid_plus & valid_minus
    zp, zm = np.full(dp.shape, np.nan), np.full(dm.shape, np.nan)
    np.divide(gp[positive], dp, out=zp, where=common)
    np.divide(gm[positive], dm, out=zm, where=common)
    for index, (ip, im) in enumerate(zip(positive, negative)):
        if ip == im:
            zp[index, common[index]] = zm[index, common[index]] = 1.0
    xx, yy = np.meshgrid(plus.x, plus.y)
    positions = np.column_stack((xx.ravel(), yy.ravel()))
    if window is not None:
        window = np.asarray(window)
        if window.shape != spatial.shape:
            raise ValueError("window must have the same shape as the conductance grid.")
        window = window.ravel()
    fourier = fourier_reversal(
        zp.reshape(len(energies), -1),
        zm.reshape(len(energies), -1),
        positions,
        q_vectors,
        mask=common.reshape(len(energies), -1),
        window=window,
        origin=origin,
        background=background,
        normalization=normalization,
    )
    difference = np.where(spatial[None, :, :], gp - gm, np.nan)
    feedback = plus.metadata.get("setpoint_feedback")
    if feedback is None:
        feedback = (
            "recalculated_per_field"
            if plus.metadata.get("setpoint_bias_meV") is not None
            else "constant_height"
        )
    return ReversalResult(
        biases_meV=plus.biases.copy(),
        energies_meV=energies.copy(),
        conductance_difference=difference,
        z_plus=zp,
        z_minus=zm,
        ratio_mask=common,
        denominator_mask_plus=valid_plus,
        denominator_mask_minus=valid_minus,
        fourier=fourier,
        metadata={
            "ratio_definition": "g(+E)/g(-E), separately for each field",
            "difference_convention": "plus field minus minus field",
            "denominator_rule": "finite g(-E) strictly greater than absolute floor; no clipping",
            "denominator_floor": floor,
            "denominator_units": "relative_normal_state",
            "bias_matching": "stored bias; no interpolation",
            "bias_matching_tolerance_meV": tolerance,
            "positive_bias_indices": positive,
            "negative_bias_indices": negative,
            "zero_bias_identity": "Z(0)=1 wherever the denominator is valid",
            "registration": "identical stored Cartesian axes; no inferred rotation or shift",
            "setpoint_feedback": feedback,
            "plus_metadata": deepcopy(plus.metadata),
            "minus_metadata": deepcopy(minus.metadata),
        },
    )
