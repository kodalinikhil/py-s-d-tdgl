"""Normal-metal STM response of prescribed scalar band LDOS.

This measurement model cannot apply angular tunneling filters to LDOS that
has already been averaged over momentum. It does not introduce electronic
self-consistency or turn a gap-amplitude map into a quasiparticle spectrum.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional

import hashlib

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import expit, roots_legendre

from .result import ConductanceResult, SpectroscopyResult, _axis

KB_MEV_PER_K = 0.08617333262145


@dataclass(frozen=True)
class ProbeModel:
    """Normal-tip probe with constant tunneling weights.

    ``lockin_amplitude_meV`` is the PEAK modulation of bias energy eV
    (multiply an RMS amplitude by sqrt(2) before passing it here).
    ``band_weights`` contain normal band DOS times tunneling constants;
    their overall scale cancels. Omitted weights give equal band weights.
    A supplied mapping must name every input band, including zero weights.

    ``setpoint_bias_meV`` optionally rescales each spatial spectrum by
    ``abs(Vset) / abs(integral_0^Vset G_unmodulated(u) du)``. The integral
    uses thermally broadened, unmodulated conductance: the setpoint is a
    DC current, while lock-in modulation affects the measured derivative.
    This approximates a setpoint scan followed by spectra at fixed height;
    it does not model an active feedback loop at every measurement bias.
    """

    temperature_K: float = 0.0
    lockin_amplitude_meV: float = 0.0
    band_weights: Optional[Mapping[str, float]] = None
    setpoint_bias_meV: Optional[float] = None
    thermal_tail_tolerance: float = 1e-8
    integration_tolerance: float = 1e-8

    def __post_init__(self):
        for name in ("temperature_K", "lockin_amplitude_meV"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
            object.__setattr__(self, name, value)
        for name in ("thermal_tail_tolerance", "integration_tolerance"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must lie strictly between zero and one.")
            object.__setattr__(self, name, value)
        if self.setpoint_bias_meV is not None:
            value = float(self.setpoint_bias_meV)
            if not np.isfinite(value) or value == 0:
                raise ValueError("setpoint_bias_meV must be finite and nonzero.")
            object.__setattr__(self, "setpoint_bias_meV", value)
        if self.band_weights is not None:
            weights = {name: float(value) for name, value in self.band_weights.items()}
            invalid = any(
                not isinstance(name, str)
                or not name
                or not np.isfinite(value)
                or value < 0
                for name, value in weights.items()
            )
            if not weights or invalid or max(weights.values()) <= 0:
                raise ValueError("band_weights must be nonnegative with positive sum.")
            object.__setattr__(self, "band_weights", MappingProxyType(weights))


def _coverage(energies, biases, temperature, amplitude, tolerance):
    radius = amplitude
    if temperature > 0:
        radius += KB_MEV_PER_K * temperature * np.log((2 - tolerance) / tolerance)
    if not np.isfinite(radius):
        raise ValueError("Requested broadening support exceeds finite energy coverage.")
    low, high = np.min(biases) - radius, np.max(biases) + radius
    slack = 32 * np.finfo(float).eps * max(1, abs(low), abs(high))
    if energies[0] > low + slack or energies[-1] < high - slack:
        raise ValueError(
            "LDOS energy coverage is insufficient for the requested biases and "
            f"broadening: need at least [{low:.9g}, {high:.9g}] meV. "
            "Extend the spectral calculation; truncated tails are not renormalized."
        )


def _linear_kernel_weights(energies, biases, cdf, primitive_moment):
    """Integrate piecewise-linear input against a symmetric kernel exactly."""
    shifted = energies[None, :] - biases[:, None]
    # Use the reflected lower tail for positive energies rather than
    # subtracting two values rounded to one in a small upper tail.
    mass = np.where(
        shifted[:, :-1] >= 0,
        -np.diff(cdf(-shifted), axis=1),
        np.diff(cdf(shifted), axis=1),
    )
    moment = np.diff(primitive_moment(shifted), axis=1)
    right = (moment - shifted[:, :-1] * mass) / np.diff(energies)
    weights = np.zeros((len(biases), len(energies)))
    weights[:, :-1] += mass - right
    weights[:, 1:] += right
    return weights


def _thermal_weights(energies, biases, temperature):
    if temperature == 0:
        weights = np.zeros((len(biases), len(energies)))
        if len(energies) == 1:
            weights[:, 0] = 1
            return weights
        left = np.clip(
            np.searchsorted(energies, biases, side="right") - 1,
            0,
            len(energies) - 2,
        )
        fraction = (biases - energies[left]) / (energies[left + 1] - energies[left])
        rows = np.arange(len(biases))
        weights[rows, left] = 1 - fraction
        weights[rows, left + 1] = fraction
        return weights
    thermal = KB_MEV_PER_K * temperature

    def moment(x):
        absolute = np.abs(x)
        return -absolute * expit(-absolute / thermal) - thermal * np.log1p(
            np.exp(-absolute / thermal)
        )

    return _linear_kernel_weights(
        energies,
        biases,
        lambda x: expit(x / thermal),
        moment,
    )


def _lockin_weights(energies, biases, amplitude):
    def cdf(x):
        z = np.clip(x / amplitude, -1, 1)
        return 0.5 + (np.arcsin(z) + z * np.sqrt(np.maximum(0, 1 - z * z))) / np.pi

    def moment(x):
        z = np.clip(x / amplitude, -1, 1)
        return -2 * amplitude / (3 * np.pi) * np.maximum(0, 1 - z * z) ** 1.5

    return _linear_kernel_weights(energies, biases, cdf, moment)


def _spectral_weights(energies, biases, temperature, amplitude, tolerance):
    if amplitude == 0:
        return _thermal_weights(energies, biases, temperature)
    if temperature == 0:
        return _lockin_weights(energies, biases, amplitude)
    previous = None
    # In angular coordinates the semicircle measure is smooth at its ends:
    # K(t) dt = (2/pi) sin(theta)^2 dtheta, t=A cos(theta).
    for count in (16, 32, 64, 128, 256, 512, 1024, 2048):
        points, quadrature = roots_legendre(count)
        angles = (points + 1) * np.pi / 2
        quadrature = quadrature * np.sin(angles) ** 2
        weights = np.zeros((len(biases), len(energies)))
        for angle, weight in zip(angles, quadrature):
            weights += weight * _thermal_weights(
                energies, biases + amplitude * np.cos(angle), temperature
            )
        if (
            previous is not None
            and np.max(np.sum(np.abs(weights - previous), axis=1)) < tolerance
        ):
            return weights
        previous = weights
    raise ValueError(
        "Thermal/lock-in quadrature did not converge to integration_tolerance."
    )


def simulate_stm(
    result: SpectroscopyResult,
    biases_meV,
    probe: Optional[ProbeModel] = None,
    *,
    setpoint_reference: Optional[SpectroscopyResult] = None,
):
    """Convolve normalized scalar LDOS into approximate STM conductance.

    The unmodulated result is ``sum_b w_b integral N_b(E) (-f'(E-eV)) dE
    / sum_b w_b``. The modulation kernel is the normalized semicircle
    ``2 sqrt(A^2-u^2)/(pi A^2)`` on ``[-A,A]``. Piecewise-linear LDOS
    interpolation is used, including at zero temperature. Missing spectral
    support raises an error rather than extrapolating or renormalizing tails.
    """
    # Reusing the same reference for both fields holds the feedback height fixed.
    probe = ProbeModel() if probe is None else probe
    if setpoint_reference is not None:
        if probe.setpoint_bias_meV is None:
            raise ValueError("A held-fixed reference requires setpoint_bias_meV.")
        if any(
            not np.array_equal(getattr(result, key), getattr(setpoint_reference, key))
            for key in ("x", "y", "mask")
        ) or set(result.band_ldos) != set(setpoint_reference.band_ldos):
            raise ValueError(
                "Setpoint reference must use identical spatial axes, mask and bands."
            )
        for key in (
            "energy_scale_meV",
            "normal_reference_dos_per_meV",
            "coordinate_units",
            "spin_convention",
        ):
            if result.metadata.get(key) != setpoint_reference.metadata.get(key):
                raise ValueError(f"Setpoint reference uses a different {key}.")
    reference = result if setpoint_reference is None else setpoint_reference
    reference_id = None
    if setpoint_reference is not None:
        digest = hashlib.sha256()
        for values in [reference.energies, reference.x, reference.y, reference.mask] + [
            reference.band_ldos[k] for k in sorted(reference.band_ldos)
        ]:
            digest.update(np.asarray(values).tobytes())
        reference_id = digest.hexdigest()
    biases = _axis(biases_meV, "biases_meV")
    names = list(result.band_ldos)
    weights = (
        dict(probe.band_weights)
        if probe.band_weights is not None
        else {name: 1.0 for name in names}
    )
    if set(weights) != set(names):
        raise ValueError(
            "band_weights must name exactly the bands in the spectroscopy result."
        )
    # Avoid overflow when the overall, physically irrelevant weight scale is large.
    weight_scale = max(weights.values())
    normalized = {name: value / weight_scale for name, value in weights.items()}
    total = sum(normalized.values())
    normalized = {name: value / total for name, value in normalized.items()}
    ldos = sum(
        normalized[name] * result.band_ldos[name][:, result.mask] for name in names
    )
    _coverage(
        result.energies,
        biases,
        probe.temperature_K,
        probe.lockin_amplitude_meV,
        probe.thermal_tail_tolerance,
    )
    kernel = _spectral_weights(
        result.energies,
        biases,
        probe.temperature_K,
        probe.lockin_amplitude_meV,
        probe.integration_tolerance,
    )
    interior = kernel @ ldos
    if probe.setpoint_bias_meV is not None:
        lower, upper = sorted((0.0, probe.setpoint_bias_meV))
        reference_ldos = sum(
            normalized[name] * reference.band_ldos[name][:, reference.mask]
            for name in names
        )
        _coverage(
            reference.energies,
            np.array([lower, upper]),
            probe.temperature_K,
            0.0,
            probe.thermal_tail_tolerance,
        )
        integration, _, info = quad_vec(
            lambda voltage: _thermal_weights(
                reference.energies, np.array([voltage]), probe.temperature_K
            )[0],
            lower,
            upper,
            epsabs=probe.integration_tolerance * (upper - lower),
            epsrel=probe.integration_tolerance,
            points=reference.energies[
                (reference.energies > lower) & (reference.energies < upper)
            ],
            norm="max",
            full_output=True,
        )
        if not info.success:
            raise ValueError("Setpoint-current integration did not converge.")
        current = integration @ reference_ldos
        if np.any(current <= 0) or not np.all(np.isfinite(current)):
            raise ValueError(
                "Setpoint current must be positive in magnitude at every sample point."
            )
        interior *= (upper - lower) / current
    conductance = np.full((len(biases), len(result.y), len(result.x)), np.nan)
    conductance[:, result.mask] = interior
    metadata = {
        "bias_energy_units": "meV",
        "conductance_units": "relative_normal_state",
        "temperature_K": probe.temperature_K,
        "lockin_amplitude_meV": probe.lockin_amplitude_meV,
        "lockin_amplitude_convention": "peak_bias_energy",
        "band_weights": weights,
        "normalized_band_weights": normalized,
        "tip_model": "normal_metal_constant_DOS",
        "measurement_mode": (
            "setpoint_normalized"
            if probe.setpoint_bias_meV is not None
            else "constant_height"
        ),
        "setpoint_bias_meV": probe.setpoint_bias_meV,
        "setpoint_feedback": (
            "held_fixed"
            if setpoint_reference is not None
            else (
                "constant_height"
                if probe.setpoint_bias_meV is None
                else "recalculated_per_field"
            )
        ),
        "setpoint_reference_id": reference_id,
        "setpoint_current_model": "integral of thermally broadened unmodulated conductance",
        "thermal_tail_tolerance": probe.thermal_tail_tolerance,
        "integration_tolerance": probe.integration_tolerance,
        "spectral_interpolation": "piecewise_linear",
        "source_metadata": result.metadata.copy(),
    }
    return ConductanceResult(
        biases=biases,
        conductance=conductance,
        metadata=metadata,
        x=result.x,
        y=result.y,
        mask=result.mask,
    )
