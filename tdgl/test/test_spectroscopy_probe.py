"""Physical normalization, sampling and persistence checks for STM spectra."""

import numpy as np
import pytest
from scipy.integrate import quad

from tdgl.spectroscopy.probe import KB_MEV_PER_K, ProbeModel, simulate_stm
from tdgl.spectroscopy.result import ConductanceResult, SpectroscopyResult


def spectrum(energies, values=None, second=None):
    energies = np.asarray(energies, dtype=float)
    values = np.ones_like(energies) if values is None else np.asarray(values)
    bands = {
        "main": np.broadcast_to(values[:, None, None], (len(energies), 2, 2)).copy()
    }
    if second is not None:
        bands["second"] = np.broadcast_to(
            np.asarray(second)[:, None, None], (len(energies), 2, 2)
        ).copy()
    return SpectroscopyResult(
        x=[0, 1],
        y=[0, 1],
        energies=energies,
        band_ldos=bands,
        mask=np.array([[True, True], [True, False]]),
        metadata={"coordinate_units": "um"},
    )


@pytest.mark.parametrize("temperature,amplitude", [(0, 0), (2, 0), (0, 0.7), (2, 0.7)])
def test_normal_state_stays_one(temperature, amplitude):
    result = spectrum([-10, -3, -1, 0, 0.3, 2, 10])
    response = simulate_stm(
        result,
        [-1, 0, 1],
        ProbeModel(temperature_K=temperature, lockin_amplitude_meV=amplitude),
    )
    np.testing.assert_allclose(response.conductance[:, result.mask], 1, atol=1e-8)
    assert np.all(np.isnan(response.conductance[:, ~result.mask]))
    assert response.metadata["conductance_units"] == "relative_normal_state"


def test_zero_temperature_irregular_linear_interpolation():
    result = spectrum([-2, -0.3, 0.2, 1, 3], [0.2, 0.4, 2, 0.7, 1.3])
    biases = [-2, -1, 0, 0.2, 2, 3]
    response = simulate_stm(result, biases)
    expected = np.interp(biases, result.energies, [0.2, 0.4, 2, 0.7, 1.3])
    np.testing.assert_allclose(response.conductance[:, 0, 0], expected)
    np.testing.assert_array_equal(response.biases_meV, biases)


def test_single_energy_exact_zero_temperature():
    response = simulate_stm(spectrum([0], [2]), [0])
    assert response.conductance[0, 0, 0] == 2
    with pytest.raises(ValueError, match="coverage"):
        simulate_stm(spectrum([0]), [0.01])


def test_band_weights_include_normal_dos_and_tunneling():
    result = spectrum([-1, 0, 1], [1, 2, 3], [3, 2, 1])
    response = simulate_stm(
        result, [-1, 0, 1], ProbeModel(band_weights={"main": 3, "second": 1})
    )
    np.testing.assert_allclose(response.conductance[:, 0, 0], [1.5, 2, 2.5])
    scaled = simulate_stm(
        result,
        [-1, 0, 1],
        ProbeModel(band_weights={"main": 3e200, "second": 1e200}),
    )
    np.testing.assert_allclose(response.conductance, scaled.conductance)
    with pytest.raises(ValueError, match="exactly"):
        simulate_stm(result, [0], ProbeModel(band_weights={"main": 1}))


def test_thermal_and_modulation_quadratic_moments():
    energies = np.linspace(-10, 10, 2001)
    temperature, amplitude = 1.5, 0.4
    biases = np.array([-1.0, 0.0, 1.0])
    result = spectrum(energies, 1 + energies**2)
    response = simulate_stm(
        result,
        biases,
        ProbeModel(temperature_K=temperature, lockin_amplitude_meV=amplitude),
    )
    expected = (
        1 + biases**2 + (np.pi * KB_MEV_PER_K * temperature) ** 2 / 3 + amplitude**2 / 4
    )
    # Linear interpolation of a quadratic adds at most grid_spacing^2 / 4.
    np.testing.assert_allclose(
        response.conductance[:, 0, 0], expected, atol=2.6e-5, rtol=0
    )


def test_lockin_exact_piecewise_linear_against_independent_quadrature():
    energies = np.array([-2, -0.4, 0, 0.1, 0.8, 2])
    values = np.array([1, 0.5, 3, 1.8, 0.2, 1])
    amplitude = 0.6
    biases = [-0.2, 0, 0.4]
    response = simulate_stm(
        spectrum(energies, values),
        biases,
        ProbeModel(lockin_amplitude_meV=amplitude),
    )
    expected = []
    for bias in biases:
        integral, _ = quad(
            lambda energy: (
                np.interp(energy, energies, values)
                * 2
                * np.sqrt(max(0, amplitude**2 - (energy - bias) ** 2))
                / (np.pi * amplitude**2)
            ),
            bias - amplitude,
            bias + amplitude,
            points=energies[
                (energies > bias - amplitude) & (energies < bias + amplitude)
            ],
            epsabs=1e-10,
        )
        expected.append(integral)
    np.testing.assert_allclose(response.conductance[:, 0, 0], expected, atol=1e-9)


@pytest.mark.parametrize("setpoint,denominator", [(1, 1.1), (-1, 0.9)])
def test_setpoint_current_both_bias_polarities(setpoint, denominator):
    energies = np.linspace(-2, 2, 11)
    biases = np.array([-0.5, 0, 0.5])
    response = simulate_stm(
        spectrum(energies, 1 + 0.2 * energies),
        biases,
        ProbeModel(setpoint_bias_meV=setpoint),
    )
    np.testing.assert_allclose(
        response.conductance[:, 0, 0], (1 + 0.2 * biases) / denominator
    )
    assert response.metadata["measurement_mode"] == "setpoint_normalized"


def test_setpoint_uses_dc_current_before_lockin():
    energies = np.linspace(-3, 3, 1201)
    amplitude = 0.6
    biases = np.array([-0.5, 0, 0.5])
    response = simulate_stm(
        spectrum(energies, 1 + energies**2),
        biases,
        ProbeModel(setpoint_bias_meV=1, lockin_amplitude_meV=amplitude),
    )
    expected = (1 + biases**2 + amplitude**2 / 4) / (1 + 1 / 3)
    np.testing.assert_allclose(response.conductance[:, 0, 0], expected, atol=1e-5)


def test_setpoint_zero_current_rejected():
    with pytest.raises(ValueError, match="Setpoint current"):
        simulate_stm(
            spectrum([-1, 0, 1], [0, 0, 0]), [0], ProbeModel(setpoint_bias_meV=1)
        )


@pytest.mark.parametrize(
    "probe,biases",
    [
        (ProbeModel(), [-1.1]),
        (ProbeModel(temperature_K=1), [0]),
        (ProbeModel(lockin_amplitude_meV=0.5), [0.6]),
        (ProbeModel(setpoint_bias_meV=2), [0]),
    ],
)
def test_missing_energy_support_is_not_hidden(probe, biases):
    with pytest.raises(ValueError, match="coverage.*insufficient"):
        simulate_stm(spectrum([-1, 0, 1]), biases, probe)


def test_hdf5_roundtrip_and_exclusive_write(tmp_path):
    result = spectrum([-1, 0, 1], [0, 2, 1])
    result.band_ldos["name/with/slashes"] = result.band_ldos.pop("main")
    path = result.save(tmp_path / "spectra.h5")
    loaded = SpectroscopyResult.load(path)
    for name in ("x", "y", "energies", "mask"):
        np.testing.assert_array_equal(getattr(result, name), getattr(loaded, name))
    np.testing.assert_allclose(
        result.band_ldos["name/with/slashes"],
        loaded.band_ldos["name/with/slashes"],
    )
    assert loaded.metadata == result.metadata
    with pytest.raises(FileExistsError):
        result.save(path)
    result.save(path, overwrite=True)


@pytest.mark.parametrize("energies", [[0, 0], [1, 0], [0, np.nan]])
def test_invalid_spectral_energy_axes(energies):
    with pytest.raises(ValueError, match="strictly increasing"):
        spectrum(energies)


def test_ldos_validation_and_masked_nan():
    with pytest.raises(ValueError, match="negative"):
        spectrum([-1, 0, 1], [1, -1e-5, 1])
    with pytest.raises(ValueError, match="nonfinite"):
        spectrum([-1, 0, 1], [1, np.nan, 1])
    result = spectrum([-1, 0, 1], [1, -1e-12, 1])
    assert result.band_ldos["main"][1, 0, 0] == 0
    assert np.all(np.isnan(result.band_ldos["main"][:, ~result.mask]))


@pytest.mark.parametrize(
    "options",
    [
        {"temperature_K": -1},
        {"lockin_amplitude_meV": np.nan},
        {"setpoint_bias_meV": 0},
        {"band_weights": {"main": -1}},
        {"band_weights": {"main": 0}},
        {"thermal_tail_tolerance": 1},
    ],
)
def test_invalid_probe_settings(options):
    with pytest.raises(ValueError):
        ProbeModel(**options)


def test_band_weights_are_copied_and_immutable():
    weights = {"main": 1}
    probe = ProbeModel(band_weights=weights)
    weights["main"] = -1
    assert probe.band_weights["main"] == 1
    with pytest.raises(TypeError):
        probe.band_weights["main"] = 2


def test_conductance_artifact_roundtrip(tmp_path):
    source = spectrum(np.linspace(-5, 5, 31))
    result = simulate_stm(
        source,
        [-1, 0, 1],
        ProbeModel(temperature_K=1, lockin_amplitude_meV=0.1, setpoint_bias_meV=2),
    )
    path = result.save(tmp_path / "conductance.h5")
    loaded = ConductanceResult.load(path)
    for name in ("x", "y", "mask", "biases", "conductance"):
        np.testing.assert_array_equal(getattr(result, name), getattr(loaded, name))
    assert loaded.metadata == result.metadata
    assert np.all(np.isnan(loaded.conductance[:, ~loaded.mask]))
    np.testing.assert_allclose(loaded.conductance[:, loaded.mask], 1, atol=1e-8)
    with pytest.raises(FileExistsError):
        result.save(path)
    result.save(path, overwrite=True)
    with pytest.raises(ValueError, match="spectroscopy result"):
        SpectroscopyResult.load(path)


def test_conductance_requires_spatial_coordinates_for_persistence(tmp_path):
    result = ConductanceResult([0], np.ones((1, 2, 3)))
    with pytest.raises(ValueError, match="coordinates"):
        result.save(tmp_path / "missing-coordinates.h5")
    assert not (tmp_path / "missing-coordinates.h5").exists()


def test_conductance_validation_respects_physical_mask():
    mask = np.array([[True, False]])
    result = ConductanceResult([0], [[[1, np.inf]]], x=[0, 1], y=[0], mask=mask)
    assert np.isnan(result.conductance[0, 0, 1])
    with pytest.raises(ValueError, match="nonfinite"):
        ConductanceResult([0], [[[np.nan, 1]]], mask=mask)
    with pytest.raises(ValueError, match="do not match"):
        ConductanceResult([0], np.ones((1, 1, 2)), x=[0], y=[0])
    with pytest.raises(ValueError, match="strictly increasing"):
        ConductanceResult([1, 0], np.ones((2, 1, 1)))
