"""Independent projection, Fourier and complete measurement-pipeline controls."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from tdgl.bdg.results import LatticeSpectra
from tdgl.spectroscopy.probe import ProbeModel, simulate_stm
from tdgl.spectroscopy.result import ConductanceResult, SpectroscopyResult
from tdgl.spectroscopy.reversal import (
    conductance_reversal,
    fourier_reversal,
    site_fourier,
)
from tdgl.spectroscopy.tunneling import (
    project_cells,
    project_groups,
    project_sites,
    project_to_tip_grid,
)


def raw_spectra(uniform=False):
    energies = np.linspace(-5, 5, 101)
    positions = np.array([[0, 0], [0.5, 0], [0.25, 0.4], [1, 0], [1.5, 0], [1.25, 0.4]])
    shape = 1 + 0.2 * energies + 0.1 * energies**2
    spatial = np.ones(6) if uniform else np.arange(1, 7)
    return LatticeSpectra(
        positions=positions,
        sublattices=np.tile(["A", "B", "C"], 2),
        cells=np.repeat([[0, 0], [1, 0]], 3, axis=0),
        energies=energies,
        ldos=shape[:, None] * spatial[None, :],
        metadata={"energy_units": "t", "length_units": "a", "hopping": 1},
    )


def test_observation_site_sublattice_and_cell_conservation():
    spectra = raw_spectra()
    before = spectra.ldos.copy()
    site = project_sites(spectra, sublattice="B")
    np.testing.assert_array_equal(site.ldos, before[:, [1, 4]])
    np.testing.assert_array_equal(site.positions, spectra.positions[[1, 4]])
    assert site.site_groups == ((1,), (4,))
    summed, mean = [project_cells(spectra, reduction=kind) for kind in ("sum", "mean")]
    np.testing.assert_allclose(summed.ldos.sum(axis=1), spectra.ldos.sum(axis=1))
    np.testing.assert_allclose(summed.ldos, 3 * mean.ldos)
    np.testing.assert_array_equal(
        project_cells(spectra, sublattice="B").ldos, site.ldos
    )
    np.testing.assert_array_equal(spectra.ldos, before)
    np.testing.assert_array_equal(summed.metadata["cell_ids"], [[0, 0], [1, 0]])


def test_explicit_hexagon_groups_and_validation():
    spectra = raw_spectra()
    result = project_groups(spectra, [[0, 1, 2, 3, 4, 5]], label="declared_hexagon")
    np.testing.assert_allclose(result.ldos[:, 0], spectra.ldos.mean(axis=1))
    np.testing.assert_allclose(result.positions[0], spectra.positions.mean(axis=0))
    assert result.metadata["observation"] == "declared_hexagon"
    for bad in ([[0, 0]], [[-1]], [[6]], [[0.5]], [[]]):
        with pytest.raises(ValueError, match="group"):
            project_groups(spectra, bad)
    with pytest.raises(ValueError, match="sublattice"):
        project_sites(spectra, sublattice="missing")


@pytest.mark.parametrize(
    "kernel,width", [("nearest", None), ("gaussian", 0.3), ("gaussian", 1e-5)]
)
def test_uniform_tip_projection_energy_measure_and_one_coupled_channel(kernel, width):
    spectra = raw_spectra(uniform=True)
    original = spectra.ldos.copy()
    result = project_to_tip_grid(
        project_cells(spectra),
        [-0.2, 0.7, 1.9],
        [-0.1, 0.2, 1.0],
        energy_scale_meV=2,
        reference_dos_per_meV=0.5,
        kernel=kernel,
        width=width,
    )
    assert set(result.band_ldos) == {"lattice"}
    np.testing.assert_allclose(
        result.band_ldos["lattice"],
        np.broadcast_to(original[:, 0, None, None], (101, 3, 3)),
    )
    np.testing.assert_array_equal(result.energies, 2 * spectra.energies)
    # Undo only the documented normal DOS division: the energy integral is invariant.
    np.testing.assert_allclose(
        trapezoid(result.band_ldos["lattice"][:, 0, 0] * 0.5, result.energies),
        trapezoid(spectra.ldos[:, 0], spectra.energies),
    )
    np.testing.assert_array_equal(spectra.ldos, original)


def test_tip_projection_uses_declared_kernel_and_masks(tmp_path):
    spectra = raw_spectra()
    mask = np.array([[True, False]])
    nearest = project_to_tip_grid(
        spectra,
        [0.5, 0.8],
        [0],
        energy_scale_meV=1,
        reference_dos_per_meV=1,
        mask=mask,
    )
    np.testing.assert_array_equal(
        nearest.band_ldos["lattice"][:, 0, 0], spectra.ldos[:, 1]
    )
    assert np.all(np.isnan(nearest.band_ldos["lattice"][:, 0, 1]))
    restored = SpectroscopyResult.load(nearest.save(tmp_path / "tip.h5"))
    np.testing.assert_array_equal(
        restored.band_ldos["lattice"], nearest.band_ldos["lattice"]
    )
    assert restored.metadata["projection"]["kernel"] == "nearest"
    for reference in (0, -1, np.nan):
        with pytest.raises(ValueError, match="reference_dos"):
            project_to_tip_grid(
                spectra, [0], [0], energy_scale_meV=1, reference_dos_per_meV=reference
            )
    with pytest.raises(ValueError, match="width"):
        project_to_tip_grid(
            spectra,
            [0],
            [0],
            energy_scale_meV=1,
            reference_dos_per_meV=1,
            kernel="gaussian",
        )


def test_fourier_operations_do_not_commute_with_amplitudes():
    # Nonnegative maps with a sign-flipped harmonic have equal amplitudes.
    positions = np.column_stack((np.arange(4), np.zeros(4)))
    plus, minus = 2 + np.array([1, 0, -1, 0]), 2 - np.array([1, 0, -1, 0])
    q = [[0, 0], [np.pi / 2, 0]]
    result = fourier_reversal(plus, minus, positions, q)
    np.testing.assert_allclose(result.signed_amplitude_difference, 0, atol=1e-15)
    np.testing.assert_allclose(result.magnitude_of_difference, [0, 1], atol=1e-15)
    direct = site_fourier(plus - minus, positions, q)
    np.testing.assert_allclose(result.complex_difference, direct, atol=1e-15)
    swapped = fourier_reversal(minus, plus, positions, q)
    np.testing.assert_allclose(swapped.complex_difference, -result.complex_difference)
    np.testing.assert_allclose(
        swapped.magnitude_of_difference, result.magnitude_of_difference
    )
    # Equal Fourier magnitudes can also hide a genuinely complex phase difference.
    shifted = fourier_reversal(plus, np.roll(plus, 1), positions, q)
    assert abs(shifted.complex_difference[1].imag) > 0.4
    assert abs(shifted.signed_amplitude_difference[1]) < 1e-15


def test_site_fourier_preserves_sublattice_phases_and_physical_origin():
    positions = np.array([[0, 0], [0.5, 0]])
    q = np.array([[0, 0], [np.pi, 0]])
    transformed = site_fourier([1, 1], positions, q, normalization="sum")
    np.testing.assert_allclose(transformed, [2, 1 - 1j], atol=1e-15)
    origin = [0.25, 0.7]
    moved = site_fourier([1, 1], positions, q, normalization="sum", origin=origin)
    np.testing.assert_allclose(moved, transformed * np.exp(1j * (q @ origin)))


def test_cartesian_fourier_matches_fft_and_common_background_window():
    x, y = np.arange(4) * 0.7 + 0.2, np.arange(3) * 0.8 - 0.3
    xx, yy = np.meshgrid(x, y)
    positions = np.column_stack((xx.ravel(), yy.ravel()))
    qx, qy = np.meshgrid(
        2 * np.pi * np.fft.fftfreq(4, 0.7), 2 * np.pi * np.fft.fftfreq(3, 0.8)
    )
    q = np.stack((qx, qy), axis=-1)
    values = np.random.default_rng(3).normal(size=(3, 4))
    transformed = site_fourier(values.ravel(), positions, q, origin=(x[0], y[0]))
    np.testing.assert_allclose(
        transformed, np.fft.fft2(values, norm="forward"), atol=1e-15
    )
    mask = np.arange(12) != 3
    window = np.linspace(0.2, 1, 12)
    result = fourier_reversal(
        values.ravel(),
        values.ravel() + 3,
        positions,
        q,
        mask=mask,
        window=window,
        background="mean",
    )
    np.testing.assert_allclose(result.complex_difference, 0, atol=2e-15)
    np.testing.assert_array_equal(result.mask, mask)
    np.testing.assert_array_equal(result.window, window)


def conductance(values, x=(0, 1, 2), metadata=None):
    return ConductanceResult(
        biases=[-1, 0, 1],
        conductance=np.asarray(values, float)[:, None, :],
        x=x,
        y=[0],
        metadata={} if metadata is None else metadata,
    )


def test_denominator_masks_are_common_and_zero_bias_is_identity():
    plus = conductance([[1, 0, 1], [2, 0, 4], [3, 9, 5]])
    minus = conductance([[2, 1, 1e-14], [1, 2, 3], [4, 7, 1]])
    result = conductance_reversal(
        plus, minus, [0, 1], [[0, 0], [np.pi, 0]], denominator_floor=1e-10
    )
    np.testing.assert_array_equal(
        result.ratio_mask, [[[True, False, True]], [[True, False, False]]]
    )
    np.testing.assert_array_equal(result.z_plus[0, 0, [0, 2]], [1, 1])
    np.testing.assert_array_equal(result.z_minus[0, 0, [0, 2]], [1, 1])
    assert np.isnan(result.z_minus[1, 0, 2])
    assert result.denominator_mask_plus[1, 0, 2]
    assert not result.denominator_mask_minus[1, 0, 2]
    np.testing.assert_allclose(result.fourier.complex_difference[0], 0)
    np.testing.assert_allclose(result.fourier.complex_difference[1], [1, 1])
    assert result.metadata["denominator_floor"] == 1e-10


def test_empty_denominator_mask_is_nan_not_a_false_null():
    plus = conductance([[0, 0, 0], [0, 0, 0], [1, 1, 1]])
    result = conductance_reversal(plus, plus, [0, 1], [[0, 0]])
    assert not np.any(result.ratio_mask)
    assert np.all(np.isnan(result.fourier.complex_difference))
    assert np.all(np.isnan(result.z_plus))


def test_reversal_rejects_unregistered_data_and_different_normalization():
    plus = conductance(np.ones((3, 3)))
    minus = conductance(np.ones((3, 3)), x=(1, 2, 3))
    with pytest.raises(ValueError, match="identical x"):
        conductance_reversal(plus, minus, [1], [[0, 0]])
    with pytest.raises(ValueError, match="stored bias"):
        conductance_reversal(plus, plus, [0.2], [[0, 0]])
    plus.metadata["source_metadata"] = {"normal_reference_dos_per_meV": 1}
    minus = conductance(
        np.ones((3, 3)),
        metadata={"source_metadata": {"normal_reference_dos_per_meV": 2}},
    )
    with pytest.raises(ValueError, match="normal_reference"):
        conductance_reversal(plus, minus, [1], [[0, 0]])


@pytest.mark.parametrize("setpoint", [None, 2.0])
def test_exact_spectral_null_survives_projection_thermal_lockin_and_setpoint(setpoint):
    spectra = raw_spectra()
    # Identical raw site spectra are the time-reversal spectral null. Preserve
    # its strongly asymmetric energy and spatial dependence throughout STM.
    copies = [
        LatticeSpectra(
            spectra.positions,
            spectra.sublattices,
            spectra.cells,
            spectra.energies,
            spectra.ldos,
            spectra.metadata,
        )
        for _ in range(2)
    ]
    images = [
        project_to_tip_grid(
            s,
            [0.1, 0.5, 0.9],
            [-0.2, 0.3],
            kernel="gaussian",
            width=0.2,
            energy_scale_meV=2,
            reference_dos_per_meV=0.4,
        )
        for s in copies
    ]
    probe = ProbeModel(
        temperature_K=1.3, lockin_amplitude_meV=0.1, setpoint_bias_meV=setpoint
    )
    measured = [simulate_stm(image, [-1, 0, 1], probe) for image in images]
    result = conductance_reversal(
        *measured,
        [0, 1],
        [[0, 0], [1.3, 0.7]],
        window=np.array([[1, 0.8, 0.7], [0.6, 0.5, 0.2]]),
        origin=(0.2, -0.1)
    )
    np.testing.assert_array_equal(result.conductance_difference, 0)
    np.testing.assert_array_equal(result.fourier.complex_difference, 0)
    np.testing.assert_array_equal(result.fourier.signed_amplitude_difference, 0)
    np.testing.assert_array_equal(result.fourier.magnitude_of_difference, 0)
    assert result.metadata["setpoint_feedback"] == (
        "constant_height" if setpoint is None else "recalculated_per_field"
    )


def test_magnetic_kagome_time_reversal_null_through_complete_probe():
    from tdgl.bdg import (
        BdGProblem,
        KagomeModel,
        MagneticField,
        PairingInteraction,
        SelfConsistencyConfig,
        compute_spectra,
        kagome_lattice,
        prescribed_state,
        time_reversal,
        uniform_state,
    )

    geometry = kagome_lattice(2, 2)
    problem = BdGProblem(
        geometry,
        KagomeModel(chemical_potential=-0.3),
        PairingInteraction(geometry, onsite=1, nearest=1),
        magnetic=MagneticField(flux=1),
        disorder=np.random.default_rng(17).normal(scale=0.2, size=geometry.n_sites),
    )
    initial = uniform_state(problem, s=0.2, d1=0.15j, d2=0.11)
    partner_problem, partner_initial = time_reversal(problem, initial)
    twists = np.array([[0.2, -0.4], [0.7, 0.1]])
    weights = [0.3, 0.7]
    spectra = []
    for current, seed, sampling in (
        (problem, initial, twists),
        (partner_problem, partner_initial, -twists),
    ):
        state = prescribed_state(
            current,
            seed,
            config=SelfConsistencyConfig(twists=sampling, twist_weights=weights),
        )
        spectra.append(
            compute_spectra(
                current,
                state,
                np.linspace(-5, 5, 301),
                0.08,
                twists=sampling,
                weights=weights,
            )
        )
    np.testing.assert_allclose(spectra[0].ldos, spectra[1].ldos, rtol=0, atol=2e-12)
    images = [
        project_to_tip_grid(
            raw,
            [0, 0.5, 1],
            [0, 0.5],
            energy_scale_meV=2,
            reference_dos_per_meV=0.3,
            kernel="gaussian",
            width=0.2,
        )
        for raw in spectra
    ]
    measured = [
        simulate_stm(
            image,
            [-1, 0, 1],
            ProbeModel(
                temperature_K=1.2, lockin_amplitude_meV=0.1, setpoint_bias_meV=2
            ),
        )
        for image in images
    ]
    result = conductance_reversal(*measured, [0, 1], [[0, 0], [1, 0.7], [0.3, 1.2]])
    np.testing.assert_allclose(result.conductance_difference, 0, rtol=0, atol=2e-11)
    np.testing.assert_allclose(result.z_plus, result.z_minus, rtol=0, atol=2e-11)
    np.testing.assert_allclose(result.fourier.complex_difference, 0, rtol=0, atol=2e-11)
