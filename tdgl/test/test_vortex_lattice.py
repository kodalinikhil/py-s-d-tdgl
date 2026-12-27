"""Magnetic space-group operators, vortex arrangement and reduced quadrature."""

import numpy as np
import pytest

from tdgl.bdg import (
    BdGProblem,
    MagneticField,
    PairingInteraction,
    PairingState,
    SelfConsistencyConfig,
    SquareModel,
    compute_thermal_conductance,
    evaluate,
    periodic_vortex_state,
    prescribed_state,
    solve,
    square_lattice,
    twist_grid,
)
from tdgl.bdg.hamiltonian import hamiltonian
from tdgl.bdg.results import code_identity
from tdgl.vortexlattice import (
    compose,
    magnetic_inversion,
    magnetic_translation,
    symmetry_group,
)
from tdgl.vortexlattice.convergence import (
    aligned_distance,
    contraction_spectrum,
    reference_outlier_report,
)
from tdgl.vortexlattice.geometry import (
    arrangement_coefficients,
    classify_vortex_lattice,
)
from tdgl.vortexlattice.quadrature import (
    reduced_evaluate,
    require_symmetric,
    twist_orbits,
)

CASES = [
    ((6, 6), 1, "singlet", dict(onsite=1.0, nearest=1.2, diagonal=0.7)),
    ((8, 4), -1, "singlet", dict(onsite=0.9, nearest=1.85)),
    ((4, 8), 1, "triplet_dz", dict(nearest=1.5)),
    ((8, 8), 2, "singlet", dict(nearest=1.3, diagonal=1.1)),
]


def _problem(shape, flux, sector, interaction, temperature=0.05):
    geometry = square_lattice(*shape)
    return BdGProblem(
        geometry,
        SquareModel(1.2, -1.5, 0.8, 0.2),
        PairingInteraction(geometry, pairing_sector=sector, **interaction),
        temperature=temperature,
        magnetic=MagneticField(flux),
    )


def _operations(problem):
    operations = [magnetic_translation(problem, steps) for steps in ((1, 0), (0, 1), (1, 1))]
    operations += [
        magnetic_inversion(problem, centre) for centre in ((0, 0), (1, 2), (1, 1), (3, 3))
    ]
    operations.append(compose(operations[0], operations[3]))
    operations.append(compose(operations[4], operations[2]))
    return operations


@pytest.mark.parametrize("shape,flux,sector,interaction", CASES)
def test_operators_conjugate_the_hamiltonian_and_commute_with_the_gap_equation(
    shape, flux, sector, interaction
):
    rng = np.random.default_rng(5)
    problem = _problem(shape, flux, sector, interaction)
    count = problem.interaction.n_bonds
    gap = 0.3 * (rng.normal(size=count) + 1j * rng.normal(size=count))
    twists = np.asarray(twist_grid(2)) + 0.21
    reference = evaluate(problem, gap, config=SelfConsistencyConfig(twists=twists))
    for operation in _operations(problem):
        twist = rng.normal(size=2)
        unitary = operation.bdg_operator(twist)
        image = hamiltonian(problem, operation.transform_gap(gap), operation.twist(twist))
        source = hamiltonian(problem, gap, twist)
        assert abs(unitary @ source @ unitary.conj().T - image).max() < 1e-13
        moved = evaluate(
            problem,
            operation.transform_gap(gap),
            config=SelfConsistencyConfig(twists=[operation.twist(t) for t in twists]),
        )
        np.testing.assert_allclose(
            moved["density"], operation.transform_sites(reference["density"]), atol=1e-13
        )
        np.testing.assert_allclose(
            moved["unconstrained_gap_update"],
            operation.transform_gap(reference["unconstrained_gap_update"]),
            atol=1e-13,
        )
        assert abs(moved["grand_potential"] - reference["grand_potential"]) < 1e-11


def test_half_cell_twist_shifts_and_group_order():
    problem = _problem((8, 8), 1, "singlet", dict(onsite=1.0))
    assert np.allclose(np.mod(magnetic_translation(problem, (1, 0)).twist_shift, 2 * np.pi), (0, np.pi))
    assert np.allclose(np.mod(magnetic_translation(problem, (1, 1)).twist_shift, 2 * np.pi), (np.pi, np.pi))
    group = symmetry_group(
        [magnetic_translation(problem, (1, 0)), magnetic_inversion(problem, (1, 2))]
    )
    assert len(group) == 4
    with pytest.raises(ValueError, match="commensurate"):
        magnetic_translation(_problem((7, 8), 1, "singlet", dict(onsite=1.0)), (1, 0))


@pytest.fixture(scope="module")
def vortex_states():
    geometry = square_lattice(8, 8)
    problem = BdGProblem(
        geometry,
        SquareModel(1.0, -1.5),
        PairingInteraction(geometry, onsite=3.2),
        temperature=0.05,
        magnetic=MagneticField(1),
    )
    config = SelfConsistencyConfig(
        max_iterations=200,
        mixing=0.7,
        mixing_method="anderson",
        twists=twist_grid(2),
        gap_atol=1e-12,
        gap_rtol=1e-11,
        density_tolerance=1e-10,
        energy_tolerance=1e-11,
    )
    states = {}
    for arrangement in ("chain", "square"):
        seed = periodic_vortex_state(
            problem, s=0.5, coefficients=arrangement_coefficients(problem, arrangement)
        )
        states[arrangement] = solve(problem, seed, config=config)
        assert states[arrangement].converged
    return problem, config, states


def test_default_seed_is_the_chain_arrangement(vortex_states):
    problem, _, _ = vortex_states
    default = periodic_vortex_state(problem, s=0.5)
    chain = periodic_vortex_state(
        problem, s=0.5, coefficients=arrangement_coefficients(problem, "chain")
    )
    np.testing.assert_array_equal(default.gap, chain.gap)


def test_relaxed_states_keep_their_seed_arrangement(vortex_states):
    problem, _, states = vortex_states
    chain = classify_vortex_lattice(problem, states["chain"].gap)
    square = classify_vortex_lattice(problem, states["square"].gap)
    assert chain["arrangement"] == "chain_x" and len(chain["cores"]) == 2
    assert np.allclose(chain["core_separation"]["fraction_of_cell"], (0.5, 0.0), atol=1e-6)
    assert square["arrangement"] == "square" and len(square["cores"]) == 2
    assert np.allclose(square["core_separation"]["fraction_of_cell"], (0.5, 0.5), atol=1e-6)
    assert np.isclose(
        square["core_separation"]["distance"] / chain["core_separation"]["distance"],
        np.sqrt(2),
        atol=1e-6,
    )
    # The two arrangements are different stationary states of one Hamiltonian.
    assert abs(states["chain"].energy - states["square"].energy) > 1e-6 * problem.n_sites


@pytest.mark.parametrize("arrangement,steps,centre", [("chain", (1, 0), (1, 2)), ("square", (1, 1), (1, 1))])
def test_equivalent_twists_and_reduced_quadrature(vortex_states, arrangement, steps, centre):
    problem, config, states = vortex_states
    state = states[arrangement]
    generators = [magnetic_translation(problem, steps), magnetic_inversion(problem, centre)]
    require_symmetric(generators, state.gap)
    twist = np.array([0.3, 0.7])
    for operation in generators:
        first = np.linalg.eigvalsh(hamiltonian(problem, state.gap, twist).toarray())
        second = np.linalg.eigvalsh(
            hamiltonian(problem, state.gap, operation.twist(twist)).toarray()
        )
        np.testing.assert_allclose(first, second, atol=1e-11)
    for twists in (twist_grid(4), np.asarray(twist_grid(4)) + np.pi / 4):
        settings = SelfConsistencyConfig(twists=twists)
        full = evaluate(problem, state.gap, config=settings)
        reduced = reduced_evaluate(problem, state.gap, generators, config=settings)
        assert reduced["twist_reduction"]["eigensolves"] <= 6
        np.testing.assert_allclose(reduced["gap_update"], full["gap_update"], atol=1e-11)
        np.testing.assert_allclose(reduced["density"], full["density"], atol=1e-11)
        assert abs(reduced["grand_potential"] - full["grand_potential"]) < 1e-10
    shifted = np.asarray(twist_grid(4)) + np.pi / 4
    orbits = twist_orbits(shifted, None, generators)
    assert len(orbits.representatives) == 4 and orbits.reduction_factor == 4
    biases = np.linspace(-0.3, 0.3, 13)
    fixed = prescribed_state(problem, PairingState(state.gap))
    full = compute_thermal_conductance(problem, fixed, biases, twists=shifted).ldos
    parts = [
        compute_thermal_conductance(problem, fixed, biases, twists=[twist]).ldos
        for twist in orbits.reduced_twists
    ]
    np.testing.assert_allclose(orbits.assemble_sites(parts), full, atol=1e-10)


def test_reduction_refuses_a_broken_symmetry(vortex_states):
    problem, _, states = vortex_states
    rng = np.random.default_rng(2)
    gap = states["chain"].gap
    noisy = gap + 1e-4 * (rng.normal(size=gap.shape) + 1j * rng.normal(size=gap.shape))
    generators = [magnetic_translation(problem, (1, 0))]
    with pytest.raises(ValueError, match="not invariant"):
        reduced_evaluate(problem, noisy, generators, config=SelfConsistencyConfig(twists=twist_grid(2)))
    assert classify_vortex_lattice(problem, noisy)["arrangement"] == "no_half_cell_symmetry"
    with pytest.raises(ValueError, match="not closed"):
        twist_orbits([(0.1, 0.2), (0.4, 0.5)], None, generators)


def test_contraction_spectrum_predicts_the_response_of_the_gap_map(vortex_states):
    problem, config, states = vortex_states
    state = states["chain"]
    spectrum = contraction_spectrum(problem, state.gap, config=config, count=5, step=1e-3)
    values = np.asarray(spectrum["eigenvalues"])
    # The global phase is an exact unit eigenvalue of the unmixed gap map.
    index = spectrum["global_phase_mode_index"]
    assert index is not None and abs(values[index] - 1) < 1e-5
    leading = spectrum["largest_nontrivial_eigenvalue"]
    assert leading == pytest.approx(np.delete(values, index)[0])
    assert spectrum["unstable"] == (leading > 1)
    # One application of the map multiplies a displacement along a mode by its
    # eigenvalue, so the residual is |1 - lambda| times the distance.
    position = [k for k in range(len(values)) if k != index][0]
    mode = spectrum["modes"][:, position]
    count = len(state.gap)
    direction = mode[:count] + 1j * mode[count:]
    size = 1e-5
    displaced = state.gap + size * direction
    update = evaluate(problem, displaced, config=config)["gap_update"]
    grown = np.max(np.abs(update - state.gap))
    assert grown == pytest.approx(leading * size, rel=2e-3)
    assert np.max(np.abs(update - displaced)) == pytest.approx(abs(leading - 1) * size, rel=2e-2)
    if leading < 1:
        assert spectrum["distance_per_unit_residual"] == pytest.approx(1 / (1 - leading))
    else:
        # A stationary state can be a saddle: on this strongly pinned small cell
        # the site-centred chain is one, and stationarity alone does not show it.
        assert spectrum["distance_per_unit_residual"] == float("inf")
        assert state.converged


def test_sector_restricted_spectrum_and_restart(vortex_states):
    problem, config, states = vortex_states
    gap = states["chain"].gap
    translation = magnetic_translation(problem, (1, 0))
    full = contraction_spectrum(problem, gap, config=config, count=5)
    saved = {}

    def keep(basis, alpha, beta):
        saved["state"] = ([v.copy() for v in basis], list(alpha), list(beta))

    partial = contraction_spectrum(
        problem, gap, config=config, count=2, sector=[(translation, -1)],
        max_steps=6, checkpoint=keep,
    )
    assert partial["lanczos_vectors"] == 6 and not partial["lanczos_converged"]
    odd = contraction_spectrum(
        problem, gap, config=config, count=2, sector=[(translation, -1)],
        resume=saved["state"],
    )
    # A slightly unconverged gap has a tiny odd component along the softest
    # odd mode; that must not be mistaken for the global phase.
    rough = gap + 1e-9 * (odd["modes"][: len(gap), 0] + 1j * odd["modes"][len(gap) :, 0])
    assert contraction_spectrum(
        problem, rough, config=config, count=2, sector=[(translation, -1)]
    )["global_phase_mode_index"] is None
    even = contraction_spectrum(
        problem, gap, config=config, count=2, sector=[(translation, 1)]
    )
    assert odd["lanczos_converged"] and even["lanczos_converged"]
    # The sliding instability is odd; the global phase lives in the even sector.
    assert odd["global_phase_mode_index"] is None
    assert even["global_phase_mode_index"] is not None
    assert odd["eigenvalues"][0] == pytest.approx(full["largest_nontrivial_eigenvalue"], abs=1e-5)
    merged = sorted(odd["eigenvalues"] + even["eigenvalues"], reverse=True)
    assert merged[:3] == pytest.approx(full["eigenvalues"][:3], abs=2e-5)


@pytest.mark.parametrize("characters", [(-1, 1), (-1, -1), (1, -1)])
def test_twist_reduced_sector_spectrum_matches_the_full_grid(vortex_states, characters):
    problem, config, states = vortex_states
    gap = states["chain"].gap
    sector = [
        (magnetic_translation(problem, (1, 0)), characters[0]),
        (magnetic_inversion(problem, (1, 2)), characters[1]),
    ]
    from dataclasses import replace

    shifted = replace(
        config, twists=np.asarray(twist_grid(4)) + np.pi / 4, twist_weights=None
    )
    full = contraction_spectrum(problem, gap, config=shifted, count=2, sector=sector)
    reduced = contraction_spectrum(
        problem, gap, config=shifted, count=2, sector=sector, reduce_twists=True
    )
    assert reduced["twists_per_evaluation"] == 4 and full["twists_per_evaluation"] == 16
    assert reduced["eigensolves"] * 4 == pytest.approx(full["eigensolves"], rel=0.5)
    assert reduced["eigenvalues"] == pytest.approx(full["eigenvalues"], abs=2e-6)
    with pytest.raises(ValueError, match="requires a symmetry sector"):
        contraction_spectrum(problem, gap, config=shifted, reduce_twists=True)
    # One generator alone still halves the twists.
    half = contraction_spectrum(
        problem, gap, config=shifted, count=1, sector=sector[:1], reduce_twists=True
    )
    assert half["twists_per_evaluation"] == 8


def test_spectrum_stops_on_request_and_resumes(vortex_states):
    problem, config, states = vortex_states
    gap = states["chain"].gap
    sector = [(magnetic_translation(problem, (1, 0)), -1)]
    saved, polls = {}, [0]

    def keep(basis, alpha, beta):
        saved["state"] = ([v.copy() for v in basis], list(alpha), list(beta))

    def stop():
        polls[0] += 1
        return len(saved["state"][1]) >= 4

    partial = contraction_spectrum(
        problem, gap, config=config, count=2, sector=sector, checkpoint=keep, should_stop=stop
    )
    assert partial["interrupted"] and partial["lanczos_vectors"] == 4
    final = contraction_spectrum(
        problem, gap, config=config, count=2, sector=sector, resume=saved["state"]
    )
    assert final["lanczos_converged"] and not final["interrupted"]
    assert final["eigenvalues"][0] == pytest.approx(1.1267, abs=1e-3)


def test_reference_outlier_report_on_recorded_delta_numbers():
    # Job 3568834: distances to the iteration-3 reference and between endpoints.
    report = reference_outlier_report(
        to_reference=dict(parent=3.2407194449127686e-07, a=3.233410935192375e-07, b=3.244930923653768e-07),
        pairwise={("parent", "a"): 9.044432106480538e-10, ("parent", "b"): 4.273878005285576e-10, ("a", "b"): 1.3107910416876427e-09},
        tolerance=1.01e-8,
    )
    assert report["endpoints_agree"] and not report["reference_within_tolerance"]
    assert report["reference_is_the_outlier"]
    assert report["reference_offset_over_endpoint_spread"] > 200
    assert report["implied_reference_distance"] == pytest.approx(3.24e-7, rel=0.01)


def test_package_leaves_the_numerical_core_identity_alone():
    import hashlib
    from pathlib import Path
    import subprocess
    import sys

    from tdgl.bdg import results

    files = sorted(Path(results.__file__).parent.glob("*.py"))
    expected = hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in files)).hexdigest()
    assert code_identity() == expected
    # Pinned tripwire (restored in review, 24 Nov 2026): any change to the
    # numerical core must update this literal deliberately, with new manifests.
    assert expected == "fcf934303355e0299bd99fc6e12090a8a488ff9dd845b43c27f0d4397d508f65"
    # This test module imports vortexlattice during collection. Check the
    # before/after import boundary in a fresh interpreter.
    output = subprocess.check_output(
        [sys.executable, "-c", "from tdgl.bdg.results import code_identity\n"
         "print(code_identity())\nimport tdgl.vortexlattice\nprint(code_identity())"],
        text=True,
    )
    assert output.splitlines() == [expected, expected]
