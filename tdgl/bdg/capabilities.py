"""Microscopic support is distinct from convergence or material calibration."""


def bdg_capabilities(
    problem=None, *, mode="fixed_texture", config=None, spectral_method="dense"
):
    from .problem import BdGProblem
    from .self_consistency import SelfConsistencyConfig
    from .solvers import DenseSolverConfig

    report = {
        "implemented": True,
        "pairing_sectors": {
            "singlet": {
                "exchange_parity": 1,
                "channels": ["s", "d1", "d2"],
                "lattices": ["square", "kagome_coupled_ABC"],
            },
            "triplet_dz": {
                "exchange_parity": -1,
                "channels": ["px", "py"],
                "lattices": ["square"],
                "interactions": ["nearest"],
                "spin_structure": "fixed_dz_opposite_spin_triplet",
                "spin_multiplicity": 2,
                "general_spin_or_spinless": False,
                "large_vortex_production_validated": False,
            },
        },
        "lattices": ["square", "kagome_coupled_ABC"],
        "modes": ["fixed_texture", "relax_then_spectrum"],
        "boundaries": [
            "open",
            "periodic_zero_field",
            "magnetic_periodic_integer_electron_flux",
        ],
        "interactions": [
            "onsite",
            "nearest",
            "square_diagonal",
            "kagome_same_sublattice_second",
        ],
        "signed_shell_couplings": True,
        "channel_resolved_shells": {"square": ["nearest", "diagonal"]},
        "pairing_cutoff_gap_methods": ["dense", "bulk_dense", "dense_gpu"],
        "constraints": [
            "unrestricted_bond",
            "explicit_s_d1_d2_subspace",
            "explicit_px_py_subspace",
        ],
        "gap_methods": [
            "dense",
            "dense_gpu",
            "bulk_dense",
            "chebyshev_finite_temperature_density_matrix",
        ],
        "spectral_methods": ["dense", "chebyshev_selected_sites"],
        "kagome_long_bond_representations": 9,
        "vortex_initializers": [
            "open",
            "magnetic_periodic_theta",
            "domain_wall",
            "split_component_candidate",
        ],
        "density_ensembles": ["fixed_chemical_potential", "bracketed_target_density"],
        "physical_calibration": False,
        "gpu_backend": {
            "optional": True,
            "library": "cupy_cuda",
            "precision": "complex128_float64",
            "availability_checked": False,
            "production_performance_validated": False,
        },
        "stability_established": False,
        "literature_reproduction_accepted": False,
        "limitations": [
            "prescribed uniform orbital field; no electromagnetic screening, Hartree, Zeeman or SOC",
            "local angular channels are diagnostics; use the nine-bond representation basis for kagome bulk",
            "diagonal-LDOS projection only; no coherent orbital/Wannier tunneling",
            "dense final spectra require an explicit memory/site budget",
            "sparse gap evaluator uses bounded column blocks but still probes all sites; no production scaling claim",
            "paper-scale benchmark agreement and material calibration remain separate gates",
            "fixed-dz triplet supports square nearest bonds; no rotating d-vector, singlet-triplet mixing or spinless counting",
            "real px+py can be prescribed; unrestricted relaxation need not preserve its phase",
        ],
    }
    reasons = []
    if spectral_method not in ("dense", "chebyshev"):
        reasons.append("Unsupported spectral method.")
    if mode not in report["modes"]:
        reasons.append(f"Unsupported microscopic mode {mode!r}.")
    if config is not None and not isinstance(
        config, (SelfConsistencyConfig, DenseSolverConfig)
    ):
        reasons.append(
            "Use SelfConsistencyConfig or DenseSolverConfig for microscopic preflight."
        )
    if problem is not None:
        if not isinstance(problem, BdGProblem):
            reasons.append("problem must be BdGProblem.")
        else:
            report.update(
                lattice=problem.geometry.kind,
                sites=problem.n_sites,
                pairing_bonds=len(problem.interaction.bonds),
                constraint=problem.interaction.constraint,
                boundary=problem.geometry.boundary,
                flux_electron_quanta=problem.magnetic.flux,
                pairing_sector=problem.interaction.pairing_sector,
                shell_couplings={
                    name: getattr(problem.interaction, name)
                    for name in ("onsite", "nearest", "diagonal", "second")
                },
                exchange_parity=problem.interaction.exchange_parity,
                channels=list(problem.interaction.channel_names),
                density_normalization="spin_summed_per_site",
                spectral_normalization="absolute_per_site_per_spin",
            )
            for name in ("nearest_channels", "diagonal_channels"):
                values = getattr(problem.interaction, name)
                if values is not None:
                    report[name] = dict(values)
            if problem.pairing_cutoff is not None:
                report["pairing_cutoff"] = dict(problem.pairing_cutoff)
            if problem.interaction.pairing_sector == "triplet_dz":
                report.update(
                    lattices=["square"],
                    interactions=["nearest"],
                    constraints=["unrestricted_bond", "explicit_px_py_subspace"],
                    vortex_initializers=[
                        "open",
                        "magnetic_periodic_theta",
                        "domain_wall",
                    ],
                )
            policy = (
                config.solver
                if isinstance(config, SelfConsistencyConfig)
                else config or DenseSolverConfig()
            )
            report["gap_method"] = (
                config.correlation_method
                if isinstance(config, SelfConsistencyConfig)
                else "dense"
            )
            report["final_spectrum_method"] = spectral_method
            report["final_spectrum_resource_supported"] = True
            if problem.pairing_cutoff is not None and (
                spectral_method == "chebyshev"
                or mode == "relax_then_spectrum" and report["gap_method"] == "chebyshev"
            ):
                reasons.append(
                    "Pairing cutoffs require dense, bulk_dense or dense_gpu gap "
                    "evaluation and dense final spectra."
                )
            if isinstance(policy, DenseSolverConfig) and (
                spectral_method == "dense"
                or report["gap_method"] in ("dense", "dense_gpu")
                and mode == "relax_then_spectrum"
            ):
                try:
                    if problem.pairing_cutoff is None:
                        estimate = policy.check(problem.n_sites)
                    else:
                        estimate = policy.check(problem.n_sites, pairing_cutoff=True)
                    report["estimated_dense_workspace_bytes"] = estimate
                except ValueError as error:
                    report["final_spectrum_resource_supported"] = False
                    reasons.append(str(error))
            if mode == "relax_then_spectrum" and not problem.interaction.bonds:
                reasons.append(
                    "Gap iteration requires at least one active interaction bond."
                )
            if (
                isinstance(config, SelfConsistencyConfig)
                and config.correlation_method == "chebyshev"
                and problem.temperature <= 0
            ):
                reasons.append(
                    "Chebyshev equilibrium correlations require positive temperature."
                )
            if (
                isinstance(config, SelfConsistencyConfig)
                and config.correlation_method == "bulk_dense"
                and (
                    problem.geometry.shape != (1, 1)
                    or problem.geometry.boundary != ("periodic", "periodic")
                    or problem.magnetic.flux != 0
                )
            ):
                reasons.append(
                    "bulk_dense requires a zero-flux periodic primitive cell."
                )
    report["configuration_supported"] = not reasons
    report["configuration_reasons"] = reasons
    return report
