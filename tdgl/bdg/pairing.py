"""Bond interactions and explicit gauge-covariant symmetry diagnostics.

Signed couplings multiply the parity-projected anomalous expectation. Negative
couplings give saddle directions in the pairing-only variational functional.
Site-centred channel kernels and their metric convention are in channel_kernel.
The default singlet sector has even spatial exchange; triplet_dz is the
opposite-spin triplet with odd spatial exchange and a fixed d-vector along z.
One onsite variable costs |Delta|²/g, one unique offsite variable costs 2|Delta|²/g.
The generic unrestricted space retains every selected bond, including all
nine same-sublattice kagome long bonds per primitive cell. A three-channel
constraint is an explicit reduced model, never an implicit truncation.
"""

from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
import numbers
import numpy as np
from .geometry import Bond, LatticeGeometry, readonly


@dataclass(frozen=True, eq=False)
class PairingProjection:
    coefficients: np.ndarray
    residual: np.ndarray
    residual_norm: float
    relative_residual: float
    bond_indices: np.ndarray
    metric: np.ndarray
    channel_names: tuple = ("s", "d1", "d2")
    rank: int = 0
    gap: np.ndarray | None = None
    amplitude_floor: float = 1e-12

    @property
    def named_channels(self):
        """Least-squares coefficients keyed by the sector's channel names."""
        return dict(zip(self.channel_names, self.coefficients))

    @property
    def chirality(self):
        """Legacy unnormalized d-channel chirality, only for singlet fits."""
        if self.channel_names != ("s", "d1", "d2"):
            raise ValueError("Use normalized_p_chirality for triplet p channels")
        return float(np.imag(self.coefficients[1].conjugate() * self.coefficients[2]))

    @property
    def normalized_p_chirality(self):
        """2 Im(px* py)/(|px|²+|py|²), zero below the amplitude floor."""
        if self.channel_names != ("px", "py"):
            raise ValueError("p chirality requires triplet_dz channels")
        px, py = self.coefficients
        norm = float(abs(px) ** 2 + abs(py) ** 2)
        return (
            float(2 * np.imag(px.conjugate() * py) / norm)
            if norm > self.amplitude_floor**2
            else 0.0
        )

    @property
    def chiral_components(self):
        """Coefficients of (px ± i py)/sqrt(2) orbital basis functions.

        p_plus=(eta_x-i eta_y)/sqrt(2), p_minus=(eta_x+i eta_y)/sqrt(2).
        Thus eta_y=i eta_x occupies only p_plus and has positive chirality.
        """
        if self.channel_names != ("px", "py"):
            raise ValueError("p chiral components require triplet_dz channels")
        px, py = self.coefficients
        return {
            "p_plus": (px - 1j * py) / np.sqrt(2),
            "p_minus": (px + 1j * py) / np.sqrt(2),
        }


@dataclass(frozen=True, eq=False)
class PairingInteraction:
    geometry: LatticeGeometry
    onsite: float = 0.0
    nearest: float = 0.0
    diagonal: float = 0.0
    second: float = 0.0
    constraint: tuple | None = None
    basis_override: np.ndarray | None = field(default=None, repr=False)
    pairing_sector: str = "singlet"
    nearest_channels: Mapping | None = None
    diagonal_channels: Mapping | None = None
    bonds: tuple = field(init=False)
    strengths: np.ndarray = field(init=False, repr=False)
    metric: np.ndarray = field(init=False, repr=False)
    basis: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.geometry, LatticeGeometry):
            raise TypeError("geometry must be a LatticeGeometry")
        if self.pairing_sector not in ("singlet", "triplet_dz"):
            raise ValueError("pairing_sector must be 'singlet' or 'triplet_dz'")
        for name in ("onsite", "nearest", "diagonal", "second"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, numbers.Real)
                or not np.isfinite(value)
            ):
                raise ValueError(
                    "pairing strengths must be finite and real; zero disables a shell"
                )
            object.__setattr__(self, name, float(value))
        if self.has_channel_kernel:
            if self.geometry.kind != "square":
                raise NotImplementedError(
                    "channel-resolved pairing supports square lattices only"
                )
            if self.constraint is not None:
                raise ValueError("channel maps cannot be combined with a constraint")
            for shell, names in (
                ("nearest", {"s", "d", "odd"}),
                ("diagonal", {"s", "dxy", "odd"}),
            ):
                channels = getattr(self, shell + "_channels")
                if channels is None:
                    continue
                if self.pairing_sector == "triplet_dz":
                    if shell != "nearest":
                        raise ValueError("triplet_dz only supports nearest channels")
                    names = {"px", "py", "even"}
                if getattr(self, shell) != 0:
                    raise ValueError(
                        f"set scalar {shell} to zero when specifying channels"
                    )
                if not isinstance(channels, Mapping) or set(channels) != names:
                    raise ValueError(
                        f"{shell}_channels requires exactly {sorted(names)}"
                    )
                if any(
                    isinstance(g, (bool, np.bool_))
                    or not isinstance(g, numbers.Real)
                    or not np.isfinite(g)
                    for g in channels.values()
                ):
                    raise ValueError("channel strengths must be finite and real")
                object.__setattr__(
                    self,
                    shell + "_channels",
                    MappingProxyType({k: float(v) for k, v in channels.items()}),
                )
        if self.pairing_sector == "triplet_dz" and (
            self.geometry.kind != "square"
            or self.onsite
            or self.diagonal
            or self.second
        ):
            raise ValueError(
                "triplet_dz supports square nearest-neighbor pairing only; "
                "onsite and other shells are unsupported"
            )
        if self.diagonal and self.geometry.kind != "square":
            raise ValueError("diagonal pairing is the square dxy shell")
        if self.second and self.geometry.kind != "kagome":
            raise ValueError(
                "second pairing is the kagome same-sublattice distance-2NN shell"
            )
        bonds, strengths = [], []
        if self.onsite:
            bonds.extend(
                Bond(i, i, shell="onsite") for i in range(self.geometry.n_sites)
            )
            strengths.extend([self.onsite] * self.geometry.n_sites)
        for bond in self.geometry.bonds:
            strength = getattr(self, bond.shell, 0.0)
            channels = getattr(self, bond.shell + "_channels", None)
            if strength or (channels is not None and any(channels.values())):
                bonds.append(bond)
                strengths.append(strength)
        metric = np.array([1.0 if bond.onsite else 2.0 for bond in bonds])
        basis = np.zeros((len(bonds), len(self.channel_names)), dtype=complex)
        for index, bond in enumerate(bonds):
            if self.pairing_sector == "triplet_dz":
                if bond.onsite or np.linalg.norm(bond.displacement) == 0:
                    raise ValueError("triplet_dz forbids genuine onsite pairing bonds")
                basis[index] = np.asarray(bond.displacement) / np.linalg.norm(
                    bond.displacement
                )
                continue
            if bond.onsite:
                basis[index, 0] = 1
                continue
            x, y = bond.displacement
            theta = np.arctan2(y, x)
            if not self.onsite:
                basis[index, 0] = 1
            if self.geometry.kind == "square":
                if bond.shell == "nearest":
                    basis[index, 1] = np.cos(2 * theta)
                elif bond.shell == "diagonal":
                    basis[index, 2] = np.sin(2 * theta)
            else:
                basis[index, 1:] = (np.cos(2 * theta), np.sin(2 * theta))
        if self.basis_override is not None:
            basis = np.asarray(self.basis_override, complex)
            if (
                basis.shape != (len(bonds), len(self.channel_names))
                or not np.isfinite(basis).all()
            ):
                raise ValueError(
                    f"basis_override must be finite with shape (number of pairing bonds, {len(self.channel_names)})"
                )
            object.__setattr__(self, "basis_override", readonly(basis))
        constraint = self.constraint
        if isinstance(constraint, str):
            constraint = (constraint,)
        if constraint is not None:
            constraint = tuple(constraint)
            if (
                not constraint
                or len(set(constraint)) != len(constraint)
                or any(c not in self.channel_names for c in constraint)
            ):
                raise ValueError(
                    f"constraint must contain distinct names from {self.channel_names}"
                )
            selected = basis[:, [self.channel_names.index(c) for c in constraint]]
            if np.linalg.matrix_rank(selected) != len(constraint):
                raise ValueError(
                    "constraint contains unavailable or dependent channels for these bonds"
                )
        for name, value in (
            ("bonds", tuple(bonds)),
            (
                "strengths",
                None if self.has_channel_kernel else readonly(strengths, float),
            ),
            ("metric", readonly(metric)),
            ("basis", readonly(basis)),
            ("constraint", constraint),
        ):
            object.__setattr__(self, name, value)

        if self.has_repulsion and constraint is not None:
            # Reject a degenerate stationary subspace before a run starts.
            self.signed_projection_factors()

    @property
    def has_channel_kernel(self):
        return self.nearest_channels is not None or self.diagonal_channels is not None

    @cached_property
    def has_repulsion(self):
        scalars = (self.onsite, self.nearest, self.diagonal, self.second)
        return min(scalars) < 0 or any(
            min(channels.values()) < 0
            for channels in (self.nearest_channels, self.diagonal_channels)
            if channels is not None
        )

    def in_field(self, magnetic):
        """Bind site-frame transports without mutating a shared interaction."""
        if not self.has_channel_kernel or getattr(self, "_field", None) is magnetic:
            return self
        bound = replace(self)
        object.__setattr__(bound, "_field", magnetic)
        return bound

    @cached_property
    def _channel_operators(self):
        from .channel_kernel import channel_operators

        if not self.has_channel_kernel:
            raise ValueError("scalar-shell interactions use strengths")
        return channel_operators(self, getattr(self, "_field", None))

    @property
    def kernel(self):
        """Sparse Hermitian interaction in this problem's canonical bond gauge."""
        return self._channel_operators[0]

    @cached_property
    def _kernel_range(self):
        from .channel_kernel import KernelRange

        return KernelRange(self)

    @cached_property
    def _signed_factors(self):
        selected = self.basis[:, [self.channel_names.index(c) for c in self.constraint]]
        w = self.metric / self.strengths
        adjoint = selected.conj().T * w
        gram = adjoint @ selected
        # Compare with the unsigned Gram norm as well, so even a one-channel
        # cancellation is caught. An ordinary condition number misses that case.
        scale = np.linalg.norm((selected.conj().T * np.abs(w)) @ selected, ord=2)
        # Relative threshold 1e-8: the projection amplifies rounding by at most
        # ~1e8, keeping it below the 1e-9-relative gap tolerances used here.
        # Nearly cancelling signed shells (or a nearly dependent basis) fail loudly.
        if np.linalg.svd(gram, compute_uv=False)[-1] <= 1e-8 * scale:
            raise ValueError(
                "singular or ill-conditioned signed constraint Gram matrix "
                "(relative threshold 1e-8)"
            )
        return readonly(selected), readonly(np.linalg.solve(gram, adjoint))

    def signed_projection_factors(self):
        """B and (B†WB)⁻¹ B†W, cached on a signed constrained interaction."""
        return self._signed_factors

    def validate_gap(self, gap):
        metadata = getattr(gap, "metadata", None) or {}
        sector = metadata.get("pairing_sector", self.pairing_sector)
        if sector != self.pairing_sector:
            raise ValueError("gap state pairing_sector does not match the interaction")
        gap = np.asarray(gap.gap if hasattr(gap, "gap") else gap, dtype=complex)
        if gap.shape != (len(self.bonds),) or not np.isfinite(gap).all():
            raise ValueError("gap must be finite and match the interaction bond layout")
        return gap

    def project(self, gap, *, bond_indices=None, amplitude_floor=1e-12):
        """Diagnostic projection in bond counting metric, including its residual.

        The s channel is onsite when onsite attraction is selected, otherwise
        extended s on all selected bonds. Square d1 uses nearest and d2 uses
        diagonal bonds. Kagome d components use cos(2theta),sin(2theta) on each
        selected shell. Triplet px,py use the oriented displacement unit vector.
        Multiple shell/sublattice copies remain in the residual. The selected
        full gap is also retained, and rank reports unresolved channel fits.
        Optional unique bond indices or a boolean mask define an explicit bulk
        observation window. Returned residuals, metric and indices refer to
        that selection; coefficients are least-squares diagnostics, including
        when a selection cannot independently resolve all declared channels.
        """
        if (
            isinstance(amplitude_floor, (bool, np.bool_))
            or not isinstance(amplitude_floor, numbers.Real)
            or not np.isfinite(amplitude_floor)
            or amplitude_floor <= 0
        ):
            raise ValueError("amplitude_floor must be finite and positive")
        gap = self.validate_gap(gap)
        indices = np.arange(self.n_bonds)
        if bond_indices is not None:
            requested = np.asarray(bond_indices)
            if requested.dtype.kind == "b":
                if requested.shape != (self.n_bonds,):
                    raise ValueError(
                        "a boolean bond selection must match the interaction bond count"
                    )
                indices = np.flatnonzero(requested)
            elif requested.ndim == 1 and requested.dtype.kind in "iu":
                indices = requested.astype(int)
            else:
                raise ValueError(
                    "bond_indices must be a boolean mask or integer index vector"
                )
            if (
                not len(indices)
                or np.any(indices < 0)
                or np.any(indices >= self.n_bonds)
                or len(np.unique(indices)) != len(indices)
            ):
                raise ValueError(
                    "bond_indices must select nonempty unique in-range bonds"
                )
        gap, basis, metric = gap[indices], self.basis[indices], self.metric[indices]
        root = np.sqrt(metric)
        coefficients, _, rank, _ = np.linalg.lstsq(
            root[:, None] * basis, root * gap, rcond=None
        )
        residual = gap - basis @ coefficients
        norm = float(np.linalg.norm(root * residual))
        total = float(np.linalg.norm(root * gap))
        return PairingProjection(
            readonly(coefficients),
            readonly(residual),
            norm,
            norm / max(total, np.finfo(float).tiny),
            readonly(indices),
            readonly(metric),
            self.channel_names,
            int(rank),
            readonly(gap),
            float(amplitude_floor),
        )

    def constrain(self, gap):
        """Variational projection onto the admissible bond subspace.

        Applied to g*F this solves the constrained gap stationarity condition
        even when attractions on the selected shells are unequal.
        """
        gap = self.validate_gap(gap)
        if self.has_channel_kernel:
            if self._kernel_range.full_range:
                return gap.copy()
            return self._kernel_range.inverse_and_projection(gap)[1]
        if self.constraint is None:
            return gap.copy()
        if self.has_repulsion:
            selected, left = self.signed_projection_factors()
            return selected @ (left @ gap)
        selected = self.basis[:, [self.channel_names.index(c) for c in self.constraint]]
        root = np.sqrt(self.metric / self.strengths)
        coefficients = np.linalg.lstsq(
            root[:, None] * selected, root * gap, rcond=None
        )[0]
        return selected @ coefficients

    def _inverse_on_range(self, gap):
        return self._kernel_range.inverse_and_projection(gap, require_range=True)[0]

    def condensation_and_currents(self, gap, anomalous):
        """Cost and kernel correction to Peierls currents on the physical range."""
        from .channel_kernel import cost_currents

        gap = self.validate_gap(gap)
        inverse = self._inverse_on_range(gap)
        excluded = None
        if not self._kernel_range.full_range:
            excluded = anomalous - self.constrain(anomalous)
        return float(np.vdot(gap * self.metric, inverse).real), cost_currents(
            self, inverse, excluded, self._channel_operators[1]
        )

    def condensation_energy(self, gap):
        gap = self.validate_gap(gap)
        if self.has_channel_kernel:
            return float(np.vdot(gap * self.metric, self._inverse_on_range(gap)).real)
        return float(np.sum(self.metric * np.abs(gap) ** 2 / self.strengths))

    @property
    def exchange_parity(self):
        """Spatial bond reversal sign in the reduced opposite-spin block."""
        return 1 if self.pairing_sector == "singlet" else -1

    @property
    def channel_names(self):
        return ("s", "d1", "d2") if self.pairing_sector == "singlet" else ("px", "py")

    @property
    def spin_multiplicity(self):
        """Two spin species; neither supported sector is a spinless model."""
        return 2

    @property
    def spin_pairing_matrix(self):
        """Spin factor in Delta_spin=(psi I+d·sigma)i sigma_y."""
        return readonly([[0, 1], [-self.exchange_parity, 0]], complex)

    @property
    def density_normalization(self):
        return "spin_summed"

    @property
    def electron_ldos_normalization(self):
        return "per_spin"

    @property
    def n_bonds(self):
        return len(self.bonds)
