"""Spin-independent tight-binding models; kagome sublattices stay coupled."""

from __future__ import annotations
from dataclasses import dataclass
import numbers
import numpy as np


def _validate_real(obj, names):
    for name in names:
        value = getattr(obj, name)
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, numbers.Real)
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be finite and real")
        object.__setattr__(obj, name, float(value))


@dataclass(frozen=True)
class SquareModel:
    hopping: float = 1.0
    chemical_potential: float = 0.0
    hopping_y: float | None = None
    diagonal_hopping: float = 0.0

    def __post_init__(self):
        if self.hopping_y is None:
            object.__setattr__(self, "hopping_y", self.hopping)
        _validate_real(
            self, ("hopping", "chemical_potential", "hopping_y", "diagonal_hopping")
        )

    @property
    def kind(self):
        return "square"

    def bond_hopping(self, bond):
        if bond.shell == "diagonal":
            return self.diagonal_hopping
        if bond.shell == "nearest":
            return (
                self.hopping
                if abs(bond.displacement[0]) > abs(bond.displacement[1])
                else self.hopping_y
            )
        return 0.0

    def bloch_hamiltonian(self, momentum, *, spacing=1.0):
        kx, ky = _momentum(momentum, spacing) * spacing
        energy = (
            -2 * self.hopping * np.cos(kx)
            - 2 * self.hopping_y * np.cos(ky)
            - 4 * self.diagonal_hopping * np.cos(kx) * np.cos(ky)
            - self.chemical_potential
        )
        return np.array([[energy]], dtype=complex)


@dataclass(frozen=True)
class KagomeModel:
    hopping: float = 1.0
    chemical_potential: float = 0.0
    second_hopping: float = 0.0

    def __post_init__(self):
        _validate_real(self, ("hopping", "chemical_potential", "second_hopping"))

    @property
    def kind(self):
        return "kagome"

    def bond_hopping(self, bond):
        return (
            self.hopping
            if bond.shell == "nearest"
            else self.second_hopping if bond.shell == "second" else 0.0
        )

    def bloch_hamiltonian(self, momentum, *, spacing=1.0):
        """Physical Cartesian k; orbital embedding phases are included."""
        k = _momentum(momentum, spacing)
        a1 = spacing * np.array([1.0, 0.0])
        a2 = spacing * np.array([0.5, np.sqrt(3) / 2])
        ab, ac, bc = (np.cos(k @ a1 / 2), np.cos(k @ a2 / 2), np.cos(k @ (a2 - a1) / 2))
        matrix = (
            -2 * self.hopping * np.array([[0.0, ab, ac], [ab, 0.0, bc], [ac, bc, 0.0]])
        )
        diagonal = -self.chemical_potential - 2 * self.second_hopping * (
            np.cos(k @ a1) + np.cos(k @ a2) + np.cos(k @ (a2 - a1))
        )
        return matrix.astype(complex) + diagonal * np.eye(3)


def _momentum(momentum, spacing):
    if np.iscomplexobj(momentum):
        raise ValueError("momentum must be real")
    momentum = np.asarray(momentum, dtype=float)
    if momentum.shape != (2,) or not np.isfinite(momentum).all():
        raise ValueError("momentum must be a finite Cartesian 2-vector")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be finite and positive")
    return momentum
