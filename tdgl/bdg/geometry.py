"""Explicit finite lattice sites and undirected bonds, including image edges.

Lengths use the primitive Bravais spacing (kagome nearest neighbours have
length ``spacing / 2``). Every physical undirected edge is stored once; edges
with identical endpoint indices but different images remain distinct.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import numbers

import numpy as np


def readonly(value, dtype=None):
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class Bond:
    i: int
    j: int
    image: tuple = (0, 0)
    displacement: tuple = (0.0, 0.0)
    shell: str = "nearest"

    def __post_init__(self):
        if any(
            not isinstance(index, numbers.Integral)
            or isinstance(index, (bool, np.bool_))
            or index < 0
            for index in (self.i, self.j)
        ):
            raise ValueError("bond endpoints must be nonnegative integers")
        image = tuple(self.image)
        if len(image) != 2 or any(
            not isinstance(index, numbers.Integral)
            or isinstance(index, (bool, np.bool_))
            for index in image
        ):
            raise ValueError("bond image must contain two integers")
        displacement = tuple(self.displacement)
        if len(displacement) != 2 or any(
            not isinstance(x, numbers.Real) or not np.isfinite(x) for x in displacement
        ):
            raise ValueError(
                "bond displacement must contain two finite real coordinates"
            )
        if self.shell not in ("onsite", "nearest", "diagonal", "second"):
            raise ValueError("unsupported bond shell")
        if self.shell == "onsite" and (
            self.i != self.j or image != (0, 0) or displacement != (0.0, 0.0)
        ):
            raise ValueError(
                "onsite bonds require identical endpoints with zero displacement/image"
            )
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "displacement", displacement)

    @property
    def onsite(self):
        return self.i == self.j and self.image == (0, 0)


@dataclass(frozen=True, eq=False)
class LatticeGeometry:
    kind: str
    shape: tuple
    boundary: tuple
    positions: np.ndarray
    cells: np.ndarray
    sublattices: np.ndarray
    bravais: np.ndarray
    bonds: tuple

    def __post_init__(self):
        shape = tuple(self.shape)
        if len(shape) != 2 or any(
            not isinstance(n, numbers.Integral)
            or isinstance(n, (bool, np.bool_))
            or n < 1
            for n in shape
        ):
            raise ValueError("shape must contain two positive integers")
        boundary = (
            (self.boundary,) * 2
            if isinstance(self.boundary, str)
            else tuple(self.boundary)
        )
        if len(boundary) != 2 or any(b not in ("periodic", "open") for b in boundary):
            raise ValueError(
                "boundary must be open/periodic for each primitive direction"
            )
        if np.iscomplexobj(self.positions) or np.iscomplexobj(self.bravais):
            raise ValueError("physical positions and Bravais vectors must be real")
        positions = readonly(self.positions, float)
        raw_cells, raw_sublattices = np.asarray(self.cells), np.asarray(
            self.sublattices
        )
        if not np.issubdtype(raw_cells.dtype, np.integer) or not np.issubdtype(
            raw_sublattices.dtype, np.integer
        ):
            raise ValueError("cell and sublattice IDs must be integers")
        cells = readonly(raw_cells, int)
        sublattices = readonly(raw_sublattices, int)
        bravais = readonly(self.bravais, float)
        n = len(positions)
        if (
            positions.shape != (n, 2)
            or cells.shape != (n, 2)
            or sublattices.shape != (n,)
        ):
            raise ValueError(
                "site positions, cells and sublattices have inconsistent shapes"
            )
        if (
            np.any(cells < 0)
            or np.any(cells >= np.asarray(shape))
            or np.any(sublattices < 0)
        ):
            raise ValueError("cell/sublattice IDs must lie in the declared geometry")
        if (
            bravais.shape != (2, 2)
            or not np.isfinite(bravais).all()
            or abs(np.linalg.det(bravais)) < 1e-14
        ):
            raise ValueError("bravais must contain two independent finite row vectors")
        if n < 1 or not np.isfinite(positions).all():
            raise ValueError("positions must contain finite physical sites")
        bonds = tuple(self.bonds)
        seen = set()
        for bond in bonds:
            if not isinstance(bond, Bond) or not 0 <= bond.i < n or not 0 <= bond.j < n:
                raise ValueError("invalid bond endpoint")
            if len(bond.image) != 2 or any(
                not isinstance(x, numbers.Integral) for x in bond.image
            ):
                raise ValueError("bond image must contain two integers")
            if any(image and b == "open" for image, b in zip(bond.image, boundary)):
                raise ValueError("open boundaries cannot have image bonds")
            expected = (
                positions[bond.j]
                + np.asarray(bond.image) @ (np.asarray(shape)[:, None] * bravais)
                - positions[bond.i]
            )
            if not np.allclose(bond.displacement, expected, atol=1e-12, rtol=1e-12):
                raise ValueError(
                    "bond displacement disagrees with endpoints and periodic image"
                )
            key = (bond.i, bond.j, *bond.image)
            reverse = (bond.j, bond.i, *(-np.asarray(bond.image)))
            if min(key, reverse) in seen:
                raise ValueError("duplicate undirected bond")
            seen.add(min(key, reverse))
        for name, value in (
            ("shape", shape),
            ("boundary", boundary),
            ("positions", positions),
            ("cells", cells),
            ("sublattices", sublattices),
            ("bravais", bravais),
            ("bonds", bonds),
        ):
            object.__setattr__(self, name, value)

    @property
    def n_sites(self):
        return len(self.positions)

    @property
    def supercell(self):
        return np.asarray(self.shape)[:, None] * self.bravais

    @property
    def reciprocal(self):
        """Primitive reciprocal vectors as rows."""
        return 2 * np.pi * np.linalg.inv(self.bravais).T

    @property
    def area(self):
        return abs(np.linalg.det(self.supercell))

    def shell(self, name):
        return tuple(b for b in self.bonds if b.shell == name)

    def select(self, bounds=None, sublattice=None):
        selected = np.ones(self.n_sites, dtype=bool)
        if bounds is not None:
            xmin, xmax, ymin, ymax = bounds
            if xmin > xmax or ymin > ymax:
                raise ValueError("invalid observation bounds")
            x, y = self.positions.T
            selected &= (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
        if sublattice is not None:
            selected &= self.sublattices == sublattice
        return np.flatnonzero(selected)


def _lattice(kind, nx, ny, boundary, spacing):
    shape = (nx, ny)
    if any(
        not isinstance(n, numbers.Integral) or isinstance(n, (bool, np.bool_)) or n < 1
        for n in shape
    ):
        raise ValueError("lattice dimensions must be positive integers")
    if (
        isinstance(spacing, (bool, np.bool_))
        or not isinstance(spacing, numbers.Real)
        or not np.isfinite(spacing)
        or spacing <= 0
    ):
        raise ValueError("spacing must be finite and positive")
    boundary = (boundary,) * 2 if isinstance(boundary, str) else tuple(boundary)
    if len(boundary) != 2 or any(b not in ("periodic", "open") for b in boundary):
        raise ValueError("invalid boundary")
    if kind == "square":
        bravais = spacing * np.eye(2)
        offsets = np.array([[0.0, 0.0]])
        shells = {"nearest": spacing, "diagonal": np.sqrt(2) * spacing}
    else:
        bravais = spacing * np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
        offsets = np.array([[0.0, 0.0], [0.5, 0.0], [0.25, np.sqrt(3) / 4]]) * spacing
        shells = {"nearest": spacing / 2, "second": spacing}
    ns = len(offsets)
    cells = np.array([(x, y) for x in range(nx) for y in range(ny) for _ in offsets])
    sublattices = np.tile(np.arange(ns), nx * ny)
    positions = cells @ bravais + offsets[sublattices]
    # Primitive displacement templates are independent of the finite cell size.
    templates = []
    for a, b, dx, dy in product(range(ns), range(ns), range(-1, 2), range(-1, 2)):
        vector = np.array([dx, dy]) @ bravais + offsets[b] - offsets[a]
        length = np.linalg.norm(vector)
        for shell, target in shells.items():
            if np.isclose(length, target, rtol=1e-10, atol=1e-12) and not (
                kind == "kagome" and shell == "second" and a != b
            ):
                templates.append((a, b, dx, dy, shell))
    bonds, seen = [], set()
    for x, y in product(range(nx), range(ny)):
        for a, b, dx, dy, shell in templates:
            destination = (x + dx, y + dy)
            if any(
                boundary[k] == "open" and not 0 <= destination[k] < shape[k]
                for k in range(2)
            ):
                continue
            wrap = (destination[0] % nx, destination[1] % ny)
            image = ((destination[0] - wrap[0]) // nx, (destination[1] - wrap[1]) // ny)
            i, j = (x * ny + y) * ns + a, (wrap[0] * ny + wrap[1]) * ns + b
            key, rev = (i, j, *image), (j, i, -image[0], -image[1])
            canonical = min(key, rev)
            if canonical in seen:
                continue
            seen.add(canonical)
            i, j, ix, iy = canonical
            displacement = (
                positions[j]
                + np.array([ix, iy]) @ (np.array(shape)[:, None] * bravais)
                - positions[i]
            )
            bonds.append(Bond(i, j, (ix, iy), tuple(displacement), shell))
    return LatticeGeometry(
        kind,
        shape,
        boundary,
        positions,
        cells,
        sublattices,
        bravais,
        tuple(sorted(bonds, key=lambda b: (b.shell, b.i, b.j, b.image))),
    )


def square_lattice(nx, ny, *, boundary="periodic", spacing=1.0):
    return _lattice("square", nx, ny, boundary, spacing)


def kagome_lattice(nx, ny, *, boundary="periodic", spacing=1.0):
    """Coupled A/B/C sites; second shell is all same-sublattice length-a bonds.

    The second shell has nine undirected bonds per primitive cell (six
    neighbours per site), geometrical distance twice the nearest-neighbour
    distance. It is not the inter-sublattice shell at sqrt(3) times NN distance.
    """
    return _lattice("kagome", nx, ny, boundary, spacing)
