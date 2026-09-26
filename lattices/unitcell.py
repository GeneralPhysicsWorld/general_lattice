"""Custom periodic geometries from primitive vectors, basis positions, and rules."""

from numbers import Integral
from collections.abc import Mapping
from operator import index

import numpy as np

from .lattice import Lattice, LatticeType
from .connectivity import CellBondRule, CellNeighborRows, cell_neighbor_rows, iter_cell_bonds
from .bonds import hopping_matrix


class UnitCellLattice(Lattice):
    """UnitCellLattice(primitive_vectors, extent, rules, *, basis=None, ...).

    Primitive vectors are rows in Cartesian coordinates. Extent has one entry
    per primitive vector. Basis positions are Cartesian offsets, not fractional
    coordinates. Rules are oriented CellBondRule records; the reverse is implicit.
    A sequence defines order one; a mapping defines arbitrary positive integer
    neighbor-order labels. Site order is basis-fastest, then x, y, z. Rule
    storage is the default. Coordinates and momentum grids remain site-sized.
    """

    def __init__(self, primitive_vectors, extent, rules, *, basis=None, bc="pbc", flux=None, storage="rules", name="unitcell"):
        vectors = np.asarray(primitive_vectors, dtype=float)
        if vectors.ndim != 2 or not 1 <= vectors.shape[0] <= vectors.shape[1] <= 3 or not np.isfinite(vectors).all():
            raise ValueError("primitive_vectors must be finite rows with 1 <= lattice dimension <= embedding dimension <= 3.")
        dim = len(vectors)
        if np.linalg.matrix_rank(vectors) != dim:
            raise ValueError("Primitive vectors must be linearly independent.")
        extent = tuple(extent)
        if len(extent) != dim or any(isinstance(L, bool) or not isinstance(L, Integral) or L <= 0 for L in extent):
            raise ValueError("extent must contain one positive integer per primitive vector.")
        offsets = np.zeros((1, vectors.shape[1])) if basis is None else np.asarray(basis, dtype=float)
        if offsets.ndim != 2 or not len(offsets) or offsets.shape[1] != vectors.shape[1] or not np.isfinite(offsets).all():
            raise ValueError("basis must contain finite Cartesian offsets with the vector embedding dimension.")
        if storage not in ("rules", "eager"):
            raise ValueError("storage must be 'rules' or 'eager'.")
        groups = rules if isinstance(rules, Mapping) else {1: rules}
        normalized = {}
        for order, group in groups.items():
            if isinstance(order, bool) or not isinstance(order, Integral) or order <= 0:
                raise ValueError("Rule orders must be positive integers.")
            group = tuple(group)
            for rule in group:
                if not isinstance(rule, CellBondRule):
                    raise TypeError("rules must contain CellBondRule objects.")
                if max(rule.source_sub, rule.target_sub) >= len(offsets) or any(rule.offset[dim:]):
                    raise ValueError("Rule basis indices and offsets must belong to this unit cell.")
            normalized[int(order)] = group
        sizes = tuple(int(L) for L in extent) + (1,) * (3 - dim)
        super().__init__(dim=dim, lx=sizes[0], ly=sizes[1], lz=sizes[2], bc=bc, flux=flux)
        self.storage = storage
        self.embedding_dimension = vectors.shape[1]
        self._cell_name = str(name)
        self._rules = normalized
        self._type = LatticeType.CUSTOM
        padded = np.zeros((3, 3))
        padded[:dim, :vectors.shape[1]] = vectors
        self._a1, self._a2, self._a3 = padded.copy()
        self._vectors = padded.T.copy()
        self._basis = np.pad(offsets, ((0, 0), (0, 3 - offsets.shape[1])))
        self._ns = int(np.prod(sizes)) * len(offsets)
        self._delta_x = self._a1
        self._delta_y = self._a2 if dim >= 2 else np.array([0., 1., 0.])
        self._delta_z = self._a3 if dim >= 3 else np.array([0., 0., 1.])
        self.init()

    def __str__(self):
        return f"{self.name},{self.bc},d={self.dim},Ns={self.Ns},extent={self.extent}{self._flux_suffix}"

    @property
    def name(self):
        return self._cell_name

    def _cell_rules(self, order):
        if isinstance(order, bool) or not isinstance(order, Integral) or order <= 0:
            raise ValueError("Neighbor order must be a positive integer.")
        return self._rules.get(int(order), ())

    def calculate_reciprocal_vectors(self):
        vectors = np.asarray([self._a1, self._a2, self._a3])[:self.dim]
        reciprocal = 2 * np.pi * np.linalg.pinv(vectors).T
        padded = np.zeros((3, 3))
        padded[:self.dim] = reciprocal
        self._k1, self._k2, self._k3 = padded
        return self._k1, self._k2, self._k3

    def calculate_nn_in(self, pbcx, pbcy, pbcz):
        self._nn, self._nn_forward = cell_neighbor_rows(self, self._cell_rules(1), (pbcx, pbcy, pbcz))
        return self._nn

    def calculate_nnn_in(self, pbcx, pbcy, pbcz):
        self._nnn, self._nnn_forward = cell_neighbor_rows(self, self._cell_rules(2), (pbcx, pbcy, pbcz))
        return self._nnn

    def neighbors(self, site, order=1):
        if order == "all":
            return sorted({j for label in self._rules for j in self.neighbors(site, label) if j >= 0})
        return CellNeighborRows(self, self._cell_rules(order), self.periodic_flags())[site]

    def neighbors_forward(self, site, order=1):
        if order == "all":
            return sorted({j for label in self._rules for j in self.neighbors_forward(site, label) if j >= 0})
        return CellNeighborRows(self, self._cell_rules(order), self.periodic_flags(), forward=True)[site]

    def iter_bonds(self, *, order=1):
        yield from iter_cell_bonds(self, self._cell_rules(order), order=order)

    def hopping_matrix_with_flux(self, *, include_nnn=False, sparse=False):
        result = hopping_matrix(self, sparse=sparse)
        if include_nnn:
            result += hopping_matrix(self, order=2, sparse=sparse)
        return result

    def site_index(self, x, y=0, z=0, *, sub=0):
        x, y, z, sub = (index(value) for value in (x, y, z, sub))
        if not (0 <= x < self.Lx and 0 <= y < self.Ly and 0 <= z < self.Lz and 0 <= sub < len(self._basis)):
            raise IndexError("Cell coordinate or basis index outside the lattice.")
        return ((z * self.Ly + y) * self.Lx + x) * len(self._basis) + sub

    def get_real_vec(self, x, y=0, z=0):
        return x * self._a1 + y * self._a2 + z * self._a3

    def get_norm(self, x, y=0, z=0):
        return float(np.linalg.norm(self.get_real_vec(x, y, z)))

    def get_nn_direction(self, site, direction):
        raise NotImplementedError("Custom bond directions are defined by rules; use neighbors() or bond colors.")
