"""
Triangular Lattice Class
Implements a 2D triangular lattice for lattice simulations.

-----------------------
File        : lattices/triangular.py
Author      : Maksymilian Kliczkowski
Date        : 2025-12-22
-----------------------
"""

import  numpy as np
from    typing import Optional

try:
    from .                      import Lattice, LatticeBackend, LatticeBC, LatticeDirection, LatticeType
    from .tools.lattice_kspace  import HighSymmetryPoints
except ImportError:
    raise ImportError("Could not import Lattice base classes. Ensure the module is in the PYTHONPATH.")

#######################################################################################

class TriangularLattice(Lattice):
    """
    Implementation of the Triangular Lattice (2D).
    The triangular lattice is a 2D Bravais lattice with each site having 6 nearest neighbors.
    """
    minimum_dimension = 2

    def __init__(self, *, dim=2, lx=3, ly=3, lz=1, bc='pbc', storage='eager', **kwargs):
        '''
        Initialize a Triangular Lattice.
        '''
        
        if dim not in (2, 3):
            raise ValueError("This geometry requires dim=2 or dim=3; use a square lattice for a chain.")
        if storage not in ("eager", "rules"):
            raise ValueError("storage must be 'eager' or 'rules'.")
        self.storage = storage
        super().__init__(dim, lx, ly, lz, bc, **kwargs)
        self._type      = LatticeType.TRIANGULAR
        self._ns        = self.Lx * self.Ly * self.Lz

        # Primitive lattice vectors for 2D triangular lattice
        self._a1        = np.array([self.a, 0, 0])
        self._a2        = np.array([self.a/2, np.sqrt(3)*self.a/2, 0])
        self._a3        = np.array([0, 0, self.c])

        self._basis     = np.array([[0.0, 0.0, 0.0]])

        self._delta_x   = self._a1
        self._delta_y   = self._a2
        self._delta_z   = self._a3
        self.init(**kwargs)

    def __str__(self):
        return f"TRI,{self.bc},d={self.dim},Ns={self.Ns},Lx={self.Lx},Ly={self.Ly},Lz={self.Lz}{self._flux_suffix}"

    def __repr__(self):
        return self.__str__()

    # -----------------------------------------------------------------------

    def high_symmetry_points(self) -> Optional[HighSymmetryPoints]:
        """
        Return high-symmetry points for the triangular lattice Brillouin zone.
        """
        return HighSymmetryPoints.triangular_2d()

    def contains_special_point(self, point, *, tol: float = 1e-12) -> bool:
        """Check if a triangular special point is present in the current k-grid."""
        return super().contains_special_point(point, tol=tol)

    # -----------------------------------------------------------------------

    def get_real_vec(self, x: int, y: int, z: int):
        """
        Returns the real-space vector for a given (x, y, z) coordinate.
        """
        base = x * self._a1 + y * self._a2
        return base + self._basis[0] + z * self._a3

    def get_norm(self, x: int, y: int, z: int):
        """Return the Euclidean norm of integer coordinate offsets."""
        return np.sqrt(x**2 + y**2 + z**2)

    def get_nn_direction(self, site, direction):
        """Return the nearest neighbor associated with a lattice direction."""
        # For triangular lattice, directions can be mapped to 0-5 for 6 neighbors
        mapping = {LatticeDirection.X: 0, LatticeDirection.Y: 1, LatticeDirection.Z: 2}
        idx     = mapping.get(direction, -1)
        return self._nn[site][idx] if idx >= 0 and idx < len(self._nn[site]) else -1

    def _cell_rules(self, order):
        """Oriented representatives in cell coordinates; the reverse is implicit."""
        from .connectivity import CellBondRule
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2.")
        offsets = ((1, 0, 0), (0, 1, 0), (1, -1, 0)) if order == 1 else (
            (2, 0, 0), (0, 2, 0), (2, -2, 0), (1, 1, 0), (2, -1, 0), (1, -2, 0))
        rules = [CellBondRule(0, 0, offset, color) for color, offset in enumerate(offsets)]
        if self.dim == 3:
            layer_color = 1 + max(rule.color for rule in rules)
            rules.extend(CellBondRule(sub, sub, (0, 0, order), layer_color)
                         for sub in range(len(self._basis)))
        return tuple(rules)

    def calculate_nn_in(self, pbcx, pbcy, pbcz):
        """Build reciprocal nearest-neighbor rows from unit-cell bond rules."""
        from .connectivity import cell_neighbor_rows
        self._nn, self._nn_forward = cell_neighbor_rows(self, self._cell_rules(1), (pbcx, pbcy, pbcz))
        return self._nn

    def calculate_nnn_in(self, pbcx, pbcy, pbcz):
        """Build second-neighbor rows from explicit geometric displacement rules."""
        from .connectivity import cell_neighbor_rows
        self._nnn, self._nnn_forward = cell_neighbor_rows(self, self._cell_rules(2), (pbcx, pbcy, pbcz))
        return self._nnn

    def iter_bonds(self, *, order=1):
        """Yield physical bonds with exact cell winding and multiplicity."""
        from .connectivity import iter_cell_bonds
        yield from iter_cell_bonds(self, self._cell_rules(order), order=order)

    def hopping_matrix_with_flux(self, *, include_nnn=False, sparse=False):
        """Sum rule-based hoppings with exact boundary phases and conjugate reverses."""
        from .bonds import hopping_matrix
        result = hopping_matrix(self, sparse=sparse)
        if include_nnn:
            result += hopping_matrix(self, order=2, sparse=sparse)
        return result

    def site_index(self, x, y, z):
        """Convert integer cell coordinates to a linear site index."""
        return z * (self.Lx * self.Ly) + y * self.Lx + x

    @staticmethod
    def dispersion(k, a=1.0):
        """
        Simple triangular-lattice dispersion approximation:
        ω(k) = 2J * [3 - cos(k·a1) - cos(k·a2) - cos(k·(a1 - a2))]
        where a1=(a,0), a2=(a/2, √3 a/2).
        Accepts k as (2,) or (...,2).
        """
        k   = np.asarray(k)
        a1  = np.array([a, 0.0])
        a2  = np.array([a/2.0, np.sqrt(3.0) * a / 2.0])
        a3  = a1 - a2
        def _omega(kx, ky):
            return 2.0 * (3.0 - np.cos(kx * a1[0] + ky * a1[1]) - np.cos(kx * a2[0] + ky * a2[1]) - np.cos(kx * a3[0] + ky * a3[1]))
        if k.ndim == 1:
            kx, ky = k[0], k[1]
            return _omega(kx, ky)
        else:
            kx = k[..., 0]
            ky = k[..., 1]
            return _omega(kx, ky)

# ---------------------------------------------------------------------------
#! EOF
# -------------------------------------------------------------------------
