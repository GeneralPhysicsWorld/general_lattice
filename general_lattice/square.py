"""
Square Lattice Class...
@Author: Maksymilian Kliczkowski
@Email: maksymilian.kliczkowski@pwr.edu.pl
@Date: 2025-02-01
"""

from . import Lattice, LatticeBackend, LatticeBC, LatticeDirection, LatticeType
from .tools.lattice_kspace import HighSymmetryPoints

import numpy as np
from typing import Optional
from collections.abc import Sequence
from operator import index


class _AxialNeighborRows(Sequence):
    """Read-only row view over axial cell rules; no connectivity is cached."""

    __slots__ = ("lattice", "step", "periodic", "forward")

    def __init__(self, lattice, step, periodic, forward=False):
        self.lattice = lattice
        self.step = step
        self.periodic = periodic
        self.forward = forward

    def __len__(self):
        return self.lattice.Ns

    def __getitem__(self, site):
        if isinstance(site, slice):
            return [self[i] for i in range(*site.indices(len(self)))]
        site = index(site)
        if site < 0:
            site += len(self)
        if not 0 <= site < len(self):
            raise IndexError("Site outside the lattice.")
        row = self.lattice._axial_neighbor_row(site, self.step, self.periodic)
        return row[:self.lattice.dim] if self.forward else row

#######################################################################################

class SquareLattice(Lattice):
    '''
    Square Lattice Class for 1D, 2D, and 3D general_lattice.

    The lattice vectors are defined as:
    - a = [1, 0, 0],
    - b = [0, 1, 0],
    - c = [0, 0, 1]

    and the reciprocal lattice vectors are:
    - a* = [2*pi, 0, 0], 
    - b* = [0, 2*pi, 0], 
    - c* = [0, 0, 2*pi]
    
    Input/output contracts
    ----------------------
    - Constructor expects integer dimensions `lx`, `ly`, `lz` (as applicable to `dim`).
    - `bc` must be a `LatticeBC` enum or compatible string/int identifier.
    - Coordinates are returned as floating-point arrays of shape `(Ns, dim)`.
    - Neighbor lists are lists of lists, where `neighbors[i]` contains indices of neighbors of site `i`.

    Shape and dtype expectations
    ----------------------------
    - `coordinates`: Real-valued array of shape `(Ns, dim)`.
    - `kvectors`: Real-valued array of shape `(Ns, 3)` (or `dim`).
    - Neighbor indices are integers in range `[0, Ns)`.

    High-symmetry points in the Brillouin zone:
    - 1D: Γ (0) -> X (Pi) -> Γ (2Pi)
    - 2D: Γ (0,0) -> X (Pi,0) -> M (Pi,Pi) -> Γ (0,0)  
    - 3D: Γ -> X -> M -> Γ -> R -> X
    '''

    def __init__(self, lx=1, ly=1, lz=1, dim=None, bc=LatticeBC.PBC, *, storage="eager", **kwargs):
        """SquareLattice(..., storage='eager') constructs an axial lattice.

        Extents count cells. With storage='rules', neighbor sequences compute
        temporary rows on demand; coordinates and momentum grids remain stored.
        Eager storage retains the historical lists. Site ordering is x-fastest.
        """
        if storage not in ("eager", "rules"):
            raise ValueError("storage must be 'eager' or 'rules'.")
        self.storage = storage
        super().__init__(dim=dim, lx=lx, ly=ly, lz=lz, bc=bc, **kwargs)
        self._type      = LatticeType.SQUARE                            # Lattice type
        self._vectors   = LatticeBackend.array([[SquareLattice.a, 0, 0],
                                                [0, SquareLattice.b, 0],
                                                [0, 0, SquareLattice.c]])

        self._kvectors  = LatticeBackend.zeros((self.Ns, 3))
        self._rvectors  = LatticeBackend.zeros((self.Ns, 3))
        self._a1        = self._vectors[:, 0]
        self._a2        = self._vectors[:, 1]
        self._a3        = self._vectors[:, 2]
        
        self._basis     = np.array([[0.0, 0.0, 0.0 ]])
        
        self._delta_x   = np.array([self.a, 0.0, 0.0])
        self._delta_y   = np.array([0.0, self.b, 0.0])
        self._delta_z   = np.array([0.0, 0.0, self.c])
                
        match self.dim:
            case 1:
                self._lx            = lx
                self._ly            = 1
                self._lz            = 1
                self._nn_forward    = [0]
                self._nnn_forward   = [0]
            case 2:
                self._lx            = lx
                self._ly            = ly
                self._lz            = 1
                self._nn_forward    = [0, 1]
                self._nnn_forward   = [0, 1]
            case 3:
                self._lx = lx
                self._ly = ly
                self._lz = lz
                self._nn_forward    = [0, 1, 2]
                self._nnn_forward   = [0, 1, 2]
            case _:
                raise ValueError("Only 1D, 2D, and 3D lattices are supported.")
        self._ns        = self.lx * self.ly * self.lz                   # Total sites
        self.init()
    
    # ---------------------------------------------------------------------------------
    
    def __str__(self):
        return f"SQ,{self.bc},d={self.dim},Ns={self.Ns},Lx={self.Lx},Ly={self.Ly},Lz={self.Lz}{self._flux_suffix}"

    def __repr__(self):
        return self.__str__()

    # ---------------------------------------------------------------------------------
    #! High-symmetry points
    # ---------------------------------------------------------------------------------

    def high_symmetry_points(self) -> Optional[HighSymmetryPoints]:
        """
        Return high-symmetry points for the square/cubic lattice.
        
        Returns
        -------
        HighSymmetryPoints
            High-symmetry points with default path based on dimension:
            - 1D: Γ -> X -> Γ (zone boundary at Pi)
            - 2D: Γ -> X -> M -> Γ (standard square BZ path)
            - 3D: Γ -> X -> M -> Γ -> R -> X (standard cubic BZ path)
        """
        if self.dim == 1:
            return HighSymmetryPoints.chain_1d()
        elif self.dim == 2:
            return HighSymmetryPoints.square_2d()
        elif self.dim == 3:
            return HighSymmetryPoints.cubic_3d()
        return None

    def contains_special_point(self, point, *, tol: float = 1e-12) -> bool:
        """Check if a square/cubic special point is present in the current k-grid."""
        return super().contains_special_point(point, tol=tol)

    ################################### GETTERS #######################################

    def get_k_vec_idx(self, sym=False):
        """
        Returns the indices of kvectors, considering symmetry reduction.
        """
        all_momenta = []

        if self.dim == 1:
            all_momenta = [qx for qx in range(self.Lx)]
            return LatticeBackend.arange(self.Ns).tolist()
        
        elif self.dim == 2:
            all_momenta = [(qx, qy) for qx in range(self.Lx) for qy in range(self.Ly)]
            if sym:
                pbc_x, pbc_y, _ = self.periodic_flags()
                can_swap        = (self.Lx == self.Ly) and pbc_x and pbc_y
                
                if can_swap:
                    momenta = [(i, j) for i in range(self.Lx // 2 + 1) for j in range(i, self.Ly // 2 + 1)]
                else:
                    momenta = [(i, j) for i in range(self.Lx // 2 + 1) for j in range(self.Ly // 2 + 1)]
                return [i for i, mom in enumerate(all_momenta) if mom in momenta]
            else:
                return LatticeBackend.arange(self.Ns).tolist()

        elif self.dim == 3:
            all_momenta = [(qx, qy, qz) for qx in range(self.Lx) for qy in range(self.Ly) for qz in range(self.Lz)]
            return LatticeBackend.arange(self.Ns).tolist()

    ################################### CALCULATORS ###################################

    def calculate_norm_sym(self):
        """
        Calculates the normalization factors considering symmetric momenta.
        """
        try:
            self.sym_norm   = {}
            self.sym_map    = {}
            if self.dim == 2:
                pbc_x, pbc_y, _ = self.periodic_flags()
                
                # We can swap kx and ky only if Lx == Ly and both directions are periodic (D4 symmetry)
                can_swap        = (self.Lx == self.Ly) and pbc_x and pbc_y
                
                # Initialize sym_norm with all possible irreducible momenta
                if can_swap:
                    for i in range(self.Lx // 2 + 1):
                        for j in range(i, self.Ly // 2 + 1):
                            self.sym_norm[(i, j)] = 0
                else:
                    for i in range(self.Lx // 2 + 1):
                        for j in range(self.Ly // 2 + 1):
                            self.sym_norm[(i, j)] = 0

                for y in range(self.Ly):
                    ky = min(y, self.Ly - y) if pbc_y else y
                    for x in range(self.Lx):
                        kx = min(x, self.Lx - x) if pbc_x else x
                        
                        mom = (kx, ky)
                        if can_swap and kx > ky:
                            mom = (ky, kx)
                        
                        if mom not in self.sym_norm:
                            self.sym_norm[mom] = 0
                            
                        self.sym_norm[mom]     += 1
                        self.sym_map[(x, y)]    = mom
        except Exception as e:
            print(f"Error in calculate_norm_sym: {e}")
            pass

    ################################### NEIGHBORS ###################################

    # ---------------------------------------------------------------------------------
    
    def site_index(self, x, y, z):
        """
        Convert (x, y, z) coordinates to a site index.
        Args:
            x (int): x-coordinate
            y (int): y-coordinate
            z (int): z-coordinate
        """
        return z * self.Lx * self.Ly + y * self.Lx + x
    
    # ---------------------------------------------------------------------------------
    
    def get_real_vec(self, x: int, y: int, z: int):
        """
        Returns the real vector for a given (x, y, z) coordinate.
        """
        return self._vectors[:, 0] * x + self._vectors[:, 1] * y + self._vectors[:, 2] * z

    # ---------------------------------------------------------------------------------

    def get_norm(self, x: int, y: int, z: int):
        """
        Returns the Euclidean norm of a real-space vector.
        """
        return LatticeBackend.sqrt(x**2 + y**2 + z**2)

    # ---------------------------------------------------------------------------------
    
    def get_nn_direction(self, site: int, direction: LatticeDirection):
        """
        Returns nearest neighbors in a given direction (X, Y, Z).
        Args:
            site (int): Site index
            direction (LatticeDirection): Direction to get the nearest neighbors
        """
        switcher = {
            LatticeDirection.X: self._nn[site][0],
            LatticeDirection.Y: self._nn[site][1] if self.dim >= 2 else self._nn[site][0],
            LatticeDirection.Z: self._nn[site][2] if self.dim == 3 else self._nn[site][0]
        }
        return switcher.get(direction, self._nn[site][0])
    
    # ---------------------------------------------------------------------------------
    
    def get_nn_forward_num_max(self):
        """Maximum number of forward nearest-neighbor bonds per square-lattice site."""
        return 2 * self.dim
    
    def get_nn_forward(self, site: int, num: int = -1):
        """ Returns the forward nearest neighbors of a given site. """
        if num < 0:
            return self._nn_forward[site]
        return self._nn_forward[site][num] if num < len(self._nn_forward[site]) else None

    def get_nnn_forward(self, site, num : int = -1):
        ''' Returns the forward next-nearest neighbors of a given site '''
        if num < 0:
            return self._nnn_forward[site]
        return self._nnn_forward[site][num] if num < len(self._nnn_forward[site]) else None

    # ---------------------------------------------------------------------------------
    #! Calculate the nearest neighbors
    # ---------------------------------------------------------------------------------
    
    def _axial_neighbor_row(self, site, step, periodic):
        """Compute one row in positive-then-negative axis order."""
        lengths = (self.Lx, self.Ly, self.Lz)
        coords = (site % self.Lx, (site // self.Lx) % self.Ly, site // (self.Lx * self.Ly))
        row = []
        for axis in range(2 * self.dim):
            direction = axis % self.dim
            shifted = list(coords)
            shifted[direction] += step if axis < self.dim else -step
            if not periodic[direction] and not 0 <= shifted[direction] < lengths[direction]:
                row.append(-1)
                continue
            shifted[direction] %= lengths[direction]
            row.append(self.site_index(*shifted))
        return row

    def _axial_neighbors(self, step: int, pbcx: bool, pbcy: bool, pbcz: bool):
        """Return stored rows or rule views, using -1 at open edges."""
        periodic = (pbcx, pbcy, pbcz)
        if self.storage == "rules":
            return (_AxialNeighborRows(self, step, periodic),
                    _AxialNeighborRows(self, step, periodic, forward=True))
        neighbors = [self._axial_neighbor_row(site, step, periodic) for site in range(self.Ns)]
        return neighbors, [row[:self.dim] for row in neighbors]

    def calculate_nn_in(self, pbcx: bool, pbcy: bool, pbcz: bool):
        """Calculate axial nearest neighbors in +x,+y,+z,-x,-y,-z order."""
        self._nn, self._nn_forward = self._axial_neighbors(1, pbcx, pbcy, pbcz)
        return self._nn

    # ---------------------------------------------------------------------------------
    #! Calculate the next-nearest neighbors
    # ---------------------------------------------------------------------------------
    
    def calculate_nnn_in(self, pbcx: bool, pbcy: bool, pbcz: bool):
        """Calculate axial neighbors two cells away; diagonals are not included."""
        self._nnn, self._nnn_forward = self._axial_neighbors(2, pbcx, pbcy, pbcz)
        return self._nnn

    def iter_bonds(self, *, order=1):
        """iter_bonds(*, order=1) -> directional axial Bond records.

        Generate positive axial displacements directly from cell rules. Order
        two means displacement two. Retain self-bonds, parallel bonds, and
        integer boundary winding, including multiple wraps on short axes.
        """
        from .bonds import Bond
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2.")
        lengths = (self.Lx, self.Ly, self.Lz)
        periodic = self.periodic_flags()
        for site in range(self.Ns):
            coords = (site % self.Lx, (site // self.Lx) % self.Ly, site // (self.Lx * self.Ly))
            for axis in range(self.dim):
                shifted = list(coords)
                shifted[axis] += order
                if not periodic[axis] and shifted[axis] >= lengths[axis]:
                    continue
                winding = [0, 0, 0]
                winding[axis], shifted[axis] = divmod(shifted[axis], lengths[axis])
                yield Bond(site, self.site_index(*shifted), tuple(winding), order=order, color=axis)

    def iter_diagonal_bonds(self):
        """iter_diagonal_bonds() -> directional diagonal Bond records.

        Yield the two square diagonals (1, 1) and (1, -1) in two dimensions.
        Colors zero and one label the two directions; order is two. Winding
        counts positive crossings of periodic boundaries. Retain parallel bonds
        on short periodic axes, as ``iter_bonds`` does for axial bonds.
        """
        from .bonds import Bond
        if self.dim != 2:
            raise ValueError("diagonal bonds are defined in two dimensions only.")
        lengths     = (self.Lx, self.Ly)
        periodic    = self.periodic_flags()
        
        # Iterate over all sites and compute diagonal neighbors
        for site in range(self.Ns):
            coords = (site % self.Lx, (site // self.Lx) % self.Ly)
            for color, steps in enumerate(((1, 1), (1, -1))):
                winding     = [0, 0, 0]
                target      = []
                for axis, step in enumerate(steps):
                    value   = coords[axis] + step
                    if periodic[axis]:
                        winding[axis], value = divmod(value, lengths[axis])
                    elif not 0 <= value < lengths[axis]:
                        break
                    target.append(value)
                else:
                    yield Bond(site, self.site_index(*target, 0), tuple(winding), order=2, color=color)

    def _cell_rules(self, order):
        """Axial representatives for pair-winding and typed topology queries."""
        from .connectivity import CellBondRule
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2.")
        return tuple(CellBondRule(0, 0, tuple(order if axis == d else 0 for d in range(3)), axis)
                     for axis in range(self.dim))

    def hopping_matrix_with_flux(self, *, include_nnn=False, sparse=False):
        """hopping_matrix_with_flux(*, include_nnn=False, sparse=False) -> matrix.

        Sum unit forward axial hoppings and their Hermitian conjugates. Preserve
        multiplicity and exact winding, including on one- and two-site axes.
        """
        from .bonds import hopping_matrix
        result = hopping_matrix(self, sparse=sparse)
        if include_nnn:
            result += hopping_matrix(self, order=2, sparse=sparse)
        return result
        
    # ---------------------------------------------------------------------------------

    @staticmethod
    def dispersion(k):
        """
        Simple nearest-neighbour tight-binding/spin-wave-like dispersion for the
        square lattice. Accepts k as (2,) or (...,2) array and returns same-shaped
        scalar or array of energies.
        """
        k = np.asarray(k)
        if k.ndim == 1:
            kx, ky = k[0], k[1]
            return 2.0 * (2.0 - np.cos(kx) - np.cos(ky))
        else:
            kx = k[..., 0]
            ky = k[..., 1]
            return 2.0 * (2.0 - np.cos(kx) - np.cos(ky))
    
# -------------------------------------------------------------------------------------
