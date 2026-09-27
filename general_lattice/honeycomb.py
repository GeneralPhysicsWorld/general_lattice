'''
Contains the Honeycomb lattice implementation.
This module defines the HoneycombLattice class, which extends the base Lattice class
to represent a 2D honeycomb lattice structure. It includes methods for calculating
nearest and next-nearest neighbors, as well as lattice vectors and coordinates.

---------------------------------
File        : lattices/honeycomb.py
Author      : Maksymilian Kliczkowski
Date        : 2025-11-01
License     : MIT
---------------------------------
'''

import  numpy   as np
from    typing  import Optional

try:
    from .                      import Lattice, LatticeBackend, LatticeBC, LatticeDirection, LatticeType
    from .tools.lattice_kspace  import HighSymmetryPoints
except ImportError:
    raise ImportError("Could not import Lattice base classes. Ensure the module is in the PYTHONPATH.")

################################### LATTICE IMPLEMENTATION #######################################

# X_BOND_NEI = 2
# Y_BOND_NEI = 1
# Z_BOND_NEI = 0
X_BOND_NEI = 0
Y_BOND_NEI = 1
Z_BOND_NEI = 2

class HoneycombLattice(Lattice):
    """
    Implementation of the Honeycomb Lattice.
    
    The honeycomb lattice is a 2D lattice with a hexagonal structure. The lattice consists of
    two sublattices (A and B) arranged in a hexagonal pattern. Nearest and next-nearest neighbors
    are computed based on a hexagonal unit cell.
    
    High-symmetry points in the Brillouin zone:
    - Gamma: 
        Zone center at (0, 0)
    - K:
        Dirac point at (2/3, 1/3) - hosts linear band crossings in graphene
    - K': 
        Other Dirac point at (1/3, 2/3)
    - M:    
        Edge midpoint at (1/2, 0)
    
    Default path: Γ -> K -> M -> Γ
    
    References:
        - Phys. Rev. Research 3, 013160 (2021)
        - Fig. 2, https://journals.aps.org/prresearch/pdf/10.1103/PhysRevResearch.3.013160
    
    Attributes:
        Lx, Ly, Lz: Number of lattice sites in x, y, and z directions.
        bc        : Boundary condition (e.g. PBC or OBC).
        a, c      : Lattice parameters.
        vectors   : Primitive lattice vectors.
        kvectors  : Reciprocal lattice vectors.
        rvectors  : Real-space vectors.
    """

    minimum_dimension = 2

    def __init__(self, lx=3, ly=1, *, lz=1, dim=2, bc='pbc', storage='eager', a=1.0, **kwargs):
        """
        Initialize a honeycomb lattice.
        
        Parameters
        ----------
        dim (int): 
            Lattice dimension (2 or 3)
        lx, ly, lz (int): 
            Lattice sizes in x, y, z directions.
        bc: 
            Boundary condition (e.g. LatticeBC.PBC or LatticeBC.OBC)
        """
        if dim not in (2, 3):
            raise ValueError("This geometry requires dim=2 or dim=3; use a square lattice for a chain.")
        if storage not in ("eager", "rules"):
            raise ValueError("storage must be 'eager' or 'rules'.")
        self.storage = storage
        self.a = float(a)
        if not np.isfinite(self.a) or self.a <= 0:
            raise ValueError("a must be finite and positive.")
        super().__init__(dim, lx, ly, lz, bc, **kwargs)

        self._type      = LatticeType.HONEYCOMB  # Lattice type

        # For the honeycomb lattice there are two sites per unit cell.
        self._ns        = 2 * self.Lx * self.Ly * self.Lz

        # Define lattice parameters
        # self._a1        = np.array([np.sqrt(3) * self.a / 2.0, 3 * self.a / 2.0, 0])
        # self._a2        = np.array([-np.sqrt(3) * self.a / 2.0, 3 * self.a / 2.0, 0])
        # self._a3        = np.array([0, 0, self.c])
        self._a1        = np.array([3 * self.a / 2.0,  +np.sqrt(3) * self.a / 2.0, 0])
        self._a2        = np.array([0,  np.sqrt(3) * self.a, 0])
        self._a3        = np.array([0, 0, self.c])
        
        self._basis     = np.array([
                            [0.0, 0.0, 0.0],                            # A sublattice  - first node in the unit cell
                            [self.a / 2.0, np.sqrt(3)*self.a/2.0, 0.0]  # B sublattice  - second node in the unit cell
                        ])

        # self._delta_x   = np.array([0.0, self.a, 0.0])
        # self._delta_y   = np.array([-np.sqrt(3)*self.a/2.0, -self.a/2.0, 0.0])
        # self._delta_z   = np.array([ np.sqrt(3)*self.a/2.0, -self.a/2.0, 0.0])
        self._delta_x   = np.array([self.a / 2.0, -np.sqrt(3)*self.a/2.0, 0.0])
        self._delta_y   = np.array([self.a / 2.0,  np.sqrt(3)*self.a/2.0, 0.0])
        self._delta_z   = np.array([-self.a, 0.0, 0.0])
        
        self.init(**kwargs)
        
    def __str__(self):
        return f"HON,{self.bc},d={self.dim},Ns={self.Ns},Lx={self.Lx},Ly={self.Ly},Lz={self.Lz}{self._flux_suffix}"

    def __repr__(self):
        return self.__str__()

    # ---------------------------------------------------------------------------------
    #! High-symmetry points
    # ---------------------------------------------------------------------------------

    def high_symmetry_points(self) -> Optional[HighSymmetryPoints]:
        """
        Return high-symmetry points for the honeycomb lattice.
        
        Returns
        -------
        HighSymmetryPoints
            High-symmetry points for the hexagonal Brillouin zone:
            - Γ (Gamma): Zone center (0, 0)
            - K: Dirac point at (2/3, 1/3) - hosts linear band crossings
            - K': Other Dirac point at (1/3, 2/3)
            - M: Edge midpoint at (1/2, 0)
            
            Default path: Γ -> K -> M -> Γ
        """
        return HighSymmetryPoints.honeycomb_2d()

    def contains_special_point(self, point, *, tol: float = 1e-12) -> bool:
        """Check if a honeycomb special point is present in the current k-grid."""
        return super().contains_special_point(point, tol=tol)

    ###################################

    def get_real_vec(self, x: int, y: int, z: int = 0):
        """
        Returns the real-space vector for a given (x, y, z) coordinate.
        """
        cell_x  = x                                     # cell x index
        # coordinates are stored as (x, 2*y + sublattice, z)
        cell_y  = y // 2                                # cell y index
        sub     = y % 2                                 # sublattice index (0 or 1)
        base    = cell_x * self._a1 + cell_y * self._a2 # base vector for the unit cell
        return base + self._basis[sub] + z * self._a3   # add z component

    def get_norm(self, x: int, y: int, z: int):
        """
        Returns the Euclidean norm of the real-space vector.
        """
        return np.linalg.norm(self.get_real_vec(x, y, z))

    def get_nn_direction(self, site, direction):
        """
        Returns the nearest neighbor in the specified direction.
        
        For the honeycomb lattice, we choose a mapping:
            LatticeDirection.X -> neighbor at index 0 of _nn[site]
            LatticeDirection.Y -> neighbor at index 1 of _nn[site]
            LatticeDirection.Z -> neighbor at index 2 of _nn[site]
        """
        mapping = { LatticeDirection.X: X_BOND_NEI, LatticeDirection.Y: Y_BOND_NEI, LatticeDirection.Z: Z_BOND_NEI }
        idx     = mapping.get(direction, -1)
        return self._nn[site][idx] if idx >= 0 and idx < len(self._nn[site]) else -1

    def get_nn_forward(self, site : int, num : int = -1):
        """
        Returns the forward nearest neighbor for the given site.
        
        (For honeycomb, this could be defined as the first neighbor in a chosen ordering.)
        """
        if hasattr(self, '_nn_forward') and self._nn_forward:
            if num < 0:
                return self._nn_forward[site]
            return self._nn_forward[site][num] if num < len(self._nn_forward[site]) else -1
        return -1

    def get_nnn_forward(self, site : int, num : int = -1):
        """
        Returns the forward next-nearest neighbor for the given site.
        """
        if hasattr(self, '_nnn_forward') and self._nnn_forward:
            if num < 0:
                return self._nnn_forward[site]
            return self._nnn_forward[site][num] if num < len(self._nnn_forward[site]) else -1
        return -1
    
    ################################### NEIGHBORHOOD CALCULATORS #######################################

    def _cell_rules(self, order):
        """Oriented representatives in cell coordinates; the reverse is implicit."""
        from .connectivity import CellBondRule
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2.")
        if order == 1:
            # Canonical Kitaev colors x=0, y=1, z=2; orient every bond A -> B.
            rules = [CellBondRule(0, 1, (-1, 0, 0), 0),
                     CellBondRule(0, 1, (0, -1, 0), 1),
                     CellBondRule(0, 1, (0, 0, 0), 2)]
        else:
            # The differences of NN cell offsets give six same-sublattice neighbors.
            offsets = ((1, 0, 0), (0, 1, 0), (1, -1, 0))
            rules = [CellBondRule(sub, sub, offset, color)
                     for sub in (0, 1) for color, offset in enumerate(offsets)]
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

    def calculate_norm_sym(self):
        """Uses base implementation."""
        self._spatial_norm = dict(enumerate(np.linalg.norm(self.rvectors, axis=1)))

    ################################### SYMMETRY & INDEXING #######################################

    def get_sym_pos(self, x, y, z):
        """
        Returns the symmetry-transformed position.
        """
        return (x + self.Lx - 1, y + 2 * self.Ly - 1, z + self.Lz - 1)

    def get_sym_pos_inv(self, x, y, z):
        """
        Returns the inverse symmetry-transformed position.
        """
        return (x - (self.Lx - 1), y - (2 * self.Ly - 1), z - (self.Lz - 1))

    def bond_type(self, s1: int, s2: int) -> int:
        """Return directional bond type (X_BOND_NEI, Y_BOND_NEI, Z_BOND_NEI) or -1."""
        if s2 == self._nn[s1][X_BOND_NEI]: return X_BOND_NEI
        if s2 == self._nn[s1][Y_BOND_NEI]: return Y_BOND_NEI
        if s2 == self._nn[s1][Z_BOND_NEI]: return Z_BOND_NEI
        return -1

    ###############################################################################################
    #! Plaquettes
    ###############################################################################################
    
    def calculate_plaquettes(self, open_bc: Optional[bool] = None):
        ''' Calculate the hexagonal plaquettes of the honeycomb lattice. '''
        
        if open_bc is None:
            # Default behavior should follow lattice boundary conditions:
            # for fully periodic XY boundaries we must include wrapped plaquettes.
            try:
                pbcx, pbcy, _   = self.periodic_flags()
                open_bc         = not (bool(pbcx) and bool(pbcy))
            except Exception:
                open_bc         = True

        X           = X_BOND_NEI
        Y           = Y_BOND_NEI
        Z           = Z_BOND_NEI

        # For your NN convention, an A-anchored CCW walk is:
        bond_cycle  = [Y, X, Z, Y, X, Z]

        plaquettes  = []
        seen        = set()

        for i in range(self.Ns):

            # Anchor on A sites (r=0)
            if self.sublattice(i) != 0:
                continue

            loop  = [i]
            cur   = i
            cur_y = cur // (2 * self.Lx)    # y coordinate on square lattice
            cur_x = (cur // 2) % self.Lx    # x coordinate on square lattice
            valid = True

            for ib, b in enumerate(bond_cycle):
                nxt = self.get_nn(cur, b)
                if self.wrong_nei(nxt):
                    valid = False
                    break
                
                if open_bc:
                    # Hexagon can only have x+1 or y+1 steps, not x-1 or y-1
                    # but it can also be current
                    nxt_y = nxt // (2 * self.Lx)
                    nxt_x = (nxt // 2) % self.Lx
                    if (nxt_x not in (cur_x - 1, cur_x)) or (nxt_y not in (cur_y, cur_y + 1)):
                        valid = False
                        break
                
                loop.append(nxt)
                cur = nxt

            # loop has 7 entries, last must equal start
            if not valid or loop[-1] != i:
                continue

            hex_sites = tuple(loop[:-1])          # 6 unique sites in order
            key       = tuple(sorted(hex_sites))  # dedup independent of rotation

            if key not in seen:
                seen.add(key)
                plaquettes.append(list(hex_sites))

        self._plaquettes = plaquettes
        return plaquettes

    @staticmethod
    def dispersion(k, a=1.0):
        """
        Honeycomb (graphene-like) nearest-neighbour dispersion magnitude.
        Computes |f(k)| where f = sum_{δ} exp(-i k·δ) for the three A->B vectors
        used by this lattice implementation.
        """
        k   = np.asarray(k)
        s3  = np.sqrt(3.0)
        d1  = np.array([a/2.0, -s3 * a / 2.0])
        d2  = np.array([a/2.0,  s3 * a / 2.0])
        d3  = np.array([-a, 0.0])
        def _f(kx, ky):
            z1 = np.exp(-1j * (kx * d1[0] + ky * d1[1]))
            z2 = np.exp(-1j * (kx * d2[0] + ky * d2[1]))
            z3 = np.exp(-1j * (kx * d3[0] + ky * d3[1]))
            return np.abs(z1 + z2 + z3)
        if k.ndim == 1:
            kx, ky = k[0], k[1]
            return _f(kx, ky)
        else:
            kx = k[..., 0]
            ky = k[..., 1]
            return _f(kx, ky)

# ---------------------------------------------------------------------------
#! EOF
# -------------------------------------------------------------------------
