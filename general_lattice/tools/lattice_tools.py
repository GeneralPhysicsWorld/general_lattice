"""
Lattice Tools Module

This module provides utility functions for working with lattice structures in Python.

--------------------------------
File            : lattices/tools/lattice_tools.py
Author          : Maksymilian Kliczkowski
--------------------------------
"""

from enum   import Enum, auto
from typing import Any, Union, Tuple

# -----------------------------------------------------------------------------------------------------------
# LATTICE ENUMERATIONS
# -----------------------------------------------------------------------------------------------------------

class LatticeDirection(Enum):
    '''
    Enumeration for the lattice directions
    '''
    X = 0
    Y = 1
    Z = 2
    
    def __str__(self):      return str(self.name).lower()
    def __repr__(self):     return f"LatticeDirection.{self.name}"

# -----------------------------------------------------------------------------------------------------------

class LatticeBC(Enum):
    '''
    Enumeration for the boundary conditions in the lattice model.
    '''
    PBC         = auto()    # Periodic Boundary Conditions
    OBC         = auto()    # Open Boundary Conditions      
    MBC         = auto()    # Mixed Boundary Conditions     - periodic in X, open in Y and Z
    SBC         = auto()    # Special Boundary Conditions   - periodic in Y, open in X and Z
    TWISTED     = auto()    # Twisted Boundary Conditions   - twisted boundary conditions with fluxes

    @classmethod
    def from_periodic(cls, periodic_x: bool, periodic_y: bool) -> "LatticeBC":
        """Return the boundary condition of two periodic flags, open along z."""
        return {(False, False): cls.OBC, (True, False): cls.MBC, (False, True): cls.SBC, (True, True): cls.PBC}[(bool(periodic_x), bool(periodic_y))]

    def __str__(self):      return str(self.name).lower()
    def __repr__(self):     return self.__str__()

# -----------------------------------------------------------------------------------------------------------

class LatticeType(Enum):
    '''
    Contains all the implemented lattice types for the lattice model. 
    '''
    SQUARE      = auto()    # Square lattice
    HEXAGONAL   = auto()    # Hexagonal lattice
    HONEYCOMB   = auto()    # Honeycomb lattice
    GRAPH       = auto()    # Generic graph lattice (adjacency-defined)
    TRIANGULAR  = auto()    # Triangular lattice
    CHAIN       = auto()    # 1D chain lattice - is square lattice with ly=1, but having its own type for clarity and special handling in some cases
    CUSTOM      = auto()    # User-defined unit cell and displacement rules
    
    def __str__(self):      return str(self.name).lower()
    def __repr__(self):     return self.__str__()

# -----------------------------------------------------------------------------------------------------------
#! Boundary Conditions, Lattice Types, Directions
# -----------------------------------------------------------------------------------------------------------

def handle_twist_flux(flux: Union[None, dict, float, complex]):
    r"""
    Handles and normalizes the input for flux piercing the boundaries, which is relevant for twisted boundary conditions.
    Parameters:
    -----------
        flux (dict or float, optional):
            Flux piercing the boundaries. This can be a dictionary specifying the
            flux in each direction, or a single value applied to all directions.
    Returns:
    --------        
        dict: A dictionary containing the flux values for each direction (x, y, z).
    Raises:
        ValueError: If the provided flux is not in a recognized format.
    """
    from .lattice_flux import _normalize_flux_dict
    normalized = _normalize_flux_dict(flux)
    if normalized is None:
        return None
    return {direction.name.lower(): normalized.get(direction) for direction in LatticeDirection}


def handle_boundary_conditions(bc: Union[LatticeBC, Any], flux: Union[None, dict, float, complex] = None) -> Union[LatticeBC, Tuple[LatticeBC, dict]]:
    """
    Handles and normalizes the input for boundary conditions.
    Parameters:
    -----------
        bc (str, LatticeBC, or None):
            The boundary condition to handle. Can be a string
            ("pbc", "obc", "mbc", "sbc"), an instance of LatticeBC, or None.
        flux (dict or float, optional):
            Flux piercing the boundaries. This can be a dictionary specifying the
            flux in each direction, or a single value applied to all directions. Importantly, 
            this automatically implies **TWISTED** boundary conditions, so the `bc` parameter can be left as None or set to 'TWISTED' for clarity.        
    Returns:
    --------
        LatticeBC: The corresponding LatticeBC enum value for the given boundary condition.
    Raises:
        ValueError: If the provided boundary condition is not recognized.
    """

    # First, handle the flux to determine if we have twisted BCs
    twist_flux = handle_twist_flux(flux)

    if bc is None:
        bc = LatticeBC.PBC
    elif isinstance(bc, str):
        if bc.lower() == "pbc":     # PBC - X and Y directions are periodic (Z direction is periodic too)
            bc = LatticeBC.PBC
        elif bc.lower() == "obc":   # OBC - X and Y directions are open (Z direction is open too)
            bc = LatticeBC.OBC
        elif bc.lower() == "mbc":   # MBC - X direction is periodic, Y direction is open (Z direction is open)
            bc = LatticeBC.MBC
        elif bc.lower() == "sbc":   # SBC - X direction is open, Y direction is periodic (Z direction is open)
            bc = LatticeBC.SBC
        elif bc.lower() == "twisted" and flux is not None: # TWISTED - Twisted Boundary Conditions with specified fluxes
            bc = LatticeBC.TWISTED
        else:
            raise ValueError(f"Unknown boundary condition: {bc}")
    elif not isinstance(bc, LatticeBC):
        raise ValueError(f"Unknown boundary condition: {bc}")
    
    if twist_flux is not None:
        bc = LatticeBC.TWISTED  # If flux is specified, we automatically have twisted BCs
        return bc, twist_flux   # Return both the BC and the flux information for further processing
    
    return bc

def handle_boundary_conditions_detailed(bc: Union[LatticeBC, Any], flux: Union[None, dict, float, complex] = None) -> dict:
    """
    Handles and normalizes the input for boundary conditions, providing detailed
    information about the periodicity in each direction.
    
    Parameters
    ----------
    bc : str, LatticeBC, or None
        The boundary condition to handle.
    flux : dict or float, optional
        Flux piercing the boundaries.  Implies TWISTED BCs when not *None*.

    Returns
    -------
    dict
        ``{'x': bool_or_float, 'y': ..., 'z': ...}``
        For PBC/OBC/MBC/SBC directions are ``True``/``False``.
        For TWISTED directions the numeric flux value is stored instead.

    Raises
    ------
    ValueError
        If the provided boundary condition is not recognized.
    """

    bc = handle_boundary_conditions(bc, flux=flux)  # Normalize first

    if isinstance(bc, tuple):
        # TWISTED BCs with flux information
        bc, twist_flux = bc
        return {
            "x": twist_flux.get("x", 0.0),
            "y": twist_flux.get("y", 0.0),
            "z": twist_flux.get("z", 0.0)
        }

    if bc == LatticeBC.PBC:
        return {"x": True,  "y": True,  "z": True   }
    elif bc == LatticeBC.OBC:
        return {"x": False, "y": False, "z": False  }
    elif bc == LatticeBC.MBC:
        return {"x": True,  "y": False, "z": False  }
    elif bc == LatticeBC.SBC:
        return {"x": False, "y": True,  "z": False  }
    elif bc == LatticeBC.TWISTED:
        # TWISTED without flux dict -> treat all directions as periodic
        return {"x": True, "y": True, "z": True}
    else:
        raise ValueError(f"Unknown boundary condition: {bc}")

def handle_dim(lx, ly, lz):
    """
    Handles and normalizes the input for lattice dimensions.
    Parameters:
        lx (int):
            Number of sites in the x-direction.
        ly (int):
            Number of sites in the y-direction.
        lz (int):
            Number of sites in the z-direction.
    Returns:
        tuple: A tuple containing the dimensions (lx, ly, lz).
    """
    from numbers import Integral
    if any(isinstance(size, bool) or not isinstance(size, Integral) or size <= 0 for size in (lx, ly, lz)):
        raise ValueError("Lattice dimensions must be positive integers.")
    lx, ly, lz = int(lx), int(ly), int(lz)
    dim = 3 if lz > 1 else (2 if ly > 1 else 1)
    return dim, lx, ly, lz

# -----------------------------------------------------------------------------------------------------------
#! END OF FILE
# ----------------------------------------------------------------------------------------------------------
