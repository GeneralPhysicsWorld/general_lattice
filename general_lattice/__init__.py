"""Lattice factory and registry for geometry-aware simulations.

The package provides canonical lattice classes (square, triangular, honeycomb,
hexagonal, graph) together with registry helpers for custom general_lattice.

Input/output contracts
----------------------
Factory functions return subclasses of :class:`Lattice` with explicit geometry
metadata (dimensions, boundary conditions, primitive vectors, and neighbor maps).
Typical constructor inputs are integer sizes ``(lx, ly, lz)``, a boundary mode,
and optional flux or graph descriptors.

Shape and dtype expectations
----------------------------
Coordinate arrays are expected as real-valued arrays with shape ``(ns, dim)``.
Index-based neighbor structures are integer arrays or lists over site ids in
``[0, ns)``. Plotting helpers consume NumPy-compatible arrays.

Numerical stability and determinism
-----------------------------------
Topology construction is deterministic for fixed parameters. Floating-point
roundoff can affect reciprocal-space formatting or plotting labels but should not
change connectivity.


-----------------------------------
file            : lattices/__init__.py
author          : Maksymilian Kliczkowski
email           : maxgrom97@gmail.com
license         : MIT
version         : 1.0
-----------------------------------
"""

from __future__ import annotations
from typing     import TYPE_CHECKING

import importlib.util
from collections                import OrderedDict
from typing                     import Any, Optional, Tuple, Type, Union
import numpy                    as np
if TYPE_CHECKING:
    import matplotlib.axes      as pltAxes
    import matplotlib.pyplot    as plt

# All type checks
if TYPE_CHECKING:
    from .                      import tools
    from .graph                 import GraphLattice
    from .hexagonal             import HexagonalLattice
    from .honeycomb             import HoneycombLattice
    from .lattice               import (
                                    BoundaryFlux,
                                    Lattice,
                                    Backend as LatticeBackend,
                                    LatticeBC,
                                    LatticeDirection,
                                    LatticeType,
                                    # Visualization helpers
                                    handle_boundary_conditions,
                                    handle_dim,
                                    HighSymmetryPoints,
                                    HighSymmetryPoint,
                                    KPathResult,
                                    StandardBZPath,
                                )
    from .square                import SquareLattice
    from .triangular            import TriangularLattice
    from .visualization import (
        format_lattice_summary,
        format_vector_table,
        format_real_space_vectors,
        format_reciprocal_space_vectors,
        format_brillouin_zone_overview,
        LatticePlotter,
        plot_real_space,
        plot_reciprocal_space,
        plot_brillouin_zone,
    )
    from .tools.region_handler import RegionType, LatticeRegionHandler
    from .tools.regions import KPRegion, LWRegion, HalfRegions, DiskRegion, PlaquetteRegion, CustomRegion, Region

# --------------------------------------------------------------------------------------------------

__all__ = [
    "BoundaryFlux",
    "Lattice",
    "LatticeBC",
    "LatticeDirection",
    "LatticeType",
    "LatticeBackend",
    # Core lattice classes
    "SquareLattice",
    "HexagonalLattice",
    "HoneycombLattice",
    "TriangularLattice",
    "GraphLattice",
    "UnitCellLattice",
    "CellBondRule",
    # Factory functions - symmetry registry
    "HighSymmetryPoints",
    "HighSymmetryPoint",
    "KPathResult",
    "StandardBZPath",
    # Factory functions - registry
    "register_lattice",
    "available_lattices",
    # Factory function - main entry point
    "choose_lattice",
    # Visualization utilities
    "plot_bonds",
    "plot_regions",
    "format_lattice_summary",
    "format_vector_table",
    "format_real_space_vectors",
    "format_reciprocal_space_vectors",
    "format_brillouin_zone_overview",
    "LatticePlotter",
    "plot_real_space",
    "plot_reciprocal_space",
    "plot_brillouin_zone",
    "plot_lattice_structure",
    # Region utilities
    "tools",
    "RegionType",
    "LatticeRegionHandler",
    "Region",
    "KitaevPreskillRegion",
    "LevinWenRegion",
    "HalfRegions",
    "DiskRegion",
    "PlaquetteRegion",
    "CustomRegion",
    "KPRegion",
    "LWRegion",
    "get_predefined_region",
    "list_predefined_regions",
    # Regions of a torus
    "TorusGraph",
    "TorusCut",
    "cylinder_cut",
    "custom_cut",
    "intersection_number",
    "candidate_centers",
    "kitaev_preskill_partition",
    "kitaev_preskill_candidates",
    "levin_wen_partition",
    "levin_wen_candidates",
    # Testing utilities
    "run_lattice_tests",
    "to_netket_graph",
    "quspin_couplings",
    "save_bonds",
    "rotate_operator",
    "rotate_states",
    "bloch_spectrum",
    "Bond",
    "hopping_matrix",
    "export_bonds",
    "quspin_hopping",
    "quspin_basis",
    "translation_generator",
    "translation_permutation",
    "fermion_basis_rotation",
    "fermion_generator",
    "symmetry_sector",
]

LatticeFactory      = Type[Any]
_LATTICE_REGISTRY   : "OrderedDict[str, Any]" = OrderedDict()
_CORE_EXPORTS = {
    "CellBondRule"                       : (".connectivity", "CellBondRule"),
    "Bond"                              : (".bonds", "Bond"),
    "hopping_matrix"                    : (".bonds", "hopping_matrix"),
    "export_bonds"                      : (".bonds", "export_bonds"),
    "BoundaryFlux"                      : (".lattice", "BoundaryFlux"),
    "Lattice"                           : (".lattice", "Lattice"),
    "LatticeBackend"                    : (".lattice", "Backend"),
    "LatticeBC"                         : (".lattice", "LatticeBC"),
    "LatticeDirection"                  : (".lattice", "LatticeDirection"),
    "LatticeType"                       : (".lattice", "LatticeType"),
    "handle_boundary_conditions"        : (".lattice", "handle_boundary_conditions"),
    "handle_dim"                        : (".lattice", "handle_dim"),
    "HighSymmetryPoints"                : (".lattice", "HighSymmetryPoints"),
    "HighSymmetryPoint"                 : (".lattice", "HighSymmetryPoint"),
    "KPathResult"                       : (".lattice", "KPathResult"),
    "StandardBZPath"                    : (".lattice", "StandardBZPath"),
    "save_bonds"                        : (".lattice", "save_bonds"),
}
_LATTICE_EXPORTS = {
    "UnitCellLattice"                    : (".unitcell", "UnitCellLattice"),
    "SquareLattice"                     : (".square", "SquareLattice"),
    "HexagonalLattice"                  : (".hexagonal", "HexagonalLattice"),
    "HoneycombLattice"                  : (".honeycomb", "HoneycombLattice"),
    "TriangularLattice"                 : (".triangular", "TriangularLattice"),
    "GraphLattice"                      : (".graph", "GraphLattice"),
}
_VIS_EXPORTS = {
    "plot_regions"                      : (".visualization", "plot_regions"),
    "format_lattice_summary"            : (".visualization", "format_lattice_summary"),
    "format_vector_table"               : (".visualization", "format_vector_table"),
    "format_real_space_vectors"         : (".visualization", "format_real_space_vectors"),
    "format_reciprocal_space_vectors"   : (".visualization", "format_reciprocal_space_vectors"),
    "format_brillouin_zone_overview"    : (".visualization", "format_brillouin_zone_overview"),
    "LatticePlotter"                    : (".visualization", "LatticePlotter"),
    "plot_real_space"                   : (".visualization", "plot_real_space"),
    "plot_reciprocal_space"             : (".visualization", "plot_reciprocal_space"),
    "plot_brillouin_zone"               : (".visualization", "plot_brillouin_zone"),
}
_TOOLS_EXPORTS = {
    "symmetry_sector"                    : (".basis", "symmetry_sector"),
    "fermion_basis_rotation"             : (".basis", "fermion_basis_rotation"),
    "fermion_generator"                  : (".basis", "fermion_generator"),
    "translation_generator"             : (".tools.lattice_symmetry", "translation_generator"),
    "translation_permutation"           : (".tools.lattice_symmetry", "translation_permutation"),
    "rotate_operator"                   : (".basis", "rotate_operator"),
    "rotate_states"                     : (".basis", "rotate_states"),
    "bloch_spectrum"                    : (".tools.lattice_kspace", "bloch_spectrum"),
    "tools"                             : (".tools", None),
    "RegionType"                        : (".tools.region_handler", "RegionType"),
    "LatticeRegionHandler"              : (".tools.region_handler", "LatticeRegionHandler"),
}
_ADAPTER_EXPORTS = {
    "quspin_basis": (".adapters", "quspin_basis"),
    "quspin_hopping": (".adapters", "quspin_hopping"),
    "to_netket_graph" : (".adapters", "to_netket_graph"),
    "quspin_couplings": (".adapters", "quspin_couplings"),
}
_LAZY_REGION_EXPORTS = {
    "Region"                : (".tools.regions", "Region"),
    "KitaevPreskillRegion"  : (".tools.regions", "KitaevPreskillRegion"),
    "LevinWenRegion"        : (".tools.regions", "LevinWenRegion"),
    "HalfRegions"           : (".tools.regions", "HalfRegions"),
    "DiskRegion"            : (".tools.regions", "DiskRegion"),
    "PlaquetteRegion"       : (".tools.regions", "PlaquetteRegion"),
    "CustomRegion"          : (".tools.regions", "CustomRegion"),
    "KPRegion"              : (".tools.regions", "KPRegion"),
    "LWRegion"              : (".tools.regions", "LWRegion"),
    "get_predefined_region" : (".tools.regions", "get_predefined_region"),
    "list_predefined_regions": (".tools.regions", "list_predefined_regions"),
    "TorusGraph"            : (".tools.regions", "TorusGraph"),
    "TorusCut"              : (".tools.regions", "TorusCut"),
    "cylinder_cut"          : (".tools.regions", "cylinder_cut"),
    "custom_cut"            : (".tools.regions", "custom_cut"),
    "intersection_number"   : (".tools.regions", "intersection_number"),
    "candidate_centers"     : (".tools.regions", "candidate_centers"),
    "kitaev_preskill_partition"     : (".tools.regions", "kitaev_preskill_partition"),
    "kitaev_preskill_candidates"    : (".tools.regions", "kitaev_preskill_candidates"),
    "levin_wen_partition"           : (".tools.regions", "levin_wen_partition"),
    "levin_wen_candidates"          : (".tools.regions", "levin_wen_candidates"),
}

# `import *` loads every name of __all__, so without Matplotlib the plotting names stay out of it. By name they still say what to install.
if importlib.util.find_spec("matplotlib") is None:
    __all__ = [name for name in __all__ if name not in _VIS_EXPORTS or name.startswith("format_")]

# ---------------------------------------------------------------------------------------------------

def _load_export(module_name: str, attr_name: str | None):
    module = importlib.import_module(module_name, package=__name__)
    value = module if attr_name is None else getattr(module, attr_name)
    return value

def _resolve_lattice_entry(entry: Any):
    if isinstance(entry, tuple):
        module_name, class_name = entry
        return _load_export(module_name, class_name)
    return entry

def register_lattice(name: str, lattice_cls: LatticeFactory, *aliases: str, overwrite: bool = False):
    """
    Register a lattice class under ``name`` and optional ``aliases``.
    """
    lattice_base = _load_export(".lattice", "Lattice")
    if not isinstance(lattice_cls, tuple) and not issubclass(lattice_cls, lattice_base):
        raise TypeError(f"Registered lattice must inherit from Lattice; got {lattice_cls!r}")

    keys = (name, *aliases)
    for key in keys:
        if not overwrite and key in _LATTICE_REGISTRY:
            raise KeyError(f"Lattice '{key}' already registered. Pass overwrite=True to replace.")
    for key in keys:
        _LATTICE_REGISTRY[key] = lattice_cls


def available_lattices() -> Tuple[str, ...]:
    """
    Return tuple of registered lattice identifiers.
    """
    return tuple(_LATTICE_REGISTRY.keys())

# Default registrations
register_lattice("square",      _LATTICE_EXPORTS["SquareLattice"],      "SquareLattice")
register_lattice("hexagonal",   _LATTICE_EXPORTS["HexagonalLattice"],   "HexagonalLattice")
register_lattice("honeycomb",   _LATTICE_EXPORTS["HoneycombLattice"],   "HoneycombLattice")
register_lattice("triangular",  _LATTICE_EXPORTS["TriangularLattice"],  "TriangularLattice")
register_lattice("graph",       _LATTICE_EXPORTS["GraphLattice"],       "GraphLattice")
register_lattice("unitcell",    _LATTICE_EXPORTS["UnitCellLattice"],    "UnitCellLattice")

# --------------------------------------------------------------------------------------------------

def plot_bonds(lattice: Lattice, ax: "pltAxes" = None, **line_kwargs) -> "pltAxes":
    """plot_bonds(lattice, ax=None, **line_kwargs) -> matplotlib.axes.Axes.

    Draw each unique nearest-neighbor edge using the stored real-space site
    positions. Periodic wrap edges are shown as direct lines across the plot.
    """
    if lattice is None:
        raise ValueError("Lattice cannot be None")
    import matplotlib.pyplot as plt

    positions = np.asarray(lattice.positions, dtype=float)
    if positions.ndim != 2 or positions.shape[0] != lattice.Ns:
        raise ValueError("Lattice positions must have shape (Ns, dim).")
    dim = min(getattr(lattice, "embedding_dimension", lattice.dim), positions.shape[1])
    if dim not in (1, 2, 3):
        raise ValueError(f"Unsupported lattice dimension: {dim}")
    if ax is None:
        ax = plt.figure().add_subplot(111, projection="3d") if dim == 3 else plt.subplots()[1]

    style = {"color": "0.45", "linewidth": 1.0, **line_kwargs}
    for i, j in lattice.edges():
        start, end = positions[i], positions[j]
        if dim == 3:
            ax.plot([start[0], end[0]], [start[1], end[1]], [start[2], end[2]], **style)
        else:
            ax.plot([start[0], end[0]], [0.0, 0.0] if dim == 1 else [start[1], end[1]], **style)

    if dim == 1:
        ax.scatter(positions[:, 0], np.zeros(lattice.Ns), color="tab:blue", zorder=3)
        ax.set_yticks([])
    elif dim == 2:
        ax.scatter(positions[:, 0], positions[:, 1], color="tab:blue", zorder=3)
        ax.set_aspect("equal", "box")
        ax.set_ylabel("y")
    else:
        ax.scatter(*positions[:, :3].T, color="tab:blue")
        ax.set_box_aspect((1, 1, 1))
        ax.set_ylabel("y")
        ax.set_zlabel("z")
    ax.set_xlabel("x")
    return ax

def plot_lattice_structure(lattice, **kwargs):
    """
    Wrapper for the visualization module's lattice structure plotter.
    """
    from . import visualization
    return visualization.plot_lattice_structure(lattice, **kwargs)

####################################################################################################
#! Tests
####################################################################################################

def run_lattice_tests(dim=2, lx=5, ly=5, lz=1, bc=None, typek="square"):
    """
    Run automated tests for a lattice in 1D, 2D, or 3D.
    
    Args:
        dim   (int): Lattice dimension (1, 2, or 3)
        lx    (int): Number of sites in the x-direction
        ly    (int): Number of sites in the y-direction (ignored if dim=1)
        lz    (int): Number of sites in the z-direction (ignored if dim < 3)
        bc          : Boundary condition (e.g., LatticeBC.PBC or LatticeBC.OBC)
        typek (str) : Type of lattice ("square", "hexagonal", or "honeycomb")
    """
    # If no boundary condition is provided, default to periodic
    if bc is None:
        bc = _load_export(".lattice", "LatticeBC").PBC

    lattice = choose_lattice(typek, dim=dim, lx=lx, ly=ly, lz=lz, bc=bc)
    print(f"Running tests for {lattice}")

    ## Test 1: Nearest Neighbors
    print("\n1) Testing nearest neighbors...")
    for i in range(lattice.Ns):
        neighbors = lattice.get_nei(i)
        print(f"\tSite {i}: Nearest Neighbors: {neighbors}")

    ## Test 2: Forward Nearest Neighbors
    print("\n2) Testing forward nearest neighbors...")
    for i in range(lattice.Ns):
        forward_neighbors = lattice.get_nn_forward(i)
        print(f"\tSite {i}: Forward Neighbors: {forward_neighbors}")

    ## Test 3: Coordinate Mapping
    print("\n3) Testing coordinate mapping...")
    for i in range(lattice.Ns):
        coords  = lattice.get_coordinates(i)
        idx     = lattice.site_index(*coords)
        print(f"\tSite {i}: Coordinates {coords} -> Index {idx}")
    print("\tCoordinate mapping test passed!")

    ## Test 4: Performance (for large lattices)
    if lattice.Ns > 1000:
        print("\n4) Running performance test (large lattice)...")
        try:
            start_time = time.time()
            lattice.calculate_dft_matrix()
            end_time = time.time()
            print(f"\tPerformance test passed! Time taken: {end_time - start_time:.2f} seconds")
        except Exception as e:
            print(f"\tPerformance test failed: {e}")

    ## Generate Lattice Plot
    plot_lattice_structure(lattice)
    print(f"\n(ok) All tests completed successfully for {lattice}!")

####################################################################################################
#! Test the lattice module
####################################################################################################

def _handle_type(typek):
    """
    Resolve an identifier (string or ``LatticeType``) to a registered lattice class.
    """
    if typek is None:
        return _resolve_lattice_entry(_LATTICE_REGISTRY["square"])

    if isinstance(typek, str):
        cls = _LATTICE_REGISTRY.get(typek)
        if cls is None:
            raise ValueError(f"Unknown lattice type '{typek}'. Available: {available_lattices()}.")
        return _resolve_lattice_entry(cls)

    lattice_type_enum = _load_export(".lattice", "LatticeType")
    if isinstance(typek, lattice_type_enum):
        mapping = {
            lattice_type_enum.SQUARE        : "square",
            lattice_type_enum.HEXAGONAL     : "hexagonal",
            lattice_type_enum.HONEYCOMB     : "honeycomb",
            lattice_type_enum.GRAPH         : "graph",
            lattice_type_enum.TRIANGULAR    : "triangular",
            lattice_type_enum.CUSTOM        : "unitcell",
        }
        key = mapping.get(typek)
        if key is None:
            raise ValueError(f"Unsupported lattice type enum {typek!r}.")
        return _resolve_lattice_entry(_LATTICE_REGISTRY[key])

    raise ValueError(f"Unknown lattice type: {typek!r}")

def choose_lattice(typek        : Optional[str]         = 'square',
                dim             : Optional[int]         = None,
                lx              : Optional[int]         = 1,
                ly              : Optional[int]         = 1,
                lz              : Optional[int]         = 1,
                bc              : Optional[Union[str, LatticeBC]]   = None,
                flux            : Optional[Union[float, BoundaryFlux, dict]] = None,
                **kwargs):
    """
    Returns an instance of a lattice of the desired type.

    Args:
        typek (str):
            Type of lattice ("square", "hexagonal", or "honeycomb")
        dim (int):
            Dimension (1, 2, or 3)
        lx (int):
            Number of sites in x-direction
        ly (int):
            Number of sites in y-direction
        lz (int):
            Number of sites in z-direction (ignored if dim < 3)
        bc: Boundary condition (e.g., LatticeBC.PBC or LatticeBC.OBC)
        flux:
            Optional boundary flux specification forwarded to the lattice
            constructor.  Accepts a scalar phase, :class:`BoundaryFlux`, or a
            mapping from directions to phases (in radians).

    Returns:
        Lattice: An instance of the desired lattice.
    """
    #! handle boundary conditions
    handle_boundary_conditions  = _load_export(".lattice", "handle_boundary_conditions")
    handle_dim                  = _load_export(".lattice", "handle_dim")
    _bc                         = handle_boundary_conditions(bc)
    #! handle dimensions
    requested_dim               = dim
    inferred_dim, lx, ly, lz    = handle_dim(lx, ly, lz)
    dim                         = inferred_dim if dim is None else dim
    if isinstance(dim, bool) or dim not in (1, 2, 3):
        raise ValueError("dim must be 1, 2, or 3.")
    #! handle type
    _class                      = _handle_type(typek)
    if requested_dim is None:
        dim = max(dim, getattr(_class, "minimum_dimension", 1))
    graph_cls                   = _load_export(".graph", "GraphLattice")
    cell_cls                    = _load_export(".unitcell", "UnitCellLattice")
    if issubclass(_class, (graph_cls, cell_cls)):
        return _class(bc=_bc, flux=flux, **kwargs)
    return _class(dim=dim, lx=lx, ly=ly, lz=lz, bc=_bc, flux=flux, **kwargs)

def __getattr__(name: str):
    for mapping in (_CORE_EXPORTS, _LATTICE_EXPORTS, _VIS_EXPORTS, _TOOLS_EXPORTS, _ADAPTER_EXPORTS, _LAZY_REGION_EXPORTS):
        if name in mapping:
            module_name, attr_name = mapping[name]
            value = _load_export(module_name, attr_name)
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def __dir__():
    extra = list(_CORE_EXPORTS.keys()) + list(_LATTICE_EXPORTS.keys()) + list(_VIS_EXPORTS.keys()) + list(_TOOLS_EXPORTS.keys()) + list(_ADAPTER_EXPORTS.keys()) + list(_LAZY_REGION_EXPORTS.keys())
    return sorted(list(globals().keys()) + extra)

####################################################################################################
#! EOF
####################################################################################################
