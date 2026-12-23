r"""
Cuts of a torus into two parts.

A cylinder cut splits the torus into two cylinders. Both parts then run around the torus with one common winding (p, q), and the boundary
between them is two closed loops of this winding. A custom cut takes any site set and reports what kind of cut it is.

-------------------------------------------------------------------------------
File        : general_lattice/tools/regions/cuts.py
Author      : Maksymilian Kliczkowski
-------------------------------------------------------------------------------
"""

from    __future__  import annotations
from    dataclasses import dataclass
from    itertools   import product
from    typing      import Iterable, Optional, Tuple

import  numpy       as np

from    .region     import Region
from    .torus      import TorusGraph

#: Cell direction (x, y) along which each cylinder cut counts its width.
_DIRECTIONS = {"x": (1, 0), "y": (0, 1), "xy": (1, 1)}


@dataclass
class TorusCut(Region):
    """TorusCut(A, B, name, kind, winding): a torus cut into A and its complement B.

    kind and winding come from TorusGraph.classify. winding is the pair (p, q)
    of a cylinder cut and None for the other kinds.
    """

    name    : str                       = "cut"
    kind    : str                       = "other"
    winding : Optional[Tuple[int, int]] = None

    def __repr__(self) -> str:
        return f"TorusCut({self.name}: |A|={len(self.A)}, |B|={len(self.B)}, {self.kind}, winding={self.winding})"


def custom_cut(torus: TorusGraph, sites: Iterable[int], name: str = "custom") -> TorusCut:
    """custom_cut(torus, sites, name="custom") -> TorusCut with A = sites, of any kind."""
    sites           = sorted(torus.site_set(sites))
    kind, winding   = torus.classify(sites)
    return TorusCut(A=sites, B=torus.complement(sites), name=name, kind=kind, winding=winding)


def cylinder_cut(torus: TorusGraph, direction: str = "x", *, width: Optional[int] = None, shift: int = 0) -> TorusCut:
    """cylinder_cut(torus, direction="x", *, width=None, shift=0) -> TorusCut of kind "cylinder".

    A is a strip of width cells that starts at cell shift. direction "x" counts
    cells along the first axis, so A runs around the second one, with winding
    (0, 1). "y" is the transverse cut, with winding (1, 0). "xy" counts x + y,
    with winding (1, -1), and needs Lx = Ly. The default width is half the
    lattice. ValueError when the strip or its complement is not one cylinder,
    as for a diagonal strip of width one on the square lattice.
    """
    if direction not in _DIRECTIONS:
        raise ValueError(f"direction must be one of {tuple(_DIRECTIONS)}, got {direction!r}.")
    lattice = torus.lattice
    if direction == "xy" and lattice.Lx != lattice.Ly:
        raise ValueError(f"The cut 'xy' needs Lx = Ly, got {lattice.Lx}x{lattice.Ly}.")
    period  = lattice.Ly if direction == "y" else lattice.Lx
    size    = max(1, period // 2) if width is None else int(width)
    if not 1 <= size < period:
        raise ValueError(f"The width along {direction!r} must be between 1 and {period - 1} cells, got {size}.")

    start   = int(shift) % period
    name    = f"cut_{direction}" + ("" if width is None else f"_w{size}") + (f"_s{start}" if start else "")
    cut     = custom_cut(torus, np.flatnonzero((_strip_index(torus, direction, period) - start) % period < size), name)
    if cut.kind != "cylinder":
        raise ValueError(f"The strip {name} of the {lattice.Lx}x{lattice.Ly} lattice is not a cylinder but {cut.kind!r}.")
    return cut


def _strip_index(torus: TorusGraph, direction: str, period: int) -> np.ndarray:
    """_strip_index(torus, direction, period) -> per site, the strip of width one that holds it.

    All sites of a cell share a strip when this strip is connected. Otherwise
    basis sites move to the next or the previous strip, as few as possible,
    until it is. On the honeycomb lattice this turns the disconnected dimers of
    a diagonal strip into a zigzag chain.
    """
    lattice     = torus.lattice
    n_basis     = max(1, len(lattice.basis))
    cell, basis = np.divmod(np.arange(lattice.Ns), n_basis)
    dx, dy      = _DIRECTIONS[direction]
    strip       = dx * (cell % lattice.Lx) + dy * (cell // lattice.Lx)
    moves       = sorted(product((0, 1, -1), repeat=n_basis - 1), key=lambda move: sum(map(abs, move)))
    for move in moves:
        index = (strip + np.array((0, *move))[basis]) % period
        if torus.is_connected(np.flatnonzero(index == 0)):
            return index
    return strip % period

# -------------------------------------------------------------------------------
#! EOF
# -------------------------------------------------------------------------------
