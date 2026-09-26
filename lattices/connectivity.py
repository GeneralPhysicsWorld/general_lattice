"""Cell displacement rules shared by regular geometries."""

from dataclasses import dataclass
from collections.abc import Sequence
from operator import index
from numbers import Integral
import numpy as np

from .bonds import Bond


@dataclass(frozen=True, slots=True)
class CellBondRule:
    """CellBondRule(source_sub, target_sub, offset, color=0, weight=1).

    One oriented bond between basis sites in displaced cells. Offset contains
    one to three integer cell shifts; absent components are zero. The reverse
    bond is implicit and has conjugate weight. Weights multiply H[source,target].
    """

    source_sub: int
    target_sub: int
    offset: tuple[int, int, int]
    color: int = 0
    weight: complex = 1.0

    def __post_init__(self):
        for value in (self.source_sub, self.target_sub, self.color):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError("Basis indices and bond color must be nonnegative integers.")
        offset = tuple(self.offset)
        if not 1 <= len(offset) <= 3 or any(isinstance(d, bool) or not isinstance(d, Integral) for d in offset):
            raise ValueError("offset must contain one to three integer displacements.")
        weight = complex(self.weight)
        if not np.isfinite(weight):
            raise ValueError("Bond weight must be finite.")
        object.__setattr__(self, "offset", tuple(int(d) for d in offset) + (0,) * (3 - len(offset)))
        object.__setattr__(self, "weight", weight)
        for name in ("source_sub", "target_sub", "color"):
            object.__setattr__(self, name, int(getattr(self, name)))


class CellNeighborRows(Sequence):
    """Compute one neighbor row at a time from cell rules, with -1 at open edges."""

    __slots__ = ("lattice", "periodic", "outgoing")

    def __init__(self, lattice, rules, periodic, *, forward=False):
        self.lattice = lattice
        self.periodic = periodic
        outgoing = [[] for _ in range(len(lattice._basis))]
        for rule in rules:
            outgoing[rule.source_sub].append((rule.target_sub, rule.offset, rule.color, rule.weight))
            if not forward:
                outgoing[rule.target_sub].append((rule.source_sub, tuple(-d for d in rule.offset), rule.color, rule.weight.conjugate()))
        self.outgoing = tuple(tuple(row) for row in outgoing)

    def __len__(self):
        return self.lattice.Ns

    def resolve(self, site, target_sub, offset):
        nb = len(self.outgoing)
        cell = site // nb
        lengths = (self.lattice.Lx, self.lattice.Ly, self.lattice.Lz)
        coords = (cell % lengths[0], (cell // lengths[0]) % lengths[1], cell // (lengths[0] * lengths[1]))
        wrapped, winding = [], []
        for axis, displacement in enumerate(offset):
            target = coords[axis] + displacement
            if not self.periodic[axis] and not 0 <= target < lengths[axis]:
                return -1, (0, 0, 0)
            turns, position = divmod(target, lengths[axis])
            wrapped.append(position)
            winding.append(turns)
        target = ((wrapped[2] * lengths[1] + wrapped[1]) * lengths[0] + wrapped[0]) * nb + target_sub
        return target, tuple(winding)

    def __getitem__(self, site):
        if isinstance(site, slice):
            return [self[i] for i in range(*site.indices(len(self)))]
        site = index(site)
        if site < 0:
            site += len(self)
        if not 0 <= site < len(self):
            raise IndexError("Site outside the lattice.")
        return [self.resolve(site, target, offset)[0] for target, offset, _, _ in self.outgoing[site % len(self.outgoing)]]


def cell_neighbor_rows(lattice, rules, periodic):
    """Return eager rows or compact views under the lattice storage convention."""
    full = CellNeighborRows(lattice, rules, periodic)
    forward = CellNeighborRows(lattice, rules, periodic, forward=True)
    if lattice.storage == "rules":
        return full, forward
    return list(full), list(forward)


def iter_cell_bonds(lattice, rules, *, order):
    """Resolve oriented representatives, preserving winding and periodic multiplicity."""
    rows = CellNeighborRows(lattice, rules, lattice.periodic_flags(), forward=True)
    for site in range(lattice.Ns):
        for target_sub, offset, color, weight in rows.outgoing[site % len(rows.outgoing)]:
            target, winding = rows.resolve(site, target_sub, offset)
            if target >= 0:
                yield Bond(site, target, winding, weight=weight, order=order, color=color)
