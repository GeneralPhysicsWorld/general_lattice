r"""
How a set of sites sits on a torus: components, separation, winding cycles, contractible and cylinder regions.

Every bond carries its winding, the integer number of periodic boundaries that it crosses along each axis. The winding of a closed path is
the sum over its bonds. A path with winding zero can shrink to a point, and any other path runs around the torus. The cycle rank of a site
set is the number of independent windings of the closed paths inside it: 0 for a disk or an annulus around a hole, 1 for a cylinder, and 2 for
a set that runs around both directions.

-------------------------------------------------------------------------------
File        : general_lattice/tools/regions/torus.py
Author      : Maksymilian Kliczkowski
-------------------------------------------------------------------------------
"""

from    __future__  import annotations
from    collections import deque
from    math        import gcd
from    typing      import Iterable, List, NamedTuple, Optional, Sequence, Tuple

import  numpy       as np

Winding             = Tuple[int, int, int]
WindingAdjacency    = List[List[Tuple[int, Winding]]]

# -------------------------------------------------------------------------------
#! Winding cycles of a graph
# -------------------------------------------------------------------------------

class WindingCycles(NamedTuple):
    """WindingCycles(components, rank, winding) of the subgraph on a site set.

    components counts its connected components, rank its independent windings.
    winding is the primitive winding when rank is 1, with a positive first
    nonzero entry, and None otherwise.
    """

    components  : int
    rank        : int
    winding     : Optional[Winding]


def winding_adjacency(n_sites: int, edges: Iterable[Tuple[int, int, Winding]]) -> WindingAdjacency:
    """winding_adjacency(n_sites, edges) -> per site, its (neighbor, winding) pairs.

    edges holds (source, target, winding). Each edge enters once in both
    directions, however often it is listed. Edges between the same two sites
    with different windings stay distinct. A self-edge counts only if it winds.
    """
    adjacency   = [[] for _ in range(n_sites)]
    seen        = set()
    for source, target, winding in edges:
        forward     = (int(source), int(target), tuple(int(w) for w in winding))
        backward    = (forward[1], forward[0], tuple(-w for w in forward[2]))
        if forward in seen or (source == target and not any(winding)):
            continue
        seen.update((forward, backward))
        adjacency[forward[0]].append(forward[1:])
        adjacency[backward[0]].append(backward[1:])
    return adjacency


def winding_cycles(adjacency: WindingAdjacency, sites: Iterable[int]) -> WindingCycles:
    """winding_cycles(adjacency, sites) -> WindingCycles of the subgraph on sites.

    A search from one site of each component assigns to every site the winding
    of the path that reached it. An edge between two reached sites closes a
    cycle, whose winding is the mismatch of the two values along the edge.
    """
    sites       = set(sites)
    reached     = {}
    components  = 0
    windings    = set()
    for root in sorted(sites):
        if root in reached:
            continue
        components     += 1
        reached[root]   = (0, 0, 0)
        queue           = deque([root])
        while queue:
            site = queue.popleft()
            for neighbor, winding in adjacency[site]:
                if neighbor not in sites:
                    continue
                path = tuple(a + b for a, b in zip(reached[site], winding))
                if neighbor not in reached:
                    reached[neighbor] = path
                    queue.append(neighbor)
                elif path != reached[neighbor]:
                    windings.add(_primitive(tuple(a - b for a, b in zip(path, reached[neighbor]))))
    if len(windings) < 2:
        return WindingCycles(components, len(windings), next(iter(windings), None))
    return WindingCycles(components, int(np.linalg.matrix_rank(np.array(list(windings)))), None)


def _primitive(winding: Winding) -> Winding:
    """_primitive(winding) -> the winding over its greatest common divisor, first nonzero entry positive."""
    divisor = gcd(*winding)
    if next(w for w in winding if w) < 0:
        divisor = -divisor
    return tuple(w // divisor for w in winding)


def intersection_number(first: Sequence[int], second: Sequence[int]) -> int:
    """intersection_number(first, second) -> |p1 q2 - q1 p2| of two torus windings (p, q)."""
    return abs(int(first[0]) * int(second[1]) - int(first[1]) * int(second[0]))

# -------------------------------------------------------------------------------
#! The torus of a planar lattice
# -------------------------------------------------------------------------------

class TorusGraph:
    r"""TorusGraph(lattice, clusters=()) -> the nearest-neighbor graph of a planar periodic lattice.

    Parameters
    ----------
    lattice : Lattice
        A two-dimensional lattice, periodic along both axes, with bond windings.
    clusters : sequence of clusters
        Groups of sites that act as one unit, for example the supports of
        many-site operators. A cluster is a sequence of (site, x, y), with the
        unwrapped cell (x, y) of the site, and lists a site of its home cell
        first. Every pair of a cluster counts as joined when the cycles of a
        region are searched, so a region that holds a winding operator is not
        contractible even if its bonds do not close a winding path.

    Attributes
    ----------
    neighbors : list of list of int
        Nearest neighbors of each site, sorted and without repetition.
    """

    def __init__(self, lattice, clusters: Sequence[Sequence[Tuple[int, int, int]]] = ()):
        if lattice.dim != 2 or not all(lattice.periodic_flags()[:2]):
            raise ValueError("A torus needs a two-dimensional lattice, periodic along both axes.")
        edges = [(bond.source, bond.target, bond.winding) for bond in lattice.iter_bonds()]
        if any(winding is None for _, _, winding in edges):
            raise ValueError("A torus needs bonds with explicit windings.")

        self.lattice    = lattice
        self.clusters   = [[tuple(int(value) for value in entry) for entry in cluster] for cluster in clusters]
        self._bonds     = winding_adjacency(lattice.Ns, edges)
        self.neighbors  = [sorted({neighbor for neighbor, _ in row if neighbor != site}) for site, row in enumerate(self._bonds)]

        # The winding between two members of a cluster is the difference of the periodic images they lie in.
        for cluster in self.clusters:
            images  = [(site, x // lattice.Lx, y // lattice.Ly) for site, x, y in cluster]
            edges  += [(u, v, (vx - ux, vy - uy, 0)) for i, (u, ux, uy) in enumerate(images) for v, vx, vy in images[i + 1:]]
        self._joined    = winding_adjacency(lattice.Ns, edges)

    def site_set(self, sites: Iterable[int]) -> set:
        """site_set(sites) -> the sites as a set of int; IndexError outside the lattice."""
        selected = {int(site) for site in sites}
        if any(not 0 <= site < self.lattice.Ns for site in selected):
            raise IndexError("Region site outside the lattice.")
        return selected

    def complement(self, sites: Iterable[int]) -> List[int]:
        """complement(sites) -> the sorted sites of the lattice that are not in sites."""
        return sorted(set(range(self.lattice.Ns)) - self.site_set(sites))

    def components(self, sites: Iterable[int]) -> List[List[int]]:
        """components(sites) -> connected components over bonds, each sorted, by smallest site."""
        remaining   = self.site_set(sites)
        found       = []
        for root in sorted(remaining):
            if root not in remaining:
                continue
            remaining.remove(root)
            component   = [root]
            stack       = [root]
            while stack:
                for neighbor in self.neighbors[stack.pop()]:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.append(neighbor)
                        stack.append(neighbor)
            found.append(sorted(component))
        return found

    def is_connected(self, sites: Iterable[int]) -> bool:
        """is_connected(sites) -> whether the bonds join sites into one component. False for no sites."""
        return len(self.components(sites)) == 1

    def separates(self, barrier: Iterable[int], inside: Iterable[int], outside: Iterable[int]) -> bool:
        """separates(barrier, inside, outside) -> whether every path between the two sets meets barrier.

        False when either set is empty after the sites of barrier are removed.
        """
        barrier = self.site_set(barrier)
        inside  = self.site_set(inside) - barrier
        outside = self.site_set(outside) - barrier
        if not inside or not outside:
            return False
        return not any(inside & set(part) and outside & set(part) for part in self.components(self.complement(barrier)))

    def cycles(self, sites: Iterable[int], *, clusters: bool = False) -> WindingCycles:
        """cycles(sites, *, clusters=False) -> WindingCycles over bonds, or over bonds and clusters."""
        return winding_cycles(self._joined if clusters else self._bonds, self.site_set(sites))

    def is_contractible(self, sites: Iterable[int]) -> bool:
        """is_contractible(sites) -> whether sites hold no winding cycle and leave both cycles outside.

        Clusters count inside the region, bonds alone in its complement. False
        for no sites and for the whole lattice. The region need not be connected.
        """
        sites = self.site_set(sites)
        return bool(sites) and self.cycles(sites, clusters=True).rank == 0 and self.cycles(self.complement(sites)).rank == 2

    def classify(self, sites: Iterable[int]) -> Tuple[str, Optional[Tuple[int, int]]]:
        """classify(sites) -> (kind, winding) of the bipartition into sites and complement.

        "cylinder"
            Both sides are connected and hold one winding, the same for both.
            winding is that primitive pair (p, q).
        "contractible"
            One side is connected and holds no winding cycle. winding is None.
        "other"
            Everything else, also an empty side. winding is None.

        Clusters count on both sides.
        """
        inside  = self.cycles(sites, clusters=True)
        outside = self.cycles(self.complement(sites), clusters=True)
        if inside[:2] == outside[:2] == (1, 1) and inside.winding == outside.winding:
            return "cylinder", inside.winding[:2]
        if inside.components and outside.components and (1, 0) in (inside[:2], outside[:2]):
            return "contractible", None
        return "other", None

# -------------------------------------------------------------------------------
#! EOF
# -------------------------------------------------------------------------------
