r"""
Kitaev-Preskill and Levin-Wen partitions of a torus, with their topology checked.

In a gapped phase the entropy of a region X is $S_X=\alpha L_X-b_X\gamma$ up to terms that vanish with its size. $L_X$ is the length of the
boundary, $b_X$ the number of its closed boundary loops, and $\gamma$ the topological entropy. Both partitions cancel the lengths and keep
$\gamma$, but only when every region has the assumed number of boundary loops.

- Kitaev-Preskill. A, B and C are three sectors of a disk that meet in one point. All seven regions are disks, with $b=1$, and
  $\gamma=-S_A-S_B-S_C+S_{AB}+S_{BC}+S_{AC}-S_{ABC}$.
- Levin-Wen. A and C are opposite sectors of an annulus, and B is the two arcs between them. AB and BC have $b=1$, B and ABC have $b=2$, and
  $\gamma=\tfrac12(S_{AB}+S_{BC}-S_B-S_{ABC})$.

On a small torus a circle of sites can wrap around the lattice, break into pieces or have gaps. The functions here return a partition only if
its regions are connected as assumed and the torus around it stays whole. This is a statement about the geometry, not about a state.

-------------------------------------------------------------------------------
File        : general_lattice/tools/regions/partitions.py
Author      : Maksymilian Kliczkowski
-------------------------------------------------------------------------------
"""

from    __future__  import annotations
from    typing      import Any, Dict, Iterable, List, Optional, Sequence, Type

import  numpy       as np

from    .region     import KitaevPreskillRegion, LevinWenRegion, Region
from    .torus      import TorusGraph

# -------------------------------------------------------------------------------
#! One partition
# -------------------------------------------------------------------------------

def kitaev_preskill_partition(torus: TorusGraph, origin: Sequence[float], radius: float, rotation: float = 0.0) -> KitaevPreskillRegion:
    """kitaev_preskill_partition(torus, origin, radius, rotation=0) -> checked KitaevPreskillRegion.

    The sectors are those of LatticeRegionHandler.region_kitaev_preskill with
    minimum-image distances. The arguments are kept in the attribute geometry,
    so kitaev_preskill_partition(torus, **region.geometry) builds the region
    again. ValueError names the condition that fails.
    """
    return _checked(torus, KitaevPreskillRegion, dict(origin=origin, radius=radius, rotation=rotation))


def levin_wen_partition(torus: TorusGraph, origin: Sequence[float], inner_radius: float, outer_radius: float, rotation: float = 0.0,
                        cut_angle: float = np.pi / 3) -> LevinWenRegion:
    """levin_wen_partition(torus, origin, inner_radius, outer_radius, ...) -> checked LevinWenRegion.

    The sectors are those of LatticeRegionHandler.region_levin_wen with
    minimum-image distances. geometry and errors are as for
    kitaev_preskill_partition.
    """
    geometry = dict(origin=origin, inner_radius=inner_radius, outer_radius=outer_radius, rotation=rotation, cut_angle=cut_angle)
    return _checked(torus, LevinWenRegion, geometry)


def _sectors(torus: TorusGraph, kind: Type[Region], geometry: Dict[str, Any]) -> Dict[str, List[int]]:
    """_sectors(torus, kind, geometry) -> the sites of A, B and C with minimum-image distances."""
    select  = torus.lattice.regions.region_levin_wen if kind is LevinWenRegion else torus.lattice.regions.region_kitaev_preskill
    chosen  = select(**geometry, use_pbc=True)
    return {label: chosen[label] for label in "ABC"}


def _region(kind: Type[Region], sectors: Dict[str, List[int]], geometry: Dict[str, Any]) -> Region:
    """_region(kind, sectors, geometry) -> the region, with geometry as Python floats and lists, ready for JSON."""
    return kind(**sectors, geometry={name: np.asarray(value, dtype=float).tolist() for name, value in geometry.items()})


def _checked(torus: TorusGraph, kind: Type[Region], geometry: Dict[str, Any]) -> Region:
    """_checked(torus, kind, geometry) -> the region, or ValueError with the condition that fails."""
    region  = _region(kind, _sectors(torus, kind, geometry), geometry)
    fault   = _fault(torus, region)
    if fault is not None:
        raise ValueError(f"Not a valid partition of the torus: {fault}.")
    return region

# -------------------------------------------------------------------------------
#! Topology checks
# -------------------------------------------------------------------------------


def _fault(torus: TorusGraph, region: Region) -> Optional[str]:
    """_fault(torus, region) -> the first condition that the partition breaks, or None."""
    outer = region.geometry.get("radius", region.geometry.get("outer_radius"))
    if not outer < torus.lattice.injectivity_radius:
        return f"the radius {outer:g} reaches the injectivity radius {torus.lattice.injectivity_radius:g}, where a disk meets its own image"
    if not torus.is_contractible(region.ABC):
        return "ABC is not contractible"
    if isinstance(region, LevinWenRegion):
        return _annulus_fault(torus, region)
    return _disk_fault(torus, region)


def _disk_fault(torus: TorusGraph, region: KitaevPreskillRegion) -> Optional[str]:
    """_disk_fault(torus, region) -> the condition of three sectors in a disk that fails, or None."""
    for label in region.keys():
        if not torus.is_connected(region[label]):
            return f"{label} is not connected"
    outside = torus.complement(region.ABC)
    if not torus.is_connected(outside):
        return "the complement of ABC is not connected"
    # An outside thinner than a sector is no bulk, so the entropy of ABC does not follow the area law that the combination cancels.
    if len(outside) < min(len(region.A), len(region.B), len(region.C)):
        return "the complement of ABC has fewer sites than any sector"
    return None


def _annulus_fault(torus: TorusGraph, region: LevinWenRegion) -> Optional[str]:
    """_annulus_fault(torus, region) -> the condition of four sectors in an annulus that fails, or None."""
    for label in ("A", "C", "AB", "BC", "ABC"):
        if not torus.is_connected(region[label]):
            return f"{label} is not connected"
    if len(torus.components(region.B)) != 2:
        return "B is not two arcs"
    if any(neighbor in region.C for site in region.A for neighbor in torus.neighbors[site]):
        return "A and C touch"
    # A sector that does not join the hole to the outside leaves the other three as a closed ring, with two boundary loops instead of one.
    for label in ("AB", "BC"):
        if not torus.is_connected(torus.complement(region[label])):
            return f"{label} closes around the hole"

    # The annulus must leave two parts: a hole without winding cycles, and an outside that holds both of them.
    parts   = torus.components(torus.complement(region.ABC))
    outside = [part for part in parts if torus.cycles(part).rank == 2]
    hole    = [site for part in parts if part not in outside for site in part]
    if len(outside) != 1 or torus.cycles(hole, clusters=True)[:2] != (1, 0):
        return "ABC does not separate one hole from the rest of the torus"
    return None

# -------------------------------------------------------------------------------
#! Pools of candidates
# -------------------------------------------------------------------------------

def candidate_centers(torus: TorusGraph, *, all_sites: bool = False) -> np.ndarray:
    """candidate_centers(torus, *, all_sites=False) -> (n, 2) array of centers for disks and annuli.

    Sites, midpoints of nearest neighbors and centroids of the clusters of the
    torus, for the first cell. A site at the center has no polar angle, so
    sectors need the other two kinds. all_sites=True takes every cell. Centers
    closer than 1e-6 count as one.
    """
    lattice     = torus.lattice
    positions   = lattice.positions
    seeds       = range(lattice.Ns if all_sites else max(1, len(lattice.basis)))
    steps       = [lattice.minimum_image_displacements(positions - positions[seed]) for seed in seeds]
    lengths     = np.array([np.linalg.norm(step, axis=1) for step in steps])
    lengths[lengths < 1e-9] = np.inf
    nearest     = lengths < lengths.min() * (1.0 + 1e-9)

    centers = [positions[list(seeds)]]
    for seed, step, chosen in zip(seeds, steps, nearest):
        centers.append(positions[seed] + 0.5 * step[chosen])
    periods = np.array([lattice.Lx * np.asarray(lattice.a1), lattice.Ly * np.asarray(lattice.a2)])
    for cluster in torus.clusters:
        if all_sites or cluster[0][1:] == (0, 0):
            members = [positions[site] + np.array([x // lattice.Lx, y // lattice.Ly]) @ periods for site, x, y in cluster]
            centers.append(np.mean(members, axis=0, keepdims=True))
    centers = np.vstack(centers)[:, :2]
    _, keep = np.unique(np.round(centers, 6), axis=0, return_index=True)
    return centers[np.sort(keep)]


def kitaev_preskill_candidates(torus: TorusGraph, *, n_angles: int = 6, n_radii: int = 4, min_size: int = 2, all_sites: bool = False,
                               n_max: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> List[KitaevPreskillRegion]:
    """kitaev_preskill_candidates(torus, ...) -> distinct valid Kitaev-Preskill partitions.

    Parameters
    ----------
    n_angles, n_radii : int
        Rotations over one sector, and radii from 0.35 to 0.99 of the
        injectivity radius, tried at every center of candidate_centers.
    min_size : int
        Smallest number of sites of A, B and C.
    all_sites : bool
        Centers in every cell, which adds the translated copies.
    n_max : int or None
        Largest number of partitions returned. They are drawn with rng, or are
        the first ones without it, which favors small radii.
    rng : numpy.random.Generator or None
        Generator of the draw.
    """
    radii       = np.linspace(0.35, 0.99, n_radii) * torus.lattice.injectivity_radius
    # At rotation pi the boundary between C and A lies along +x.
    rotations   = np.pi + np.linspace(0.0, 2.0 * np.pi / 3.0, n_angles, endpoint=False)
    geometries  = (dict(origin=center, radius=radius, rotation=rotation)
                   for center in candidate_centers(torus, all_sites=all_sites) for radius in radii for rotation in rotations)
    return _draw(_distinct(torus, KitaevPreskillRegion, geometries, {"A": min_size, "B": min_size, "C": min_size}), n_max, rng)


def levin_wen_candidates(torus: TorusGraph, *, n_angles: int = 6, n_radii: int = 4, min_size: int = 1, all_sites: bool = False,
                         n_max: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> List[LevinWenRegion]:
    """levin_wen_candidates(torus, ...) -> distinct valid Levin-Wen partitions.

    The inner radii run from 0.15 to 0.45 and the outer radii from 0.55 to 0.99
    of the injectivity radius, with n_radii values each. The rotations cover
    half a turn. A and C take 90 or 126 degrees each and hold at least min_size
    sites. The other parameters are those of kitaev_preskill_candidates.
    """
    reach       = torus.lattice.injectivity_radius
    inner       = np.linspace(0.15, 0.45, n_radii) * reach
    outer       = np.linspace(0.55, 0.99, n_radii) * reach
    turns       = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    # At rotation cut_angle / 2 - pi / 2 the sector A starts along +x.
    geometries  = (dict(origin=center, inner_radius=r_in, outer_radius=r_out, rotation=turn + (cut_angle - np.pi) / 2, cut_angle=cut_angle)
                   for center in candidate_centers(torus, all_sites=all_sites) for r_in in inner for r_out in outer
                   for turn in turns for cut_angle in (0.5 * np.pi, 0.7 * np.pi))
    return _draw(_distinct(torus, LevinWenRegion, geometries, {"A": min_size, "B": 1, "C": min_size}), n_max, rng)


def _distinct(torus: TorusGraph, kind: Type[Region], geometries: Iterable[Dict[str, Any]], min_sizes: Dict[str, int]) -> List[Region]:
    """_distinct(torus, kind, geometries, min_sizes) -> valid regions with different sectors, in order."""
    found = {}
    for geometry in geometries:
        sectors = _sectors(torus, kind, geometry)
        key     = tuple(tuple(sites) for sites in sectors.values())
        if key in found or any(len(sectors[label]) < max(1, size) for label, size in min_sizes.items()):
            continue
        region = _region(kind, sectors, geometry)
        if _fault(torus, region) is None:
            found[key] = region
    return list(found.values())


def _draw(regions: List[Region], n_max: Optional[int], rng: Optional[np.random.Generator]) -> List[Region]:
    """_draw(regions, n_max, rng) -> at most n_max regions, in their order."""
    if n_max is None or n_max >= len(regions):
        return regions
    if rng is None:
        return regions[:n_max]
    return [regions[index] for index in np.sort(rng.choice(len(regions), size=int(n_max), replace=False))]

# -------------------------------------------------------------------------------
#! EOF
# -------------------------------------------------------------------------------
