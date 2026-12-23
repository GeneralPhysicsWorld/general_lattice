# Spatial and topological regions

Region methods select site ids. They do not compute entropy or establish topological order.

```python
from general_lattice import SquareLattice, LatticeRegionHandler

sample      = SquareLattice(lx=9, ly=9, bc="obc")
regions     = LatticeRegionHandler(sample)
disk        = regions.region_disk(center=[4, 4, 0], radius=3)
sectors     = regions.region_kitaev_preskill(origin=[4, 4, 0], radius=3)
ball        = regions.region_graph_ball(center=0, depth=2)
```

The handler also provides `region_half`, `region_fraction`, `region_quarter`, `region_sweep`, `region_sublattice`, and `region_plaquettes`. `list_predefined` lists the catalog of predefined regions and `get_predefined` builds one. A region object rejects an empty part, and predefined geometries too small to cut are left out.

Regions select on unwrapped Cartesian positions by default, so a periodic boundary does not wrap the selection. Minimum-image selection is explicit and can change the topology. Pass `pbc=True` to `region_disk()` or `use_pbc=True` to the topological selectors.

Kitaev-Preskill sectors `A`, `B`, and `C` partition a disk. Keys `AB`, `AC`, `BC`, and `ABC` contain the corresponding unions. For subsystem entropy $S_X$ of region `X`, the usual combination is

$$
S_A+S_B+S_C-S_{AB}-S_{AC}-S_{BC}+S_{ABC}\;.
$$

Geometric selection alone does not make this quantity a topological invariant. Its physical interpretation requires a suitable state and region sizes relative to the correlation length.

A sector holds the boundary where it starts, counterclockwise. A site within $10^{-9}$ rad below a boundary counts as lying on it, so rounding does not decide its sector. A site at the origin has no angle and counts as lying along $+x$. Levin-Wen cuts follow the same rule.

## Levin-Wen annular cuts

```python
from general_lattice import SquareLattice, LatticeRegionHandler

sample      = SquareLattice(lx=21, ly=21, bc="obc")
regions     = LatticeRegionHandler(sample)
lw          = regions.region_levin_wen(origin=[10, 10], inner_radius=3, outer_radius=8)
```

`A` and `C` cut the annulus at opposite angles, and `B` holds the two remaining side arcs. `ABC` is the closed annulus, while `AB` and `BC` each keep one cut open. The four-region combination is

$$
S_{ABC}-S_{AB}-S_{BC}+S_B\;.
$$

The selection follows the region topology of the [Levin-Wen construction](https://arxiv.org/abs/cond-mat/0510613). `cut_angle` sets the angular width and defaults to $\pi/3$, and `rotation` turns the cuts in the Cartesian XY plane. Radii obey $0<r_{\mathrm{inner}}<r_{\mathrm{outer}}$. A finite lattice must resolve both cuts and the disconnected arcs.

## Regions of a torus

On a small torus a disk can wrap around the lattice, and an annulus can have gaps. `TorusGraph` tests how a site set sits on a planar lattice that is periodic along both axes.

```python
import numpy as np
from general_lattice import HoneycombLattice, TorusGraph, cylinder_cut, kitaev_preskill_candidates, kitaev_preskill_partition

torus       = TorusGraph(HoneycombLattice(lx=4, ly=4))
kind, w     = torus.classify([0, 1])                                # ("contractible", None)
cut         = cylinder_cut(torus, "xy", width=1)                    # cut.A, cut.B, cut.winding == (1, -1)
pool        = kitaev_preskill_candidates(torus, n_max=10, rng=np.random.default_rng(0))
region      = kitaev_preskill_partition(torus, **pool[0].geometry)  # the same region again
```

Each bond carries a winding, the number of periodic boundaries that it crosses along each axis. The windings of a closed path add up to a pair $(p,q)$, which is zero for a path that can shrink to a point. The number of independent pairs inside a site set is its cycle rank. `torus.classify(sites)` sorts the bipartition into `sites` and the rest.

| Kind | Condition |
| --- | --- |
| `cylinder` | Both sides are connected and have cycle rank 1 with the same primitive $(p,q)$ |
| `contractible` | One side is connected and has cycle rank 0 |
| `other` | Every other case |

`torus.is_contractible(sites)` is stricter about the outside. The set has cycle rank 0 and its complement keeps rank 2, so a cross of a full row and a full column fails although its complement is a disk.

`cylinder_cut` returns a strip of unit cells along `x`, `y` or the diagonal `xy`, and `custom_cut` takes any site set. Both return a `TorusCut` with `A`, `B`, `kind` and `winding`. Two cylinder cuts with windings $(p_1,q_1)$ and $(p_2,q_2)$ cross $|p_1q_2-q_1p_2|$ times, which `intersection_number` gives.

`kitaev_preskill_partition` and `levin_wen_partition` take the arguments of the selectors above, use minimum-image distances and raise `ValueError` with the condition that fails. The outer radius must stay below the injectivity radius, and every region must have the number of boundary loops that its entropy combination assumes. `kitaev_preskill_candidates` and `levin_wen_candidates` scan centers, radii and angles and return the distinct valid partitions. The attribute `geometry` of a partition holds the arguments that build it.

The argument `clusters` of `TorusGraph` lists groups of sites that act as one unit, for example the supports of many-site operators. All members of a cluster count as joined. A region that holds a chain of clusters around the torus is then not contractible, even when its bonds do not close such a path.

## Winding-cycle diagnostics

A noncontractible nearest-neighbor cycle in the induced site graph makes the selection span the torus, which `lattice.is_spanning(sites)` reports. It tracks the exact winding and keeps parallel and winding self-bonds, because crossing a drawn boundary does not by itself close a winding cycle. The result says nothing about topological order in a quantum state.

`lattice.bond_winding(i, j, order=1)` gives the winding of the single bond that joins two sites. Two distinct windings between the same pair raise an error, so pick a bond from `iter_bonds()` instead. `order=2` reads the geometric second-neighbor rules.
