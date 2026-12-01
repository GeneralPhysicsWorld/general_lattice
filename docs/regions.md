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

## Winding-cycle diagnostics

A noncontractible nearest-neighbor cycle in the induced site graph makes the selection span the torus, which `lattice.is_spanning(sites)` reports. It tracks the exact winding and keeps parallel and winding self-bonds, because crossing a drawn boundary does not by itself close a winding cycle. The result says nothing about topological order in a quantum state.

`lattice.bond_winding(i, j, order=1)` gives the winding of the single bond that joins two sites. Two distinct windings between the same pair raise an error, so pick a bond from `iter_bonds()` instead. `order=2` reads the geometric second-neighbor rules.
