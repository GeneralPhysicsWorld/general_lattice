<div align="center">

# General Lattice

**Lattices, graphs and their operators for quantum simulations.**

[![Version](https://img.shields.io/github/v/tag/GeneralPhysicsWorld/general_lattice?label=version)](CHANGELOG.md)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Installation](INSTALLATION.md) | [Quick start](#quick-start) | [Gallery](#gallery) | [Reference](#what-it-provides) | [Conventions](docs/guide.md) | [Changelog](CHANGELOG.md)

<img src="docs/images/lattices.png" alt="Square, triangular, honeycomb and kagome lattices, the sites colored by sublattice" width="800">

</div>

General Lattice gives the sites, the bonds and the hopping matrix of a lattice or a graph. Use them directly in a numerical code, or pass them to NetKet and QuSpin.

- **Any geometry.** Chain, square, cubic, triangular and honeycomb lattices, your own unit cell, or a weighted graph.
- **Exact bonds.** Short periodic axes keep their parallel bonds, and each bond knows its winding.
- **Twisted boundaries.** A phase per axis, carried by the winding of the bonds.
- **Subsystems.** Half cuts, disks, and the Kitaev-Preskill and Levin-Wen partitions.
- **Few dependencies.** NumPy and SciPy. Plots, HDF5 and the solver adapters are optional.

## Install

```bash
pip install "general-lattice @ git+https://github.com/GeneralPhysicsWorld/general_lattice.git@v0.1.2"
```

[INSTALLATION.md](INSTALLATION.md) has the extras, conda, project dependencies and the move away from a submodule.

## Quick start

```python
from general_lattice import SquareLattice, hopping_matrix, bloch_spectrum

lattice = SquareLattice(dim=2, lx=4, ly=4, bc="pbc")
assert lattice.Ns == 16

H                   = hopping_matrix(lattice, strength=-1.0, sparse=True)
energies, momenta   = bloch_spectrum(lattice, H)
```

`hopping_matrix` sums every physical bond and its Hermitian conjugate. Parallel periodic bonds, winding phases, and graph weights all survive that sum. The overall sign, the particle statistics, and any many-body normalization remain choices of the model.

## Gallery

[docs/images/gallery.py](docs/images/gallery.py) draws every figure of this page, and compares the spectra with their closed forms first.

### Your own unit cell

A cell is its primitive vectors, its basis sites and its bonds. Each bond is given once, with the cell offset of its target. The kagome lattice has three sites and six bonds.

```python
import numpy            as np
from general_lattice    import CellBondRule, UnitCellLattice, hopping_matrix

a       = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
rules   = [CellBondRule(0, 1, (0, 0)), CellBondRule(0, 2, (0, 0)), CellBondRule(1, 2, (0, 0)),
           CellBondRule(1, 0, (1, 0)), CellBondRule(2, 0, (0, 1)), CellBondRule(1, 2, (1, -1))]

def kagome(extent, **options):
    return UnitCellLattice(a, extent, rules, basis=[[0, 0], a[0] / 2, a[1] / 2], **options)

H = hopping_matrix(kagome((6, 6)), strength=-1.0)
```

### Bands along a path

One cell with boundary phases $\phi_\mu = 2\pi f_\mu$ is the Bloch Hamiltonian at the momentum with fractional coordinates $f_\mu$. This gives smooth bands at any momentum.

```python
path                            = [("G", [0, 0, 0]), ("K", [2/3, 1/3, 0]), ("M", [1/2, 0, 0]), ("G", [0, 0, 0])]
_, distance, ticks, fractions   = kagome((1, 1)).bz_path(path)
bands = [np.linalg.eigvalsh(hopping_matrix(kagome((1, 1), flux={"x": 2*np.pi*fx, "y": 2*np.pi*fy}), strength=-1.0))
         for fx, fy, _ in fractions]
```

<div align="center">
<img src="docs/images/bands.png" alt="Honeycomb bands that touch at K, and kagome bands with a flat band at energy 2" width="680">
</div>

The honeycomb bands touch at $K$. The kagome lattice has a flat band at $E=2t$. Here $t$ is the hopping amplitude, and the matrix elements are $-t$.

### A twisted ring

```python
from general_lattice import SquareLattice, hopping_matrix

levels = [np.linalg.eigvalsh(hopping_matrix(SquareLattice(dim=1, lx=8, flux={"x": phase}), strength=-1.0))
          for phase in np.linspace(0, 2 * np.pi, 121)]
```

<div align="center">
<img src="docs/images/twist.png" alt="Eight energy levels of a ring against the boundary phase" width="380">
</div>

### Subsystems

```python
from general_lattice import TriangularLattice, plot_regions

sample      = TriangularLattice(dim=2, lx=11, ly=11, bc="obc")
center      = sample.positions.mean(axis=0)
half        = sample.regions.region_half("x")
disk        = sample.regions.region_disk(center, 3.2)
sectors     = sample.regions.region_kitaev_preskill(origin=center, radius=4.2)
fig, axis   = plot_regions(sample, {name: sectors[name] for name in "ABC"})     # needs the extra plot
```

<div align="center">
<img src="docs/images/regions.png" alt="A half cut, a disk and the three Kitaev-Preskill sectors of a triangular sample" width="720">
</div>

### Any graph

```python
from general_lattice import GraphLattice, hopping_matrix

network     = GraphLattice.from_edges(5, [(0, 1, 2.0), (1, 2), (2, 3, 0.5), (3, 4), (4, 0)])   # (i, j, weight)
energies    = np.linalg.eigvalsh(hopping_matrix(network, strength=-1.0))
```

<div align="center">
<img src="docs/images/graph.png" alt="A random graph with its weights as line widths, and its spectrum" width="600">
</div>

## What it provides

| Area | Entry points |
| --- | --- |
| Regular lattices | `SquareLattice`, `TriangularLattice`, `HoneycombLattice`, `HexagonalLattice` |
| Custom cells | `UnitCellLattice`, `CellBondRule` |
| Graphs | `GraphLattice` |
| Factory | `choose_lattice`, `register_lattice`, `available_lattices` |
| Bonds and hopping | `edges`, `iter_bonds`, `Bond`, `hopping_matrix` |
| Boundaries and flux | `LatticeBC`, `flux`, `BoundaryFlux` |
| Reciprocal space | `k_grid`, `kspace_from_realspace`, `bloch_spectrum`, `high_symmetry_points`, `bz_path` |
| Basis transformations | `rotate_operator`, `rotate_states`, `fermion_basis_rotation`, `symmetry_sector` |
| Symmetry | `translation_permutation`, `translation_generator` |
| Subsystem regions | `lattice.regions.region_disk` and the other `region_*` selectors |
| Regions of a torus | `TorusGraph`, `cylinder_cut`, `custom_cut`, `kitaev_preskill_candidates`, `levin_wen_candidates` |
| Plotting | `lattice.plot`, `LatticePlotter`, `plot_bonds`, `plot_regions` |
| Solver adapters | `to_netket_graph`, `quspin_couplings`, `quspin_hopping`, `quspin_basis` |
| Export | `export_bonds` for JSON, `save_bonds` for HDF5 |

Lattice extents count unit cells, so a cell contributes one site per basis element, and site ids start at zero. A neighbor row on an open boundary can contain `-1` in place of a missing neighbor. Skip those entries when you build an operator. `edges()` returns each undirected pair once, while `iter_bonds()` keeps the direction and the winding that periodic hopping needs.

### Boundary conditions and flux

| `bc` | Meaning |
| --- | --- |
| `pbc` | All periodic |
| `obc` | All open |
| `mbc` | x periodic, y and z open |
| `sbc` | y periodic, x and z open |

A `flux` specification selects twisted periodic boundaries. Phases are in radians. For a bond from site $i$ to site $j$ with weight $t$, integer winding $w_\mu$ along axis $\mu$, and boundary phase $\phi_\mu$, hopping assembly adds

$$
H_{ij}\mathrel{+}=t\exp\!\left(i\sum_\mu w_\mu\phi_\mu\right),\qquad H_{ji}\mathrel{+}=\left[t\exp\!\left(i\sum_\mu w_\mu\phi_\mu\right)\right]^*\;.
$$

```python
from general_lattice import SquareLattice, hopping_matrix

ring    = SquareLattice(lx=8, flux={"x": 0.3}, storage="rules")
H       = hopping_matrix(ring, strength=-1.0, sparse=True)
```

A boundary twist is not a magnetic-field gauge. A local Peierls phase comes from the complex weight of a cell rule or a graph edge.

### Subsystems and plotting

```python
from general_lattice import SquareLattice, format_lattice_summary, plot_regions

sample      = SquareLattice(lx=12, ly=12, bc="obc", storage="rules")
regions     = {"A": sample.regions.region_half("x"), "B": sample.regions.region_half("y")}
fig, axis   = plot_regions(sample, regions)
print(format_lattice_summary(sample))
```

Region selectors return site ids, or labeled mappings of site ids for the Kitaev-Preskill and Levin-Wen partitions. They choose geometry only, so entropy and topological order still need a state.

## Storage

`storage="eager"` keeps every neighbor row. `storage="rules"` computes one when it is read, and custom cells use rules by default. Sparse matrices are assembled bond by bond, and Bloch projection takes one momentum at a time, so neither path holds a dense connection matrix.

## Tests

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

## Documentation

- `docs/guide.md` lists the conventions by topic, one file per topic.
- `python -m general_lattice.examples.demo_lattice_plots --output demo_plots` writes the structure, region, and reciprocal-space figures.
- `notebook/visualise.ipynb` builds a lattice from geometry to plot.
