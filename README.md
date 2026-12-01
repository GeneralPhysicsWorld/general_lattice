# General Lattice

This module builds the geometry and the operator inputs for lattice and graph simulations: regular lattices, custom unit cells, weighted graphs, boundary twists, reciprocal space, basis transformations, subsystem regions, and plotting. Use the result directly in a numerical code, or pass it to NetKet and QuSpin.

| | |
| --- | --- |
| Import name | `general_lattice` |
| Python | 3.10 or later |
| Core dependencies | NumPy, SciPy |
| Optional dependencies | Matplotlib, NetKet, QuSpin, h5py, pytest |
| License | MIT |

## Installation

Install from a local checkout with

```sh
python -m pip install -e .
```

| Extra | Dependency | Capability |
| --- | --- | --- |
| `plot` | Matplotlib | Structure, bond, region, and reciprocal-space plots |
| `netket` | NetKet | Graph export |
| `quspin` | QuSpin | Many-body bases and Hamiltonian coupling inputs |
| `export` | h5py | HDF5 topology export |
| `test` | pytest | Test suite |

For example, `python -m pip install -e '.[plot,netket,quspin]'` installs plotting and both solver dependencies.

To include the library in another repository, add it as a Git submodule and install it in that project's environment.

```sh
git submodule add https://github.com/makskliczkowski/general_lattice.git external/general_lattice
python -m pip install -e external/general_lattice
```

A submodule commit fixes the library revision used by the parent project. Imports use the installed package without modifying `sys.path`.

## Quick start

```python
from general_lattice import SquareLattice, hopping_matrix, bloch_spectrum

lattice = SquareLattice(dim=2, lx=4, ly=4, bc="pbc")
assert lattice.Ns == 16

H                   = hopping_matrix(lattice, strength=-1.0, sparse=True)
energies, momenta   = bloch_spectrum(lattice, H)
```

`hopping_matrix` sums every physical bond and its Hermitian conjugate. Parallel periodic bonds, winding phases, and graph weights all survive that sum. The overall sign, the particle statistics, and any many-body normalization remain choices of the model.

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
