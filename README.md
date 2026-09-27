# General Lattice

`general-lattice` provides geometry and operator inputs for lattice and graph simulations. It supports regular lattices, custom unit cells, weighted graphs, boundary twists, reciprocal space, basis transformations, subsystem selections, and plotting. Geometry can be used directly in a numerical code or passed to NetKet and QuSpin.

The Python import name is `general_lattice`. Python 3.10 or later, NumPy, and SciPy are required. Plotting, solver adapters, and HDF5 export have optional dependencies.

## Installation

Install from a local checkout with

```sh
python -m pip install -e .
```

To include the library in another repository, add it as a Git submodule and install it in that project's environment.

```sh
git submodule add https://github.com/makskliczkowski/general_lattice.git external/general_lattice
python -m pip install -e external/general_lattice
```

A submodule commit fixes the library revision used by the parent project. Imports use the installed package without modifying `sys.path`.

| Optional extra | Dependency | Capability |
| --- | --- | --- |
| `plot` | Matplotlib | Structure, bond, region, and reciprocal-space plots |
| `netket` | NetKet | Graph export |
| `quspin` | QuSpin | Many-body bases and Hamiltonian coupling inputs |
| `export` | h5py | HDF5 topology export |
| `test` | pytest | Test suite |

For example, `python -m pip install -e '.[plot,netket,quspin]'` installs plotting and both solver dependencies.

## Lattice types

Regular lattice extents count unit cells. Site ids are zero-based. The number of sites is `Ns`; it includes every basis site within each cell. Nearest-neighbor coordination below refers to the planar or axial bulk, before open boundaries remove bonds.

| Class | Geometry | Dimensions | Sites per cell | Nearest neighbors in the bulk |
| --- | --- | --- | --- | --- |
| `SquareLattice` | Chain, square lattice, or simple cubic lattice | 1, 2, 3 | 1 | Two per active axis |
| `TriangularLattice` | Triangular plane or stacked triangular planes | 2, 3 | 1 | Six in each plane |
| `HoneycombLattice` | Honeycomb lattice with zigzag orientation | 2, 3 | 2 | Three in each plane |
| `HexagonalLattice` | Honeycomb lattice with armchair orientation | 2, 3 | 2 | Three in each plane |
| `UnitCellLattice` | User-defined primitive vectors, basis, and bond rules | 1, 2, 3 | User-defined | Defined by rules |
| `GraphLattice` | Weighted graph with an optional Cartesian embedding | No required crystal geometry | Not applicable | Defined by adjacency |

The triangular, honeycomb, and hexagonal three-dimensional geometries stack planes with same-basis-site vertical bonds. Their vertical displacements are one cell for order one and two cells for order two. A strip of a planar geometry uses `dim=2, ly=1`.

Neighbor order is geometry-specific. For `SquareLattice`, order two is an axial displacement of two cells. For honeycomb and hexagonal planes, it gives six neighbors on the same sublattice. Their distance is $\sqrt{3}a$, where $a$ is the nearest-neighbor spacing. Triangular order two contains twelve planar neighbors at distances $\sqrt{3}a$ and $2a$. `graph_shell(site, distance)` instead selects a shortest-path shell over nearest-neighbor connectivity for any geometry.

### Regular lattices

```python
from general_lattice import SquareLattice, HoneycombLattice, choose_lattice

square = SquareLattice(dim=2, lx=4, ly=3, bc="obc", storage="rules")
honeycomb = HoneycombLattice(lx=4, ly=3, bc="pbc", storage="rules")
triangular = choose_lattice("triangular", lx=4, ly=3, bc="pbc")

assert square.Ns == 12
assert honeycomb.Ns == 24
neighbors = square.neighbors(0, order=1)
shell = square.graph_shell(0, distance=2)
edges = square.edges()
adjacency = square.adjacency_matrix(sparse=True, save=False)
```

`positions` stores Cartesian site coordinates. `cells` stores cell positions without basis offsets, and `subs` identifies each site's basis index. Regular site order is basis-fastest, then x, y, z. Open-boundary neighbor rows can contain `-1`; skip these entries when constructing operators.

`edges()` returns unique undirected site pairs. `iter_bonds()` returns directional physical bonds, including parallel periodic bonds and winding self-bonds. These distinctions matter when a periodic extent is one or two cells.

### Custom unit cells

`UnitCellLattice` accepts independent primitive vectors as rows and Cartesian basis offsets. Each `CellBondRule` specifies source and target basis indices, an integer cell displacement, a bond color, and a complex weight. Supply one orientation per physical bond; the conjugate reverse is implicit.

```python
from general_lattice import UnitCellLattice, CellBondRule, hopping_matrix

rules = {
    1: [CellBondRule(0, 1, (0,), weight=1.0),
        CellBondRule(1, 0, (1,), color=1, weight=0.7)],
    3: [CellBondRule(0, 0, (3,), color=2, weight=0.1)],
}
chain = UnitCellLattice(
    primitive_vectors=[[1.0]], extent=(20,), basis=[[0.0], [0.5]],
    rules=rules, flux={"x": 0.3},
)
H = hopping_matrix(chain, sparse=True) + hopping_matrix(chain, order=3, sparse=True)
site = chain.site_index(2, sub=1)
```

A sequence of rules defines order one. A mapping defines arbitrary positive integer order labels. Labels need not correspond to distance shells. Duplicate rules add physical bonds. A same-site rule with zero displacement contributes twice its real weight to the onsite matrix entry.

Custom cells support skew primitive vectors and embeddings in up to three Cartesian dimensions. For example, `primitive_vectors=[[0, 0, 2]]` defines a chain along Cartesian z with spacing two. Lattice dimension counts independent primitive vectors; embedding dimension counts Cartesian components.

### Weighted graphs

`GraphLattice` accepts dense or sparse adjacency, or an edge list. Nonzero entries define connectivity. Edge weights can be real or complex. Hermitian hopping requires conjugate reverse weights; `from_edges()` and symmetric mutation methods supply them automatically.

```python
import numpy as np
from general_lattice import GraphLattice, hopping_matrix

graph = GraphLattice.from_edges(4, [(0, 1, np.exp(0.4j)), (1, 2, 2.0)])
H_graph = hopping_matrix(graph, sparse=True)
assert graph.neighbors(0, order=2) == [2]
assert graph.neighbors(3) == []
graph.add_edge(2, 3, weight=0.5)
```

Isolated sites are retained. Graph order two means shortest-path distance two. `graph.adjacency` contains the supplied weights; `adjacency_matrix()` describes connectivity. Coordinates can be supplied through `coords` for spatial selections and plotting. A generic graph has no canonical crystal momentum, cell translation, or boundary winding.

## Boundaries, phases, and connection matrices

| Boundary mode | Active directions |
| --- | --- |
| `pbc` | All periodic |
| `obc` | All open |
| `mbc` | Periodic x; open y and z |
| `sbc` | Periodic y; open x and z |

A nonempty `flux` specification selects twisted periodic boundaries. Phases are in radians. For a bond from site $i$ to site $j$, let $t$ be its weight, $w_\mu$ its integer winding along axis $\mu$, and $\phi_\mu$ the corresponding boundary phase. Hopping assembly adds

$$
H_{ij}\mathrel{+}=t\exp\!\left(i\sum_\mu w_\mu\phi_\mu\right),\qquad H_{ji}\mathrel{+}=\left[t\exp\!\left(i\sum_\mu w_\mu\phi_\mu\right)\right]^*\;.
$$

```python
from general_lattice import SquareLattice, hopping_matrix

ring = SquareLattice(lx=8, flux={"x": 0.3}, storage="rules")
H = hopping_matrix(ring, strength=-1.0, sparse=True)
```

`hopping_matrix()` includes weights, winding phases, and bond multiplicity. `adjacency_matrix()` gives binary or typed connectivity. Hopping signs and interaction coefficients are explicit model choices. Local Peierls phases can be assigned through complex cell-rule or graph weights. Boundary twists do not construct a spatial magnetic-field gauge.

`displacement(i, j)` and `distance(i, j)` use the Euclidean closest periodic image, including skew cells. `minimum_image_displacements(vectors)` applies this operation to an array. Graph-distance queries use connectivity rather than a Cartesian embedding.

## Reciprocal space and spectra

Reciprocal-space tools provide primitive reciprocal vectors, finite momentum grids, Bloch projections, spectra, Brillouin-zone selections, and symmetry paths for supported geometries. The momentum grid follows unshifted FFT ordering and includes the boundary-flux shift.

Let $i$ label a site, $b$ a basis site, $s(i)$ its basis index, $R_i$ its cell position, and $N_c$ the number of cells. At wavevector $k$, the cell-gauge projector $W(k)$ and projected operator $H(k)$ are

$$
W_{ib}(k)=\delta_{b,s(i)}\frac{e^{ik\cdot R_i}}{\sqrt{N_c}},\qquad H(k)=W(k)^\dagger H W(k)\;.
$$

```python
from general_lattice import SquareLattice, hopping_matrix, bloch_spectrum

ring = SquareLattice(lx=8, flux={"x": 0.3})
H = hopping_matrix(ring, sparse=True)
blocks, kgrid, fractional_grid = ring.kspace_from_realspace(H, block_diag=True)
energies, momenta = bloch_spectrum(ring, H)
recovered = ring.realspace_from_kspace(blocks)
```

Bloch blocks reconstruct the complete operator when momentum sectors decouple. For a general operator, their inverse reconstructs its momentum-diagonal projection. Full matrix mode, `block_diag=False`, retains momentum couplings and is invertible for an arbitrary site-basis operator. `bloch_spectrum()` checks Hermiticity of the projected blocks; it does not test translation symmetry.

## Basis transformations and many-body generators

Columns of $U$ are orthonormal new basis vectors in the original coordinates. An operator $H$ and a state $\psi$ transform as

$$
H'=U^\dagger H U,\qquad \psi'=U^\dagger\psi\;.
$$

```python
import numpy as np
from general_lattice import SquareLattice, hopping_matrix, rotate_operator, rotate_states

ring = SquareLattice(lx=4)
H = hopping_matrix(ring)
energies, U = np.linalg.eigh(H)
H_rotated = rotate_operator(H, U)
psi_rotated = rotate_states(np.eye(ring.Ns)[:, 0], U)
```

Square $U$ gives a unitary basis change. Rectangular $U$ projects onto a subspace. The same functions accept many-body operators, states, and solver projectors when their coordinate ordering is consistent.

For fixed-number fermionic states, `fermion_basis_rotation(U, occupations)` constructs the induced orbital transformation. Each occupation tuple contains increasing orbital ids; tuple-list order defines matrix coordinates. For old and new occupation tuples $I$ and $J$, its entry is $\det U[I,J]$. `fermion_generator(h, occupations)` constructs the additive operator $\sum_{i,j}h_{ij}c_i^\dagger c_j$, where $h$ is a single-particle matrix and $c_i^\dagger$, $c_j$ create and annihilate fermions. Exchange signs follow the stated occupation order.

`translation_permutation()` gives the geometric site map. `translation_generator()` gives a sparse single-particle translation with boundary phases. For axis extent $L$ and phase $\phi$, its matrix $T$ satisfies $T^L=e^{-i\phi}I$. Fermionic orbital lifts also construct phased many-body translations. `symmetry_sector()` extracts orthonormal columns for a selected eigenvalue of a finite unitary generator. A Hamiltonian decouples into those sectors only when it commutes with the generator.

## NetKet and QuSpin

Adapters preserve site ids and physical bond multiplicity by default. NetKet graphs carry topology and optional bond colors. QuSpin coupling lists provide geometry or particle hopping amplitudes. Operator strings, particle statistics, normalization, and interaction strengths remain explicit solver choices.

```python
from general_lattice import SquareLattice, to_netket_graph, quspin_couplings, quspin_hopping, quspin_basis

chain = SquareLattice(lx=6, bc="pbc")
nk_graph = to_netket_graph(chain, colored=True)
spin_terms = [["zz", quspin_couplings(chain, strength=0.5)]]
particle_terms = [["+-", quspin_hopping(chain, strength=-1.0)]]
basis = quspin_basis(chain, kind="spin", Nup=3, translations={"x": 0})
```

`quspin_basis()` delegates basis construction to QuSpin. Supported kinds are `spin`, `fermion` for spinless fermions, and `boson`. Solver-specific options pass through. Its `get_proj(dtype, pcon=True)` projector embeds into the symmetry-free particle-number sector and can be passed to the rotation functions. Pure-permutation translation sectors require trivial boundary-gauge flux; phased generators are needed for nontrivial twists.

## Subsystems, visualization, and export

Region tools select disks, half-system cuts, sublattices, graph balls, plaquettes, and Kitaev-Preskill or Levin-Wen partitions. Selections contain site ids and their unions. They do not compute entropy or establish quantum topological order.

```python
from general_lattice import SquareLattice, format_lattice_summary

sample = SquareLattice(lx=21, ly=21, bc="obc", storage="rules")
disk = sample.regions.region_disk(center=[10, 10], radius=5)
lw = sample.regions.region_levin_wen(origin=[10, 10], inner_radius=3, outer_radius=8)
print(format_lattice_summary(sample))
```

Kitaev-Preskill sectors partition a disk. Levin-Wen regions partition an annulus into opposite cuts `A`, `C` and two side arcs `B`. For subsystem entropy $S_X$ of region $X$, the Levin-Wen combination is $S_{ABC}-S_{AB}-S_{BC}+S_B$. Its physical interpretation requires a suitable state and resolved region geometry. Topological selectors use unwrapped coordinates by default. `is_spanning(sites)` detects a noncontractible winding cycle in the induced site graph.

Text summaries require no plotting dependency. Matplotlib helpers return figures and axes for further customization.

```python
from general_lattice import SquareLattice, plot_bonds

sample = SquareLattice(lx=6, ly=4, bc="obc")
fig, ax = sample.plot.structure(show_indices=True)
ax_bonds = plot_bonds(sample)
```

The plotting demo generates structure, region, and reciprocal-space figures.

```sh
python -m general_lattice.examples.demo_lattice_plots --output demo_plots
```

`export_bonds(lattice, path)` writes JSON with positions, site ids, directional weights, winding, and boundary phases. Complex weights use `[real, imaginary]`; unspecified winding is `null`. `save_bonds(lattice, directory, filename)` writes HDF5 topology as zero-based edge pairs and records `n_sites` to preserve isolated vertices. Both formats can be read from other languages. Neither defines a solver Hilbert-space basis.

## Storage and package organization

Regular lattices support `storage="eager"` for stored neighbor rows and `storage="rules"` for rows computed on demand. Custom unit cells default to rule storage. Rule rows are temporary; modifying one does not change the geometry. Sparse graph input retains sparse adjacency and materializes neighbor lists.

Sparse matrices are assembled without a dense connection matrix. Bloch projection processes one momentum at a time; `return_transform=True` explicitly stores all projectors. Positions, cell labels, momentum grids, and some symmetry metadata use site-proportional storage. Dense DFT matrices, full basis transformations, and generic many-body orbital lifts can require quadratic storage. `symmetry_sector()` uses a dense decomposition and is intended for small Hilbert spaces.

| Segment | Module | Responsibility |
| --- | --- | --- |
| Geometry | `general_lattice` | Lattice classes, graphs, and factory |
| Connections | `general_lattice.connectivity`, `general_lattice.bonds` | Cell rules, directional bonds, hopping, and JSON export |
| Bases | `general_lattice.basis` | Operator/state rotations and fermionic lifts |
| Reciprocal space | `general_lattice.tools.lattice_kspace` | Momentum grids, Bloch transforms, and spectra |
| Symmetry | `general_lattice.tools.lattice_symmetry` | Permutations and translation generators |
| Regions | `general_lattice.tools.region_handler` | Spatial and connectivity-based subsystem selections |
| Visualization | `general_lattice.visualization` | Text summaries and Matplotlib plots |
| Solver adapters | `general_lattice.adapters` | NetKet graphs and QuSpin inputs |

See the [usage guide](docs/guide.md) for detailed conventions and additional examples.
