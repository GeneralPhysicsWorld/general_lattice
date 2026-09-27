# Usage and conventions

## Geometry and connectivity

Site ids are zero-based integers. Regular lattice extents count unit cells; `Ns` counts sites, including basis sites inside each cell. `positions` contains physical Cartesian site coordinates. `cells` contains cell positions without the basis offset. `subs` gives each site's basis-site index. Use these arrays instead of assuming that consecutive site ids always belong to the same cell.

```python
from general_lattice import SquareLattice, GraphLattice

lattice = SquareLattice(lx=6, ly=4, bc="obc")
neighbors = lattice.neighbors(0, order=1)
shell = lattice.graph_shell(0, distance=3)
matrix = lattice.adjacency_matrix(sparse=True, save=False)
graph = GraphLattice.from_edges(5, [(0, 1, 2.0), (1, 2)])
weighted_edges = graph.edge_list(include_weights=True)
```

Open-boundary neighbor rows can contain `-1` sentinels. Skip them when constructing operators. `edges()` returns unique undirected nearest-neighbor site pairs. Forward neighbor rows retain periodic bond multiplicity. Square `order=2` means axial displacement by two cells. `graph_shell()` means shortest-path distance over nearest-neighbor connections for every geometry.

Graph adjacency can be dense or sparse. `from_edges()` keeps isolated nodes and uses sparse storage. The adjacency weights and the binary connectivity matrix are distinct: `adjacency_matrix()` describes connectivity, whereas `graph.adjacency` retains supplied weights. Graph mutations rebuild derived neighbor data. All regular classes accept `storage="rules"`, which computes temporary neighbor rows on demand. Coordinate arrays remain stored in both storage modes.

## Custom unit cells and long-range connections

`UnitCellLattice` takes independent primitive vectors as rows, positive cell extents, Cartesian basis offsets, and oriented `CellBondRule` records. A rule gives source and target basis ids, integer cell displacement, color, and complex weight. Only one orientation is supplied: its conjugate reverse is automatic. Duplicate rules represent additional physical bonds and are summed. A zero-displacement same-site rule contributes twice its real weight to an onsite matrix entry.

```python
from general_lattice import UnitCellLattice, CellBondRule, hopping_matrix

rules = {
    1: [CellBondRule(0, 1, (0,), weight=1.0),
        CellBondRule(1, 0, (1,), color=1, weight=0.7)],
    3: [CellBondRule(0, 0, (3,), color=2, weight=0.1)],
}
ssh = UnitCellLattice([[1.0]], (20,), rules, basis=[[0.0], [0.5]], flux={"x": 0.3})
H = hopping_matrix(ssh, sparse=True) + hopping_matrix(ssh, order=3, sparse=True)
site = ssh.site_index(2, sub=1)
```

Order labels are positive integers defined by the model; they need not be radial shells. A sequence of rules defines order one. Missing orders are empty. Offsets outside active lattice dimensions are invalid. The default `storage="rules"` retains stencils and computes rows when accessed. Embedding dimension can exceed lattice dimension: `[[0, 0, 2]]` describes a chain along Cartesian z with spacing two. Site ids are basis-fastest, then x, y, z. Reciprocal vectors satisfy duality with the supplied primitive vectors and lie in their span. Cell-gauge Bloch transforms use cell positions without basis offsets.

`minimum_image_displacements(vectors)` chooses the shortest Euclidean displacement modulo active periodic lattice vectors. This includes skew cells, for which independently rounding fractional coordinates can select the wrong image. `displacement(i, j)` and `distance(i, j)` use the same convention. For a vectorized periodic region selection, pass `pbc=True` to `region_disk()` or `use_pbc=True` to the topological selectors. The finite image search depends on the conditioning of the primitive vectors; highly skew cells can cost more. Graph distances instead follow graph connectivity and require no Cartesian embedding.

## Boundaries and flux

`pbc` is periodic in every active direction; `obc` is open. `mbc` makes x periodic and y open; `sbc` makes x open and y periodic. Flux values are boundary phases in radians. A nonempty flux specification selects twisted periodic boundaries.

```python
ring = SquareLattice(lx=8, flux={"x": 0.3})
hopping = ring.hopping_matrix_with_flux()
```

For an ordinary ring of at least three sites, a positive forward boundary winding contributes $e^{i\phi}$ to the corresponding matrix entry, where $\phi$ is the x boundary phase. The reverse entry is its complex conjugate. Operator signs and hopping strengths belong to the model. A pair of site ids does not uniquely determine winding when parallel bonds occur in a small periodic cell. The generic pair-based phase helper cannot resolve that ambiguity. Regular `iter_bonds()` supplies exact directional winding instead. Its hopping assembly supports short periodic axes and multiple wraps without inferring direction from a pair of ids. Generic graphs also need an explicit gauge before physical fluxes can be assigned.

### Local hopping phases on irregular graphs

Graph adjacency can be real or complex. Hermitian hopping exports require `adjacency[i, j] = conjugate(adjacency[j, i])`. `from_edges()` and the default symmetric mutation methods supply the conjugate reverse automatically. Real graphs retain real storage; adding an imaginary weight promotes the adjacency dtype.

```python
import numpy as np
from general_lattice import GraphLattice

phase_graph = GraphLattice.from_edges(3, [(0, 1, np.exp(0.4j)), (1, 2), (0, 2)])
H_graph = phase_graph.hopping_matrix_with_flux(sparse=True)
```

Here the edge weights specify the gauge. Local Peierls phases can also be encoded in custom cell-rule weights. Boundary `flux` is a separate twist through periodic cell boundaries; it does not generate a spatial magnetic-field gauge automatically. Generic graphs do not acquire boundary winding from their coordinate embedding.

## Basis rotations

Let $U$ contain orthonormal new basis vectors as columns in the original coordinates. For an operator $H$ and state $\psi$, the new coordinates are

$$
H'=U^\dagger H U,\qquad \psi'=U^\dagger\psi\;.
$$

```python
import numpy as np
from general_lattice.basis import rotate_operator, rotate_states

eigenvalues, U = np.linalg.eigh(hopping)
diagonal = rotate_operator(hopping, U)
site_state = np.eye(ring.Ns, dtype=complex)[:, 0]
eigenstate_coordinates = rotate_states(site_state, U)
recovered = rotate_states(eigenstate_coordinates, U, inverse=True)
```

Square $U$ gives an invertible unitary rotation. Rectangular $U$ selects a subspace. The reverse operation then embeds a subspace state and cannot restore discarded components. A matrix of states stores one state per column. Orthonormality is checked with a tolerance that respects the basis dtype; use `check=False` only after verifying it elsewhere. The check forms the Gram matrix of basis columns. Fully sparse operator and basis inputs retain sparse output.

The same routines operate on many-body coordinates. Obtain the Hilbert-space basis and operator from the chosen solver, and preserve its state ordering. An orbital rotation is not itself the induced many-body transformation. Particle statistics, sectors, and occupation conventions determine that transformation; this package does not silently infer it.

## Momentum space and spectra

Let $N_c$ count cells, $a$ label a basis site, $s(i)$ identify the basis site of site $i$, and $R_i$ be its cell position. The cell-gauge projector at wavevector $k$ is

$$
W_{ia}(k)=\delta_{a,s(i)}\frac{e^{ik\cdot R_i}}{\sqrt{N_c}},\qquad H(k)=W(k)^\dagger H W(k)\;.
$$

```python
from general_lattice import bloch_spectrum

periodic = SquareLattice(lx=8, bc="pbc")
H = periodic.adjacency_matrix(sparse=True, save=False)
blocks, kgrid, fractional_grid = periodic.kspace_from_realspace(H, block_diag=True)
energies, points, vectors = bloch_spectrum(periodic, H, return_eigenvectors=True)
recovered_H = periodic.realspace_from_kspace(blocks)
```

The default grid follows unshifted `numpy.fft.fftfreq` order, with the boundary-flux shift when present. Grid blocks have shape `(Lx, Ly, Lz, Nb, Nb)`. Energies have shape `(Lx, Ly, Lz, Nb)` and are sorted ascending in each block. Eigenvector columns use the basis-site coordinates. Explicit Cartesian `kpoints` give one leading momentum axis.

Bloch blocks contain the complete operator only when momentum sectors decouple. Their inverse reconstructs the momentum-diagonal projection for a general operator. Open boundaries or disorder generally couple momenta. Full matrix mode, `block_diag=False`, retains these couplings and is invertible for an arbitrary site-basis matrix. A generic graph has no canonical Fourier basis; use explicit basis rotations instead. `bloch_spectrum()` checks Hermiticity of the projected blocks. It does not establish translation symmetry or infer a many-body spectrum.

## Spatial and topological regions

Region methods select site ids. They do not compute entropy or establish topological order.

```python
from general_lattice import LatticeRegionHandler

sample = SquareLattice(lx=9, ly=9, bc="obc")
regions = LatticeRegionHandler(sample)
disk = regions.region_disk(center=[4, 4, 0], radius=3)
sectors = regions.region_kitaev_preskill(origin=[4, 4, 0], radius=3)
ball = regions.region_graph_ball(center=0, depth=2)
```

Kitaev-Preskill sectors `A`, `B`, and `C` partition a disk. Keys `AB`, `AC`, `BC`, and `ABC` contain the corresponding unions. For subsystem entropy $S_X$ of region $X$, the usual combination is

$$
S_A+S_B+S_C-S_{AB}-S_{AC}-S_{BC}+S_{ABC}\;.
$$

Geometric selection alone does not make this quantity a topological invariant. Its physical interpretation requires a suitable state and region sizes relative to the correlation length. Topological selections use unwrapped positions by default. Periodic minimum-image selection is an explicit option and can change region topology.

### Levin-Wen annular cuts

```python
sample = SquareLattice(lx=21, ly=21, bc="obc")
regions = LatticeRegionHandler(sample)
lw = regions.region_levin_wen(origin=[10, 10], inner_radius=3, outer_radius=8)
```

`A` and `C` are opposite angular cuts inside the annulus. `B` contains the two remaining side arcs. `ABC` is the closed annulus; `AB` and `BC` each have one cut. The four-region combination is

$$
S_{ABC}-S_{AB}-S_{BC}+S_B\;.
$$

This implements the region topology of the [Levin-Wen construction](https://arxiv.org/abs/cond-mat/0510613). Angular cut width `cut_angle` defaults to $\pi/3$; `rotation` rotates the cuts in the Cartesian XY plane. Radii obey $0<r_{\mathrm{inner}}<r_{\mathrm{outer}}$. Finite lattices must resolve both cuts and the disconnected arcs. Unwrapped coordinates are the default. No entropy or quantum-state invariant is inferred from these selections.

The earlier disk/annulus/exterior meaning of `A`, `B`, `C` has been replaced. `LevinWenRegion.annulus` now means `ABC`; the misleading `inner` and `exterior` properties have been removed. Region objects reject empty parts. Small predefined geometries without nonempty cuts are omitted.

## Solver adapters

```python
from general_lattice.adapters import quspin_couplings, to_netket_graph

couplings = quspin_couplings(sample, strength=0.5)
# static = [["zz", couplings]]             # Pass to a QuSpin Hamiltonian.
# netket_graph = to_netket_graph(sample)   # Requires the netket extra.
```

Adapters preserve the geometry's site ids. Both retain forward-bond multiplicity by default. Set `preserve_multiplicity=False` for unique undirected pairs. QuSpin operator strings, spin normalization, Hilbert sectors, and coefficients remain explicit solver choices. NetKet graphs describe topology and optional bond colors. `quspin_couplings()` and NetKet graph export describe geometry only. For particle hopping, use `quspin_hopping()` with `"+-"`. It includes graph weights and exact regular-lattice winding phases, retains multiplicity, and adds the conjugate reverse entries. Choose the overall sign explicitly. Winding remains unspecified for generic graphs; the bond-based hopping export rejects nontrivial flux in that case.

## Visualization and export

```python
from general_lattice import format_lattice_summary, plot_bonds, save_bonds

print(format_lattice_summary(sample))
# ax = plot_bonds(sample)                     # Requires the plot extra.
# fig, ax = sample.plot.structure()
# save_bonds(sample, ".", "sample_bonds.h5")   # Requires the export extra.
```

Text summaries require no Matplotlib. Plot helpers return Matplotlib objects for further customization. The plotting demo contains real-space structures, Brillouin zones, and region examples. HDF5 export writes zero-based edge pairs to `bonds` and stores `n_sites` as an attribute, so readers in other languages can preserve isolated sites. This export contains topology only; it does not serialize weighted operators, basis transforms, or winding records.

## Directional bond schema

`Bond` records store `source`, `target`, `winding`, `weight`, `order`, and `color`. Each record represents one physical undirected bond with an orientation. Its amplitude contributes to `H[source, target]`; the conjugate contributes to `H[target, source]`. Multiple records can share the same site pair. Regular-lattice records are generated directly from cell displacement rules. A periodic self-bond contributes its amplitude and conjugate to the diagonal. A graph onsite term is represented with half its adjacency weight to obey the same assembly convention.

```python
from general_lattice import hopping_matrix, quspin_hopping, export_bonds

short_ring = SquareLattice(lx=2, flux={"x": 0.3}, storage="rules")
H = hopping_matrix(short_ring, sparse=True)
particle_couplings = quspin_hopping(short_ring)
# export_bonds(short_ring, "short_ring.json")
```

`export_bonds()` writes UTF-8 JSON with schema `general-lattice/bonds` and version 1. The file specifies `index_base=0`, `n_sites`, Cartesian `positions`, `boundary`, `flux_radians`, and a `bonds` array. Each bond has the six record fields. Complex weights use `[real, imaginary]`. Winding is `[wx, wy, wz]` or `null` when unspecified. To construct the matrix, multiply each weight by its boundary phase, accumulate the specified matrix entry, and accumulate its complex conjugate in the reverse entry. Retain every record when reconstructing parallel bonds. The schema does not specify a many-body basis or particle statistics.

## Symmetry generators and many-body projectors

Let $T_\mu$ translate a single-particle state by one cell along axis $\mu$, whose extent is $L_\mu$ and boundary phase is $\phi_\mu$. In the boundary gauge it maps a basis state to its translated site and multiplies a positive wrap by $e^{-i\phi_\mu}$. Thus

$$
T_\mu^{L_\mu}=e^{-i\phi_\mu}I\;.
$$

`translation_generator()` returns this matrix as CSR. `translation_permutation()` returns only the site map, from original to translated site id. These maps keep basis-site labels unchanged. Translation generators are unitary, but an arbitrary disordered operator need not commute with them. Generic graphs have no canonical translation.

```python
from general_lattice import translation_generator, quspin_basis, rotate_operator, rotate_states

ring = SquareLattice(lx=4, bc="pbc")
T = translation_generator(ring, "x")
sector = quspin_basis(ring, kind="spin", Nup=2, translations={"x": 1})
P = sector.get_proj(np.complex128, pcon=True)
# H_sector = rotate_operator(H_full_particle_sector, P)
# psi_full = rotate_states(psi_sector, P, inverse=True)
```

For the optional many-body adapter, QuSpin constructs spin, spinless-fermion, or boson bases and their symmetry representations. Its translation label $q_\mu$ specifies eigenvalue $e^{-2\pi i q_\mu/L_\mu}$, with integer $0\le q_\mu<L_\mu$. Additional basis options or user symmetry blocks pass through. A symmetry map is only physically useful if the chosen Hamiltonian respects it. Nontrivial flux in a boundary-localized gauge needs phased translations, so the adapter rejects imposing translation sectors with pure permutations in that case.

QuSpin's `get_proj(dtype, pcon=True)` returns an embedding from the reduced basis to the symmetry-free particle-number or magnetization sector. `pcon=False` embeds into the full local-product basis. Row ordering is QuSpin's ordering; use the matching full QuSpin basis when constructing the full operator. Columns can be passed directly to `rotate_operator()` and `rotate_states()`. The library delegates fermionic exchange signs and occupation rules to QuSpin rather than constructing a second representation. See the official [spin basis](https://quspin.github.io/QuSpin/generated/quspin.basis.spin_basis_general.html) and [spinless fermion basis](https://quspin.github.io/QuSpin/generated/quspin.basis.spinless_fermion_basis_general.html) contracts.

A general single-particle orbital rotation needs its induced many-body transformation before it can rotate many-body coordinates. For fixed-number fermionic states, `fermion_basis_rotation()` supplies it under the explicit occupation convention below.

## Fermionic orbital rotations and additive generators

Let $U$ contain new orthonormal orbitals as columns in the old coordinates. Let $I=(i_1,\ldots,i_n)$ and $J=(j_1,\ldots,j_n)$ be increasing occupied-orbital tuples for $n$ fermions. The state convention is $|I\rangle=c^\dagger_{i_1}\cdots c^\dagger_{i_n}|0\rangle$. The induced embedding $R=\Gamma(U)$ is

$$
R_{I,J}=\det U[I,J]\;.
$$

Tuple lists determine matrix order. `occupations` gives old rows; `new_occupations` optionally gives new columns. Complete fixed-number sectors and unitary $U$ give a unitary $R$. Selected tuples or rectangular orbital bases give projections. The vacuum is `[()]` and has the scalar identity as its lift. Spinful fermions use explicit spin-orbital ids under the same ordering convention.

```python
from itertools import combinations
from general_lattice import fermion_basis_rotation, fermion_generator, symmetry_sector
from scipy.sparse.linalg import expm_multiply

ring = SquareLattice(lx=4, flux={"x": 0.5})
occupied = list(combinations(range(4), 2))
h = ring.hopping_matrix_with_flux(sparse=True)
H = fermion_generator(h, occupied)
T_many = fermion_basis_rotation(translation_generator(ring), occupied, sparse=True)
P = symmetry_sector(T_many, np.exp(-1j * (2 * 0.5) / 4))
H_sector = rotate_operator(H, P)
psi = np.eye(len(occupied), dtype=complex)[:, 0]
psi_at_t = expm_multiply(-0.2j * H, psi)
```

For a single-particle matrix $h$, the additive lift is

$$
d\Gamma(h)=\sum_{i,j}h_{ij}c_i^\dagger c_j\;.
$$

`fermion_generator()` assembles it in the caller's occupation order and supports sparse input. It accounts for both annihilation and insertion signs. For Hermitian $h$ on a complete fixed-number sector,

$$
\Gamma(e^{-ith})=e^{-itd\Gamma(h)}\;.
$$

A generic orbital lift requires one determinant per pair of occupation states and quadratic sector storage. A phased permutation uses a direct sparse path with at most one entry per new state. `expm_multiply()` applies evolution without storing the dense exponential. These functions do not construct bosonic orbital lifts or transform an interacting Hamiltonian's coefficients implicitly. An explicit interacting matrix can be transformed with `rotate_operator()`.

For single-particle boundary-gauge translation $T$ with axis extent $L$ and flux $\phi$, its fixed-$n$ lift satisfies

$$
\Gamma(T)^L=e^{-in\phi}I\;.
$$

`fermion_basis_rotation(T, occupied, sparse=True)` supplies this phased many-body generator with exchange signs. Candidate eigenvalues are $e^{-i(2\pi q+n\phi)/L}$ for integer $0\le q<L$. Some sectors may be empty. `symmetry_sector()` returns orthonormal columns for a selected eigenvalue of a finite unitary generator using dense complex Schur decomposition. It is intended for small Hilbert spaces. A Hamiltonian sector decouples only if the Hamiltonian commutes with that generator. For large symmetry-reduced problems, use the solver's basis machinery.

## Winding-cycle diagnostics

`is_spanning(sites)` detects a noncontractible nearest-neighbor cycle in the induced site graph. It tracks exact winding and retains parallel and winding self-bonds. Crossing a drawn boundary alone does not imply a winding cycle. This diagnostic does not establish topological order in a quantum state. Generic periodic graphs need an explicit winding gauge.

`bond_winding(i, j, order=1)` resolves rules for a unique physical winding. Multiple distinct windings between the same pair cause an error; use `iter_bonds()` to select a bond. The phase helper also accepts `order=2` for geometric second-neighbor rules.

## Migration and storage limits

Install the repository as a package and import from `general_lattice`. Parent-project import prefixes and `sys.path` changes are unnecessary. Legacy regular constructors and site order are retained. Honeycomb second-neighbor connectivity and Levin-Wen selection semantics have been corrected as described above. `translation_operators(sparse=True)` now shares the flux convention of `translation_generator()`; active open axes are rejected instead of silently wrapping. Inactive entries remain zero matrices in its three-entry tuple.

Sparse operators and rule connectivity avoid dense geometry matrices. Positions, cell labels, momentum grids, and some symmetry metadata still use site-proportional memory. Explicit DFT matrices, full Fourier transforms, dense symmetry decompositions, and generic many-body orbital rotations can be quadratic in their corresponding basis size. Request them deliberately. NetKet and QuSpin remain optional; their Hilbert spaces and solvers determine many-body scaling.

### Construction measurement

A local construction check on Python 3.12, NumPy 2.3, and SciPy 1.18 used a periodic `SquareLattice(lx=100, ly=100)` with 10,000 sites. Timing is the median of three constructions with garbage collection before each. Retained allocation was measured separately with `tracemalloc`.

| Neighbor storage | Median construction | Retained allocation |
| --- | --- | --- |
| `eager` | 31 ms | 8.67 MiB |
| `rules` | 3 ms | 2.91 MiB |

Both modes left the dense DFT unallocated. These are local construction measurements, not process RSS, solver timings, or universal speedups. Rule mode trades repeated neighbor calculation for lower retained connectivity storage.
