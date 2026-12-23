import numpy as np
import scipy.sparse as sp
import pytest

from general_lattice import GraphLattice, HexagonalLattice, HoneycombLattice, SquareLattice, TriangularLattice, quspin_couplings, save_bonds, to_netket_graph


def test_square_open_boundaries_and_axial_second_neighbors():
    chain = SquareLattice(lx=6, bc="obc")
    assert chain.dim == 1
    assert chain.get_nn(0) == [1, -1]
    assert chain.get_nnn(0) == [2, -1]
    assert chain.get_nnn(3) == [5, 1]

    square = SquareLattice(lx=4, ly=3, bc="obc")
    assert square.get_nn(0) == [1, 4, -1, -1]
    assert square.get_nnn(0) == [2, 8, -1, -1]
    assert square.get_nn(3) == [-1, 7, 2, -1]
    assert all(isinstance(j, int) for row in square.nn for j in row)
    assert square.graph_shell(0, 2) == [2, 5, 8]
    assert square.graph_shell(0, 0) == [0]


def test_graph_neighbors_follow_distance_after_edge_updates():
    graph = GraphLattice([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    assert graph.neighbors(0, order=2) == [2]
    assert graph._dft is None
    with pytest.raises(NotImplementedError, match="Fourier"):
        _ = graph.dft
    assert graph.edges() == [(0, 1), (1, 2)]

    graph.add_edge(0, 2)
    assert graph.neighbors(0, order=2) == []
    assert graph.edges() == [(0, 1), (0, 2), (1, 2)]
    graph.remove_edge(0, 2)
    assert graph.neighbors(0, order=2) == [2]


def test_sparse_graph_from_edges_keeps_isolated_sites_and_sparse_storage():
    graph = GraphLattice.from_edges(1000, [(0, 1, 2.0), (1, 2)])
    assert sp.issparse(graph.adjacency)
    assert graph.adjacency.nnz == 4
    assert graph.edge_list(include_weights=True) == [(0, 1, 2.0), (1, 2, 1.0)]
    assert graph.neighbors(0, order=2) == [2]
    assert graph.neighbors(999, order="all") == []
    assert graph._dft is None
    graph.add_edge(2, 3)
    assert graph.neighbors(1, order=2) == [3]
    assert graph.graph_shell(0, 3) == [3]
    assert graph.graph_shell(999, 1) == []


def test_sparse_and_dense_adjacency_agree_without_eager_large_dft():
    lattice = SquareLattice(lx=101, bc="pbc")
    assert lattice._dft is None
    dense = lattice.adjacency_matrix(save=False)
    sparse = lattice.adjacency_matrix(sparse=True, save=False)
    np.testing.assert_array_equal(sparse.toarray(), dense)
    assert sparse.nnz == 2 * lattice.Ns


def test_flux_fourier_and_solver_couplings():
    ring = SquareLattice(lx=5, flux={"x": 0.3})
    hopping = ring.hopping_matrix_with_flux()
    np.testing.assert_allclose(hopping, hopping.conj().T)
    np.testing.assert_allclose(hopping[0, 4], np.exp(-0.3j))
    np.testing.assert_allclose(ring.dft.conj().T @ ring.dft, np.eye(ring.Ns), atol=1e-12)

    square = SquareLattice(lx=4, ly=3, bc="obc")
    couplings = quspin_couplings(square, 0.5)
    assert len(couplings) == 17
    assert [0.5, 0, 1] in couplings
    assert [0.5, 0, 4] in couplings

    two_site_ring = SquareLattice(lx=2, bc="pbc")
    assert quspin_couplings(two_site_ring) == [[1.0, 0, 1], [1.0, 0, 1]]
    assert quspin_couplings(two_site_ring, preserve_multiplicity=False) == [[1.0, 0, 1]]


@pytest.mark.parametrize("lattice_class", [SquareLattice, TriangularLattice, HoneycombLattice, HexagonalLattice])
def test_bloch_blocks_round_trip_in_cell_gauge(lattice_class):
    lattice = lattice_class(lx=3, ly=3, dim=2, bc="pbc")
    hopping = lattice.adjacency_matrix(save=False)
    blocks, kgrid, _, projectors = lattice.kspace_from_realspace(
        hopping, block_diag=True, return_transform=True,
    )
    np.testing.assert_allclose(kgrid.reshape(-1, 3), lattice.kvectors, atol=1e-12)
    np.testing.assert_allclose(lattice.realspace_from_kspace(blocks, kgrid=kgrid), hopping, atol=1e-12)
    np.testing.assert_allclose(lattice.realspace_from_kspace(blocks), hopping, atol=1e-12)
    W = projectors.reshape(-1, lattice.Ns, lattice.multipartity)
    projected = np.einsum("kia,ij,kjb->kab", W.conj(), hopping, W)
    np.testing.assert_allclose(blocks.reshape(projected.shape), projected, atol=1e-12)


def test_full_transform_preserves_nonhermitian_matrix_and_flux_blocks():
    lattice = SquareLattice(lx=5, flux={"x": 0.3})
    hopping = lattice.hopping_matrix_with_flux()
    blocks, _, _ = lattice.kspace_from_realspace(hopping, block_diag=True)
    np.testing.assert_allclose(lattice.realspace_from_kspace(blocks), hopping, atol=1e-12)

    directed = np.zeros((lattice.Ns, lattice.Ns), dtype=complex)
    for site in range(lattice.Ns):
        directed[site, (site + 1) % lattice.Ns] = 1 + 0.2j
    full = lattice.kspace_from_realspace(directed, block_diag=False)
    np.testing.assert_allclose(lattice.realspace_from_kspace(full, block_diag=False), directed, atol=1e-12)


def test_honeycomb_is_importable_without_parent_package():
    lattice = HoneycombLattice(lx=2, ly=2, bc="pbc")
    assert lattice.Ns == 8
    assert len(lattice.edges()) == 12
    dense, _ = lattice.adjacency_matrix(mode="typed", sparse=False, save=False)
    sparse, _ = lattice.adjacency_matrix(mode="typed", sparse=True, save=False)
    for color in range(3):
        np.testing.assert_array_equal(sparse[color].toarray(), dense[color])
        assert sparse[color].nnz == 8


def test_hdf5_bond_export(tmp_path):
    h5py = pytest.importorskip("h5py")
    lattice = SquareLattice(lx=4, bc="obc")
    assert save_bonds(lattice, str(tmp_path), "bonds.h5")
    with h5py.File(tmp_path / "bonds.h5") as output:
        np.testing.assert_array_equal(output["bonds"][:], [[0, 1], [1, 2], [2, 3]])
        assert output.attrs["n_sites"] == 4


def test_netket_graph_adapter_if_available():
    """Keep the method and adapter equivalent for bond multiplicity and colors."""
    pytest.importorskip("netket")
    ring = SquareLattice(lx=2, bc="pbc")
    assert to_netket_graph(ring).n_edges == 2
    assert to_netket_graph(ring, preserve_multiplicity=False).n_edges == 1
    assert ring.to_netket_graph().n_edges == 2
    assert ring.to_netket_graph(preserve_multiplicity=False).n_edges == 1

    honeycomb = HoneycombLattice(lx=2, ly=2, bc="pbc")
    graph = to_netket_graph(honeycomb, colored=True)
    graph_from_method = honeycomb.to_netket_graph(colored=True)
    assert graph.n_nodes == honeycomb.Ns
    assert graph_from_method.n_nodes == graph.n_nodes
    assert set(graph.edge_colors) == {0, 1, 2}
    assert graph_from_method.edges(return_color=True) == graph.edges(return_color=True)


def test_quspin_many_body_couplings_if_available():
    pytest.importorskip("quspin")
    from quspin.basis import spin_basis_general
    from quspin.operators import hamiltonian

    chain = SquareLattice(lx=4, bc="obc")
    basis = spin_basis_general(chain.Ns)
    operator = hamiltonian(
        [["zz", quspin_couplings(chain, 0.5)]], [], basis=basis,
        dtype=np.float64, check_herm=False, check_symm=False,
    )
    eigenvalues = operator.eigvalsh()
    assert operator.shape == (16, 16)
    np.testing.assert_allclose([eigenvalues[0], eigenvalues[-1]], [-1.5, 1.5])


def test_basis_rotations_preserve_spectrum_and_state_expectations():
    from general_lattice import rotate_operator, rotate_states

    rng = np.random.default_rng(4)
    U, _ = np.linalg.qr(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)))
    H = np.diag(np.arange(6))
    state = rng.normal(size=6) + 1j * rng.normal(size=6)
    rotated = rotate_operator(sp.csr_matrix(H), U)
    new_state = rotate_states(state, U)
    np.testing.assert_allclose(np.linalg.eigvalsh(rotated), np.arange(6), atol=1e-12)
    np.testing.assert_allclose(rotate_states(new_state, U, inverse=True), state, atol=1e-12)
    np.testing.assert_allclose(new_state.conj() @ rotated @ new_state, state.conj() @ H @ state)

    subspace = sp.eye(6, format="csr")[:, :3]
    projected = rotate_operator(sp.csr_matrix(H), subspace)
    assert sp.issparse(projected)
    np.testing.assert_array_equal(projected.toarray(), H[:3, :3])
    with pytest.raises(ValueError, match="orthonormal"):
        rotate_states(state, 2 * U)
    # Connectivity matrices use float32; their computed eigenvectors carry
    # float32 roundoff and remain valid orthonormal bases at that precision.
    H32 = SquareLattice(lx=5).adjacency_matrix(sparse=True, save=False)
    values32, U32 = np.linalg.eigh(H32.toarray())
    np.testing.assert_allclose(rotate_operator(H32, U32), np.diag(values32), atol=1e-6)


def test_bloch_spectrum_matches_ring_dispersion_and_sparse_projection():
    from general_lattice import bloch_spectrum

    ring = SquareLattice(lx=9, bc="pbc")
    H = ring.adjacency_matrix(sparse=True, save=False)
    energies, points, vectors = bloch_spectrum(ring, H, return_eigenvectors=True)
    np.testing.assert_allclose(energies[..., 0], 2 * np.cos(points[..., 0]), atol=1e-12)
    np.testing.assert_allclose(np.sort(energies.ravel()), np.linalg.eigvalsh(H.toarray()), atol=1e-12)
    blocks, _, _ = ring.kspace_from_realspace(H, block_diag=True)
    np.testing.assert_allclose(blocks @ vectors, vectors * energies[..., None, :], atol=1e-12)
    with pytest.raises(ValueError, match="Hermitian"):
        bloch_spectrum(ring, 1j * H)
    with pytest.raises(ValueError, match="one point"):
        ring.realspace_from_kspace(blocks, kgrid=points.reshape(-1, 3)[:-1])


@pytest.mark.parametrize("lattice_class", (TriangularLattice, HoneycombLattice, HexagonalLattice))
def test_hexagonal_zone_corners_are_equidistant_from_three_reciprocal_vectors(lattice_class):
    """Regression: K of the triangular lattice was (1/3, 1/3), inside the zone."""
    from general_lattice.tools.lattice_kspace import StandardBZPath

    lattice = lattice_class(dim=2, lx=3, ly=3)
    B       = np.array([lattice._k1, lattice._k2])
    points  = lattice.high_symmetry_points().points
    for name in ("K", "Kp"):
        k       = np.array(points[name].frac_coords[:2]) @ B
        around  = np.sort([np.linalg.norm(k - (i * B[0] + j * B[1])) for i in range(-2, 3) for j in range(-2, 3)])
        np.testing.assert_allclose(around[:3], np.linalg.norm(B[0]) / np.sqrt(3))
    for path in (StandardBZPath.TRIANGULAR_2D, StandardBZPath.HONEYCOMB_2D):
        np.testing.assert_allclose(dict(path.value)["$K$"], points["K"].frac_coords)


def test_band_path_reaches_its_last_label():
    """Regression: the path stopped one step early, and its last label pointed past the arrays."""
    points, distance, labels, fractions = SquareLattice(dim=2, lx=4, ly=4).bz_path(["Gamma", "X", "M"], points_per_seg=5)
    assert len(points) == len(distance) == len(fractions) == 11
    assert [index for index, _ in labels] == [0, 5, 10]
    np.testing.assert_allclose(points[[0, 5, 10], :2], np.pi * np.array([[0, 0], [1, 0], [1, 1]]), atol=1e-12)
    np.testing.assert_allclose(np.diff(distance), np.pi / 5)


def test_bloch_spectrum_refuses_momenta_that_do_not_fit_the_lattice():
    """Regression: off the grid it returned energies of no Bloch Hamiltonian. Open axes are a projection and stay allowed."""
    from general_lattice import bloch_spectrum, hopping_matrix

    ring = SquareLattice(lx=4)
    with pytest.raises(ValueError, match="not a momentum"):
        bloch_spectrum(ring, hopping_matrix(ring), [[0.0, 0.0, 0.0], [np.pi / 4, 0.0, 0.0]])
    for lattice in (ring, SquareLattice(lx=4, flux={"x": 0.3}), TriangularLattice(dim=2, lx=3, ly=4, flux={"x": 0.3, "y": -0.8}), HoneycombLattice(dim=2, lx=3, ly=3)):
        H               = hopping_matrix(lattice)
        energies, grid  = bloch_spectrum(lattice, H)
        shifted         = grid.reshape(-1, 3) + np.ravel(lattice._k1)           # the same momenta in the next zone
        np.testing.assert_allclose(bloch_spectrum(lattice, H, shifted)[0], energies.reshape(len(shifted), -1), atol=1e-12)
    chain = SquareLattice(lx=4, bc="obc")
    bloch_spectrum(chain, hopping_matrix(chain), [[0.4, 0.0, 0.0]])


def test_factory_explicit_dimension_and_noncontiguous_active_axes():
    from general_lattice import choose_lattice

    assert choose_lattice("square", dim=2, lx=4, ly=1).dim == 2
    lattice = choose_lattice("square", lx=2, ly=1, lz=3, bc="obc")
    assert lattice.dim == 3 and lattice.Ns == 6
    assert lattice.get_nn(0) == [1, -1, 2, -1, -1, -1]
    with pytest.raises(ValueError, match="positive integers"):
        choose_lattice("square", lx=3.5)


def test_topological_region_sectors_tile_disk_without_overlap():
    from general_lattice import LatticeRegionHandler

    square = SquareLattice(lx=9, ly=9, bc="obc")
    regions = LatticeRegionHandler(square)
    disk = set(regions.region_disk(center=[4, 4, 0], radius=3))
    for rotation in (0, 0.4):
        sectors = regions.region_kitaev_preskill(origin=[4, 4, 0], radius=3, rotation=rotation)
        A, B, C = (set(sectors[key]) for key in "ABC")
        assert not (A & B or B & C or A & C)
        assert A | B | C == disk == set(sectors["ABC"])
        assert set(sectors["AB"]) == A | B


def test_package_works_without_matplotlib():
    """Text output, and `import *`, which loaded the plots and failed. A plot asked for by name says what to install."""
    import subprocess
    import sys

    code = """
import sys
from importlib.machinery import PathFinder
find = PathFinder.find_spec
PathFinder.find_spec = lambda name, path=None, target=None: None if name.split('.')[0] == 'matplotlib' else find(name, path, target)
from general_lattice import *
assert format_lattice_summary(SquareLattice(lx=4))
assert 'matplotlib' not in sys.modules
try:
    from general_lattice import plot_regions
except ImportError as error:
    assert 'general-lattice[plot]' in str(error)
else:
    raise AssertionError('matplotlib was not hidden')
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_diagonal_bonds_are_the_square_diagonals():
    """An open 3x3 square has two diagonals per plaquette; a periodic one has four per site; a chain has none."""
    square      = SquareLattice(lx=3, ly=3, bc="obc")
    diagonals   = {tuple(sorted((bond.source, bond.target))) for bond in square.iter_diagonal_bonds()}
    assert diagonals == {(0, 4), (1, 5), (3, 7), (4, 8), (1, 3), (2, 4), (4, 6), (5, 7)}

    ring        = SquareLattice(lx=3, ly=3, bc="pbc")
    assert len(list(ring.iter_diagonal_bonds())) == 2 * ring.Ns

    with pytest.raises(ValueError, match="two dimensions"):
        list(SquareLattice(lx=3, bc="obc").iter_diagonal_bonds())


@pytest.mark.parametrize("size", [1, 2, 5])
def test_directional_ring_bonds_retain_multiplicity_and_winding(size):
    from general_lattice import BoundaryFlux, LatticeDirection, hopping_matrix

    phase = 0.7
    flux = BoundaryFlux({LatticeDirection.X: phase})
    ring = SquareLattice(lx=size, flux=flux)
    bonds = list(ring.iter_bonds())
    assert len(bonds) == size
    assert sum(bond.winding[0] for bond in bonds) == 1
    H = hopping_matrix(ring, sparse=True)
    np.testing.assert_allclose(H.toarray(), H.toarray().conj().T)
    np.testing.assert_allclose(ring.hopping_matrix_with_flux(sparse=True).toarray(), H.toarray())
    momenta = 2 * np.pi * np.fft.fftfreq(size) + phase / size
    np.testing.assert_allclose(np.linalg.eigvalsh(H.toarray()), np.sort(2 * np.cos(momenta)), atol=1e-12)
    combined = ring.hopping_matrix_with_flux(include_nnn=True)
    np.testing.assert_allclose(np.linalg.eigvalsh(combined), np.sort(2 * np.cos(momenta) + 2 * np.cos(2 * momenta)), atol=1e-12)
    if size == 2:
        np.testing.assert_allclose(H[0, 1], 1 + np.exp(-1j * phase))


def test_weighted_graph_bonds_and_portable_export(tmp_path):
    import json
    from general_lattice import export_bonds, hopping_matrix

    adjacency = sp.csr_matrix([[3, 2, 0], [2, 0, -0.5], [0, -0.5, 0]])
    graph = GraphLattice(adjacency)
    np.testing.assert_allclose(hopping_matrix(graph, sparse=True).toarray(), adjacency.toarray())
    np.testing.assert_allclose(graph.hopping_matrix_with_flux(), adjacency.toarray())
    path = export_bonds(graph, tmp_path / "graph.json")
    data = json.loads(path.read_text())
    assert data["schema"] == "general-lattice/bonds" and data["version"] == 1
    assert data["index_base"] == 0 and data["n_sites"] == 3
    assert all(record["winding"] is None for record in data["bonds"])
    restored = np.zeros((3, 3), dtype=complex)
    for record in data["bonds"]:
        i, j = record["source"], record["target"]
        amplitude = complex(*record["weight"])
        restored[i, j] += amplitude
        restored[j, i] += amplitude.conjugate()
    np.testing.assert_allclose(restored, adjacency.toarray())

    ring = SquareLattice(lx=2, flux={"x": 0.3})
    ring_data = json.loads(export_bonds(ring, tmp_path / "ring.json").read_text())
    assert [record["winding"] for record in ring_data["bonds"]] == [[0, 0, 0], [1, 0, 0]]
    assert ring_data["flux_radians"]["x"] == 0.3
    with pytest.raises(ValueError, match="winding"):
        hopping_matrix(GraphLattice(adjacency, flux={"x": 0.3}))
    with pytest.raises(ValueError, match="symmetric"):
        hopping_matrix(GraphLattice([[0, 1], [0, 0]]))


def test_flux_inputs_and_cache_invalidation():
    from general_lattice import BoundaryFlux, LatticeDirection
    from general_lattice.tools import handle_boundary_conditions_detailed

    ring = SquareLattice(lx=101)
    before = ring.dft.copy()
    ring.set_flux(BoundaryFlux({LatticeDirection.X: 0.4}))
    assert ring._dft is None
    assert not np.allclose(before, ring.dft)
    np.testing.assert_allclose(np.einsum("ia,ib->ab", ring.dft.conj(), ring.dft), np.eye(101), atol=1e-12)
    for mode in ("mbc", "sbc"):
        sample = SquareLattice(lx=3, ly=3, lz=3, bc=mode)
        detailed = handle_boundary_conditions_detailed(mode)
        assert tuple(detailed[axis] for axis in ("x", "y", "z")) == sample.periodic_flags()
        assert all(bond.winding[2] == 0 for bond in sample.iter_bonds())
    with pytest.raises(ValueError, match="finite"):
        SquareLattice(lx=3, flux={"x": np.nan})


def test_quspin_flux_hopping_in_one_particle_sector_if_available():
    pytest.importorskip("quspin")
    from quspin.basis import spinless_fermion_basis_1d
    from quspin.operators import hamiltonian
    from general_lattice import quspin_hopping

    for size in (2, 5):
        ring = SquareLattice(lx=size, flux={"x": 0.6})
        basis = spinless_fermion_basis_1d(size, Nf=1)
        H = hamiltonian([["+-", quspin_hopping(ring)]], [], basis=basis, dtype=np.complex128,
                        check_herm=False, check_symm=False, check_pcon=False)
        np.testing.assert_allclose(H.eigvalsh(), np.linalg.eigvalsh(ring.hopping_matrix_with_flux()), atol=1e-12)


@pytest.mark.parametrize("mode", ["obc", "pbc", "mbc", "sbc"])
def test_square_rule_storage_matches_eager_geometry_and_operators(mode):
    eager = SquareLattice(lx=4, ly=3, lz=2, bc=mode)
    rules = SquareLattice(lx=4, ly=3, lz=2, bc=mode, storage="rules")
    assert not isinstance(rules.nn, list)
    assert list(rules.nn) == eager.nn
    assert list(rules.nnn) == eager.nnn
    assert rules.nn[-1] == eager.nn[-1]
    assert rules.nn[1:4] == eager.nn[1:4]
    assert rules.graph_shell(0, 3) == eager.graph_shell(0, 3)
    assert rules.edges() == eager.edges()
    assert quspin_couplings(rules) == quspin_couplings(eager)
    np.testing.assert_array_equal(rules.adjacency_matrix(sparse=True).toarray(), eager.adjacency_matrix(sparse=True).toarray())
    rules.set_flux({"x": 0.3})
    eager.set_flux({"x": 0.3})
    assert list(rules.nn) == eager.nn
    np.testing.assert_allclose(rules.hopping_matrix_with_flux(), eager.hopping_matrix_with_flux())


@pytest.mark.parametrize("lattice_class", [TriangularLattice, HoneycombLattice, HexagonalLattice])
@pytest.mark.parametrize("mode", ["obc", "mbc", "pbc"])
def test_cell_rule_geometry_storage_and_flux_round_trip(lattice_class, mode):
    eager = lattice_class(lx=3, ly=4, lz=2, dim=3, bc=mode)
    rules = lattice_class(lx=3, ly=4, lz=2, dim=3, bc=mode, storage="rules")
    assert not isinstance(rules.nn, list)
    assert list(rules.nn) == eager.nn
    assert list(rules.nnn) == eager.nnn
    assert list(rules.iter_bonds()) == list(eager.iter_bonds())
    np.testing.assert_allclose(rules.hopping_matrix_with_flux(sparse=True).toarray(), eager.hopping_matrix_with_flux())
    rules.set_flux({"x": 0.4, "y": -0.2, "z": 0.1})
    H = rules.hopping_matrix_with_flux(include_nnn=True, sparse=True)
    np.testing.assert_allclose(H.toarray(), H.toarray().conj().T, atol=1e-12)
    blocks, points, _ = rules.kspace_from_realspace(H, block_diag=True)
    np.testing.assert_allclose(rules.realspace_from_kspace(blocks), H.toarray(), atol=1e-12)
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(blocks).ravel()), np.linalg.eigvalsh(H.toarray()), atol=1e-12)


@pytest.mark.parametrize("lattice_class", [HoneycombLattice, HexagonalLattice])
def test_honeycomb_second_neighbors_are_reciprocal_and_geometric(lattice_class):
    lattice = lattice_class(lx=7, ly=7, bc="obc", storage="rules")
    # Central A site; no boundary can truncate its two-step paths.
    site = (3 * 7 + 3) * 2
    first = {j for j in lattice.neighbors(site) if j >= 0}
    second = {j for j in lattice.neighbors(site, order=2) if j >= 0}
    assert len(first) == 3 and len(second) == 6
    assert sorted(second) == lattice.graph_shell(site, 2)
    for neighbor in second:
        assert site in lattice.neighbors(neighbor, order=2)
        assert lattice.subs[neighbor] == lattice.subs[site]
    distances = np.linalg.norm(lattice.positions[sorted(second)] - lattice.positions[site], axis=1)
    np.testing.assert_allclose(distances, np.sqrt(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(lattice.positions[sorted(first)] - lattice.positions[site], axis=1), 1, atol=1e-12)


@pytest.mark.parametrize("lattice_class", [TriangularLattice, HoneycombLattice, HexagonalLattice])
def test_small_periodic_cells_preserve_rule_colors_and_bloch_spectrum(lattice_class):
    from general_lattice import bloch_spectrum, hopping_matrix

    lattice = lattice_class(lx=1, ly=1, flux={"x": 0.3, "y": 0.6}, storage="rules")
    bonds = list(lattice.iter_bonds())
    assert len(bonds) == 3
    assert {bond.color for bond in bonds} == {0, 1, 2}
    H = hopping_matrix(lattice)
    energy, _ = bloch_spectrum(lattice, H)
    np.testing.assert_allclose(energy.ravel(), np.linalg.eigvalsh(H), atol=1e-12)
    if lattice_class is not TriangularLattice:
        dense, _ = lattice.adjacency_matrix(mode="typed", save=False)
        assert all(channel[0, 1] == 1 for channel in dense)
        pytest.importorskip("netket")
        graph = to_netket_graph(lattice, colored=True)
        assert graph.n_edges == 3
        assert set(graph.edge_colors) == {0, 1, 2}


def test_factory_uses_planar_geometry_default_for_thin_lattices():
    from general_lattice import choose_lattice

    for name in ("triangular", "honeycomb", "hexagonal"):
        assert choose_lattice(name, lx=4).dim == 2
        with pytest.raises(ValueError, match="requires"):
            choose_lattice(name, dim=1, lx=4)


@pytest.mark.parametrize("lattice_class", [SquareLattice, TriangularLattice, HoneycombLattice, HexagonalLattice])
def test_phased_translation_generator_is_unitary_and_commutes_with_flux_hopping(lattice_class):
    from general_lattice import translation_generator

    sample = lattice_class(lx=3, ly=2, dim=2, flux={"x": 0.4, "y": -0.3}, storage="rules")
    H = sample.hopping_matrix_with_flux(include_nnn=True, sparse=True)
    for direction, length, phase in (("x", 3, 0.4), ("y", 2, -0.3)):
        T = translation_generator(sample, direction)
        np.testing.assert_allclose((T.conj().T @ T).toarray(), np.eye(sample.Ns), atol=1e-12)
        np.testing.assert_allclose((T @ H - H @ T).toarray(), 0, atol=1e-12)
        np.testing.assert_allclose((T ** length).toarray(), np.exp(-1j * phase) * np.eye(sample.Ns), atol=1e-12)


def test_quspin_symmetry_basis_projector_connects_many_body_coordinates_if_available():
    pytest.importorskip("quspin")
    from quspin.operators import hamiltonian
    from general_lattice import quspin_basis, rotate_operator, rotate_states

    lattice = SquareLattice(lx=4, bc="pbc")
    full_basis = quspin_basis(lattice, Nup=2)
    sector_basis = quspin_basis(lattice, Nup=2, translations={"x": 1})
    projector = sector_basis.get_proj(np.complex128, pcon=True)
    full_H = hamiltonian([["zz", quspin_couplings(lattice)]], [], basis=full_basis, dtype=np.complex128,
                         check_herm=False, check_symm=False, check_pcon=False)
    sector_H = hamiltonian([["zz", quspin_couplings(lattice)]], [], basis=sector_basis, dtype=np.complex128,
                           check_herm=False, check_symm=False, check_pcon=False)
    projected = rotate_operator(full_H.tocsr(), projector)
    np.testing.assert_allclose(projected.toarray(), sector_H.toarray(), atol=1e-12)
    state = np.ones(sector_basis.Ns, dtype=complex) / np.sqrt(sector_basis.Ns)
    embedded = rotate_states(state, projector, inverse=True)
    np.testing.assert_allclose(rotate_states(embedded, projector), state, atol=1e-12)
    fermion_basis = quspin_basis(SquareLattice(lx=5), kind="fermion", Nf=2, translations={"x": 1})
    fermion_projector = fermion_basis.get_proj(np.complex128, pcon=True)
    np.testing.assert_allclose((fermion_projector.conj().T @ fermion_projector).toarray(), np.eye(fermion_basis.Ns), atol=1e-12)
    with pytest.raises(ValueError, match="phased"):
        quspin_basis(SquareLattice(lx=4, flux={"x": 0.2}), translations={"x": 0})


def test_fermion_lifts_preserve_statistics_composition_and_generator_dynamics():
    from itertools import combinations
    from scipy.linalg import expm
    from general_lattice import fermion_basis_rotation, fermion_generator, rotate_operator

    rng = np.random.default_rng(12)
    states = list(combinations(range(4), 2))
    U, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    V, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    R = fermion_basis_rotation(U, states)
    np.testing.assert_allclose(R.conj().T @ R, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(fermion_basis_rotation(U @ V, states), R @ fermion_basis_rotation(V, states), atol=1e-12)
    h = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    h = h + h.conj().T
    H = fermion_generator(sp.csr_matrix(h), states)
    np.testing.assert_allclose(rotate_operator(H, R), fermion_generator(U.conj().T @ h @ U, states, sparse=False), atol=1e-12)
    np.testing.assert_allclose(fermion_basis_rotation(expm(-0.3j * h), states), expm(-0.3j * H.toarray()), atol=1e-12)
    single = [(i,) for i in range(4)]
    np.testing.assert_allclose(fermion_basis_rotation(U, single), U, atol=1e-12)
    np.testing.assert_allclose(fermion_generator(h, single).toarray(), h, atol=1e-12)
    np.testing.assert_allclose(fermion_basis_rotation(U, [()]), [[1]], atol=1e-12)
    np.testing.assert_allclose(fermion_generator(h, [()]).toarray(), [[0]], atol=1e-12)
    R32 = fermion_basis_rotation(U.astype(np.complex64), states)
    assert R32.dtype == np.complex64
    np.testing.assert_allclose(rotate_operator(H, R32), rotate_operator(H, R), atol=2e-6)
    with pytest.raises(ValueError, match="increasing"):
        fermion_basis_rotation(U, [(1, 0)])


def test_phased_fermion_translation_is_sparse_and_handles_exchange_signs():
    from itertools import combinations
    from general_lattice import fermion_basis_rotation, fermion_generator, translation_generator

    ring = SquareLattice(lx=4, flux={"x": 0.5})
    states = list(combinations(range(4), 2))
    T = translation_generator(ring)
    many_T = fermion_basis_rotation(T, states, sparse=True)
    assert sp.issparse(many_T) and many_T.nnz == len(states)
    # |0,3> translates to |1,0>; sorting the creation operators adds a minus sign.
    row, column = states.index((0, 1)), states.index((0, 3))
    np.testing.assert_allclose(many_T[row, column], -np.exp(-0.5j))
    np.testing.assert_allclose((many_T ** 4).toarray(), np.exp(-1j) * np.eye(len(states)), atol=1e-12)
    H = fermion_generator(ring.hopping_matrix_with_flux(sparse=True), states)
    # A translationally invariant density interaction also commutes with the phased lift.
    interaction = [sum(i in occupied and (i + 1) % 4 in occupied for i in range(4)) for occupied in states]
    H = H + sp.diags(interaction, dtype=float)
    np.testing.assert_allclose((many_T @ H - H @ many_T).toarray(), 0, atol=1e-12)
    from general_lattice import symmetry_sector, rotate_operator
    spectra = []
    sector_dimensions = []
    for q in range(4):
        eigenvalue = np.exp(-1j * (2 * np.pi * q + 2 * 0.5) / 4)
        P = symmetry_sector(many_T, eigenvalue)
        sector_dimensions.append(P.shape[1])
        if P.shape[1]:
            np.testing.assert_allclose(many_T @ P, eigenvalue * P, atol=1e-12)
            np.testing.assert_allclose(P.conj().T @ P, np.eye(P.shape[1]), atol=1e-12)
            spectra.extend(np.linalg.eigvalsh(rotate_operator(H, P)))
    assert sum(sector_dimensions) == len(states)
    np.testing.assert_allclose(np.sort(spectra), np.linalg.eigvalsh(H.toarray()), atol=1e-12)


def test_fermion_generator_matches_quspin_exchange_signs_if_available():
    pytest.importorskip("quspin")
    from quspin.operators import hamiltonian
    from general_lattice import fermion_generator, quspin_basis, quspin_hopping

    lattice = SquareLattice(lx=5, flux={"x": 0.4})
    basis = quspin_basis(lattice, kind="fermion", Nf=2)
    states = [tuple(i for i in range(5) if int(state) & (1 << (4 - i))) for state in basis.states]
    expected = hamiltonian([["+-", quspin_hopping(lattice)]], [], basis=basis, dtype=np.complex128,
                           check_herm=False, check_symm=False, check_pcon=False)
    actual = fermion_generator(lattice.hopping_matrix_with_flux(sparse=True), states)
    np.testing.assert_allclose(actual.toarray(), expected.toarray(), atol=1e-12)


def test_exact_winding_queries_and_spanning_cycles():
    ring = SquareLattice(lx=5, flux={"x": 0.3})
    assert ring.bond_winding(4, 0) == (1, 0, 0)
    assert ring.bond_winding(0, 4) == (-1, 0, 0)
    assert ring.is_spanning(range(5))
    assert not ring.is_spanning([0, 1, 2, 4])
    assert SquareLattice(lx=1).is_spanning([0])
    tiny = SquareLattice(lx=2)
    assert tiny.is_spanning([0, 1]) and not tiny.is_spanning([0])
    with pytest.raises(ValueError, match="multiple windings"):
        tiny.bond_winding(0, 1)
    square = SquareLattice(lx=4, ly=4)
    assert not square.is_spanning([0, 1, 4, 5])
    assert square.is_spanning([0, 1, 2, 3])
    for cls in (TriangularLattice, HoneycombLattice, HexagonalLattice):
        sample = cls(lx=4, ly=4, flux={"x": 0.3}, storage="rules")
        assert sample.is_spanning(range(sample.Ns))
        for bond in sample.iter_bonds():
            assert sample.bond_winding(bond.source, bond.target) == bond.winding
            assert sample.bond_winding(bond.target, bond.source) == tuple(-w for w in bond.winding)
        assert not cls(lx=4, ly=4, bc="obc").is_spanning(range(sample.Ns))


def test_custom_unitcell_complex_hopping_arbitrary_orders_and_flux_spectrum():
    from general_lattice import CellBondRule, UnitCellLattice, choose_lattice, hopping_matrix, bloch_spectrum

    inter = 0.7 * np.exp(0.2j)
    rules = {1: [CellBondRule(0, 1, (0,), color=0, weight=1.2),
                 CellBondRule(1, 0, (1,), color=1, weight=inter)],
             4: [CellBondRule(0, 0, (3,), color=2, weight=0.1)]}
    lattice = UnitCellLattice([[1.0]], (5,), rules, basis=[[0.0], [0.25]], flux={"x": 0.4})
    assert lattice.Ns == 10 and lattice.site_index(2, sub=1) == 5
    assert lattice.storage == "rules" and not isinstance(lattice.nn, list)
    H = lattice.hopping_matrix_with_flux(sparse=True)
    energies, points = bloch_spectrum(lattice, H)
    expected = np.abs(1.2 + inter * np.exp(1j * points[..., 0]))
    np.testing.assert_allclose(energies[..., 0], -expected, atol=1e-12)
    np.testing.assert_allclose(energies[..., 1], expected, atol=1e-12)
    blocks, _, _ = lattice.kspace_from_realspace(H, block_diag=True)
    np.testing.assert_allclose(lattice.realspace_from_kspace(blocks), H.toarray(), atol=1e-12)
    long_range = hopping_matrix(lattice, order=4, sparse=True)
    assert long_range.nnz == 10
    assert all(j >= 0 for j in lattice.neighbors(0, order=4))
    assert len(quspin_couplings(lattice, order=4)) == 5
    equivalent = choose_lattice("unitcell", primitive_vectors=[[1.0]], extent=(5,), rules=rules,
                                basis=[[0.0], [0.25]], flux={"x": 0.4})
    np.testing.assert_allclose(equivalent.hopping_matrix_with_flux(), H.toarray())


def test_custom_tilted_embedding_reciprocal_duality_and_rule_validation():
    from general_lattice import CellBondRule, UnitCellLattice

    chain = UnitCellLattice([[0, 0, 2]], (4,), [CellBondRule(0, 0, (1,))])
    assert chain.dim == 1 and chain.embedding_dimension == 3
    np.testing.assert_allclose(chain.positions[:, 2], np.arange(4) * 2)
    np.testing.assert_allclose(np.dot(chain.a1, chain.k1), 2 * np.pi)
    np.testing.assert_allclose(chain.displacement(0, 3), [0, 0, -2])
    np.testing.assert_allclose(chain.site_diff(np.int64(0), np.int64(3), minimum_image=True), [0, 0, -2])
    assert chain.distance(0, 3) == 2
    with pytest.raises(ValueError, match="independent"):
        UnitCellLattice([[1, 0], [2, 0]], (2, 2), [])
    with pytest.raises(ValueError, match="belong"):
        UnitCellLattice([[1]], (2,), [CellBondRule(0, 1, (1,))])
    with pytest.raises(ValueError, match="integer displacements"):
        CellBondRule(0, 0, (0.5,))


def test_skew_periodic_region_distances_use_euclidean_closest_image():
    from itertools import product

    sample = TriangularLattice(lx=3, ly=3, bc="pbc")
    periods = np.array([3 * sample.a1, 3 * sample.a2])
    displacement = 0.49 * periods[0] + 0.49 * periods[1]
    best = sample.minimum_image_displacements(displacement)
    candidates = [displacement - np.array(shift) @ periods for shift in product(range(-3, 4), repeat=2)]
    expected_distance = min(np.linalg.norm(candidate) for candidate in candidates)
    np.testing.assert_allclose(np.linalg.norm(best), expected_distance, atol=1e-12)
    assert np.linalg.norm(best) < np.linalg.norm(displacement)
    origin = sample.positions[0] - displacement
    disk = sample.regions.region_disk(origin[:2], radius=expected_distance + 1e-6, pbc=True)
    assert 0 in disk
    delta, distances = sample.regions._pbc_displacements(origin)
    np.testing.assert_allclose(delta[0], best, atol=1e-12)
    np.testing.assert_allclose(distances[0], expected_distance, atol=1e-12)
    for i, j in ((0, 8), (1, 6), (2, 4)):
        np.testing.assert_allclose(sample.regions.get_shortest_displacement(i, j), sample.displacement(i, j), atol=1e-12)


def test_custom_rule_lattice_solver_graph_colors_if_available():
    pytest.importorskip("netket")
    from general_lattice import CellBondRule, UnitCellLattice

    lattice = UnitCellLattice([[1]], (2,), [CellBondRule(0, 1, (0,), color=0),
                                          CellBondRule(1, 0, (1,), color=1)], basis=[[0], [0.5]])
    graph = to_netket_graph(lattice, colored=True)
    assert graph.n_nodes == 4 and graph.n_edges == 4
    assert set(graph.edge_colors) == {0, 1}


def test_levin_wen_annulus_topology_and_wrapper_parameters():
    from scipy.sparse.csgraph import connected_components
    from general_lattice.tools.regions import LevinWenRegion

    sample = SquareLattice(lx=21, ly=21, bc="obc", storage="rules")
    kwargs = dict(origin=[10, 10], inner_radius=3, outer_radius=8, rotation=0.15, cut_angle=0.9)
    parts = sample.regions.region_levin_wen(**kwargs)
    region = sample.regions.get_region("levin_wen", **kwargs)
    assert isinstance(region, LevinWenRegion)
    assert region.A == parts["A"] and region.annulus == parts["ABC"]
    A, B, C = (set(parts[label]) for label in "ABC")
    assert A and B and C and not (A & B or A & C or B & C)
    radii = np.linalg.norm(sample.positions - [10, 10, 0], axis=1)
    assert A | B | C == set(np.flatnonzero((radii >= 3) & (radii < 8)))
    adjacency = sample.adjacency_matrix(sparse=True)
    for label, expected in (("ABC", 1), ("AB", 1), ("BC", 1), ("B", 2)):
        sites = parts[label]
        assert connected_components(adjacency[sites][:, sites], directed=False, return_labels=False) == expected
    with pytest.raises(ValueError, match="radii"):
        sample.regions.region_levin_wen(inner_radius=4, outer_radius=3)
    with pytest.raises(ValueError, match="cut_angle"):
        sample.regions.region_levin_wen(cut_angle=np.pi)
    with pytest.raises(ValueError, match="nonempty"):
        LevinWenRegion(A=[], B=[1], C=[2])


def test_torus_cuts_and_region_kinds():
    """Rows, columns, diagonals and disks get the kind and the winding that a drawing of the torus shows."""
    from general_lattice import TorusGraph, cylinder_cut, intersection_number

    torus = TorusGraph(SquareLattice(lx=4, ly=4))
    assert torus.classify([0, 1, 2, 3]) == ("cylinder", (1, 0))
    assert torus.classify([0, 4, 8, 12]) == ("cylinder", (0, 1))
    assert torus.classify([0, 1, 4, 5]) == ("contractible", None)
    assert torus.classify([0, 1, 2, 3, 4, 8, 12]) == ("contractible", None)
    assert not torus.is_contractible([0, 1, 2, 3, 4, 8, 12])
    assert torus.classify([0, 1, 2, 3, 8, 9, 10, 11]) == ("other", None)

    honeycomb   = TorusGraph(HoneycombLattice(lx=4, ly=4))
    cuts        = {name: cylinder_cut(honeycomb, name, width=1, shift=1) for name in ("x", "y", "xy")}
    assert [cut.winding for cut in cuts.values()] == [(0, 1), (1, 0), (1, -1)]
    assert all(len(cut.A) == 8 and sorted(cut.A + cut.B) == list(range(32)) for cut in cuts.values())
    assert all(intersection_number(cuts[a].winding, cuts[b].winding) == 1 for a, b in (("x", "y"), ("x", "xy"), ("y", "xy")))
    # The sites of one diagonal of the square lattice share no bond.
    with pytest.raises(ValueError, match="not a cylinder"):
        cylinder_cut(torus, "xy", width=1)
    with pytest.raises(ValueError, match="periodic along both axes"):
        TorusGraph(SquareLattice(lx=4, ly=4, bc="sbc"))


def test_clusters_make_a_region_wind_without_bonds():
    """Two clusters that join the same two sites around the torus close a winding cycle in a region without any bond."""
    from general_lattice import TorusGraph

    square      = SquareLattice(lx=4, ly=4)
    clusters    = [[(0, 0, 0), (2, 2, 0)], [(2, 2, 0), (0, 4, 0)]]
    assert TorusGraph(square).is_contractible([0, 2])
    assert TorusGraph(square, clusters[:1]).is_contractible([0, 2])
    assert not TorusGraph(square, clusters).is_contractible([0, 2])


def test_torus_partitions_are_checked_and_rebuilt_from_their_geometry():
    """Every candidate has the boundary loops its entropy combination assumes, and its geometry builds it again."""
    from general_lattice import (TorusGraph, kitaev_preskill_candidates, kitaev_preskill_partition,
                                 levin_wen_candidates, levin_wen_partition)

    torus = TorusGraph(HoneycombLattice(lx=5, ly=5))
    # A connected region without winding has one boundary loop per connected part of its complement.
    loops = lambda sites: sum(len(torus.components(torus.complement(part))) for part in torus.components(sites))
    for candidates, partition, expected in (
        (kitaev_preskill_candidates, kitaev_preskill_partition, dict(A=1, B=1, C=1, AB=1, AC=1, BC=1, ABC=1)),
        (levin_wen_candidates, levin_wen_partition, dict(AB=1, BC=1, B=2, ABC=2)),
    ):
        pool = candidates(torus)
        assert pool
        for region in pool:
            assert {label: loops(region[label]) for label in expected} == expected
            again = partition(torus, **region.geometry)
            assert (again.A, again.B, again.C) == (region.A, region.B, region.C)
    with pytest.raises(ValueError, match="injectivity radius"):
        kitaev_preskill_partition(torus, [0.0, 0.0], radius=torus.lattice.injectivity_radius)


def test_sector_boundaries_do_not_depend_on_rounding():
    """A center moved by a lattice vector gives the moved sectors, also for sites on a boundary and at the center."""
    lattice     = HoneycombLattice(lx=5, ly=5)
    center      = lattice.positions[0, :2]
    base        = lattice.regions.region_kitaev_preskill(origin=center, radius=1.9, rotation=np.pi, use_pbc=True)
    annulus     = lattice.regions.region_levin_wen(origin=center, inner_radius=0.5, outer_radius=1.9, use_pbc=True)
    for x in range(5):
        for y in range(5):
            # Sites are ordered by basis, then x, then y.
            cells   = np.arange(lattice.Ns) // 2
            moved   = 2 * ((cells // 5 + y) % 5 * 5 + (cells % 5 + x) % 5) + np.arange(lattice.Ns) % 2
            origin  = center + x * np.asarray(lattice.a1)[:2] + y * np.asarray(lattice.a2)[:2]
            sectors = lattice.regions.region_kitaev_preskill(origin=origin, radius=1.9, rotation=np.pi, use_pbc=True)
            arcs    = lattice.regions.region_levin_wen(origin=origin, inner_radius=0.5, outer_radius=1.9, use_pbc=True)
            for label in "ABC":
                assert sectors[label] == sorted(moved[base[label]])
                assert arcs[label] == sorted(moved[annulus[label]])


def test_legacy_translation_api_matches_flux_generator_and_rejects_open_axes():
    from general_lattice import translation_generator

    ring = SquareLattice(lx=5, flux={"x": 0.4})
    T, inactive_y, inactive_z = ring.translation_operators(sparse=True)
    expected = translation_generator(ring)
    np.testing.assert_allclose(T.toarray(), expected.toarray())
    assert inactive_y.nnz == inactive_z.nnz == 0
    np.testing.assert_allclose(ring.translation_operators()[0], expected.toarray())
    H = ring.hopping_matrix_with_flux(sparse=True)
    np.testing.assert_allclose((T @ H - H @ T).toarray(), 0, atol=1e-12)
    with pytest.raises(ValueError, match="periodic"):
        SquareLattice(lx=4, bc="obc").translation_operators()
    with pytest.raises(ValueError, match="canonical"):
        GraphLattice.from_edges(2, [(0, 1)]).translation_operators()


def test_complex_graph_weights_survive_sparse_storage_mutation_and_export(tmp_path):
    import json
    from general_lattice import export_bonds, hopping_matrix, quspin_hopping

    phase = np.exp(0.4j)
    expected = np.array([[0, phase, 0.3j], [phase.conjugate(), 0, 2], [-0.3j, 2, 0]], dtype=complex)
    graph = GraphLattice.from_edges(3, [(0, 1, phase), (1, 2, 2), (0, 2, 0.3j)])
    assert sp.issparse(graph.adjacency)
    np.testing.assert_allclose(hopping_matrix(graph), expected)
    np.testing.assert_allclose(hopping_matrix(GraphLattice(expected)), expected)
    reconstructed = np.zeros_like(expected)
    for weight, i, j in quspin_hopping(graph):
        reconstructed[i, j] += weight
    np.testing.assert_allclose(reconstructed, expected)
    data = json.loads(export_bonds(graph, tmp_path / "graph.json").read_text())
    assert data["bonds"][0]["weight"] == [phase.real, phase.imag]
    assert graph.edge_list(include_weights=True)[0][2] == phase
    graph.remove_edge(0, 2)
    graph.add_to_edge(0, 1, 0.2j)
    assert graph.adjacency[0, 1] == phase + 0.2j
    assert graph.adjacency[1, 0] == (phase + 0.2j).conjugate()
    real_graph = GraphLattice.from_edges(3, [(0, 1)])
    assert not np.iscomplexobj(real_graph.adjacency)
    real_graph.add_couplings([(1, 2, 1j)])
    assert np.iscomplexobj(real_graph.adjacency)
    np.testing.assert_allclose(hopping_matrix(real_graph), real_graph.adjacency.toarray())
    with pytest.raises(ValueError, match="finite"):
        real_graph.add_edge(0, 2, np.nan)
    with pytest.raises(TypeError):
        GraphLattice.from_edges(3, [(0.5, 1)])


def test_special_momenta_keep_only_points_on_the_cluster_grid():
    assert set(HoneycombLattice(lx=3, ly=3).special_momenta()) == {"Gamma", "K", "Kp"}
    assert set(HoneycombLattice(lx=4, ly=3).special_momenta()) == {"Gamma", "M"}
    square = SquareLattice(lx=4, ly=3)
    momenta = square.special_momenta()
    assert set(momenta) == {"Gamma", "X"}
    np.testing.assert_allclose(momenta["X"][:2], [np.pi, 0.0], atol=1e-12)


def test_k_grid_uses_active_directions_and_optional_half_shift():
    square = SquareLattice(lx=4, ly=4)
    grid = square.k_grid(3)
    assert grid.shape == (9, 3)
    np.testing.assert_allclose(grid[0], np.zeros(3))
    np.testing.assert_allclose(grid[1], square.k2 / 3)

    shifted = square.k_grid((2, 2), shift=True)
    np.testing.assert_allclose(shifted[0], (square.k1 + square.k2) / 4)

    chain = SquareLattice(lx=6)
    assert chain.k_grid((3,)).shape == (3, 3)
    with pytest.raises(ValueError, match="one positive count"):
        square.k_grid((2, 2, 2))


def test_region_and_structure_plot_helpers_are_public():
    pytest.importorskip("matplotlib")
    from general_lattice import plot_lattice_structure, plot_regions

    lattice = SquareLattice(lx=4, ly=4)
    fig, axis = plot_regions(lattice, {"A": lattice.regions.region_half("x")})
    assert fig is not None and axis is not None
    fig, axis = plot_lattice_structure(lattice)
    assert fig is not None and axis is not None
