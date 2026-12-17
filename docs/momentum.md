# Momentum space and spectra

Let $N_c$ count cells, $a$ label a basis site, $s(i)$ identify the basis site of site $i$, and $R_i$ be its cell position. Cell positions exclude the basis offset. The cell-gauge projector at wavevector $k$ is

$$
W_{ia}(k)=\delta_{a,s(i)}\frac{e^{ik\cdot R_i}}{\sqrt{N_c}},\qquad H(k)=W(k)^\dagger H W(k)\;.
$$

```python
from general_lattice import SquareLattice, bloch_spectrum

periodic                        = SquareLattice(lx=8, bc="pbc")
H                               = periodic.adjacency_matrix(sparse=True, save=False)
blocks, kgrid, fractional_grid  = periodic.kspace_from_realspace(H, block_diag=True)
energies, points, vectors       = bloch_spectrum(periodic, H, return_eigenvectors=True)
recovered_H                     = periodic.realspace_from_kspace(blocks)
```

The default grid follows unshifted `numpy.fft.fftfreq` order, shifted by the boundary flux when one is set. Blocks have shape `(Lx, Ly, Lz, Nb, Nb)`. Energies have shape `(Lx, Ly, Lz, Nb)` and are sorted ascending in each block, so the band index reads off the last axis. Eigenvector columns use the basis-site coordinates. Explicit Cartesian `kpoints` replace the grid with one leading momentum axis.

Explicit points must belong to the momentum grid of the finite lattice. At any other point the plane wave does not fit the periodic boundary, and the projected block is not the Bloch Hamiltonian, so `bloch_spectrum()` raises `ValueError`. Open axes carry no momentum and are not checked. For a smooth band path, diagonalize one cell with the boundary phases $\phi_\mu=2\pi f_\mu$, where $f_\mu$ are the fractional coordinates of the momentum. The README shows an example.

Bloch blocks contain the complete operator only when momentum sectors decouple. Their inverse reconstructs the momentum-diagonal projection for a general operator, and open boundaries or disorder generally couple momenta. Full matrix mode, `block_diag=False`, keeps those couplings and is invertible for an arbitrary site-basis matrix. A generic graph has no canonical Fourier basis, so use explicit basis rotations instead. `bloch_spectrum()` checks Hermiticity of the projected blocks, but it does not establish translation symmetry or infer a many-body spectrum.

## High-symmetry points and paths

`high_symmetry_points()` returns the named points of a geometry with fractional coordinates, a LaTeX label, and a description. `bz_path()` interpolates through them and returns the Cartesian points, the cumulative distance for plotting, the tick positions with labels, and the fractional coordinates. With no argument it uses the default path of the geometry, and a `StandardBZPath` member selects a named standard path. `bz_path_data()` selects the nearest sampled points of a computed grid along the same path.
