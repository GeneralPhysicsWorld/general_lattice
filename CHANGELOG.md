# Changelog

The newest version comes first. A version is a git tag, and [INSTALLATION.md](INSTALLATION.md) shows how to install one.

## 0.1.0 - 2026-12-17

The first tagged version.

### Contents

- Square, triangular, honeycomb and hexagonal lattices, custom unit cells and weighted graphs.
- Directional bonds with winding and multiplicity, and the hopping matrix built from them.
- Periodic, open, mixed and twisted boundaries.
- Momentum grids, Bloch blocks, high-symmetry points and band paths.
- Basis rotations, translation generators and symmetry sectors.
- Subsystem regions, including the Kitaev-Preskill and Levin-Wen partitions.
- Plots, export to JSON and HDF5, and adapters for NetKet and QuSpin.

### Documentation

- New README with a gallery, and the script that draws it.
- INSTALLATION.md and this changelog.

### Known issues

- `TriangularLattice`: the point `K` has the fractional coordinates (1/3, 1/3), which is not the corner of the Brillouin zone. The default band path and `TRIANGULAR_2D` use it too. The corner is (2/3, 1/3), which the point `Kp` has. Give the path explicitly until this is corrected.
- `bloch_spectrum` with explicit `kpoints` gives wrong energies, without a warning, at momenta that are not on the grid of the finite lattice. See [docs/momentum.md](docs/momentum.md) for the exact way.
- `bz_path` ends one step before its last point, and the index of its last label is one past the end of the arrays. Use `min(index, len(distance) - 1)`.
