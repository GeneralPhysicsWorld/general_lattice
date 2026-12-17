# Changelog

The newest version comes first. A version is a git tag, and [INSTALLATION.md](INSTALLATION.md) shows how to install one.

## 0.1.2 - 2026-12-17

### Fixed

- `from general_lattice import *` works without Matplotlib. The plotting names are then left out. Imported by name, they still say which extra to install.
- `plot_lattice_structure` and `run_lattice_tests`, which calls it, failed on every call.

## 0.1.1 - 2026-12-17

### Fixed

- `TriangularLattice`: `K` is now the zone corner (2/3, 1/3). It was (1/3, 1/3), a point inside the zone. `Kp` is now the other corner, (1/3, 2/3). The default band path and `TRIANGULAR_2D` follow. Band plots of the triangular lattice made before this version are wrong on both segments that meet at `K`.
- `bloch_spectrum` raises `ValueError` for explicit `kpoints` that are not on the momentum grid of a periodic lattice. It returned wrong energies there, so results at such points need a new calculation. [docs/momentum.md](docs/momentum.md) has the exact way for any momentum. The default grid was never affected.
- `bz_path` ends at its last point, and its last label has a valid index. The arrays are one point longer than before.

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

All three are fixed in 0.1.1: the wrong `K` of `TriangularLattice`, wrong energies of `bloch_spectrum` at momenta off the grid, and the missing last point of `bz_path`.
