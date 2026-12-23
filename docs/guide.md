# Usage and conventions

The package exposes lattice geometry, operator inputs, and solver adapters. These notes state the conventions that the code relies on and that a caller must know.

| Topic | File |
| --- | --- |
| Site ordering, lattice classes, custom unit cells, distances | [geometry.md](geometry.md) |
| Boundary modes, boundary flux, local hopping phases | [boundaries.md](boundaries.md) |
| Bloch projectors, momentum grids, spectra, high-symmetry paths | [momentum.md](momentum.md) |
| Operator and state rotations, fermionic orbital lifts | [bases.md](bases.md) |
| Translation generators and many-body symmetry sectors | [symmetry.md](symmetry.md) |
| Disk, half-system, sublattice, plaquette, Kitaev-Preskill, and Levin-Wen selections, cuts and region topology on a torus | [regions.md](regions.md) |
| NetKet graphs and QuSpin coupling lists and bases | [adapters.md](adapters.md) |
| Text summaries, plots, bond records, JSON and HDF5 export | [output.md](output.md) |
| Memory and construction costs | [storage.md](storage.md) |
