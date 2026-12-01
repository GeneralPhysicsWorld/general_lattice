# Storage

Sparse operators and rule connectivity never build the dense geometry matrix. Memory still grows with the number of sites for positions, cell labels, momentum grids, and some symmetry metadata. Explicit DFT matrices, full Fourier transforms, dense symmetry decompositions, and generic many-body orbital rotations can grow quadratically instead, so request them deliberately.

Regular classes take `storage="rules"` or `storage="eager"`. Rule mode computes a neighbor row when it is read and keeps none. Eager mode stores them. Coordinates stay in memory either way, and custom cells use rules by default. A returned rule row is temporary, so changing it does not change the geometry. Rules trade repeated neighbor computation for lower retained connectivity storage.

NetKet and QuSpin remain optional. Their Hilbert spaces and solvers determine many-body scaling.
