# Solver adapters

```python
from general_lattice import SquareLattice, quspin_couplings, to_netket_graph

sample      = SquareLattice(lx=6, ly=4, bc="obc")
couplings   = quspin_couplings(sample, strength=0.5)
# static = [["zz", couplings]]             # Pass to a QuSpin Hamiltonian.
# netket_graph = to_netket_graph(sample)   # Requires the netket extra.
```

An adapter keeps the geometry's site ids and, by default, its forward-bond multiplicity. Pass `preserve_multiplicity=False` for unique undirected pairs. A NetKet graph carries topology and optional bond colors. A QuSpin coupling list carries amplitudes only, so operator strings, spin normalization, Hilbert sectors, and coefficients stay with the solver. Both adapters describe geometry and nothing else.

`quspin_hopping()` with `"+-"` gives particle hopping. It carries the graph weights, the exact winding phases of a regular lattice, and the bond multiplicity, and it adds the conjugate reverse entries. The overall sign stays your choice. A generic graph leaves its winding unspecified, so the bond-based hopping export rejects a nontrivial flux there.

Basis construction is delegated to QuSpin, with the translation conventions of [symmetry](symmetry.md).
