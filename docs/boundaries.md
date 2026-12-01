# Boundaries and flux

`pbc` keeps every active direction periodic, and `obc` makes them all open. `mbc` is periodic along x only, and `sbc` along y only. A nonempty `flux` gives boundary phases in radians and selects the twisted mode.

```python
from general_lattice import SquareLattice

ring        = SquareLattice(lx=8, flux={"x": 0.3})
hopping     = ring.hopping_matrix_with_flux()
```

For an ordinary ring of at least three sites, a positive forward boundary winding contributes $e^{i\phi}$ to the corresponding matrix entry, where $\phi$ is the x boundary phase. The reverse entry is its complex conjugate. Operator signs and hopping strengths belong to the model.

A pair of site ids does not uniquely determine winding when parallel bonds occur in a small periodic cell, and a generic pair-based phase helper cannot resolve that ambiguity. Regular `iter_bonds()` supplies exact directional winding instead. Its hopping assembly supports short periodic axes and multiple wraps without inferring direction from a pair of ids.

## Local hopping phases on irregular graphs

Adjacency weights may be real or complex. Hermitian hopping needs `adjacency[i, j] = conjugate(adjacency[j, i])`, which `from_edges()` and the symmetric mutation methods supply on their own. A real graph keeps real storage, and an imaginary weight promotes the dtype.

```python
import numpy            as np
from general_lattice    import GraphLattice

phase_graph     = GraphLattice.from_edges(3, [(0, 1, np.exp(0.4j)), (1, 2), (0, 2)])
H_graph         = phase_graph.hopping_matrix_with_flux(sparse=True)
```

Here the edge weights specify the gauge. Local Peierls phases can also be encoded in custom cell-rule weights. Boundary `flux` is a separate twist through periodic cell boundaries, and it does not generate a spatial magnetic-field gauge. Generic graphs do not acquire boundary winding from their coordinate embedding, so they need an explicit gauge before a physical flux has a meaning.
