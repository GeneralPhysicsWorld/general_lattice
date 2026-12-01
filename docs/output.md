# Visualization and export

```python
from general_lattice import SquareLattice, format_lattice_summary, plot_bonds, save_bonds

sample = SquareLattice(lx=6, ly=4, bc="obc")
print(format_lattice_summary(sample))
# ax = plot_bonds(sample)                     # Requires the plot extra.
# fig, ax = sample.plot.structure()
# save_bonds(sample, ".", "sample_bonds.h5")   # Requires the export extra.
```

A text summary prints without Matplotlib, so it works in a headless job. Plot helpers return figures and axes for further customization, and the plotting demo shows real-space structures, Brillouin zones, and regions.

HDF5 export writes zero-based edge pairs to `bonds` and stores `n_sites` as an attribute, so readers in other languages can preserve isolated sites. This export contains topology only. It does not serialize weighted operators, basis transforms, or winding records.

## Directional bond schema

A `Bond` record holds `source`, `target`, `winding`, `weight`, `order`, and `color`, and stands for one physical undirected bond with a chosen orientation. Its amplitude goes into `H[source, target]` and the conjugate into `H[target, source]`, so several records may share a site pair. Regular lattices generate the records from their cell displacement rules. A periodic self-bond puts its amplitude and conjugate on the diagonal, and a graph onsite term uses half its adjacency weight to follow the same rule.

```python
from general_lattice import SquareLattice, hopping_matrix, quspin_hopping, export_bonds

short_ring          = SquareLattice(lx=2, flux={"x": 0.3}, storage="rules")
H                   = hopping_matrix(short_ring, sparse=True)
particle_couplings  = quspin_hopping(short_ring)
# export_bonds(short_ring, "short_ring.json")
```

`export_bonds()` writes UTF-8 JSON with schema `general-lattice/bonds` and version 1. The file specifies `index_base=0`, `n_sites`, Cartesian `positions`, `boundary`, `flux_radians`, and a `bonds` array. Each bond has the six record fields. Complex weights use `[real, imaginary]`. Winding is `[wx, wy, wz]` or `null` when unspecified.

To construct the matrix, multiply each weight by its boundary phase, accumulate the specified matrix entry, and accumulate its complex conjugate in the reverse entry. Retain every record when reconstructing parallel bonds. The schema does not specify a many-body basis or particle statistics.
