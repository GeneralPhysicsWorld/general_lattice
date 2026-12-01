# Geometry and connectivity

The site arrays describe one lattice without further inference. `positions` holds physical Cartesian coordinates, `cells` the cell origins without the basis offset, and `subs` the basis-site index of each site. Extents count unit cells, so `Ns` includes every basis site, and ids start at zero. A site id and a cell index are therefore not interchangeable.

```python
from general_lattice import SquareLattice, GraphLattice

lattice         = SquareLattice(lx=6, ly=4, bc="obc")
neighbors       = lattice.neighbors(0, order=1)
shell           = lattice.graph_shell(0, distance=3)
matrix          = lattice.adjacency_matrix(sparse=True, save=False)
graph           = GraphLattice.from_edges(5, [(0, 1, 2.0), (1, 2)])
weighted_edges  = graph.edge_list(include_weights=True)
```

A neighbor row from an open boundary can contain `-1` in place of a missing neighbor. Skip those entries when you build an operator. Forward rows keep the periodic bond multiplicity, so a short periodic axis can list the same neighbor more than once. `edges()` collapses that to unique undirected pairs, and `graph_shell()` gives shortest-path distance over nearest-neighbor connections for any geometry.

Graph adjacency can be dense or sparse. `from_edges()` keeps isolated nodes and uses sparse storage. `adjacency_matrix()` describes connectivity, whereas `graph.adjacency` retains the supplied weights. Graph mutations rebuild derived neighbor data.

## Lattice classes

| Class | Geometry | Dimensions | Sites per cell | Nearest neighbors in the bulk |
| --- | --- | --- | --- | --- |
| `SquareLattice` | Chain, square lattice, or simple cubic lattice | 1, 2, 3 | 1 | Two per active axis |
| `TriangularLattice` | Triangular plane or stacked triangular planes | 2, 3 | 1 | Six in each plane |
| `HoneycombLattice` | Honeycomb lattice with zigzag orientation | 2, 3 | 2 | Three in each plane |
| `HexagonalLattice` | Honeycomb lattice with armchair orientation | 2, 3 | 2 | Three in each plane |
| `UnitCellLattice` | User-defined primitive vectors, basis, and bond rules | 1, 2, 3 | User-defined | Defined by rules |
| `GraphLattice` | Weighted graph with an optional Cartesian embedding | No required crystal geometry | Not applicable | Defined by adjacency |

The coordination counts refer to the planar or axial bulk, before open boundaries remove bonds. The triangular, honeycomb, and hexagonal three-dimensional geometries stack planes with same-basis-site vertical bonds. Their vertical displacements are one cell for order one and two cells for order two. A strip of a planar geometry uses `dim=2, ly=1`.

Neighbor order is geometry-specific. For `SquareLattice`, order two is an axial displacement of two cells. For honeycomb and hexagonal planes, it gives six neighbors on the same sublattice at distance $\sqrt{3}a$, where $a$ is the nearest-neighbor spacing. Triangular order two contains twelve planar neighbors at distances $\sqrt{3}a$ and $2a$. `graph_shell()` selects a shortest-path shell instead, for any geometry.

## Custom unit cells and long-range connections

`UnitCellLattice` takes independent primitive vectors as rows, positive cell extents, Cartesian basis offsets, and oriented `CellBondRule` records. A rule gives source and target basis ids, integer cell displacement, color, and complex weight. Only one orientation is supplied, and its conjugate reverse is automatic. Duplicate rules represent additional physical bonds and are summed. A zero-displacement same-site rule contributes twice its real weight to an onsite matrix entry.

```python
from general_lattice import UnitCellLattice, CellBondRule, hopping_matrix

rules   = {
    1: [CellBondRule(0, 1, (0,), weight=1.0),
        CellBondRule(1, 0, (1,), color=1, weight=0.7)],
    3: [CellBondRule(0, 0, (3,), color=2, weight=0.1)],
}
ssh     = UnitCellLattice([[1.0]], (20,), rules, basis=[[0.0], [0.5]], flux={"x": 0.3})
H       = hopping_matrix(ssh, sparse=True) + hopping_matrix(ssh, order=3, sparse=True)
site    = ssh.site_index(2, sub=1)
```

Order labels are positive integers the model defines, and they need not follow radial shells. A plain sequence of rules is order one, and an order with no rules is empty.

An offset outside the active lattice dimensions is invalid, but the embedding may have more dimensions than the lattice. `[[0, 0, 2]]` then describes a chain along Cartesian z with spacing two. Site ids run basis-fastest, then x, y, z. The reciprocal vectors satisfy duality with the supplied primitive vectors and lie in their span.

## Distances

`minimum_image_displacements(vectors)` chooses the shortest Euclidean displacement modulo active periodic lattice vectors. This includes skew cells, for which independently rounding fractional coordinates can select the wrong image. `displacement(i, j)` and `distance(i, j)` use the same convention. The finite image search depends on the conditioning of the primitive vectors, so highly skew cells can cost more. Graph distances instead follow graph connectivity and require no Cartesian embedding.
