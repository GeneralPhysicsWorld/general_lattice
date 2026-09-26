"""Small geometry adapters for external many-body libraries."""

from __future__ import annotations

from .lattice import Lattice


def to_netket_graph(lattice: Lattice, *, colored: bool = False, preserve_multiplicity: bool = True):
    """to_netket_graph(lattice, *, colored=False, preserve_multiplicity=True) -> netket.graph.Graph.

    Preserve site indices and forward nearest-neighbor bonds, including parallel
    bonds in small periodic cells unless ``preserve_multiplicity=False``. With
    ``colored=True``, use integer ``lattice.bond_type(i, j)`` as the NetKet
    edge color; generic nearest-neighbor bonds receive color zero.
    The graph carries topology only; boundary flux belongs in the operator.
    """
    try:
        from netket.graph import Graph
    except ImportError as exc:
        raise ImportError("Install the 'netket' extra to use to_netket_graph().") from exc

    edges = []
    for bond in lattice.iter_bonds():
        i, j = bond.source, bond.target
        if i == j:
            continue
        if colored:
            color = bond.color
            color = 0 if color == "nn" else int(color)
            if color < 0:
                raise ValueError("Every exported bond must have a nonnegative integer color.")
            edges.append((i, j, color))
        else:
            edges.append((i, j))
    if not preserve_multiplicity:
        edges = sorted({(min(edge[0], edge[1]), max(edge[0], edge[1]), *edge[2:]) for edge in edges})
    return Graph(edges=edges, n_nodes=lattice.Ns)


def quspin_couplings(lattice: Lattice, strength: complex = 1.0, *, order: int = 1, preserve_multiplicity: bool = True) -> list[list]:
    """quspin_couplings(lattice, strength=1, *, order=1, preserve_multiplicity=True) -> list[list].

    Return ``[[strength, i, j], ...]`` for forward bonds. These
    are geometry-only couplings for a QuSpin operator string such as ``"zz"``.
    Parallel periodic bonds are retained by default. The function does not
    encode boundary flux phases or the winding direction of each bond.
    """
    pairs = []
    for bond in lattice.iter_bonds(order=order):
        i, j = bond.source, bond.target
        if i != j:
            pairs.append((min(i, j), max(i, j)))
    if not preserve_multiplicity:
        pairs = sorted(set(pairs))
    return [[strength, i, j] for i, j in pairs]


def quspin_hopping(lattice: Lattice, strength: complex = 1.0, *, order: int = 1) -> list[list]:
    """quspin_hopping(lattice, strength=1, *, order=1) -> '+-' couplings.

    Return forward amplitudes and their conjugate reverse entries for a QuSpin
    operator string '+-'. Include graph weights, explicit winding flux phases,
    and periodic multiplicity. Use with a particle basis whose site ordering
    matches the lattice. No minus sign is implicit. The list is a Hermitian
    hopping operator for bosonic or fermionic creation/annihilation operators.
    """
    couplings = []
    for bond in lattice.iter_bonds(order=order):
        amplitude = bond.amplitude(lattice.flux, strength)
        couplings.extend(([amplitude, bond.source, bond.target],
                          [complex(amplitude).conjugate(), bond.target, bond.source]))
    return couplings


def quspin_basis(lattice: Lattice, kind="spin", *, translations=None, **kwargs):
    """quspin_basis(lattice, kind='spin', *, translations=None, **kwargs) -> basis.

    Delegate many-body basis construction and statistics to QuSpin. Kind is
    'spin', 'fermion' (spinless), or 'boson'. Translation sectors are a mapping
    such as {'x': 0, 'y': 1}; QuSpin labels eigenvalues exp(-2*pi*i*q/L).
    Other solver options and symmetry blocks pass through unchanged. Pure site
    permutations cannot impose boundary-gauge flux sectors. Use get_proj() on
    the returned basis to connect it to rotate_operator() and rotate_states().
    """
    from .tools.lattice_symmetry import translation_permutation
    from .tools.lattice_tools import LatticeDirection
    from numbers import Integral
    try:
        from quspin.basis import spin_basis_general, spinless_fermion_basis_general, boson_basis_general
    except ImportError as exc:
        raise ImportError("Install general-lattice[quspin] to construct a QuSpin basis.") from exc
    factories = {"spin": spin_basis_general, "fermion": spinless_fermion_basis_general, "boson": boson_basis_general}
    if kind not in factories:
        raise ValueError("kind must be 'spin', 'fermion', or 'boson'.")
    if translations and lattice.has_flux:
        raise ValueError("Boundary-gauge flux sectors require phased many-body translations, not pure site permutations.")
    options = dict(kwargs)
    for direction, sector in (translations or {}).items():
        direction = direction if isinstance(direction, LatticeDirection) else LatticeDirection[str(direction).upper()]
        length = (lattice.Lx, lattice.Ly, lattice.Lz)[direction.value]
        if isinstance(sector, bool) or not isinstance(sector, Integral) or not 0 <= sector < length:
            raise ValueError("Translation sector must be an integer in [0, axis_length).")
        name = "k" + direction.name.lower() + "block"
        if name in options:
            raise ValueError(f"Translation block {name!r} was specified twice.")
        options[name] = (translation_permutation(lattice, direction), int(sector))
    return factories[kind](lattice.Ns, **options)
