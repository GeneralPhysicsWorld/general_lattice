"""Directional bonds and portable operator inputs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True, slots=True)
class Bond:
    """Bond(source, target, winding=None, weight=1, order=1, color=0).

    One oriented representative of an undirected physical bond. Winding counts
    positive crossings of each periodic cell boundary. None means that winding
    is unspecified, as on a generic graph. Distinct records may connect the same
    pair of sites. Weight multiplies H[source, target]; the reverse has its
    complex conjugate. A winding bond may connect a site to itself.
    """

    source: int
    target: int
    winding: tuple[int, int, int] | None = None
    weight: complex = 1.0
    order: int = 1
    color: int | str = 0

    def amplitude(self, flux=None, strength=1.0):
        """amplitude(flux=None, strength=1) -> strength * weight * winding phase.

        Nontrivial BoundaryFlux requires specified winding. The returned value
        multiplies the matrix entry [source, target].
        """
        if flux and self.winding is None:
            raise ValueError("Flux requires bonds with explicit winding numbers.")
        phase = flux.phase_product(*self.winding) if flux is not None and self.winding is not None else 1.0
        return strength * self.weight * phase


def hopping_matrix(lattice, strength=1.0, *, order=1, sparse=False):
    """hopping_matrix(lattice, strength=1, *, order=1, sparse=False) -> matrix.

    Sum each bond and its Hermitian conjugate, retaining parallel bonds and
    winding phases. A winding self-bond contributes twice its real amplitude.
    Graph weights are included. Nontrivial flux requires explicit winding data.
    No minus sign or many-body operator normalization is supplied implicitly.
    """
    rows, columns, values = [], [], []
    for bond in lattice.iter_bonds(order=order):
        value = bond.amplitude(lattice.flux, strength)
        rows.extend((bond.source, bond.target))
        columns.extend((bond.target, bond.source))
        values.extend((value, np.conj(value)))
    result = sp.coo_matrix((np.asarray(values, dtype=complex), (rows, columns)), shape=(lattice.Ns, lattice.Ns)).tocsr()
    result.sum_duplicates()
    return result if sparse else result.toarray()


def export_bonds(lattice, path, *, order=1):
    """export_bonds(lattice, path, *, order=1) -> Path.

    Write versioned JSON with zero-based site ids, coordinates, boundary phases
    in radians, and directional bonds. Complex weights use [real, imaginary].
    Unspecified winding is null. The file retains parallel bonds and isolated
    sites. It stores geometry and weights, not a solver Hilbert-space basis.
    """
    records = []
    for bond in lattice.iter_bonds(order=order):
        weight = complex(bond.weight)
        records.append({"source": bond.source, "target": bond.target, "winding": bond.winding,
                        "weight": [weight.real, weight.imag], "order": bond.order, "color": bond.color})
    data = {"schema": "general-lattice/bonds", "version": 1, "index_base": 0,
            "n_sites": lattice.Ns, "positions": np.asarray(lattice.positions).tolist(),
            "boundary": str(lattice.bc), "flux_radians": lattice.flux.as_dict() if lattice.flux is not None else {},
            "bonds": records}
    path = Path(path)
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return path
