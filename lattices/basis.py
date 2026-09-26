"""Explicit basis rotations for site, orbital, or many-body coordinates.

Columns of U contain new basis vectors in the old basis. Geometry and solver
Hilbert-space ordering remain the caller's responsibility.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from bisect import bisect_left
from numbers import Integral
from scipy.linalg import schur


def _orthonormal_basis(basis, check):
    basis = basis if sp.issparse(basis) else np.asarray(basis)
    if basis.ndim != 2 or not 0 < basis.shape[1] <= basis.shape[0]:
        raise ValueError("basis must have shape (old_dimension, new_dimension), with 0 < new <= old.")
    if check:
        gram = basis.conj().T @ basis
        epsilon = np.finfo(gram.dtype).eps if np.issubdtype(gram.dtype, np.inexact) else np.finfo(float).eps
        rtol, atol = max(1e-10, 10 * epsilon), max(1e-12, 10 * epsilon)
        if sp.issparse(gram):
            difference = (gram - sp.eye(basis.shape[1], format="csr")).tocoo()
            valid = np.all(np.abs(difference.data) <= atol + rtol * (difference.row == difference.col))
        else:
            valid = np.allclose(gram, np.eye(basis.shape[1]), rtol=rtol, atol=atol)
        if not valid:
            raise ValueError("basis columns must be orthonormal.")
    return basis


def rotate_operator(operator, basis, *, check: bool = True):
    """rotate_operator(operator, basis, *, check=True) -> U† operator U.

    U is ``basis``, with orthonormal columns in the original coordinates.
    Square U gives a basis change; rectangular U gives a subspace projection.
    Sparse inputs stay sparse when both inputs are sparse. Set ``check=False``
    only when orthonormality has already been verified. The check respects the
    floating-point precision of the basis.
    """
    basis = _orthonormal_basis(basis, check)
    operator = operator if sp.issparse(operator) else np.asarray(operator)
    if operator.shape != (basis.shape[0], basis.shape[0]):
        raise ValueError("operator shape must match the old basis dimension.")
    return basis.conj().T @ (operator @ basis)


def rotate_states(states, basis, *, inverse: bool = False, check: bool = True):
    """rotate_states(states, basis, *, inverse=False, check=True) -> coordinates.

    States are a vector or a matrix whose columns are states. Return U† states
    by default, or U states with ``inverse=True``. For rectangular U the inverse
    embeds a subspace state; it cannot recover components discarded by U†.
    """
    basis = _orthonormal_basis(basis, check)
    states = states if sp.issparse(states) else np.asarray(states)
    dimension = basis.shape[1] if inverse else basis.shape[0]
    if states.ndim not in (1, 2) or states.shape[0] != dimension:
        raise ValueError("states must have the input basis dimension on their first axis.")
    return (basis if inverse else basis.conj().T) @ states


def _occupation_tuples(occupations, dimension):
    states = []
    for occupied in occupations:
        row = tuple(occupied)
        if any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < dimension for i in row):
            raise ValueError("Occupied orbital indices must be integers in range.")
        row = tuple(int(i) for i in row)
        if row != tuple(sorted(set(row))):
            raise ValueError("Occupied orbitals must be distinct and in increasing order.")
        states.append(row)
    if not states or len(set(states)) != len(states) or len({len(row) for row in states}) != 1:
        raise ValueError("Occupation states must be nonempty, unique, and have fixed particle number.")
    return tuple(states)


def fermion_basis_rotation(basis, occupations, *, new_occupations=None, sparse=False, check=True):
    """fermion_basis_rotation(U, occupations, ...) -> induced fixed-number rotation.

    U columns are new orbitals in the old coordinates. Occupation tuples contain
    strictly increasing occupied orbital indices; their list order sets matrix
    row order. New tuples set column order and default to the same list. With
    |I> = c†[i1] ... c†[in] |0>, the embedding is R[I,J] = det U[I,J].
    Complete sectors and unitary U give a unitary R. Selected states yield a
    projection. Generic rotations require quadratic sector storage and one
    determinant per entry. Permutations with phases use a direct sparse path.
    The vacuum sector is [( )]. Spinful orbitals require explicit orbital ids.
    """
    basis = _orthonormal_basis(basis, check)
    old = _occupation_tuples(occupations, basis.shape[0])
    new = old if new_occupations is None else _occupation_tuples(new_occupations, basis.shape[1])
    if new_occupations is None:
        new = _occupation_tuples(new, basis.shape[1])
    if len(old[0]) != len(new[0]):
        raise ValueError("Old and new occupations must have the same particle number.")
    columns = sp.csc_matrix(basis, copy=True)
    columns.eliminate_zeros()
    # A monomial isometry maps each orbital to one distinct old orbital.
    if np.all(np.diff(columns.indptr) == 1) and len(set(columns.indices)) == basis.shape[1]:
        lookup = {state: i for i, state in enumerate(old)}
        rows, cols, values = [], [], []
        for column, occupied in enumerate(new):
            mapped = [int(columns.indices[i]) for i in occupied]
            row = lookup.get(tuple(sorted(mapped)))
            if row is None:
                continue
            inversions = sum(mapped[i] > mapped[j] for i in range(len(mapped)) for j in range(i + 1, len(mapped)))
            amplitude = (-1) ** inversions * np.prod([columns.data[i] for i in occupied])
            rows.append(row); cols.append(column); values.append(amplitude)
        result = sp.csr_matrix((np.asarray(values, dtype=np.result_type(basis.dtype, np.float32)), (rows, cols)), shape=(len(old), len(new)))
        return result if sparse else result.toarray()
    dense = basis.toarray() if sp.issparse(basis) else basis
    result = np.empty((len(old), len(new)), dtype=np.result_type(dense.dtype, np.float32))
    for i, occupied_old in enumerate(old):
        for j, occupied_new in enumerate(new):
            result[i, j] = np.linalg.det(dense[np.ix_(occupied_old, occupied_new)])
    return sp.csr_matrix(result) if sparse else result


def fermion_generator(operator, occupations, *, sparse=True):
    """fermion_generator(h, occupations, *, sparse=True) -> sum_ij h[i,j] c†_i c_j.

    Occupation tuples are increasing orbital ids in the caller's state order.
    Return the fixed-number representation, projected if states are incomplete.
    This is the additive lift dGamma(h), whereas fermion_basis_rotation(U) is
    the multiplicative lift Gamma(U). For Hermitian h, exp(-i t dGamma(h))
    equals Gamma(exp(-i t h)) on a complete sector. Sparse h stays sparse during
    assembly. No particle-number sector is enumerated implicitly.
    """
    operator = sp.csc_matrix(operator)
    if operator.shape[0] != operator.shape[1] or not np.isfinite(operator.data).all():
        raise ValueError("operator must be a finite square matrix.")
    states = _occupation_tuples(occupations, operator.shape[0])
    lookup = {state: i for i, state in enumerate(states)}
    rows, cols, values = [], [], []
    for column, occupied in enumerate(states):
        for removed_position, orbital in enumerate(occupied):
            remaining = occupied[:removed_position] + occupied[removed_position + 1:]
            start, end = operator.indptr[orbital:orbital + 2]
            for position in range(start, end):
                target = int(operator.indices[position])
                inserted_position = bisect_left(remaining, target)
                if inserted_position < len(remaining) and remaining[inserted_position] == target:
                    continue
                state = remaining[:inserted_position] + (target,) + remaining[inserted_position:]
                row = lookup.get(state)
                if row is not None:
                    sign = (-1) ** (removed_position + inserted_position)
                    rows.append(row); cols.append(column); values.append(sign * operator.data[position])
    result = sp.csr_matrix((np.asarray(values, dtype=operator.dtype), (rows, cols)), shape=(len(states), len(states)))
    return result if sparse else result.toarray()


def symmetry_sector(generator, eigenvalue, *, atol=1e-10):
    """symmetry_sector(generator, eigenvalue, *, atol=1e-10) -> orthonormal columns.

    Select an eigenspace of a finite unitary symmetry operator using complex
    Schur vectors. Empty sectors return zero columns. Coordinates follow the
    input operator's basis. The Hamiltonian must commute with the symmetry to
    decouple this sector. This explicit dense decomposition is intended for
    small sectors; use a solver's symmetry basis for large Hilbert spaces.
    """
    generator = _orthonormal_basis(generator, True)
    if generator.shape[0] != generator.shape[1]:
        raise ValueError("Symmetry generator must be square and unitary.")
    if not np.isfinite(atol) or atol <= 0 or not np.isfinite(eigenvalue) or not np.isclose(abs(eigenvalue), 1, atol=atol, rtol=0):
        raise ValueError("Require a positive finite tolerance and a unit-modulus eigenvalue.")
    dense = generator.toarray() if sp.issparse(generator) else generator
    triangular, vectors = schur(dense, output="complex")
    selected = np.abs(np.diag(triangular) - eigenvalue) <= atol
    return vectors[:, selected]
