# Basis rotations

Let $U$ contain orthonormal new basis vectors as columns in the original coordinates. For an operator $H$ and state $\psi$, the new coordinates are

$$
H'=U^\dagger H U,\qquad \psi'=U^\dagger\psi\;.
$$

```python
import numpy            as np
from general_lattice    import SquareLattice, rotate_operator, rotate_states

ring                    = SquareLattice(lx=4)
hopping                 = ring.adjacency_matrix(save=False)
eigenvalues, U          = np.linalg.eigh(hopping)
diagonal                = rotate_operator(hopping, U)
site_state              = np.eye(ring.Ns, dtype=complex)[:, 0]
eigenstate_coordinates  = rotate_states(site_state, U)
recovered               = rotate_states(eigenstate_coordinates, U, inverse=True)
```

A square unitary $U$ rotates without loss, and `inverse=True` returns the original coordinates. A rectangular $U$ projects onto a subspace. The forward map keeps the components its columns span, and `inverse=True` embeds a subspace state without restoring the discarded part. A matrix of states holds one state per column. Orthonormality is checked to a tolerance set by the basis dtype, so pass `check=False` only after verifying it elsewhere. Sparse operator and basis inputs give sparse output.

These routines act on many-body coordinates as well, provided the Hilbert-space basis and operator come from the same solver with one state ordering. An orbital rotation is not the induced many-body transformation. The particle statistics, the sector, and the occupation convention decide that map, and this package does not infer it.

## Fermionic orbital rotations and additive generators

Let $U$ contain new orthonormal orbitals as columns in the old coordinates. Let $I=(i_1,\ldots,i_n)$ and $J=(j_1,\ldots,j_n)$ be increasing occupied-orbital tuples for $n$ fermions. The state convention is $|I\rangle=c^\dagger_{i_1}\cdots c^\dagger_{i_n}|0\rangle$. The induced embedding $R=\Gamma(U)$ is

$$
R_{I,J}=\det U[I,J]\;.
$$

The tuple lists fix the matrix order. `occupations` indexes the old rows and `new_occupations` the new columns. A complete fixed-number sector with unitary $U$ gives a unitary $R$, while selected tuples or a rectangular orbital basis give a projection. The vacuum is the empty tuple `[()]`, and its lift is the scalar identity. Spinful fermions use explicit spin-orbital ids under the same ordering.

For a single-particle matrix $h$, the additive lift is

$$
d\Gamma(h)=\sum_{i,j}h_{ij}c_i^\dagger c_j\;.
$$

`fermion_generator()` assembles it in the caller's occupation order, takes sparse input, and carries both the annihilation and the insertion signs. For Hermitian $h$ on a complete fixed-number sector,

$$
\Gamma(e^{-ith})=e^{-itd\Gamma(h)}\;.
$$

```python
from itertools              import combinations
import numpy                as np
from scipy.sparse.linalg    import expm_multiply
from general_lattice        import SquareLattice, fermion_basis_rotation, fermion_generator, rotate_operator, symmetry_sector, translation_generator

ring        = SquareLattice(lx=4, flux={"x": 0.5})
occupied    = list(combinations(range(4), 2))
h           = ring.hopping_matrix_with_flux(sparse=True)
H           = fermion_generator(h, occupied)
T_many      = fermion_basis_rotation(translation_generator(ring), occupied, sparse=True)
P           = symmetry_sector(T_many, np.exp(-1j * (2 * 0.5) / 4))
H_sector    = rotate_operator(H, P)
psi         = np.eye(len(occupied), dtype=complex)[:, 0]
psi_at_t    = expm_multiply(-0.2j * H, psi)
```

A generic orbital lift costs one determinant per pair of occupation states, so its storage is quadratic in the sector. A phased permutation takes a direct sparse path with at most one entry per new state. `expm_multiply()` evolves a state without forming the dense exponential. Bosonic lifts and an implicit transformation of interacting coefficients are not provided, so apply `rotate_operator()` to an explicit interacting matrix instead.

For single-particle boundary-gauge translation $T$ with axis extent $L$ and flux $\phi$, its fixed-$n$ lift satisfies

$$
\Gamma(T)^L=e^{-in\phi}I\;.
$$

`fermion_basis_rotation(T, occupied, sparse=True)` supplies this phased many-body generator, exchange signs included. Candidate eigenvalues are $e^{-i(2\pi q+n\phi)/L}$ for integer $0\le q<L$, and some sectors are empty. `symmetry_sector()` projects onto a selected eigenvalue with a dense complex Schur decomposition, which limits it to small Hilbert spaces. A sector decouples only if the Hamiltonian commutes with the generator. For large symmetry-reduced problems, use the basis machinery of the solver.
