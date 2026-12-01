# Symmetry generators and many-body projectors

Let $T_\mu$ translate a single-particle state by one cell along axis $\mu$, whose extent is $L_\mu$ and boundary phase is $\phi_\mu$. In the boundary gauge it maps a basis state to its translated site and multiplies a positive wrap by $e^{-i\phi_\mu}$. Thus

$$
T_\mu^{L_\mu}=e^{-i\phi_\mu}I\;.
$$

`translation_generator()` returns this matrix as CSR, while `translation_permutation()` returns only the site map from original to translated id. Both keep basis-site labels unchanged. The generator is unitary, but a disordered operator need not commute with it, and a generic graph has no canonical translation.

```python
from general_lattice import SquareLattice, translation_generator

ring    = SquareLattice(lx=4, bc="pbc")
T       = translation_generator(ring, "x")
```

QuSpin supplies the optional many-body adapter. It builds spin, spinless-fermion, or boson bases together with their symmetry representations, and passes extra basis options or user symmetry blocks through. Its translation label $q_\mu$ selects the eigenvalue $e^{-2\pi i q_\mu/L_\mu}$ for integer $0\le q_\mu<L_\mu$. Such a map helps only if the Hamiltonian respects it. Nontrivial flux in a boundary-localized gauge needs phased translations, so the adapter rejects a pure permutation for the translation sector in that case.

QuSpin's `get_proj(dtype, pcon=True)` embeds the reduced basis into the symmetry-free particle-number or magnetization sector, and `pcon=False` embeds into the full local-product basis instead. Rows follow QuSpin's ordering, so build the full operator in the matching full QuSpin basis. The columns go straight into `rotate_operator()` and `rotate_states()`. Fermionic exchange signs and occupation rules stay with QuSpin, and this library does not build a second representation. See the official [spin basis](https://quspin.github.io/QuSpin/generated/quspin.basis.spin_basis_general.html) and [spinless fermion basis](https://quspin.github.io/QuSpin/generated/quspin.basis.spinless_fermion_basis_general.html) contracts.

```python
import numpy            as np
from general_lattice    import SquareLattice, quspin_basis

ring    = SquareLattice(lx=4, bc="pbc")
sector  = quspin_basis(ring, kind="spin", Nup=2, translations={"x": 1})
P       = sector.get_proj(np.complex128, pcon=True)
```
