# Installation

Python 3.10 or newer. NumPy and SciPy install as dependencies.

Every command names a tag. The tags are listed at [github.com/GeneralPhysicsWorld/general_lattice/tags](https://github.com/GeneralPhysicsWorld/general_lattice/tags), and [CHANGELOG.md](CHANGELOG.md) says what each one changed. A tag gives the same code on every computer, and a project changes the version only when it changes the tag.

| Need | Section |
| --- | --- |
| try it in an environment | [pip](#pip) |
| a project that uses it | [Project dependency](#project-dependency) |
| a conda environment | [conda](#conda) |
| replace a submodule | [From a submodule](#from-a-submodule) |
| change the library itself | [Development](#development) |

## pip

```bash
pip install "general-lattice @ git+https://github.com/GeneralPhysicsWorld/general_lattice.git@v0.1.0"
```

With plots:

```bash
pip install "general-lattice[plot] @ git+https://github.com/GeneralPhysicsWorld/general_lattice.git@v0.1.0"
```

| Extra | Installs | For |
| --- | --- | --- |
| `plot` | Matplotlib | structure, bond, region and reciprocal-space plots |
| `export` | h5py | export of the bonds to HDF5 |
| `netket` | NetKet | `to_netket_graph` |
| `quspin` | QuSpin | `quspin_basis` and the coupling lists in a Hamiltonian |
| `test` | pytest | the test suite |

NetKet and QuSpin support fewer Python versions than this package. Choose the Python version of the environment by them.

## Project dependency

In `pyproject.toml`:

```toml
[project]
dependencies = [
    "general-lattice @ git+https://github.com/GeneralPhysicsWorld/general_lattice.git@v0.1.0",
]
```

The quoted line also works in `requirements.txt`, without the quotes.

## conda

The package is not on a conda channel. Conda installs its dependencies, and pip adds the package, from `environment.yml`:

```yaml
name: my-project
channels: [conda-forge]
dependencies:
  - python=3.12
  - numpy
  - scipy
  - matplotlib
  - pip
  - pip:
      - "general-lattice @ git+https://github.com/GeneralPhysicsWorld/general_lattice.git@v0.1.0"
```

```bash
conda env create -f environment.yml
```

## Check

```bash
python -c "from general_lattice import HoneycombLattice; print(HoneycombLattice(dim=2, lx=3, ly=3).Ns)"
```

It prints 18.

## Update

Change the tag in the dependency line and install again.

## From a submodule

Run these commands in the root of the project. Adjust the folder when the submodule lies elsewhere. The first one prints local changes, which the others would delete.

```bash
git -C external/general_lattice status --short
git submodule deinit -f external/general_lattice
git rm -f external/general_lattice
rm -rf .git/modules/external/general_lattice
```

Then add the [project dependency](#project-dependency), and remove every `sys.path` line that led to the submodule. The import `general_lattice` stays the same.

## Development

```bash
git clone https://github.com/GeneralPhysicsWorld/general_lattice.git
cd general_lattice
pip install -e ".[test,plot,export]"
pytest
python docs/images/gallery.py
```

To try a local copy in another project, run `pip install -e ../general_lattice` in the environment of that project.
