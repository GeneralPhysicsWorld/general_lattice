"""Draw the figures of the README into this folder: python docs/images/gallery.py

Each figure is one case of the README. The spectra are compared with their closed forms before they are drawn.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot    as plt
import numpy                as np

from general_lattice        import (CellBondRule, GraphLattice, HoneycombLattice, SquareLattice, TriangularLattice,
                                    UnitCellLattice, hopping_matrix, plot_regions)

# ----------------------------------------------------------------------------------------------------------------------

HERE    = Path(__file__).parent
BLUE    = "#2f6db3"
ORANGE  = "#e07b39"
GREEN   = "#3a9a6b"
GRAY    = "#9aa3ad"

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def kagome(extent, bc="pbc", flux=None):
    """kagome(extent, bc, flux) -> the three-site cell with one up and one down triangle."""
    vectors = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    rules   = [CellBondRule(0, 1, (0, 0)), CellBondRule(0, 2, (0, 0)), CellBondRule(1, 2, (0, 0)),
               CellBondRule(1, 0, (1, 0)), CellBondRule(2, 0, (0, 1)), CellBondRule(1, 2, (1, -1))]
    return UnitCellLattice(vectors, extent, rules, basis=[[0, 0], vectors[0] / 2, vectors[1] / 2], bc=bc, flux=flux, name="kagome")


def draw_sites(ax, lattice, colors):
    """Draw the bonds and the sites of a planar lattice, the sites colored by sublattice."""
    xy = np.asarray(lattice.positions)[:, :2]
    for bond in lattice.iter_bonds():
        ax.plot(*xy[[bond.source, bond.target]].T, color=GRAY, lw=1.2, zorder=1)
    ax.scatter(*xy.T, c=[colors[sub] for sub in lattice.subs], s=34, zorder=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")


# ----------------------------------------------------------------------------------------------------------------------
# the cases
# ----------------------------------------------------------------------------------------------------------------------

def lattices():
    """Three built-in lattices and one custom cell, with open boundaries."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.7))
    cases     = {"Square": SquareLattice(dim=2, lx=5, ly=5, bc="obc"), "Triangular": TriangularLattice(dim=2, lx=5, ly=5, bc="obc"),
                 "Honeycomb": HoneycombLattice(dim=2, lx=4, ly=4, bc="obc"), "Kagome (custom cell)": kagome((4, 4), bc="obc")}
    for ax, (name, lattice) in zip(axes, cases.items()):
        draw_sites(ax, lattice, (BLUE, ORANGE, GREEN))
        ax.set_title(name)
    fig.savefig(HERE / "lattices.png")


def bands():
    """Bands of the honeycomb and the kagome lattice through Gamma, K and M, hopping -1. One cell with a boundary twist is H(k)."""
    fig, axes   = plt.subplots(1, 2, figsize=(8.4, 3.1), sharey=True)
    path        = [(r"$\Gamma$", [0, 0, 0]), ("$K$", [2 / 3, 1 / 3, 0]), ("$M$", [1 / 2, 0, 0]), (r"$\Gamma$", [0, 0, 0])]  # in units of the reciprocal vectors
    cells       = {"Honeycomb": lambda flux=None: HoneycombLattice(dim=2, lx=1, ly=1, flux=flux), "Kagome": lambda flux=None: kagome((1, 1), flux=flux)}
    for ax, (name, cell) in zip(axes, cells.items()):
        _, distance, ticks, fractions = cell().bz_path(path, points_per_seg=100)
        ticks       = [(min(index, len(distance) - 1), label) for index, label in ticks]  # the last label lies one step behind the path
        phases      = 2 * np.pi * np.asarray(fractions)
        energies    = np.array([np.linalg.eigvalsh(hopping_matrix(cell({"x": px, "y": py}), strength=-1.0)) for px, py, _ in phases])
        corner      = energies[ticks[1][0]]
        for band in energies.T:
            ax.plot(distance, band, color=BLUE, lw=1.8)
        if name == "Honeycomb":
            exact   = np.abs(1 + np.exp(1j * phases[:, 0]) + np.exp(1j * phases[:, 1]))
            assert np.allclose(corner, 0, atol=1e-9) and np.allclose(energies, np.stack([-exact, exact], axis=1), atol=1e-9)
        else:
            assert np.allclose(corner, [-1, -1, 2]) and np.allclose(energies[:, 2], 2.0) and np.isclose(energies.min(), -4)
            ax.plot(distance, energies[:, 2], color=ORANGE, lw=1.8)
            ax.text(distance[-1], 2.15, "flat band", color=ORANGE, ha="right")
        for index, _ in ticks:
            ax.axvline(distance[index], color=GRAY, lw=0.7, zorder=0)
        ax.set_xticks([distance[index] for index, _ in ticks], [label for _, label in ticks])
        ax.set_xlim(distance[0], distance[-1])
        ax.set_title(name)
    axes[0].set_ylabel("$E/t$")
    fig.savefig(HERE / "bands.png")


def twist():
    """Levels of a ring of eight sites against the boundary phase."""
    phases  = np.linspace(0, 2 * np.pi, 121)
    levels  = np.array([np.linalg.eigvalsh(hopping_matrix(SquareLattice(dim=1, lx=8, flux={"x": phase}), strength=-1.0)) for phase in phases])
    exact   = np.sort(-2 * np.cos((2 * np.pi * np.arange(8)[None] + phases[:, None]) / 8), axis=1)
    assert np.allclose(levels, exact)
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.plot(phases / np.pi, levels, color=BLUE, lw=1.6)
    ax.set(xlabel=r"boundary phase $\phi/\pi$", ylabel="$E/t$", xlim=(0, 2), title="Ring of 8 sites")
    fig.savefig(HERE / "twist.png")


def regions():
    """A half cut, a disk and the Kitaev-Preskill sectors of one sample."""
    sample      = TriangularLattice(dim=2, lx=11, ly=11, bc="obc")
    center      = np.asarray(sample.positions).mean(axis=0)
    cases       = {"Half cut": {"A": sample.regions.region_half("x")}, "Disk": {"A": sample.regions.region_disk(center, 3.2)}}
    sectors     = sample.regions.region_kitaev_preskill(origin=center, radius=4.2)
    cases["Kitaev-Preskill"] = {name: sectors[name] for name in "ABC"}
    fig, axes   = plt.subplots(1, 3, figsize=(10.5, 2.6))
    for ax, (name, parts) in zip(axes, cases.items()):
        plot_regions(sample, parts, ax=ax, show_labels=False, show_legend=False, marker_size=26, edge_width=0.0, region_alpha=1.0,
                     region_colors={"A": BLUE, "B": ORANGE, "C": GREEN}, system_alpha=0.7, tight_layout=False)
        ax.set_title(name)
    fig.savefig(HERE / "regions.png")


def graph():
    """A weighted graph without a crystal geometry, and its spectrum."""
    rng         = np.random.default_rng(4)
    xy          = rng.random((26, 2))
    span        = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    edges       = [(i, j, float(np.exp(-4 * span[i, j]))) for i in range(len(xy)) for j in range(i) if span[i, j] < 0.3]
    network     = GraphLattice.from_edges(len(xy), edges)
    H           = hopping_matrix(network, strength=-1.0)
    assert np.allclose(H, H.conj().T) and np.count_nonzero(np.triu(H)) == len(edges)
    energies    = np.linalg.eigvalsh(H)
    fig, axes   = plt.subplots(1, 2, figsize=(7.2, 2.8), width_ratios=(1, 1.1))
    for i, j, weight in edges:
        axes[0].plot(*xy[[i, j]].T, color=GRAY, lw=4 * weight, zorder=1)
    axes[0].scatter(*xy.T, color=BLUE, s=34, zorder=2)
    axes[0].set_title("Weighted graph")
    axes[0].axis("off")
    axes[1].plot(energies, "o", color=BLUE, ms=4)
    axes[1].set(xlabel="level", ylabel="$E$", title="Spectrum")
    fig.savefig(HERE / "graph.png")


if __name__ == "__main__":
    for case in (lattices, bands, twist, regions, graph):
        case()
        print(f"{case.__name__}.png")
