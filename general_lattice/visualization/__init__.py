"""
Utilities for presenting lattice data in human-friendly forms.

This subpackage groups together text formatters and plotting helpers
intended to work with :class:`~general_lattice.lattice.Lattice`
instances.  The helpers are designed to be lightweight wrappers that:

* avoid mutating the lattice objects,
* operate on NumPy arrays derived from lattice state,
* return plain Python data structures (strings, matplotlib figures)
  so that callers can further customise behaviour.
"""

from .formatting import (
    format_lattice_summary,
    format_vector_table,
    format_real_space_vectors,
    format_reciprocal_space_vectors,
    format_brillouin_zone_overview,
)

__all__ = [
    "format_lattice_summary",
    "format_vector_table",
    "format_real_space_vectors",
    "format_reciprocal_space_vectors",
    "format_brillouin_zone_overview",
    "LatticePlotter",
    "plot_real_space",
    "plot_reciprocal_space",
    "plot_brillouin_zone",
    "plot_lattice_structure",
    "plot_high_symmetry_points",
    "plot_regions",
]

def __getattr__(name):
    if name in __all__ and not name.startswith("format_"):
        from importlib import import_module
        try:
            module = import_module(".plotting", package=__name__)
        except ModuleNotFoundError as exc:
            if exc.name == "matplotlib":
                raise ImportError("Install general-lattice[plot] to use plotting utilities.") from exc
            raise
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
