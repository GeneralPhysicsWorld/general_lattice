"""Regions of a lattice.

region      containers for the site sets A, B, C and their unions
predefined  registry of fixed regions for common lattice sizes
torus       TorusGraph: components, winding cycles and the kind of a region on a torus
cuts        cylinder cuts and custom cuts of a torus
partitions  Kitaev-Preskill and Levin-Wen partitions with a checked topology
"""

from __future__ import annotations

import importlib

from .region import (
    Region,
    KitaevPreskillRegion,
    LevinWenRegion,
    HalfRegions,
    DiskRegion,
    PlaquetteRegion,
    CustomRegion,
    RegionFraction,
)
from .torus import TorusGraph, WindingCycles, intersection_number
from .cuts import TorusCut, custom_cut, cylinder_cut
from .partitions import (
    candidate_centers,
    kitaev_preskill_candidates,
    kitaev_preskill_partition,
    levin_wen_candidates,
    levin_wen_partition,
)


# Short aliases for frequently-used region classes.
KPRegion = KitaevPreskillRegion
LWRegion = LevinWenRegion


def _predefined_module():
    return importlib.import_module(f"{__name__}.predefined")


def register_region(*args, **kwargs):
    return _predefined_module().register_region(*args, **kwargs)


def initialize_predefined_regions(*args, **kwargs):
    return _predefined_module().initialize_predefined_regions(*args, **kwargs)


def get_predefined_region(*args, **kwargs):
    return _predefined_module().get_predefined_region(*args, **kwargs)


def list_predefined_regions(*args, **kwargs):
    return _predefined_module().list_predefined_regions(*args, **kwargs)


def __getattr__(name: str):
    if name in {"PREDEFINED_REGIONS", "PREDEFINED_META"}:
        return getattr(_predefined_module(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + ["PREDEFINED_REGIONS", "PREDEFINED_META"])


__all__ = [
    "Region",
    "KitaevPreskillRegion",
    "LevinWenRegion",
    "HalfRegions",
    "DiskRegion",
    "PlaquetteRegion",
    "CustomRegion",
    "RegionFraction",
    "KPRegion",
    "LWRegion",
    "TorusGraph",
    "WindingCycles",
    "intersection_number",
    "TorusCut",
    "custom_cut",
    "cylinder_cut",
    "candidate_centers",
    "kitaev_preskill_candidates",
    "kitaev_preskill_partition",
    "levin_wen_candidates",
    "levin_wen_partition",
    "register_region",
    "initialize_predefined_regions",
    "get_predefined_region",
    "list_predefined_regions",
    "PREDEFINED_REGIONS",
    "PREDEFINED_META",
]
