"""Infinite-array design of wideband, wide-scan printed phased-array radiators."""

from importlib.metadata import version

from radiantarray.adl import ArtificialDielectric, build_stack
from radiantarray.coupling import Coupling, mutual_coupling
from radiantarray.families import common_mode_frequency, connected_slot, printed_dipole, tcda
from radiantarray.geometry import Load, Port, Rect, Sheet, UnitCell, smallest_feature
from radiantarray.lattice import Lattice
from radiantarray.optimize import Optimum, Verification, optimize, verify
from radiantarray.pattern import ElementPattern, element_pattern
from radiantarray.results import ScanResult, sweep
from radiantarray.scan import ScanVolume
from radiantarray.solver import Mesh, Solver
from radiantarray.stack import Layer, PatchSheet, Stack
from radiantarray.surfacewaves import blind_angles, surface_wave_modes

__version__ = version("radiantarray")

__all__ = [
    "ArtificialDielectric",
    "Coupling",
    "ElementPattern",
    "Lattice",
    "Layer",
    "Load",
    "Mesh",
    "Optimum",
    "PatchSheet",
    "Port",
    "Rect",
    "ScanResult",
    "ScanVolume",
    "Sheet",
    "Solver",
    "Stack",
    "UnitCell",
    "Verification",
    "blind_angles",
    "build_stack",
    "common_mode_frequency",
    "connected_slot",
    "element_pattern",
    "mutual_coupling",
    "optimize",
    "printed_dipole",
    "smallest_feature",
    "surface_wave_modes",
    "sweep",
    "tcda",
    "verify",
]
