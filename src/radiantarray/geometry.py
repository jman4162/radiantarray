"""Printed elements: rectangles of metal, or of slot in a metal plane, with their ports."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from radiantarray.lattice import Lattice
from radiantarray.stack import Stack
from radiantarray.surfacewaves import SurfaceWave, surface_wave_modes

_TOUCH = 1e-9
"""Relative tolerance, in lattice spacings, for calling two edges coincident."""


@dataclass(frozen=True)
class Rect:
    """An axis-aligned rectangle with corners ``(x0, y0)`` and ``(x1, y1)`` in metres."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.x0, self.y0, self.x1, self.y1)):
            raise ValueError("rectangle corners must be finite")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(f"rectangle has no area: {self}")

    @classmethod
    def centred(cls, x: float, y: float, width: float, height: float) -> Rect:
        """A rectangle of ``width`` along x and ``height`` along y centred on ``(x, y)``."""
        return cls(x - width / 2, y - height / 2, x + width / 2, y + height / 2)


@dataclass(frozen=True)
class Port:
    """An ideal feed across a gap of real width.

    On a metal strip ``axis`` is the direction of the current and the source voltage is spread
    evenly over ``gap_width`` along it. On a slot ``axis`` is the direction the slot runs, and
    the source current is spread evenly over ``gap_width`` of its length. A positive voltage
    then points the field across the slot along +x or +y.

    The gap has to be stated because the reactance depends on it. A gap set by the mesh would
    give an impedance that never converges.
    """

    name: str
    x: float
    y: float
    axis: str
    gap_width: float

    def __post_init__(self) -> None:
        _check_gap(self.axis, self.gap_width)


@dataclass(frozen=True)
class Load:
    """A lumped series R, L and C across a gap, placed like a :class:`Port`."""

    x: float
    y: float
    axis: str
    gap_width: float
    resistance: float = 0.0
    inductance: float = 0.0
    capacitance: float = math.inf

    def __post_init__(self) -> None:
        _check_gap(self.axis, self.gap_width)
        finite = 0 <= self.resistance < math.inf and 0 <= self.inductance < math.inf
        if not (finite and self.capacitance > 0):
            raise ValueError("a load needs finite R >= 0, finite L >= 0 and C > 0")

    def impedance(self, frequency: float) -> complex:
        """Series impedance in ohms."""
        w = 2 * math.pi * frequency
        return complex(self.resistance, w * self.inductance - 1 / (w * self.capacitance))


@dataclass(frozen=True)
class Sheet:
    """Conductors at one interface of the stack.

    ``kind`` is ``"metal"`` for strips and patches, or ``"slot"`` when the whole interface is
    a perfect conductor and the rectangles are the openings. Rectangles may overlap each other
    and may extend outside the nominal cell, but not into their own periodic images. Edges
    that meet an image are connected to it.
    """

    interface: int
    rects: Sequence[Rect]
    ports: Sequence[Port] = ()
    loads: Sequence[Load] = ()
    kind: str = "metal"

    def __post_init__(self) -> None:
        for name in ("rects", "ports", "loads"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.kind not in ("metal", "slot"):
            raise ValueError(f"kind must be 'metal' or 'slot', got {self.kind!r}")
        if not self.rects:
            raise ValueError("a sheet needs at least one rectangle")


@dataclass(frozen=True)
class UnitCell:
    """One period of an infinite array."""

    lattice: Lattice
    stack: Stack
    sheets: Sequence[Sheet]

    def __post_init__(self) -> None:
        object.__setattr__(self, "sheets", tuple(self.sheets))
        if not self.sheets:
            raise ValueError("a unit cell needs at least one sheet")
        if len(self.sheets) > 1 and any(s.kind == "slot" for s in self.sheets):
            raise ValueError("a slot plane cannot be combined with other sheets yet")
        interfaces = [s.interface for s in self.sheets]
        if len(set(interfaces)) != len(interfaces):
            raise ValueError("two sheets share an interface; merge them into one")
        for sheet in self.sheets:
            lowest = 1 if self.stack.ground else 0
            if not lowest <= sheet.interface <= len(self.stack.layers):
                raise ValueError(f"no free interface {sheet.interface} in this stack")
            if sheet.interface in self.stack.sheets:
                raise ValueError(
                    "the element and a sheet of artificial-dielectric patches share an "
                    "interface; put a layer between them"
                )
            _check_images(sheet, self.lattice)
        names = [p.name for p in self.ports]
        if len(set(names)) != len(names):
            raise ValueError("port names must be unique")

    @property
    def ports(self) -> tuple[Port, ...]:
        """Every port, in sheet order. This is the order of rows and columns in S and Z."""
        return tuple(p for sheet in self.sheets for p in sheet.ports)

    @property
    def polarization(self) -> tuple[float, ...]:
        """Azimuth of each port's co-polar electric field in radians: 0 or pi/2."""
        return tuple(
            math.pi / 2 if (port.axis == "y") == (sheet.kind == "metal") else 0.0
            for sheet in self.sheets
            for port in sheet.ports
        )

    def guided_waves(self, frequency: float) -> list[SurfaceWave]:
        """Waves that the stack guides along the array, ignoring how the element loads them.

        A slot plane separates the stack, so waves on both of its sides are returned.
        """
        i, stack = self.sheets[0].interface, self.stack
        if self.sheets[0].kind == "metal":
            return surface_wave_modes(stack, frequency)
        above = (
            surface_wave_modes(stack, frequency, base=i)
            if i
            else (surface_wave_modes(Stack(stack.layers, True, stack.sheets), frequency))
        )
        if stack.ground:
            return above + surface_wave_modes(stack, frequency, lid=i)
        under = {i - n: sheet.flipped() for n, sheet in stack.sheets.items() if n < i}
        return above + surface_wave_modes(Stack(stack.layers[:i][::-1], True, under), frequency)


def smallest_feature(cell: UnitCell) -> float:
    """Narrowest strip, slot or clearance of the cell in metres, patch sheets included.

    Compare it with what the board shop can etch. The gaps of ports and loads count where they
    are cut into metal. In a slot the gap is the width of the feed line and is left out.
    """
    sizes = [cell.lattice.dx, cell.lattice.dy]
    for sheet in cell.sheets:
        if sheet.kind == "metal":
            sizes += [port.gap_width for port in sheet.ports]
            sizes += [load.gap_width for load in sheet.loads]
        for a in sheet.rects:
            sizes += [a.x1 - a.x0, a.y1 - a.y0]
            for p, q in ((p, q) for p in range(-2, 3) for q in range(-2, 3)):
                sx, sy = cell.lattice.positions(np.array(float(p)), np.array(float(q)))
                for b in sheet.rects:
                    apart_x = max(a.x0, b.x0 + sx) - min(a.x1, b.x1 + sx)
                    apart_y = max(a.y0, b.y0 + sy) - min(a.y1, b.y1 + sy)
                    clear = math.hypot(max(apart_x, 0.0), max(apart_y, 0.0))
                    if clear > _TOUCH * cell.lattice.dx:
                        sizes.append(clear)
    for patches in cell.stack.sheets.values():
        sizes += [patches.gap, patches.period - patches.gap]
    return float(min(sizes))


def _check_gap(axis: str, gap_width: float) -> None:
    if axis not in ("x", "y"):
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    if not (math.isfinite(gap_width) and gap_width > 0):
        raise ValueError(f"the gap width must be positive, got {gap_width}")


def connections(sheet: Sheet, lattice: Lattice) -> tuple[bool, bool]:
    """Whether a sheet connects to its images along x and along y."""
    width = max(r.x1 for r in sheet.rects) - min(r.x0 for r in sheet.rects)
    height = max(r.y1 for r in sheet.rects) - min(r.y0 for r in sheet.rects)
    return (
        abs(width - lattice.dx) <= _TOUCH * lattice.dx,
        abs(height - lattice.dy) <= _TOUCH * lattice.dy and lattice.skew == 0,
    )


def _check_images(sheet: Sheet, lattice: Lattice) -> None:
    """Refuse shapes that run into, or connect to, a neighbour in a way the solver cannot mesh."""
    along_x, along_y = connections(sheet, lattice)
    tol = _TOUCH * max(lattice.dx, lattice.dy)
    reach = range(-2, 3)
    for p, q in ((p, q) for p in reach for q in reach if (p, q) != (0, 0)):
        sx, sy = lattice.positions(np.array(float(p)), np.array(float(q)))
        for a in sheet.rects:
            for b in sheet.rects:
                over_x = min(a.x1, b.x1 + sx) - max(a.x0, b.x0 + sx)
                over_y = min(a.y1, b.y1 + sy) - max(a.y0, b.y0 + sy)
                if over_x > tol and over_y > tol:
                    raise ValueError(
                        f"the element overlaps its neighbour {(p, q)} by "
                        f"{over_x * 1e3:.3g} by {over_y * 1e3:.3g} mm; shrink it or "
                        "enlarge the lattice"
                    )
                touches = min(over_x, over_y) >= -tol and max(over_x, over_y) > tol
                known = (along_x and (abs(p), q) == (1, 0)) or (along_y and (p, abs(q)) == (0, 1))
                if touches and not known:
                    raise ValueError(
                        f"the element touches its neighbour {(p, q)}, but connections are only "
                        "supported when the element spans exactly one period along x, or along "
                        "y on an unskewed lattice"
                    )
