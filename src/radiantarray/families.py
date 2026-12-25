"""Parametric unit cells for printed dipoles, tightly coupled dipoles and connected slots.

Every single-polarized cell radiates an electric field along x at broadside, so its E-plane is
``phi = 0``. Dual-polarized cells add the orthogonal element half a cell away in both
directions, the egg-crate arrangement, so that the two centres never coincide. Ports are named
``"x"`` and ``"y"`` after the field they radiate. All lengths are in metres.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from radiantarray.adl import Item, build_stack
from radiantarray.constants import C0
from radiantarray.geometry import Load, Port, Rect, Sheet, UnitCell
from radiantarray.lattice import Lattice
from radiantarray.stack import Layer


def _dual(pol: str) -> bool:
    if pol not in ("single", "dual"):
        raise ValueError(f"pol must be 'single' or 'dual', got {pol!r}")
    return pol == "dual"


def printed_dipole(
    dx: float,
    dy: float,
    length: float,
    width: float,
    feed_gap: float,
    substrate: Sequence[Item],
    superstrate: Sequence[Item] = (),
    pol: str = "single",
    skew: float = 0.0,
    ground: bool = True,
) -> UnitCell:
    """Centre-fed strip dipoles that do not reach their neighbours."""
    stack, i = build_stack(substrate, superstrate, ground)
    rects = [Rect.centred(0, 0, length, width)]
    ports = [Port("x", 0, 0, "x", feed_gap)]
    if _dual(pol):
        rects.append(Rect.centred(dx / 2, dy / 2, width, length))
        ports.append(Port("y", dx / 2, dy / 2, "y", feed_gap))
    return UnitCell(Lattice(dx, dy, skew), stack, [Sheet(i, rects, ports)])


def tcda(
    dx: float,
    dy: float,
    width: float,
    feed_gap: float,
    tip_gap: float,
    substrate: Sequence[Item],
    superstrate: Sequence[Item] = (),
    pol: str = "single",
    tip_capacitance: float | None = None,
    spacer: Layer | None = None,
) -> UnitCell:
    """Tightly coupled dipoles over a ground plane, coupled across ``tip_gap``.

    ``tip_capacitance`` in farads puts a lumped capacitor across the tip gap, standing in for
    overlapped or interdigitated tips. Without it only the plain gap couples the tips.

    A dual-polarized cell puts the y dipoles one interface higher, above ``spacer``, because
    all four tips meet at one point.
    """
    dual = _dual(pol)
    period = min(dx, dy) if dual else dx
    # A joined strip is shifted by the tip gap, so the gap must fit beside the feed twice.
    needed = feed_gap + (tip_gap if tip_capacitance is None else 2 * tip_gap)
    if not (tip_gap > 0 and needed < period):
        raise ValueError("the tip gap must be positive and leave room for the feed")
    if dual and spacer is None:
        raise ValueError("a dual-polarized tcda needs a spacer layer between its two dipoles")
    if not dual and spacer is not None:
        raise ValueError("spacer only applies to a dual-polarized tcda")
    between = [spacer] if spacer is not None else []
    stack, i = build_stack(substrate, [*between, *superstrate])
    joined = tip_capacitance is not None
    capacitance = math.inf if tip_capacitance is None else tip_capacitance

    def arm(name: str, cx: float, cy: float, axis: str, period: float) -> Sheet:
        # A joined strip is shifted by one gap so that its load does not straddle the cell edge.
        length, shift = (period, tip_gap) if joined else (period - tip_gap, 0.0)
        half = period / 2
        if axis == "x":
            rect = Rect.centred(cx + shift, cy, length, width)
            tip = (cx + half, cy)
        else:
            rect = Rect.centred(cx, cy + shift, width, length)
            tip = (cx, cy + half)
        loads = [Load(*tip, axis, tip_gap, capacitance=capacitance)] if joined else []
        level = i if axis == "x" else i + 1
        return Sheet(level, [rect], [Port(name, cx, cy, axis, feed_gap)], loads)

    sheets = [arm("x", 0, 0, "x", dx)]
    if dual:
        sheets.append(arm("y", dx / 2, dy / 2, "y", dy))
    return UnitCell(Lattice(dx, dy), stack, sheets)


def connected_slot(
    dx: float,
    dy: float,
    width: float,
    feed_gap: float,
    substrate: Sequence[Item],
    superstrate: Sequence[Item] = (),
    pol: str = "single",
) -> UnitCell:
    """Slots that run unbroken through every cell, fed once per cell, over a ground plane.

    The ``"x"`` port drives the slot that runs along y. In a dual-polarized cell the slots
    cross midway between feeds.
    """
    if not 0 < width < min(dx, dy):
        raise ValueError("the slot must be narrower than the cell")
    stack, i = build_stack(substrate, superstrate)
    half = width / 2
    if not _dual(pol):
        rects = [Rect.centred(0, 0, width, dy)]
        ports = [Port("x", 0, 0, "y", feed_gap)]
        return UnitCell(Lattice(dx, dy), stack, [Sheet(i, rects, ports, kind="slot")])
    rects = [
        Rect(-half, -dy / 2 - half, half, dy / 2 - half),
        Rect(-half, -dy / 2 - half, dx - half, -dy / 2 + half),
    ]
    ports = [
        Port("x", 0, 0, "y", feed_gap),
        Port("y", dx / 2, -dy / 2, "x", feed_gap),
    ]
    return UnitCell(Lattice(dx, dy), stack, [Sheet(i, rects, ports, kind="slot")])


def common_mode_frequency(dx: float, dy: float, eps_r: float = 1.0, post: float = 0.0) -> float:
    """Estimate where an unbalanced feed resonates with its neighbours, in Hz.

    Dipoles fed by two vertical lines, one of them grounded, trap a vertical field between
    neighbouring feeds. This is equation 4 of Holland and Vouvakis, IEEE TAP 60(1), 2012, which
    came within 8 percent of their simulations. ``dx`` is the spacing along the dipoles,
    ``eps_r`` the permittivity between dipoles and ground, and ``post`` the distance from the
    centre of the cell to grounding posts on the arms, or 0 without posts.

    The solver has no vertical conductors and does not show this resonance. Keep the estimate
    above the band before choosing such a feed.
    """
    if min(dx, dy) <= 0 or eps_r < 1 or not 0 <= 2 * post < dx:
        raise ValueError("spacings must be positive, eps_r at least 1, and posts inside the cell")
    return C0 / (2 * math.sqrt(eps_r) * math.hypot(dx - 2 * post, dy))
