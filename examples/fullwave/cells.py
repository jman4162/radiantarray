"""Turn a radiantarray unit cell into an openEMS model between mirror walls.

openEMS has no periodic boundary with a phase step. A row of N mirror-symmetric cells between
walls does the same job at the phase steps ``m pi / N`` per cell: the walls reflect the row into an
endless array, and one driven port contains all N phase steps at once. Electric fields along x
need conducting walls at the ends of x and magnetic walls at the ends of y, and the reverse.

Every source is the one radiantarray assumes. On a strip that is a uniform voltage across the gap,
on a slot a uniform current along the feed. Lengths in the models are in millimetres.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from functools import partial

import numpy as np

import radiantarray as ra
from radiantarray.constants import C0, ETA0

MM = 1e-3
EPS0 = 1 / (ETA0 * C0)


@dataclass
class Resolution:
    """Cell sizes in millimetres. ``scale`` below 1 refines everything."""

    edge: float = 0.15
    """Next to the edges of strips and slots."""
    largest: float = 0.6
    vertical: float = 0.12
    """Above and below a metal sheet."""
    layer_cells: int = 3
    """Fewest cells across a layer."""
    gap_cells: int = 2
    """Cells from the middle of a patch gap to its edge."""
    growth: float = 1.35
    air: float = 16.0
    """Between the top of the stack and the absorber."""
    absorber: int = 12
    waves: float = 20.0
    """Cells per wavelength at the highest frequency."""


@dataclass
class Port:
    """What the probes of one gap in one cell measure, and how to weight them."""

    name: str
    cell: tuple[int, int]
    centre: tuple[float, float]
    probes: list[tuple[str, float]] = field(default_factory=list)


def grade(a, b, first, last, largest, growth):
    """Lines strictly between ``a`` and ``b``, with cells that grow away from both ends."""
    left, right = [first], [last]
    if b - a <= 1.2 * max(first, last):
        return []
    while sum(left) + sum(right) < b - a:
        side = left if left[-1] <= right[-1] else right
        side.append(min(side[-1] * growth, largest))
    sizes = np.array(left + right[::-1])
    return list(a + np.cumsum(sizes * (b - a) / sizes.sum())[:-1])


def fold(x, d):
    """Distance from the nearest cell centre: the same for all mirror images."""
    return abs((x + d / 2) % d - d / 2)


class Axis:
    """Mesh lines of one axis over half a cell, then mirrored over the whole model."""

    def __init__(self, pitch, on_line, res):
        self.d, self.on_line, self.res = pitch, on_line, res
        self.fixed: set[float] = set()
        self.whole_cells: set[tuple[float, float]] = set()

    def exact(self, x):
        """Put a line at ``x``."""
        self.fixed.add(round(fold(x, self.d), 9))

    def edge(self, x, inside, h):
        """Lines one third inside and two thirds outside an edge of thin metal.

        The field at the edge is singular, and this is where the grid sees the edge.
        """
        x0, x1 = fold(x, self.d), fold(x + 1e-6 * inside, self.d)
        s = math.copysign(1, x1 - x0)
        near = [v for v in self.fixed if abs(v - x0) < 0.9 * h]
        if not near:
            self.fixed |= {round(x0 + s * h / 3, 9), round(x0 - s * 2 * h / 3, 9)}

    def patch_gaps(self, centres, halves, cells):
        """Lines around the gaps of all patch sheets, which share their centres.

        Every gap edge gets a cell of its own, one third under the metal. A line inside that cell
        would move the edge that the grid sees, so ``half`` leaves these cells whole.
        """
        halves = sorted(halves)
        for c in {round(fold(c, self.d), 9) for c in centres}:
            wall = min(c, self.d / 2 - c) < 1e-9
            shift = 0.5 if wall and not self.on_line else 0.0
            h = halves[0] / (cells + shift - 1 / 3)
            lines = [(k + shift) * h for k in range(cells + 1)]
            cells_at_edges = [(lines[-2], lines[-1])]
            for a in halves[1:]:
                room = a - lines[-1]
                if room > 0.02 * a:
                    size = min(1.5 * room, 2 * h)
                    if room - 2 * size / 3 > 0.5 * h:
                        lines.append(a - 2 * size / 3)
                    cells_at_edges.append((lines[-1], a + size / 3))
                    lines.append(a + size / 3)
            for u, v in cells_at_edges:
                for ends in ((c - v, c - u), (c + u, c + v)):
                    self.whole_cells.add(tuple(sorted(round(abs(e), 9) for e in ends)))
            for v in lines:
                for x in (c - v, c + v):
                    if -1e-9 <= x <= self.d / 2 + 1e-9:
                        self.fixed.add(round(abs(x), 9))

    def half(self):
        """Lines from the centre plane to the edge plane of a cell."""
        d2, res = self.d / 2, self.res
        fixed = sorted(self.fixed)
        if self.on_line:
            fixed = sorted({0.0, round(d2, 9), *fixed})
        else:
            for plane, side in ((0.0, 1), (d2, -1)):  # planes halfway between two lines
                near = fixed and min(abs(v - plane) for v in fixed) < res.edge
                if not near:
                    fixed = sorted([*fixed, plane + side * res.edge / 2])
        gaps = np.diff(fixed)
        lines = [fixed[0]]
        for i, (a, b) in enumerate(itertools.pairwise(fixed)):
            before = gaps[i - 1] if i else gaps[i]
            after = gaps[i + 1] if i + 1 < len(gaps) else gaps[i]
            if (a, b) in self.whole_cells:
                lines.append(b)
                continue
            small = min(res.edge, before), min(res.edge, after)
            lines += [*grade(a, b, *small, res.largest, res.growth), b]
        return np.array(lines)

    def lines(self, count, whole):
        """All lines, and the two wall positions.

        ``whole`` covers ``count`` cells, the first centred on zero. Otherwise the model is half a
        cell wide, which is enough when the phase does not change along this axis.
        """
        half = self.half()
        lo, hi = (-self.d / 2, (count - 0.5) * self.d) if whole else (0.0, self.d / 2)
        cell = np.concatenate([-half, half])
        every = np.concatenate([cell + n * self.d for n in range(-1, count + 1)])
        every = np.unique(np.round(every, 9))
        inside = every[(every >= lo - 1e-9) & (every <= hi + 1e-9)]
        if self.on_line:
            return inside, (lo, hi)
        # A magnetic wall sits half a cell inside the outermost lines.
        return np.concatenate([[2 * lo - inside[0]], inside, [2 * hi - inside[-1]]]), (lo, hi)


def vertical_lines(stack, metal, res, fmax):
    """Mesh lines from the ground to the top of the absorber."""
    z = [0.0]
    for layer in stack.layers:
        z.append(z[-1] + layer.thickness / MM)
    eps = [layer.eps_r for layer in stack.layers]
    lines = [0.0]
    for i, (a, b) in enumerate(itertools.pairwise(z)):
        largest = min(res.largest * 2, C0 / fmax / math.sqrt(eps[i]) / res.waves / MM)
        fine = min(res.vertical, (b - a) / res.layer_cells)
        ends = [min(fine if k in metal else largest, (b - a) / res.layer_cells) for k in (i, i + 1)]
        lines += [*grade(a, b, *ends, largest, res.growth), b]
    largest = min(res.largest * 2, C0 / fmax / res.waves / MM)
    top = z[-1] + res.air
    lines += [*grade(z[-1], top, lines[-1] - lines[-2], largest, largest, res.growth), top]
    step = lines[-1] - lines[-2]
    lines += [top + step * (k + 1) for k in range(res.absorber)]
    return np.array(lines), z


def build(
    cell, field_axis, counts, whole, drive, band,
    res=None, patches="gap", feed="uniform", source=(0, 0),
):  # fmt: skip
    """Model of ``cell`` as openEMS input, the ports it records and the edges as meshed.

    ``field_axis`` is the direction of the electric field, ``counts`` the number of cells along x
    and y, ``whole`` whether the phase may change along each axis, and ``drive`` the name of the
    gap to excite, in the cell ``source``. ``patches`` says what lies above the origin, a gap or a patch.
    ``feed`` is "uniform" for the definition of radiantarray, a uniform voltage across a strip gap,
    a resistance in ohms for a lumped port with the tip capacitors in place, or "current" for a
    uniform current in an otherwise empty gap.
    """
    res = res or Resolution()
    d = (cell.lattice.dx / MM, cell.lattice.dy / MM)
    axes = [Axis(d[i], on_line=(field_axis == "xy"[i]), res=res) for i in (0, 1)]
    top = max(band)
    sheets = cell.stack.sheets
    if sheets:
        period = next(iter(sheets.values())).period / MM
        halves = sorted({round(s.gap / MM / 2, 9) for s in sheets.values()})
        first = 0.0 if patches == "gap" else period / 2
        centres = [first + k * period for k in range(-20, 21)]
        for axis in axes:
            axis.patch_gaps(centres, halves, res.gap_cells)

    metal_levels = {s.interface for s in cell.sheets} | set(sheets)
    gaps = []
    for sheet in cell.sheets:
        slot = sheet.kind == "slot"
        for port in sheet.ports:
            gaps.append((sheet, port, f"{port.name} feed"))
        for load in sheet.loads:
            names = [p.name for p in sheet.ports if p.axis == load.axis]
            gaps.append((sheet, load, f"{names[0]} tip"))
        for gap in [*sheet.ports, *sheet.loads]:
            if not slot:
                k = "xy".index(gap.axis)
                centre = (gap.x, gap.y)[k] / MM
                axes[k].exact(centre - gap.gap_width / MM / 2)
                axes[k].exact(centre + gap.gap_width / MM / 2)
        for r in sheet.rects:
            for k, (lo, hi) in enumerate(((r.x0, r.x1), (r.y0, r.y1))):
                if hi - lo < 0.999999 * d[k] * MM:
                    s = -1 if slot else 1
                    axes[k].edge(lo / MM, s, res.edge)
                    axes[k].edge(hi / MM, -s, res.edge)

    x, xw = axes[0].lines(counts[0], whole[0])
    y, yw = axes[1].lines(counts[1], whole[1])
    z, levels = vertical_lines(cell.stack, metal_levels, res, top)
    lines, walls = (x, y), (xw, yw)
    spec = {
        "lines": {"x": x.tolist(), "y": y.tolist(), "z": z.tolist()},
        "walls": ["PEC" if a.on_line else "PMC" for a in axes for _ in (0, 1)]
        + ["PEC", f"PML_{res.absorber}"],
        "band": list(band),
        "layers": [
            [levels[i], levels[i + 1], layer.eps_r] for i, layer in enumerate(cell.stack.layers)
        ],
        "metal": [],
        "materials": [],
        "sources": [],
        "voltage": [],
        "current": [],
    }

    def copies():
        for n in range(-1, counts[0] + 1):
            for m in range(-1, counts[1] + 1):
                yield n, m

    big = 10 * max(counts) * max(d)
    for sheet in cell.sheets:
        level = levels[sheet.interface]
        if sheet.kind == "slot":
            # Slots here run unbroken along one axis: metal is the space between them.
            (r,) = sheet.rects
            k = 0 if r.x1 - r.x0 < 0.999999 * d[0] * MM else 1
            lo, hi = ((r.x0, r.x1), (r.y0, r.y1))[k]
            for n in range(-2, counts[k] + 2):
                a, b = hi / MM + n * d[k], lo / MM + (n + 1) * d[k]
                box = [[a, b], [-big, big]] if k == 0 else [[-big, big], [a, b]]
                spec["metal"].append([*box, level])
        else:
            for r in sheet.rects:
                cuts = [] if feed == "uniform" else [*sheet.ports, *sheet.loads]
                for (x0, x1), (y0, y1) in pieces(r, cuts):
                    spec["metal"] += [
                        [[x0 + n * d[0], x1 + n * d[0]], [y0 + m * d[1], y1 + m * d[1]], level]
                        for n, m in copies()
                    ]
    # Images beyond the walls touch no grid line; openEMS would warn about each of them.
    spec["metal"] = [
        m for m in spec["metal"]
        if all(m[k][1] > lines[k][0] and m[k][0] < lines[k][-1] for k in (0, 1))
    ]  # fmt: skip
    made = {}
    for i, s in sheets.items():
        a, p = s.gap / MM / 2, s.period / MM
        spans = [[], []]
        for k in (0, 1):
            for c in centres_within(first, p, walls[k]):
                spans[k].append([c + a, c + p - a])
        spec["metal"] += [[sx, sy, levels[i]] for sx in spans[0] for sy in spans[1]]
        made[i] = (
            patch_gap_as_meshed(lines[0], first, p, a),
            patch_gap_as_meshed(lines[1], first, p, a),
        )

    ports = []
    for sheet, gap, name in gaps:
        for n, m in copies():
            centre = (gap.x / MM + n * d[0], gap.y / MM + m * d[1])
            field_along = "yx"["xy".index(gap.axis)] if sheet.kind == "slot" else gap.axis
            if not all(walls[k][0] - 1e-9 <= centre[k] <= walls[k][1] + 1e-9 for k in (0, 1)):
                continue
            # The other polarization gives no voltage on a wall, so it needs no probes there. Its
            # resistors and capacitors still matter: without them the open gaps ring.
            on_wall = any(abs(centre[k] - w) < 1e-3 for k in (0, 1) for w in walls[k])
            silent = field_along != field_axis and on_wall
            if silent and feed in ("uniform", "current"):
                continue
            add = slot_gap if sheet.kind == "slot" else strip_gap
            if feed != "uniform":
                add = partial(lumped_gap, resistance=feed)
            # Along an axis without phase steps only one image lies inside the walls: take it.
            here = all(i == s or not w for i, s, w in zip((n, m), source, whole, strict=True))
            driven = name == drive and here
            if driven:
                source_cell = (n, m)
            port = add(spec, lines, walls, sheet, gap, name, (n, m), centre, z, levels, driven)
            if silent:
                unused = {probe for probe, _ in port.probes}
                spec["voltage"] = [v for v in spec["voltage"] if v["name"] not in unused]
            else:
                ports.append(port)
    if not spec["materials"]:
        del spec["materials"]
    meta = {
        "field": field_axis,
        "pitch": d,
        "counts": [c if w else 1 for c, w in zip(counts, whole, strict=True)],
        "whole": list(whole),
        "walls": walls,
        "drive": drive,
        "source_cell": source_cell,
        "patch_gaps": made,
    }
    return spec, ports, meta


def centres_within(first, period, wall):
    """Gap centres from one before the first wall to the second wall."""
    k0 = math.floor((wall[0] - first) / period) - 1
    k1 = math.ceil((wall[1] - first) / period)
    return [first + k * period for k in range(k0, k1 + 1)]


def patch_gap_as_meshed(lines, first, period, half):
    """Width of a patch gap as the grid sees it, in millimetres."""
    inside = [c for c in first + period * np.arange(-3, 9) if lines[2] < c - half < c + half]
    inside = [c for c in inside if c + 1.5 * half < lines[-3]]
    c = inside[0] if inside else first
    metal = lines[lines >= c + half - 1e-9][0]
    free = lines[lines < metal - 1e-9][-1]
    return float(2 * (metal + (free - metal) / 3 - c))


def cell_eps(spec, level, side):
    """Relative permittivity just below or above ``level``."""
    for lo, hi, eps in spec["layers"]:
        if lo < level + side * 1e-6 < hi:
            return eps
    return 1.0


def height(spec, z, i):
    """Permittivity times height of the cells around line ``i``, in metres."""
    below, above = (cell_eps(spec, z[i], s) for s in (-1, 1))
    return (below * (z[i] - z[i - 1]) + above * (z[i + 1] - z[i])) / 2 * MM


def dual(lines):
    """Points halfway between mesh lines."""
    return (lines[1:] + lines[:-1]) / 2


def strip_gap(spec, lines, walls, sheet, gap, name, cell, centre, z, levels, driven):
    """Voltage source across a gap in a strip, and the current averaged along the gap."""
    k = "xy".index(gap.axis)
    j = 1 - k
    level, half = levels[sheet.interface], gap.gap_width / MM / 2
    (r,) = sheet.rects
    width = ((r.x1 - r.x0), (r.y1 - r.y0))[j] / MM
    along, across, mid = lines[k], lines[j], dual(lines[k])
    edges = np.flatnonzero((mid > centre[k] - half) & (mid < centre[k] + half))
    edges = [e for e in edges if walls[k][0] < mid[e] < walls[k][1]]
    strip = np.flatnonzero(np.abs(across - centre[j]) <= width / 2 + 1e-9)
    side = dual(across)
    lo, hi = side[max(strip[0] - 1, 0)], side[min(strip[-1], len(side) - 1)]
    if driven:
        ends = (along[edges[0]], along[edges[-1] + 1])
        box = [None, None]
        box[k], box[j] = list(ends), [centre[j] - width / 2, centre[j] + width / 2]
        spec["sources"].append(
            {"box": [*box, [level, level]], "axis": k, "amplitude": 1 / gap.gap_width}
        )
    zi = int(np.argmin(np.abs(z - level)))
    if driven:
        # Displacement current that the loops around the source take in, as a capacitance.
        spec["loop_capacitance"] = EPS0 * height(spec, z, zi) * width / gap.gap_width * MM
    port = Port(name, cell, tuple(centre))
    image = 2.0 if min(abs(centre[j] - w) for w in walls[j]) < 1e-9 else 1.0
    total = sum(along[e + 1] - along[e] for e in edges)
    for e in edges:
        probe = f"i{len(spec['current'])}"
        box = [None, None]
        box[k], box[j] = [mid[e]] * 2, [lo, hi]
        zspan = [(z[zi - 1] + z[zi]) / 2, (z[zi] + z[zi + 1]) / 2]
        spec["current"].append({"name": probe, "box": [*box, zspan], "normal": k})
        # Minus: a source drives its current against the field across its gap.
        port.probes.append((probe, -image * (along[e + 1] - along[e]) / total))
    return port


def pieces(rect, gaps):
    """Parts of a strip that remain when its gaps are cut out, in millimetres."""
    spans = [[rect.x0 / MM, rect.x1 / MM], [rect.y0 / MM, rect.y1 / MM]]
    if not gaps:
        return [spans]
    k = "xy".index(gaps[0].axis)
    cuts = sorted(((g.x, g.y)[k] / MM, g.gap_width / MM / 2) for g in gaps)
    ends = [spans[k][0], *(v for c, h in cuts for v in (c - h, c + h)), spans[k][1]]
    out = []
    for a, b in zip(ends[::2], ends[1::2], strict=True):
        if b - a > 1e-6:
            part = [list(s) for s in spans]
            part[k] = [a, b]
            out.append(part)
    return out


def lumped_gap(spec, lines, walls, sheet, gap, name, cell, centre, z, levels, driven, resistance):
    """Resistor or capacitor spread evenly over a gap, and the voltage averaged across it."""
    k = "xy".index(gap.axis)
    j = 1 - k
    level, half, length = levels[sheet.interface], gap.gap_width / MM / 2, gap.gap_width
    (r,) = sheet.rects
    width = ((r.x1 - r.x0), (r.y1 - r.y0))[j] / MM
    across = lines[j]
    strip = np.flatnonzero(np.abs(across - centre[j]) <= width / 2 + 1e-9)
    bounds = np.concatenate([[walls[j][0]], dual(across), [walls[j][1]]])
    sizes = bounds[strip + 1] - bounds[strip]
    image = 2.0 if min(abs(centre[j] - w) for w in walls[j]) < 1e-9 else 1.0
    covered = image * sizes.sum() * MM  # the width that carries the element on the grid
    ends = [max(centre[k] - half, walls[k][0]), min(centre[k] + half, walls[k][1])]
    whole = gap.gap_width / MM / (ends[1] - ends[0])  # 2 for a gap cut by a wall
    zi = int(np.argmin(np.abs(z - level)))
    thick = (z[zi + 1] - z[zi - 1]) / 2 * MM
    siemens = farads = 0.0  # per square
    if resistance == "current":
        pass
    elif name.endswith("feed"):
        siemens = length / (resistance * covered)
    else:
        farads = gap.capacitance * length / covered
    side = [bounds[strip[0]] + 1e-6, bounds[strip[-1] + 1] - 1e-6]
    for a, b in ((zi - 1, zi), (zi, zi + 1)):
        eps = cell_eps(spec, level, -1 if a < zi else 1)
        half_cell = [level, (z[a] + z[b]) / 2]
        box = [None, None, sorted(half_cell)]
        box[k], box[j] = ends, side
        tensor, loss = [eps] * 3, [0.0] * 3
        tensor[k] += farads / (EPS0 * thick)
        loss[k] = siemens / thick
        if resistance != "current":
            spec["materials"].append({"box": box, "eps": tensor, "kappa": loss})
    port = Port(name, cell, tuple(centre))
    for i, size in zip(strip, sizes, strict=True):
        probe = f"u{len(spec['voltage'])}"
        box = [None, None]
        box[k], box[j] = ends, [across[i]] * 2
        spec["voltage"].append({"name": probe, "box": [*box, [level, level]]})
        port.probes.append((probe, whole * image * size * MM / covered))
    if driven:
        box = [None, None]
        box[k], box[j] = ends, side
        spec["sources"].append({"box": [*box, [level, level]], "axis": k, "amplitude": 1.0})
        spec["source_charge"] = EPS0 * height(spec, z, zi) * covered
        if resistance != "current":
            spec["source_conductance"] = siemens * covered / 2
            spec["resistance"] = resistance
    return port


def slot_gap(spec, lines, walls, sheet, gap, name, cell, centre, z, levels, driven):
    """Current source along a slot, and the voltage averaged along the feed."""
    j = "xy".index(gap.axis)  # the slot runs along j, the field points along k
    k = 1 - j
    level, half = levels[sheet.interface], gap.gap_width / MM / 2
    (r,) = sheet.rects
    width = ((r.x1 - r.x0), (r.y1 - r.y0))[k] / MM
    run = lines[j]
    bounds = np.clip(np.concatenate([[run[0]], dual(run), [run[-1]]]), walls[j][0], walls[j][1])
    cover = np.minimum(bounds[1:], centre[j] + half) - np.maximum(bounds[:-1], centre[j] - half)
    size = bounds[1:] - bounds[:-1]
    share = np.clip(cover, 0, None)
    total = share.sum()
    ends = [centre[k] - width / 2, centre[k] + width / 2]
    ends = [max(ends[0], walls[k][0]), min(ends[1], walls[k][1])]
    # The voltage is taken from metal to metal, a little beyond the edges.
    reach = [max(ends[0] - width / 2, walls[k][0]), min(ends[1] + width / 2, walls[k][1])]
    image = 2.0 if min(abs(centre[k] - w) for w in walls[k]) < 1e-9 else 1.0
    port = Port(name, cell, tuple(centre))
    zi = int(np.argmin(np.abs(z - level)))
    if driven:
        # A field E added in every step dt is the sheet current eps * dz * E / dt.
        spec["source_charge"] = EPS0 * height(spec, z, zi) * gap.gap_width
    for i in np.flatnonzero(share > 1e-9):
        probe = f"u{len(spec['voltage'])}"
        box = [None, None]
        box[k], box[j] = reach, [run[i], run[i]]
        spec["voltage"].append({"name": probe, "box": [*box, [level, level]]})
        port.probes.append((probe, image * share[i] / total))
        box = list(box)
        box[k] = ends
        if driven:
            spec["sources"].append(
                {
                    "box": [*box, [level, level]],
                    "axis": k,
                    "amplitude": share[i] / size[i],
                }
            )
    return port


def designs():
    """The two worked designs of the documentation."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import connected_slot_octave as slots
    import dual_pol_tcda as dipoles
    import validate_published as published

    return {
        "slots": (slots.build(**slots.DESIGN), slots.Z0, (7e9, 14e9)),
        "dipoles": (dipoles.build(**dipoles.DESIGN), dipoles.Z0, (3e9, 9e9)),
        "syed": (published.syed_table3()[0], 70.0, (7e9, 14e9)),
        "puma": (published.puma_cell(0), 50.0, (18e9, 25e9)),
    }


__all__ = ["Port", "Resolution", "build", "designs", "ra"]
