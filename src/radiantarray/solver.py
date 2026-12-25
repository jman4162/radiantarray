"""Periodic method of moments for printed elements in layered media.

Currents on metal, or magnetic currents in slots, are expanded in rooftops on a grid that
follows the edges of the geometry. The periodic Green's function is a sum over Floquet
harmonics of the TE and TM immittances of the stack, as in Pozar and Schaubert, IEEE TAP
32(6), 1984. Every rooftop is a product of a function of x and one of y, so the sum over
harmonics factors into two matrix products.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from radiantarray.constants import ETA0, ComplexArray, FloatArray, wavenumber
from radiantarray.geometry import Load, Port, Sheet, UnitCell, connections
from radiantarray.lattice import Lattice
from radiantarray.stack import off_zero

_SHORT = 1e-6
"""Ohms. A load across a slot is never taken to be less, so that a short stays finite."""


@dataclass(frozen=True)
class Mesh:
    """Resolution of the solution.

    ``along`` is the number of cells per lattice spacing, ``across`` the least number of cells
    between two parallel edges, and ``harmonics`` scales how far the Floquet sum runs past the
    smallest cell. The defaults suit design work; :meth:`refined` checks them.
    """

    along: int = 24
    across: int = 4
    harmonics: float = 1.0

    def __post_init__(self) -> None:
        if self.along < 4 or self.across < 1 or self.harmonics <= 0:
            raise ValueError("a mesh needs along >= 4, across >= 1 and harmonics > 0")

    def refined(self) -> Mesh:
        """A finer mesh for judging convergence."""
        return Mesh(math.ceil(self.along * 1.5), self.across + 2, self.harmonics * 1.2)


@dataclass(frozen=True)
class PlaneWave:
    """A propagating harmonic leaving the array.

    ``field`` holds the tangential electric field ``(Ex, Ey)`` at the outer surface for one
    ampere into each port with the others open, shape ``(2, ports)``. ``power`` is the
    matrix ``P`` for which ``i^H P i`` is the power per cell carried by this wave.
    """

    harmonic: tuple[int, int]
    upward: bool
    field: ComplexArray
    power: ComplexArray


@dataclass(frozen=True)
class PointSolution:
    """Port impedance matrix and radiated waves at one frequency and phasing."""

    z: ComplexArray
    waves: tuple[PlaneWave, ...]
    unknowns: int
    harmonics: int


@dataclass(frozen=True)
class _Functions:
    """Triangles on nodes, or unit-area pulses on cells, along one axis."""

    centre: FloatArray
    left: FloatArray
    right: FloatArray
    triangular: bool

    def transform(self, k: FloatArray) -> ComplexArray:
        """``integral f(x) exp(+j k x) dx``, shape ``(k, functions)``."""
        k = k[:, None]
        phase = np.exp(1j * k * self.centre)
        if not self.triangular:
            return np.asarray(phase * np.sinc(k * (self.left + self.right) / (2 * np.pi)))
        a, b = self.left, self.right
        small = np.abs(k) * (a + b) < 1e-4
        safe = np.where(k == 0, 1.0, k)
        exact = (
            np.exp(0.5j * k * b) * np.sinc(k * b / (2 * np.pi))
            - np.exp(-0.5j * k * a) * np.sinc(k * a / (2 * np.pi))
        ) / (1j * safe)
        series = (a + b) / 2 + 1j * k * (b**2 - a**2) / 6
        return np.asarray(phase * np.where(small, series, exact))


@dataclass(frozen=True)
class _Block:
    """Rooftops along one direction whose x and y functions form a full tensor product."""

    sheet: int
    direction: str
    ix: np.ndarray
    iy: np.ndarray
    start: int

    @property
    def size(self) -> int:
        return len(self.ix) * len(self.iy)

    @property
    def where(self) -> slice:
        return slice(self.start, self.start + self.size)


@dataclass(frozen=True)
class _Grid:
    """Rooftop functions of one sheet."""

    x_lines: FloatArray
    y_lines: FloatArray
    filled: np.ndarray
    tx: _Functions
    px: _Functions
    ty: _Functions
    py: _Functions
    has_x: np.ndarray
    has_y: np.ndarray


def _lines(
    edges: Sequence[tuple[float, float]],
    gaps: Sequence[tuple[float, float]],
    period: float,
    mesh: Mesh,
) -> FloatArray:
    """Grid lines on one axis, graded toward conductor edges where the current is singular."""
    tol = 1e-9 * period
    ends = [v for pair in edges for v in pair]
    points: list[float] = []
    for v in sorted(ends + [v for pair in gaps for v in pair]):
        if not points or v - points[-1] > tol:
            points.append(v)
    out = [points[0]]
    for a, b in itertools.pairwise(points):
        middle = (a + b) / 2
        if any(lo < middle < hi for lo, hi in gaps):
            count = max(2, math.ceil((b - a) * mesh.along / period - 1e-6))
            graded = (False, False)
        elif not any(lo < middle < hi for lo, hi in edges):
            count, graded = 1, (False, False)
        else:
            graded = (
                any(abs(a - v) <= tol for v in ends),
                any(abs(b - v) <= tol for v in ends),
            )
            least = mesh.across if all(graded) else 1
            count = max(least, math.ceil((b - a) * mesh.along / period - 1e-6))
        t = np.linspace(0, 1, count + 1)[1:]
        if all(graded):
            t = (1 - np.cos(np.pi * t)) / 2
        elif graded[0]:
            t = 1 - np.cos(np.pi * t / 2)
        elif graded[1]:
            t = np.sin(np.pi * t / 2)
        out.extend(a + (b - a) * t)
    return np.array(out)


def _axis(lines: FloatArray, wrap: bool) -> tuple[_Functions, _Functions]:
    cell = np.diff(lines)
    centre = (lines[:-1] + lines[1:]) / 2
    left = cell if wrap else cell[:-1]
    right = np.roll(cell, -1) if wrap else cell[1:]
    nodes = lines[1:] if wrap else lines[1:-1]
    return (
        _Functions(nodes, left, right, triangular=True),
        _Functions(centre, cell / 2, cell / 2, triangular=False),
    )


def _grid(sheet: Sheet, lattice: Lattice, mesh: Mesh) -> _Grid:
    gaps: list[Port | Load] = [*sheet.ports, *sheet.loads]
    x = _lines(
        [(r.x0, r.x1) for r in sheet.rects],
        [(g.x - g.gap_width / 2, g.x + g.gap_width / 2) for g in gaps if g.axis == "x"],
        lattice.dx,
        mesh,
    )
    y = _lines(
        [(r.y0, r.y1) for r in sheet.rects],
        [(g.y - g.gap_width / 2, g.y + g.gap_width / 2) for g in gaps if g.axis == "y"],
        lattice.dy,
        mesh,
    )
    cx, cy = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
    filled = np.zeros((len(cx), len(cy)), dtype=bool)
    for r in sheet.rects:
        filled |= np.outer((cx > r.x0) & (cx < r.x1), (cy > r.y0) & (cy < r.y1))
    wrap_x, wrap_y = connections(sheet, lattice)
    has_x = filled & np.roll(filled, -1, axis=0)
    has_y = filled & np.roll(filled, -1, axis=1)
    tx, px = _axis(x, wrap_x)
    ty, py = _axis(y, wrap_y)
    return _Grid(
        x,
        y,
        filled,
        tx,
        px,
        ty,
        py,
        has_x if wrap_x else has_x[:-1],
        has_y if wrap_y else has_y[:, :-1],
    )


def _tensor_blocks(present: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a set of (x, y) function pairs into full products by grouping equal rows."""
    rows: dict[bytes, list[int]] = {}
    for i, row in enumerate(present):
        if row.any():
            rows.setdefault(row.tobytes(), []).append(i)
    return [(np.array(ix), np.flatnonzero(present[ix[0]])) for ix in rows.values()]


def _gap_vector(
    grid: _Grid, blocks: Sequence[_Block], n: int, gap: Port | Load, period: float
) -> tuple[FloatArray, FloatArray]:
    """Mean of each rooftop's current over the gap: the tested field of a unit source.

    The second vector holds the part of rooftops that leave the cell at its upper edge and
    come back at the lower one, where the current has the phase of the cell before.
    """
    here, wrapped = np.zeros(n), np.zeros(n)
    lines, functions = (grid.x_lines, grid.tx) if gap.axis == "x" else (grid.y_lines, grid.ty)
    along, across = (gap.x, gap.y) if gap.axis == "x" else (gap.y, gap.x)
    lo, hi = along - gap.gap_width / 2, along + gap.gap_width / 2
    filled = grid.filled if gap.axis == "x" else grid.filled.T
    other = grid.y_lines if gap.axis == "x" else grid.x_lines
    inside = (lines[:-1] + lines[1:]) / 2
    rows = np.flatnonzero((inside > lo) & (inside < hi))
    column = int(np.searchsorted(other, across, side="right")) - 1
    if rows.size == 0 or not 0 <= column < filled.shape[1] or not filled[rows, column].all():
        raise ValueError(
            f"the {gap.gap_width * 1e3:.4g} mm gap at ({gap.x * 1e3:.4g}, {gap.y * 1e3:.4g}) mm "
            "does not lie fully on the strip or slot"
        )
    strip = filled[rows].all(axis=0)
    first = last = column
    while first > 0 and strip[first - 1]:
        first -= 1
    while last + 1 < strip.size and strip[last + 1]:
        last += 1

    def ramp(x: float, c: float, a: float, b: float) -> float:
        """Integral of a triangle from its left foot up to x."""
        s = min(max(x - c, -a), b)
        return (s + a) ** 2 / (2 * a) if s <= 0 else a / 2 + s - s**2 / (2 * b)

    for v, move in ((here, 0.0), (wrapped, period)):
        overlap = np.array(
            [
                ramp(hi + move, c, a, b) - ramp(lo + move, c, a, b)
                for c, a, b in zip(functions.centre, functions.left, functions.right, strict=True)
            ]
        ) / (gap.gap_width)
        for block in blocks:
            if block.direction != gap.axis:
                continue
            main, cross = (block.ix, block.iy) if gap.axis == "x" else (block.iy, block.ix)
            chosen = (cross >= first) & (cross <= last)
            part = np.outer(overlap[main], chosen)
            v[block.where] = (part if gap.axis == "x" else part.T).ravel()
    return here, wrapped


class Solver:
    """Solves one unit cell on one mesh at any frequency and phasing."""

    def __init__(self, cell: UnitCell, mesh: Mesh | None = None) -> None:
        self.cell = cell
        self.mesh = mesh or Mesh()
        self._grids = [_grid(s, cell.lattice, self.mesh) for s in cell.sheets]
        self._blocks: list[_Block] = []
        n = 0
        for i, grid in enumerate(self._grids):
            for direction, present in (("x", grid.has_x), ("y", grid.has_y)):
                for ix, iy in _tensor_blocks(present):
                    self._blocks.append(_Block(i, direction, ix, iy, n))
                    n += self._blocks[-1].size
        self.unknowns = n
        self._ports: list[tuple[Port, FloatArray, FloatArray]] = []
        self._loads: list[tuple[Load, FloatArray, FloatArray]] = []
        for i, (sheet, grid) in enumerate(zip(cell.sheets, self._grids, strict=True)):
            mine = [b for b in self._blocks if b.sheet == i]
            for port in sheet.ports:
                period = cell.lattice.dx if port.axis == "x" else cell.lattice.dy
                here, wrapped = _gap_vector(grid, mine, n, port, period)
                # Magnetic current along +y goes with an electric field along -x.
                sign = -1.0 if sheet.kind == "slot" and port.axis == "y" else 1.0
                self._ports.append((port, sign * here, sign * wrapped))
            for load in sheet.loads:
                period = cell.lattice.dx if load.axis == "x" else cell.lattice.dy
                self._loads.append((load, *_gap_vector(grid, mine, n, load, period)))
        fine_x = min(float(np.min(np.diff(g.x_lines)[g.filled.any(axis=1)])) for g in self._grids)
        fine_y = min(float(np.min(np.diff(g.y_lines)[g.filled.any(axis=0)])) for g in self._grids)
        self._m = math.ceil(self.mesh.harmonics * cell.lattice.dx / fine_x) + 2
        self._n = math.ceil(self.mesh.harmonics * cell.lattice.dy / fine_y) + 2
        if (2 * self._m + 1) * (2 * self._n + 1) > 20_000_000:
            raise ValueError(
                "the smallest feature needs more than 20 million Floquet harmonics; "
                "remove narrow slivers or use a coarser mesh"
            )

    def _immittance(
        self, k0: float, kx: FloatArray, ky: FloatArray
    ) -> dict[tuple[int, int], tuple[ComplexArray, ComplexArray]]:
        """(TM, TE) response between each pair of sheets: impedance, or admittance for slots."""
        kr2 = kx**2 + ky**2
        stack = self.cell.stack
        out: dict[tuple[int, int], list[ComplexArray]] = {}
        for pol in ("TM", "TE"):
            for a, sheet in enumerate(self.cell.sheets):
                i = sheet.interface
                up = stack.look(k0, kr2, i, True, pol)
                down = stack.look(k0, kr2, i, False, pol)
                y = up.admittance + down.admittance
                if sheet.kind == "slot":
                    out.setdefault((a, a), []).append(y)
                    continue
                y = off_zero(y, 1e-8 / ETA0)
                out.setdefault((a, a), []).append(1 / y)
                for b, other in enumerate(self.cell.sheets):
                    if other.interface > i:
                        z = up.ratios[other.interface - i - 1] / y
                        out.setdefault((a, b), []).append(z)
                        out.setdefault((b, a), []).append(z)
        return {pair: (value[0], value[1]) for pair, value in out.items()}

    def _across(
        self, gap: Port | Load, here: FloatArray, wrapped: FloatArray, kt: FloatArray
    ) -> ComplexArray:
        """Row vector that gives the current through a gap at phasing ``kt``."""
        lattice = self.cell.lattice
        phase = kt[0] * lattice.dx if gap.axis == "x" else kt[1] * lattice.dy
        return np.asarray(here + wrapped * np.exp(1j * phase), dtype=np.complex128)

    def matrix(self, frequency: float, kt: FloatArray) -> ComplexArray:
        """Moment-method matrix for transverse phasing ``kt`` in rad/m, loads included."""
        k0 = wavenumber(frequency)
        lattice = self.cell.lattice
        m = np.arange(-self._m, self._m + 1)
        kx = kt[0] + 2 * np.pi * m / lattice.dx
        # Recentre the y harmonics of a skewed lattice so the sum stays symmetric.
        shift = m * lattice.skew / lattice.dx
        shift = np.round(np.round(shift) - shift, 9)
        n = np.arange(-self._n, self._n + 1)
        out = np.zeros((self.unknowns, self.unknowns), dtype=np.complex128)
        for value in np.unique(shift):
            row = shift == value
            self._add_harmonics(
                out, k0, kx[row], kt[1] + 2 * np.pi * (n + value) / lattice.dy, lattice.area
            )
        for load, here, wrapped in self._loads:
            v = self._across(load, here, wrapped, kt)
            z = load.impedance(frequency)
            if self.cell.sheets[0].kind == "slot":
                z = 1 / (z if abs(z) > _SHORT else _SHORT)
            out += z * np.outer(v.conj(), v)
        return out

    def _add_harmonics(
        self, out: ComplexArray, k0: float, kx: FloatArray, ky: FloatArray, area: float
    ) -> None:
        shape = (kx.size, ky.size)
        gx, gy = (g.ravel() for g in np.meshgrid(kx, ky, indexing="ij"))
        response = self._immittance(k0, gx, gy)
        kr2 = gx**2 + gy**2
        zero = kr2 == 0
        kr2 = np.where(zero, 1.0, kr2)
        cc, ss, cs = np.where(zero, 1.0, gx**2 / kr2), gy**2 / kr2, gx * gy / kr2
        tables = [
            {
                "x": (g.tx.transform(kx), g.py.transform(ky)),
                "y": (g.px.transform(kx), g.ty.transform(ky)),
            }
            for g in self._grids
        ]
        slot = self.cell.sheets[0].kind == "slot"
        kernels: dict[tuple[int, int, str], ComplexArray] = {}
        for (a, b), (tm, te) in response.items():
            if slot:
                tm, te = te, tm
            kernels[a, b, "xx"] = (cc * tm + ss * te).reshape(shape) / area
            kernels[a, b, "yy"] = (ss * tm + cc * te).reshape(shape) / area
            kernels[a, b, "xy"] = (cs * (tm - te)).reshape(shape) / area
            kernels[a, b, "yx"] = kernels[a, b, "xy"]
        for g in self._blocks:
            xg, yg = tables[g.sheet][g.direction]
            xg, yg = xg[:, g.ix].conj(), yg[:, g.iy].conj()
            for h in self._blocks:
                xh, yh = tables[h.sheet][h.direction]
                xh, yh = xh[:, h.ix], yh[:, h.iy]
                xx = (xg[:, :, None] * xh[:, None, :]).reshape(kx.size, -1)
                yy = (yg[:, :, None] * yh[:, None, :]).reshape(ky.size, -1)
                kernel = kernels[g.sheet, h.sheet, g.direction + h.direction]
                part = np.linalg.multi_dot([xx.T, kernel, yy])
                part = part.reshape(len(g.ix), len(h.ix), len(g.iy), len(h.iy))
                out[g.where, h.where] += part.transpose(0, 2, 1, 3).reshape(g.size, h.size)

    def solve(self, frequency: float, kt: FloatArray) -> PointSolution:
        """Port impedances and radiated waves for transverse phasing ``kt`` in rad/m."""
        if not self._ports:
            raise ValueError("the unit cell has no ports to drive")
        kt = np.asarray(kt, dtype=np.float64)
        ports = np.array([self._across(*port, kt) for port in self._ports])
        response = np.linalg.solve(self.matrix(frequency, kt), ports.conj().T)
        inner = ports @ response
        slot = self.cell.sheets[0].kind == "slot"
        if slot:
            z, current = inner, response
        else:
            z = np.linalg.inv(inner)
            current = response @ z
        waves = self._waves(frequency, kt, current)
        count = (2 * self._m + 1) * (2 * self._n + 1)
        return PointSolution(z, waves, self.unknowns, count)

    def _waves(
        self, frequency: float, kt: FloatArray, current: ComplexArray
    ) -> tuple[PlaneWave, ...]:
        """Propagating harmonics in the air above, and below when there is no ground plane."""
        k0 = wavenumber(frequency)
        lattice, stack = self.cell.lattice, self.cell.stack
        b = lattice.reciprocal
        span = math.ceil(k0 * (lattice.dx + abs(lattice.skew) + lattice.dy) / math.pi) + 2
        out = []
        for m in range(-span, span + 1):
            for n in range(-span, span + 1):
                k = kt + m * b[0] + n * b[1]
                kr2 = float(k @ k)
                if kr2 >= k0**2 * (1 - 1e-12):
                    continue
                for up in (True, False) if not stack.ground else (True,):
                    e = self._outgoing(k0, k, up, current) / lattice.area
                    c, s = (1.0, 0.0) if kr2 == 0 else k / math.sqrt(kr2)
                    cosine = math.sqrt(1 - kr2 / k0**2)
                    tm, te = c * e[0] + s * e[1], c * e[1] - s * e[0]
                    power = np.outer(tm.conj(), tm) / (ETA0 * cosine)
                    power = power + np.outer(te.conj(), te) * cosine / ETA0
                    half = np.asarray(power * lattice.area / 2, dtype=np.complex128)
                    out.append(PlaneWave((m, n), up, e, half))
        return tuple(out)

    def _outgoing(self, k0: float, k: FloatArray, up: bool, current: ComplexArray) -> ComplexArray:
        """Tangential field at the outer surface, times cell area, for each column of currents."""
        kr2 = np.array([float(k @ k)])
        c, s = (1.0, 0.0) if kr2[0] == 0 else k / math.sqrt(kr2[0])
        stack = self.cell.stack
        total = np.zeros((2, current.shape[1]), dtype=np.complex128)
        for a, (sheet, grid) in enumerate(zip(self.cell.sheets, self._grids, strict=True)):
            j = np.zeros((2, current.shape[1]), dtype=np.complex128)
            for block in (b for b in self._blocks if b.sheet == a):
                x, y = (grid.tx, grid.py) if block.direction == "x" else (grid.px, grid.ty)
                f = np.outer(
                    x.transform(k[:1])[0, block.ix], y.transform(k[1:])[0, block.iy]
                ).ravel()
                j[0 if block.direction == "x" else 1] += f @ current[block.where]
            looks = {
                (pol, side): stack.look(k0, kr2, sheet.interface, side, pol)
                for pol in ("TM", "TE")
                for side in (True, False)
            }
            gain = {}
            for pol in ("TM", "TE"):
                ratios = looks[pol, up].ratios
                gain[pol] = ratios[-1][0] if ratios else 1.0 + 0j
                if sheet.kind == "metal":
                    y = looks[pol, True].admittance[0] + looks[pol, False].admittance[0]
                    gain[pol] = -gain[pol] / y
            if sheet.kind == "slot":
                j = np.array([-j[1], j[0]])  # aperture field from its magnetic current
            tm = gain["TM"] * (c * j[0] + s * j[1])
            te = gain["TE"] * (c * j[1] - s * j[0])
            total += np.array([c * tm - s * te, s * tm + c * te])
        return total
