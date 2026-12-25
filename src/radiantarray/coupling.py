"""Mutual coupling between elements, from the active response over every phasing.

The active scattering matrix of an infinite array is a Fourier series whose coefficients are
the couplings between elements. Averaging it over one period of phasing recovers them. That
period reaches past the edge of visible space, where the array radiates nothing and reflects
all incident power.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from radiantarray.constants import ComplexArray, FloatArray, wavenumber
from radiantarray.geometry import UnitCell
from radiantarray.lattice import Lattice
from radiantarray.results import check_frequencies, check_impedance, check_scale, scattering
from radiantarray.solver import Mesh, Solver


@dataclass(frozen=True)
class Coupling:
    """Scattering between elements of an infinite array with every port terminated in ``z0``.

    ``s[p + P, q + Q, j, i]`` is the wave leaving port ``j`` of cell ``(p, q)`` for a unit wave
    into port ``i`` of cell ``(0, 0)``, for ``|p| <= P`` and ``|q| <= Q``. Cell ``(p, q)`` sits
    at ``p a1 + q a2``.

    ``sampling_error`` is the largest change in any entry when phasings near the light circle
    and the surface-wave circles were sampled more finely.
    """

    s: ComplexArray
    frequency: float
    z0: float
    lattice: Lattice
    port_names: tuple[str, ...]
    sampling_error: float
    solves: int

    @property
    def reach(self) -> tuple[int, int]:
        """Largest ``|p|`` and ``|q|`` held."""
        return self.s.shape[0] // 2, self.s.shape[1] // 2

    def between(self, p: int, q: int) -> ComplexArray:
        """Coupling into cell ``(p, q)`` from cell ``(0, 0)``, shape ``(ports, ports)``."""
        big_p, big_q = self.reach
        if abs(p) > big_p or abs(q) > big_q:
            raise IndexError(f"cell {(p, q)} is outside the computed reach {self.reach}")
        return np.asarray(self.s[p + big_p, q + big_q])

    def matrix(self, nx: int, ny: int) -> ComplexArray:
        """Scattering matrix of an ``nx`` by ``ny`` window of the infinite array.

        Ports are ordered cell by cell with ``cell = ix * ny + iy``, and within a cell in the
        order of ``port_names``. The window has the coupling of an infinite array; the edges
        of a real finite array differ.
        """
        if nx < 1 or ny < 1:
            raise ValueError("the window needs at least one cell each way")
        if nx - 1 > self.reach[0] or ny - 1 > self.reach[1]:
            raise ValueError(
                f"an {nx} by {ny} window needs reach {(nx - 1, ny - 1)}, have {self.reach}"
            )
        ix, iy = (v.ravel() for v in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"))
        blocks = self.s[
            ix[:, None] - ix[None, :] + self.reach[0], iy[:, None] - iy[None, :] + self.reach[1]
        ]
        ports = len(self.port_names)
        size = nx * ny * ports
        return np.asarray(blocks.transpose(0, 2, 1, 3).reshape(size, size))

    def active(self, nx: int, ny: int, theta: float, phi: float) -> ComplexArray:
        """Active scattering of every cell of a uniformly driven ``nx`` by ``ny`` window.

        Returns shape ``(nx, ny, ports, ports)`` for a beam at ``(theta, phi)`` in radians.
        ``[..., j, i]`` is the wave leaving port ``j``, relative to the wave into port ``i``
        of the same cell, with only the ``i`` ports driven.
        """
        ports = len(self.port_names)
        ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        r = self.lattice.positions(ix.ravel().astype(float), iy.ravel().astype(float))
        phase = np.exp(-1j * r @ Lattice.scan_wavevector(self.frequency, theta, phi))
        blocks = self.matrix(nx, ny).reshape(nx * ny, ports, nx * ny, ports)
        out = np.einsum("ajbi,b->aji", blocks, phase) / phase[:, None, None]
        return np.asarray(out.reshape(nx, ny, ports, ports))


def mutual_coupling(
    cell: UnitCell,
    frequency: float,
    reach: tuple[int, int] = (4, 4),
    z0: float = 50.0,
    mesh: Mesh | None = None,
    samples: int = 24,
) -> Coupling:
    """Coupling from one element of an infinite array to its neighbours out to ``reach``.

    The period of phasing is divided into ``samples`` by ``samples`` cells. Those crossed by
    the light circle or a surface-wave circle, where the response has a cusp or turns quickly,
    are divided again three by three.
    """
    f, z0 = float(check_frequencies(frequency)[0]), check_impedance(z0)
    check_scale(cell, f)
    if min(reach) < 0 or samples <= 2 * max(reach):
        raise ValueError(f"samples must exceed twice the reach, got {samples} for {reach}")
    lattice, solver = cell.lattice, Solver(cell, mesh)
    b = lattice.reciprocal
    centre = (np.arange(samples) + 0.5) / samples - 0.5
    u, v = (g.ravel() for g in np.meshgrid(centre, centre, indexing="ij"))
    fine = _crossed(cell, f, u, v, 1 / samples)
    step = np.array([-1.0, 0.0, 1.0]) / (3 * samples)
    du, dv = (g.ravel() for g in np.meshgrid(step, step, indexing="ij"))
    p, q = np.arange(-reach[0], reach[0] + 1), np.arange(-reach[1], reach[1] + 1)
    ports = len(cell.ports)
    total = np.zeros((p.size, q.size, ports, ports), dtype=np.complex128)
    change = np.zeros_like(total)
    solves = 0

    def term(uu: float, vv: float) -> ComplexArray:
        """Contribution of phasings ``(uu, vv)`` and, by reciprocity, ``(-uu, -vv)``."""
        s = scattering(solver.solve(f, uu * b[0] + vv * b[1]).z, z0)
        wave = np.exp(-2j * np.pi * (uu * p[:, None] + vv * q[None, :]))[..., None, None]
        return np.asarray((wave * s + wave.conj() * s.T) / 2)

    for uu, vv, split in zip(u, v, fine, strict=True):
        if uu < -1e-9:
            continue
        # The row at u = 0, present when samples is odd, is its own mirror image.
        weight = (1 if abs(uu) < 1e-9 else 2) / samples**2
        middle = term(uu, vv)
        solves += 1
        if split:
            whole = sum(
                (term(uu + a, vv + c) for a, c in zip(du, dv, strict=True) if a or c), middle
            )
            solves += 8
            change += weight * (whole / 9 - middle)
            middle = whole / 9
        total += weight * middle
    names = tuple(port.name for port in cell.ports)
    return Coupling(total, f, z0, lattice, names, float(np.abs(change).max()), solves)


def _crossed(
    cell: UnitCell, frequency: float, u: FloatArray, v: FloatArray, size: float
) -> np.ndarray:
    """Which cells of phasing are crossed by the light circle or a surface-wave circle."""
    k0 = wavenumber(frequency)
    waves = cell.guided_waves(frequency)
    radii = [k0, *(wave.beta * k0 for wave in waves)]
    b = cell.lattice.reciprocal
    half = size / 2
    corners = [(x, y) for x in (-half, half) for y in (-half, half)]
    span = math.ceil(max(radii) / min(np.linalg.norm(b, axis=1))) + 1
    out = np.zeros(u.size, dtype=bool)
    for m in range(-span, span + 1):
        for n in range(-span, span + 1):
            r = np.array(
                [
                    np.hypot(*((u + m + x)[:, None] * b[0] + (v + n + y)[:, None] * b[1]).T)
                    for x, y in corners
                ]
            )
            for radius in radii:
                out |= (r.min(axis=0) <= radius) & (r.max(axis=0) >= radius)
    return out
