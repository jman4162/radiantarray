"""Sweeps over frequency and scan, and what can be read from them."""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from radiantarray.constants import C0, ETA0, ComplexArray, FloatArray
from radiantarray.geometry import UnitCell
from radiantarray.lattice import Lattice
from radiantarray.scan import ScanVolume
from radiantarray.solver import Mesh, PointSolution, Solver

_FORMAT = 1


@dataclass(frozen=True)
class ScanResult:
    """An infinite array over frequency and scan.

    Array axes are ``F`` frequencies, ``S`` scan directions and ``P`` ports.

    Attributes
    ----------
    frequency, theta, phi
        Hz, shape ``(F,)``; radians, shape ``(S,)``. Scan directions are a list, not a grid.
    s
        Active scattering matrix, shape ``(F, S, P, P)``: every cell driven alike with the
        phasing of that beam. ``s[..., j, i]`` is the wave leaving port ``j`` when port ``i``
        is driven.
    g_theta, g_phi
        Embedded element pattern in the scan direction for each driven port, shape
        ``(F, S, P)``. The squared magnitude is the realized gain. Phase refers to the origin
        of the unit cell.
    grating, backward
        Fraction of the incident power in grating lobes, and in waves below an array without a
        ground plane, shape ``(F, S, P)``.
    polarization, port_positions
        Azimuth in radians of each port's co-polar field, shape ``(P,)``; and ``(x, y)`` of
        each port in metres, shape ``(P, 2)``.
    mesh, harmonics
        The mesh, and the number of Floquet harmonics summed on it.
    mesh_error
        Largest change in ``s`` when the mesh was refined at the corners of the sweep, or NaN
        when that was not checked.
    """

    frequency: FloatArray
    theta: FloatArray
    phi: FloatArray
    s: ComplexArray
    g_theta: ComplexArray
    g_phi: ComplexArray
    grating: FloatArray
    backward: FloatArray
    z0: float
    port_names: tuple[str, ...]
    polarization: FloatArray
    port_positions: FloatArray
    lattice: Lattice
    mesh: Mesh
    harmonics: int
    mesh_error: float = math.nan

    @property
    def z(self) -> ComplexArray:
        """Active impedance matrix in ohms, shape ``(F, S, P, P)``."""
        one = np.eye(len(self.port_names))
        return np.asarray(self.z0 * np.linalg.solve(one - self.s, one + self.s))

    @property
    def active_reflection(self) -> ComplexArray:
        """Reflection at each driven port with the others terminated, shape ``(F, S, P)``."""
        return np.asarray(np.einsum("...ii->...i", self.s))

    @property
    def active_vswr(self) -> FloatArray:
        """Active VSWR of each port, infinite where everything is reflected."""
        g = np.abs(self.active_reflection)
        with np.errstate(divide="ignore"):
            return np.where(g < 1, (1 + g) / np.where(g < 1, 1 - g, 1), np.inf)

    @property
    def rejected(self) -> FloatArray:
        """Fraction of incident power that returns to any port, coupling included."""
        return np.asarray(np.sum(np.abs(self.s) ** 2, axis=-2))

    @property
    def mismatch(self) -> FloatArray:
        """Square root of :attr:`rejected`: the active reflection with coupling counted in."""
        return np.asarray(np.sqrt(self.rejected))

    @property
    def isolation_db(self) -> FloatArray:
        """Largest coupling from each driven port into another, in dB; ``-inf`` for one port."""
        off = np.abs(self.s) * (1 - np.eye(len(self.port_names)))
        with np.errstate(divide="ignore"):
            return np.asarray(20 * np.log10(off.max(axis=-2)))

    @property
    def aperture_gain(self) -> FloatArray:
        """Gain of a perfect element, ``4 pi A cos(theta) / wavelength^2``, shape ``(F, S)``."""
        k = 4 * np.pi * self.lattice.area * (self.frequency / C0) ** 2
        return np.outer(k, np.cos(self.theta))

    @property
    def realized_gain(self) -> FloatArray:
        """Realized gain of the embedded element in both polarizations, linear."""
        return np.asarray(np.abs(self.g_theta) ** 2 + np.abs(self.g_phi) ** 2)

    @property
    def efficiency(self) -> FloatArray:
        """Fraction of the incident power that ends up in the main beam."""
        return np.asarray(self.realized_gain / self.aperture_gain[..., None])

    @property
    def absorbed(self) -> FloatArray:
        """Fraction of incident power lost in the materials."""
        return np.asarray(1 - self.rejected - self.efficiency - self.grating - self.backward)

    @property
    def co_cross(self) -> tuple[ComplexArray, ComplexArray]:
        """Ludwig-3 co- and cross-polar parts of the embedded pattern for each port."""
        angle = self.phi[None, :, None] - self.polarization
        c, s = np.cos(angle), np.sin(angle)
        return self.g_theta * c - self.g_phi * s, self.g_theta * s + self.g_phi * c

    @property
    def cross_pol_db(self) -> FloatArray:
        """Cross-polar level relative to co-polar with one port driven, in dB.

        NaN where the port radiates nothing.
        """
        co, cross = self.co_cross
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(20 * np.log10(np.abs(cross) / np.abs(co)))

    @property
    def intrinsic_cross_pol_db(self) -> FloatArray:
        """Cross-polar level of a port pair in its own best basis, in dB, shape ``(F, S)``.

        This is the inverse of the intrinsic cross-polarization ratio of Carozzi and Woan,
        IEEE TAP 59(6), 2011. It does not change if the two ports are recombined by a lossless
        network. Weighting both ports still gives any pure polarization; the closer this is
        to 0 dB, the more unequal those weights are and the more their errors matter. It
        needs two ports, and is NaN where neither radiates.
        """
        if len(self.port_names) != 2:
            raise ValueError("intrinsic cross-polarization needs a dual-polarized cell")
        jones = np.stack([self.g_theta, self.g_phi], axis=-2)
        big, small = np.moveaxis(np.linalg.svd(jones, compute_uv=False), -1, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(20 * np.log10((big - small) / (big + small)))

    def save(self, path: str | Path) -> Path:
        """Write everything to one NumPy ``.npz`` file."""
        out = Path(path)
        out = out if out.suffix == ".npz" else out.with_name(out.name + ".npz")
        header = {
            "format": _FORMAT,
            "z0": self.z0,
            "port_names": self.port_names,
            "lattice": [self.lattice.dx, self.lattice.dy, self.lattice.skew],
            "mesh": [self.mesh.along, self.mesh.across, self.mesh.harmonics],
            "harmonics": self.harmonics,
            "mesh_error": None if math.isnan(self.mesh_error) else self.mesh_error,
        }
        arrays: dict[str, Any] = {name: getattr(self, name) for name in _ARRAYS}
        np.savez_compressed(out, header=np.array(json.dumps(header)), **arrays)
        return out

    @classmethod
    def load(cls, path: str | Path) -> ScanResult:
        """Read a file written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as data:
            header = json.loads(str(data["header"]))
            if header["format"] != _FORMAT:
                raise ValueError(f"unsupported file format {header['format']}")
            arrays = {name: data[name] for name in _ARRAYS}
        error = header["mesh_error"]
        return cls(
            **arrays,
            z0=header["z0"],
            port_names=tuple(header["port_names"]),
            lattice=Lattice(*header["lattice"]),
            mesh=Mesh(*header["mesh"]),
            harmonics=header["harmonics"],
            mesh_error=math.nan if error is None else error,
        )


_ARRAYS = (
    "frequency",
    "theta",
    "phi",
    "s",
    "g_theta",
    "g_phi",
    "grating",
    "backward",
    "polarization",
    "port_positions",
)


def scattering(z: ComplexArray, z0: float) -> ComplexArray:
    """Scattering matrix of an impedance matrix with the same real ``z0`` at every port."""
    one = np.eye(len(z))
    return np.asarray(np.linalg.solve((z + z0 * one).T, (z - z0 * one).T).T)


def check_frequencies(frequencies: ArrayLike) -> FloatArray:
    """Frequencies as an increasing array in Hz, refusing values that look like GHz."""
    f = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    if f.ndim != 1 or f.size == 0 or not np.all(np.isfinite(f)):
        raise ValueError("frequencies must be a non-empty list of finite numbers")
    if np.any(f < 1e6):
        raise ValueError(f"frequencies are in Hz; {f.min():g} Hz is too low. Did you mean GHz?")
    if np.any(np.diff(f) <= 0):
        raise ValueError("frequencies must be strictly increasing")
    return f


def check_impedance(z0: float) -> float:
    """A feed impedance as a plain positive number of ohms."""
    z0 = float(z0)
    if not (math.isfinite(z0) and z0 > 0):
        raise ValueError(f"z0 must be positive, got {z0}")
    return z0


def sweep(
    cell: UnitCell,
    frequencies: ArrayLike,
    scan: ScanVolume | tuple[ArrayLike, ArrayLike] | None = None,
    z0: float = 50.0,
    mesh: Mesh | None = None,
    check_mesh: bool = True,
    max_mesh_error: float = 0.03,
) -> ScanResult:
    """Solve an infinite array over ``frequencies`` in Hz and a scan volume.

    ``scan`` is a :class:`ScanVolume`, or a pair of equal-length lists ``(theta, phi)`` in
    radians. ``z0`` is the feed impedance in ohms.

    With ``check_mesh`` the corners of the sweep are solved again on a finer mesh: the lowest
    and highest frequency, at the smallest scan angle and at the largest one in each plane.
    The largest change is stored as ``mesh_error``, and a warning is given above
    ``max_mesh_error``. It is the change over one refinement, not a bound on the error.
    """
    z0 = check_impedance(z0)
    f = check_frequencies(frequencies)
    if scan is None:
        scan = ScanVolume()
    if isinstance(scan, ScanVolume):
        theta, phi = scan.points()
    else:
        theta, phi = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in scan)
        if theta.shape != phi.shape or theta.ndim != 1:
            raise ValueError("theta and phi must be lists of equal length")
        if theta.size == 0:
            raise ValueError("a sweep needs at least one scan direction")
    if not np.all(np.isfinite(phi)):
        raise ValueError("scan azimuths must be finite; phi is in radians")
    if not np.all((theta >= 0) & (theta <= np.radians(89.01))):
        raise ValueError("scan angles must lie from 0 to 89 degrees; theta is in radians")
    check_scale(cell, float(f[-1]))
    solver = Solver(cell, mesh)
    ports = cell.ports
    shape = (f.size, theta.size, len(ports))
    s = np.empty((*shape, len(ports)), dtype=np.complex128)
    g_theta, g_phi = np.empty(shape, dtype=np.complex128), np.empty(shape, dtype=np.complex128)
    grating, backward = np.zeros(shape), np.zeros(shape)
    for a, fa in enumerate(f):
        for b, (t, p) in enumerate(zip(theta, phi, strict=True)):
            solution = solver.solve(float(fa), Lattice.scan_wavevector(float(fa), t, p))
            s[a, b] = scattering(solution.z, z0)
            beam = _beam(solution, s[a, b], z0, float(fa), t, p, cell.lattice)
            g_theta[a, b], g_phi[a, b], grating[a, b], backward[a, b] = beam
            harmonics = solution.harmonics
    error = math.nan
    if check_mesh:
        fine = Solver(cell, solver.mesh.refined())
        planes = [np.flatnonzero(phi == p) for p in np.unique(phi[theta > 0])]
        edges = [int(plane[np.argmax(theta[plane])]) for plane in planes]
        if len(edges) > 4:  # a pattern grid, not a few planes
            edges = [int(np.argmax(theta))]
        corners = {(a, b) for a in (0, f.size - 1) for b in (int(np.argmin(theta)), *edges)}
        error = 0.0
        for a, b in corners:
            kt = Lattice.scan_wavevector(float(f[a]), theta[b], phi[b])
            change = scattering(fine.solve(float(f[a]), kt).z, z0) - s[a, b]
            error = max(error, float(np.abs(change).max()))
        if error > max_mesh_error:
            warnings.warn(
                f"refining the mesh changed S by {error:.3f}, above {max_mesh_error:.3f}; pass a "
                "finer mesh or treat the result as approximate",
                stacklevel=2,
            )
    names = tuple(p.name for p in ports)
    return ScanResult(
        f, theta, phi, s, g_theta, g_phi, grating, backward, z0, names,
        np.array(cell.polarization),
        np.array([(p.x, p.y) for p in ports]), cell.lattice, solver.mesh, harmonics, error,
    )  # fmt: skip


def check_scale(cell: UnitCell, frequency: float) -> None:
    """Refuse lengths that were not given in metres, and warn where the patch model ends."""
    wavelength = C0 / frequency
    spacing = max(cell.lattice.dx, cell.lattice.dy) / wavelength
    if spacing > 20:
        raise ValueError(f"the lattice spacing is {spacing:.0f} wavelengths; lengths are in metres")
    for sheet in cell.stack.sheets.values():
        host = max(complex(e).real for e in (sheet.eps_below, sheet.eps_above))
        inside = wavelength / math.sqrt(host)
        if sheet.period > inside / 4:
            warnings.warn(
                f"the patches repeat every {sheet.period / inside:.2f} wavelengths at the top "
                "frequency; the artificial-dielectric model holds up to about a quarter",
                stacklevel=3,
            )
            break


def _beam(
    solution: PointSolution,
    s: ComplexArray,
    z0: float,
    frequency: float,
    theta: float,
    phi: float,
    lattice: Lattice,
) -> Sequence[np.ndarray]:
    """Embedded pattern, grating-lobe and backward power for a unit wave into each port."""
    current = (np.eye(len(s)) - s) / math.sqrt(z0)
    g = np.zeros((2, len(s)), dtype=np.complex128)
    grating, backward = np.zeros(len(s)), np.zeros(len(s))
    for wave in solution.waves:
        if wave.harmonic == (0, 0) and wave.upward:
            ex, ey = wave.field @ current
            c, d = math.cos(phi), math.sin(phi)
            scale = lattice.area * math.cos(theta) * frequency / C0 * math.sqrt(4 * np.pi / ETA0)
            g[0] = 1j * scale * (c * ex + d * ey) / math.cos(theta)
            g[1] = 1j * scale * (c * ey - d * ex)
            continue
        power = 2 * np.einsum("ip,ij,jp->p", current.conj(), wave.power, current).real
        if wave.upward:
            grating += power
        else:
            backward += power
    return g[0], g[1], grating, backward
