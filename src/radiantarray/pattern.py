"""Embedded element patterns over a grid of directions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from radiantarray.constants import ComplexArray, FloatArray, wavenumber
from radiantarray.geometry import UnitCell
from radiantarray.results import check_frequencies, check_impedance, sweep
from radiantarray.solver import Mesh

_ENDFIRE_DEG = 89.0


@dataclass(frozen=True)
class ElementPattern:
    """Far field of one driven element with every other port in the array terminated.

    ``g_theta`` and ``g_phi`` have shape ``(theta, phi, ports)``; the sum of their squared
    magnitudes is the realized gain. Angles are in degrees and ``phi_deg`` covers a full
    turn, both ends included. Phase refers to the origin of the unit cell, and
    ``port_positions`` has the ``(x, y)`` of each port in metres.

    The pattern belongs to an element deep inside a large array. Within a degree of endfire,
    where an infinite array radiates nothing, the field is set to zero.
    """

    frequency: float
    theta_deg: FloatArray
    phi_deg: FloatArray
    g_theta: ComplexArray
    g_phi: ComplexArray
    z0: float
    port_names: tuple[str, ...]
    polarization: FloatArray
    port_positions: FloatArray

    @property
    def at_ports(self) -> tuple[ComplexArray, ComplexArray]:
        """``g_theta`` and ``g_phi`` with phase referred to each port's own position.

        Array-factor codes that add the phase of every element position expect this.
        """
        k = wavenumber(self.frequency) * np.sin(np.radians(self.theta_deg))[:, None, None]
        phi = np.radians(self.phi_deg)[None, :, None]
        x, y = self.port_positions.T
        shift = np.exp(-1j * k * (np.cos(phi) * x + np.sin(phi) * y))
        return self.g_theta * shift, self.g_phi * shift

    @property
    def realized_gain(self) -> FloatArray:
        """Realized gain in both polarizations together, linear."""
        return np.asarray(np.abs(self.g_theta) ** 2 + np.abs(self.g_phi) ** 2)

    @property
    def radiated_fraction(self) -> FloatArray:
        """Fraction of the incident power radiated into the grid of directions, per port."""
        theta = np.radians(self.theta_deg)
        over_phi = np.trapezoid(self.realized_gain, np.radians(self.phi_deg), axis=1)
        inner = over_phi * np.sin(theta)[:, None]
        return np.asarray(np.trapezoid(inner, theta, axis=0) / (4 * np.pi))


def element_pattern(
    cell: UnitCell,
    frequency: float,
    theta_deg: ArrayLike | None = None,
    phi_deg: ArrayLike | None = None,
    z0: float = 50.0,
    mesh: Mesh | None = None,
) -> ElementPattern:
    """Embedded pattern of each port, found from the array gain in every direction.

    The default grid is 5 degrees in theta, from 0 to 90, and 15 degrees in phi. Each
    direction is one solution.
    """
    f, z0 = float(check_frequencies(frequency)[0]), check_impedance(z0)
    theta = np.arange(0, 91, 5.0) if theta_deg is None else np.asarray(theta_deg, float)
    phi = np.arange(0, 361, 15.0) if phi_deg is None else np.asarray(phi_deg, float)
    inside = np.all((theta >= 0) & (theta <= 90)) and np.all(np.diff(theta) > 0)
    if theta.ndim != 1 or theta.size == 0 or not inside:
        raise ValueError("theta_deg must increase within 0 to 90 degrees")
    if phi.ndim != 1 or not np.all(np.diff(phi) > 0) or not np.isclose(np.ptp(phi), 360):
        raise ValueError("phi_deg must increase over one full turn, both ends included")
    lit = theta <= _ENDFIRE_DEG
    t, p = np.meshgrid(np.radians(theta[lit]), np.radians(phi[:-1]), indexing="ij")
    ports = cell.ports
    fields = np.zeros((2, theta.size, phi.size, len(ports)), dtype=np.complex128)
    if t.size:
        scan = sweep(cell, f, (t.ravel(), p.ravel()), z0, mesh, check_mesh=False)
        for out, values in zip(fields, (scan.g_theta[0], scan.g_phi[0]), strict=True):
            out[lit, :-1] = values.reshape(*t.shape, -1)
            out[:, -1] = out[:, 0]
    return ElementPattern(
        f, theta, phi, fields[0], fields[1], z0, tuple(port.name for port in ports),
        np.array(cell.polarization), np.array([(port.x, port.y) for port in ports]),
    )  # fmt: skip
