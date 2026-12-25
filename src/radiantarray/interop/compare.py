"""Compare a sweep with active S-parameters from a commercial solver or a measurement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from radiantarray.constants import ComplexArray, FloatArray
from radiantarray.results import ScanResult, check_frequencies


@dataclass(frozen=True)
class Comparison:
    """Difference ``ours - reference`` at each frequency of the sweep inside the reference band.

    ``difference`` has shape ``(frequencies, ports, ports)``.
    """

    frequency: FloatArray
    difference: ComplexArray

    @property
    def worst(self) -> float:
        """Largest magnitude of the difference."""
        return float(np.abs(self.difference).max())

    @property
    def rms(self) -> float:
        """Root-mean-square magnitude of the difference."""
        return float(np.sqrt(np.mean(np.abs(self.difference) ** 2)))


def compare(
    result: ScanResult,
    theta: float,
    phi: float,
    frequencies: ArrayLike,
    s: ArrayLike,
    z0: float,
) -> Comparison:
    """Compare one scan direction, in radians, with a reference active S-matrix.

    ``s`` has shape ``(frequencies, ports, ports)``, or ``(frequencies,)`` for one port, in the
    port order of ``result.port_names``: what CST or HFSS gives for the feed ports of a unit
    cell with phase-shift boundaries at that angle. It is interpolated linearly in frequency.
    Read a Touchstone file with ``phased_array.read_touchstone``. The reference impedance has
    to match, and so does the feed: a port at the end of a balun or line is a different plane.
    """
    f = check_frequencies(frequencies)
    ports = len(result.port_names)
    data = np.asarray(s, dtype=np.complex128)
    data = data[:, None, None] if data.ndim == 1 else data
    if data.shape != (f.size, ports, ports):
        raise ValueError(f"s must have shape {(f.size, ports, ports)}, got {data.shape}")
    if not np.isclose(z0, result.z0):
        raise ValueError(f"the reference uses {z0} ohm and the sweep {result.z0} ohm")
    broadside = np.isclose(result.theta, 0) & np.isclose(theta, 0)
    turn = np.isclose(np.angle(np.exp(1j * (result.phi - phi))), 0, atol=1e-6)
    match = np.flatnonzero(np.isclose(result.theta, theta, atol=1e-6) & (turn | broadside))
    if match.size == 0:
        raise ValueError("the sweep does not contain that scan direction")
    inside = (result.frequency >= f[0]) & (result.frequency <= f[-1])
    if not inside.any():
        raise ValueError("the sweep and the reference share no frequencies")
    x = result.frequency[inside]
    flat = data.reshape(f.size, -1)
    reference = np.stack([np.interp(x, f, column) for column in flat.T], axis=1)
    difference = result.s[inside, match[0]] - reference.reshape(-1, ports, ports)
    return Comparison(x, difference)
