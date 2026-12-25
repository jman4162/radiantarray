"""Array lattices and their Floquet harmonics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from radiantarray.constants import C0, FloatArray, wavenumber


@dataclass(frozen=True)
class Lattice:
    """A planar lattice with primitive vectors ``(dx, 0)`` and ``(skew, dy)``, in metres.

    ``skew = 0`` is rectangular. ``skew = dx / 2`` staggers alternate rows, which is a
    triangular lattice; it is equilateral when ``dy = dx * sqrt(3) / 2``.
    """

    dx: float
    dy: float
    skew: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.dx) and math.isfinite(self.dy) and math.isfinite(self.skew)):
            raise ValueError("lattice dimensions must be finite")
        if self.dx <= 0 or self.dy <= 0:
            raise ValueError(f"lattice spacings must be positive, got {self.dx} and {self.dy}")
        if abs(self.skew) > self.dx:
            same = math.remainder(self.skew, self.dx)
            raise ValueError(
                f"the skew {self.skew:g} m is larger than dx; {same:g} m gives the same lattice"
            )

    @property
    def area(self) -> float:
        """Unit-cell area in square metres."""
        return self.dx * self.dy

    @property
    def reciprocal(self) -> FloatArray:
        """Rows are the reciprocal vectors b1 and b2 in rad/m, with ``a_i . b_j = 2 pi delta``."""
        inverse = [[1 / self.dx, -self.skew / (self.dx * self.dy)], [0.0, 1 / self.dy]]
        return np.asarray(2 * np.pi * np.array(inverse), dtype=np.float64)

    def positions(self, p: FloatArray, q: FloatArray) -> FloatArray:
        """Element positions ``p a1 + q a2``, shape ``(..., 2)``."""
        return np.stack([p * self.dx + q * self.skew, q * self.dy], axis=-1)

    @staticmethod
    def scan_wavevector(frequency: float, theta: float, phi: float) -> FloatArray:
        """Transverse wavevector of a beam toward ``(theta, phi)`` in radians."""
        k = wavenumber(frequency) * math.sin(theta)
        return np.array([k * math.cos(phi), k * math.sin(phi)])

    def grating_lobe_onset(self, theta: float) -> float:
        """Lowest frequency in Hz at which a grating lobe appears for scan out to ``theta``.

        Every azimuth is considered. ``theta`` is in radians.
        """
        n = np.arange(-3, 4)
        m1, m2 = np.meshgrid(n, n, indexing="ij")
        g = m1[..., None] * self.reciprocal[0] + m2[..., None] * self.reciprocal[1]
        length = np.linalg.norm(g, axis=-1)
        shortest = float(np.min(length[length > 0]))
        return shortest * C0 / (2 * np.pi * (1 + math.sin(theta)))
