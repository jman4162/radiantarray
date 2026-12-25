"""Physical constants in SI units."""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

C0: Final = 299_792_458.0
"""Speed of light, m/s."""

ETA0: Final = 376.730313668
"""Impedance of free space, ohm."""

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def wavenumber(frequency: float) -> float:
    """Free-space wavenumber in rad/m for ``frequency`` in Hz."""
    return 2 * np.pi * frequency / C0
