"""Scan volumes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from radiantarray.constants import FloatArray


@dataclass(frozen=True)
class ScanVolume:
    """A cone of beam directions sampled in at least the E-, D- and H-planes.

    ``theta_max_deg`` is the edge of the cone and ``theta_steps`` the number of non-zero scan
    angles in each plane. The planes at 0, 45 and 90 degrees are always present: 45 degrees is
    where cross-polarization is worst. ``extra_phi_deg`` adds planes. Cells without mirror
    symmetry need 135 degrees as well.
    """

    theta_max_deg: float = 60.0
    theta_steps: int = 3
    extra_phi_deg: Sequence[float] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra_phi_deg", tuple(self.extra_phi_deg))
        if not 0 <= self.theta_max_deg <= 89:
            raise ValueError(
                f"the scan limit must be from 0 to 89 degrees, got {self.theta_max_deg}; an "
                "infinite array radiates nothing at endfire"
            )
        if not all(math.isfinite(phi) for phi in self.extra_phi_deg):
            raise ValueError(f"extra scan planes must be finite, got {self.extra_phi_deg}")
        if self.theta_steps < 1:
            raise ValueError("a scan volume needs at least one step")

    @property
    def planes_deg(self) -> tuple[float, ...]:
        """Azimuths of the scan planes, in degrees."""
        return tuple(sorted({0.0, 45.0, 90.0, *(float(p) for p in self.extra_phi_deg)}))

    def points(self) -> tuple[FloatArray, FloatArray]:
        """Broadside followed by every other ``(theta, phi)``, in radians."""
        if self.theta_max_deg == 0:
            return np.zeros(1), np.zeros(1)
        steps = np.linspace(0, self.theta_max_deg, self.theta_steps + 1)[1:]
        pairs = [(0.0, 0.0)] + [(t, p) for p in self.planes_deg for t in steps]
        theta, phi = np.radians(np.array(pairs)).T
        return theta, phi

    def dense(self, step_deg: float = 1.0) -> ScanVolume:
        """The same cone sampled every ``step_deg`` degrees, for checking a finished design."""
        if not step_deg > 0:
            raise ValueError(f"the step must be positive, got {step_deg}")
        steps = max(self.theta_steps, int(np.ceil(self.theta_max_deg / step_deg)))
        return ScanVolume(self.theta_max_deg, steps, self.extra_phi_deg)
