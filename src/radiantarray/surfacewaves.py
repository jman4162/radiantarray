"""Surface waves of a layer stack and the scan angles at which they can cause blindness.

A scan blindness is expected where the transverse wavevector of a Floquet harmonic equals
the propagation constant of a guided wave (Pozar and Schaubert, IEEE TAP 32(6), 1984). This
ignores how the metal loads the wave. For thin elements the angle is good to about a degree;
with wide or tightly coupled ones it can be 10 degrees off, most often towards broadside in the
E-plane and away from it in the H-plane. It serves as a warning, and the solver gives the actual
reflection.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from radiantarray.constants import ETA0, wavenumber
from radiantarray.lattice import Lattice
from radiantarray.stack import Stack


@dataclass(frozen=True)
class SurfaceWave:
    """A guided wave: ``kind`` is ``"TM"`` or ``"TE"`` and ``beta`` is its index beta / k0."""

    kind: str
    beta: float


@dataclass(frozen=True)
class BlindAngle:
    """A scan angle ``theta`` (radians) at which ``wave`` couples to Floquet ``harmonic``."""

    theta: float
    harmonic: tuple[int, int]
    wave: SurfaceWave


def surface_wave_modes(
    stack: Stack, frequency: float, base: int = 0, lid: int | None = None
) -> list[SurfaceWave]:
    """Waves guided between interface ``base`` and the air above, slower than light in air.

    ``base = 0`` uses the stack's own ground plane or lower half space. A larger ``base``
    treats that interface as a conductor, which is how the upper side of a slot plane looks.
    ``lid`` closes the top with a conductor at that interface, which gives the parallel-plate
    waves below a slot plane; these cannot leak and may also be faster than light. Dielectric
    loss is ignored. The slowest wave comes last. Two waves of one kind with nearly the same
    speed, as in two equal slabs far apart, can be missed together.
    """
    k0 = wavenumber(frequency)
    grounded = stack.ground or base > 0
    layers = stack.layers[base:lid]
    if not layers:
        return []
    indices = [layer.eps_r for layer in layers]
    lowest = base if grounded else base - 1  # a conductor at the base shorts a sheet on it
    for i, sheet in stack.sheets.items():
        if lowest < i <= base + len(layers):
            spacing = min(s for s in (sheet.below, sheet.above, sheet.period) if s is not None)
            host = max(complex(e).real for e in (sheet.eps_below, sheet.eps_above))
            indices.append(host + sheet.polarizabilities[0].real / spacing)
    top = math.sqrt(max(indices))
    if lid is None and top <= 1 + 1e-9:
        return []

    def residual(beta: float, kind: str) -> float:
        """Zero on a guided wave; real and free of poles where it is evaluated."""
        alpha = k0 * math.sqrt(max(beta**2 - 1, 0.0))
        if grounded:
            u, i = 0.0, 1.0
        elif kind == "TM":
            u, i = alpha / k0, -1 / ETA0
        else:
            u, i = 1.0, alpha / (k0 * ETA0)
        kr2 = np.array([(beta * k0) ** 2])
        if not grounded and base in stack.sheets:
            i -= float(stack.sheets[base].admittance(k0, kr2, kind)[0].imag) * u
        for n, layer in enumerate(layers):
            square = k0**2 * (layer.eps_r - beta**2)
            d = layer.thickness
            root = math.sqrt(abs(square))
            if square >= 0:
                cosine, over = math.cos(root * d), d * float(np.sinc(root * d / math.pi))
            else:
                # Divided by exp(root * d), which moves no zero and cannot overflow.
                cosine = (1 + math.exp(-2 * root * d)) / 2
                over = -math.expm1(-2 * root * d) / (2 * root)
            if kind == "TM":
                z = square * over * ETA0 / (k0 * layer.eps_r)
                y = k0 * layer.eps_r * over / ETA0
            else:
                z, y = k0 * ETA0 * over, square * over / (k0 * ETA0)
            u, i = u * cosine + z * i, i * cosine - y * u
            sheet = stack.sheets.get(base + n + 1)
            if sheet is not None:
                i -= float(sheet.admittance(k0, kr2, kind)[0].imag) * u
        if lid is not None:
            return u
        if kind == "TM":
            return alpha * i / k0 - u / ETA0
        return i + alpha * u / (k0 * ETA0)

    found = []
    # A little past the largest index, where the wave between plates with one filling sits.
    if lid is None:
        grid = 1 + (1.001 * top - 1) * np.linspace(1e-9, 1, 2001) ** 2
    else:
        grid = 1.001 * top * np.linspace(1e-9, 1, 2001)
    for kind in ("TM", "TE"):
        values = [residual(float(b), kind) for b in grid]
        for a, b, fa, fb in zip(grid[:-1], grid[1:], values[:-1], values[1:], strict=True):
            if fa * fb < 0:  # not <= 0: the light line itself is a zero, but no guided wave
                found.append(SurfaceWave(kind, float(brentq(residual, a, b, args=(kind,)))))
    return sorted(found, key=lambda wave: wave.beta)


def blind_angles(
    waves: Sequence[SurfaceWave],
    lattice: Lattice,
    frequency: float,
    phi: float,
    polarization: float | None = None,
) -> list[BlindAngle]:
    """Scan angles in the ``phi`` plane where one of ``waves`` can blind the array.

    Take ``waves`` from :meth:`radiantarray.UnitCell.guided_waves`. ``polarization`` is the
    azimuth of the element's co-polar electric field in radians. When given, harmonics that
    this polarization cannot excite are left out: a TM wave needs a field component along its
    direction of travel and a TE wave one across it.
    """
    k0 = wavenumber(frequency)
    direction = np.array([math.cos(phi), math.sin(phi)])
    b = lattice.reciprocal / k0
    found = []
    for wave in waves:
        reach = math.ceil((1 + wave.beta) * k0 * max(lattice.dx, lattice.dy) / math.pi) + 1
        for m in range(-reach, reach + 1):
            for n in range(-reach, reach + 1):
                g = m * b[0] + n * b[1]
                along = float(direction @ g)
                root = along**2 - float(g @ g) + wave.beta**2
                if root < 0:
                    continue
                for s in {-along - math.sqrt(root), -along + math.sqrt(root)}:
                    if not 0 <= s <= 1:
                        continue
                    if polarization is not None:
                        k = s * direction + g
                        e = np.array([math.cos(polarization), math.sin(polarization)])
                        part = k @ e if wave.kind == "TM" else k[0] * e[1] - k[1] * e[0]
                        if abs(part) < 1e-6 * wave.beta:
                            continue
                    found.append(BlindAngle(math.asin(s), (m, n), wave))
    return sorted(found, key=lambda angle: angle.theta)
