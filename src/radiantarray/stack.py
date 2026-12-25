"""Layered media: the TE and TM transmission lines seen by each Floquet harmonic."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.special import jv

from radiantarray.constants import ETA0, ComplexArray, FloatArray

_CUTOFF = 14.0
"""Nepers of one-way decay beyond which a harmonic no longer sees the next interface.

The round trip then changes an admittance by less than ``exp(-28)``, about 7e-13.
"""


@dataclass(frozen=True)
class Layer:
    """A homogeneous dielectric layer: thickness in metres, permittivity and loss tangent."""

    thickness: float
    eps_r: float = 1.0
    tan_d: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.thickness) and self.thickness > 0):
            raise ValueError(f"layer thickness must be positive, got {self.thickness}")
        if not (math.isfinite(self.eps_r) and self.eps_r >= 1):
            raise ValueError(f"relative permittivity must be at least 1, got {self.eps_r}")
        if not (math.isfinite(self.tan_d) and self.tan_d >= 0):
            raise ValueError(f"loss tangent must not be negative, got {self.tan_d}")

    @property
    def permittivity(self) -> complex:
        """Complex relative permittivity for ``exp(+j w t)``."""
        return self.eps_r * (1 - 1j * self.tan_d)


@dataclass(frozen=True)
class PatchSheet:
    """One sheet of an artificial dielectric: square patches on a period small against wavelength.

    ``eps_below`` and ``eps_above`` are the relative permittivities it touches, complex when
    lossy. ``below`` and ``above`` are the distances to identical neighbouring sheets, or
    ``None`` where there is none. See :mod:`radiantarray.adl` for the model and its limits.
    """

    period: float
    gap: float
    eps_below: complex = 1.0
    eps_above: complex = 1.0
    below: float | None = None
    above: float | None = None

    def __post_init__(self) -> None:
        if not 0 < self.gap < self.period < math.inf:
            raise ValueError("the gap between patches must be positive and less than the period")
        if min(self.gap, self.period - self.gap) < 0.01 * self.period:
            raise ValueError("gaps and patches below 1 percent of the period are not resolved")
        for spacing in (self.below, self.above):
            if spacing is not None and not 0 < spacing < math.inf:
                raise ValueError("sheet spacings must be positive")
        for eps in map(complex, (self.eps_below, self.eps_above)):
            if not (1 <= eps.real < math.inf and -math.inf < eps.imag <= 0):
                raise ValueError(f"relative permittivity must be at least 1 and passive, got {eps}")

    def flipped(self) -> PatchSheet:
        """The same sheet seen upside down."""
        return PatchSheet(
            self.period, self.gap, self.eps_above, self.eps_below, self.above, self.below
        )

    @cached_property
    def polarizabilities(self) -> tuple[complex, float]:
        """Electric and normal magnetic polarizability per unit area, in metres.

        The first is the admittance at normal incidence divided by ``1j * k0 / ETA0``, complex
        when the material around the patches is lossy. The second is the diamagnetic response
        of currents circulating on the patches.
        """
        return _patch_polarizabilities(self)

    def admittance(self, k0: float, kr2: FloatArray, polarization: str) -> ComplexArray:
        """Shunt admittance seen by a ``"TM"`` or ``"TE"`` wave, in siemens."""
        electric, magnetic = self.polarizabilities
        if polarization == "TM":
            return np.full(kr2.shape, 1j * k0 * electric / ETA0, dtype=np.complex128)
        return np.asarray(1j * (k0 * electric - magnetic * kr2 / k0) / ETA0, dtype=np.complex128)


def _patch_polarizabilities(
    sheet: PatchSheet, terms: int = 5, reach: float = 12.0
) -> tuple[complex, float]:
    """Solve the two static problems of a square-patch grid.

    Charge and circulating current are expanded in Chebyshev polynomials with the right edge
    behaviour, whose Fourier transforms are Bessel functions. Identical neighbouring sheets
    are at the same potential, so the field between two of them is that of a wall midway.
    """
    side = sheet.period - sheet.gap
    m = np.arange(math.ceil(reach * sheet.period / min(sheet.gap, side)) + 1)
    k = 2 * np.pi * m / sheet.period
    kr = np.hypot(k[:, None], k[None, :])
    copies = np.where(m == 0, 1.0, 2.0)
    copies = np.outer(copies, copies) / sheet.period**2
    copies[0, 0] = 0.0  # the uniform part is the applied field
    kr[0, 0] = 1.0
    wall_below, wall_above = (
        np.ones_like(kr) if d is None else np.tanh(kr * d / 2) for d in (sheet.below, sheet.above)
    )
    x = k * side / 2
    order = np.arange(terms)[:, None]
    odd, even = jv(2 * order + 1, x), jv(2 * order, x)
    loop = (2 * order + 1) * odd / np.where(x == 0, 1.0, x)
    loop[0, 0] = 0.5

    def response(
        f: FloatArray, g: FloatArray, weight: FloatArray | ComplexArray, moment: float
    ) -> complex:
        basis = np.einsum("im,jn->ijmn", f, g).reshape(terms**2, -1)
        system = (basis * (weight * copies).ravel()) @ basis.T
        source = np.zeros(terms**2)
        source[0] = moment
        return complex(source @ np.linalg.solve(system, source)) / sheet.period**2

    stiffness = kr * (sheet.eps_below * wall_below + sheet.eps_above * wall_above)
    electric = response(odd, even, 1 / stiffness, side / 4)
    magnetic = response(loop, loop, kr / (wall_below + wall_above), 0.25)
    return electric, magnetic.real


@dataclass(frozen=True)
class Look:
    """What a sheet sees on one side, for each harmonic.

    ``admittance`` is the input admittance. ``ratios[i]`` is the voltage at the ``i``-th
    interface away from the sheet divided by the voltage at the sheet.
    """

    admittance: ComplexArray
    ratios: tuple[ComplexArray, ...]


@dataclass(frozen=True)
class Stack:
    """Dielectric layers listed from the bottom up, with air above.

    Interface ``i`` is the bottom of layer ``i``; interface ``len(layers)`` is the top
    surface. With ``ground`` the stack stands on a perfect conductor at interface 0,
    otherwise there is air below. ``sheets`` places artificial-dielectric sheets at interfaces.
    """

    layers: Sequence[Layer]
    ground: bool = True
    sheets: Mapping[int, PatchSheet] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers", tuple(self.layers))
        object.__setattr__(self, "sheets", dict(self.sheets))
        for i in self.sheets:
            if not 0 <= i <= len(self.layers) or (i == 0 and self.ground):
                raise ValueError(f"no free interface {i} to hold an artificial-dielectric sheet")

    @property
    def height(self) -> float:
        """Total thickness in metres."""
        return sum(layer.thickness for layer in self.layers)

    @property
    def lossless(self) -> bool:
        """Whether every layer is free of loss."""
        return all(layer.tan_d == 0 for layer in self.layers)

    def look(self, k0: float, kr2: FloatArray, interface: int, up: bool, pol: str) -> Look:
        """Input admittance and voltage ratios seen from ``interface`` on one side.

        ``kr2`` is the squared transverse wavenumber of each harmonic, one-dimensional, and
        ``pol`` is ``"TM"`` or ``"TE"``. A sheet at ``interface`` itself is not included.
        """
        count = len(self.layers) - interface if up else interface
        order = [interface + i if up else interface - 1 - i for i in range(count)]
        # Walk outward, keeping only harmonics that still reach the next interface.
        reach = [np.arange(kr2.size)]
        decay = np.zeros(kr2.size)
        waves: list[tuple[ComplexArray, ComplexArray]] = []
        for i in order:
            index = reach[-1]
            layer = self.layers[i]
            kz = _kz(layer.permittivity, k0, kr2[index])
            waves.append((kz, _admittance(layer.permittivity, k0, kz, pol)))
            decay = decay[: index.size] - kz.imag * layer.thickness
            kept = decay < _CUTOFF
            reach.append(index[kept])
            decay = decay[kept]
        end = reach[-1]
        shorted = not up and self.ground
        load = (
            np.zeros(end.size, dtype=np.complex128)
            if shorted
            else _admittance(1.0, k0, _kz(1.0, k0, kr2[end]), pol)
        )
        steps: list[ComplexArray] = []
        for step in range(count - 1, -1, -1):
            i = order[step]
            far = i + 1 if up else i
            index, inner = reach[step], reach[step + 1]
            kz, y0 = waves[step]
            y = y0.copy()
            where = np.searchsorted(index, inner)
            yk, one_way = y0[where], np.exp(-1j * kz[where] * self.layers[i].thickness)
            if shorted and step == count - 1:
                gamma = np.full(inner.size, -1.0, dtype=np.complex128)
            else:
                total = load
                if far in self.sheets:
                    total = load + self.sheets[far].admittance(k0, kr2[inner], pol)
                gamma = (yk - total) / (yk + total)
            wave = gamma * one_way**2
            denominator = off_zero(1 + wave)
            y[where] = yk * (1 - wave) / denominator
            ratio = np.zeros(kr2.size, dtype=np.complex128)
            ratio[inner] = (1 + gamma) * one_way / denominator
            steps.insert(0, ratio)
            load = y
        ratios: list[ComplexArray] = []
        running = np.ones(kr2.size, dtype=np.complex128)
        for ratio in steps:
            running = running * ratio
            ratios.append(running)
        if count == 0 and shorted:
            raise ValueError("an element cannot lie on the ground plane")
        return Look(load, tuple(ratios))


def off_zero(x: ComplexArray, least: float = 1e-8) -> ComplexArray:
    """Keep ``x`` at least ``least`` from zero without changing its phase.

    At the exact angle of a guided wave one harmonic has an infinite response. Its only effect
    is to force one combination of currents to zero. A response of 1e8 does that to eight
    digits and leaves eight for the other harmonics in the same matrix.
    """
    size = np.abs(x)
    phase = np.where(size == 0, 1j, x / np.where(size == 0, 1, size))
    return np.asarray(np.where(size < least, least * phase, x))


def _kz(eps: complex, k0: float, kr2: FloatArray) -> ComplexArray:
    """Normal wavenumber on the decaying branch, kept off the exact branch point."""
    square = np.asarray(eps * k0**2 - kr2, dtype=np.complex128)
    square = np.where(np.abs(square) < 1e-12 * k0**2, 1e-12 * k0**2, square)
    root = np.sqrt(square)
    return np.where(root.imag > 0, -root, root)


def _admittance(eps: complex, k0: float, kz: ComplexArray, pol: str) -> ComplexArray:
    if pol == "TM":
        return k0 * eps / (ETA0 * kz)
    return kz / (ETA0 * k0)
