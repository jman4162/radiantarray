"""Closed-form active impedance of a single-polarized connected-slot array.

Equations 1 to 4 of Syed et al., IEEE TAP 64(2), 2016. The slot is continuous, so its
longitudinal problem is solved exactly, and the field across it has the edge-singular shape
of a narrow slot. It costs a small fraction of the moment-method solution and checks it.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import j0

from radiantarray.constants import FloatArray, wavenumber
from radiantarray.stack import Stack


def slot_impedance(
    stack: Stack,
    interface: int,
    dx: float,
    dy: float,
    width: float,
    gap: float,
    frequency: float,
    theta: float,
    phi: float,
) -> complex:
    """Active impedance in ohms of slots that run along y in the plane ``interface``.

    ``dx`` is the spacing across the slots, in the E-plane at ``phi = 0``, and ``dy`` the feed
    spacing along them. ``width`` is the slot width and ``gap`` the length of the feed.
    """
    k0 = wavenumber(frequency)
    s = k0 * math.sin(theta)
    along = s * math.sin(phi) + 2 * np.pi * _orders(dy, gap, 12) / dy
    across = s * math.cos(phi) + 2 * np.pi * _orders(dx, width, 40) / dx
    ka, kc = np.meshgrid(along, across, indexing="ij")
    kr2 = (ka**2 + kc**2).ravel()
    y = {}
    for pol in ("TM", "TE"):
        sides = [stack.look(k0, kr2, interface, up, pol).admittance for up in (True, False)]
        y[pol] = (sides[0] + sides[1]).reshape(ka.shape)
    # At exact broadside TE and TM are the same wave, so either weight will do.
    te = np.divide(ka**2, ka**2 + kc**2, out=np.zeros_like(ka), where=ka**2 + kc**2 > 0)
    green = y["TE"] * te + y["TM"] * (1 - te)
    line = (green * j0(kc * width / 2)).sum(axis=1) / dx
    return complex(np.sum(np.sinc(along * gap / (2 * np.pi)) ** 2 / line) / dy)


def _orders(period: float, feature: float, factor: int) -> FloatArray:
    n = math.ceil(factor * period / feature)
    return np.arange(-n, n + 1, dtype=np.float64)
