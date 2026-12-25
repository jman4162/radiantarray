"""Artificial dielectrics: stacked sheets of small square patches used as superstrates.

Each sheet is a shunt capacitance on the TM line. On the TE line, currents circulating on the
patches also oppose the normal magnetic field. Both responses come from a static solution for
one square patch among its neighbours, 25 unknowns each, solved once per sheet. Replacing the
patches by continuous strips, as the usual closed form does, overstates the capacitance by 10
to 20 percent for the slabs of Syed et al., IEEE TAP 64(2), 2016.

The model needs patches small against the wavelength; Syed et al. put the limit at a quarter
of a wavelength. Patches in neighbouring sheets are assumed to be aligned. Coupling between
the evanescent fields of unlike slabs, or of a sheet and the element below it, is left out. The
materials next to a sheet are taken to be thicker than the reach of those fields, about a third
of the period.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from radiantarray.stack import Layer, PatchSheet, Stack


@dataclass(frozen=True)
class ArtificialDielectric:
    """A slab of ``count`` patch sheets, ``spacing`` apart, above a plain ``lead`` layer.

    ``period`` and ``gap`` describe the square patch grid, ``eps_r`` the host between sheets,
    and ``lead_eps_r`` the host of the lead layer. Lengths are in metres.
    """

    period: float
    gap: float
    spacing: float
    count: int
    lead: float
    eps_r: float = 1.0
    lead_eps_r: float = 1.0
    tan_d: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.count, (int, np.integer)) or self.count < 1:
            raise ValueError("an artificial dielectric needs a whole number, at least one sheet")
        Layer(self.lead, self.lead_eps_r, self.tan_d)  # these refuse impossible values
        self._inner_sheet()

    def _inner_sheet(self) -> PatchSheet:
        eps = self.eps_r
        return PatchSheet(self.period, self.gap, eps, eps, self.spacing, self.spacing)

    @property
    def effective_permittivity(self) -> float:
        """Relative permittivity at normal incidence of an endless stack of these sheets."""
        return self.eps_r + self._inner_sheet().polarizabilities[0].real / self.spacing


Item = Layer | ArtificialDielectric


def build_stack(
    below: Sequence[Item], above: Sequence[Item], ground: bool = True
) -> tuple[Stack, int]:
    """Assemble a stack and return it with the interface between ``below`` and ``above``.

    Both lists run from the bottom up.
    """
    layers: list[Layer] = []
    grids: dict[int, tuple[float, float, float | None, float | None]] = {}

    def add(item: Item) -> None:
        if isinstance(item, Layer):
            layers.append(item)
            return
        layers.append(Layer(item.lead, item.lead_eps_r, item.tan_d))
        for i in range(item.count):
            last = i == item.count - 1
            below, above = None if i == 0 else item.spacing, None if last else item.spacing
            grids[len(layers)] = item.period, item.gap, below, above
            if not last:
                layers.append(Layer(item.spacing, item.eps_r, item.tan_d))

    for item in below:
        add(item)
    interface = len(layers)
    for item in above:
        add(item)
    # What touches a sheet is known only now: the top sheet of a slab may lie under a cover.
    around = [*(layer.permittivity for layer in layers), 1.0 + 0j]
    sheets = {
        i: PatchSheet(period, gap, around[i - 1], around[i], below, above)
        for i, (period, gap, below, above) in grids.items()
    }
    return Stack(layers, ground, sheets), interface
