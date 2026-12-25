"""Published cases and small utilities shared by the tests."""

import numpy as np

from radiantarray.adl import ArtificialDielectric
from radiantarray.constants import C0
from radiantarray.families import connected_slot, tcda
from radiantarray.geometry import Port, Rect, Sheet, UnitCell
from radiantarray.lattice import Lattice
from radiantarray.solver import Mesh
from radiantarray.stack import Layer, Stack

F = 10e9
LAM = C0 / F
MM = 1e-3
THIN = Mesh(24, 1, 1.5)


def pozar_dipole(d, length, a=0.5, b=0.5, skew=0.0, eps=2.55):
    """Printed dipoles of Pozar and Schaubert 1984; dimensions in wavelengths."""
    return UnitCell(
        Lattice(a * LAM, b * LAM, skew * LAM),
        Stack([Layer(d * LAM, eps)]),
        [
            Sheet(
                1,
                [Rect.centred(0, 0, length * LAM, 0.002 * LAM)],
                [Port("x", 0, 0, "x", 0.02 * LAM)],
            )
        ],
    )


def puma_perforated(radius):
    """Tightly coupled dipoles between perforated slabs, PUMA paper Fig. 12 and Table IV."""
    d = 6.8e-3
    eps = 2.2 - np.pi * radius**2 / d**2 * 1.2
    layer = Layer(3.175e-3, eps)
    sheet = Sheet(1, [Rect.centred(0, 0, 6.6e-3, 1.2e-3)], [Port("x", 0, 0, "x", 0.4e-3)])
    return UnitCell(Lattice(d, d), Stack([layer, layer]), [sheet])


def reflection(solver, frequency, thetas_deg, phi):
    """|Gamma| of port 0 when the source is matched at broadside."""
    zb = solver.solve(frequency, np.zeros(2)).z[0, 0]
    out = []
    for t in thetas_deg:
        kt = Lattice.scan_wavevector(frequency, np.radians(t), phi)
        z = solver.solve(frequency, kt).z[0, 0]
        out.append(abs((z - zb) / (z + np.conj(zb))))
    return np.array(out)


def blind_angle(solver, frequency, phi, lo, hi):
    """Angle and size of the largest reflection between two scan angles, to 0.1 degree."""
    coarse = np.arange(lo, hi + 0.5, 1.0)
    peak = coarse[np.argmax(reflection(solver, frequency, coarse, phi))]
    fine = np.arange(peak - 1, peak + 1.05, 0.1)
    g = reflection(solver, frequency, fine, phi)
    return float(fine[np.argmax(g)]), float(g.max())


def syed_table1():
    """Connected slots under one five-sheet slab, Syed et al. 2016, Table I, f0 = 10 GHz."""
    slab = ArtificialDielectric(LAM / 10.7, LAM / 111, LAM / 157.3, 5, lead=LAM / 78.7)
    pitch = LAM / 2.15
    return connected_slot(pitch, pitch, LAM / 47.5, LAM / 11.1, [Layer(LAM / 12.5)], [slab])


def syed_slabs():
    """The three slabs of Syed et al. 2016, Table II."""
    p = 1.862 * MM
    return [
        ArtificialDielectric(p, 0.19 * MM, 0.127 * MM, 5, lead=0.45 * MM, eps_r=2.2),
        ArtificialDielectric(p, 0.2 * MM, 0.333 * MM, 6, lead=0.5 * MM),
        ArtificialDielectric(p, 0.4 * MM, 2 * MM, 3, lead=0.33 * MM),
    ]


def syed_table3(pol="single"):
    """The octave-band design of Syed et al. 2016, Tables II and III."""
    pitch = 9.31 * MM
    back = [Layer(1.8 * MM, 1.4)]
    return connected_slot(pitch, pitch, 0.7 * MM, 3.5 * MM, back, syed_slabs(), pol)


def dual_tcda(tip_capacitance=None):
    """A dual-polarized tightly coupled dipole cell for 2 to 6 GHz, not optimized."""
    return tcda(
        22 * MM,
        22 * MM,
        width=4 * MM,
        feed_gap=1.5 * MM,
        tip_gap=0.8 * MM,
        substrate=[Layer(14 * MM)],
        superstrate=[Layer(8 * MM, 1.7)],
        pol="dual",
        tip_capacitance=tip_capacitance,
        spacer=Layer(0.25 * MM, 2.2),
    )
