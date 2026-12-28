"""The dual-polarized dipoles in EMerge, at true scan angles and with lumped ports.

Run it in EMerge's own environment: ``python emerge_dipoles.py [mesh] [edge, mm] [out.csv]``. The
numbers repeat ``DESIGN`` of ``examples/dual_pol_tcda.py``; ``tests/test_fullwave.py`` checks that
they still agree. The cell is shifted so that no gap lies on a periodic wall.
"""

import csv
import sys
import time
from pathlib import Path

import emerge as em
import numpy as np

MM = 1e-3
D, W, FEED, TIP, CAP = 12.34, 4.62, 2.90, 1.03, 0.378e-12
LAYERS = [(14.47, 1.0), (0.254, 2.2), (6.15, 3.96), (11.89, 1.80)]
AIR = 15.0
Z0 = 94.0
SHIFT = (2.67, -2.67)
C0 = 299792458.0


def cases():
    """Angle, plane and frequencies: 0 and 60 degrees, then every angle of the openEMS rows."""
    band = [3.0, 6.0, 9.0]
    out = [(0.0, 0, band), (60.0, 0, band), (60.0, 45, band), (60.0, 90, band)]
    for f in band:
        for step in (1, 2, 3, 4):
            sine = step * C0 / (f * 1e9) / (2 * 5 * D * MM)
            if sine < np.sin(np.radians(60)):
                theta = float(np.degrees(np.arcsin(sine)))
                out += [(theta, 0, [f]), (theta, 90, [f])]
        sine = np.sqrt(2) * C0 / (f * 1e9) / (2 * 3 * D * MM)
        if sine < np.sin(np.radians(60)):
            out.append((float(np.degrees(np.arcsin(sine))), 45, [f]))
    return out


def plate(x0, x1, y0, y1, z):
    """Rectangle in millimetres of the unshifted design."""
    x0, x1, y0, y1 = x0 + SHIFT[0], x1 + SHIFT[0], y0 + SHIFT[1], y1 + SHIFT[1]
    return em.geo.XYPlate((x1 - x0) * MM, (y1 - y0) * MM, position=(x0 * MM, y0 * MM, z * MM))


def strip(axis, centre, z):
    """Metal, feed gap and tip gap of one dipole; ``centre`` is the middle of its feed."""
    k = "xy".index(axis)
    lo = -SHIFT[k] - D / 2
    tip = centre[k] - D / 2 if centre[k] - D / 2 - TIP / 2 > lo else centre[k] + D / 2
    across = (centre[1 - k] - W / 2, centre[1 - k] + W / 2)
    cuts = sorted([(centre[k] - FEED / 2, centre[k] + FEED / 2), (tip - TIP / 2, tip + TIP / 2)])
    spans = [(lo, cuts[0][0]), (cuts[0][1], cuts[1][0]), (cuts[1][1], lo + D)]

    def make(span):
        return plate(*span, *across, z) if axis == "x" else plate(*across, *span, z)

    feed = (centre[k] - FEED / 2, centre[k] + FEED / 2)
    return [make(s) for s in spans], make(feed), make((tip - TIP / 2, tip + TIP / 2))


def solve(frequencies, theta, phi, resolution, edge):
    """Two-port scattering matrix (x, y) against frequency."""
    model = em.Simulation("dipoles", loglevel="ERROR")
    cell = em.RectCell(D * MM, D * MM)
    model.set_periodic_cell(cell)
    z = 0.0
    levels = [z]
    for thickness, eps in LAYERS:
        cell.volume(z * MM, (z + thickness) * MM).set_material(em.Material(er=eps))
        z += thickness
        levels.append(z)
    cell.volume(z * MM, (z + AIR) * MM)
    metal_x, feed_x, tip_x = strip("x", (0.0, 0.0), levels[1])
    metal_y, feed_y, tip_y = strip("y", (D / 2 - D, D / 2), levels[2])
    top, ground = cell.port_face((z + AIR) * MM), cell.port_face(0.0)
    model.commit_geometry()
    model.mw.set_frequency(frequencies)
    model.mw.set_resolution(resolution)
    for part in (*metal_x, *metal_y, feed_x, feed_y, tip_x, tip_y):
        model.mesher.set_boundary_size(part, edge * MM)
    model.generate_mesh()
    for part in (*metal_x, *metal_y, ground):
        model.mw.bc.PEC(part)
    size = {"width": W * MM, "height": FEED * MM, "Z0": Z0}
    model.mw.bc.LumpedPort(feed_x, 1, direction=em.XAX, **size)
    model.mw.bc.LumpedPort(feed_y, 2, direction=em.YAX, **size)
    for tip in (tip_x, tip_y):
        model.mw.bc.LumpedElement(
            tip, lambda f: 1 / (2j * np.pi * f * CAP), width=W * MM, height=TIP * MM
        )
    sky = model.mw.bc.floquet_port(top, 3, number_of_modes=2)
    cell.set_scanangle(theta, phi)
    grid = model.mw.run_sweep().scalar.grid
    index = [1, 2, *(mode[0] for mode in sky.floquet_modes())]
    return np.array([[np.ravel(grid.S(i, j)) for j in index] for i in index])


def main(resolution=0.2, edge=0.5, out=None):
    """Print and store the scattering parameters."""
    rows = []
    for theta, phi, band in cases():
        began = time.time()
        f = np.array(band) * 1e9
        s = solve(f, theta, phi, float(resolution), float(edge))
        for i, v in enumerate(f):
            a = s[:, :, i]
            rows.append(
                [v / 1e9, theta, phi, *(p for q in a[:2, :2].ravel() for p in (q.real, q.imag))]
            )
            swr = [(1 + abs(a[k, k])) / (1 - abs(a[k, k])) for k in (0, 1)]
            power = np.sum(np.abs(a) ** 2, axis=0)
            print(f"{theta:4.1f} {phi:2d} {v / 1e9:.1f} GHz VSWR x {swr[0]:.3f} y {swr[1]:.3f} "
                  f"|Syx| {abs(a[1, 0]):.3f} power {power[0]:.4f} {power[1]:.4f}")  # fmt: skip
        print(f"  {time.time() - began:.0f} s", flush=True)
    if out:
        with Path(out).open("w", newline="") as handle:
            w = csv.writer(handle, lineterminator="\n")
            w.writerow(
                [
                    "GHz",
                    "theta",
                    "phi",
                    "re_xx",
                    "im_xx",
                    "re_xy",
                    "im_xy",
                    "re_yx",
                    "im_yx",
                    "re_yy",
                    "im_yy",
                ]
            )
            w.writerows([[f"{v:.6g}" for v in row] for row in rows])


if __name__ == "__main__":
    main(*sys.argv[1:])
