"""EMerge on the exact case: a current sheet in air at a true scan angle.

Run it in EMerge's own environment. A lumped port is a resistive sheet with a uniform source, so
across a cell of finite size it differs from the ideal sheet, whose phase varies. Both exact
answers are printed: ``ideal`` for the sheet and ``port`` for what the lumped port really imposes.
"""

import time

import emerge as em
import numpy as np

MM = 1e-3
C0 = 299792458.0
ETA0 = 376.730313668
Z_PORT = 188.0


def exact(theta, plane, d, f):
    """Impedance of the ideal sheet, and of a uniform resistive port that fills a cell."""
    k0 = 2 * np.pi * f / C0
    n = np.arange(-2000, 2001)
    kt = k0 * np.sin(np.radians(theta)) + 2 * np.pi * n / d
    kz = np.sqrt((k0**2 - kt**2).astype(complex))
    kz = np.where(kz.imag > 0, -kz, kz)
    z = ETA0 / 2 * (kz / k0 if plane == "E" else k0 / kz)
    share = np.sinc(kt * d / (2 * np.pi)) ** 2
    voltage = np.sum(share / (1 / z + 1 / Z_PORT)) / Z_PORT
    return z[n == 0][0].real, Z_PORT * voltage / (1 - voltage)


def solve(theta, plane, d, resolution, f=10e9, height=15 * MM):
    """Impedance that EMerge finds at the port."""
    model = em.Simulation("sheet", loglevel="ERROR")
    cell = em.RectCell(d, d)
    model.set_periodic_cell(cell)
    cell.volume(0, height)
    cell.volume(-height, 0)
    feed, top, bottom = (cell.port_face(z) for z in (0.0, height, -height))
    model.commit_geometry()
    model.mw.set_frequency(f)
    model.mw.set_resolution(resolution)
    model.generate_mesh()
    model.mw.bc.LumpedPort(feed, 1, width=d, height=d, direction=em.XAX, Z0=Z_PORT)
    model.mw.bc.floquet_port(top, 2, number_of_modes=2)
    model.mw.bc.floquet_port(bottom, 3, number_of_modes=2)
    cell.set_scanangle(theta, 0 if plane == "E" else 90)
    s = np.ravel(model.mw.run_sweep().scalar.grid.S(1, 1))[0]
    return Z_PORT * (1 + s) / (1 - s)


def main():
    """Print the resistance against both exact values."""
    for d in (2 * MM, 1 * MM, 0.5 * MM):
        for resolution in (0.05, 0.02):
            for theta, plane in ((0, "E"), (60, "E"), (60, "H")):
                began = time.time()
                z = solve(theta, plane, d, resolution)
                ideal, port = exact(theta, plane, d, 10e9)
                print(
                    f"cell {d / MM} mm, mesh {resolution}, {theta:2d} deg {plane}: Z {z:.2f}, "
                    f"R from ideal {z.real / ideal - 1:+.2%}, from port {z.real / port.real - 1:+.2%}"
                    f" ({time.time() - began:.1f} s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
