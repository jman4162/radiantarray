"""The known case: blind angle of coupled dipoles between solid slabs (HFSS: 39.3 degrees).

Eight cells between mirror walls give phase steps of 22.5 degrees. Each step has its own blind
frequency, a peak of the reflection when the element is matched at broadside. The three steps
around the published point are interpolated to 21.5 GHz.

    python puma_check.py [run]      the run is puma-x-line-8 unless another is named
"""

import sys

import numpy as np
from cells import designs
from run import RUNS, modes

import radiantarray as ra
from radiantarray.constants import C0

STEPS = (4, 5, 6)
F = 21.5e9


def peak(f, reflection, light_line):
    """Lowest frequency above the light line with a strong peak of the reflection.

    A second, separate family of peaks appears near 24 GHz at large phase steps, so the largest
    value of all would jump between the two.
    """
    for i in range(1, len(f) - 1):
        a, b, c = reflection[i - 1 : i + 2]
        if f[i] > light_line and b > 0.85 and b >= a and b > c:
            return float(f[i] + (f[1] - f[0]) * 0.5 * (a - c) / (a - 2 * b + c))
    return float("nan")


def angle_at(frequencies, kx, f):
    """Scan angle at ``f`` on the curve of blind frequency against ``kx``."""
    order = np.argsort(frequencies)
    k = np.interp(f, np.asarray(frequencies)[order], np.asarray(kx)[order])
    return float(np.degrees(np.arcsin(k * C0 / (2 * np.pi * f))))


def main(folder="puma-x-line-8"):
    """Print the blind frequencies and angles of both solvers."""
    f = np.arange(18.5e9, 24.5e9, 20e6)
    cell = designs()["puma"][0]
    solver = ra.Solver(cell, ra.Mesh().refined())
    kx = np.pi * np.array(STEPS) / 8 / cell.lattice.dx

    def reflection(z, zb):
        return np.abs((z - zb) / (z + np.conj(zb)))

    curves = {}
    for keep in (1.0, 0.6):
        y = modes(RUNS / folder, f, keep)
        zb = 1 / y[("x feed", 0, 0)]
        curves[f"openEMS, {keep:.0%} of the record"] = [
            reflection(1 / y[("x feed", m, 0)], zb) for m in STEPS
        ]
    coarse = f[::5]
    zb = np.array([solver.solve(v, (0, 0)).z[0, 0] for v in coarse])
    print("broadside Z at 21.5 GHz: openEMS", np.round(1 / y[("x feed", 0, 0)][f == F], 2),
          "radiantarray", np.round(zb[coarse == F], 2))  # fmt: skip
    curves["radiantarray"] = [
        np.interp(f, coarse, reflection(
            np.array([solver.solve(v, (k, 0)).z[0, 0] for v in coarse]), zb)) for k in kx
    ]  # fmt: skip
    for name, sets in curves.items():
        at = np.array([peak(f, r, k * C0 / 2 / np.pi) for r, k in zip(sets, kx, strict=True)])
        print(f"{name:32s} blind at {np.round(at / 1e9, 3)} GHz, peak {[round(r.max(), 3) for r in sets]}, "
              f"angle at 21.5 GHz {angle_at(at, kx, F):.2f} deg (HFSS 39.3)")  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
