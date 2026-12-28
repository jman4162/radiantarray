"""The exact case: an ideal current sheet in air, scanned between mirror walls.

A sheet with the field ``cos(k x)`` radiates two plane waves at ``sin(theta) = k / k0``. Its
impedance is ``ETA0 / 2`` times ``cos(theta)`` in the E-plane and divided by it in the H-plane.
This tests the walls, the absorber, both kinds of source and both kinds of probe.
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from cells import EPS0, MM
from run import IMAGE, run, spectrum

from radiantarray.constants import C0, ETA0

BAND = (5e9, 15e9)
DURATION = 40e-9
LENGTH = 20.0  # phase pi over this many millimetres


def model(plane, source, step=0.8, absorber=12):
    """One half wave of the sheet, a few cells wide in the other direction."""
    k = 0 if plane == "E" else 1  # the direction the phase changes along
    count = round(LENGTH / step)
    lines = [None, None]
    for axis in (0, 1):
        n = count if axis == k else 4
        # x has conducting walls on a line, y magnetic walls halfway between two lines
        lines[axis] = (np.arange(n + 1) if axis == 0 else np.arange(-0.5, n + 1)) * step
    z = np.arange(-20 - absorber, 21 + absorber) * step
    x, y = lines
    spec = {
        "lines": {"x": x.tolist(), "y": y.tolist(), "z": z.tolist()},
        "walls": ["PEC", "PEC", "PMC", "PMC", f"PML_{absorber}", f"PML_{absorber}"],
        "band": BAND, "layers": [], "metal": [], "voltage": [], "current": [],
    }  # fmt: skip
    big = [-100.0, 100.0]
    inside = [(y[0] + y[1]) / 2, (y[-2] + y[-1]) / 2]  # nothing beyond the magnetic walls
    if source == "voltage":
        spec["metal"] = [[big, big, 0.0]]
    weight = f"cos({np.pi / LENGTH}*{'xy'[k]})"
    spec["sources"] = [
        {
            "box": [big, inside, [0.0, 0.0]],
            "axis": 0,
            "amplitude": 1.0,
            "weight": [weight, "0", "0"],
        }
    ]
    i, j = (2, 2) if plane == "E" else (1, 3)
    mid = (x[i] + x[i + 1]) / 2
    # one cell: the current through it and the voltage along it
    spec["current"] = [
        {"name": "i0", "box": [[mid, mid], [y[j] - step / 2, y[j] + step / 2],
                               [-step / 2, step / 2]], "normal": 0}
    ]  # fmt: skip
    spec["voltage"] = [{"name": "u0", "box": [[x[i], x[i + 1]], [y[j]] * 2, [0.0, 0.0]]}]
    here = mid if plane == "E" else y[j]
    return spec, np.cos(np.pi * here / LENGTH), step


def impedance(plane, source, f, image, keep=1.0, **kw):
    """Sheet impedance from one run."""
    spec, shape, step = model(plane, source, **kw)
    tag = "-".join([plane, source, *(f"{k}{v}" for k, v in kw.items())])
    raw = np.load(run(f"sheet/{tag}", spec, threads=2, image=image, duration=DURATION) / "raw.npz")
    signal = raw["signal"]
    dt = signal[1, 0]
    s = spectrum(signal, f) * np.exp(-2j * np.pi * f * dt)
    u, i = (spectrum(raw[n], f, keep * DURATION) for n in ("u0", "i0"))
    if source == "voltage":
        # The source drives its current against the field. The loop around the sheet also takes in
        # the displacement current between its upper and lower side.
        supplied = -i / (step * MM) + 2j * np.pi * f * EPS0 * step * MM * s * shape
        return s * shape / supplied, None, raw
    sheet_current = s * shape * EPS0 * step * MM / dt * np.exp(1j * np.pi * f * dt)
    return u / (step * MM) / sheet_current, None, raw


def main(image=IMAGE):
    """Print the resistance against the exact value."""
    f = np.array([7.6e9, 8e9, 8.66e9, 10e9, 12e9, 14e9])
    cases = [(p, s, kw) for p in "EH" for s in ("voltage", "current")
             for kw in ({}, {"absorber": 20}, {"step": 0.5}, {"keep": 0.5})]  # fmt: skip
    with ThreadPoolExecutor(4) as pool:  # "keep" only shortens a record, so it needs no run
        list(pool.map(lambda c: impedance(c[0], c[1], f, image, **c[2]),
                      [c for c in cases if "keep" not in c[2]]))  # fmt: skip
    done = [impedance(p, s, f, image, **kw) for p, s, kw in cases]
    cos = np.sqrt(1 - (C0 / f / (2 * LENGTH * MM)) ** 2)
    print("angle, deg      ", np.degrees(np.arccos(cos)).round(1))
    worst = 0.0
    for (plane, source, kw), (z, _, raw) in zip(cases, done, strict=True):
        exact = ETA0 / 2 * (cos if plane == "E" else 1 / cos)
        error = z / exact - 1
        inside = np.degrees(np.arccos(cos)) <= 61
        worst = max(worst, abs(error.real[inside]).max())
        print(f"{plane} {source:8s}{kw!s:18s} R error % {(100 * error.real).round(2)} "
              f"X/R % {(100 * z.imag / exact).round(2)}  {raw['seconds']:.0f} s")  # fmt: skip
    print(f"largest error in R to 61 degrees: {worst:.2%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
