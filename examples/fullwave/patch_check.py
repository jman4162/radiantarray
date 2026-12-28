"""The patch sheets of the slot designs on their own, under a uniform current sheet.

The sheet takes the place of the slots, so nothing is left but the ground, the layers and the
patches, at normal incidence. One quarter of a patch period between walls is the whole model.
What differs here is the patch model or the mesh, and not the slot.

    python patch_check.py
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from cells import EPS0, MM, Axis, Resolution, designs, height, vertical_lines
from run import IMAGE, run, spectrum

from radiantarray.constants import C0

DURATION = 10e-9
MESHES = {
    "first": Resolution(),
    "finer": Resolution(edge=0.1, vertical=0.08, layer_cells=4, gap_cells=3, largest=0.4),
    "finest": Resolution(edge=0.06, vertical=0.05, layer_cells=6, gap_cells=5, largest=0.25),
}


def model(cell, band, res):
    """A quarter period of the patches, from the middle of a gap to the middle of a patch."""
    sheets = cell.stack.sheets
    period = next(iter(sheets.values())).period / MM
    halves = sorted({round(s.gap / MM / 2, 9) for s in sheets.values()})
    axes = [Axis(period, on_line=(k == 0), res=res) for k in (0, 1)]
    for axis in axes:
        axis.patch_gaps([0.0], halves, res.gap_cells)
    (x, xw), (y, yw) = (axis.lines(1, False) for axis in axes)
    (source,) = {s.interface for s in cell.sheets}
    z, levels = vertical_lines(cell.stack, {source} | set(sheets), res, max(band))
    level = levels[source]
    spec = {
        "lines": {"x": x.tolist(), "y": y.tolist(), "z": z.tolist()},
        "walls": ["PEC", "PEC", "PMC", "PMC", "PEC", f"PML_{res.absorber}"],
        "band": list(band), "current": [],
        "layers": [[levels[i], levels[i + 1], s.eps_r] for i, s in enumerate(cell.stack.layers)],
        "metal": [
            [[s.gap / MM / 2, period - s.gap / MM / 2]] * 2 + [levels[i]] for i, s in sheets.items()
        ],
        "sources": [
            {"box": [list(xw), list(yw), [level, level]], "axis": 0, "amplitude": 1.0}
        ],
        "voltage": [
            {"name": "u0", "box": [list(xw), [y[1], y[1]], [level, level]]},
            {"name": "u1", "box": [list(xw), [y[-2], y[-2]], [level, level]]},
        ],
    }  # fmt: skip
    zi = int(np.argmin(np.abs(z - level)))
    return spec, EPS0 * height(spec, z, zi), (xw[1] - xw[0]) * MM, source


def solve(name, tag, f, image=IMAGE, keep=1.0):
    """Surface impedance at the current sheet from openEMS."""
    cell, _, band = designs()[name]
    spec, charge, length, _ = model(cell, band, MESHES[tag])
    folder = run(f"patches/{name}-{tag}", spec, duration=DURATION, threads=2, image=image)
    raw = np.load(folder / "raw.npz")
    dt = raw["signal"][1, 0]
    # The signal acts one step late and the current half a step early: see run.py.
    sheet = spectrum(raw["signal"], f) * np.exp(-1j * np.pi * f * dt) * charge / dt
    return [spectrum(raw[u], f, keep * DURATION) / length / sheet for u in ("u0", "u1")]


def expected(name, f, bare=False):
    """The same impedance from the layers and the patch model of radiantarray."""
    cell, _, _ = designs()[name]
    (source,) = {s.interface for s in cell.sheets}
    stack = cell.stack
    if bare:
        stack = type(stack)(stack.layers, stack.ground)
    k0, zero = 2 * np.pi * f / C0, np.zeros(1)
    total = [
        sum(stack.look(k, zero, source, up, "TM").admittance[0] for up in (True, False)) for k in k0
    ]
    return 1 / np.array(total)


def main(image=IMAGE):
    """Print both impedances and the reflection between them."""
    f = np.arange(7, 14.1, 1) * 1e9
    cases = [(name, tag) for name in ("slots", "syed") for tag in MESHES]
    with ThreadPoolExecutor(2) as pool:
        done = list(pool.map(lambda c: solve(*c, f, image), cases))
    np.set_printoptions(linewidth=160)
    print("GHz                  ", f / 1e9)
    for name in ("slots", "syed"):
        ours = expected(name, f)
        print(f"{name} radiantarray   ", ours.round(1))
        for (n, tag), (z, other) in zip(cases, done, strict=True):
            if n == name:
                gamma = abs((z - ours) / (z + ours.conj()))
                print(f"{name} openEMS {tag:7s}", z.round(1), " mismatch", gamma.round(3),
                      f" across the cell {abs(z / other - 1).max():.1e}")  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
