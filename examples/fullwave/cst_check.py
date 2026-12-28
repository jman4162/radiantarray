"""Three solvers on Table III of Syed et al.: CST as printed, openEMS and radiantarray.

openEMS and radiantarray solve the same reading of the paper, so what they share against CST comes
from the reading or the feed, not from the patch model of radiantarray. The row of cells in
openEMS reaches exactly 50 degrees at two frequencies inside the band.

    python cst_check.py
"""

import sys
from pathlib import Path

import numpy as np
from cells import designs
from compare import CELLS, as_drawn, ours, scatter, vswr
from run import RUNS, modes

import radiantarray as ra
from radiantarray.constants import C0

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    """Print VSWR from the three sources at broadside and at 50 degrees."""
    from validate_published import SYED_CST

    cell, z0, _ = designs()["syed"]
    d = cell.lattice.dx
    solver = ra.Solver(as_drawn(cell, RUNS / "syed-gap-one"), ra.Mesh())
    print("plane  GHz    CST    openEMS  radiantarray")
    for name, shape in (("broadside", "line-x"), ("E 50", "line-x"), ("H 50", "line-y")):
        f, want = np.arange(7, 15) * 1e9, SYED_CST[name]
        k = 0 if shape == "line-x" else 1
        n = CELLS[shape][k]
        if name == "broadside":
            points = [(0, v) for v in f]
        else:
            exact = [(m, m * C0 / (2 * n * d * np.sin(np.radians(50)))) for m in range(1, n)]
            points = [(m, v) for m, v in exact if f[0] <= v <= f[-1]]
        for m, v in points:
            step = (m, 0) if k == 0 else (0, m)
            kt = np.zeros(2)
            kt[k] = np.pi * m / (n * d)
            z = modes(RUNS / f"syed-gap-{shape}", np.array([v]))[("x feed", *step)]
            theirs = vswr(scatter(z[:, None, None], z0))[0, 0]
            mine = vswr(scatter(ours(solver, v, kt, "x"), z0))[0]
            print(
                f"{name:9s} {v / 1e9:5.2f}  {np.interp(v, f, want):.2f}   {theirs:.2f}     {mine:.2f}"
            )


if __name__ == "__main__":
    main()
