"""The finite-element solvers against openEMS, each with the feed that both can model.

EMerge has lumped ports, a resistive sheet across the gap. EdgeFEM drives a uniform current and
averages the voltage. radiantarray does neither, so it does not appear here.

    python port_check.py            print the comparison
    python port_check.py --write    also store it in tests/data/fullwave
"""

import csv
import sys

import numpy as np
from cells import designs
from compare import DATA, close_tips, finished, scatter, vswr
from run import RUNS, modes

from radiantarray.constants import C0

Z0 = 94.0


def emerge():
    """VSWR of both ports at every angle that a row of five cells reaches."""
    pitch = designs()["dipoles"][0].lattice.dx
    with (RUNS / "emerge.csv").open() as handle:
        rows = [[float(v) for v in row] for row in list(csv.reader(handle))[1:]]
    for ghz, theta, phi, *s in rows:
        f = ghz * 1e9
        step = np.sin(np.radians(theta)) * 2 * f / C0 * 5 * pitch
        if phi not in (0, 90) or abs(step - round(step)) > 0.02:
            continue
        shape, m = ("line-x", (round(step), 0)) if phi == 0 else ("line-y", (0, round(step)))
        for port, p in (("x", 0), ("y", 6)):
            name = f"dipoles-lumped-{port}-{shape}"
            if finished(name):
                theirs = modes(RUNS / name, np.array([f]))[(f"{port} feed", *m)]
                plane = "E" if (port == "x") == (phi == 0) else "H"
                ours = [
                    vswr(v.reshape(-1, 1, 1))[0, 0]
                    for v in (theirs, np.array([s[p] + 1j * s[p + 1]]))
                ]
                yield ["EMerge", port, plane, ghz, theta, *ours]


def edgefem():
    """VSWR at broadside, with the tip capacitors joined by circuit algebra in both solvers."""
    with (RUNS / "edgefem-0.5.csv").open() as handle:
        rows = list(csv.reader(handle))[1:]
    for port in "xy":
        some = [[float(v) for v in r[1:]] for r in rows if r[0] == port]
        f = np.array([r[0] for r in some]) * 1e9
        z = np.empty((len(f), 2, 2), complex)
        for j, gap in enumerate(("feed", "tip")):
            run = modes(RUNS / f"dipoles-current-{port}-{gap}", f)
            for i, seen in enumerate(("feed", "tip")):
                z[:, i, j] = run[(f"{port} {seen}", 0, 0)]
        closed = np.linalg.inv(close_tips(np.linalg.inv(z), f))
        for v, row, theirs in zip(f, some, vswr(scatter(closed, Z0))[:, 0], strict=True):
            fem = vswr(scatter(np.array([[[row[1] + 1j * row[2]]]]), Z0))[0, 0]
            yield ["EdgeFEM", port, "broadside", v / 1e9, 0.0, theirs, fem]


def main(words):
    """Print both comparisons."""
    found = [*emerge(), *edgefem()]
    for solver, port, plane, ghz, theta, a, b in found:
        print(
            f"{solver:8s}{port} {plane:10s}{ghz:4.1f} GHz {theta:5.1f} deg  openEMS {a:.3f}  {solver} {b:.3f}  {b - a:+.3f}"
        )
    for solver in ("EMerge", "EdgeFEM"):
        gaps = [abs(r[-1] - r[-2]) for r in found if r[0] == solver]
        print(f"{solver}: {len(gaps)} points, largest difference {max(gaps, default=np.nan):.3f}")
    if "--write" in words:
        with (DATA / "other_solvers.csv").open("w", newline="") as handle:
            w = csv.writer(handle, lineterminator="\n")
            w.writerow(["solver", "port", "plane", "GHz", "theta", "VSWR openEMS", "VSWR"])
            w.writerows([*r[:4], round(r[4], 2), *(round(v, 4) for v in r[5:])] for r in found)


if __name__ == "__main__":
    main(sys.argv[1:])
