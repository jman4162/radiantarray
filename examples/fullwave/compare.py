"""Turn finished openEMS runs into curves, and set them beside radiantarray.

    python compare.py dipoles           print the comparison
    python compare.py dipoles --write   also store the openEMS curves in tests/data/fullwave

``VSWR`` counts power sent to the other polarization as mismatch, as in ``docs/designs.md``.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from cells import designs
from run import RUNS, modes

import radiantarray as ra
from radiantarray.constants import C0

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "fullwave"
CAP = 0.378e-12
CELLS = {"line-x": (5, 1), "line-y": (1, 5), "square": (3, 3)}
LIMIT = {"dipoles": 60.0, "slots": 50.0, "syed": 50.0}


def vswr(s):
    """VSWR of each port from scattering matrices, other-port power counted as mismatch."""
    gamma = np.sqrt(np.sum(np.abs(np.asarray(s)) ** 2, axis=-2))
    return (1 + gamma) / (1 - gamma)


def scatter(z, z0):
    """Scattering matrices of impedance matrices."""
    one = z0 * np.eye(z.shape[-1])
    return np.linalg.solve((z + one).swapaxes(-1, -2), (z - one).swapaxes(-1, -2)).swapaxes(-1, -2)


def finished(name):
    """Whether a run has left its results."""
    return (RUNS / name / "raw.npz").exists()


def close_tips(y, frequencies):
    """Admittance of the feeds with a capacitor across each tip; feeds come first in ``y``."""
    n = y.shape[-1] // 2
    load = (2j * np.pi * frequencies * CAP)[:, None, None] * np.eye(n)
    return y[:, :n, :n] - y[:, :n, n:] @ np.linalg.solve(y[:, n:, n:] + load, y[:, n:, :n])


def steps(shape):
    """Phase steps of a row or square, as mode numbers."""
    nx, ny = CELLS[shape]
    if shape == "square":
        return [(m, m) for m in range(1, nx)]
    return [(m, 0) for m in range(nx)] if nx > 1 else [(0, m) for m in range(ny)]


def direction(frequency, step, shape, pitch):
    """Transverse wavevector and scan angle in degrees (nan when nothing radiates)."""
    kt = np.array([np.pi * m / (n * d) for m, n, d in zip(step, CELLS[shape], pitch, strict=True)])
    sine = np.hypot(*kt) * C0 / (2 * np.pi * frequency)
    return kt, float(np.degrees(np.arcsin(sine))) if sine < 1 else float("nan")


def dipoles(shape, frequencies, tag="", keep=1.0):
    """Impedance matrices of the dipoles, ``{(polarizations, step): z}``."""
    pols = ["x", "y"]
    found = {}
    groups = [["x", "y"]] if shape == "square" else [[p] for p in pols]
    for group in groups:
        ends = [f"{p} {g}" for g in ("feed", "tip") for p in group]
        names = {e: f"dipoles-{e[0]}-{shape}-{e[2:]}{tag}" for e in ends}
        if not all(finished(n) for n in names.values()):
            continue
        runs = {e: modes(RUNS / n, frequencies, keep) for e, n in names.items()}
        for step in steps(shape):
            y = np.empty((len(frequencies), len(ends), len(ends)), complex)
            for i, row in enumerate(ends):
                for j, column in enumerate(ends):
                    y[:, i, j] = runs[column][(row, *step)]
            found[("".join(group), step)] = np.linalg.inv(close_tips(y, frequencies))
    return found


def single(design):
    """Reader for the slot designs: one port, so the impedance comes straight from the run."""

    def read(shape, frequencies, tag="", keep=1.0):
        found = {}
        for patches in ("gap", "patch"):
            name = f"{design}-{patches}-{shape}{tag}"
            if finished(name):
                z = modes(RUNS / name, frequencies, keep)
                for step in steps(shape):
                    found[(patches, step)] = z[("x feed", *step)][:, None, None]
        return found

    return read


def ours(solver, frequency, kt, names):
    """Impedance matrix of the ports in ``names`` from radiantarray."""
    z = solver.solve(frequency, kt).z
    pick = [i for i, p in enumerate("xy"[: z.shape[0]]) if p in names or z.shape[0] == 1]
    return z[np.ix_(pick, pick)]


def rows(design, frequencies, tag=""):
    """One row per polarization, direction and frequency inside the scan range."""
    cell, z0, _ = designs()[design]
    pitch = (cell.lattice.dx, cell.lattice.dy)
    solver = ra.Solver(cell, ra.Mesh())
    read = dipoles if design == "dipoles" else single(design)
    for shape in CELLS:
        full, part = (read(shape, frequencies, tag, keep) for keep in (1.0, 0.7))
        for (group, step), z in full.items():
            for i, f in enumerate(frequencies):
                kt, theta = direction(f, step, shape, pitch)
                if not theta <= LIMIT[design] + 1.5:
                    continue
                w = ours(solver, f, kt, group)
                theirs, mine = vswr(scatter(z[i], z0)), vswr(scatter(w, z0))
                short = vswr(scatter(part[(group, step)][i], z0))
                for p in range(len(theirs)):
                    plane = (
                        "D"
                        if shape == "square"
                        else "E"
                        if (shape == "line-x") == (group[0] != "y")
                        else "H"
                    )
                    label = group[p] if design == "dipoles" else group
                    yield {
                        "port": label, "plane": plane, "step": step, "shape": shape, "f": f, "theta": theta,
                        "z": z[i], "ours": w, "theirs": theirs[p], "mine": mine[p], "short": short[p],
                    }  # fmt: skip


def main(words):
    """Print the comparison of one design and, if asked, store the openEMS curves."""
    design = next(w for w in words if not w.startswith("-"))
    tag = next((w[1:] for w in words if w.startswith("-") and not w.startswith("--")), "")
    lo, hi = designs()[design][2]
    f = np.arange(lo, hi + 1e6, 0.5e9)
    found = list(rows(design, f, f"-{tag}" if tag else ""))
    for r in found:
        gap = r["mine"] - r["theirs"]
        mark = " <-- over 0.3" if abs(gap) > 0.3 else ""
        print(f"{r['port']:5s} {r['plane']} {r['theta']:4.1f} deg {r['f'] / 1e9:4.1f} GHz  openEMS {r['theirs']:.3f} "
              f"(shorter record {r['short'] - r['theirs']:+.3f})  radiantarray {r['mine']:.3f}  {gap:+.3f}{mark}")  # fmt: skip
    for port in sorted({r["port"] for r in found}):
        for plane in "EHD":
            some = [r for r in found if r["port"] == port and r["plane"] == plane]
            if some:
                worst = max(some, key=lambda r: abs(r["mine"] - r["theirs"]))
                print(f"{port} {plane}: largest difference {worst['mine'] - worst['theirs']:+.3f} at {worst['f'] / 1e9:.1f} GHz, "
                      f"{worst['theta']:.1f} deg; worst VSWR openEMS {max(r['theirs'] for r in some):.2f}, "
                      f"radiantarray {max(r['mine'] for r in some):.2f}")  # fmt: skip
    if "--write" in words:
        DATA.mkdir(parents=True, exist_ok=True)
        with (DATA / f"{design}.csv").open("w", newline="") as handle:
            w = csv.writer(handle, lineterminator="\n")
            w.writerow(
                [
                    "port",
                    "plane",
                    "cells_x",
                    "cells_y",
                    "step_x",
                    "step_y",
                    "GHz",
                    "z (row by row, re and im)",
                ]
            )
            for r in found:
                if r["port"] == "y" and r["plane"] == "D":
                    continue  # the matrix is stored once
                values = [f"{v:.5g}" for q in r["z"].ravel() for v in (q.real, q.imag)]
                w.writerow(
                    [
                        r["port"],
                        r["plane"],
                        *CELLS[r["shape"]],
                        *r["step"],
                        f"{r['f'] / 1e9:g}",
                        *values,
                    ]
                )


if __name__ == "__main__":
    main(sys.argv[1:])
