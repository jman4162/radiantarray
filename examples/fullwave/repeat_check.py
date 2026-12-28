"""openEMS against itself: finer cells, a thicker and farther absorber, another cell driven.

One cell between mirror walls is enough for broadside, where both designs have their highest VSWR.
The x port of the dipoles has its highest at 54 degrees in the H-plane, so that row is repeated
too. The bar is 0.1 in VSWR; above it a comparison with openEMS would say nothing.

    python repeat_check.py
"""

import json

import numpy as np
from cells import designs
from compare import LIMIT, as_drawn, dipoles, direction, ours, scatter, single, vswr
from jobs import prepare, table
from run import RUNS, modes

import radiantarray as ra

BAR = 0.1
REPEATS = [  # design, port or patch alignment, repeated shape, shape of the first run
    ("dipoles", "x", "one", "line-x"),
    ("dipoles", "y", "one", "line-x"),
    ("dipoles", "x", "line-y", "line-y"),
    ("slots", "gap", "one", "one"),
    ("slots", "patch", "one", "one"),
    ("syed", "gap", "one", "one"),
    ("syed", "patch", "one", "one"),
]


def current(name):
    """Whether a run is of the model that ``jobs.py`` describes now, not of an older one."""
    folder = RUNS / name
    if name not in table() or not (folder / "raw.npz").exists():
        return False
    (spec, *_), duration = prepare(**table()[name])
    return (folder / "spec.json").read_text() == json.dumps({**spec, "duration": duration})


def repeats():
    """Print the largest change of each repeat inside the scan range."""
    for design, port, shape, base in REPEATS:
        cell, z0, (lo, hi) = designs()[design]
        pitch = (cell.lattice.dx, cell.lattice.dy)
        f = np.arange(lo, hi + 1e6, 0.5e9)
        read = dipoles if design == "dipoles" else single(design)
        gaps = ("-feed", "-tip") if design == "dipoles" else ("",)
        first = read(base, f)
        for tag in ("-fine", "-finest", "-absorber"):
            title = f"{design:8s}{port:6s}{shape:7s}{tag[1:]:9s}"
            if not all(current(f"{design}-{port}-{shape}{g}{tag}") for g in gaps):
                continue
            points = []
            for (group, step), z in read(shape, f, tag).items():
                if group != port:
                    continue
                a, b = (vswr(scatter(v, z0))[:, 0] for v in (first[(group, step)], z))
                angles = [direction(v, step, shape, pitch)[1] for v in f]
                points += [
                    (q - p, p, q, v, t)
                    for p, q, v, t in zip(a, b, f, angles, strict=True)
                    if t <= LIMIT[design] + 1.5
                ]
            change, *_, v, t = max(points, key=lambda r: abs(r[0]))
            _, before, after, vw, tw = max(points, key=lambda r: r[1])
            print(
                f"{title} largest change {change:+.3f} at {v / 1e9:4.1f} GHz, {t:4.1f} deg, "
                f"{'within' if abs(change) < BAR else 'OVER'} {BAR}; highest VSWR {before:.3f} "
                f"({vw / 1e9:.1f} GHz, {tw:.1f} deg) becomes {after:.3f}"
            )


def top_of_the_band():
    """Print the slots at 14 GHz and broadside for each mesh and patch alignment."""
    f = np.array([14e9])
    for design in ("slots", "syed"):
        cell, z0, _ = designs()[design]
        here = ra.Solver(as_drawn(cell, RUNS / f"{design}-gap-one"), ra.Mesh())
        mine = vswr(scatter(ours(here, f[0], np.zeros(2), "x"), z0))[0]
        print(f"{design} at 14 GHz, broadside: radiantarray {mine:.3f}")
        for patches in ("gap", "patch"):
            found = []
            for tag in ("", "-fine", "-finest"):
                name = f"{design}-{patches}-one{tag}"
                if current(name):
                    z = modes(RUNS / name, f)[("x feed", 0, 0)][:, None, None]
                    found.append(f"{vswr(scatter(z, z0))[0, 0]:.3f}")
            print(f"    openEMS, {patches} over the middle of the feed: {', '.join(found)}")


def moved():
    """Print how much the response of a row depends on which of its cells is driven."""
    name = "dipoles-x-line-y-feed"
    if not current(f"{name}-moved"):
        return
    f = np.arange(3, 9.1, 0.5) * 1e9
    a, b = (modes(RUNS / n, f) for n in (name, f"{name}-moved"))
    same = [k for k in a if k in b]
    worst = max(np.abs(a[k] / b[k] - 1).max() for k in same)
    print(f"another cell driven: {len(same)} admittances, largest relative change {worst:.1e}")


if __name__ == "__main__":
    repeats()
    top_of_the_band()
    moved()
