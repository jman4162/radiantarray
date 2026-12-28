"""openEMS against itself, on finer cells and with a thicker, farther absorber.

One cell between mirror walls is enough for broadside, where both designs have their highest VSWR.
The x port of the dipoles has its highest at 54 degrees in the H-plane, so that row is repeated
too. The bar is 0.1 in VSWR; above it a comparison with openEMS would say nothing.

    python repeat_check.py
"""

import json

import numpy as np
from cells import designs
from compare import LIMIT, dipoles, direction, scatter, single, vswr
from jobs import prepare, table
from run import RUNS

BAR = 0.1
REPEATS = [  # design, port or patch alignment, repeated shape, shape of the first run
    ("dipoles", "x", "one", "line-x"),
    ("dipoles", "y", "one", "line-x"),
    ("dipoles", "x", "line-y", "line-y"),
    ("slots", "gap", "one", "line-x"),
    ("syed", "gap", "one", "line-x"),
]


def current(name):
    """Whether a run is of the model that ``jobs.py`` describes now, not of an older one."""
    folder = RUNS / name
    if not (folder / "raw.npz").exists():
        return False
    (spec, *_), duration = prepare(**table()[name])
    return (folder / "spec.json").read_text() == json.dumps({**spec, "duration": duration})


def main():
    """Print the largest change of each repeat inside the scan range."""
    for design, port, shape, base in REPEATS:
        cell, z0, (lo, hi) = designs()[design]
        pitch = (cell.lattice.dx, cell.lattice.dy)
        f = np.arange(lo, hi + 1e6, 0.5e9)
        read = dipoles if design == "dipoles" else single(design)
        gaps = ("-feed", "-tip") if design == "dipoles" else ("",)
        first = read(base, f)
        for tag in ("-fine", "-absorber"):
            title = f"{design:8s}{port:4s}{shape:7s}{tag[1:]:9s}"
            if not all(current(f"{design}-{port}-{shape}{g}{tag}") for g in gaps):
                print(f"{title} not run yet")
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


if __name__ == "__main__":
    main()
