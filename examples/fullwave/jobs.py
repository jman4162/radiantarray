"""The openEMS runs behind ``docs/validation.md``.

    python jobs.py puma dipoles slots syed      run what is missing, two at a time
    python jobs.py --list                       show the jobs and their size

A job is named after the design, the field direction, the line or square of cells, and the gap that
is driven. ``fine`` and ``finest`` jobs repeat one with smaller cells, ``absorber`` jobs with a
thicker absorber, the ``moved`` job with another cell driven.
"""

import dataclasses
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from cells import Resolution, build, designs
from run import RUNS, run

LINES = {
    "line-x": ((5, 1), (True, False)),
    "line-y": ((1, 5), (False, True)),
    "square": ((3, 3), (True, True)),
    "one": ((1, 1), (False, False)),
}
# The lowest guided wave of a row never decays. If its field reaches the absorber, openEMS feeds it
# energy and the run diverges, so the rows need the absorber far away. See README.md.
MESH = {
    "puma": Resolution(edge=0.07, largest=0.3, vertical=0.07, air=8),
    "dipoles": Resolution(air=45, absorber=20),
    # Patch sheets need thin cells above and below them: see patch_check.py.
    "slots": Resolution(air=40, absorber=16, vertical=0.08, layer_cells=4),
    "syed": Resolution(air=40, absorber=16, vertical=0.08, layer_cells=4),
}
DURATION = {"puma": 20e-9, "dipoles": 20e-9, "slots": 10e-9, "syed": 10e-9}


def finer(res, scale=0.7):
    """Smaller cells everywhere."""
    return dataclasses.replace(
        res,
        edge=res.edge * scale, largest=res.largest * scale, vertical=res.vertical * scale,
        layer_cells=res.layer_cells + 1, gap_cells=res.gap_cells + 1, waves=res.waves / scale,
    )  # fmt: skip


def table():
    """All jobs: name to keyword arguments of ``prepare``."""
    jobs = {"puma-x-line-8": {"design": "puma", "axis": "x", "cells": ((8, 1), (True, False)),
                              "drive": "x feed"}}  # fmt: skip
    for axis in "xy":
        for gap in ("feed", "tip"):
            for shape in ("one", "line-x", "line-y", "square"):
                jobs[f"dipoles-{axis}-{shape}-{gap}"] = {
                    "design": "dipoles", "axis": axis if shape != "square" else "x",
                    "cells": LINES[shape], "drive": f"{axis} {gap}",
                }  # fmt: skip
        for gap in ("feed", "tip"):
            jobs[f"dipoles-current-{axis}-{gap}"] = {
                "design": "dipoles", "axis": axis, "cells": LINES["one"],
                "drive": f"{axis} {gap}", "feed": "current",
            }  # fmt: skip
        for shape in ("line-x", "line-y", "square"):
            jobs[f"dipoles-lumped-{axis}-{shape}"] = {
                "design": "dipoles", "axis": axis if shape != "square" else "x",
                "cells": LINES[shape], "drive": f"{axis} feed", "feed": 94.0,
            }  # fmt: skip
    for design in ("slots", "syed"):
        for patches in ("gap", "patch"):
            for shape in ("one", "line-x", "line-y", "square"):
                if design == "slots" or shape != "square":
                    jobs[f"{design}-{patches}-{shape}"] = {
                        "design": design, "axis": "x", "cells": LINES[shape],
                        "drive": "x feed", "patches": patches,
                    }  # fmt: skip
    # The response to a phase step must not depend on which cell of the row is driven.
    moved = "dipoles-x-line-y-feed"
    jobs[f"{moved}-moved"] = {**jobs[moved], "source": (0, 1)}
    for name, job in list(jobs.items()):
        jobs[f"{name}-fine"] = {**job, "refine": 1}
        jobs[f"{name}-finest"] = {**job, "refine": 2}
        jobs[f"{name}-absorber"] = {**job, "farther": True}
    return jobs


def prepare(
    design, axis, cells, drive,
    patches="gap", refine=0, farther=False, feed="uniform", source=(0, 0),
):  # fmt: skip
    """Model, ports and description of one job."""
    cell, _, band = designs()[design]
    res = MESH[design]
    for _ in range(refine):
        res = finer(res)
    if farther:
        res = dataclasses.replace(res, air=res.air * 1.3, absorber=res.absorber + 8)
    return build(cell, axis, *cells, drive, band, res, patches, feed, source), DURATION[design]


def start(name, job, threads):
    """Run one job and say how long it took."""
    (spec, ports, meta), duration = prepare(**job)
    began = time.time()
    run(name, spec, ports, meta, duration, threads)
    return f"{name}: {(time.time() - began) / 60:.1f} min"


def main(words):
    """Run every job whose name starts with one of the words; a word with ``=`` is exact."""
    jobs = table()
    exact = [w[1:] for w in words if w.startswith("=")]
    starts = tuple(w for w in words if w[0] not in "=-")
    chosen = {
        n: j for n, j in jobs.items()
        if n in exact or (starts and n.startswith(starts) and not n.endswith(("fine", "finest", "absorber", "moved")))
    }  # fmt: skip
    if "--list" in words:
        for name, job in jobs.items():
            (spec, *_), _ = prepare(**job)
            print(name, np.prod([len(v) for v in spec["lines"].values()]) / 1e6, "M cells")
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        for line in pool.map(lambda item: start(*item, threads=4), chosen.items()):
            print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
