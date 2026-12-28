"""Run one model inside the openEMS container: ``openems_run.py <folder> [threads]``.

Reads ``spec.json`` from the folder and leaves ``raw.npz`` there with the source signal and all
probe signals. It needs only numpy and the openEMS bindings.
"""

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from CSXCAD import ContinuousStructure
from openEMS import openEMS

folder = Path(sys.argv[1])
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 0
spec = json.loads((folder / "spec.json").read_text())
lo, hi = spec["band"]
fdtd = openEMS(NrTS=10**8, EndCriteria=1e-8, MaxTime=spec["duration"])
if "timestep_factor" in spec:
    fdtd.SetTimeStepFactor(spec["timestep_factor"])
# A Gaussian pulse on a sine has exactly no content at zero frequency. The usual cosine leaves a
# static charge or current on lossless metal that never decays. It is 9 dB down at the band edges.
middle, rate = (lo + hi) / 2, np.pi * (hi - lo) / 2
delay = 4 / rate
pulse = f"exp(-({rate}*(t-{delay}))^2)*sin({2 * np.pi * middle}*(t-{delay}))"
fdtd.SetCustomExcite(pulse, middle, hi + (hi - lo) / 2)
fdtd.SetBoundaryCond(spec["walls"])
csx = ContinuousStructure()
fdtd.SetCSX(csx)
grid = csx.GetGrid()
grid.SetDeltaUnit(1e-3)
for axis, lines in spec["lines"].items():
    grid.AddLine(axis, lines)


def corners(box):
    return [b[0] for b in box], [b[1] for b in box]


x, y = spec["lines"]["x"], spec["lines"]["y"]
for i, (z0, z1, eps) in enumerate(spec["layers"]):
    layer = csx.AddMaterial(f"layer{i}", epsilon=eps)
    layer.AddBox([x[0] - 1, y[0] - 1, z0], [x[-1] + 1, y[-1] + 1, z1], priority=1)
for i, part in enumerate(spec.get("materials", [])):
    filled = csx.AddMaterial(f"filled{i}", epsilon=part["eps"], kappa=part["kappa"])
    filled.SetIsotropy(False)  # otherwise the x value would count for all three directions
    filled.AddBox(*corners(part["box"]), priority=3)
metal = csx.AddMetal("metal")
for bx, by, z in spec["metal"]:
    metal.AddBox([bx[0], by[0], z], [bx[1], by[1], z], priority=10)
for i, source in enumerate(spec["sources"]):
    vector = [0.0, 0.0, 0.0]
    vector[source["axis"]] = source["amplitude"]
    exc = csx.AddExcitation(f"source{i}", exc_type=0, exc_val=vector)
    if "weight" in source:
        exc.SetWeightFunction(source["weight"])
    exc.AddBox(*corners(source["box"]), priority=5)
for probe in spec["voltage"]:
    csx.AddProbe(probe["name"], p_type=0).AddBox(*corners(probe["box"]))
for probe in spec["current"]:
    csx.AddProbe(probe["name"], p_type=1, norm_dir=probe["normal"]).AddBox(*corners(probe["box"]))

work = folder / "fdtd"
start = time.time()
fdtd.Run(str(work), cleanup=True, verbose=spec.get("verbose", 1), numThreads=threads)
elapsed = time.time() - start
out = {"signal": np.loadtxt(work / "et", comments="%"), "seconds": elapsed}
for probe in [*spec["voltage"], *spec["current"]]:
    out[probe["name"]] = np.loadtxt(work / probe["name"], comments="%")[:, :2]
np.savez_compressed(folder / "raw.npz", **out)
shutil.rmtree(work)
print(f"finished in {elapsed:.0f} s")
