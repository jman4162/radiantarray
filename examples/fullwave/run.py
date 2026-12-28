"""Start openEMS runs and turn their probe signals into port matrices.

The container image is ``radiantarray-openems:0.37.0``; ``README.md`` in this folder says how to
build it. Raw signals go to ``~/code/radiantarray-runs``.
"""

from __future__ import annotations

import json
import pickle
import subprocess
from pathlib import Path

import numpy as np

RUNS = Path.home() / "code" / "radiantarray-runs"
IMAGE = "radiantarray-openems:0.37.0"


def run(name, spec, ports=(), meta=None, duration=20e-9, threads=8, image=IMAGE):
    """Run a model for ``duration`` seconds of signal, unless the same model has been run."""
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    spec = {**spec, "duration": duration}
    text = json.dumps(spec)
    here = folder / "spec.json"
    if (folder / "raw.npz").exists() and here.exists() and here.read_text() == text:
        return folder
    (folder / "raw.npz").unlink(missing_ok=True)
    here.write_text(text)
    (folder / "ports.pkl").write_bytes(pickle.dumps((list(ports), meta)))
    script = Path(__file__).with_name("openems_run.py")
    (folder / "openems_run.py").write_text(script.read_text())
    command = ["docker", "run", "--rm", "-v", f"{folder}:/sim", image]
    with (folder / "run.log").open("w") as log:
        subprocess.run(
            [*command, "/sim/openems_run.py", "/sim", str(threads)],
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )  # fmt: skip
    return folder


def spectrum(record, frequencies, end=np.inf):
    """Fourier integral of a recorded signal, which fades out from ``end / 2`` to ``end``.

    A row of cells holds guided waves that never decay. Cutting them off would spill their energy
    into other frequencies; a smooth end keeps it where it is. ``end`` is the planned length of the
    run, not that of the record: a run whose fields have died out stops early, and is complete.
    """
    record = record[record[:, 0] <= end]
    t, v = record[:, 0], record[:, 1]
    if np.isfinite(end):
        v = v * (1 + np.cos(np.pi * np.clip(2 * t / end - 1, 0, 1))) / 2
    return np.exp(-2j * np.pi * np.outer(frequencies, t)) @ v * (t[1] - t[0])


def profile(kind, m, u, n):
    """Standing wave of phase step ``m pi / n`` at positions ``u``, counted in cells."""
    return (np.cos if kind == "even" else np.sin)(np.pi * m * np.asarray(u) / n)


def modes(folder, frequencies, keep=1.0):
    """Response of every gap to the driven one, per phase step.

    Returns ``{(gap name, mx, my): values}``: admittances for strips, impedances for slots,
    scattering parameters for lumped ports.
    """
    ports, meta = pickle.loads((folder / "ports.pkl").read_bytes())
    raw = np.load(folder / "raw.npz")
    spec = json.loads((folder / "spec.json").read_text())
    signal = raw["signal"]
    dt = signal[1, 0] - signal[0, 0]
    # The field added in step n is in the voltage recorded one step later.
    source = spectrum(signal, frequencies) * np.exp(-2j * np.pi * frequencies * dt)
    if "source_charge" in spec:
        # The update divides by the capacitance and half the loss of the cell, so both count.
        current = spec["source_charge"] / dt + spec.get("source_conductance", 0.0)
        source = source * current * np.exp(1j * np.pi * frequencies * dt)
    end = keep * spec["duration"]
    groups: dict[str, list] = {}
    for port in ports:
        total = sum(w * spectrum(raw[name], frequencies, end) for name, w in port.probes)
        groups.setdefault(port.name, []).append((port, total / source))

    def shape(port, m):
        value, weight = 1.0, 1.0
        kind = "even" if port.name[0] == meta["field"] else "odd"
        for k in (0, 1):
            lo, hi = meta["walls"][k]
            if not meta["whole"][k]:
                continue
            on_wall = min(abs(port.centre[k] - w) for w in (lo, hi)) < 1e-6
            weight *= 0.5 if on_wall else 1.0
            u = (port.centre[k] - lo) / meta["pitch"][k]
            value = value * profile(kind, m[k], u, meta["counts"][k])
        return value, weight

    out = {}
    drive = groups[meta["drive"]]
    first = next(p for p, _ in drive if p.cell == meta.get("source_cell", (0, 0)))
    nx, ny = meta["counts"]
    for m in np.ndindex(nx, ny):
        norm = sum(w * v**2 for v, w in (shape(p, m) for p, _ in drive))
        v0, w0 = shape(first, m)
        for name, group in groups.items():
            shapes = [shape(p, m) for p, _ in group]
            size = sum(w * v**2 for v, w in shapes)
            if size < 1e-9 or abs(v0) < 1e-9:
                continue
            got = sum(w * v * r for (v, w), (_, r) in zip(shapes, group, strict=True)) / size
            out[(name, *m)] = got * norm / (w0 * v0)
            if name == meta["drive"] and "loop_capacitance" in spec:
                out[(name, *m)] += 2j * np.pi * frequencies * spec["loop_capacitance"]
            if "resistance" in spec:  # scattering parameters of a lumped port
                out[(name, *m)] = 2 * out[(name, *m)] / spec["resistance"]
                if name == meta["drive"]:
                    out[(name, *m)] -= 1
    return out
