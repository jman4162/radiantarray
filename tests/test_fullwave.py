"""The worked designs, and one published design, against stored openEMS curves.

``examples/fullwave`` made the curves; nothing here runs openEMS. Each row holds the impedance
matrix at one phase step of a row or square of cells between mirror walls. The bar, 0.3 in VSWR,
was fixed before any run.
"""

import ast
import contextlib
import csv
import functools
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

import radiantarray as ra
from radiantarray.constants import C0

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "fullwave"
BAR = 0.3
CLOSE = 0.1
"""Allowed difference in S. The VSWR of the slots never leaves 1.0 to 1.4, so 0.3 there would pass a
solver that ignores the scan angle. This second bar was set afterwards to rule such solvers out."""
ROWS = {"dipoles": 145, "slots": 137, "syed": 92}


def example(name, folder="examples"):
    """Import a script from ``examples`` without installing it."""
    sys.path.insert(0, str(ROOT / folder))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.pop(0)


def scatter(z, z0):
    """Scattering matrix of an impedance matrix."""
    one = z0 * np.eye(len(z))
    return (z - one) @ np.linalg.inv(z + one)


def vswr(s):
    """VSWR per port, with power sent to the other port counted as mismatch."""
    gamma = np.linalg.norm(s, axis=0)
    return (1 + gamma) / (1 - gamma)


def curves(design):
    """Rows of one stored file with the matrix unpacked."""
    with (DATA / f"{design}.csv").open() as handle:
        for row in list(csv.reader(handle))[1:]:
            values = np.array(row[7:], dtype=float)
            size = round(np.sqrt(len(values) / 2))
            z = (values[::2] + 1j * values[1::2]).reshape(size, size)
            yield row[0], row[1], [int(v) for v in row[2:6]], float(row[6]) * 1e9, z


@functools.cache
def solver(name):
    """Solver and reference impedance of a worked design."""
    if name == "validate_published":
        return ra.Solver(example(name).syed_table3()[0], ra.Mesh()), 70.0
    design = example(name)
    return ra.Solver(design.build(**design.DESIGN), ra.Mesh()), design.Z0


@functools.cache
def solve(name, f, kx, ky):
    """Impedance matrix from radiantarray; the two ports of the dipoles share their solves."""
    return solver(name)[0].solve(f, np.array([kx, ky])).z


def check(name, design, plane, port):
    """Compare radiantarray with openEMS at every stored point of one plane."""
    lattice, z0 = solver(name)[0].cell.lattice, solver(name)[1]
    stored = list(curves(design))
    assert len(stored) == ROWS[design]
    found = 0
    for label, cut, (nx, ny, mx, my), f, theirs in stored:
        if (label, cut) != (port, plane):
            continue
        kx, ky = np.pi * mx / nx / lattice.dx, np.pi * my / ny / lattice.dy
        assert np.hypot(kx, ky) < 2 * np.pi * f / C0
        ours = solve(name, f, kx, ky)
        if theirs.shape != ours.shape:
            i = "xy".index(label)
            ours = ours[i : i + 1, i : i + 1]
        a, b = scatter(ours, z0), scatter(theirs, z0)
        assert np.abs(vswr(a) - vswr(b)).max() < BAR, (f, kx, ky)
        assert np.abs(a - b).max() < CLOSE, (f, kx, ky)
        found += 1
    assert found


@pytest.mark.parametrize(
    ("port", "plane"), [("x", "E"), ("x", "H"), ("y", "E"), ("y", "H"), ("xy", "D")]
)
def test_dipoles_against_openems(port, plane):
    check("dual_pol_tcda", "dipoles", plane, port)


@pytest.mark.parametrize(
    ("patches", "plane"), [("gap", "E"), ("gap", "H"), ("gap", "D"), ("patch", "E")]
)
def test_slots_against_openems(patches, plane):
    """A gap between patches, or a patch, over the middle of the feed.

    radiantarray does not know which, so both must agree with it. The second has only been run in
    the E-plane.
    """
    check("connected_slot_octave", "slots", plane, patches)


@pytest.mark.parametrize("plane", ["E", "H"])
def test_published_slots_against_openems(plane):
    """Table III of Syed et al., where radiantarray misses the printed CST curves by up to 0.73.

    Both solvers get the same reading of the paper here. The openEMS grid draws the 0.20 mm patch
    gaps as 0.19 mm; that small difference is left in.
    """
    check("validate_published", "syed", plane, "gap")


@pytest.mark.parametrize(("name", "points"), [("EMerge", 30), ("EdgeFEM", 14)])
def test_openems_against_finite_elements(name, points):
    """Stored results only: this checks the evidence, not the package."""
    with (DATA / "other_solvers.csv").open() as handle:
        rows = [r for r in list(csv.reader(handle))[1:] if r[0] == name]
    assert len(rows) == points
    assert max(abs(float(r[-1]) - float(r[-2])) for r in rows) < BAR


def test_openems_got_the_dimensions_on_paper():
    """The models are drawn from the package's own cells, so these heights are typed in by hand.

    Slots from the table of ``examples/connected_slot_octave.py`` and of Table III, in millimetres above
    ground: the slots, then the sheets of three slabs.
    """
    jobs = example("jobs", "examples/fullwave")
    heights = {
        "slots": [3.81, 4.41, 4.537, 4.664, 4.791, 4.918, 5.648, 6.028, 6.408, 6.788, 7.168, 7.548,
                  9.748, 11.198, 12.648],
        "syed": [1.8, 2.25, 2.377, 2.504, 2.631, 2.758, 3.258, 3.591, 3.924, 4.257, 4.59, 4.923,
                 5.253, 7.253, 9.253],
    }  # fmt: skip
    # From one slot edge to the next, and from one patch edge to the next in the lowest sheet.
    spans = {"slots": ([0.765, 7.885], [0.095, 1.635]), "syed": ([0.35, 8.96], [0.095, 1.767])}
    for name, want in heights.items():
        (spec, *_), _ = jobs.prepare(**jobs.table()[f"{name}-gap-one"])
        assert sorted({round(m[2], 6) for m in spec["metal"]}) == pytest.approx(want)
        slot, patch = spans[name]
        assert any(m[0] == pytest.approx(slot) for m in spec["metal"] if m[2] == want[0])
        assert any(m[:2] == [pytest.approx(patch)] * 2 for m in spec["metal"] if m[2] == want[1])


def test_the_other_solvers_use_the_stored_design():
    """``emerge_dipoles.py`` and ``edgefem_dipoles.py`` cannot import the design, so they repeat it."""
    design = example("dual_pol_tcda").DESIGN
    want = {
        "D": design["pitch"], "W": design["width"], "FEED": design["feed"], "TIP": design["tip"],
    }  # fmt: skip
    layers = [
        (design["height"], 1.0), (0.254e-3, 2.2), (design["cover1"], design["eps1"]),
        (design["cover2"], design["eps2"]),
    ]  # fmt: skip
    for name in ("emerge_dipoles", "edgefem_dipoles"):
        text = (ROOT / "examples" / "fullwave" / f"{name}.py").read_text()
        given = {}
        for node in ast.parse(text).body:
            if isinstance(node, ast.Assign):
                with contextlib.suppress(ValueError):  # not a plain number or list
                    value, target = ast.literal_eval(node.value), node.targets[0]
                    names = target.elts if isinstance(target, ast.Tuple) else [target]
                    values = value if isinstance(target, ast.Tuple) else [value]
                    given |= {n.id: v for n, v in zip(names, values, strict=True)}
        for key, value in want.items():
            assert given[key] * 1e-3 == pytest.approx(value), (name, key)
        assert given["CAP"] == pytest.approx(design["capacitance"])
        assert given["Z0"] == example("dual_pol_tcda").Z0
        assert [(t * 1e-3, e) for t, e in given["LAYERS"]] == [
            (pytest.approx(t), pytest.approx(e)) for t, e in layers
        ]
