"""Print every published comparison with its tolerance and whether it is met.

    python examples/validate_published.py

The tolerances were fixed before the solver was written. Values marked "read" were taken from
printed curves by eye. The EdgeCEM row needs ``pip install edgecem``.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import radiantarray as ra
from radiantarray.constants import C0, ETA0
from radiantarray.slot_model import slot_impedance

F = 10e9
LAM = C0 / F
MM = 1e-3
E, D, H = 0.0, np.pi / 4, np.pi / 2
THIN = ra.Mesh(36, 1, 1.5)
FINE = ra.Mesh(36, 4, 1.0)
rows = []


def add(what, source, got, want, tolerance, unit="", relative=False):
    """Record one comparison."""
    error = abs(got - want) / abs(want) if relative else abs(got - want)
    limit = f"{tolerance:.0%}" if relative else f"{tolerance:g}{unit}"
    shown = f"{error:.2%}" if relative else f"{error:.3f}" if not unit else f"{error:.2f}{unit}"
    rows.append((what, source, f"{want:g}", f"{got:.4g}", shown, limit, error <= tolerance))


def solve(solver, frequency, theta, phi):
    """Port impedance matrix at a scan angle in degrees and a plane in radians."""
    return solver.solve(frequency, ra.Lattice.scan_wavevector(frequency, np.radians(theta), phi))


def blind(solver, frequency, phi, lo, hi):
    """Scan angle of the largest reflection when matched at broadside, to 0.1 degree."""
    zb = solve(solver, frequency, 0, 0).z[0, 0]

    def peak(angles):
        z = np.array([solve(solver, frequency, t, phi).z[0, 0] for t in angles])
        return float(angles[np.argmax(np.abs((z - zb) / (z + np.conj(zb))))])

    near = peak(np.arange(lo, hi + 0.5, 1.0))  # 2 degrees would step over the PUMA spot
    return peak(np.arange(near - 1, near + 1.05, 0.1))


def sheet_cell():
    """Strips joined end to end on a lattice far below a wavelength."""
    p = LAM / 60
    strip = ra.Sheet(0, [ra.Rect.centred(0, 0, p, p / 2)], [ra.Port("x", 0, 0, "x", p / 4)])
    return ra.UnitCell(ra.Lattice(p, p), ra.Stack([ra.Layer(p)], ground=False), [strip])


def pozar_cell(d, length):
    """Printed dipole of Pozar and Schaubert; dimensions in wavelengths."""
    slab = [ra.Layer(d * LAM, 2.55)]
    return ra.printed_dipole(LAM / 2, LAM / 2, length * LAM, 0.002 * LAM, 0.02 * LAM, slab)


def puma_cell(radius):
    """Coupled dipoles between slabs with holes of ``radius`` in mm."""
    d = 6.8 * MM
    slab = [ra.Layer(3.175 * MM, 2.2 - np.pi * (radius * MM) ** 2 / d**2 * 1.2)]
    return ra.printed_dipole(d, d, 6.6 * MM, 1.2 * MM, 0.4 * MM, slab, slab)


def thin_slot_cell():
    """Connected slots thin enough for the closed form."""
    return ra.connected_slot(0.45 * LAM, 0.45 * LAM, 0.005 * LAM, 0.05 * LAM, [ra.Layer(0.2 * LAM)])


def syed_table1():
    """Connected slots under one five-sheet slab; the cell and its slab."""
    slab = ra.ArtificialDielectric(LAM / 10.7, LAM / 111, LAM / 157.3, 5, lead=LAM / 78.7)
    p = LAM / 2.15
    cell = ra.connected_slot(p, p, LAM / 47.5, LAM / 11.1, [ra.Layer(LAM / 12.5)], [slab])
    return cell, slab


# VSWR of the design below at 7, 8, ... 14 GHz, read from the CST curves of the paper.
SYED_CST = {
    "broadside": [1.08, 1.06, 1.10, 1.16, 1.25, 1.33, 1.42, 1.60],
    "E 50": [1.35, 1.10, 1.37, 1.53, 1.55, 1.43, 1.40, 1.60],
    "H 50": [1.60, 1.72, 1.78, 1.76, 1.66, 1.57, 1.53, 1.63],
}


def syed_table3():
    """The octave-band design of Tables II and III; the cell and its slabs."""
    p = 1.862 * MM
    slabs = [
        ra.ArtificialDielectric(p, 0.19 * MM, 0.127 * MM, 5, 0.45 * MM, eps_r=2.2),
        ra.ArtificialDielectric(p, 0.2 * MM, 0.333 * MM, 6, 0.5 * MM),
        ra.ArtificialDielectric(p, 0.4 * MM, 2 * MM, 3, 0.33 * MM),
    ]
    back = [ra.Layer(1.8 * MM, 1.4)]
    return ra.connected_slot(9.31 * MM, 9.31 * MM, 0.7 * MM, 3.5 * MM, back, slabs), slabs


def free_dipole_cell():
    """The dipoles in air that EdgeCEM solves as a finite array."""
    length = 0.46 * LAM
    return ra.printed_dipole(
        0.5 * LAM, 0.5 * LAM, length, 0.04 * LAM, length / 40, [ra.Layer(0.1 * LAM)], ground=False
    )


def current_sheet():
    """Resistance and cross-polarization of an ideal current sheet."""
    cell = sheet_cell()
    solver, t = ra.Solver(cell), np.radians(60)
    source = "Wheeler current sheet"
    add("E-plane R at 60 deg, ohm", source, solve(solver, F, 60, E).z[0, 0].real,
        ETA0 / 2 * np.cos(t), 0.01, relative=True)  # fmt: skip
    add("H-plane R at 60 deg, ohm", source, solve(solver, F, 60, H).z[0, 0].real,
        ETA0 / 2 / np.cos(t), 0.01, relative=True)  # fmt: skip
    scan = ra.sweep(cell, F, ([t], [D]), z0=188, check_mesh=False)
    want = 20 * np.log10((1 - np.cos(t)) / (1 + np.cos(t)))
    add("D-plane cross-pol at 60 deg, dB", source, scan.cross_pol_db[0, 0, 0], want, 0.1, " dB")


def pozar():
    """Printed dipoles on a grounded slab."""
    source = "Pozar and Schaubert 1984"
    for figure, d, length, r, angles in (
        (3, 0.19, 0.39, 75, [("E", E, 45.8)]),
        (5, 0.26, 0.379, 11, [("E", E, 37.2), ("H", H, 66.2)]),
    ):
        solver = ra.Solver(pozar_cell(d, length), THIN)
        add(f"Fig. {figure} broadside R, ohm", source, solve(solver, F, 0, 0).z[0, 0].real, r,
            0.05, relative=True)  # fmt: skip
        for name, phi, want in angles:
            got = blind(solver, F, phi, 30, 72)
            add(f"Fig. {figure} {name}-plane blind angle, deg", source, got, want, 0.75, " deg")


def puma():
    """Coupled dipoles between perforated slabs."""
    for radius, want in ((0, 39.3), (0.5, 39.8), (1.5, 43.7), (2.5, 53.8)):
        got = blind(ra.Solver(puma_cell(radius), FINE), 21.5e9, E, 32, 62)
        add(f"Table IV blind angle, holes of {radius} mm, deg",
            "Holland and Vouvakis 2012, HFSS", got, want, 1.5, " deg")  # fmt: skip


def slots():
    """Connected slots: the closed form, then the two designs of Syed et al."""
    pitch, width, gap = 0.45 * LAM, 0.005 * LAM, 0.05 * LAM
    cell = thin_slot_cell()
    solver, worst = ra.Solver(cell, ra.Mesh().refined()), 0.0
    for f in (F / 2, F):
        for theta, phi in ((0, 0), (50, E), (50, H)):
            exact = slot_impedance(cell.stack, 1, pitch, pitch, width, gap, f,
                                   np.radians(theta), phi)  # fmt: skip
            worst = max(worst, abs(solve(solver, f, theta, phi).z[0, 0] / exact - 1))
    add("Slot impedance, largest relative error", "closed form, thin slot", worst, 0, 0.03)

    source = "Syed et al. 2016, CST, read"
    cell, slab = syed_table1()
    solver = ra.Solver(cell)
    for name, theta, phi, want in (("broadside", 0, 0, 0.47), ("E 50", 50, E, 0.71),
                                   ("H 50", 50, H, 0.665)):  # fmt: skip
        x = np.arange(want - 0.08, want + 0.08, 0.005)
        r = [solve(solver, v * F, theta, phi).z[0, 0].real for v in x]
        add(f"Table I resonance f / f0, {name}", source, x[np.argmax(r)], want, 0.05,
            relative=True)  # fmt: skip

    cell, slabs = syed_table3()
    for item, want in zip([slab, *slabs], (8.4, 16.5, 5.5, 1.72), strict=True):
        add("Effective permittivity of a patch slab", "Syed et al. 2016, their model",
            item.effective_permittivity, want, 0.08, relative=True)  # fmt: skip
    solver = ra.Solver(cell)
    for name, theta, phi in (("broadside", 0, 0), ("E 50", 50, E), ("H 50", 50, H)):
        curve = SYED_CST[name]
        z = np.array([solve(solver, f * 1e9, theta, phi).z[0, 0] for f in range(7, 15)])
        g = np.abs((z - 70) / (z + 70))
        worst = np.abs((1 + g) / (1 - g) - curve).max()
        add(f"Table III, largest VSWR error 7-14 GHz, {name}", source, worst, 0, 0.3)


def edgecem():
    """Couplings of the centre element of an 11 by 11 array of free-space dipoles."""
    try:
        from edgecem.array import FiniteArray
        from edgecem.primitives import strip_dipole
    except ImportError:
        print("EdgeCEM is not installed; skipping its rows")
        return
    pitch, length, width = 0.5 * LAM, 0.46 * LAM, 0.04 * LAM
    ours = ra.mutual_coupling(free_dipole_cell(), F, (10, 10), z0=70)
    finite = FiniteArray.rectangular(strip_dipole(length, width, 20), 11, 11, pitch, pitch)
    theirs = finite.solve(F, z0=70.0)
    error = np.abs(ours.s[5:16, 5:16, 0, 0] - theirs.s[:, 60].reshape(11, 11)).max()
    add("Couplings of the centre element, largest error", "EdgeCEM 0.1.0", error, 0, 0.05)
    worst = 0.0
    for theta, phi in ((0, 0), (30, E), (30, H), (60, H)):
        window = ours.active(11, 11, np.radians(theta), phi)[5, 5, 0, 0]
        full = theirs.active_reflection(theirs.steering_weights(np.radians(theta), phi))[60]
        worst = max(worst, abs(abs(window) - abs(full)))
    add(
        "Active reflection of the centre element, largest error in magnitude",
        "EdgeCEM 0.1.0",
        worst,
        0,
        0.05,
    )


def refinement():
    """Change in Z when the mesh of each benchmark is refined, at broadside and 50 degrees."""
    worst = 0.0
    for cell, f, mesh in (
        (sheet_cell(), F, ra.Mesh()),
        (pozar_cell(0.19, 0.39), F, THIN),
        (pozar_cell(0.26, 0.379), F, THIN),
        (puma_cell(0), 21.5e9, FINE),
        (puma_cell(2.5), 21.5e9, FINE),
        (thin_slot_cell(), F, ra.Mesh()),
        (syed_table1()[0], F, ra.Mesh()),
        (syed_table3()[0], 14e9, ra.Mesh()),
        (free_dipole_cell(), F, ra.Mesh()),
    ):
        coarse, fine = ra.Solver(cell, mesh), ra.Solver(cell, mesh.refined())
        for theta, phi in ((0, 0), (50, E), (50, H)):
            z = [solve(s, f, theta, phi).z[0, 0] for s in (coarse, fine)]
            worst = max(worst, abs(z[0] / z[1] - 1))
    add("Largest change in Z on a finer mesh, all of the above", "own mesh", worst, 0, 0.03)


def default_mesh():
    """What the Pozar and PUMA cells would change by on the default mesh, as text."""
    found = []
    for name, cell, f in (
        ("Fig. 3", pozar_cell(0.19, 0.39), F),
        ("Fig. 5", pozar_cell(0.26, 0.379), F),
        ("Table IV without holes", puma_cell(0), 21.5e9),
        ("Table IV with the largest holes", puma_cell(2.5), 21.5e9),
    ):
        coarse, fine = ra.Solver(cell), ra.Solver(cell, ra.Mesh().refined())
        change = max(
            abs(solve(coarse, f, t, p).z[0, 0] / solve(fine, f, t, p).z[0, 0] - 1)
            for t, p in ((0, 0), (50, E), (50, H))
        )
        found.append(f"{name} {change:.1%}")
    return "Change in Z on refining the default mesh: " + ", ".join(found)


def run(part):
    """Rows of one part, for a process of its own."""
    rows.clear()
    part()
    return list(rows)


def main():
    """Run everything and print a Markdown table."""
    with ProcessPoolExecutor(6) as pool:
        note = pool.submit(default_mesh)
        for found in list(pool.map(run, (current_sheet, pozar, puma, slots, edgecem, refinement))):
            rows.extend(found)
    print("| Quantity | Source | Reference | Ours | Error | Bar | Met |")
    print("|---|---|---|---|---|---|---|")
    for *text, met in rows:
        print("| " + " | ".join(text) + f" | {'yes' if met else '**no**'} |")
    print(f"\n{sum(r[-1] for r in rows)} of {len(rows)} within tolerance")
    print(note.result())


if __name__ == "__main__":
    main()
