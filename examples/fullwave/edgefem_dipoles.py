"""The dual-polarized dipoles at broadside in EdgeFEM, one quarter of a cell between mirror walls.

Run it in EdgeFEM's own environment with gmsh: ``python edgefem_dipoles.py [scale] [out.csv]``.
EdgeFEM has no scan angle between mirror walls and no lumped capacitor, so both gaps of a dipole
are ports and the capacitor is joined afterwards. The gap carries a uniform current. The numbers
repeat ``DESIGN`` of ``examples/dual_pol_tcda.py``; ``tests/test_fullwave.py`` checks them.
"""

import csv
import itertools
import sys
import tempfile
import time
from pathlib import Path

import edgefem as ef
import gmsh
import numpy as np

MM = 1e-3
D, W, FEED, TIP, CAP = 12.34, 4.62, 2.90, 1.03, 0.378e-12
LAYERS = [(14.47, 1.0), (0.254, 2.2), (6.15, 3.96), (11.89, 1.80)]
AIR = 10.0
Z0 = 94.0
C0 = 299792458.0
METAL, GROUND, SKY, X_FEED, X_TIP, Y_FEED, Y_TIP, X_WALLS, Y_WALLS = range(1, 10)
VOLUME = 100
H = D / 2


def rectangles(levels):
    """Metal and gaps of a quarter cell: tag, x range, y range, height."""
    w, f, t = W / 2, FEED / 2, TIP / 2
    low, high = levels[1], levels[2]
    return [
        (X_FEED, (0, f), (0, w), low), (METAL, (f, H - t), (0, w), low), (X_TIP, (H - t, H), (0, w), low),
        (Y_TIP, (H - w, H), (0, t), high), (METAL, (H - w, H), (t, H - f), high), (Y_FEED, (H - w, H), (H - f, H), high),
    ]  # fmt: skip


def mesh(path, layers, parts, fine, coarse, ground=True):
    """Tetrahedra that follow every layer, strip and gap."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    z = np.concatenate([[0], np.cumsum([t for t, _ in layers])])
    boxes = [(3, occ.addBox(0, 0, a, H, H, b - a)) for a, b in itertools.pairwise(z)]
    plates = [
        (2, occ.addRectangle(x[0], y[0], h, x[1] - x[0], y[1] - y[0])) for _, x, y, h in parts
    ]
    occ.fragment(boxes, plates)
    occ.synchronize()
    tags = {}
    for _, s in gmsh.model.getEntities(2):
        x, y, h = occ.getCenterOfMass(2, s)
        lo_hi = gmsh.model.getBoundingBox(2, s)
        flat = lo_hi[5] - lo_hi[2] < 1e-3
        name = None
        if flat and h < 1e-6:
            name = GROUND if ground else SKY
        elif flat and h > z[-1] - 1e-6:
            name = SKY
        elif flat:
            for tag, rx, ry, rz in parts:
                if abs(h - rz) < 1e-6 and rx[0] < x < rx[1] and ry[0] < y < ry[1]:
                    name = tag
        elif min(x, H - x) < 1e-6:
            name = X_WALLS
        elif min(y, H - y) < 1e-6:
            name = Y_WALLS
        if name:
            tags.setdefault(name, []).append(s)
    for tag, faces in tags.items():
        gmsh.model.addPhysicalGroup(2, faces, tag)
    for _, v in gmsh.model.getEntities(3):
        i = int(np.searchsorted(z, occ.getCenterOfMass(3, v)[2])) - 1
        gmsh.model.addPhysicalGroup(3, [v], VOLUME + i)
    metal = [
        f for tag, faces in tags.items() if tag == METAL or X_FEED <= tag <= Y_TIP for f in faces
    ]
    field = gmsh.model.mesh.field
    near = field.add("Distance")
    edges = {abs(c[1]) for f in metal for c in gmsh.model.getBoundary([(2, f)])}
    field.setNumbers(near, "CurvesList", list(edges))
    field.setNumber(near, "Sampling", 60)
    size = field.add("Threshold")
    for key, value in (("InField", near), ("SizeMin", fine), ("SizeMax", coarse),
                       ("DistMin", fine), ("DistMax", 5 * coarse)):  # fmt: skip
        field.setNumber(size, key, value)
    field.setAsBackgroundMesh(size)
    for key in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber(f"Mesh.{key}", 0)
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.ScalingFactor", MM)
    gmsh.write(str(path))
    gmsh.finalize()


def impedance(grid, axis, ports, frequencies, layers, ground=True):
    """Impedance matrix of the ports for a field along ``axis``."""
    walls = [METAL, X_WALLS if axis == "x" else Y_WALLS] + [GROUND] * ground
    if not ef.has_surface_tag(grid, METAL):
        walls.remove(METAL)
    bc = ef.build_edge_pec(grid, walls[0])
    for tag in walls[1:]:
        bc.merge(ef.build_edge_pec(grid, tag))
    waves = []
    for tag in ports:
        config = ef.LumpedPortConfig()
        config.surface_tag, config.z0 = tag, Z0
        config.e_direction = [1.0, 0.0, 0.0] if axis == "x" else [0.0, 1.0, 0.0]
        waves.append(ef.build_lumped_port(grid, config))
    out = []
    for f in frequencies:
        p = ef.MaxwellParams()
        p.omega = 2 * np.pi * f
        for i, (_, eps) in enumerate(layers):
            p.set_eps_r_region(VOLUME + i, eps)
        p.use_abc = True
        p.abc_surface_tags = {SKY}
        options = ef.SolveOptions()
        options.use_direct = True  # the iterative default needs 13 s for 6000 unknowns
        s = np.asarray(ef.calculate_sparams(grid, p, bc, waves, options))
        one = np.eye(len(ports))
        out.append(Z0 * np.linalg.solve(one - s, one + s))
    return np.array(out)


def sheet(folder, f=6e9):
    """Exact case: a current sheet that fills the cell, 188.37 ohm."""
    layers = [(AIR, 1.0), (AIR, 1.0)]
    path = Path(folder) / "sheet.msh"
    mesh(path, layers, [(X_FEED, (0, H), (0, H), AIR)], 1.5, 2.0, ground=False)
    z = impedance(ef.load_gmsh(str(path)), "x", [X_FEED], [f], layers, ground=False)[0, 0, 0]
    print(f"current sheet: {z:.2f} ohm, exact 188.37, R {z.real / 188.365 - 1:+.2%}", flush=True)


def main(scale=1.0, out=None):
    """Print and store the impedance of both polarizations with the capacitor in place."""
    f = np.array([3, 4, 5, 6, 7, 8, 9]) * 1e9
    layers = [*LAYERS, (AIR, 1.0)]
    levels = np.concatenate([[0], np.cumsum([t for t, _ in LAYERS])])
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        sheet(folder)
        path = Path(folder) / "dipoles.msh"
        mesh(path, layers, rectangles(levels), 0.35 * float(scale), 1.6 * float(scale))
        grid = ef.load_gmsh(str(path))
        print(len(grid.nodes), "nodes", flush=True)
        for axis, ports in (("x", [X_FEED, X_TIP]), ("y", [Y_FEED, Y_TIP])):
            began = time.time()
            z = impedance(grid, axis, ports, f, layers)
            load = 1 / (2j * np.pi * f * CAP)
            port = z[:, 0, 0] - z[:, 0, 1] * z[:, 1, 0] / (z[:, 1, 1] + load)
            for v, q in zip(f, port, strict=True):
                g = abs((q - Z0) / (q + Z0))
                print(f"{axis} {v / 1e9:.0f} GHz Z {q:.2f} VSWR {(1 + g) / (1 - g):.3f}")
                rows.append([axis, f"{v / 1e9:g}", f"{q.real:.5g}", f"{q.imag:.5g}"])
            print(f"  {time.time() - began:.0f} s", flush=True)
    if out:
        with Path(out).open("w", newline="") as handle:
            w = csv.writer(handle, lineterminator="\n")
            w.writerow(["port", "GHz", "R", "X"])
            w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
