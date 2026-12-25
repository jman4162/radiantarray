"""Draw the figures of the documentation into docs/figures. Needs matplotlib.

python examples/figures.py
"""

from pathlib import Path

import connected_slot_octave
import dual_pol_tcda
import matplotlib.pyplot as plt
import numpy as np

import radiantarray as ra
from radiantarray.constants import C0

OUT = Path(__file__).parents[1] / "docs" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
SHADES = ("#84b9f3", "#257de0", "#0e3d7e")  # light to dark with scan angle

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "savefig.dpi": 160,
    "axes.titlelocation": "left", "axes.titlesize": 11, "figure.constrained_layout.use": True,
})  # fmt: skip


def blindness():
    """Reflection against scan for the printed dipoles of Pozar and Schaubert, Fig. 5."""
    f = 10e9
    lam = C0 / f
    cell = ra.printed_dipole(
        lam / 2, lam / 2, 0.379 * lam, 0.002 * lam, 0.02 * lam, [ra.Layer(0.26 * lam, 2.55)]
    )
    solver = ra.Solver(cell, ra.Mesh(24, 1, 1.5))
    zb = solver.solve(f, np.zeros(2)).z[0, 0]
    theta = np.arange(0, 89.1, 0.5)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    planes = (
        ("E-plane", 0.0, BLUE, 37.2, (61, 0.50)),
        ("H-plane", np.pi / 2, ORANGE, 66.2, (41, 0.60)),
    )
    for name, phi, color, published, label in planes:
        z = np.array([
            solver.solve(f, ra.Lattice.scan_wavevector(f, np.radians(t), phi)).z[0, 0]
            for t in theta
        ])  # fmt: skip
        ax.plot(theta, np.abs((z - zb) / (z + np.conj(zb))), color=color, label=name)
        ax.annotate(name, label, color=INK)
        ax.plot(published, 1.0, "o", ms=8, mfc="white", mec=color, mew=2, zorder=5)
        ax.annotate(f"published {published}°", (published, 1.0), (0, 9), ha="center",
                    textcoords="offset points", color=MUTED)  # fmt: skip
    ax.set(xlabel="Scan angle (degrees)", ylabel="Active reflection |Γ|", xlim=(0, 90),
           ylim=(0, 1.15), title="Two blind angles of a printed-dipole array")  # fmt: skip
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(OUT / "blindness.png")


def design(module, angles, name, title, limit):
    """Worst VSWR over the scan planes against frequency, one line per scan angle."""
    band = np.linspace(module.BAND[0], module.BAND[-1], 25)
    planes = np.array([0, 45, 90])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cell = module.build(**module.DESIGN)
    ends = []
    for angle, color in zip(angles, SHADES, strict=True):
        points = np.radians(np.full(3, angle)), np.radians(planes)
        m = ra.sweep(cell, band, points, module.Z0, check_mesh=False).mismatch.max(axis=(1, 2))
        vswr = (1 + m) / (1 - m)
        label = "broadside" if angle == 0 else f"{angle}°, worst plane"
        ax.plot(band / 1e9, vswr, color=color, label=label)
        ends.append(vswr[-1])
    ax.axhline(limit, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.annotate(f"goal {limit}", (band[0] / 1e9, limit), (2, 4), textcoords="offset points",
                color=MUTED)  # fmt: skip
    ax.set(xlabel="Frequency (GHz)", ylabel="Active VSWR", title=title,
           xlim=(band[0] / 1e9, band[-1] / 1e9), ylim=(1, max(limit * 1.35, max(ends) * 1.1)))  # fmt: skip
    ax.legend(frameon=False, ncols=3, loc="upper center")
    fig.savefig(OUT / f"{name}.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    blindness()
    design(connected_slot_octave, (0, 30, 50), "connected_slot",
           "Connected slots under artificial dielectrics", 2)  # fmt: skip
    design(dual_pol_tcda, (0, 45, 60), "dual_tcda",
           "Dual-polarized tightly coupled dipoles, coupling between ports included", 3)  # fmt: skip
