"""A dual-polarized tightly coupled dipole array for 3 to 9 GHz, scanning to 60 degrees.

The goal is VSWR below 3 over a 3:1 band in the E-, D- and H-planes, with power coupled into
the other polarization counted as mismatch.

    python examples/dual_pol_tcda.py            check the stored design
    python examples/dual_pol_tcda.py --search   repeat the search that found it

`export_to_stack.py` takes the stored design to the other packages.
"""

import sys

import numpy as np

import radiantarray as ra

MM = 1e-3
PF = 1e-12
BAND = np.linspace(3e9, 9e9, 8)
SCAN = ra.ScanVolume(60, 2)

LIMITS = {
    "pitch": (12 * MM, 16.5 * MM),
    "width": (1 * MM, 7 * MM),
    "feed": (0.5 * MM, 3 * MM),
    "tip": (0.3 * MM, 2 * MM),
    "capacitance": (0.01 * PF, 1.0 * PF),
    "height": (5 * MM, 15 * MM),
    "cover1": (0.5 * MM, 10 * MM),
    "eps1": (1.1, 4.0),
    "cover2": (0.5 * MM, 12 * MM),
    "eps2": (1.05, 2.5),
}

DESIGN = {  # rounded
    "pitch": 12.34 * MM,
    "width": 4.62 * MM,
    "feed": 2.90 * MM,
    "tip": 1.03 * MM,
    "capacitance": 0.378 * PF,
    "height": 14.47 * MM,
    "cover1": 6.15 * MM,
    "eps1": 3.96,
    "cover2": 11.89 * MM,
    "eps2": 1.80,
}
Z0 = 94.0


def build(pitch, width, feed, tip, capacitance, height, cover1, eps1, cover2, eps2):
    """Crossed dipoles on the two faces of a 0.254 mm board, under two dielectric layers."""
    return ra.tcda(
        pitch,
        pitch,
        width,
        feed,
        tip,
        substrate=[ra.Layer(height)],
        superstrate=[ra.Layer(cover1, eps1), ra.Layer(cover2, eps2)],
        pol="dual",
        tip_capacitance=capacitance,
        spacer=ra.Layer(0.254 * MM, 2.2),
    )


def search():
    """Repeat the search. It took about 20 minutes with five processes on a laptop."""
    return ra.optimize(
        build, LIMITS, BAND, SCAN, z0=(80, 300), min_feature=0.2 * MM,
        generations=40, population=6, polish=400, workers=5,
    )  # fmt: skip


def report(check):
    """Print the worst VSWR of the dense check in each plane."""
    scan = check.scan
    vswr = (1 + scan.mismatch) / (1 - scan.mismatch)
    print(f"mesh error in S: {scan.mesh_error:.3f}")
    for limit in (0, 45, 60):
        inside = np.degrees(scan.theta) <= limit + 0.1
        print(f"scan to {limit:2d} degrees: worst VSWR {vswr[:, inside].max():.2f}")
    f, theta, phi = check.worst_at
    print(
        f"worst anywhere: VSWR {check.worst_vswr:.2f} at {f / 1e9:.2f} GHz, "
        f"theta {np.degrees(theta):.0f}, phi {np.degrees(phi):.0f}; "
        f"{len(check.blind_spots)} blind spots"
    )


if __name__ == "__main__":
    if "--search" in sys.argv:
        best = search()
        print({name: float(f"{value:.4g}") for name, value in best.parameters.items()})
        print(f"z0 {best.z0:.1f} ohm, score {best.score:.3f}, {best.evaluations} evaluations")
        report(best.verification)
    else:
        report(ra.verify(build(**DESIGN), np.linspace(3e9, 9e9, 13), SCAN, Z0))
