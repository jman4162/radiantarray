"""An octave-band connected-slot array under artificial dielectrics, scanning to 50 degrees.

The goal is the one Syed et al., IEEE TAP 64(2), 2016 set for their design: active VSWR below
2 from 7 to 14 GHz at broadside and at 50 degrees in the E- and H-planes. The diagonal plane
is included here as well.

    python examples/connected_slot_octave.py            check the stored design
    python examples/connected_slot_octave.py --search   repeat the search that found it
"""

import sys

import numpy as np

import radiantarray as ra

MM = 1e-3
BAND = np.linspace(7e9, 14e9, 8)
SCAN = ra.ScanVolume(50, 1)

LIMITS = {
    "pitch": (8.5 * MM, 10 * MM),
    "width": (0.3 * MM, 2.0 * MM),
    "feed": (0.8 * MM, 4.0 * MM),
    "height": (1.5 * MM, 4.5 * MM),
    "lead1": (0.2 * MM, 1.0 * MM),
    "gap1": (0.15 * MM, 0.5 * MM),
    "lead2": (0.2 * MM, 1.5 * MM),
    "gap2": (0.15 * MM, 0.6 * MM),
    "spacing2": (0.2 * MM, 0.8 * MM),
    "lead3": (0.3 * MM, 3.0 * MM),
    "gap3": (0.15 * MM, 0.9 * MM),
    "spacing3": (0.8 * MM, 2.5 * MM),
}

DESIGN = {  # rounded to 0.01 mm
    "pitch": 8.65 * MM,
    "width": 1.53 * MM,
    "feed": 3.95 * MM,
    "height": 3.81 * MM,
    "lead1": 0.60 * MM,
    "gap1": 0.19 * MM,
    "lead2": 0.73 * MM,
    "gap2": 0.19 * MM,
    "spacing2": 0.38 * MM,
    "lead3": 2.20 * MM,
    "gap3": 0.38 * MM,
    "spacing3": 1.45 * MM,
}
Z0 = 84.0


def build(pitch, width, feed, height, lead1, gap1, lead2, gap2, spacing2, lead3, gap3, spacing3):
    """Connected slots under three slabs of patches with five patches per cell."""
    p = pitch / 5
    slabs = [
        ra.ArtificialDielectric(p, gap1, 0.127 * MM, 5, lead1, eps_r=2.2),
        ra.ArtificialDielectric(p, gap2, spacing2, 6, lead2),
        ra.ArtificialDielectric(p, gap3, spacing3, 3, lead3),
    ]
    return ra.connected_slot(pitch, pitch, width, feed, [ra.Layer(height, 1.06)], slabs)


def search():
    """Repeat the search. It took five minutes with five processes on a laptop."""
    return ra.optimize(
        build, LIMITS, BAND, SCAN, z0=(50, 120), min_feature=0.15 * MM,
        generations=45, population=6, polish=600, workers=5,
    )  # fmt: skip


def report(check):
    """Print the worst VSWR of the dense check in each plane."""
    scan = check.scan
    vswr = (1 + scan.mismatch) / (1 - scan.mismatch)
    print(f"mesh error in S: {scan.mesh_error:.3f}")
    print(f"broadside: worst VSWR {vswr[:, 0].max():.2f}")
    for phi, name in ((0, "E"), (45, "D"), (90, "H")):
        plane = np.isclose(np.degrees(scan.phi), phi) & (scan.theta > 0)
        print(f"{name}-plane: worst VSWR {vswr[:, plane].max():.2f}")
    f, theta, phi = check.worst_at
    print(
        f"worst anywhere: VSWR {check.worst_vswr:.2f} at {f / 1e9:.2f} GHz, "
        f"theta {np.degrees(theta):.0f}, phi {np.degrees(phi):.0f}; "
        f"{len(check.blind_spots)} blind spots"
    )


if __name__ == "__main__":
    if "--search" in sys.argv:
        best = search()
        print({name: round(value / MM, 3) for name, value in best.parameters.items()})
        print(f"z0 {best.z0:.1f} ohm, score {best.score:.3f}, {best.evaluations} evaluations")
        report(best.verification)
    else:
        report(ra.verify(build(**DESIGN), np.linspace(7e9, 14e9, 15), SCAN, Z0))
