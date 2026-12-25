"""Print the other numbers of docs/designs.md: tolerances, band edges, cross-polarization, meshes.

python examples/design_details.py
"""

from concurrent.futures import ProcessPoolExecutor

import connected_slot_octave as slots
import dual_pol_tcda as dipoles
import numpy as np

import radiantarray as ra
from radiantarray.constants import C0
from radiantarray.slot_model import slot_impedance

FINE = ra.Mesh(48, 6, 1.2)
SLOT_BAND, DIPOLE_BAND = np.linspace(7e9, 14e9, 8), np.linspace(3e9, 9e9, 13)


def vswr(result):
    """VSWR of all power that is not radiated, per frequency, direction and port."""
    return (1 + result.mismatch) / (1 - result.mismatch)


def sweep(module, frequencies, scan, mesh=None):
    """Sweep the stored design of an example."""
    cell = module.build(**module.DESIGN)
    return ra.sweep(cell, frequencies, scan, module.Z0, mesh, check_mesh=False)


def at(result, theta, phi=None):
    """Directions of a sweep at one scan angle, and in one plane if given, in degrees."""
    found = np.isclose(np.degrees(result.theta), theta)
    return found if phi is None else found & np.isclose(np.degrees(result.phi), phi)


def draws(module, moved, scaled, fraction):
    """20 random designs: names in ``moved`` off by 0.02 mm, in ``scaled`` by a fraction."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        design = dict(module.DESIGN)
        for name in design:
            shift, factor = rng.choice([-1, 1]), rng.choice([-1, 1])
            if name.startswith(moved):
                design[name] += shift * 0.02e-3
            if name.startswith(scaled):
                design[name] *= 1 + factor * fraction
        yield design


def drawn_slots(design):
    """Worst VSWR of a slot design that is slightly off."""
    cell = slots.build(**design)
    scan = ra.ScanVolume(50, 1)
    return vswr(ra.sweep(cell, SLOT_BAND, scan, slots.Z0, check_mesh=False)).max()


def drawn_dipoles(design):
    """Worst VSWR of a dipole design that is slightly off."""
    cell = dipoles.build(**design)
    scan = ra.ScanVolume(60, 2)
    return vswr(ra.sweep(cell, DIPOLE_BAND[::2], scan, dipoles.Z0, check_mesh=False)).max()


def slot_details():
    """Everything else about the slot design."""
    cell = slots.build(**slots.DESIGN)
    near, far = (sweep(slots, SLOT_BAND, ra.ScanVolume(limit, 4)) for limit in (45, 60))
    closed = []
    for f in SLOT_BAND:
        for theta, phi in ((0, 0), (50, 0), (50, 45), (50, 90)):
            z = slot_impedance(
                cell.stack, 1, cell.lattice.dx, cell.lattice.dy, slots.DESIGN["width"],
                slots.DESIGN["feed"], f, np.radians(theta), np.radians(phi),
            )  # fmt: skip
            g = abs((z - slots.Z0) / (z + slots.Z0))
            closed.append((1 + g) / (1 - g))
    wide = np.arange(5e9, 17.1e9, 0.5e9)
    good = wide[vswr(sweep(slots, wide, ra.ScanVolume(50, 1))).max(axis=(1, 2)) < 2]
    cross = (r.cross_pol_db[:, at(r, a, 45)].max() for r, a in ((near, 45), (far, 60)))
    return "\n".join(
        (
            f"slots: worst VSWR to 60 degrees {vswr(far).max():.2f}",
            f"slots: closed form, to 50 degrees {max(closed):.2f}",
            f"slots: VSWR below 2 to 50 degrees from {good[0] / 1e9:g} to {good[-1] / 1e9:g} GHz",
            "slots: D-plane cross-pol at 45 and 60 degrees {:.1f} and {:.1f} dB".format(*cross),
            (
                f"slots: pitch {cell.lattice.dx * 14e9 / C0:.2f} wavelengths, "
                f"height {cell.stack.height * 1e3:.1f} mm"
            ),
        )
    )


def dipole_details():
    """Everything else about the dipole design."""
    cell = dipoles.build(**dipoles.DESIGN)
    r = sweep(dipoles, DIPOLE_BAND, ra.ScanVolume(60, 2))
    wider = vswr(sweep(dipoles, DIPOLE_BAND, ra.ScanVolume(65, 1))).max(axis=(1, 2))
    above = vswr(sweep(dipoles, [9e9, 9.5e9], ra.ScanVolume(60, 2))).max(axis=(1, 2))
    edge = at(r, 60)
    return "\n".join(
        (
            (
                f"dipoles: worst VSWR to 65 degrees {wider.max():.1f} "
                f"at {DIPOLE_BAND[wider.argmax()] / 1e9:g} GHz"
            ),
            f"dipoles: worst VSWR at 9 and 9.5 GHz {above[0]:.1f} and {above[1]:.0f}",
            f"dipoles: port coupling {20 * np.log10(abs(r.s[..., 0, 1]).max()):.1f} dB",
            (
                f"dipoles: cross-pol at 60 degrees {r.cross_pol_db[:, edge].max():.1f} dB for a port, "
                f"{r.intrinsic_cross_pol_db[:, edge].max():.1f} dB for the pair"
            ),
            (
                f"dipoles: pitch {cell.lattice.dx * 9e9 / C0:.2f} wavelengths, "
                f"height {cell.stack.height * 1e3:.1f} mm; common mode near "
                f"{ra.common_mode_frequency(cell.lattice.dx, cell.lattice.dy) / 1e9:.1f} GHz"
            ),
        )
    )


def finer(name, frequency, theta, phi):
    """One point of a design on the default mesh, a refined one and a much finer one."""
    module = {"slots": slots, "dipoles": dipoles}[name]
    point = ([np.radians(theta)], [np.radians(phi)])
    meshes = (ra.Mesh(), ra.Mesh().refined(), FINE)
    usual, refined, fine = (sweep(module, frequency, point, mesh) for mesh in meshes)
    change, error = (abs(usual.s - other.s).max() for other in (refined, fine))
    where = f"{frequency / 1e9:g} GHz, theta {theta}, phi {phi}"
    return (
        f"{name}: VSWR at {where}: {vswr(usual).max():.2f}, on a much finer mesh "
        f"{vswr(fine).max():.2f}; S changes by {change:.4f} on refinement and {error:.4f} in all"
    )


def main():
    """Run everything side by side and print it."""
    with ProcessPoolExecutor(8) as pool:
        jobs = [
            pool.submit(slot_details), pool.submit(dipole_details),
            pool.submit(finer, "slots", 11e9, 50, 90), pool.submit(finer, "dipoles", 9e9, 0, 0),
        ]  # fmt: skip
        moved, scaled = ("width", "feed", "gap"), ("height", "lead", "spacing")
        cases = [("slots", 0.05, pool.map(drawn_slots, draws(slots, moved, scaled, 0.05)))]
        moved, scaled = ("width", "feed", "tip"), ("height", "cover", "eps", "capacitance")
        for part in (0.01, 0.02, 0.05):
            found = pool.map(drawn_dipoles, draws(dipoles, moved, scaled, part))
            cases.append(("dipoles", part, found))
        for job in jobs:
            print(job.result())
        for name, part, found in cases:
            worst = list(found)
            print(
                f"{name}: 20 draws, 0.02 mm and {part:.0%}: "
                f"worst {max(worst):.2f}, median {np.median(worst):.2f}"
            )


if __name__ == "__main__":
    main()
