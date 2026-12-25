# Quickstart

```bash
pip install radiantarray           # NumPy and SciPy only
pip install "radiantarray[pam]"    # element patterns for phased-array-modeling
```

Python 3.11 or later.

## Describe a cell

Layers are listed from the ground up. This is a single-polarized connected-slot array: slots in a
metal plane, 5 mm of foam behind them, and a dielectric cover.

```python
import numpy as np
import radiantarray as ra

mm = 1e-3
cell = ra.connected_slot(
    dx=10 * mm,
    dy=10 * mm,
    width=1.5 * mm,
    feed_gap=3 * mm,
    substrate=[ra.Layer(5 * mm, 1.06)],
    superstrate=[ra.Layer(4 * mm, 2.2)],
)
```

`printed_dipole` and `tcda` work the same way, and all three take `pol="dual"`. For anything else
made of rectangles, build a `UnitCell` from `Sheet`, `Rect`, `Port` and `Load`.

## Sweep it

```python
scan = ra.ScanVolume(theta_max_deg=60, theta_steps=3)  # E-, D- and H-planes
result = ra.sweep(cell, np.linspace(6e9, 12e9, 7), scan, z0=120)

print(result.active_vswr.max(axis=(1, 2)))  # worst scan angle at each frequency
print(result.z[3, 0])  # impedance at 9 GHz, broadside
print(result.mesh_error)  # change in S on a finer mesh
```

Arrays are ordered frequency, direction, port. Directions are a list: `result.theta` and
`result.phi` say which is which. A dual-polarized cell has two ports, and `result.s` holds the
coupling between them as well.

Other quantities: `realized_gain`, `efficiency`, `cross_pol_db`, `isolation_db`, `grating` and
`absorbed`. `result.save("cell.npz")` keeps everything.

## Look for blind angles

```python
f = 15e9
waves = cell.guided_waves(f)
for blind in ra.blind_angles(waves, cell.lattice, f, phi=0.0, polarization=0.0):
    print(blind.wave.kind, np.degrees(blind.theta).round(1))  # TM 51.3 and TM 75.7
```

These are the E-plane angles where a wave guided by the layers can blind the array. At 12 GHz the
list is empty. The metal moves these angles and can add others, so check a finished design with
`ra.verify`. It scans every plane, closes in on narrow peaks, and lists them in `blind_spots`.

## Couple the elements

```python
coupling = ra.mutual_coupling(cell, 9e9, reach=(4, 4), z0=120)
print(abs(coupling.between(1, 0)))  # neighbour along x
print(coupling.active(5, 5, theta=np.radians(30), phi=0.0)[2, 2])  # centre of a 5 by 5 window
```

## Search for a design

```python
def build(width, height, cover):
    return ra.connected_slot(
        10 * mm,
        10 * mm,
        width,
        3 * mm,
        [ra.Layer(height, 1.06)],
        [ra.Layer(cover, 2.2)],
    )


best = ra.optimize(
    build,
    bounds={"width": (0.5 * mm, 3 * mm), "height": (2 * mm, 8 * mm), "cover": (1 * mm, 8 * mm)},
    frequencies=np.linspace(7e9, 11e9, 5),
    scan=ra.ScanVolume(45, 1),
    z0=(60, 200),  # search the feed impedance too
    generations=4,
    population=5,
    polish=50,  # small, to finish in seconds
    min_feature=0.2 * mm,
)
print(best.parameters, best.z0)
print(best.verification.worst_vswr, best.verification.worst_at)
```

The search minimizes the worst reflection over all frequencies and directions. What it returns has
been solved again on a finer mesh and a denser grid. `verification` holds that second result;
`score` is the coarse one.

## Before you trust a result

- Look at `mesh_error`. Pass a finer `ra.Mesh(along=36, across=6)` when `sweep` warns.
- The port is an ideal gap. A real feed adds reactance, and vias can add resonances.
- Read [what has and has not been checked](validation.md).
