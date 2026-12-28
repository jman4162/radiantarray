# Full-wave comparison

These scripts compare radiantarray with three open solvers. None of them is needed to install,
test or use the package: the test suite reads the stored curves in `tests/data/fullwave/`.

| Solver | What it solves here |
|---|---|
| [openEMS](https://www.openems.de/) 0.37.0 (FDTD) | Both designs and Table III of Syed et al., scanned, with the feed of radiantarray |
| [EMerge](https://github.com/FennisRobert/EMerge) 3.0.10 (FEM) | The dipoles at true scan angles, with lumped ports |
| [EdgeFEM](https://github.com/jman4162/EdgeFEM) 1.1.1 (FEM) | The dipoles at broadside |

## How openEMS scans

openEMS has no boundary with a phase shift. Conducting and magnetic walls act as mirrors, so a row
of N mirror-symmetric cells between them repeats without end. It carries standing waves with phase
steps of 0, 1, ... N - 1 times 180/N degrees per cell. One run drives the gap of one cell. The
response of all N cells, sorted by a cosine transform, gives every phase step at once.

The angle follows from the phase step and the frequency. Five dipole cells reach 54.1 degrees at
3, 6 and 9 GHz.

## Three feeds

The feed gaps are 2.9 and 3.95 mm wide, so it matters what fills them.

| Name | In the gap | Used by |
|---|---|---|
| uniform | A uniform voltage across a strip gap, a uniform current along a slot | radiantarray, openEMS |
| lumped | A resistive sheet with a uniform source | EMerge, openEMS |
| current | A uniform current, the voltage averaged over the gap | EdgeFEM, openEMS |

Only results with the same feed are compared. With the uniform feed, the tip capacitors of the
dipoles are left out of the run: each tip gap is a second source, and the capacitor is joined
afterwards by circuit algebra.

## Things that went wrong once

- openEMS treats a material as the same in all directions unless `SetIsotropy(False)` is called.
- The slowest guided wave of a row never decays. When its field reaches the absorber it gains
  energy and the run diverges, so the absorber starts 40 to 45 mm above the element.
- The usual pulse has content at zero frequency, which stays on lossless metal as a static field.
  `openems_run.py` uses one that has none.
- A magnetic wall in openEMS lies half a cell inside the last grid line.
- Patch sheets need cells of 0.08 mm above and below them. On 0.12 mm the slot design differed from
  radiantarray by 0.25 in VSWR at 14 GHz, and on 0.08 mm by 0.10. `patch_check.py` shows the effect
  of the mesh on the slabs alone.
- Dipoles of the other polarization that lie on a mirror wall carry no voltage, but their resistors
  and capacitors still belong in the model. Left out, the open gaps rang near 8.5 GHz, and openEMS
  and EMerge were up to 0.45 apart in VSWR instead of 0.05.
- A lumped port is uniform across the cell, and the field of a scanned sheet is not. On a cell of
  2 mm EMerge missed the ideal sheet by up to 4.0 percent at 60 degrees, over the tolerance of 2.
  `emerge_sheet.py` shows that it matches the exact answer for such a port within 0.2 percent on the
  finer mesh, and that on a cell of 0.5 mm it meets the ideal sheet within 0.5 percent.
- A run stops early once its fields have died out. The recorded signal must be faded out over the
  planned length of the run, not over the shorter record.

## Run it

Everything needs radiantarray. openEMS runs in Docker, and its image takes 4.6 GB.

```bash
docker build -t radiantarray-openems:0.37.0 .
python sheet_check.py                 # exact case, half a minute
python jobs.py puma                   # published case, a few minutes
python puma_check.py
python jobs.py dipoles slots syed     # a night on a 14-core laptop
python compare.py dipoles --write     # then the same for slots and syed
python jobs.py =slots-gap-one-fine =slots-gap-one-absorber   # repeats; see jobs.py --list
python repeat_check.py
```

EMerge and EdgeFEM need environments of their own, and `port_check.py` expects these files:

```bash
python emerge_sheet.py
python emerge_dipoles.py 0.15 0.35 ~/code/radiantarray-runs/emerge.csv
python edgefem_dipoles.py 0.5 ~/code/radiantarray-runs/edgefem-0.5.csv
python port_check.py --write          # in the environment of radiantarray
```

| Script | Compares |
|---|---|
| `sheet_check.py`, `emerge_sheet.py` | openEMS and EMerge with the ideal current sheet |
| `puma_check.py` | The blind angle of PUMA Table IV with HFSS |
| `patch_check.py` | The patch slabs alone, meshed and as sheets |
| `compare.py` | openEMS with radiantarray; `--shift` fits a frequency shift |
| `repeat_check.py` | openEMS with itself: mesh, absorber, driven cell, patch alignment |
| `port_check.py` | EMerge and EdgeFEM with openEMS |
| `cst_check.py` | CST, openEMS and radiantarray on Table III of Syed et al. |

Raw signals go to `~/code/radiantarray-runs`. In the stored curves the column `port` names the
polarization of the dipoles. For the slots it says what lies over the middle of the feed, a `gap`
between patches or a `patch`.
