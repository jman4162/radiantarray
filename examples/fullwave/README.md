# Full-wave comparison

These scripts compare radiantarray with three open solvers. None of them is needed to install,
test or use the package: the test suite reads the stored curves in `tests/data/fullwave/`.

| Solver | What it solves here |
|---|---|
| [openEMS](https://www.openems.de/) 0.37.0 (FDTD) | Both designs, scanned, with the feed of radiantarray |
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

## Run it

```bash
docker build -t radiantarray-openems:0.37.0 \
  --build-arg OPENEMS_COMMIT=974294ba7d812ef5a46a4760593057aee7ce6866 docker/  # from antenna-cad
python sheet_check.py          # exact case, half a minute
python jobs.py puma            # published case, a few minutes
python puma_check.py
python jobs.py dipoles slots syed   # a night on a 14-core laptop
python compare.py dipoles --write
```

`emerge_sheet.py`, `emerge_dipoles.py` and `edgefem_dipoles.py` run in the environments of their
solvers. Raw signals go to `~/code/radiantarray-runs`.
