# Worked designs

Both designs came out of `optimize` and are stored in `examples/`. Every number was solved again on
a finer mesh than the search used, and the worst VSWR in the design band on a denser scan grid too.
With ideal feed gaps, openEMS agrees with both within 0.12 in VSWR
([full-wave check](validation.md#full-wave-check-of-the-worked-designs)). Neither has been built, or
simulated with a real feed. `python examples/design_details.py` prints the numbers that the two
design scripts do not, in about a minute.

## Connected slots, 7 to 14 GHz

Single-polarized slots under three slabs of small patches, the arrangement of Syed, Cavallo,
Shivamurthy and Neto (IEEE TAP, 2016). Their goal was VSWR below 2 from 7 to 14 GHz, at broadside
and at 50 degrees.

![Active VSWR of the connected-slot design against frequency at 0, 30 and 50 degrees](figures/connected_slot.png)

| | Worst active VSWR, 7 to 14 GHz |
|---|---|
| Broadside | 1.31 |
| E-, D- and H-planes to 50 degrees | 1.41 |
| Same, to 60 degrees (outside the search) | 1.84 |
| Same as the second row, from the closed form in `slot_model.py` | 1.41 |

- **Size.** 8.65 mm pitch, which is 0.40 wavelengths at 14 GHz. 12.6 mm from ground to top.
- **Outside the band** the VSWR to 50 degrees stays below 2 from 6 to 15 GHz.
- **Cross-polarization** is -10.5 dB at 45 degrees and -5.7 dB at 60 degrees in the diagonal plane,
  worst case over the band. One polarization alone cannot correct it.
- **Tolerances.** With slot width, feed gap and patch gaps moved by 0.02 mm and layers by 5 percent,
  the worst VSWR of 20 random draws was 1.65.
- **Full-wave check.** With every patch drawn, openEMS gives a worst VSWR of 1.40, at broadside and
  14 GHz, where the table has 1.31. At every angle and frequency compared, to 50 degrees, the two
  are within 0.1. On finer cells openEMS comes down to 1.37. The closed form shares the patch model of the solver, so its agreement says less.
- **What is still open.** The feed. A published design of this kind differs from its CST curves by up
  to 0.7 here, and openEMS shows the same miss ([Accuracy](validation.md#the-misses)).

Run `python examples/connected_slot_octave.py` to repeat the check, or add `--search` to repeat the
search, which takes about five minutes with five processes.

## Dual-polarized coupled dipoles, 3 to 9 GHz

Crossed dipoles on the two faces of a 0.254 mm board, 14.5 mm above ground, under two dielectric
layers. Capacitors of 0.38 pF join the tips. The goal was VSWR below 3 over a 3:1 band, to 60
degrees in the E-, D- and H-planes. The search and the figure use the VSWR of all power that does
not radiate, so power coupled into the other polarization counts as reflected.

![Active VSWR of the dual-polarized dipole design against frequency at 0, 45 and 60 degrees](figures/dual_tcda.png)

| | Worst active VSWR, 3 to 9 GHz |
|---|---|
| Broadside | 2.67, at 9 GHz |
| E-, D- and H-planes to 60 degrees | 2.67 |
| Same, to 65 degrees | 5.3, at 3 GHz |
| To 60 degrees, dimensions and materials off by 1 percent | 3.06 |
| Same, off by 2 percent | 3.51 |
| Same, off by 5 percent | 5.83 |

- **It meets the goal as drawn and has little margin.** The error rows give the worst of 20 random
  draws. Substrate and cover thicknesses, permittivities and the capacitance move by the stated
  percentage, and strip width and gaps by 0.02 mm. The 0.254 mm board does not change. Half of the draws at 5 percent exceed 3.60. The VSWR is 2.7 at
  9 GHz and 15 at 9.5 GHz, so a thicker substrate pulls that edge into the band. Before using this
  design, search again over a wider band to gain margin.
- **Mesh.** At 9 GHz and broadside, the worst point, a much finer mesh gives 2.70.
- **Full-wave check.** At the same point openEMS gives 2.79, and 2.76 on finer cells. The goal of 3
  holds in both solvers, with even less margin than the table shows.
- **Size.** 12.34 mm pitch, which is 0.37 wavelengths at 9 GHz. 32.8 mm from ground to top, a third
  of a wavelength at 3 GHz.
- **Port coupling** reaches -7.2 dB within the scan volume.
- **Cross-polarization** at 60 degrees is -13.7 dB with one port driven and -25.2 dB for the pair,
  worst cases over the band.
- **The feed is the open problem.** `common_mode_frequency` puts the resonance of an unbalanced
  feed near 8.6 GHz, inside the band. This array needs balanced feeds or grounding posts.
- **Materials.** The search was free to pick any permittivity and chose 3.96 and 1.80. Fix them to
  laminates you can buy and search the thicknesses again.

Run `python examples/dual_pol_tcda.py` to repeat the check. The search (`--search`) takes about 20
minutes. `python examples/export_to_stack.py` takes this design to the other packages and computes
an 8 by 8 array at 6 GHz, steered to 30 degrees: 15.95 dBi from the solver, phased-array-modeling
and OpenSatCom.
