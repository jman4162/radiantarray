# Accuracy

Nothing here compares with a measurement of a design made with this package. The references are
exact solutions, published numbers, HFSS and CST curves printed in papers, and other solvers. The two
worked designs have a [section of their own](#full-wave-check-of-the-worked-designs). The
tolerances were fixed before the solver was written and have not been changed. On the default mesh
some benchmarks moved by more than the 3 percent allowed for refinement (4.5 percent for Fig. 5, 3.4
to 5.1 percent for Table IV), so the Pozar and PUMA rows use a finer one.

This table is the output of `examples/validate_published.py`. "Read" marks values taken by eye from
a printed curve, good to about 0.05 in VSWR and 0.01 in relative frequency.

| Quantity | Source | Reference | Ours | Error | Bar | Met |
|---|---|---|---|---|---|---|
| E-plane R at 60 deg, ohm | Wheeler current sheet | 94.1826 | 94.19 | 0.00% | 1% | yes |
| H-plane R at 60 deg, ohm | Wheeler current sheet | 376.73 | 376.7 | 0.00% | 1% | yes |
| D-plane cross-pol at 60 deg, dB | Wheeler current sheet | -9.54243 | -9.542 | 0.00 dB | 0.1 dB | yes |
| Fig. 3 broadside R, ohm | Pozar and Schaubert 1984 | 75 | 76.31 | 1.75% | 5% | yes |
| Fig. 3 E-plane blind angle, deg | Pozar and Schaubert 1984 | 45.8 | 45.3 | 0.50 deg | 0.75 deg | yes |
| Fig. 5 broadside R, ohm | Pozar and Schaubert 1984 | 11 | 11.27 | 2.48% | 5% | yes |
| Fig. 5 E-plane blind angle, deg | Pozar and Schaubert 1984 | 37.2 | 36.9 | 0.30 deg | 0.75 deg | yes |
| Fig. 5 H-plane blind angle, deg | Pozar and Schaubert 1984 | 66.2 | 66.3 | 0.10 deg | 0.75 deg | yes |
| Table IV blind angle, holes of 0 mm, deg | Holland and Vouvakis 2012, HFSS | 39.3 | 39.3 | 0.00 deg | 1.5 deg | yes |
| Table IV blind angle, holes of 0.5 mm, deg | Holland and Vouvakis 2012, HFSS | 39.8 | 39.8 | 0.00 deg | 1.5 deg | yes |
| Table IV blind angle, holes of 1.5 mm, deg | Holland and Vouvakis 2012, HFSS | 43.7 | 44.2 | 0.50 deg | 1.5 deg | yes |
| Table IV blind angle, holes of 2.5 mm, deg | Holland and Vouvakis 2012, HFSS | 53.8 | 54.6 | 0.80 deg | 1.5 deg | yes |
| Slot impedance, largest relative error | closed form, thin slot | 0 | 0.009013 | 0.009 | 0.03 | yes |
| Table I resonance f / f0, broadside | Syed et al. 2016, CST, read | 0.47 | 0.465 | 1.06% | 5% | yes |
| Table I resonance f / f0, E 50 | Syed et al. 2016, CST, read | 0.71 | 0.7 | 1.41% | 5% | yes |
| Table I resonance f / f0, H 50 | Syed et al. 2016, CST, read | 0.665 | 0.64 | 3.76% | 5% | yes |
| Effective permittivity of a patch slab | Syed et al. 2016, their model | 8.4 | 7.728 | 8.00% | 8% | **no** |
| Effective permittivity of a patch slab | Syed et al. 2016, their model | 16.5 | 16.24 | 1.58% | 8% | yes |
| Effective permittivity of a patch slab | Syed et al. 2016, their model | 5.5 | 5.224 | 5.02% | 8% | yes |
| Effective permittivity of a patch slab | Syed et al. 2016, their model | 1.72 | 1.586 | 7.82% | 8% | yes |
| Table III, largest VSWR error 7-14 GHz, broadside | Syed et al. 2016, CST, read | 0 | 0.3524 | 0.352 | 0.3 | **no** |
| Table III, largest VSWR error 7-14 GHz, E 50 | Syed et al. 2016, CST, read | 0 | 0.3797 | 0.380 | 0.3 | **no** |
| Table III, largest VSWR error 7-14 GHz, H 50 | Syed et al. 2016, CST, read | 0 | 0.7261 | 0.726 | 0.3 | **no** |
| Couplings of the centre element, largest error | EdgeCEM 0.1.0 | 0 | 0.03522 | 0.035 | 0.05 | yes |
| Active reflection of the centre element, largest error in magnitude | EdgeCEM 0.1.0 | 0 | 0.03333 | 0.033 | 0.05 | yes |
| Largest change in Z on a finer mesh, all of the above | own mesh | 0 | 0.02256 | 0.023 | 0.03 | yes |

22 of 26 within tolerance

## The misses

**Table III of Syed et al., VSWR.** This is an octave-band connected-slot design under three
patch slabs. The result follows the CST curves at broadside and in the E-plane with errors up to
0.4, and misses the H-plane by up to 0.7. The paper leaves the geometry open: it gives the backing
once as 1.8 mm and once as 1.746 mm plus 0.254 mm, and it states a total height of 7.1 mm where its
tables add up to 9.25 mm. Sixteen readings of the text were tried, and none met the tolerance. The
table uses the one closest overall.

openEMS was given the same reading, with every patch drawn, and departs from the CST curves in the
same way:

| | GHz | CST, read | openEMS | Ours |
|---|---|---|---|---|
| Broadside | 14 | 1.60 | 1.86 | 1.98 |
| E 50 | 12.61 | 1.41 | 1.56 | 1.55 |
| H 50 | 8.41 | 1.74 | 1.10 | 1.05 |
| H 50 | 12.61 | 1.55 | 1.42 | 1.49 |

These are the only two frequencies in the band where the openEMS model reaches exactly 50 degrees, so
the largest miss, near 9 GHz, was not repeated itself. Our column uses gaps of 0.19 mm in the second
slab, as drawn in openEMS; the table above uses the printed 0.20 mm. Over the band openEMS and this
package stay within 0.13 of each other at broadside and in both planes.

- **H-plane.** The miss is not a numerical error of this solver or its patch model. What remains is
  our reading of the paper, the position of the patches, the feed, the metal thickness, or the values
  read from the printed curve.
- **Broadside at 14 GHz.** Here the position of the patches over the slots matters, and this package
  does not model it. With a gap between patches over the middle of the feed openEMS gives 1.86, and
  1.79 on the finest cells. With a patch there it gives 1.98 and 1.97. So this package can be 0.20
  away from openEMS, about half of the miss.

The rows stay at "no", since the published curves have not been reproduced.

**Effective permittivity of the first slab.** The published 8.4 comes from the authors' sheet
model, and this package gets 7.73, a hair outside the 8 percent tolerance. Meshing the patches
supports the lower value: the sheet model here agrees with meshed patches within 5 percent for all
three slabs of Table II, for both polarizations and up to 60 degrees, and for a sheet under a cover
of permittivity 2.2 or 6.

## Full-wave check of the worked designs

Both [worked designs](designs.md) were solved with openEMS 0.37.0, a time-domain solver that shares
no code with this package. It meshes every patch where this package uses a sheet model. Ports are the
same ideal gaps, and metal has no thickness or loss in either. The openEMS models are drawn from this
package's own description of the cell, so an error there would show in both; a test compares the
drawn heights and widths with numbers typed in by hand. The tolerances on VSWR were fixed before the
first run.

| Design | Plane and angles | Largest difference in VSWR | Bar | Met | Largest difference in S |
|---|---|---|---|---|---|
| Connected slots, 7 to 14 GHz | E and H, 0 to 50 deg | 0.096, broadside at 14 GHz | 0.3 | yes | 0.039 |
| Connected slots, 10.5 to 14 GHz | D, 36 to 51 deg | 0.048 | 0.3 | yes | 0.030 |
| Coupled dipoles, both ports, 3 to 9 GHz | E and H, 0 to 59 deg | 0.120, broadside at 9 GHz | 0.3 | yes | 0.024 |
| Coupled dipoles, both ports, 7 to 9 GHz | D, 40 to 55 deg | 0.037 | 0.3 | yes | 0.021 |

The slots have a VSWR between 1.0 and 1.4 everywhere, so a bar of 0.3 says little about them. The last
column is the difference of the complex scattering parameters. A solver that ignored the scan angle,
or took the E-plane for the H-plane, would be off by 0.19 to 0.26 there. The tests hold this column
below 0.1, a bar added after the results were known.

![Active VSWR of both designs against frequency: curves from this package and circles from openEMS close to them](figures/full_wave.png)

*Lines: this package. Circles: openEMS. A fixed phase step between cells is a scan angle that falls
with frequency: 72 degrees per cell is 54 degrees at 6 GHz for the dipoles, and 50 degrees at 9 GHz
for the slots.*

Both designs keep their goal at every point solved with openEMS. Its highest VSWR is 1.40 for the slots, where the goal is 2,
and 2.79 for the dipoles, where it is 3. This package gives 1.31 and 2.67 at the same two points.
For the dipoles the closest fit comes from solving 0.1 to 0.6 percent higher in frequency here. The
curves of the slots are too flat for such a fit: it gives anything from -1.5 to +1.9 percent. With a
patch instead of a gap over the middle of the slot feed the largest difference is 0.093, checked in
the E-plane.

openEMS has no boundary with a phase shift, so it scans in steps: a row of five cells between mirror
walls holds five phase steps, and a square of three by three gives the diagonal plane. Angles between
the steps were not compared. A narrow blind spot there would not show in this check.

openEMS itself was checked too, the first two rows before any design was solved:

| Check of openEMS | Result | Bar | Met |
|---|---|---|---|
| Resistance of the ideal current sheet to 60 deg, exact value known | 0.50% off | 2% | yes |
| Blind angle of PUMA Table IV without holes, HFSS 39.3 deg | 39.2 deg | 1.5 deg | yes |
| One cell at broadside, all designs, on two finer meshes, change in VSWR | 0.067 | 0.1 | yes |
| One cell at broadside, all designs, thicker absorber farther away, change in VSWR | 0.001 | 0.1 | yes |
| Dipoles, x port, H-plane to 59 deg, finer cells and thicker absorber, change in VSWR | 0.018 | 0.1 | yes |
| Dipoles in EMerge 3.0.10 (finite elements), 30 points to 54 deg, VSWR | 0.054 apart | 0.3 | yes |
| Dipoles in EdgeFEM 1.1.1 (finite elements), 14 points at broadside, VSWR | 0.065 apart | 0.3 | yes |

Driving another cell of that row changes the response to each phase step by 0.003 percent, as it
should when the walls repeat the row without end. The rows of the slots and the diagonal squares were
not repeated on a finer mesh.

EMerge and EdgeFEM model the feed gap in other ways, so openEMS was run again with each of their
feeds. `tests/test_fullwave.py` repeats the comparisons from stored curves without any of these
solvers, and
[`examples/fullwave`](https://github.com/jman4162/radiantarray/tree/main/examples/fullwave) has the
scripts that made them.

## Other checks in the test suite

| Check | Result |
|---|---|
| Triangular lattice, Pozar and Schaubert Fig. 6, against the printed circle-diagram angles | within 1.5 degrees; predicted angles within 0.2 |
| PUMA Table IV, the column predicted from the layers alone | within 0.3 degrees if the paper used a wavelength of 13.9 mm; at exactly 21.5 GHz it is 0.4 to 0.6 off |
| Blindness of a slot array caused by the wave between slot plane and ground | found within 1 degree of the prediction |
| Embedded pattern integrated over all directions, plus the power coupled to all elements | adds up to the incident power within 3 percent |
| Couplings summed over a 23 by 23 window, dual-polarized slots | return the active response within 0.03 |
| Files written for the other packages, read back by them | gain within 0.05 dB (phased-array-modeling) and 0.1 dB (OpenSatCom) |

Power balance and reciprocity hold to rounding error. They follow from the method and say nothing
about accuracy.

The figure on the front page repeats the case of Fig. 5. A simulator measurement in the same paper
(Fig. 9: dipoles in a waveguide, blind near 4.76 GHz) was compared by hand. With the dielectric
taken as lossless the peak falls at 4.78 GHz and the reflection differs from the measured points by
0.06 on average (root mean square, eleven points read from the plot). The paper does not give the
loss tangent, so this is not in the table.

## Mesh

`sweep` solves the corners of the sweep again on a finer mesh, at the largest angle of every scan
plane, and reports the largest change in S. On the default mesh the change is below 0.03 for the
published cases. It is slightly more for dual-polarized dipoles whose arms overlap a fraction of a
millimetre apart, and `sweep` then warns.

This is the change over one refinement, not a bound on the error. For the two
[worked designs](designs.md), at their worst points, S moves by 0.002 and 0.004 on one refinement
and by 0.003 and 0.005 against a much finer mesh (`examples/design_details.py`).
