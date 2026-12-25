# Accuracy

Nothing here compares with a measurement of a design made with this package. The references are
exact solutions, published numbers, HFSS and CST curves printed in papers, and another solver. The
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
table uses the one closest overall. Until a design with an unambiguous geometry has been compared,
treat VSWR under several patch slabs as uncertain by a few tenths.

**Effective permittivity of the first slab.** The published 8.4 comes from the authors' sheet
model, and this package gets 7.73, a hair outside the 8 percent tolerance. Meshing the patches
supports the lower value: the sheet model here agrees with meshed patches within 5 percent for all
three slabs of Table II, for both polarizations and up to 60 degrees, and for a sheet under a cover
of permittivity 2.2 or 6.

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
