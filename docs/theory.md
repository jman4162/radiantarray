# How it works

## Conventions

Time dependence is `exp(+jωt)`. Lengths are in metres, frequencies in hertz, impedances in ohms,
and angles in radians except where a name ends in `_deg`. The array lies in the xy plane and
radiates toward +z. For a beam at `(θ, φ)` the cell at position `r` is driven with phase
`exp(-j k_t·r)`, where `k_t = k0 sinθ (cosφ, sinφ)`. Co- and cross-polarization follow Ludwig's
third definition.

## The infinite array

Every cell of an infinite array driven with a linear phase sees the same fields apart from that
phase, so one cell is enough. The solver expands the current on the metal, or the magnetic
current in the slots, in rooftop functions. It tests the field with the same functions (Galerkin
method of moments). The field of a periodic current is a sum over Floquet harmonics, each a plane
wave with transverse wavenumber `k_t + m b1 + n b2`. In a layered stack each harmonic splits into
a TM and a TE transmission line, as in Pozar and Schaubert (1984).

Three choices keep this fast:

- The grid follows the edges of the metal, so impedance changes smoothly when a dimension changes.
- A rooftop is a function of x times a function of y, so the double sum over harmonics becomes
  two matrix products.
- A harmonic that has decayed by 14 nepers no longer sees the next interface and is dropped from
  the rest of the stack.

On a laptop one frequency and direction takes 4 to 9 ms for a single-polarized cell and 10 to
100 ms for a dual-polarized one. The lower figures are for the mesh used in the design search. Very
narrow strips need more harmonics: the dipoles of Pozar and Schaubert, 0.002 wavelengths wide, take
about 0.1 to 0.3 s.

## Ports

A port is an ideal source spread over a gap of stated width. The width is part of the design
because the reactance depends on it. In an early test the gap was one mesh cell wide, and the
resistance fell from 327 to 165 ohms as the mesh was refined. With a fixed gap it stayed within
4 percent. Feed lines, baluns and vias are not modeled, so impedances are those at the gap.

## Artificial dielectrics

A slab of small square patches is replaced by a shunt susceptance per sheet. Two static problems
for one patch among its neighbours give the electric and the magnetic part, with 25 unknowns
each. Against meshed patches the result is within 5 percent, for both polarizations and up to
60 degrees, on the slabs of Syed et al. (2016). The model leaves out the near-field coupling
between the element and the lowest sheet and between unlike slabs. A sheet sees the material it
touches, with its loss, as if that material went on for at least a third of the patch period.
Patches in neighbouring sheets are taken as aligned.

## Scan blindness

A guided wave of the stack whose propagation constant equals the transverse wavenumber of a
Floquet harmonic can trap all the power. `UnitCell.guided_waves` finds those waves and
`blind_angles` lists the directions. The prediction ignores the metal, so read it as a hint about
the stack. For thin dipoles the true angle is within about a degree. Wide or coupled elements move
it by 10 degrees or more, and guide waves of their own that the layers alone do not have.

`verify` therefore looks at the solution itself. A blind spot can be much narrower than the scan
grid, but it bends the scattering matrix over a wider range of angles. Every interval of the grid is
halved until the matrix changes along a straight line, and each peak is then followed to its top.
Predicted angles are added to the grid. This is done in the scan planes and in the planes towards
the nearest Floquet harmonics, where a blind arc comes closest to broadside. On 60 random cells it
found the same total reflections as a scan every 0.2 degrees in three planes. Between those planes
nothing is checked; add some with `ScanVolume(extra_phi_deg=...)`.

`optimize(blind_margin_deg=...)` keeps the predicted angles away from the scan volume during the
search.

## Mutual coupling

The active scattering matrix is a Fourier series in the phase between cells, and its coefficients
are the couplings between elements. `mutual_coupling` averages it over one period of phasing. That
period includes phasings beyond endfire, where the array radiates nothing. The response has a cusp
at the light circle and turns quickly near guided waves, so cells of phasing crossed by those
circles are divided again. The change this makes is returned as `sampling_error`.

## Embedded patterns

The gain of one driven element, with all others terminated, equals the gain per element of the
fully driven array at the same direction. `element_pattern` therefore solves one phasing per
direction.

## What is left out

- Edges. A finite array differs from this model near its rim.
  [EdgeCEM](https://github.com/jman4162/EdgeCEM) solves finite arrays of metal elements in free
  space.
- Vias, probes, baluns and feed lines, and with them the common-mode resonances they cause. A
  design from this package still needs its feed. `common_mode_frequency` gives a first estimate of
  that resonance for dipoles on unbalanced vertical lines.
- Conductor loss and metal thickness. Dielectric loss is included.
- Curved or tapered outlines, and slots combined with metal strips in one cell.

## Sources

- D. M. Pozar and D. H. Schaubert, "Scan blindness in infinite phased arrays of printed dipoles,"
  IEEE Trans. Antennas Propag. 32(6), 1984.
- S. S. Holland and M. N. Vouvakis, "The planar ultrawideband modular antenna (PUMA) array," IEEE
  Trans. Antennas Propag. 60(1), 2012.
- W. H. Syed, D. Cavallo, H. Thippur Shivamurthy and A. Neto, "Wideband, wide-scan planar array of
  connected slots loaded with artificial dielectric superstrates," IEEE Trans. Antennas Propag.
  64(2), 2016.
- T. D. Carozzi and G. Woan, "A fundamental figure of merit for radio polarimeters," IEEE Trans.
  Antennas Propag. 59(6), 2011.
