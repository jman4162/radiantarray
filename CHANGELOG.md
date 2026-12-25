# Changelog

## 0.1.0 (unreleased)

First version.

- Periodic method-of-moments solver for metal strips and slots in layered dielectrics, with
  rectangular and skewed lattices, lumped loads and ideal gap ports.
- Parametric cells: printed dipole, tightly coupled dipole and connected slot, each single- or
  dual-polarized, with dielectric and artificial-dielectric superstrates.
- Active impedance and VSWR, coupling between the two polarizations, embedded gain,
  cross-polarization, grating-lobe power and an error estimate from mesh refinement.
- Guided waves of the stack, on both sides of a slot plane, and the blind angles they predict.
- Coupling between elements by the array scanning method, finite windows and embedded patterns.
- Design search over a band and a scan volume, with optional limits on cross-polarization, feature
  size and predicted blind angles, followed by a dense check that closes in on narrow
  blind spots.
- Exports to phased-array-modeling, OpenSatCom, phased-array-systems and Touchstone, and
  comparison with an external solver.
