# Changelog

## 0.1.1 (unreleased)

The solver is unchanged.

- Both worked designs compared with openEMS in the E-, D- and H-planes. The largest difference in
  VSWR is 0.12, against a tolerance of 0.3 fixed beforehand. Both designs keep their goals at the
  points compared.
- openEMS run on Table III of Syed et al. It agrees with this package within 0.13, or 0.20 on its
  finest mesh, and departs from the published CST curves in the same way. The H-plane miss is not a
  numerical error of this solver.
- The openEMS curves are stored in `tests/data/fullwave`, and `tests/test_fullwave.py` compares the
  package with them. The scripts that made them are in `examples/fullwave`.

## 0.1.0 (2026-12-26)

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
