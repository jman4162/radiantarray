# radiantarray

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25778754.svg)](https://doi.org/10.5281/zenodo.25778754)

Design wideband, wide-scan elements for phased arrays, in Python. `radiantarray` solves one cell
of an infinite array of printed elements, in one or two polarizations, at any scan angle, and
searches for dimensions that keep it matched over a band and a scan volume.

- **Elements.** Tightly coupled dipoles, connected slots and printed dipoles, or any cell you can
  draw with rectangles. Rectangular and skewed lattices.
- **Superstrates.** Dielectric layers, and artificial dielectrics made of small patches.
- **What you get.** Active impedance and VSWR against scan, scan blindness, cross-polarization,
  coupling between ports and between elements, embedded patterns, grating-lobe power.
- **Design search.** The worst reflection over the band and scan volume is minimized. The result
  is then solved again on a finer mesh and a denser grid that closes in on blind spots between
  its points.
- **Exports** to [phased-array-modeling](https://pypi.org/project/phased-array-modeling/),
  [OpenSatCom](https://pypi.org/project/opensatcom/),
  [phased-array-systems](https://pypi.org/project/phased-array-systems/) and Touchstone.

The solver is a periodic method of moments written with NumPy and SciPy. One frequency and
direction takes 5 to 100 ms on a laptop for the cells above, and longer for hair-thin strips.

**Status: alpha.** Checked against published results, HFSS and CST curves from the literature and
full-wave solvers. Some comparisons miss their targets, listed [below](#how-accurate-is-it). Nothing
designed with it has been built.

![Reflection against scan angle for a printed-dipole array, with peaks at the published blind angles](https://raw.githubusercontent.com/jman4162/radiantarray/main/docs/figures/blindness.png)

## Install

```bash
pip install radiantarray
```

## Example

```python
import numpy as np
import radiantarray as ra

mm = 1e-3
cell = ra.tcda(
    dx=15 * mm,
    dy=15 * mm,
    width=4 * mm,
    feed_gap=1.5 * mm,
    tip_gap=0.8 * mm,
    tip_capacitance=0.05e-12,
    substrate=[ra.Layer(9 * mm)],
    superstrate=[ra.Layer(4 * mm, 1.7)],
)
result = ra.sweep(cell, np.linspace(4e9, 8e9, 5), ra.ScanVolume(60, 2), z0=150)
print(result.active_vswr[:, :, 0].round(2))  # rows: frequency, columns: scan direction
print(result.mesh_error)  # change in S on a finer mesh
```

The [quickstart](https://github.com/jman4162/radiantarray/blob/main/docs/quickstart.md) covers dual polarization, coupling, blind angles and the
design search.

## Two designs from the search

| Design | Goal | Worst active VSWR | Catch |
|---|---|---|---|
| Connected slots under patch slabs, one polarization, 7 to 14 GHz, scan to 50 degrees | 2 | 1.41 | Cross-polarization of -10.5 dB at 45 degrees; the feed is not designed |
| Coupled dipoles, two polarizations, 3 to 9 GHz, scan to 60 degrees | 3 | 2.67 | 2.79 in openEMS, and 3.51 with dimensions and materials off by 2 percent; the feed is not designed |

[Dimensions, curves and limits](https://github.com/jman4162/radiantarray/blob/main/docs/designs.md)
of both. The scripts are in `examples/`.

## How accurate is it?

| Compared with | Quantity | Difference |
|---|---|---|
| Wheeler's ideal current sheet | Resistance and cross-polarization at 60 degrees | below 0.01%, below 0.01 dB |
| Pozar and Schaubert 1984 | Three blind angles, two resistances | 0.5 degrees, 2.5% |
| HFSS, in Holland and Vouvakis 2012 | Four blind angles of coupled dipoles | 0.8 degrees |
| CST, in Syed et al. 2016 | Resonance of connected slots under patches, three scan angles | 4% in frequency |
| CST, same paper | VSWR of an octave design with three patch slabs | up to 0.4, and **0.7 in the H-plane; the target was 0.3** |
| openEMS, same reading of that paper | VSWR of the same design | 0.13, or 0.20 on its finest mesh |
| openEMS, both designs above | Active VSWR in the E-, D- and H-planes | 0.12; the target was 0.3 |
| EdgeCEM, 11 by 11 dipoles | Couplings and active reflection of the centre element | 0.04 |

The largest difference is given. [The full table](https://github.com/jman4162/radiantarray/blob/main/docs/validation.md) has every row, its tolerance,
and what is known about the misses.

## What it leaves out

- **The feed.** Ports are ideal gaps. Baluns, vias and probes are not modeled, nor are the
  common-mode resonances they can cause.
- **Edges.** The array is infinite. [EdgeCEM](https://github.com/jman4162/EdgeCEM) solves finite
  arrays of metal elements.
- **Conductor loss, metal thickness and curved outlines.**

So use it to choose an architecture, dimensions and a layer stack, then finish the design with its
feed in a full-wave solver. `radiantarray.interop.compare` lines the two up.

## Documentation

[Quickstart](https://github.com/jman4162/radiantarray/blob/main/docs/quickstart.md) · [Worked designs](https://github.com/jman4162/radiantarray/blob/main/docs/designs.md) ·
[Accuracy](https://github.com/jman4162/radiantarray/blob/main/docs/validation.md) · [How it works](https://github.com/jman4162/radiantarray/blob/main/docs/theory.md) ·
[With the antenna stack](https://github.com/jman4162/radiantarray/blob/main/docs/integration.md) ·
[Reference](https://jman4162.github.io/radiantarray/reference/)

## Development

```bash
uv sync --all-extras --group dev
uv run pytest
uv run ruff check . && uv run mypy
```

## Citation

If you use `radiantarray` in academic work, please cite the version you used:

```bibtex
@software{hodge2026radiantarray,
  author  = {Hodge, John},
  title   = {radiantarray: Infinite-array design of wideband, wide-scan printed phased-array radiators},
  year    = {2026},
  version = {0.1.1},
  doi     = {10.5281/zenodo.25778754},
  url     = {https://github.com/jman4162/radiantarray},
  license = {Apache-2.0}
}
```

This DOI covers all versions, and [Zenodo](https://doi.org/10.5281/zenodo.25778754) lists a separate
one for each release since 0.1.1. BibTeX styles that do not know `@software` treat it as `@misc`.

## License

Apache-2.0
