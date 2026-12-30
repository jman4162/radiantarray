# radiantarray

Design wideband, wide-scan elements for phased arrays, in Python. The package solves one cell of an
infinite array of printed elements, in one or two polarizations, at any scan angle, and searches
for dimensions that keep it matched over a band and a scan volume.

![Reflection against scan angle for a printed-dipole array, with peaks at the published blind angles](figures/blindness.png)

*Printed dipoles on a grounded slab. The array reflects everything at the two angles where the slab
guides the power away. Circles: angles published by Pozar and Schaubert in 1984.*

| You want to | Start here |
|---|---|
| Solve a first cell | [Quickstart](quickstart.md) |
| See complete designs and their limits | [Worked designs](designs.md) |
| Know what has been checked, and what missed | [Accuracy](validation.md) |
| Understand the method and what it leaves out | [How it works](theory.md) |
| Feed an array or link model | [Antenna stack](integration.md) |

## When to use something else

- **Finite arrays, edge elements, Vivaldi elements, radomes, platforms:**
  [EdgeCEM](https://github.com/jman4162/EdgeCEM).
- **Feeds, baluns, vias, curved outlines:** a commercial full-wave solver. Start it from the
  dimensions found here, and compare with `interop.compare`.
- **Beams, tapers and beamforming:**
  [phased-array-modeling](https://pypi.org/project/phased-array-modeling/), with element patterns
  exported from here.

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
