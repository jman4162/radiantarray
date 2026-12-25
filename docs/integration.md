# Using it with the antenna stack

`radiantarray` sits between requirements and array or link tools. It turns a layer stack, an
element and a scan volume into element data that the other packages read.

| Package | What it gets | Function |
|---|---|---|
| [phased-array-modeling](https://pypi.org/project/phased-array-modeling/) | One polarized pattern per port | `interop.phased_array.element_patterns` |
| [OpenSatCom](https://pypi.org/project/opensatcom/) | Couplings and co-polar pattern, one file per port | `interop.opensatcom.write_npz` |
| [phased-array-systems](https://pypi.org/project/phased-array-systems/) | Active reflection against scan, and a cosine exponent | `interop.phased_array_systems.write_scan_csv`, `fit_cosine` |
| Circuit tools, and anything that reads Touchstone | A finite window of the infinite array | `interop.touchstone.write_window` |
| CST, HFSS or a measurement | The difference from a reference | `interop.compare.compare` |

The test suite writes each file, reads it with the package it is meant for, and compares gain or
reflection with the solver's own result.

```python
import radiantarray as ra
from radiantarray.interop.opensatcom import write_npz
from radiantarray.interop.phased_array import element_patterns
from radiantarray.interop.touchstone import write_window

pattern = ra.element_pattern(cell, 10e9, z0=100)
coupling = ra.mutual_coupling(cell, 10e9, reach=(7, 7), z0=100)

elements = element_patterns(pattern)  # {"x": ..., "y": ...}
write_npz("array_x.npz", coupling, pattern, 8, 8, "x")  # OpenSatCom
write_window("array", [coupling], 8, 8)  # array.s128p
```

## Three things to know

**Gain counts mismatch once.** Patterns hold realized gain: coupling and mismatch are already in
them. OpenSatCom multiplies by `sqrt(1 - |Snn|²)` itself, so its file has that factor divided out.

**A window is not a finite array.** `write_window` gives every element the couplings it has deep
inside a large array.

**The cosine exponent is a rough summary.** phased-array-systems describes an element by one
exponent. `fit_cosine` returns its worst error over the directions of the sweep. That package has
no input for element mismatch yet, so subtract it from the link budget by hand.

## Dual polarization

Ports are named after the field they radiate, `"x"` and `"y"`. In exports of finite windows the
ports of one cell come together: `(0, 0) x`, `(0, 0) y`, `(0, 1) x`, and so on. The Touchstone
header lists them.
