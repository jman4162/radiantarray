"""Touchstone 1.1 export of finite windows of an infinite array."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from radiantarray.coupling import Coupling


def write_touchstone(
    path: str | Path, frequencies: ArrayLike, s: ArrayLike, z0: float = 50.0, comment: str = ""
) -> Path:
    """Write ``s`` with shape ``(frequencies, ports, ports)`` as real-imaginary pairs in Hz.

    The ``.sNp`` extension is added when missing and must match the port count when given.
    Returns the path written.
    """
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    data = np.asarray(s, dtype=complex)
    data = data[None] if data.ndim == 2 else data
    if data.ndim != 3 or data.shape[0] != f.size or data.shape[1] != data.shape[2]:
        raise ValueError(f"s must have shape (frequencies, n, n), got {data.shape}")
    if not np.all(np.isfinite(data)) or not (math.isfinite(z0) and z0 > 0):
        raise ValueError("s must be finite and z0 positive")
    if not np.all(np.isfinite(f)) or np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("frequencies must be positive, finite and strictly increasing")
    n = data.shape[1]
    out = Path(path)
    suffix = f".s{n}p"
    if out.suffix.lower() != suffix:
        if re.fullmatch(r"\.s\d+p", out.suffix.lower()):
            raise ValueError(f"{out.name} does not match a {n}-port network ({suffix})")
        out = out.with_name(out.name + suffix)
    lines = [f"! {line}" for line in comment.splitlines()]
    lines.append(f"# Hz S RI R {float(z0)!r}")
    for value, matrix in zip(f, data, strict=True):
        if n == 2:  # the two-port format alone lists S11 S21 S12 S22
            rows = [matrix.T.ravel()]
        else:
            rows = [row[i : i + 4] for row in matrix for i in range(0, n, 4)]
        for i, row in enumerate(rows):
            pairs = " ".join(f"{float(v.real)!r} {float(v.imag)!r}" for v in row)
            lines.append(f"{float(value)!r} {pairs}" if i == 0 else f"  {pairs}")
    out.write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
    return out


def write_window(path: str | Path, couplings: Sequence[Coupling], nx: int, ny: int) -> Path:
    """Write an ``nx`` by ``ny`` window of the infinite array, one frequency per coupling.

    A dual-polarized cell gives two ports per element. The header names every port in order.
    """
    if not couplings:
        raise ValueError("a window needs at least one coupling")
    first = couplings[0]
    if any((c.port_names, c.z0, c.lattice) != (first.port_names, first.z0, first.lattice)
           for c in couplings):  # fmt: skip
        raise ValueError("the couplings belong to different arrays")
    header = [
        f"radiantarray: {nx} by {ny} window of an infinite array; edge elements are not modeled",
        "port = cell (ix, iy), port name",
    ]
    cells = [(ix, iy, name) for ix in range(nx) for iy in range(ny) for name in first.port_names]
    header += [f"{i + 1} = ({ix}, {iy}), {name}" for i, (ix, iy, name) in enumerate(cells)]
    s = np.stack([c.matrix(nx, ny) for c in couplings])
    return write_touchstone(path, [c.frequency for c in couplings], s, first.z0, "\n".join(header))
