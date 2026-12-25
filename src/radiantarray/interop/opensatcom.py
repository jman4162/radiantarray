"""Coupling files for OpenSatCom's ``CouplingAwareAntenna``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from radiantarray.coupling import Coupling
from radiantarray.pattern import ElementPattern


def write_npz(
    path: str | Path,
    coupling: Coupling,
    pattern: ElementPattern,
    nx: int,
    ny: int,
    port: str | None = None,
) -> Path:
    """Write an ``nx`` by ``ny`` window for ``opensatcom``'s ``load_npz_artifact``.

    OpenSatCom works with one scalar pattern per element, so a file holds one port name, its
    couplings, and the Ludwig-3 co-polar part of its pattern. The other port of a
    dual-polarized cell is terminated. The reader takes patterns as gain on accepted power and
    multiplies by ``sqrt(1 - |Snn|^2)``; that factor is divided out here so that mismatch
    counts once.
    """
    names = coupling.port_names
    if names != pattern.port_names or coupling.z0 != pattern.z0:
        raise ValueError("the coupling and the pattern belong to different arrays")
    if not np.isclose(coupling.frequency, pattern.frequency):
        raise ValueError("the coupling and the pattern are at different frequencies")
    port = names[0] if port is None else port
    if port not in names:
        raise ValueError(f"no port {port!r}; the cell has {names}")
    i = names.index(port)
    s = coupling.matrix(nx, ny)[i :: len(names), i :: len(names)]
    own = abs(s[0, 0])
    if own >= 1:
        raise ValueError("cannot export a fully reflected port (|Snn| >= 1)")
    e_theta, e_phi = (e[..., i] for e in pattern.at_ports)
    angle = np.radians(pattern.phi_deg) - pattern.polarization[i]
    co = (e_theta * np.cos(angle) - e_phi * np.sin(angle)) / np.sqrt(1 - own**2)
    ix, iy = (g.ravel().astype(float) for g in np.meshgrid(range(nx), range(ny), indexing="ij"))
    places = coupling.lattice.positions(ix, iy)
    places = np.column_stack([places - places.mean(axis=0), np.zeros(nx * ny)])
    out = Path(path)
    out = out if out.suffix == ".npz" else out.with_name(out.name + ".npz")
    np.savez(
        out,
        coupling_matrix=s,
        element_patterns=np.broadcast_to(co, (nx * ny, *co.shape)),
        theta_grid_deg=pattern.theta_deg,
        phi_grid_deg=pattern.phi_deg,
        freq_hz=np.array(coupling.frequency),
        array_positions_m=places,
        metadata_keys=np.array(["source", "pattern_kind", "z0", "port"]),
        metadata_values=np.array(["radiantarray", "embedded", repr(coupling.z0), port]),
    )
    return out
