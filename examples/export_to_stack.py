"""Take one frequency of the stored dual-polarized design to the rest of the antenna stack.

    pip install "radiantarray[pam]" opensatcom phased-array-systems
    python examples/export_to_stack.py

Writes files to examples/output, reads each with the package it is for, and prints the gain of an
8 by 8 array steered to 30 degrees as each package computes it.
"""

from pathlib import Path

import dual_pol_tcda as design
import numpy as np
from opensatcom.antenna.coupling import CouplingAwareAntenna
from opensatcom.antenna.edgefem_loader import load_npz_artifact
from phased_array import read_touchstone
from phased_array_systems.models.rf.loadpull import load_scan_csv

import radiantarray as ra
from radiantarray.interop.opensatcom import write_npz
from radiantarray.interop.phased_array import element_patterns
from radiantarray.interop.phased_array_systems import fit_cosine, write_scan_csv
from radiantarray.interop.touchstone import write_window

OUT = Path(__file__).parent / "output"
F, N, THETA = 6e9, 8, 30.0
MESH = ra.Mesh(16, 4, 1.0)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    cell = design.build(**design.DESIGN)
    scan = ra.sweep(cell, F, ra.ScanVolume(60, 4), design.Z0, MESH, check_mesh=False)
    pattern = ra.element_pattern(
        cell, F, np.arange(0, 91, 10.0), np.arange(0, 361, 30.0), design.Z0, MESH
    )
    coupling = ra.mutual_coupling(cell, F, (N - 1, N - 1), design.Z0, MESH, samples=16)

    at = np.isclose(np.degrees(scan.theta), THETA) & (scan.phi == 0)
    ours = N**2 * scan.realized_gain[0, at, 0][0]
    print(f"radiantarray           {10 * np.log10(ours):.2f} dBi")

    field = element_patterns(pattern)["x"](np.radians([THETA]), np.zeros(1))
    gain = N**2 * sum(abs(e[0]) ** 2 for e in field)
    print(f"phased-array-modeling  {10 * np.log10(gain):.2f} dBi")

    data = load_npz_artifact(write_npz(OUT / "array_x", coupling, pattern, N, N, "x"))
    antenna = CouplingAwareAntenna(data, steering_az_deg=0.0, steering_el_deg=THETA)
    gain_dbi = float(np.squeeze(antenna.gain_dbi(np.array([THETA]), np.zeros(1), F)))
    print(f"OpenSatCom             {gain_dbi:.2f} dBi, co-polar")

    rows = load_scan_csv(write_scan_csv(OUT / "scan_x.csv", scan, F, "x"))
    fit = fit_cosine(scan, F, "x")
    print(f"phased-array-systems   {len(rows)} scan points, element_cos_exp {fit.exponent:.2f} "
          f"(worst error {fit.worst_error_db:.1f} dB)")  # fmt: skip

    ports = read_touchstone(write_window(OUT / "window", [coupling], 4, 4))["s"].shape[1]
    print(f"Touchstone             {ports} ports, 4 by 4 window, both polarizations")
