"""Scan data for phased-array-systems (``phased_array_systems``)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from radiantarray.results import ScanResult

_COLUMNS = (
    "theta_deg", "phi_deg", "element_idx", "Gamma_real", "Gamma_imag", "Z_real", "Z_imag", "VSWR",
)  # fmt: skip


def _pick(result: ScanResult, frequency: float, port: str | None) -> tuple[int, int]:
    f = int(np.argmin(np.abs(result.frequency - frequency)))
    if abs(result.frequency[f] - frequency) > 1e-6 * frequency:
        raise ValueError(f"{frequency:g} Hz was not solved; the sweep has {result.frequency}")
    name = result.port_names[0] if port is None else port
    if name not in result.port_names:
        raise ValueError(f"no port {name!r}; the cell has {result.port_names}")
    return f, result.port_names.index(name)


def write_scan_csv(
    path: str | Path, result: ScanResult, frequency: float, port: str | None = None
) -> Path:
    """Write active reflection against scan for ``load_scan_csv``.

    Every element of an infinite array sees the same load, so each direction has one row.
    """
    f, i = _pick(result, frequency, port)
    gamma = result.active_reflection[f, :, i]
    if np.any(np.abs(gamma) >= 1):
        raise ValueError("a direction with full reflection has no finite VSWR to export")
    out = Path(path)
    with out.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(_COLUMNS)
        for theta, phi, g in zip(np.degrees(result.theta), np.degrees(result.phi), gamma,
                                 strict=True):  # fmt: skip
            z = result.z0 * (1 + g) / (1 - g)
            row = [theta, phi, g.real, g.imag, z.real, z.imag, (1 + abs(g)) / (1 - abs(g))]
            numbers = [repr(float(v)) for v in row]
            writer.writerow([*numbers[:2], 0, *numbers[2:]])
    return out


@dataclass(frozen=True)
class CosineFit:
    """``gain = peak * cos(theta) ** exponent`` fitted to an element, and how well it holds.

    ``exponent`` goes into ``element_cos_exp``. That field has no place for the peak or for
    differences between planes, so ``worst_error_db`` tells whether the fit is usable.
    """

    exponent: float
    peak_dbi: float
    rms_error_db: float
    worst_error_db: float


def fit_cosine(result: ScanResult, frequency: float, port: str | None = None) -> CosineFit:
    """Least-squares fit, in dB, of the realized gain over the directions of a sweep."""
    f, i = _pick(result, frequency, port)
    if np.ptp(np.cos(result.theta)) < 1e-3:
        raise ValueError("the sweep needs more than one scan angle")
    power = result.realized_gain[f, :, i]
    if np.any(power <= 0):
        raise ValueError("the port radiates nothing in some direction; leave out blind angles")
    gain = 10 * np.log10(power)
    basis = np.column_stack([np.ones(gain.size), 10 * np.log10(np.cos(result.theta))])
    (peak, exponent), *_ = np.linalg.lstsq(basis, gain, rcond=None)
    if exponent < 0:  # the consumer takes no negative exponent
        exponent, peak = 0.0, gain.mean()
    error = basis @ np.array([peak, exponent]) - gain
    return CosineFit(
        float(exponent),
        float(peak),
        float(np.sqrt(np.mean(error**2))),
        float(np.abs(error).max()),
    )
