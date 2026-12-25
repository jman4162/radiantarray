"""Fit a parametric cell to a band and a scan volume, then check the result densely."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import differential_evolution, minimize, minimize_scalar

from radiantarray.constants import ComplexArray, FloatArray
from radiantarray.geometry import UnitCell, smallest_feature
from radiantarray.lattice import Lattice
from radiantarray.results import (
    ScanResult,
    check_frequencies,
    check_impedance,
    scattering,
    sweep,
)
from radiantarray.scan import ScanVolume
from radiantarray.solver import Mesh, Solver
from radiantarray.surfacewaves import blind_angles

SEARCH_MESH = Mesh(16, 4, 1.0)
"""Mesh used inside the search: a few percent off in S, several times faster than default."""

_REFUSED = 10.0
_BEND = 0.03
"""Halve a scan interval while S at its middle is further than this from a straight line."""
_FINEST = math.radians(0.05)
_BLIND = 0.9


@dataclass(frozen=True)
class BlindSpot:
    """A peak of the mismatch above 0.9 in one plane of the scan volume, in hertz and radians.

    One at the scan limit may still be rising there, towards a peak outside the volume.
    """

    frequency: float
    theta: float
    phi: float
    mismatch: float


@dataclass(frozen=True)
class Verification:
    """A dense check of one design.

    ``worst`` is the largest :attr:`ScanResult.mismatch` found, between the points of ``scan``
    included, at ``worst_at = (frequency, theta, phi)``.
    """

    scan: ScanResult
    blind_spots: tuple[BlindSpot, ...]
    worst: float
    worst_at: tuple[float, float, float]

    @property
    def worst_vswr(self) -> float:
        """The VSWR that goes with ``worst``."""
        return (1 + self.worst) / (1 - self.worst) if self.worst < 1 else math.inf


@dataclass(frozen=True)
class Optimum:
    """Best design found. ``score`` is the objective on the search grid and mesh."""

    parameters: dict[str, float]
    cell: UnitCell
    z0: float
    score: float
    evaluations: int
    verification: Verification


@dataclass(frozen=True)
class _Score:
    """The objective, in parameters scaled to the unit cube. Processes can pass it around."""

    build: Callable[..., UnitCell]
    names: tuple[str, ...]
    low: FloatArray
    high: FloatArray
    z0: float | tuple[float, float]
    frequencies: FloatArray
    scan: ScanVolume
    mesh: Mesh
    max_cross_pol_db: float | None
    min_feature: float
    blind_margin_deg: float | None

    def unpack(self, x: FloatArray) -> tuple[dict[str, float], float]:
        """Parameters of the cell, and the feed impedance."""
        scaled = self.low + np.clip(x, 0, 1) * (self.high - self.low)
        values = dict(zip(self.names, scaled.tolist(), strict=True))
        z0 = values.pop("z0") if isinstance(self.z0, tuple) else self.z0
        return values, float(z0)

    def __call__(self, x: FloatArray) -> float:
        values, z0 = self.unpack(x)
        try:
            cell = self.build(**values)
            if smallest_feature(cell) < self.min_feature:
                return _REFUSED
            result = sweep(cell, self.frequencies, self.scan, z0, self.mesh, check_mesh=False)
        except ValueError:
            return _REFUSED
        total = float(result.mismatch.max())
        if self.max_cross_pol_db is not None:
            one = len(result.port_names) == 1
            level = result.cross_pol_db if one else result.intrinsic_cross_pol_db
            # NaN is a direction without radiation, which the mismatch already counts as 1.
            highest = float(np.max(level, initial=-math.inf, where=~np.isnan(level)))
            total += max(0.0, highest - self.max_cross_pol_db) / 10
        if self.blind_margin_deg is not None:
            limit = self.scan.theta_max_deg + self.blind_margin_deg
            planes = _planes(cell, self.scan)
            angles = [_predicted(cell, float(f), planes).values() for f in self.frequencies]
            nearest = min(itertools.chain(*itertools.chain(*angles)), default=math.inf)
            total += min(1.0, max(0.0, (limit - math.degrees(nearest)) / self.blind_margin_deg))
        return total


def _planes(cell: UnitCell, scan: ScanVolume) -> list[float]:
    """Azimuths to check in radians: the scan planes, and those towards the nearest harmonics.

    A guided wave blinds the array along arcs centred on the harmonics, so an arc comes closest
    to broadside in the plane of its harmonic. On a triangular lattice that is no scan plane.
    """
    b = cell.lattice.reciprocal
    steps = [(m, n) for m in range(-3, 4) for n in range(4) if (n, m) > (0, 0)]
    vectors = [m * b[0] + n * b[1] for m, n in steps]
    shortest = min(float(np.hypot(*v)) for v in vectors)
    planes = list(scan.planes_deg)
    for x, y in vectors:
        p = math.degrees(math.atan2(y, x)) % 180
        if math.hypot(x, y) < 1.05 * shortest and not any(
            abs(math.remainder(p - known, 180)) < 1e-6 for known in planes
        ):
            planes.append(p)
    return [math.radians(p) for p in sorted(planes)]


def _predicted(
    cell: UnitCell, frequency: float, planes: Sequence[float]
) -> dict[float, list[float]]:
    """Blind angles in each plane that the guided waves of the stack predict."""
    waves = cell.guided_waves(frequency)
    return {
        phi: [
            blind.theta
            for field in set(cell.polarization)
            for blind in blind_angles(waves, cell.lattice, frequency, phi, field)
        ]
        for phi in planes
    }


def _worst_port(s: ComplexArray) -> float:
    return float(np.sqrt(np.sum(np.abs(s) ** 2, axis=0)).max())


def verify(
    cell: UnitCell,
    frequencies: ArrayLike,
    scan: ScanVolume,
    z0: float = 50.0,
    mesh: Mesh | None = None,
    step_deg: float = 5.0,
) -> Verification:
    """Solve a design on a dense scan grid and look for blind spots between its points.

    A blind spot can be much narrower than the grid, but it bends the scattering matrix over a
    wider range of angles. Each interval of the grid is therefore halved until the matrix at its
    middle lies on a straight line between its ends, to 0.03, or until it is 0.05 degrees wide.
    Every peak of the mismatch is then followed to its top.
    Angles where the guided waves of the stack predict blindness are added to the grid. This is
    done in every scan plane, and in the planes towards the nearest Floquet harmonics. A cell
    with two ports and no symmetry can differ between an azimuth and the opposite one; ask for
    both with ``ScanVolume(extra_phi_deg=...)``.
    """
    f = check_frequencies(frequencies)
    z0 = check_impedance(z0)
    result = sweep(cell, f, scan.dense(step_deg), z0, mesh)
    solver, edge = Solver(cell, result.mesh), math.radians(scan.theta_max_deg)
    planes = _planes(cell, scan)
    at = np.unravel_index(int(np.argmax(result.mismatch)), result.mismatch.shape)
    worst = float(result.mismatch[at])
    where = (float(f[at[0]]), float(result.theta[at[1]]), float(result.phi[at[1]]))
    spots = []
    for a, fa in enumerate(f.tolist()):
        predicted = _predicted(cell, fa, planes)
        centre = 1.0  # mismatch at broadside, or 0 once some plane rises away from it
        for phi in planes:
            mine = np.flatnonzero((np.abs(result.phi - phi) < 1e-9) | (result.theta == 0))
            known = {float(result.theta[k]): result.s[a, k] for k in mine}

            def s(theta: float, fa: float = fa, phi: float = phi, known: Any = known) -> Any:
                if theta not in known:
                    kt = Lattice.scan_wavevector(fa, theta, phi)
                    known[theta] = scattering(solver.solve(fa, kt).z, z0)
                return known[theta]

            for theta in np.unique(result.theta).tolist():
                s(theta)
            for theta in predicted[phi]:
                # Two harmonics can give one angle twice, apart by rounding only. The noise
                # between two such points would look like a peak.
                if theta <= edge and min(abs(theta - other) for other in known) > 1e-7:
                    s(theta)
            nodes = sorted(known)
            todo = list(itertools.pairwise(nodes))
            while todo:
                lo, hi = todo.pop()
                middle = (lo + hi) / 2
                if hi - lo > _FINEST and np.abs(s(middle) - (s(lo) + s(hi)) / 2).max() > _BEND:
                    todo += [(lo, middle), (middle, hi)]
            nodes = sorted(known)
            level = [_worst_port(known[theta]) for theta in nodes]
            last = len(nodes) - 1
            for k, height in enumerate(level):
                lo, hi = max(k - 1, 0), min(k + 1, last)
                top = (k == 0 or level[lo] < height) and (k == last or height >= level[hi])
                peak = nodes[k]
                if top and lo < hi:  # however low: a narrow peak can rise far above its points
                    closer: Any = minimize_scalar(
                        lambda theta, s=s: -_worst_port(s(float(theta))),
                        bounds=(nodes[lo], nodes[hi]),
                        method="bounded",
                        options={"xatol": 1e-5},
                    )
                    if -closer.fun > height + 1e-9:
                        peak, height = float(closer.x), float(-closer.fun)
                if k == 0:
                    centre = min(centre, height) if top and peak == 0 else 0.0
                if top and peak > 0 and height > _BLIND:
                    spots.append(BlindSpot(fa, peak, phi, height))
                if height > worst:
                    worst, where = height, (fa, peak, phi)
        if centre > _BLIND:
            spots.append(BlindSpot(fa, 0.0, 0.0, centre))
    return Verification(result, tuple(spots), worst, where)


def optimize(
    build: Callable[..., UnitCell],
    bounds: Mapping[str, tuple[float, float]],
    frequencies: ArrayLike,
    scan: ScanVolume,
    z0: float | Sequence[float] = 50.0,
    max_cross_pol_db: float | None = None,
    min_feature: float = 0.0,
    blind_margin_deg: float | None = None,
    start: Mapping[str, float] | None = None,
    generations: int = 40,
    population: int = 8,
    polish: int = 200,
    mesh: Mesh = SEARCH_MESH,
    verify_mesh: Mesh | None = None,
    seed: int = 0,
    workers: int = 1,
) -> Optimum:
    """Search for the cell with the smallest worst-case active mismatch.

    Parameters
    ----------
    build
        Returns a cell from keyword arguments named like ``bounds``. Combinations for which
        it raises ``ValueError`` are skipped.
    bounds
        Lower and upper limit of each parameter.
    frequencies, scan
        Points at which mismatch is judged: the worst port, frequency and direction counts.
        Power coupled into the other port counts as mismatch.
    z0
        Feed impedance in ohms, or a range to search. A given ``start`` then needs ``"z0"``.
    max_cross_pol_db
        Penalize cross-polarization above this level: that of the port for one port, and
        :attr:`ScanResult.intrinsic_cross_pol_db` for two.
    min_feature
        Smallest strip, slot or clearance allowed, in metres.
    blind_margin_deg
        Penalize blind angles that the guided waves of the stack predict within this margin
        outside the scan volume. This holds for thin elements. Wide or coupled ones move blind
        spots by 10 degrees or more and add their own, which only :func:`verify` finds.
    start
        A design to include in the first generation.
    generations, population, polish
        Differential evolution runs ``generations`` with ``population`` designs per
        parameter. ``polish`` caps the evaluations of the Nelder-Mead search that follows.
    mesh, verify_mesh
        Meshes for the search and for the dense check with :func:`verify`.
    seed, workers
        Random seed, and number of processes that evaluate designs side by side. More than one
        needs ``build`` to be a function defined at the top level of a module, and a script to
        guard its entry point with ``if __name__ == "__main__"``.
    """
    f = check_frequencies(frequencies)
    free = {name: (float(lo), float(hi)) for name, (lo, hi) in bounds.items()}
    if np.ndim(z0) == 0:
        source: float | tuple[float, float] = check_impedance(float(np.asarray(z0)))
    else:
        ends = np.asarray(z0, dtype=np.float64).tolist()
        if len(ends) != 2 or not 0 < ends[0] < ends[1] < math.inf:
            raise ValueError(f"a z0 range needs two positive, increasing values, got {ends}")
        if "z0" in free:
            raise ValueError("z0 is searched already; leave it out of the bounds")
        source = free["z0"] = (ends[0], ends[1])
    if blind_margin_deg is not None and not blind_margin_deg > 0:
        raise ValueError(f"the blind margin must be positive, got {blind_margin_deg}")
    for name, (lo, hi) in free.items():
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"bounds of {name!r} must be finite and increasing")
    names = list(free)
    low, high = np.array(list(free.values())).T
    x0 = None
    if start is not None:
        if set(start) != set(names):
            raise ValueError(f"start must give exactly {names}")
        x0 = (np.array([start[n] for n in names]) - low) / (high - low)
        if np.any(x0 < 0) or np.any(x0 > 1):
            raise ValueError("start lies outside the bounds")

    score = _Score(
        build, tuple(names), low, high, source, f, scan, mesh, max_cross_pol_db, min_feature,
        blind_margin_deg,
    )  # fmt: skip
    unit = [(0.0, 1.0)] * len(names)
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        found: Any = differential_evolution(
            score,
            unit,
            x0=x0,
            maxiter=generations,
            popsize=population,
            rng=seed,
            polish=False,
            updating="deferred",
            workers=map if pool is None else pool.map,
        )
    finally:
        if pool is not None:
            pool.shutdown()
    best, value, count = found.x, float(found.fun), int(found.nfev)
    if value >= _REFUSED:
        raise ValueError("no parameter set within the bounds gave a valid cell")
    if polish > 0:
        local: Any = minimize(
            score, best, method="Nelder-Mead", bounds=unit, options={"maxfev": polish}
        )
        count += int(local.nfev)
        if local.fun < value:
            best, value = local.x, float(local.fun)
    values, impedance = score.unpack(best)
    cell = build(**values)
    between = np.sort(np.append(f, (f[1:] + f[:-1]) / 2))
    check = verify(cell, between, scan, impedance, verify_mesh)
    return Optimum(values, cell, impedance, value, count, check)
