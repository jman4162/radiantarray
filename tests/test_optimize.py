import dataclasses

import numpy as np
import pytest

from helpers import LAM, MM, THIN, F, dual_tcda, pozar_dipole, syed_table3
from radiantarray.families import connected_slot, printed_dipole, tcda
from radiantarray.geometry import smallest_feature
from radiantarray.optimize import _Score, optimize, verify
from radiantarray.results import sweep
from radiantarray.scan import ScanVolume
from radiantarray.solver import Mesh
from radiantarray.stack import Layer
from radiantarray.surfacewaves import blind_angles

COARSE = Mesh(12, 1, 1.0)


def dipole(length, height, eps=1.0):
    pitch = 0.45 * LAM
    return printed_dipole(pitch, pitch, length, 0.03 * LAM, 0.02 * LAM, [Layer(height, eps)])


LIMITS = {"length": (0.3 * LAM, 0.6 * LAM), "height": (0.05 * LAM, 0.35 * LAM)}


def search(**changes):
    options = {
        "z0": 100.0, "generations": 6, "population": 5, "polish": 30, "mesh": COARSE,
        "verify_mesh": COARSE,
    }  # fmt: skip
    return optimize(dipole, LIMITS, [F], ScanVolume(40, 1), **(options | changes))


@pytest.mark.filterwarnings("ignore:refining the mesh")
def test_search_beats_a_grid_and_respects_the_bounds():
    best = search()
    grid = [
        sweep(dipole(a, h), F, ScanVolume(40, 1), 100.0, COARSE, check_mesh=False).mismatch.max()
        for a in np.linspace(0.31, 0.44, 5) * LAM
        for h in np.linspace(0.06, 0.34, 5) * LAM
    ]
    assert best.score <= min(grid)
    for name, (lo, hi) in LIMITS.items():
        assert lo <= best.parameters[name] <= hi
    assert best.verification.worst >= best.score - 1e-9


@pytest.mark.filterwarnings("ignore:refining the mesh")
def test_search_is_repeatable_and_process_count_does_not_matter():
    one, two = search(polish=0), search(polish=0, workers=2)
    assert one.parameters == two.parameters
    assert one.evaluations == two.evaluations


@pytest.mark.filterwarnings("ignore:refining the mesh")
def test_impedance_can_be_searched_and_start_is_used():
    start = {"length": 0.42 * LAM, "height": 0.25 * LAM, "z0": 120.0}
    best = search(z0=[50, 200], start=start, generations=1, polish=0)
    first = sweep(
        dipole(0.42 * LAM, 0.25 * LAM), F, ScanVolume(40, 1), 120.0, COARSE, check_mesh=False
    )
    assert best.score <= first.mismatch.max()
    assert 50 <= best.z0 <= 200
    assert "z0" not in best.parameters


def test_verification_finds_a_blind_angle_that_the_grid_steps_over():
    cell = pozar_dipole(0.19, 0.39)
    scan = ScanVolume(60, 2)
    coarse = sweep(cell, F, scan, z0=75, mesh=THIN, check_mesh=False)
    checked = verify(cell, [F], scan, z0=75, mesh=THIN, step_deg=30)
    assert coarse.mismatch.max() < 0.9
    assert checked.worst > 0.97
    assert np.degrees(checked.worst_at[1]) == pytest.approx(45.8, abs=1.5)
    assert checked.worst_at[2] == 0
    (spot,) = checked.blind_spots
    assert (spot.frequency, spot.theta, spot.phi) == checked.worst_at
    assert checked.worst_vswr > 50


@pytest.mark.filterwarnings("ignore:refining the mesh")
def test_verification_follows_a_blind_angle_that_the_metal_has_moved():
    # The stack alone predicts 51.8 degrees at 10 GHz; the solver has it at 48.1.
    slab = 3.11
    cell = tcda(
        12.62 * MM, 12.62 * MM, 3.61 * MM, 1.5 * MM, 0.9 * MM,
        [Layer(4.74 * MM, slab)], [Layer(3.86 * MM, slab)],
    )  # fmt: skip
    for limit in (55, 49):  # the second leaves the predicted angle outside the volume
        checked = verify(cell, [10e9], ScanVolume(limit, 2), z0=76, mesh=Mesh(16, 4, 1.0))
        assert checked.worst > 0.999
        assert np.degrees(checked.worst_at[1]) == pytest.approx(48.1, abs=0.5)
        assert len([spot for spot in checked.blind_spots if spot.phi == 0]) == 1


def test_verification_finds_blindness_that_the_layers_alone_do_not_predict():
    # The slots guide a wave of their own. A 0.2 degree scan has the H-plane peak at 53.6.
    pitch, eps = 0.48996 * LAM, 2.3243
    cell = connected_slot(
        pitch,
        pitch,
        0.16337 * LAM,
        1.5e-3,
        [Layer(0.16826 * LAM, eps)],
        [Layer(0.05942 * LAM, eps)],
    )
    assert not blind_angles(cell.guided_waves(F), cell.lattice, F, np.pi / 2, 0.0)
    zb = sweep(cell, F, ScanVolume(0), mesh=Mesh(16, 4, 1.0), check_mesh=False).z[0, 0, 0, 0]
    checked = verify(cell, [F], ScanVolume(60, 2), z0=round(abs(zb)), mesh=Mesh(16, 4, 1.0))
    (spot,) = (s for s in checked.blind_spots if s.phi == pytest.approx(np.pi / 2))
    assert spot.mismatch > 0.999
    assert np.degrees(spot.theta) == pytest.approx(53.6, abs=0.2)


def test_verification_looks_along_the_lattice_of_a_triangular_array():
    # Pozar and Schaubert Fig. 6: the nearest blind direction lies in none of the scan planes.
    cell = pozar_dipole(0.19, 0.39, a=0.5774, skew=0.5774 / 2)
    checked = verify(cell, [F], ScanVolume(46, 2), z0=66, mesh=THIN)
    assert checked.worst > 0.999
    assert np.degrees(checked.worst_at[2]) % 60 == pytest.approx(30, abs=0.01)


def test_verification_sees_the_higher_wave_in_a_thick_backing():
    pitch = 0.5 * LAM
    cell = connected_slot(pitch, pitch, 0.03 * LAM, 0.05 * LAM, [Layer(0.6 * LAM)])
    checked = verify(cell, [F], ScanVolume(50, 1), z0=100, mesh=COARSE, step_deg=25)
    # Half a wave across the backing: the harmonic with index sqrt(1 - 1 / 1.2**2) = 0.553.
    assert checked.worst > 0.999
    assert np.sin(checked.worst_at[1]) == pytest.approx(0.553, abs=0.01)


def test_verification_stays_inside_the_scan_volume():
    checked = verify(pozar_dipole(0.19, 0.39), [F], ScanVolume(45, 2), z0=75, mesh=THIN)
    assert checked.worst_at[1] <= np.radians(45) + 1e-12
    assert all(spot.theta <= np.radians(45) + 1e-12 for spot in checked.blind_spots)


def slab_dipole(height, length):
    return pozar_dipole(height, length)


@pytest.mark.filterwarnings("ignore:refining the mesh")
def test_margin_keeps_predicted_blind_angles_away_from_the_volume():
    def nearest(best):
        waves = best.cell.guided_waves(F)
        found = blind_angles(waves, best.cell.lattice, F, 0.0, 0.0)
        return min((np.degrees(b.theta) for b in found), default=90)

    limits = {"height": (0.08, 0.3), "length": (0.3, 0.45)}
    options = {"z0": 75.0, "generations": 3, "population": 5, "polish": 0, "mesh": COARSE}
    options["verify_mesh"] = COARSE
    free, held = (
        optimize(slab_dipole, limits, [F], ScanVolume(20, 1), blind_margin_deg=margin, **options)
        for margin in (None, 40)
    )
    assert nearest(held) > nearest(free) + 3


def test_smallest_feature():
    assert smallest_feature(dual_tcda()) == pytest.approx(0.8 * MM)
    assert smallest_feature(dual_tcda(0.1e-12)) == pytest.approx(0.8 * MM)  # under the capacitor
    assert smallest_feature(syed_table3()) == pytest.approx(0.19 * MM)


def test_bad_requests_are_refused():
    with pytest.raises(ValueError, match="increasing"):
        optimize(dipole, {"length": (0.2, 0.1), "height": (0.1, 0.2)}, [F], ScanVolume(0))
    with pytest.raises(ValueError, match="exactly"):
        search(start={"length": 0.4 * LAM})
    with pytest.raises(ValueError, match="valid cell"):
        search(min_feature=1.0, generations=1)
    with pytest.raises(ValueError, match="margin must be positive"):
        search(blind_margin_deg=0)


def test_a_blind_spot_at_the_scan_limit_is_listed():
    checked = verify(pozar_dipole(0.19, 0.39), [F], ScanVolume(45.3, 2), z0=75, mesh=THIN)
    assert checked.worst > 0.99
    (spot,) = checked.blind_spots
    assert np.degrees(spot.theta) == pytest.approx(45.3, abs=0.1)
    assert spot.mismatch == pytest.approx(checked.worst)


def test_a_peak_at_broadside_is_listed_once():
    # Far from matched everywhere, and worst at broadside in all three planes.
    cell = pozar_dipole(0.05, 0.3)
    checked = verify(cell, [F], ScanVolume(10, 1), z0=50, mesh=COARSE)
    s = checked.scan.mismatch[0, :, 0]
    centre = [spot for spot in checked.blind_spots if spot.theta == 0]
    assert len(centre) == (1 if s[0] >= s.max() else 0)
    alone = verify(cell, [F], ScanVolume(0), z0=50, mesh=COARSE)
    assert [spot.theta for spot in alone.blind_spots] == [0.0]


@pytest.mark.parametrize("phi", [180, 360, -180])
def test_requested_azimuths_are_searched_as_given(phi):
    cell = pozar_dipole(0.19, 0.39)
    checked = verify(cell, [F], ScanVolume(50, 2, (phi,)), z0=75, mesh=THIN)
    found = {round(np.degrees(spot.phi)): spot for spot in checked.blind_spots}
    assert {0, phi} <= set(found)
    assert found[phi].theta == pytest.approx(found[0].theta, abs=1e-3)
    assert found[phi].mismatch > 0.99


@pytest.mark.parametrize("z0", [-50, 0, np.nan, (-10, 50), (50, 50), (50, 20), (10, 20, 30)])
def test_bad_impedances_are_refused_before_searching(z0):
    def never(**_):
        raise AssertionError("the search started")

    with pytest.raises(ValueError, match="z0"):
        optimize(never, {"length": (0.1, 0.2)}, [F], ScanVolume(0), z0=z0)


def test_an_impedance_cannot_be_searched_twice():
    with pytest.raises(ValueError, match="z0"):
        optimize(dipole, {"z0": (10, 20)}, [F], ScanVolume(0), z0=(50, 100))


def test_a_direction_without_radiation_does_not_hide_poor_cross_polarization(monkeypatch):
    cell = pozar_dipole(0.19, 0.39)
    result = sweep(cell, F, ScanVolume(40, 1), 75, COARSE, check_mesh=False)
    theta, phi = result.g_theta.copy(), result.g_phi.copy()
    theta[0, 1] = phi[0, 1] = 0
    dark = dataclasses.replace(result, g_theta=theta, g_phi=phi)
    monkeypatch.setitem(_Score.__call__.__globals__, "sweep", lambda *_, **__: dark)
    one = np.ones(0)
    score = _Score(
        lambda: cell, (), one, one, 75.0, np.array([F]), ScanVolume(40, 1), COARSE, -60.0, 0.0, None
    )
    excess = np.nanmax(dark.cross_pol_db) + 60
    assert excess > 0
    assert score(one) == pytest.approx(dark.mismatch.max() + excess / 10)


def test_a_peak_just_off_broadside_does_not_report_a_blind_spot_at_broadside():
    slab = [Layer(0.25 * LAM)]
    calm = printed_dipole(0.999 * LAM, 0.999 * LAM, 0.45 * LAM, 0.03 * LAM, 0.02 * LAM, slab)
    checked = verify(calm, [F], ScanVolume(10, 2), 100)
    assert checked.worst < 0.6
    assert checked.blind_spots == ()
    edge = printed_dipole(LAM, LAM, 0.45 * LAM, 0.03 * LAM, 0.02 * LAM, slab)
    checked = verify(edge, [F], ScanVolume(10, 2), 3000)
    (spot,) = checked.blind_spots
    assert 0 < np.degrees(spot.theta) < 1


def test_a_blind_spot_narrower_than_the_finest_step_is_followed_to_its_top():
    cell = tcda(
        22.8 * MM, 24 * MM, 4.8 * MM, 2.4 * MM, 1.2 * MM, [Layer(2.1 * MM)],
        [Layer(2.6 * MM, 2.0)],
    )  # fmt: skip
    checked = verify(cell, [F], ScanVolume(18, 2), 400)
    assert checked.worst > 0.98
    assert any(abs(np.degrees(spot.theta) - 16.52) < 0.01 for spot in checked.blind_spots)


@pytest.mark.filterwarnings("ignore:refining the mesh")
def test_a_slope_is_not_listed_as_a_peak():
    # Two harmonics predict the same angle here, equal but for rounding.
    slab = [Layer(4 * MM, 4)]
    cell = printed_dipole(20 * MM, 14 * MM, 11 * MM, 1 * MM, 1 * MM, slab, skew=10 * MM)
    checked = verify(cell, [F], ScanVolume(60, 2), 2000, Mesh(16, 2, 1.0))
    found = [np.degrees(spot.theta) for spot in checked.blind_spots if spot.phi == 0]
    assert len(found) == 2
    assert not any(38 < theta < 39 for theta in found)
