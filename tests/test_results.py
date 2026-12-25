import dataclasses
import warnings

import numpy as np
import pytest

from helpers import LAM, MM, THIN, F, dual_tcda, pozar_dipole, puma_perforated, syed_table3
from radiantarray.adl import ArtificialDielectric
from radiantarray.families import connected_slot, printed_dipole, tcda
from radiantarray.geometry import Port, Rect, Sheet, UnitCell
from radiantarray.lattice import Lattice
from radiantarray.pattern import element_pattern
from radiantarray.results import ScanResult, scattering, sweep
from radiantarray.scan import ScanVolume
from radiantarray.solver import Mesh, Solver
from radiantarray.stack import Layer, Stack


@pytest.fixture(scope="module")
def dual():
    return sweep(dual_tcda(), [3e9, 5e9], ScanVolume(60, 2), z0=150, check_mesh=False)


def test_power_is_accounted_for(dual):
    np.testing.assert_allclose(dual.absorbed, 0, atol=1e-9)
    assert np.all(dual.efficiency > 0)
    assert np.all(dual.grating == 0)
    assert np.all(dual.backward == 0)


def test_impedance_and_scattering_are_consistent(dual):
    z = dual.z
    for index in np.ndindex(z.shape[:2]):
        np.testing.assert_allclose(scattering(z[index], dual.z0), dual.s[index], atol=1e-12)


def test_dual_polarized_quantities(dual):
    assert dual.port_names == ("x", "y")
    np.testing.assert_allclose(dual.polarization, [0, np.pi / 2])
    broadside = dual.theta == 0
    assert np.all(dual.isolation_db[:, broadside] < -60)
    assert np.all(dual.cross_pol_db[:, broadside] < -60)
    diagonal = (dual.phi == np.radians(45)) & (dual.theta == np.radians(60))
    assert np.all(dual.cross_pol_db[:, diagonal] > -30)
    assert np.all(dual.intrinsic_cross_pol_db[:, broadside] < -20)
    assert np.all(dual.rejected >= np.abs(dual.active_reflection) ** 2)


def test_perfectly_matched_current_sheet_has_cosine_gain():
    p = LAM / 60
    sheet = Sheet(0, [Rect.centred(0, 0, p, p / 2)], [Port("x", 0, 0, "x", p / 4)])
    cell = UnitCell(Lattice(p, p), Stack([Layer(p)], ground=False), [sheet])
    t = np.radians([0, 60])
    result = sweep(cell, F, (t, [0, np.pi / 4]), z0=188.4, check_mesh=False)
    # Half goes each way. The diagonal plane adds a mismatch.
    np.testing.assert_allclose(result.efficiency[0, 0, 0], 0.5, rtol=0.01)
    np.testing.assert_allclose(result.backward[0, 0, 0], 0.5, rtol=0.01)
    assert result.cross_pol_db[0, 1, 0] == pytest.approx(-9.54, abs=0.1)


def test_blindness_shows_as_lost_gain():
    cell = pozar_dipole(0.19, 0.39)
    result = sweep(cell, F, (np.radians([0, 45.4]), [0, 0]), z0=75, mesh=THIN, check_mesh=False)
    assert result.efficiency[0, 0, 0] > 0.95
    assert result.efficiency[0, 1, 0] < 0.05
    assert result.active_vswr[0, 1, 0] > 20


def test_grating_lobe_onset_is_finite_and_reported():
    cell = pozar_dipole(0.19, 0.39, a=0.5)
    t = np.radians(30)
    onset = cell.lattice.grating_lobe_onset(t)
    around = [onset * (1 - 1e-6), onset, onset * (1 + 1e-3)]
    result = sweep(cell, around, ([t], [0]), z0=75, mesh=THIN, check_mesh=False)
    assert np.all(np.isfinite(result.s))
    assert result.grating[0, 0, 0] == 0
    assert result.grating[2, 0, 0] > 0


def test_broadside_does_not_depend_on_azimuth():
    phi = np.radians([0, 30, 90, 200])
    result = sweep(dual_tcda(), 4e9, (np.zeros(4), phi), z0=150, check_mesh=False)
    assert np.ptp(result.active_reflection[0], axis=0).max() < 1e-12
    np.testing.assert_allclose(result.realized_gain[0], result.realized_gain[0, :1].repeat(4, 0))


@pytest.mark.parametrize(
    ("frequencies", "message"),
    [([2, 4, 6], "GHz"), ([4e9, 2e9], "increasing"), ([], "non-empty"), ([np.nan], "finite")],
)
def test_bad_frequencies_are_refused(frequencies, message):
    with pytest.raises(ValueError, match=message):
        sweep(dual_tcda(), frequencies)


def test_lengths_in_millimetres_are_refused():
    cell = connected_slot(10, 10, 1.5, 3, [Layer(5)])
    with pytest.raises(ValueError, match="lengths are in metres"):
        sweep(cell, 10e9)


def test_coarse_patches_are_warned_about():
    slab = ArtificialDielectric(8 * MM, 1 * MM, 2 * MM, 2, lead=3 * MM)
    cell = connected_slot(10 * MM, 10 * MM, 1.5 * MM, 3 * MM, [Layer(5 * MM)], [slab])
    with pytest.warns(UserWarning, match="about a quarter"):
        sweep(cell, 10e9, ScanVolume(0), check_mesh=False)


def test_endfire_and_degrees_are_refused():
    with pytest.raises(ValueError, match="endfire"):
        ScanVolume(90)
    with pytest.raises(ValueError, match="radians"):
        sweep(dual_tcda(), 4e9, ([60.0], [0.0]))


def test_scan_volume_covers_the_principal_and_diagonal_planes():
    theta, phi = ScanVolume(60, 3, [135]).points()
    assert theta[0] == 0
    assert set(np.degrees(phi[1:]).round()) == {0, 45, 90, 135}
    assert np.degrees(theta.max()) == pytest.approx(60)
    assert ScanVolume(60, 3).dense(1.0).theta_steps == 60


def test_save_and_load_round_trip(dual, tmp_path):
    path = dual.save(tmp_path / "design")
    back = ScanResult.load(path)
    assert path.suffix == ".npz"
    np.testing.assert_array_equal(back.s, dual.s)
    np.testing.assert_array_equal(back.g_phi, dual.g_phi)
    assert (back.lattice, back.mesh, back.port_names) == (dual.lattice, dual.mesh, ("x", "y"))
    assert np.isnan(back.mesh_error)
    assert back.harmonics == dual.harmonics > 1000
    np.testing.assert_allclose(back.port_positions, [[0, 0], [11 * MM, 11 * MM]])


def test_numpy_numbers_are_accepted_as_impedance(tmp_path):
    cell = dual_tcda()
    scan = sweep(cell, 4e9, ScanVolume(0), np.int64(50), Mesh(8, 2, 1.0), check_mesh=False)
    assert ScanResult.load(scan.save(tmp_path / "scan")).z0 == 50


def test_mesh_error_covers_every_scan_plane():
    cell, mesh = puma_perforated(0.0), Mesh(12, 2, 1.0)
    errors = [
        sweep(cell, 21.5e9, (np.radians([0, 50]), np.radians([0, p])), 50, mesh, True, 1).mesh_error
        for p in (0, 45, 90)
    ]
    whole = sweep(cell, 21.5e9, ScanVolume(50, 1), 50, mesh, True, 1).mesh_error
    assert whole == pytest.approx(max(errors))
    assert max(errors) > errors[0]


def test_mesh_error_is_reported_and_warned_about():
    cell = pozar_dipole(0.19, 0.39)
    with pytest.warns(UserWarning, match="refining the mesh"):
        coarse = sweep(cell, F, ScanVolume(30, 1), z0=75, mesh=Mesh(4, 1, 0.5))
    assert coarse.mesh_error > 0.03
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fine = sweep(cell, F, ScanVolume(30, 1), z0=75)
    assert fine.mesh_error < 0.03


@pytest.mark.parametrize(
    ("cell", "mesh"),
    [
        (dual_tcda(), Mesh(32, 8)),
        (dual_tcda(0.1e-12), Mesh(32)),
        (syed_table3("dual"), Mesh()),
        (syed_table3("single"), Mesh()),
    ],
)
def test_wideband_cells_converge(cell, mesh):
    result = sweep(cell, [4e9], ScanVolume(60, 1), z0=100, mesh=mesh)
    assert result.mesh_error < 0.03


def test_tip_capacitance_strengthens_the_coupling_between_neighbours():
    def reactance(capacitance):
        r = sweep(dual_tcda(capacitance), 2e9, ScanVolume(0), z0=150, check_mesh=False)
        return r.z[0, 0, 0, 0].imag

    assert reactance(0.05e-12) < reactance(0.2e-12) < reactance(0.8e-12)


def test_dual_printed_dipoles_and_bad_arguments():
    substrate = [Layer(0.19 * LAM, 2.55)]
    p = 0.5 * LAM
    cell = printed_dipole(p, p, 0.39 * LAM, 0.01 * LAM, 0.02 * LAM, substrate, pol="dual")
    assert [q.name for q in cell.ports] == ["x", "y"]
    with pytest.raises(ValueError, match="'single' or 'dual'"):
        printed_dipole(p, p, 0.39 * LAM, 0.01 * LAM, 0.02 * LAM, substrate, pol="both")
    with pytest.raises(ValueError, match="spacer"):
        tcda(22 * MM, 22 * MM, 4 * MM, MM, MM, [Layer(10 * MM)], pol="dual")


def test_an_empty_scan_is_refused():
    with pytest.raises(ValueError, match="at least one"):
        sweep(pozar_dipole(0.19, 0.39), F, ([], []), mesh=THIN)


@pytest.mark.parametrize("cell", [pozar_dipole(0.19, 0.39), dual_tcda()])
def test_cross_polarization_of_no_field_is_undefined_without_a_warning(cell):
    result = sweep(cell, 5e9, ScanVolume(30, 1), mesh=Mesh(8, 1, 1.0), check_mesh=False)
    g = result.g_theta.copy()
    g[0, 1] = 0
    h = result.g_phi.copy()
    h[0, 1] = 0
    dark = dataclasses.replace(result, g_theta=g, g_phi=h)
    assert np.isnan(dark.cross_pol_db[0, 1]).all()
    assert not np.isnan(dark.cross_pol_db[0, 2:]).any()
    if len(result.port_names) == 2:
        assert np.isnan(dark.intrinsic_cross_pol_db[0, 1])


def test_dense_scans_need_a_positive_step():
    for step in (0, -1, np.nan):
        with pytest.raises(ValueError, match="step"):
            ScanVolume(60).dense(step)


def test_a_joined_tip_gap_leaves_the_feed_on_the_strip():
    layers = [Layer(5 * MM)]
    ok = tcda(15 * MM, 15 * MM, 2 * MM, 1 * MM, 6.9 * MM, layers, tip_capacitance=1e-13)
    Solver(ok)
    with pytest.raises(ValueError, match="tip gap"):
        tcda(15 * MM, 15 * MM, 2 * MM, 1.5 * MM, 7 * MM, layers, tip_capacitance=1e-13)


def test_the_tip_gap_of_one_polarization_is_not_limited_by_the_other_period():
    tcda(15 * MM, 5 * MM, 2 * MM, 1.5 * MM, 4 * MM, [Layer(5 * MM)])
    with pytest.raises(ValueError, match="tip gap"):
        tcda(
            15 * MM, 5 * MM, 2 * MM, 1.5 * MM, 4 * MM, [Layer(5 * MM)],
            pol="dual", spacer=Layer(MM),
        )  # fmt: skip


@pytest.mark.parametrize("scan", [([np.nan], [0.0]), ([0.1], [np.nan]), ([0.1], [np.inf])])
def test_directions_that_are_not_numbers_are_refused(scan):
    with pytest.raises(ValueError, match="scan"):
        sweep(pozar_dipole(0.19, 0.39), F, scan, check_mesh=False)


def test_a_scan_plane_that_is_not_a_number_is_refused():
    with pytest.raises(ValueError, match="plane"):
        ScanVolume(40, 1, (np.nan,))


def test_a_pattern_angle_that_is_not_a_number_is_refused():
    with pytest.raises(ValueError, match="theta_deg"):
        element_pattern(pozar_dipole(0.19, 0.39), F, [0.0, np.nan])
