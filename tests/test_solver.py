import numpy as np
import pytest

from helpers import (
    LAM,
    MM,
    THIN,
    F,
    blind_angle,
    dual_tcda,
    pozar_dipole,
    puma_perforated,
    syed_table1,
    syed_table3,
)
from radiantarray.constants import ETA0
from radiantarray.families import connected_slot
from radiantarray.geometry import Load, Port, Rect, Sheet, UnitCell
from radiantarray.lattice import Lattice
from radiantarray.results import sweep
from radiantarray.scan import ScanVolume
from radiantarray.solver import Mesh, Solver
from radiantarray.stack import Layer, Stack
from radiantarray.surfacewaves import blind_angles

E, D, H = 0.0, np.pi / 4, np.pi / 2


def current_sheet():
    """Strips joined end to end on a lattice far below a wavelength, in free space."""
    p = LAM / 60
    sheet = Sheet(0, [Rect.centred(0, 0, p, p / 2)], [Port("x", 0, 0, "x", p / 4)])
    return UnitCell(Lattice(p, p), Stack([Layer(p)], ground=False), [sheet])


def crossed_pair(ground=True):
    """A deliberately lopsided two-port, two-sheet cell on a skewed lattice."""
    return UnitCell(
        Lattice(0.45 * LAM, 0.4 * LAM, 0.1 * LAM),
        Stack([Layer(0.1 * LAM, 2.2), Layer(0.02 * LAM, 3.0), Layer(0.1 * LAM, 1.5)], ground),
        [
            Sheet(
                1,
                [Rect.centred(0, 0, 0.3 * LAM, 0.05 * LAM)],
                [Port("h", 0.02 * LAM, 0, "x", 0.02 * LAM)],
            ),
            Sheet(
                2,
                [Rect.centred(0.1 * LAM, 0.12 * LAM, 0.04 * LAM, 0.28 * LAM)],
                [Port("v", 0.1 * LAM, 0.1 * LAM, "y", 0.02 * LAM)],
            ),
        ],
    )


@pytest.mark.parametrize("theta", [0.0, 30.0, 60.0])
def test_current_sheet_scans_as_wheeler_predicts(theta):
    solver, t = Solver(current_sheet()), np.radians(theta)
    e = solver.solve(F, Lattice.scan_wavevector(F, t, E)).z[0, 0].real
    h = solver.solve(F, Lattice.scan_wavevector(F, t, H)).z[0, 0].real
    assert e == pytest.approx(ETA0 / 2 * np.cos(t), rel=0.01)
    assert h == pytest.approx(ETA0 / 2 / np.cos(t), rel=0.01)


def test_current_sheet_cross_polarization_in_the_diagonal_plane():
    t = np.radians(60)
    solution = Solver(current_sheet()).solve(F, Lattice.scan_wavevector(F, t, D))
    wave = next(w for w in solution.waves if w.upward)
    ex, ey = wave.field[:, 0]
    e_theta, e_phi = (ex + ey) / np.sqrt(2) / np.cos(t), (ey - ex) / np.sqrt(2)
    co = (e_theta - e_phi) / np.sqrt(2)
    cross = (e_theta + e_phi) / np.sqrt(2)
    expected = 20 * np.log10((1 - np.cos(t)) / (1 + np.cos(t)))
    assert 20 * np.log10(abs(cross / co)) == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize(
    ("cell", "resistance"),
    [(pozar_dipole(0.19, 0.39), 75.0), (pozar_dipole(0.26, 0.379), 11.0)],
    ids=["fig3", "fig5"],
)
def test_pozar_1984_broadside_resistance(cell, resistance):
    z = Solver(cell, THIN).solve(F, np.zeros(2)).z[0, 0]
    assert z.real == pytest.approx(resistance, rel=0.05)


@pytest.mark.parametrize(
    ("d", "length", "phi", "expected"),
    [(0.19, 0.39, E, 45.8), (0.26, 0.379, E, 37.2), (0.26, 0.379, H, 66.2)],
)
def test_pozar_1984_blind_angles(d, length, phi, expected):
    solver = Solver(pozar_dipole(d, length), THIN)
    angle, size = blind_angle(solver, F, phi, 30, 72)
    assert angle == pytest.approx(expected, abs=0.75)
    assert size > 0.999


def test_pozar_1984_triangular_lattice():
    # The printed 68.3 and 49.3 degrees are circle-diagram angles, tested as such in
    # test_surfacewaves.py. Metal loading moves the actual peak, as it does for PUMA.
    solver = Solver(pozar_dipole(0.19, 0.39, a=0.5774, skew=0.5774 / 2), THIN)
    assert blind_angle(solver, F, E, 55, 80)[0] == pytest.approx(68.3, abs=1.5)
    assert blind_angle(solver, F, D, 40, 60)[0] == pytest.approx(49.3, abs=1.5)


@pytest.mark.parametrize(
    ("radius", "hfss"), [(0.0, 39.3), (0.5e-3, 39.8), (1.5e-3, 43.7), (2.5e-3, 53.8)]
)
def test_puma_table4_against_hfss(radius, hfss):
    angle, size = blind_angle(Solver(puma_perforated(radius)), 21.5e9, E, 32, 62)
    assert angle == pytest.approx(hfss, abs=1.5)
    assert size > 0.95


@pytest.mark.parametrize("ground", [True, False])
def test_reciprocity_and_power_balance(ground):
    solver = Solver(crossed_pair(ground))
    kt = Lattice.scan_wavevector(F, np.radians(50), np.radians(25))
    forward, backward = solver.solve(F, kt), solver.solve(F, -kt)
    scale = np.abs(forward.z).max()
    np.testing.assert_allclose(forward.z, backward.z.T, atol=1e-9 * scale)
    radiated = sum(w.power for w in forward.waves)
    accepted = (forward.z + forward.z.conj().T) / 4
    np.testing.assert_allclose(radiated, accepted, atol=1e-6 * np.abs(accepted).max())


def test_power_balance_with_a_grating_lobe():
    cell = pozar_dipole(0.19, 0.39, a=0.7)
    solution = Solver(cell, THIN).solve(F, Lattice.scan_wavevector(F, np.radians(50), E))
    assert len(solution.waves) == 2
    total = sum(w.power[0, 0].real for w in solution.waves)
    assert total == pytest.approx(solution.z[0, 0].real / 2, rel=1e-9)


def test_loss_absorbs_power():
    lossy = UnitCell(
        Lattice(LAM / 2, LAM / 2),
        Stack([Layer(0.19 * LAM, 2.55, 0.02)]),
        pozar_dipole(0.19, 0.39).sheets,
    )
    solution = Solver(lossy, THIN).solve(F, np.zeros(2))
    total = sum(w.power[0, 0].real for w in solution.waves)
    assert 0.8 < total / (solution.z[0, 0].real / 2) < 0.99


BENCHMARKS = {
    "pozar 3": (pozar_dipole(0.19, 0.39), F, Mesh(36, 1, 1.5)),
    "pozar 5": (pozar_dipole(0.26, 0.379), F, Mesh(36, 1, 1.5)),
    "puma": (puma_perforated(0.0), 21.5e9, Mesh(36, 4, 1.0)),
    "puma, holes": (puma_perforated(2.5e-3), 21.5e9, Mesh(36, 4, 1.0)),
    "syed 1": (syed_table1(), F, Mesh()),
    "syed 3": (syed_table3(), 14e9, Mesh()),
}


@pytest.mark.parametrize("name", BENCHMARKS)
def test_published_cells_have_converged_when_the_gap_is_fixed(name):
    cell, frequency, mesh = BENCHMARKS[name]
    coarse, fine = Solver(cell, mesh), Solver(cell, mesh.refined())
    for theta, phi in ((0, E), (50, H)):
        kt = Lattice.scan_wavevector(frequency, np.radians(theta), phi)
        a, b = (solver.solve(frequency, kt).z[0, 0] for solver in (coarse, fine))
        assert abs(a / b - 1) < 0.03


def test_open_load_matches_an_open_port():
    base = pozar_dipole(0.19, 0.39)
    gap = 0.01 * LAM
    second = Port("tail", 0.1 * LAM, 0, "x", gap)
    two = UnitCell(
        base.lattice, base.stack, [Sheet(1, base.sheets[0].rects, [*base.ports, second])]
    )
    load = Load(0.1 * LAM, 0, "x", gap, resistance=30, inductance=1e-9)
    one = UnitCell(base.lattice, base.stack, [Sheet(1, base.sheets[0].rects, base.ports, [load])])
    z = Solver(two, THIN).solve(F, np.zeros(2)).z
    expected = z[0, 0] - z[0, 1] * z[1, 0] / (z[1, 1] + load.impedance(F))
    assert Solver(one, THIN).solve(F, np.zeros(2)).z[0, 0] == pytest.approx(expected, rel=1e-9)


def test_geometry_that_runs_into_its_neighbour_is_refused():
    with pytest.raises(ValueError, match="overlaps its neighbour"):
        pozar_dipole(0.19, 0.55)


def test_gap_off_the_conductor_is_refused():
    base = pozar_dipole(0.19, 0.39)
    stray = Sheet(1, base.sheets[0].rects, [Port("x", 0, 0.1 * LAM, "x", 0.02 * LAM)])
    with pytest.raises(ValueError, match="does not lie fully on"):
        Solver(UnitCell(base.lattice, base.stack, [stray]))


def test_gap_wider_than_the_arm_is_refused():
    base = pozar_dipole(0.19, 0.39)
    wide = Sheet(1, base.sheets[0].rects, [Port("x", 0, 0, "x", 0.45 * LAM)])
    with pytest.raises(ValueError, match="does not lie fully on"):
        Solver(UnitCell(base.lattice, base.stack, [wide]))


def test_connection_across_a_skewed_row_is_refused():
    p = 0.01
    column = Sheet(1, [Rect.centred(0, 0, 0.002, p)], [Port("y", 0, 0, "y", 0.001)])
    with pytest.raises(ValueError, match="touches its neighbour"):
        UnitCell(Lattice(p, p, 0.001), Stack([Layer(0.002)]), [column])


def test_slot_array_goes_blind_on_the_wave_below_its_plane():
    pitch, width = 0.6 * LAM, 0.02 * LAM
    cell = connected_slot(
        pitch, pitch, width, 0.05 * LAM, [Layer(0.1 * LAM, 2.2)], [Layer(0.02 * LAM)]
    )
    predicted = blind_angles(cell.guided_waves(F), cell.lattice, F, E, 0.0)
    assert [round(float(np.degrees(b.theta)), 1) for b in predicted] == [10.6]
    angle, size = blind_angle(Solver(cell), F, E, 4, 20)
    assert angle == pytest.approx(np.degrees(predicted[0].theta), abs=1.0)
    assert size > 0.95


def test_slot_radiates_the_field_of_a_magnetic_current():
    # A slot along y: E_theta goes as cos(phi) and E_phi as -cos(theta) sin(phi).
    pitch = 0.45 * LAM
    cell = connected_slot(pitch, pitch, 0.005 * LAM, 0.05 * LAM, [Layer(0.2 * LAM)])
    scan = sweep(cell, F, (np.radians([60, 35]), np.radians([45, 20])), 100, check_mesh=False)
    want = -1 / (np.cos(scan.theta) * np.tan(scan.phi))
    np.testing.assert_allclose(scan.g_theta[0, :, 0] / scan.g_phi[0, :, 0], want, rtol=1e-3)
    np.testing.assert_allclose(scan.absorbed, 0, atol=1e-9)


@pytest.mark.parametrize("cell", [syed_table3("dual"), dual_tcda()], ids=["slots", "dipoles"])
def test_both_ports_of_a_dual_cell_point_the_same_way(cell):
    # At broadside theta-hat is x and phi-hat is y.
    f = 10e9 if cell.sheets[0].kind == "slot" else 4e9
    scan = sweep(cell, f, ScanVolume(0), 100, Mesh(12, 2, 1.0), check_mesh=False)
    assert scan.g_theta[0, 0, 0] / scan.g_phi[0, 0, 1] == pytest.approx(1, abs=0.05)


@pytest.mark.parametrize("kind", ["metal", "slot"])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_feed_can_sit_at_either_edge_of_a_connected_element(kind, axis):
    p, gap = 0.45 * LAM, 0.05 * LAM
    size = (p, 0.05 * LAM) if axis == "x" else (0.05 * LAM, p)
    kt = Lattice.scan_wavevector(F, np.radians(40), np.radians(25))

    def z(feed, load):
        feed, load = ((feed, 0), (load, 0)) if axis == "x" else ((0, feed), (0, load))
        sheet = Sheet(
            1,
            [Rect.centred(0, 0, *size)],
            [Port("p", *feed, axis, gap)],
            [Load(*load, axis, gap, resistance=30, inductance=1e-9)],
            kind,
        )
        cell = UnitCell(Lattice(p, p), Stack([Layer(0.2 * LAM)]), [sheet])
        return Solver(cell, Mesh(16, 2, 1.0)).solve(F, kt).z[0, 0]

    edge = (p - gap) / 2
    assert z(-edge, 0) == pytest.approx(z(edge, 0), rel=1e-6)
    assert z(0, -edge) == pytest.approx(z(0, edge), rel=1e-6)
    # Moving the origin of the cell by half a period changes nothing but the mesh.
    assert z(-edge, 0) == pytest.approx(z(gap / 2, -edge + gap / 2), rel=0.03)


def test_a_short_across_a_slot_removes_the_port_next_to_it():
    cell = connected_slot(0.45 * LAM, 0.45 * LAM, 0.02 * LAM, 0.05 * LAM, [Layer(0.2 * LAM)])
    sheet = cell.sheets[0]
    shorted = Sheet(1, sheet.rects, sheet.ports, [Load(0, 0, "y", 0.05 * LAM)], "slot")
    z = Solver(UnitCell(cell.lattice, cell.stack, [shorted])).solve(F, np.zeros(2)).z
    assert abs(z[0, 0]) < 1e-3


def test_the_exact_angle_of_a_guided_wave_is_solved_like_its_neighbours():
    # There one harmonic has an infinite admittance, which must not drown the others.
    pitch, eps = 0.5395 * LAM, 3.5671
    cell = connected_slot(
        pitch, pitch, 0.1114 * LAM, 1.5e-3, [Layer(0.1828 * LAM, eps)], [Layer(0.1058 * LAM, eps)]
    )
    waves = cell.guided_waves(F)
    angles = [b.theta for b in blind_angles(waves, cell.lattice, F, 0.0, 0.0)]
    assert len(angles) >= 3
    for theta in angles:
        near = theta + np.array([-1e-5, 0, 1e-5])
        s = sweep(cell, F, (near, 0 * near), 80, Mesh(16, 4, 1.0), check_mesh=False).s[0, :, 0, 0]
        assert abs(s).max() <= 1 + 1e-6
        np.testing.assert_allclose(s[1], (s[0] + s[2]) / 2, atol=1e-3)


def test_refining_the_mesh_also_refines_a_wide_gap():
    # The feed gap of the slot design covers almost half of the cell.
    cell = connected_slot(8 * MM, 8 * MM, 1.5 * MM, 4 * MM, [Layer(5 * MM)])
    inside = []
    for mesh in (Mesh(), Mesh().refined()):
        lines = Solver(cell, mesh)._grids[0].y_lines
        inside.append(np.sum(abs(lines) < 2 * MM - 1e-9))
    assert inside[0] >= 11
    assert inside[1] > inside[0]


def test_the_default_mesh_is_close_to_a_fine_one_for_a_wide_gap():
    pitch = 8.65 * MM
    cell = connected_slot(pitch, pitch, 1.5 * MM, 4 * MM, [Layer(4 * MM)], [Layer(2 * MM, 2)])
    usual = sweep(cell, 14e9, ScanVolume(50, 1), 80)
    fine = sweep(cell, 14e9, ScanVolume(50, 1), 80, Mesh(48, 6, 1.2), check_mesh=False)
    error = abs(usual.s - fine.s).max()
    assert error < 0.01
    # The reported value is the change over one refinement, not the error itself.
    assert usual.mesh_error < error < 2 * usual.mesh_error


def test_an_infinite_or_undefined_load_is_refused():
    Load(0, 0, "x", MM, resistance=50.0)
    for bad in ({"resistance": np.nan}, {"inductance": np.inf}, {"capacitance": np.nan}):
        with pytest.raises(ValueError, match="R >= 0"):
            Load(0, 0, "x", MM, **bad)


@pytest.mark.parametrize("skew", [-1.5, 1.01, 4.5])
def test_steep_skews_name_the_equivalent_lattice(skew):
    with pytest.raises(ValueError, match="same lattice"):
        Lattice(15 * MM, 10 * MM, skew * 15 * MM)


def test_skews_a_period_apart_are_the_same_lattice():
    a, b = Lattice(15 * MM, 10 * MM, 5 * MM), Lattice(15 * MM, 10 * MM, -10 * MM)
    assert a.grating_lobe_onset(1.0) == pytest.approx(b.grating_lobe_onset(1.0))
