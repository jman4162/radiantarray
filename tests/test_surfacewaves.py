import numpy as np
import pytest

from radiantarray.adl import ArtificialDielectric, build_stack
from radiantarray.constants import C0, wavenumber
from radiantarray.families import connected_slot
from radiantarray.geometry import Rect, Sheet, UnitCell
from radiantarray.lattice import Lattice
from radiantarray.stack import Layer, PatchSheet, Stack
from radiantarray.surfacewaves import blind_angles, surface_wave_modes

F = 10e9
LAM = C0 / F
MM = 1e-3


def degrees(angles):
    return [round(float(np.degrees(a.theta)), 1) for a in angles]


def test_pozar_1984_fig3_surface_wave_and_blind_angle():
    stack = Stack([Layer(0.19 * LAM, 2.55)])
    (mode,) = surface_wave_modes(stack, F)
    assert mode.kind == "TM"
    assert mode.beta == pytest.approx(1.283, abs=0.001)
    lattice = Lattice(LAM / 2, LAM / 2)
    assert degrees(blind_angles(surface_wave_modes(stack, F), lattice, F, 0, 0)) == [
        pytest.approx(45.8, abs=0.2)
    ]
    # The TM wave cannot be excited in the H-plane.
    assert blind_angles(surface_wave_modes(stack, F), lattice, F, np.pi / 2, 0) == []


def test_pozar_1984_fig5_two_waves():
    stack, lattice = Stack([Layer(0.26 * LAM, 2.55)]), Lattice(LAM / 2, LAM / 2)
    assert degrees(blind_angles(surface_wave_modes(stack, F), lattice, F, 0, 0)) == [
        pytest.approx(37.2, abs=0.2)
    ]
    assert degrees(blind_angles(surface_wave_modes(stack, F), lattice, F, np.pi / 2, 0)) == [
        pytest.approx(66.2, abs=0.2)
    ]


def test_pozar_1984_fig4_wider_spacing():
    stack, lattice = Stack([Layer(0.19 * LAM, 2.55)]), Lattice(0.5155 * LAM, LAM / 2)
    # The text prints 41.8 degrees; its own beta of 1.283 in its own equation 13 gives 41.1.
    expected = np.degrees(np.arcsin(1 / 0.5155 - 1.283))
    assert degrees(blind_angles(surface_wave_modes(stack, F), lattice, F, 0, 0)) == [
        pytest.approx(expected, abs=0.2)
    ]


def test_pozar_1984_fig6_triangular_lattice():
    stack = Stack([Layer(0.19 * LAM, 2.55)])
    lattice = Lattice(0.5774 * LAM, LAM / 2, 0.5774 / 2 * LAM)
    e_plane = degrees(blind_angles(surface_wave_modes(stack, F), lattice, F, 0, 0))
    d_plane = degrees(blind_angles(surface_wave_modes(stack, F), lattice, F, np.pi / 4, 0))
    assert all(angle == pytest.approx(68.3, abs=0.2) for angle in e_plane)
    assert e_plane
    assert d_plane[0] == pytest.approx(49.3, abs=0.2)


@pytest.mark.parametrize(
    ("radius", "theta"), [(0.0, 39.7), (0.5e-3, 40.4), (1.5e-3, 44.5), (2.5e-3, 54.8)]
)
def test_puma_table4_theory_column(radius, theta):
    d = 6.8e-3
    eps = 2.2 - np.pi * radius**2 / d**2 * 1.2
    stack = Stack([Layer(6.35e-3, eps)])
    waves, lattice = surface_wave_modes(stack, C0 / 13.9e-3), Lattice(d, d)
    # At the exact 21.5 GHz every angle is 0.4 to 0.6 degrees higher, a constant 0.006 in
    # wavelength / spacing: what rounding the 13.94 mm wavelength to 13.9 mm produces.
    assert degrees(blind_angles(waves, lattice, C0 / 13.9e-3, 0, 0)) == [
        pytest.approx(theta, abs=0.3)
    ]


def test_air_has_no_surface_waves():
    assert surface_wave_modes(Stack([Layer(5e-3)]), F) == []


def test_ungrounded_slab_always_guides_both_polarizations():
    modes = surface_wave_modes(Stack([Layer(1e-3, 3.0)], ground=False), F)
    assert {m.kind for m in modes} == {"TM", "TE"}


def test_guided_waves_under_artificial_dielectrics_satisfy_resonance():
    slab = ArtificialDielectric(1.862e-3, 0.2e-3, 0.333e-3, 6, lead=0.5e-3)
    stack, _ = build_stack([Layer(1.8e-3, 1.4), slab], [])
    modes = surface_wave_modes(stack, F)
    assert [m.kind for m in modes] == ["TM"]
    top = len(stack.layers)
    for mode in modes:
        k0 = wavenumber(F)
        kr2 = np.array([(mode.beta * k0) ** 2])
        up, down = (stack.look(k0, kr2, top, u, mode.kind).admittance for u in (True, False))
        sheet = stack.sheets[top].admittance(k0, kr2, mode.kind)
        assert abs(up + down + sheet)[0] < 1e-6 * abs(sheet)[0]


def test_artificial_dielectric_in_air_guides_no_tm_wave():
    # Section III-B of Syed et al. 2016: patches do not raise the permittivity seen by a
    # vertical field, so these slabs scan further than a solid one of equal permittivity.
    slab = ArtificialDielectric(1.862e-3, 0.2e-3, 0.333e-3, 10, lead=0.333e-3)
    artificial, _ = build_stack([slab], [])
    solid = Stack([Layer(artificial.height, slab.effective_permittivity)])
    for f in (5e9, 14e9):
        assert "TM" not in [m.kind for m in surface_wave_modes(artificial, f)]
        assert "TM" in [m.kind for m in surface_wave_modes(solid, f)]


def test_parallel_plate_wave_below_a_slot_plane():
    filled = Stack([Layer(2e-3, 2.2), Layer(MM, 3.0)])
    wave = surface_wave_modes(filled, F, lid=1)
    assert [w.kind for w in wave] == ["TM"]
    assert wave[0].beta == pytest.approx(np.sqrt(2.2), rel=1e-6)
    # Two thin fillings act as capacitors in series.
    thin = Stack([Layer(0.2e-3, 2.2), Layer(0.2e-3, 1.0), Layer(MM)])
    mixed = surface_wave_modes(thin, F, lid=2)[0].beta
    assert mixed == pytest.approx(np.sqrt(2 / (1 / 2.2 + 1)), rel=1e-3)


def test_slot_cells_report_waves_on_both_sides():
    pitch, slab = 9.31 * MM, [Layer(3 * MM, 2.2)]
    back = [Layer(1.8 * MM, 1.4)]
    grounded = connected_slot(pitch, pitch, MM, 3 * MM, back, slab).guided_waves(F)
    assert np.sqrt(1.4) == pytest.approx(max(w.beta for w in grounded), rel=1e-6)
    assert len(grounded) == 2
    both = UnitCell(
        Lattice(pitch, pitch),
        Stack([Layer(3 * MM, 2.2), Layer(3 * MM, 2.2)], ground=False),
        [Sheet(1, [Rect.centred(0, 0, MM, pitch)], kind="slot")],
    ).guided_waves(F)
    assert both[0].beta == pytest.approx(both[1].beta, rel=1e-9)


def test_a_patch_sheet_guides_the_same_waves_below_a_slab_as_above_it():
    sheet, slab = PatchSheet(3 * MM, 0.2 * MM, 1.0, 2.2), Layer(1 * MM, 2.2)
    below = surface_wave_modes(Stack([slab], False, {0: sheet}), 20e9)
    above = surface_wave_modes(Stack([slab], False, {1: sheet.flipped()}), 20e9)
    assert [w.kind for w in below] == [w.kind for w in above]
    np.testing.assert_allclose([w.beta for w in below], [w.beta for w in above], rtol=1e-9)
    bare = surface_wave_modes(Stack([slab], False), 20e9)
    assert below[-1].beta > bare[-1].beta + 0.01


def test_layers_many_wavelengths_thick_do_not_overflow():
    cover = Layer(1 * MM, 10)
    thick = surface_wave_modes(Stack([Layer(150 * MM), cover]), 77e9)
    free = surface_wave_modes(Stack([cover], ground=False), 77e9)
    # The slow waves of the cover do not feel a ground plane 38 wavelengths away.
    slow = [w.beta for w in free if w.beta > 1.05]
    assert slow
    np.testing.assert_allclose([w.beta for w in thick if w.beta > 1.05], slow, rtol=1e-6)
