import numpy as np
import pytest

from radiantarray.constants import ETA0, wavenumber
from radiantarray.lattice import Lattice
from radiantarray.stack import Layer, PatchSheet, Stack

K0 = wavenumber(10e9)


def test_grounded_slab_matches_shorted_line():
    d, eps = 4e-3, 2.55
    stack = Stack([Layer(d, eps)])
    kr2 = (K0 * np.array([0.0, 0.3, 0.9, 1.2, 3.0, 20.0])) ** 2
    kz = np.sqrt(eps * K0**2 - kr2 + 0j)
    for pol, z0 in (("TM", ETA0 * kz / (K0 * eps)), ("TE", ETA0 * K0 / kz)):
        y = stack.look(K0, kr2, 1, up=False, pol=pol).admittance
        np.testing.assert_allclose(1 / y, 1j * z0 * np.tan(kz * d), rtol=1e-10)


def test_splitting_a_layer_changes_nothing():
    whole = Stack([Layer(3e-3, 2.2, 0.001), Layer(2e-3, 6.0)])
    split = Stack([Layer(1e-3, 2.2, 0.001), Layer(2e-3, 2.2, 0.001), Layer(2e-3, 6.0)])
    kr2 = (K0 * np.linspace(0, 12, 200)) ** 2
    for pol in ("TM", "TE"):
        a = whole.look(K0, kr2, 0, up=True, pol=pol)
        b = split.look(K0, kr2, 0, up=True, pol=pol)
        np.testing.assert_allclose(a.admittance, b.admittance, rtol=1e-9)
        np.testing.assert_allclose(a.ratios[-1], b.ratios[-1], rtol=1e-9, atol=1e-12)


def test_deep_evanescent_harmonics_stay_finite():
    stack = Stack([Layer(5e-3, 2.2), Layer(5e-3, 10.0)])
    kr2 = (K0 * np.array([100.0, 1e3, 1e4])) ** 2
    for pol in ("TM", "TE"):
        for up in (True, False):
            assert np.all(np.isfinite(stack.look(K0, kr2, 1, up=up, pol=pol).admittance))


def test_matched_air_layer_is_invisible():
    y = Stack([Layer(7e-3)]).look(K0, np.array([0.0]), 0, up=True, pol="TM")
    assert y.admittance[0] == pytest.approx(1 / ETA0)
    assert abs(y.ratios[0][0]) == pytest.approx(1)


@pytest.mark.parametrize("bad", [{"thickness": 0}, {"thickness": 1e-3, "eps_r": 0.5}])
def test_bad_layers_are_refused(bad):
    with pytest.raises(ValueError, match="must be"):
        Layer(**bad)


def test_sheet_on_the_ground_plane_is_refused():
    with pytest.raises(ValueError, match="no free interface"):
        Stack([Layer(1e-3)], sheets={0: PatchSheet(1e-3, 1e-4)})


def test_lattice_reciprocal_and_grating_lobes():
    skewed = Lattice(0.02, 0.017, 0.01)
    a = np.array([[0.02, 0.0], [0.01, 0.017]])
    np.testing.assert_allclose(a @ skewed.reciprocal.T, 2 * np.pi * np.eye(2), atol=1e-12)
    # Half a wavelength is just free of grating lobes at endfire.
    assert Lattice(0.015, 0.015).grating_lobe_onset(np.pi / 2) == pytest.approx(9.993e9, rel=1e-3)
