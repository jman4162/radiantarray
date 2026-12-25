import numpy as np
import pytest

from helpers import LAM, MM, F, syed_table1, syed_table3
from radiantarray.families import connected_slot
from radiantarray.lattice import Lattice
from radiantarray.slot_model import slot_impedance
from radiantarray.solver import Mesh, Solver
from radiantarray.stack import Layer

SCANS = [(0, 0), (50, 0), (50, 90)]


def moment_method(cell, frequency, theta, phi, mesh=None):
    kt = Lattice.scan_wavevector(frequency, np.radians(theta), np.radians(phi))
    return Solver(cell, mesh).solve(frequency, kt).z[0, 0]


@pytest.mark.parametrize(("theta", "phi"), SCANS)
@pytest.mark.parametrize("frequency", [F / 2, F])
def test_moment_method_matches_the_closed_form(theta, phi, frequency):
    pitch, width, gap = 0.45 * LAM, 0.005 * LAM, 0.05 * LAM
    cell = connected_slot(pitch, pitch, width, gap, [Layer(0.2 * LAM)])
    closed = slot_impedance(
        cell.stack, 1, pitch, pitch, width, gap, frequency, np.radians(theta), np.radians(phi)
    )
    solved = moment_method(cell, frequency, theta, phi, Mesh().refined())
    assert abs(solved - closed) / abs(closed) < 0.03


@pytest.mark.parametrize(
    ("theta", "phi", "resonance"), [(0, 0, 0.47), (50, 0, 0.71), (50, 90, 0.665)]
)
def test_syed_2016_table1_resonance_against_cst(theta, phi, resonance):
    # Peaks of the CST resistance curves, read from Fig. 5 to about 0.01 f0.
    cell = syed_table1()
    x = np.arange(resonance - 0.08, resonance + 0.081, 0.01)
    r = [moment_method(cell, v * F, theta, phi, Mesh(16, 3, 1.0)).real for v in x]
    assert x[np.argmax(r)] == pytest.approx(resonance, rel=0.05)


CST_VSWR = {  # read from Fig. 9 at 7, 8, ... 14 GHz, to about 0.05
    (0, 0): [1.08, 1.06, 1.10, 1.16, 1.25, 1.33, 1.42, 1.60],
    (50, 0): [1.35, 1.10, 1.37, 1.53, 1.55, 1.43, 1.40, 1.60],
    (50, 90): [1.60, 1.72, 1.78, 1.76, 1.66, 1.57, 1.53, 1.63],
}


@pytest.mark.xfail(strict=True, reason="missed: 0.35, 0.38 and 0.73 against a bar of 0.3")
@pytest.mark.parametrize(("theta", "phi"), SCANS)
def test_syed_2016_table3_vswr_against_cst(theta, phi):
    # The paper gives two backings (1.8 mm, and 1.746 + 0.254 mm) and a total height of
    # 7.1 mm that Table II does not add up to. No reading of it meets the bar.
    cell = syed_table3()
    z = np.array([moment_method(cell, f * 1e9, theta, phi) for f in range(7, 15)])
    g = np.abs((z - 70) / (z + 70))
    np.testing.assert_allclose((1 + g) / (1 - g), CST_VSWR[theta, phi], atol=0.3, rtol=0)


def test_dual_polarized_slots_are_equal_and_uncoupled_at_broadside():
    z = Solver(syed_table3("dual")).solve(10e9, np.zeros(2)).z
    assert z[0, 0] == pytest.approx(z[1, 1], rel=1e-6)
    assert abs(z[0, 1]) < 1e-6 * abs(z[0, 0])


def test_dual_polarized_slots_swap_roles_between_planes():
    solver, t = Solver(syed_table3("dual")), np.radians(50)
    e = solver.solve(10e9, Lattice.scan_wavevector(10e9, t, 0.0)).z
    h = solver.solve(10e9, Lattice.scan_wavevector(10e9, t, np.pi / 2)).z
    assert e[0, 0] == pytest.approx(h[1, 1], rel=1e-6)
    assert e[1, 1] == pytest.approx(h[0, 0], rel=1e-6)


def test_closed_form_is_continuous_at_broadside():
    cell = syed_table3()
    args = (cell.stack, 1, 9.31 * MM, 9.31 * MM, 0.7 * MM, 3.5 * MM, 10e9)
    assert slot_impedance(*args, 0.0, 0.0) == pytest.approx(slot_impedance(*args, 1e-6, 1.0))
