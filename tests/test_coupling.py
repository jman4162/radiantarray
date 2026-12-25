import numpy as np
import pytest

from helpers import LAM, THIN, F, pozar_dipole, syed_table3
from radiantarray.coupling import mutual_coupling
from radiantarray.families import printed_dipole
from radiantarray.geometry import Port, Rect, Sheet, UnitCell
from radiantarray.lattice import Lattice
from radiantarray.pattern import element_pattern
from radiantarray.results import sweep
from radiantarray.solver import Mesh
from radiantarray.stack import Layer, Stack

PITCH, LENGTH, WIDTH = 0.5 * LAM, 0.46 * LAM, 0.04 * LAM


def free_dipoles():
    air = [Layer(0.1 * LAM)]
    return printed_dipole(PITCH, PITCH, LENGTH, WIDTH, LENGTH / 40, air, ground=False)


@pytest.fixture(scope="module")
def dipoles():
    return mutual_coupling(free_dipoles(), F, (10, 10), z0=70)


@pytest.mark.consumers
def test_coupling_and_active_match_against_edgecem(dipoles):
    array = pytest.importorskip("edgecem.array")
    primitives = pytest.importorskip("edgecem.primitives")
    n, mid = 11, 60
    element = primitives.strip_dipole(LENGTH, WIDTH, 20)
    finite = array.FiniteArray.rectangular(element, n, n, PITCH, PITCH).solve(F, z0=70.0)
    ours = dipoles.s[5:16, 5:16, 0, 0]
    assert np.abs(ours - finite.s[:, mid].reshape(n, n)).max() < 0.05
    for theta, phi in [(0, 0), (30, 0), (30, 90), (60, 90)]:
        angles = np.radians(theta), np.radians(phi)
        window = dipoles.active(n, n, *angles)[5, 5, 0, 0]
        full = finite.active_reflection(finite.steering_weights(*angles))[mid]
        assert abs(window) == pytest.approx(abs(full), abs=0.05)


def test_embedded_pattern_carries_the_power_that_coupling_leaves(dipoles):
    returned = np.sum(np.abs(dipoles.s) ** 2)
    grid = np.append(np.arange(0, 90, 3.0), 90)
    pattern = element_pattern(free_dipoles(), F, grid, np.arange(0, 361, 15.0), z0=70)
    # The lower half space takes the other half.
    assert 2 * pattern.radiated_fraction[0] == pytest.approx(1 - returned, abs=0.03)


def test_summing_the_couplings_gives_back_the_active_response():
    # Guided waves make the couplings fall off slowly, so the sum is tapered to converge.
    cell, mesh, reach = syed_table3("dual"), Mesh(12, 2, 1.0), 11
    coupling = mutual_coupling(cell, F, (reach, reach), z0=70, mesh=mesh)
    n = np.arange(-reach, reach + 1.0)
    taper = 1 - np.abs(n) / (reach + 1)
    r = cell.lattice.positions(*np.meshgrid(n, n, indexing="ij"))
    for t, p in np.radians([(0, 0), (35, 20)]):
        wave = np.outer(taper, taper) * np.exp(1j * r @ Lattice.scan_wavevector(F, t, p))
        summed = np.einsum("pqji,pq->ji", coupling.s, wave)
        direct = sweep(cell, F, ([t], [p]), z0=70, mesh=mesh, check_mesh=False).s[0, 0]
        np.testing.assert_allclose(summed, direct, atol=0.03)


def test_coupling_on_a_skewed_lattice_keeps_its_symmetries():
    cell = pozar_dipole(0.19, 0.39, a=0.5774, skew=0.5774 / 2)
    coupling = mutual_coupling(cell, F, (2, 2), z0=66, mesh=Mesh(12, 1, 1.0), samples=8)
    np.testing.assert_allclose(coupling.s, coupling.s[::-1, ::-1].swapaxes(-1, -2), atol=1e-12)
    # a2 and a2 - a1 are mirror images of each other. The sampling grid is not symmetric.
    mirrored = abs(coupling.between(0, 1) - coupling.between(-1, 1))[0, 0]
    assert mirrored < coupling.sampling_error


def test_window_matrix_orders_cells_and_ports():
    cell, mesh = syed_table3("dual"), Mesh(12, 2, 1.0)
    coupling = mutual_coupling(cell, F, (2, 1), z0=70, mesh=mesh, samples=6)
    s = coupling.matrix(3, 2)
    assert s.shape == (12, 12)
    np.testing.assert_allclose(s, s.T, atol=1e-12)
    # Cell (2, 1), port y, driven from cell (0, 0), port x.
    assert s[(2 * 2 + 1) * 2 + 1, 0] == coupling.between(2, 1)[1, 0]
    with pytest.raises(ValueError, match="needs reach"):
        coupling.matrix(4, 2)
    with pytest.raises(IndexError, match="outside the computed reach"):
        coupling.between(3, 0)


def test_odd_and_even_sampling_agree():
    cell = pozar_dipole(0.19, 0.39)
    even, odd = (
        mutual_coupling(cell, F, (1, 1), z0=75, mesh=Mesh(12, 1, 1.0), samples=n) for n in (14, 15)
    )
    np.testing.assert_allclose(even.s, odd.s, atol=0.01)


def test_coupling_is_strongest_towards_the_nearer_neighbour():
    # Port b sits 0.3 wavelengths to the right of a, so the b one cell to the left is 0.6 away
    # and the one to the right 1.2.
    size = 0.04 * LAM, 0.46 * LAM
    rects = [Rect.centred(x * LAM, 0, *size) for x in (0, 0.3)]
    ports = [Port(n, x * LAM, 0, "y", 0.02 * LAM) for n, x in (("a", 0), ("b", 0.3))]
    cell = UnitCell(
        Lattice(0.9 * LAM, 0.6 * LAM), Stack([Layer(0.1 * LAM)], False), [Sheet(0, rects, ports)]
    )
    coupling = mutual_coupling(cell, F, (1, 0), z0=70, mesh=Mesh(12, 2, 1.0), samples=12)
    left, here, right = (abs(coupling.between(p, 0)[1, 0]) for p in (-1, 0, 1))
    assert here > left > 1.5 * right


def test_phase_at_the_port_does_not_depend_on_where_the_cell_is_drawn():
    def pattern(x, y):
        rect = Rect.centred(x, y, 0.4 * LAM, 0.04 * LAM)
        sheet = Sheet(1, [rect], [Port("x", x, y, "x", 0.02 * LAM)])
        cell = UnitCell(Lattice(PITCH, PITCH), Stack([Layer(0.2 * LAM)]), [sheet])
        return element_pattern(cell, F, [0, 40], [0, 70, 200, 360], mesh=Mesh(12, 1, 1.0))

    here, there = pattern(0, 0), pattern(0.05 * LAM, 0.11 * LAM)
    np.testing.assert_allclose(here.at_ports, there.at_ports, atol=1e-9)
    assert abs(here.g_theta - there.g_theta).max() > 0.1


def test_bad_grids_are_refused():
    cell = pozar_dipole(0.19, 0.39)
    with pytest.raises(ValueError, match="twice the reach"):
        mutual_coupling(cell, F, (6, 6), samples=12)
    with pytest.raises(ValueError, match="full turn"):
        element_pattern(cell, F, phi_deg=[0, 90, 180], mesh=THIN)


PORT = Port("x", 0, 0, "x", 0.5)


def test_lengths_in_millimetres_and_bad_impedances_are_refused():
    cell = pozar_dipole(0.19, 0.39)
    big = UnitCell(
        Lattice(15, 15), Stack([Layer(3)]), [Sheet(1, [Rect.centred(0, 0, 9, 1)], [PORT])]
    )
    with pytest.raises(ValueError, match="metres"):
        mutual_coupling(big, F, (1, 1), samples=4)
    for z0 in (-50, 0, np.nan):
        with pytest.raises(ValueError, match="z0"):
            mutual_coupling(cell, F, (1, 1), z0, THIN, 4)


def test_a_pattern_only_at_endfire_is_zero():
    pattern = element_pattern(pozar_dipole(0.19, 0.39), F, [90.0], [0.0, 180.0, 360.0], mesh=THIN)
    assert pattern.g_theta.shape == (1, 3, 1)
    assert not pattern.g_theta.any()
    assert pattern.port_names == ("x",)
