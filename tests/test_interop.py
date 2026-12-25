import dataclasses

import numpy as np
import pytest

from helpers import dual_tcda
from radiantarray.coupling import mutual_coupling
from radiantarray.interop.compare import compare
from radiantarray.interop.opensatcom import write_npz
from radiantarray.interop.phased_array import element_patterns
from radiantarray.interop.phased_array_systems import fit_cosine, write_scan_csv
from radiantarray.interop.touchstone import write_touchstone, write_window
from radiantarray.pattern import element_pattern
from radiantarray.results import sweep
from radiantarray.solver import Mesh

FREQ, Z0, MESH = 5e9, 120.0, Mesh(12, 2, 1.0)
CELL = dual_tcda()
DIRECTIONS = [(0, 0), (20, 0), (30, 90), (40, 45)]


@pytest.fixture(scope="module")
def coupling():
    return mutual_coupling(CELL, FREQ, (3, 3), Z0, MESH, samples=12)


@pytest.fixture(scope="module")
def pattern():
    return element_pattern(CELL, FREQ, np.arange(0, 91, 10.0), np.arange(0, 361, 45.0), Z0, MESH)


@pytest.fixture(scope="module")
def scan():
    t, p = np.radians(DIRECTIONS).T
    return sweep(CELL, [FREQ, 5.5e9], (t, p), Z0, MESH, check_mesh=False)


def steering(coupling, nx, ny, theta, phi, offset=(0.0, 0.0)):
    ix, iy = (g.ravel().astype(float) for g in np.meshgrid(range(nx), range(ny), indexing="ij"))
    r = coupling.lattice.positions(ix, iy) + offset
    k = 2 * np.pi * FREQ / 299792458.0 * np.sin(theta)
    return np.exp(1j * k * r @ [np.cos(phi), np.sin(phi)])


@pytest.mark.consumers
@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_touchstone_round_trip(tmp_path, n):
    pam = pytest.importorskip("phased_array")
    rng = np.random.default_rng(n)
    s = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    path = write_touchstone(
        tmp_path / "net", [1e9, 1.5e9], s, np.float64(75), comment="made by a test"
    )
    back = pam.read_touchstone(path)
    assert path.suffix == f".s{n}p"
    np.testing.assert_array_equal(back["s"], s)
    assert back["z0"] == 75.0


@pytest.mark.consumers
def test_window_export_keeps_port_order(tmp_path, coupling):
    pam = pytest.importorskip("phased_array")
    path = write_window(tmp_path / "window", [coupling], 3, 2)
    back = pam.read_touchstone(path)
    np.testing.assert_allclose(back["s"][0], coupling.matrix(3, 2), rtol=1e-15)
    text = path.read_text()
    assert path.suffix == ".s12p"
    assert "! 12 = (2, 1), y" in text
    assert "edge elements are not modeled" in text


@pytest.mark.consumers
def test_phased_array_reproduces_the_scanned_gain(coupling, pattern, scan):
    """Add the exported pattern over a window the way that package's array factor does."""
    pytest.importorskip("phased_array")
    gridded = element_patterns(pattern)
    n = 16
    for d, (theta, phi) in enumerate(np.radians(DIRECTIONS)):
        for i, port in enumerate(CELL.ports):
            toward = steering(coupling, 4, 4, theta, phi, (port.x, port.y))
            weights = steering(coupling, 4, 4, theta, phi).conj() / np.sqrt(n)
            e = np.array(gridded[port.name](np.array([theta]), np.array([phi])))[:, 0]
            total = np.sum(weights * toward) * e
            gain = float(np.sum(np.abs(total) ** 2))
            assert 10 * np.log10(gain) == pytest.approx(
                10 * np.log10(n * scan.realized_gain[0, d, i]), abs=0.05
            )


@pytest.mark.consumers
@pytest.mark.parametrize("port", ["x", "y"])
def test_opensatcom_reproduces_the_scanned_gain(tmp_path, coupling, pattern, scan, port):
    antennas = pytest.importorskip("opensatcom.antenna.coupling")
    loader = pytest.importorskip("opensatcom.antenna.edgefem_loader")
    data = loader.load_npz_artifact(write_npz(tmp_path / "array", coupling, pattern, 4, 4, port))
    i = scan.port_names.index(port)
    co, _ = scan.co_cross
    for d, (theta, phi) in enumerate(DIRECTIONS):
        antenna = antennas.CouplingAwareAntenna(data, steering_az_deg=phi, steering_el_deg=theta)
        got = float(np.squeeze(antenna.gain_dbi(np.array([theta]), np.array([phi]), FREQ)))
        assert got == pytest.approx(10 * np.log10(16 * abs(co[0, d, i]) ** 2), abs=0.1)


@pytest.mark.consumers
def test_phased_array_systems_reads_the_scan(tmp_path, scan):
    loadpull = pytest.importorskip("phased_array_systems.models.rf.loadpull")
    data = loadpull.load_scan_csv(write_scan_csv(tmp_path / "scan.csv", scan, FREQ, "y"))
    assert [(round(d.theta_deg), round(d.phi_deg)) for d in data] == DIRECTIONS
    got = np.array([d.gamma[0] for d in data])
    np.testing.assert_allclose(got, scan.active_reflection[0, :, 1], rtol=1e-12)
    np.testing.assert_allclose([d.vswr[0] for d in data], scan.active_vswr[0, :, 1], rtol=1e-9)
    own = [z[1, 1] for z in scan.z[0]]
    assert data[0].z_ohm[0] == pytest.approx(own[0], rel=1e-6)  # uncoupled at broadside


def test_cosine_fit_recovers_an_exact_cosine(scan):
    fit = fit_cosine(scan, FREQ)
    assert fit.worst_error_db >= fit.rms_error_db > 0
    shaped = np.cos(scan.theta) ** 0.7
    exact = scan.__class__(
        **(
            scan.__dict__
            | {
                "g_theta": np.broadcast_to(shaped[None, :, None], scan.g_theta.shape) + 0j,
                "g_phi": np.zeros_like(scan.g_phi),
            }
        )
    )
    fit = fit_cosine(exact, FREQ)
    assert fit.exponent == pytest.approx(1.4)
    assert fit.peak_dbi == pytest.approx(0, abs=1e-9)
    assert fit.worst_error_db < 1e-9


def test_comparison_with_a_reference(scan):
    theta, phi = np.radians(DIRECTIONS[2])
    reference = scan.s[:, 2] + 0.02
    same = compare(scan, theta, phi, scan.frequency, scan.s[:, 2], Z0)
    off = compare(scan, theta, phi + 2 * np.pi, scan.frequency, reference, Z0)
    assert same.worst == 0
    assert off.worst == pytest.approx(0.02)
    assert off.rms == pytest.approx(0.02)
    with pytest.raises(ValueError, match="ohm"):
        compare(scan, theta, phi, scan.frequency, reference, 50.0)
    with pytest.raises(ValueError, match="scan direction"):
        compare(scan, theta, 1.0, scan.frequency, reference, Z0)


def test_mismatched_exports_are_refused(tmp_path, coupling, pattern, scan):
    with pytest.raises(ValueError, match="no port"):
        write_npz(tmp_path / "a", coupling, pattern, 2, 2, "z")
    with pytest.raises(ValueError, match="needs reach"):
        write_window(tmp_path / "a", [coupling], 9, 9)
    with pytest.raises(ValueError, match="was not solved"):
        write_scan_csv(tmp_path / "a.csv", scan, 6e9)
    with pytest.raises(ValueError, match="does not match"):
        write_touchstone(tmp_path / "a.s2p", [1e9], np.zeros((1, 3, 3)))


def test_exports_without_data_are_refused(tmp_path, scan):
    with pytest.raises(ValueError, match="at least one"):
        write_window(tmp_path / "empty", [], 2, 2)
    dark = dataclasses.replace(scan, g_theta=0 * scan.g_theta, g_phi=0 * scan.g_phi)
    with pytest.raises(ValueError, match="radiates nothing"):
        fit_cosine(dark, float(scan.frequency[0]), scan.port_names[0])
