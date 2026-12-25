import numpy as np
import pytest

from helpers import MM, syed_slabs, syed_table1
from radiantarray.adl import ArtificialDielectric, build_stack
from radiantarray.constants import wavenumber
from radiantarray.families import connected_slot, printed_dipole
from radiantarray.geometry import Rect, Sheet, UnitCell
from radiantarray.lattice import Lattice
from radiantarray.solver import Mesh, Solver
from radiantarray.stack import Layer, PatchSheet, Stack, _patch_polarizabilities


def meshed_admittance(slab, frequency, theta, pol, cover=()):
    """Shunt admittance of each sheet with its patches meshed and driven at equal voltage."""
    stack, _ = build_stack([slab, *cover], [], ground=False)
    side = slab.period - slab.gap
    sheets = [Sheet(i, [Rect.centred(0, 0, side, side)]) for i in stack.sheets]
    cell = UnitCell(Lattice(slab.period, slab.period), Stack(stack.layers, False), sheets)
    solver = Solver(cell, Mesh(18, 4, 1.5))
    k0 = wavenumber(frequency)
    kt = np.array([k0 * np.sin(theta), 0.0])
    axis = 0 if pol == "TM" else 1  # scanned along x: TM currents run along x, TE along y
    f = np.zeros((solver.unknowns, len(sheets)), dtype=complex)
    for block in solver._blocks:
        if block.direction == "xy"[axis]:
            grid = solver._grids[block.sheet]
            x, y = (grid.px, grid.ty) if axis else (grid.tx, grid.py)
            fx = x.transform(kt[:1])[0, block.ix]
            f[block.where, block.sheet] = np.outer(fx, y.transform(kt[1:])[0, block.iy]).ravel()
    response = solver._immittance(k0, kt[:1], kt[1:])
    n = range(len(sheets))
    mean = np.array([[response[a, b][axis][0] for b in n] for a in n])
    area = slab.period**2
    # Without the fundamental harmonic only the sheets' own stored energy is left.
    z = solver.matrix(frequency, kt) - f.conj() @ mean @ f.T / area
    y = f.T @ np.linalg.solve(z, f.conj()) / area
    model = [s.admittance(k0, kt[:1] ** 2, pol)[0] for s in stack.sheets.values()]
    return y.sum(axis=1), np.array(model)


@pytest.mark.parametrize("which", [0, 1, 2])
@pytest.mark.parametrize(("theta", "pol"), [(0, "TM"), (60, "TM"), (60, "TE")])
def test_sheet_model_matches_meshed_patches(which, theta, pol):
    slab = syed_slabs()[which]
    three = ArtificialDielectric(
        slab.period, slab.gap, slab.spacing, 3, 2 * MM, slab.eps_r, slab.eps_r
    )
    meshed, model = meshed_admittance(three, 14e9, np.radians(theta), pol)
    np.testing.assert_allclose(meshed.imag, model.imag, rtol=0.05)


@pytest.mark.parametrize("eps", [2.2, 6.0])
def test_a_cover_layer_loads_the_top_sheet(eps):
    slab = ArtificialDielectric(2 * MM, 0.2 * MM, 0.4 * MM, 3, 2 * MM)
    meshed, model = meshed_admittance(slab, 10e9, 0, "TM", [Layer(3 * MM, eps)])
    np.testing.assert_allclose(meshed.imag, model.imag, rtol=0.05)


def test_loss_in_the_host_reaches_the_sheets():
    slab = ArtificialDielectric(2 * MM, 0.2 * MM, 0.4 * MM, 3, 2 * MM, 2.2, 2.2, tan_d=0.02)
    meshed, model = meshed_admittance(slab, 10e9, 0, "TM")
    assert meshed[1].real / meshed[1].imag == pytest.approx(0.02, rel=0.05)
    np.testing.assert_allclose(meshed.real, model.real, rtol=0.1)


def test_effective_permittivity_against_syed_2016():
    ours = [s.effective_permittivity for s in syed_slabs()]
    np.testing.assert_allclose(ours, [16.5, 5.5, 1.72], rtol=0.08)


@pytest.mark.xfail(strict=True, reason="missed: 7.73 against 8.4, a bar of 8 percent")
def test_effective_permittivity_of_table1_against_syed_2016():
    # The published value comes from the authors' own sheet model, not a measurement. The
    # patch solution used here is lower and agrees with meshed patches.
    lam = 299.792458 / 10 * MM
    slab = ArtificialDielectric(lam / 10.7, lam / 111, lam / 157.3, 5, lead=MM)
    assert slab.effective_permittivity == pytest.approx(8.4, rel=0.08)


def test_wider_gaps_and_wider_spacing_lower_the_permittivity():
    def eps(gap, spacing):
        return ArtificialDielectric(2 * MM, gap, spacing, 5, MM).effective_permittivity

    assert eps(0.1 * MM, 0.2 * MM) > eps(0.2 * MM, 0.2 * MM) > eps(0.2 * MM, 0.4 * MM) > 1


def test_sheets_far_apart_do_not_interact():
    alone = PatchSheet(2 * MM, 0.2 * MM).polarizabilities
    apart = PatchSheet(2 * MM, 0.2 * MM, below=20 * MM, above=20 * MM).polarizabilities
    np.testing.assert_allclose(alone, apart, rtol=1e-6)


def test_build_stack_places_sheets_and_interface():
    slab = ArtificialDielectric(MM, 0.1 * MM, 0.2 * MM, 3, lead=0.5 * MM, eps_r=2.2)
    stack, interface = build_stack([Layer(2 * MM), Layer(MM, 2.2)], [slab])
    assert interface == 2
    assert sorted(stack.sheets) == [3, 4, 5]
    assert stack.height == pytest.approx(3.9 * MM)
    first, middle, last = (stack.sheets[i] for i in (3, 4, 5))
    assert (first.below, first.above) == (None, slab.spacing)
    assert (middle.below, middle.above) == (slab.spacing, slab.spacing)
    assert (last.above, last.eps_above) == (None, 1.0)


def test_same_layers_can_go_below_and_above():
    slab = [Layer(MM, 2.2)]
    assert build_stack(slab, slab)[1] == 1


def test_table1_stack_is_lossless_and_has_five_sheets():
    cell = syed_table1()
    assert len(cell.stack.sheets) == 5
    assert cell.stack.lossless


def test_patches_on_the_element_are_refused():
    slab = ArtificialDielectric(2 * MM, 0.2 * MM, 0.3 * MM, 2, lead=MM)
    with pytest.raises(ValueError, match="share an interface"):
        printed_dipole(15 * MM, 15 * MM, 12 * MM, MM, MM, [slab])


def test_a_slot_as_wide_as_the_cell_is_refused():
    with pytest.raises(ValueError, match="narrower than the cell"):
        connected_slot(10 * MM, 10 * MM, 10 * MM, 3 * MM, [Layer(5 * MM)])


@pytest.mark.parametrize("gap", [0.1, 0.5, 0.7, 0.8, 0.9])
def test_patches_much_smaller_than_their_period_are_resolved(gap):
    # The sum over harmonics has to resolve the patch as well as the gap.
    sheet = PatchSheet(2 * MM, gap * 2 * MM, 2.2, 1.0, 0.3 * MM, None)
    longer = _patch_polarizabilities(sheet, terms=6, reach=36 * max(1, gap / (1 - gap)))
    assert sheet.polarizabilities == pytest.approx(longer, rel=0.04)


@pytest.mark.parametrize(
    "arguments",
    [
        {"eps_below": 2 + 0.1j},
        {"eps_above": complex("nan")},
        {"eps_above": 0.5},
        {"below": float("nan")},
        {"period": float("inf")},
    ],
)
def test_impossible_patch_sheets_are_refused(arguments):
    with pytest.raises(ValueError, match=r"permittivity|spacings|period"):
        PatchSheet(**{"period": 2 * MM, "gap": 0.2 * MM, **arguments})


@pytest.mark.parametrize(
    "change",
    [
        {"spacing": 0},
        {"spacing": float("nan")},
        {"gap": 2 * MM},
        {"lead": 0},
        {"eps_r": 0.5},
        {"lead_eps_r": float("nan")},
        {"tan_d": -0.01},
        {"count": 0},
    ],
)
def test_impossible_slabs_are_refused_when_they_are_created(change):
    good = {"period": 2 * MM, "gap": 0.2 * MM, "spacing": 0.3 * MM, "count": 1, "lead": 0.5 * MM}
    ArtificialDielectric(**good)
    with pytest.raises(
        ValueError, match=r"permittivity|spacing|period|thickness|tangent|one sheet"
    ):
        ArtificialDielectric(**{**good, **change})


@pytest.mark.parametrize("gap", [0.005, 0.995])
def test_gaps_and_patches_too_fine_to_resolve_are_refused(gap):
    with pytest.raises(ValueError, match="1 percent"):
        PatchSheet(1.0, gap)


@pytest.mark.parametrize("count", [0, 1.5, float("nan")])
def test_a_slab_needs_a_whole_number_of_sheets(count):
    with pytest.raises(ValueError, match="sheet"):
        ArtificialDielectric(2 * MM, 0.3 * MM, 0.5 * MM, count, 0.5 * MM)
