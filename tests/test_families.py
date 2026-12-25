import pytest

from helpers import MM
from radiantarray.families import common_mode_frequency


@pytest.mark.parametrize(
    ("dx", "dy", "eps_r", "post", "ghz"),
    [
        (9, 5, 1, 0, 14.57), (5, 5, 1.96, 0, 15.15), (10, 7, 1.96, 0, 8.78), (5, 5, 5, 0, 9.49),
        (7, 5, 1.96, 0.75, 14.41), (7, 5, 1.96, 1.5, 16.73), (7, 5, 1.96, 2.25, 19.17),
    ],
)  # fmt: skip
def test_common_mode_matches_the_analytic_columns_of_holland_2012(dx, dy, eps_r, post, ghz):
    f = common_mode_frequency(dx * MM, dy * MM, eps_r, post * MM)
    assert f / 1e9 == pytest.approx(ghz, abs=0.02)


def test_posts_outside_the_cell_are_refused():
    with pytest.raises(ValueError, match="posts inside the cell"):
        common_mode_frequency(7 * MM, 5 * MM, 1.96, 4 * MM)
