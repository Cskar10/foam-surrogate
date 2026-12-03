"""S2's inputs from a case's grid and set-up alone, their scaling, and the rule that picks S2's
recipe. Numpy only, so CI runs these."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from foam_surrogate import polymesh, s2, scalar, solution
from foam_surrogate.cgrid import GridFamily, generate
from foam_surrogate.geometry import Naca4

SMALL = GridFamily(unit_surface=6, unit_wake=4, unit_normal=6, reference=10)
ALPHA, RE = 10.0, 1.0e6


def brute_force(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """The distance from each point to the nearest segment, segment by segment."""
    best = np.full(len(points), np.inf)
    for a, b in zip(start, end, strict=True):
        d = b - a
        t = np.clip(((points - a) @ d) / (d @ d), 0.0, 1.0)
        best = np.minimum(best, np.hypot(*(points - (a + t[:, None] * d)).T))
    return best


# ---------------------------------------------------------------------------------------------
# The distance to the wall


def test_the_distance_is_to_the_nearest_point_of_a_segment_not_its_middle_end_or_line():
    # The unit square's four sides. (0.2, 3) is 2 from the top side, but 2.0224 from its middle
    # and 2.0100 from its nearest corner; (2, 3) is sqrt 5 from the corner (1, 1), though only 1
    # from the line x = 1 and 2 from the line y = 1; (0.5, -0.25) is 0.25 below the bottom side.
    start = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    end = np.roll(start, -1, axis=0)
    points = np.array([[0.2, 3.0], [2.0, 3.0], [0.5, -0.25], [1.0, 0.5], [2.0, 2.0]])
    expected = [2.0, math.sqrt(5.0), 0.25, 0.0, math.sqrt(2.0)]
    assert s2.wall_distance(points, start, end) == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_the_distance_is_exact_beside_a_long_segment_among_many_short_ones():
    # A long bottom side from (0, 0) to (10, 0), and a top side of 100 short segments at y = 1.
    # Beside the bottom side's end its own middle is far, and many short segments' middles are
    # nearer than it: the distance is still to the long side.
    top = np.column_stack([np.linspace(10.0, 0.0, 101), np.ones(101)])
    nodes = np.vstack([[[0.0, 0.0], [10.0, 0.0]], top, [[0.0, 0.0]]])
    start, end = nodes[:-1], nodes[1:]
    points = np.array([[1.0, 0.2], [9.0, 0.1], [5.0, 0.7], [-1.0, -1.0], [11.0, 0.5]])
    expected = [0.2, 0.1, 0.3, math.sqrt(2.0), 1.0]
    assert s2.wall_distance(points, start, end) == pytest.approx(expected, rel=1e-14, abs=1e-15)


def test_the_distance_agrees_with_every_segment_tried_in_turn_around_a_section():
    grid = generate(Naca4(0.04, 0.4, 0.12), SMALL, 2)
    start, end = s2.wall(grid)
    rng = np.random.default_rng(7)
    near = start[rng.integers(0, len(start), 2000)] + rng.normal(0.0, 0.02, (2000, 2))
    far = rng.uniform(-3.0, 4.0, (2000, 2))
    points = np.vstack([near, far, solution.cell_centres(grid)])
    found = s2.wall_distance(points, start, end)
    assert found == pytest.approx(brute_force(points, start, end), rel=1e-12, abs=1e-15)


def test_the_bound_s_rounding_never_passes_over_the_block_holding_the_nearest_segment():
    # Two blocks of 20 segments whose circles round to the same centre and radius. The point is
    # 6e from the second block's corner at the origin and 7e from the first block's at (e, 0); the
    # bound of both rounds to 8e, so without a margin for rounding the first block is tried, its
    # 7e kept, and the second passed over.
    e, h = 2.0**-56, 1e-9
    corners = np.array([[1.0, -h], [e, 0.0], [1.0, h], [0.0, 0.0], [1.0, -h]])
    nodes = [corners[0]]
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        nodes += [a + (b - a) * (k / 10) for k in range(1, 10)] + [b]
    start, end = np.array(nodes[:-1]), np.array(nodes[1:])
    points = np.array([[-6 * e, 0.0]])
    assert s2.BLOCK == 20 and len(start) == 40
    assert brute_force(points, start, end)[0] == 6 * e
    assert s2.wall_distance(points, start, end)[0] == 6 * e


def test_the_wall_is_the_closed_line_of_the_section_s_faces():
    grid = generate(Naca4(0.04, 0.4, 0.12), SMALL, 2)
    start, end = s2.wall(grid)
    section = solution.section(polymesh.build(grid))
    assert len(start) == len(section.area) and np.array_equal(start[0], end[-1])
    assert np.array_equal(start[1:], end[:-1])
    # Each face's centre is its segment's middle, and its area vector the segment turned to
    # point into the section, a unit of span deep.
    assert 0.5 * (start + end) == pytest.approx(section.centre, abs=1e-15)
    turned = np.column_stack([end[:, 1] - start[:, 1], start[:, 0] - end[:, 0]])
    assert np.abs(turned - section.area).max() < 1e-15


# ---------------------------------------------------------------------------------------------
# The points S2 is given


def small_points(box: s2.Box = s2.BOXES["airfrans"], alpha: float = ALPHA) -> s2.Points:
    return s2.points(generate(Naca4(0.04, 0.4, 0.12), SMALL, 2), alpha, RE, box)


def test_the_points_are_the_box_s_cells_in_openfoam_s_order_then_the_section_s_faces():
    grid = generate(Naca4(0.04, 0.4, 0.12), SMALL, 2)
    centres = solution.cell_centres(grid)
    section = solution.section(polymesh.build(grid))
    # A box whose right and upper edges pass through one cell's centre: that cell is in it.
    edge = centres[np.argmin(np.hypot(centres[:, 0] - 1.6, centres[:, 1] - 0.9))]
    box = s2.Box(x=(-2.0, float(edge[0])), y=(-1.5, float(edge[1])))
    found = s2.points(grid, ALPHA, RE, box)
    inside = (
        (centres[:, 0] >= -2.0)
        & (centres[:, 0] <= edge[0])
        & (centres[:, 1] >= -1.5)
        & (centres[:, 1] <= edge[1])
    )
    assert np.array_equal(found.cells, np.flatnonzero(inside))
    assert found.n_cells == int(inside.sum()) and found.n_faces == len(section.area)
    assert 0 < found.n_cells < grid.n_cells
    assert np.array_equal(found.position, np.vstack([centres[inside], section.centre]))
    assert np.array_equal(found.area, section.area)


def test_each_point_s_features_are_its_wall_distance_the_freestream_reynolds_normal_and_flag():
    grid = generate(Naca4(0.04, 0.4, 0.12), SMALL, 2)
    found = small_points()
    n = found.n_cells
    distance, cos_a, sin_a, log_re, nx, ny, flag = found.features.T
    start, end = s2.wall(grid)
    assert distance[:n] == pytest.approx(brute_force(found.position[:n], start, end), rel=1e-12)
    assert (distance[:n] > 0.0).all() and (distance[n:] == 0.0).all()
    # Ten degrees, not ten radians; log10 of the Reynolds number, not its natural log.
    assert cos_a == pytest.approx(np.full(len(cos_a), math.cos(math.radians(10.0))), rel=1e-15)
    assert sin_a == pytest.approx(np.full(len(sin_a), math.sin(math.radians(10.0))), rel=1e-15)
    assert log_re == pytest.approx(np.full(len(log_re), 6.0), rel=1e-15)
    assert (flag[:n] == 0.0).all() and (flag[n:] == 1.0).all()
    assert (nx[:n] == 0.0).all() and (ny[:n] == 0.0).all()
    # A face's normal is a unit vector out of the section, into the flow: its wall cell lies on
    # the side it points to.
    normal = found.features[n:, 4:6]
    assert np.hypot(normal[:, 0], normal[:, 1]) == pytest.approx(1.0, rel=1e-15)
    owner = solution.section(polymesh.build(grid)).owner
    towards = solution.cell_centres(grid)[owner] - found.position[n:]
    assert ((towards * normal).sum(axis=1) > 0.0).all()


def test_the_named_boxes_are_airfrans_s_and_a_wide_one():
    assert {
        "airfrans": s2.Box(x=(-2.0, 4.0), y=(-1.5, 1.5)),
        "wide": s2.Box(x=(-5.0, 10.0), y=(-5.0, 5.0)),
    } == s2.BOXES
    assert s2.FEATURES == (
        "distance",
        "cos_alpha",
        "sin_alpha",
        "log10_reynolds",
        "normal_x",
        "normal_y",
        "wall",
    )
    assert s2.CELL_OUTPUTS == ("u", "v", "p", "nut")
    assert s2.WALL_OUTPUTS == ("p", "shear_x", "shear_y")


# ---------------------------------------------------------------------------------------------
# The targets from session 1's cache


def made_up_cache(points: s2.Points, grid_cells: int, centres: np.ndarray) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    faces = points.n_faces
    return {
        "centres": centres.copy(),
        "velocity": rng.normal(size=(grid_cells, 2)),
        "pressure": rng.normal(size=grid_cells),
        "nut": rng.uniform(0.0, 1e-3, grid_cells),
        "wall_area": points.area.copy(),
        "wall_centre": points.position[points.n_cells :].copy(),
        "wall_pressure": rng.normal(size=faces),
        "wall_shear": rng.normal(scale=1e-3, size=(faces, 2)),
    }


def test_the_targets_are_the_box_cells_fields_and_the_faces_pressure_and_shear():
    grid = generate(Naca4(0.04, 0.4, 0.12), SMALL, 2)
    found = small_points()
    cached = made_up_cache(found, grid.n_cells, solution.cell_centres(grid))
    cells, wall = s2.targets(cached, found)
    c = found.cells
    expected = np.column_stack([cached["velocity"][c], cached["pressure"][c], cached["nut"][c]])
    assert np.array_equal(cells, expected)
    assert np.array_equal(wall, np.column_stack([cached["wall_pressure"], cached["wall_shear"]]))


@pytest.mark.parametrize("key", ["centres", "wall_centre", "wall_area"])
def test_targets_whose_cells_or_faces_are_not_the_grid_s_are_refused(key: str):
    grid = generate(Naca4(0.04, 0.4, 0.12), SMALL, 2)
    found = small_points()
    cached = made_up_cache(found, grid.n_cells, solution.cell_centres(grid))
    k = found.cells[-1] if key == "centres" else 3
    cached[key][k, 1] = np.nextafter(cached[key][k, 1], np.inf)
    with pytest.raises(ValueError, match=key):
        s2.targets(cached, found)


def test_targets_that_are_not_finite_are_refused():
    grid = generate(Naca4(0.04, 0.4, 0.12), SMALL, 2)
    found = small_points()
    cached = made_up_cache(found, grid.n_cells, solution.cell_centres(grid))
    cached["nut"][found.cells[0]] = np.nan
    with pytest.raises(ValueError, match="finite"):
        s2.targets(cached, found)


# ---------------------------------------------------------------------------------------------
# The scaling


def test_the_scaling_is_each_column_s_mean_and_std_with_ddof_0_pooled_over_every_point():
    # Three points at 0 and one at 4 in the first column: mean 1 and std sqrt 3 (ddof = 0), where
    # the two blocks' own means average 2 and ddof = 1 would give a std of 2. The second column,
    # 1, 1, 1 and 5: mean 2 and std sqrt 3.
    blocks = [np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]), np.array([[4.0, 5.0]])]
    scaling = s2.Standard.of(blocks)
    assert scaling.mean == pytest.approx([1.0, 2.0], rel=1e-15)
    assert scaling.std == pytest.approx([math.sqrt(3.0), math.sqrt(3.0)], rel=1e-15)
    x = np.array([[1.0, 2.0], [1.0 + math.sqrt(3.0), 2.0 - math.sqrt(3.0)]])
    np.testing.assert_allclose(scaling(x), [[0.0, 0.0], [1.0, -1.0]], rtol=0.0, atol=1e-15)
    z = np.array([[0.3, -1.7], [2.5, 0.0]])
    np.testing.assert_allclose(scaling.undo(scaling(z)), z, rtol=1e-15, atol=1e-15)


def test_a_member_is_given_its_inputs_rounded_to_float32_standardised_and_rounded_again():
    grid = generate(Naca4(0.02, 0.4, 0.12), SMALL, 2)
    found = s2.points(grid, ALPHA, RE, s2.BOXES["airfrans"])
    raw = s2.inputs(found)
    assert raw.dtype == np.float32
    assert np.array_equal(raw, np.column_stack([found.position, found.features]).astype(np.float32))
    inputs = s2.Standard(np.linspace(-1.0, 1.0, 9) / 3.0, np.linspace(0.5, 2.0, 9) / 7.0)
    scalings = s2.Scalings(
        inputs=inputs,
        cells=s2.Standard(np.zeros(4), np.ones(4)),
        faces=s2.Standard(np.zeros(3), np.ones(3)),
    )
    given = scalings.given(raw)
    assert given.dtype == np.float32
    expected = ((raw.astype(np.float64) - inputs.mean) / inputs.std).astype(np.float32)
    assert np.array_equal(given, expected)
    # Inputs not rounded first are refused, not rounded once less.
    with pytest.raises(TypeError, match="float32"):
        scalings.given(np.column_stack([found.position, found.features]))  # pyright: ignore


def test_the_scalings_are_written_and_read_back_exactly_and_a_short_one_is_refused():
    rng = np.random.default_rng(11)
    scalings = s2.Scalings(
        inputs=s2.Standard(rng.normal(size=9), rng.uniform(0.1, 2.0, 9)),
        cells=s2.Standard(rng.normal(size=4), rng.uniform(0.1, 2.0, 4)),
        faces=s2.Standard(rng.normal(size=3), rng.uniform(0.1, 2.0, 3)),
    )
    data = json.loads(json.dumps(scalings.to_json()))
    back = s2.Scalings.from_json(data)
    for name in ("inputs", "cells", "faces"):
        assert np.array_equal(getattr(back, name).mean, getattr(scalings, name).mean)
        assert np.array_equal(getattr(back, name).std, getattr(scalings, name).std)
    data["faces"]["std"] = data["faces"]["std"][:2]
    with pytest.raises(ValueError, match="faces"):
        s2.Scalings.from_json(data)


def test_a_column_with_no_spread_or_a_value_that_is_not_finite_is_refused():
    with pytest.raises(ValueError, match="spread"):
        s2.Standard.of([np.array([[1.0, 2.0], [1.0, 3.0]])])
    with pytest.raises(ValueError, match="finite"):
        s2.Standard.of([np.array([[1.0, 2.0], [np.inf, 3.0]])])


# ---------------------------------------------------------------------------------------------
# The cache's files


def test_the_cache_must_hold_exactly_the_expected_cases(tmp_path: Path):
    names = ["train-001", "train-002", "validation-001"]
    for name in names:
        (tmp_path / f"{name}.npz").write_bytes(b"")
    assert s2.cache_files(tmp_path, names) == [tmp_path / f"{n}.npz" for n in names]
    (tmp_path / "train-003.npz").write_bytes(b"")
    with pytest.raises(ValueError, match="train-003"):
        s2.cache_files(tmp_path, names)
    (tmp_path / "train-003.npz").unlink()
    (tmp_path / "train-002.npz").unlink()
    with pytest.raises(ValueError, match="train-002"):
        s2.cache_files(tmp_path, names)
    (tmp_path / "train-002.npz").write_bytes(b"")
    (tmp_path / "train-001.npz.part").write_bytes(b"")
    with pytest.raises(ValueError, match="part"):
        s2.cache_files(tmp_path, names)


# ---------------------------------------------------------------------------------------------
# The recipe


def test_the_lowest_score_is_picked_a_run_that_is_not_finite_is_left_out_and_a_tie_goes_first():
    assert s2.pick({"a": 0.3, "b": 0.2, "c": 0.25}) == "b"
    assert s2.pick({"a": 0.3, "b": None, "c": 0.25}) == "c"
    assert s2.pick({"a": 0.3, "b": 0.2, "c": 0.2}) == "b"
    assert s2.pick({"c": 0.2, "b": 0.2, "a": 0.3}) == "c"
    with pytest.raises(ValueError, match="no candidate"):
        s2.pick({"a": None, "b": None})


def test_a_candidate_is_scored_as_s1_is_on_standardised_lift_and_drag():
    predicted = np.array([[0.5, 0.010], [0.7, 0.012]])
    actual = np.array([[0.4, 0.011], [0.7, 0.012]])
    std = np.array([0.5, 0.002])
    # Lift's RMSE: sqrt((0.2^2 + 0) / 2); drag's: sqrt((0.5^2 + 0) / 2).
    expected = (math.sqrt(0.02) + math.sqrt(0.125)) / 2
    assert s2.score(predicted, actual, std) == pytest.approx(expected, rel=1e-12)
    assert s2.score(predicted, actual, std) == scalar.score(predicted, actual, std)


def test_the_candidates_are_the_base_recipe_and_one_change_at_a_time():
    base = s2.Recipe(box="airfrans", cells=32_768, epochs=100, lr=0.001, precision="bf16")
    # In this order, which breaks a tie.
    assert list(s2.CANDIDATES.items()) == [
        ("base", base),
        ("wide-box", base._replace(box="wide")),
        ("cells-16384", base._replace(cells=16_384)),
        ("lr-0.0003", base._replace(lr=0.0003)),
        ("tf32", base._replace(precision="tf32")),
    ]
    assert s2.pick(dict.fromkeys(s2.CANDIDATES, 0.5)) == "base"
    assert s2.EPOCHS == 400 and s2.MEMBERS == 5 and s2.SURFACE_WEIGHT == 1.0
