"""The library of the clothes step (`tools/toon_tailor.py`): run with `python tests/test_toon_tailor.py` (numpy only).

What every garment counts on: the nearest place of a surface, a body in rounds, cloth laid flat with its measures kept, pieces apart on the map, a line drawn where
the cloth will hang, light and shade, and where places of the clothes are when the person stands."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_tailor  # noqa: E402
from toon_dressed import JOINTS, run_all, spun, surface  # noqa: E402


def test_even_steps_and_soft_ends():
    line = toon_tailor.even_steps(np.array([(0, 0, 0), (1, 0, 0), (1, 3, 0)], float), 5)
    assert np.allclose(np.linalg.norm(np.diff(line, axis=0), axis=1), 1) and np.allclose(line[-1], (1, 3, 0))
    assert toon_tailor.eased(-1) == 0 and toon_tailor.eased(2) == 1 and toon_tailor.eased(0.5) == 0.5


def test_the_nearest_place_of_a_surface():
    square = SimpleNamespace(points=np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], float), triangles=np.array([(0, 1, 2), (0, 2, 3)]))
    triangle, shares, place = toon_tailor.near(np.array([(0.3, 0.2, 0.5), (2.0, 0.5, 0.0), (-1.0, -1.0, 1.0)]), square)
    assert np.allclose(place, [(0.3, 0.2, 0), (1, 0.5, 0), (0, 0, 0)]) and np.allclose(shares.sum(axis=1), 1) and triangle[0] == 0


def test_beside_what_one_meets_from_in_front():
    """Beside a neck one meets the shoulders behind it, or nothing: there the nearest place counts."""
    corners = np.array([(-0.05, 0.0, 0), (0.05, 0.0, 0), (0.05, 0.0, 1), (-0.05, 0.0, 1), (-0.3, 0.15, 0), (0.3, 0.15, 0), (0.3, 0.15, 1), (-0.3, 0.15, 1)], float)
    wall = SimpleNamespace(points=corners, triangles=np.array([(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]))
    asks = np.array([[(0.02, -0.05, 0.5), (0.02, 0.02, 0.4)], [(0.08, 0.02, 0.5), (0.5, 0.10, 0.5)]])
    found = toon_tailor.met_near(wall, asks)
    assert np.allclose(found, [[(0.02, 0, 0.5), (0.02, 0, 0.4)], [(0.05, 0, 0.5), (0.3, 0.15, 0.5)]], atol=1e-6), found


def test_numbers_that_fit_their_differences_best():
    """`least` finds them along the pairs, step by step: they are those that a table of every place against every other gives."""
    rng, cell = np.random.default_rng(4), np.arange(240).reshape(12, 20)
    one, two = np.concatenate([np.stack([cell[:, :-1].ravel(), cell[:, 1:].ravel()], axis=1), np.stack([cell[:-1].ravel(), cell[1:].ravel()], axis=1)]).T
    step, weight = rng.normal(0, 0.003, len(one)) + 0.01 * (np.arange(len(one)) >= 12 * 19), 1 + 300 * rng.random(len(one)) ** 3
    for pins, level in ((cell[0], 0.0), (np.array([130]), 0.25)):
        table, aim = 1e-9 * np.eye(240), np.zeros(240)
        for a, b, sign in ((one, one, 1), (two, two, 1), (one, two, -1), (two, one, -1)):
            np.add.at(table, (a, b), sign * weight)
        np.add.at(aim, two, weight * step)
        np.add.at(aim, one, -weight * step)
        table[pins, pins] += 1e4
        aim[pins] += 1e4 * level
        assert np.abs(toon_tailor.least(240, one, two, step, weight, pins, level) - np.linalg.solve(table, aim)).max() < 1e-9


def test_a_body_in_rounds():
    points, triangles = surface(lambda p: np.hypot(p[:, 0], p[:, 1]) - 0.1, (-0.15, -0.15, 0), (0.15, 0.15, 0.4), 0.02)
    radius = toon_tailor.rounds(SimpleNamespace(points=points, triangles=triangles), np.zeros(3), toon_tailor.axes_of(toon_tailor.UP), [0.1, 0.2, 9.0])
    assert np.abs(radius[:2] - 0.1).max() < 0.002 and np.isnan(radius[2]).all()
    full = toon_tailor.filled(radius)
    assert np.isfinite(full).all() and np.abs(full - 0.1).max() < 0.002
    # The front is angle 0 and the left of the character, +x, a quarter turn on.
    ring = toon_tailor.Rounds(np.zeros(3), toon_tailor.axes_of(toon_tailor.UP), [0.0, 1.0], np.full((2, 96), 0.1))
    assert np.allclose(ring.at(0.5, 0.0), (0, -0.1, 0.5)) and np.allclose(ring.at(0.5, np.pi / 2), (0.1, 0, 0.5)) and np.allclose(ring.normal(0.5, 0.0), (0, -1, 0), atol=1e-6)


def test_the_nearest_place_is_the_nearest_of_all():
    # A crumpled sheet, and places on it, over it and far away: asked cube by cube it says what asking every triangle does.
    random = np.random.default_rng(4)
    a, b = np.meshgrid(np.arange(40), np.arange(40))
    points = np.stack([0.012 * a.ravel(), 0.012 * b.ravel(), 0.05 * np.sin(a.ravel() / 6) + 0.004 * random.random(1600)], axis=1)
    first = (a[:-1, :-1] + 40 * b[:-1, :-1]).ravel()
    sheet = SimpleNamespace(points=points, triangles=np.concatenate([np.stack([first, first + 1, first + 41], axis=1), np.stack([first, first + 41, first + 40], axis=1)]))
    asked = np.concatenate([points[::7] + 0.02 * random.standard_normal((229, 3)), random.uniform(-0.6, 1.0, (60, 3)), [[5.0, 5.0, 5.0]]])
    shares, gap = toon_tailor.closest(asked[:, None], points[sheet.triangles][None])
    triangle, own, place = toon_tailor.near(asked, sheet, among=len(sheet.triangles))
    assert np.abs(np.linalg.norm(asked - place, axis=1) - np.sqrt(gap.min(axis=1))).max() < 1e-12
    few = toon_tailor.near(asked, sheet)[2]
    assert np.abs(np.linalg.norm(asked - few, axis=1) - np.sqrt(gap.min(axis=1)))[:-1].max() < 1e-3
    assert np.allclose((own[:, :, None] * points[sheet.triangles[triangle]]).sum(axis=1), place) and not len(toon_tailor.near(asked[:0], sheet)[0])


def test_the_nearest_ones_are_the_same_by_tree_and_by_heaps_and_after_the_cloth_moved():
    # A tree finds them where there is one, else heaps of triangles; and what is kept of a surface is not taken for another one that has moved.
    random = np.random.default_rng(9)
    points, asked = random.uniform(-0.3, 0.3, (400, 3)) * (1, 1, 0.2), random.uniform(-0.4, 0.4, (300, 3))
    first = random.integers(0, 400, 700)
    sheet = SimpleNamespace(points=points, triangles=np.stack([first, (first + 1) % 400, (first + 2) % 400], axis=1))
    far = lambda tried: np.sort(np.linalg.norm(asked[:, None] - points[sheet.triangles[tried]].mean(axis=2), axis=2), axis=1)
    tree, toon_tailor.cKDTree = toon_tailor.cKDTree, None
    try:
        by_heaps = far(toon_tailor.nearest_few(asked, sheet, 12))
    finally:
        toon_tailor.cKDTree = tree
    every = np.sort(np.linalg.norm(asked[:, None] - points[sheet.triangles].mean(axis=1)[None], axis=2), axis=1)[:, :12]
    assert np.allclose(by_heaps, every, atol=1e-9) and np.allclose(far(toon_tailor.nearest_few(asked, sheet, 12)), every, atol=1e-9)
    before = toon_tailor.near(asked, sheet)[2]
    sheet.points += (0, 0, 0.5)
    assert np.allclose(toon_tailor.near(asked + (0, 0, 0.5), sheet)[2], before + (0, 0, 0.5), atol=1e-9)


def test_what_lies_on_the_map_is_what_the_corners_say():
    # A curved sheet of some columns and rows: at each point of the map in one of its triangles stands what lies between the three corners.
    u, v = np.meshgrid(np.linspace(-0.20, 0.20, 9), np.linspace(0, 0.30, 7))
    u, v = u + 0.01 * np.sin(9 * v), v + 0.01 * np.cos(11 * u)
    grid = np.arange(63).reshape(7, 9)
    piece = SimpleNamespace(grid=grid, uv=np.stack([u, v], axis=-1))
    sheet = SimpleNamespace(cloth=SimpleNamespace(pieces={"front": piece}, hidden=set(), upon={}), size=256, uv=lambda name: (piece.uv + (0.25, 0.05)) / 0.5)
    values = np.stack([u.ravel(), v.ravel(), np.random.default_rng(2).random(63)], axis=1)
    out, there = toon_tailor.spread(sheet, values)
    # The first two are where on the map it is, so they must come out as the place of the point itself, for a triangle is flat.
    rows, columns = np.nonzero(there)
    place = (np.stack([columns, rows], axis=1) + 0.5) / 128 * 0.5 - (0.25, 0.05)
    inside = (np.abs(place[:, 0]) < 0.17) & (np.abs(place[:, 1] - 0.15) < 0.11)
    assert inside.sum() > 2000 and np.abs(out[rows, columns][inside][:, :2] - place[inside]).max() < 1e-6
    # (A point counts to a triangle up to a fiftieth of that beside it, so that no row between two of them stays empty.)
    assert values[:, 2].min() - 0.02 <= out[..., 2][there].min() and out[..., 2][there].max() <= values[:, 2].max() + 0.02
    assert not there[:4].any() and 0.45 < there.mean() < 0.70, there.mean()


def test_a_sleeve_spans_the_hollows_of_an_arm():
    turn = toon_tailor.ANGLES
    assert np.allclose(toon_tailor.spanned(np.full((1, len(turn)), 0.05)), 0.05, atol=2e-5), "a round arm stays as it is"
    ridge = 0.045 + 0.030 * np.exp(-0.5 * ((turn - 2.3) / 0.15) ** 2)[None]
    over = toon_tailor.spanned(ridge)
    assert (over >= ridge - 1e-9).all() and abs(over.max() - ridge.max()) < 2e-4, "it touches the ridge and goes over what lies beside it"
    beside = np.argmin(np.abs(turn - 1.9))
    assert over[0, beside] > ridge[0, beside] + 0.004


def test_a_tube_laid_flat_keeps_its_measures():
    cloth = toon_tailor.Cloth()
    turn, height = np.meshgrid(np.linspace(-1.2, 1.2, 13), np.linspace(0, 0.5, 9))
    grid = cloth.piece("front", np.full(turn.shape, -1))
    cloth.at[grid] = np.stack([0.15 * np.sin(turn), -0.15 * np.cos(turn), height + 0.9], axis=-1)
    toon_tailor.flattened(cloth, ("front",), {"front": (0, 0, 1)}, grid[0], {"front": 6})
    uv = cloth.pieces["front"].uv
    assert np.abs(uv[..., 1] - height).max() < 1e-6 and np.abs(uv[..., 0] - 0.15 * turn).max() < 0.002


def test_pieces_lie_apart_on_the_map():
    sizes = [(0.5, 0.6), (0.5, 0.6), (0.3, 0.2), (0.3, 0.2), (0.4, 0.03)]
    scale, corners = toon_tailor.packed(sizes)
    boxes = [(x, y, x + wide * scale, y + tall * scale) for (x, y), (wide, tall) in zip(corners, sizes)]
    assert scale > 850 and all(box[0] >= 5 and box[1] >= 5 and box[2] <= 1019.01 and box[3] <= 1019.01 for box in boxes)
    for one in range(len(boxes)):
        for two in range(one):
            a, b = boxes[one], boxes[two]
            assert a[0] >= b[2] + 9 or b[0] >= a[2] + 9 or a[1] >= b[3] + 9 or b[1] >= a[3] + 9


def test_a_line_is_drawn_lower_where_the_cloth_comes_up():
    u, v = np.meshgrid(np.linspace(-0.2, 0.2, 401), np.linspace(0, 0.5, 501))
    up = 0.02 * (u / 0.2) ** 2
    line = toon_tailor.levelled(SimpleNamespace(u=u, v=v), up, [(-0.15, 0.3), (0.0, 0.3), (0.15, 0.3)], 30)
    assert np.allclose(line[:, 1] + 0.02 * (line[:, 0] / 0.2) ** 2, 0.3, atol=4e-4) and np.allclose(line[[0, 30, -1], 0], (-0.15, 0, 0.15))


def test_less_light_reaches_what_lies_under_something():
    floor = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
    x, y = np.meshgrid(np.linspace(-0.2, 0.2, 80), np.linspace(-0.2, 0.2, 80))
    roof = np.stack([x.ravel(), y.ravel(), np.full(x.size, 0.1)], axis=1)
    light = toon_tailor.open_sky(floor, np.tile([0.0, 0.0, 1.0], (2, 1)), roof)
    assert light[0] < 0.25 and light[1] > 0.95


def test_skin_that_ends_torn_goes_under_the_cloth_too():
    # A flat cloth, and over it, well inside its edges, a strip of skin that looks aside at its torn end and up elsewhere: all of it goes under.
    grid = np.arange(121).reshape(11, 11)
    x, y = np.meshgrid(np.linspace(-0.1, 0.1, 11), np.linspace(-0.1, 0.1, 11))
    points = np.stack([x, y, np.zeros((11, 11))], axis=-1).reshape(-1, 3)
    a, b, c, d = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel(), grid[1:, 1:].ravel(), grid[1:, :-1].ravel()
    edge = np.concatenate([points[grid[0]], points[grid[1:, -1]], points[grid[-1, -2::-1]], points[grid[-2::-1, 0]]])
    lean = np.radians([0, 40, 75, 90, 40])
    # The last as far over it as the shoulders of a cast member are, where the neck was set back.
    skin = SimpleNamespace(points=np.stack([np.linspace(-0.03, 0.03, 5), np.zeros(5), [0.002, 0.006, 0.009, 0.009, 0.017]], axis=1),
                           normals=np.stack([np.sin(lean), np.zeros(5), np.cos(lean)], axis=1))
    faces = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    step = toon_tailor.tucked([(points, faces, edge)], skin, gives=np.ones(5, bool))
    assert ((skin.points + step)[:, 2] < -0.0035).all(), (skin.points + step)[:, 2]
    assert not toon_tailor.tucked([(points, faces, edge)], skin, gives=np.zeros(5, bool))[1:].any(), "what does not give, and stands well over the cloth, is not under it"


def test_a_pulled_fold_begins_tight_and_dies_out_wide():
    x, z = np.meshgrid(np.linspace(-0.08, 0.08, 161), np.linspace(-0.02, 0.22, 241))
    places, there = np.stack([x, np.zeros(x.shape), z], axis=-1), np.ones(x.shape, bool)
    line = np.array([(0, 0, 0.0), (0, 0, 0.1), (0, 0, 0.2)])
    drawn, pulled = (toon_tailor.folds(places, there, [(line, 0.010, 0.012, *word)]) for word in ((), ("pulled",)))
    row = lambda height: int(np.argmin(np.abs(z[:, 0] - height)))
    # How wide it is at half its height there, near where it begins and near where it ends.
    wide = lambda high, at: (high[row(at)] > 0.5 * high[row(at)].max()).sum() * 0.001
    assert wide(pulled, 0.17) > 1.5 * wide(pulled, 0.03), (wide(pulled, 0.03), wide(pulled, 0.17))
    assert abs(wide(drawn, 0.17) - wide(drawn, 0.03)) < 0.003, "the others keep their width"
    middle = pulled[:, 80]
    assert abs(middle.max() / drawn.max() - 1) < 0.15, "as high as the others where it is the highest"
    assert middle[row(0.03):row(0.06)].min() > 2.5 * middle[row(0.16)], "that is near where something holds it, and it is flat where it ends"
    assert middle[row(0.199)] < 0.0003, "and no end to be seen"
    # A table says it with a word, and the other side of the body has it too.
    cloth = toon_tailor.Cloth()
    grid = cloth.piece("front", np.full((3, 3), -1))
    cloth.at[grid] = np.stack([np.tile([-1.0, 0, 1], (3, 1)), np.zeros((3, 3)), np.tile([[0.0], [1], [2]], (1, 3))], axis=-1)
    row = ("front", [(0.9, 0.5), (0.8, 0.3)], 0.01, 0.01)
    lines = toon_tailor.fold_lines(cloth, [row, (*row, "alone"), (*row, "pulled"), (*row, "pulled", "alone")])
    assert [some[3:] for some in lines] == [()] * 3 + [("pulled",)] * 3
    assert np.allclose(lines[3][0] * (-1, 1, 1), lines[4][0]) and np.allclose(lines[3][0], lines[5][0])


def test_a_round_is_nowhere_less_than_it_has_to_be():
    line = np.zeros(40)
    line[[0, 17, 18]] = 0.006, 0.004, 0.002
    even = toon_tailor.no_less(line)
    assert (even >= line).all() and even.max() <= 0.006 + 1e-9 and np.abs(np.diff(np.append(even, even[0]))).max() < 0.0025, even


def test_folds_of_the_skin_go_where_they_are_asked_to():
    # A slope of 10 mm squares with a crease of 7 mm in two places; only the one on the left is asked for.
    x, y = np.meshgrid(np.arange(21) * 0.01, np.arange(9) * 0.01)
    points = np.stack([x.ravel(), y.ravel(), 0.2 * x.ravel()], axis=1)
    points[4 * 21 + 5, 2] += 0.012
    points[4 * 21 + 15, 2] += 0.012
    corner = (np.arange(8)[:, None] * 21 + np.arange(20)).ravel()
    sheet = SimpleNamespace(points=points, triangles=np.concatenate([np.stack([corner, corner + 1, corner + 22], axis=1), np.stack([corner, corner + 22, corner + 21], axis=1)]))
    step = toon_tailor.unfolded(sheet, points[:, 0] < 0.10)
    far = np.linalg.norm(step, axis=1)
    assert far[4 * 21 + 5] > 0.004 and far[points[:, 0] >= 0.10].max() == 0, "the crease that is asked for goes, the other stays"
    edge = (y.ravel() < 1e-9) | (y.ravel() > 0.0799) | (x.ravel() < 1e-9)
    assert far[edge].max() == 0 and (far > 0).sum() < 40, "the edge stays, and so does what lies flat"
    normal = toon_tailor.unit(np.cross(*[(points + step)[sheet.triangles[:, k]] - (points + step)[sheet.triangles[:, 0]] for k in (1, 2)]))
    left = points[sheet.triangles][:, :, 0].max(axis=1) < 0.10
    assert np.degrees(np.arccos(np.clip(normal[left] @ toon_tailor.unit(np.array([-0.2, 0, 1.0])), -1, 1))).max() < 42


def test_a_round_neck_of_large_faces_is_no_fold():
    # A tube of 40 mm radius with eight sides: they meet at 45 degrees.
    turn, height = np.meshgrid(np.arange(8) * np.pi / 4, np.arange(6) * 0.03)
    points = np.stack([0.04 * np.cos(turn).ravel(), 0.04 * np.sin(turn).ravel(), height.ravel()], axis=1)
    number = lambda row, column: row * 8 + column % 8
    faces = [face for row in range(5) for k in range(8)
             for face in ((number(row, k), number(row, k + 1), number(row + 1, k + 1)), (number(row, k), number(row + 1, k + 1), number(row + 1, k)))]
    assert np.abs(toon_tailor.unfolded(SimpleNamespace(points=points, triangles=np.array(faces)), np.ones(48, bool))).max() == 0


def test_notches_in_a_torn_edge_are_closed():
    # A sheet of 8 x 6 squares of 10 mm that ends torn: a square is gone from its edge, two on top of each other are, and one more where nobody asks.
    x, y = np.meshgrid(np.arange(9) * 0.01, np.arange(7) * 0.01)
    points = np.stack([x.ravel(), y.ravel(), 0.1 * x.ravel()], axis=1)
    number = lambda column, row: row * 9 + column
    gone = {(1, 0), (4, 0), (4, 1), (7, 0)}
    faces = [face for column in range(8) for row in range(6) if (column, row) not in gone
             for face in ((number(column, row), number(column + 1, row), number(column + 1, row + 1)), (number(column, row), number(column + 1, row + 1), number(column, row + 1)))]
    sheet, near = SimpleNamespace(points=points, triangles=np.array(faces)), points[:, 0] < 0.065
    found = toon_tailor.notches_filled(sheet, near)
    corners = points[found]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert (normal[:, 2] > 0).all(), "they look the way the sheet does"
    assert abs(0.5 * normal[:, 2].sum() - 3e-4) < 1e-9, "the three squares, each once, and nothing past the edge"
    assert (corners[:, :, 0] < 0.0601).all(), "where nobody asks the edge stays as it is"
    whole = SimpleNamespace(points=points, triangles=np.concatenate([sheet.triangles, found]))
    assert len(toon_tailor.open_rings(whole)) == 1 and len(toon_tailor.notches_filled(whole, near)) == 0


def notched(beside=False):
    """A sheet of squares 10 mm wide on two islands of a map, the right half turned on it, with a notch in its upper edge where the two meet; the free part of the map over
    the notch may be taken by something else (`beside`). Points, faces, spots of their corners, the new face in the notch, and the spots each of its corners has."""
    points, spots, number = [], [], {}
    for island, columns in enumerate((range(0, 6), range(5, 11))):
        for x in columns:
            for y in range(5):
                number[island, x, y] = len(points)
                points.append((0.01 * x, 0, 0.01 * y))
                spots.append((0.1 + 0.03 * x, 0.1 + 0.03 * y) if island == 0 else (0.9 - 0.03 * y, 0.5 + 0.03 * x))
    faces = []
    for (island, x, y), one in number.items():
        if (island, x + 1, y + 1) in number and (x, y) not in ((4, 3), (5, 3)):
            two, three, four = number[island, x + 1, y], number[island, x + 1, y + 1], number[island, x, y + 1]
            faces += [(one, two, three), (one, three, four)]
    # Beside the notch the squares are cut the other way: only their half goes on up to its corner.
    faces += [(number[0, 4, 3], number[0, 5, 3], number[0, 4, 4]), (number[1, 5, 3], number[1, 6, 3], number[1, 6, 4])]
    new = np.array([(number[1, 6, 4], number[0, 4, 4], number[0, 5, 3])])
    points, spots, faces = np.array(points, float), np.array(spots, float), np.array(faces)
    if beside:
        # Something of its own lies on the map over both ends of the notch.
        start = len(points)
        points = np.concatenate([points, [(0.5, 0, 0), (0.6, 0, 0), (0.6, 0, 0.1), (0.7, 0, 0), (0.8, 0, 0), (0.8, 0, 0.1)]])
        spots = np.concatenate([spots, [(0.222, 0.19), (0.34, 0.19), (0.28, 0.30), (0.83, 0.62), (0.83, 0.70), (0.76, 0.66)]])
        faces = np.concatenate([faces, [(start, start + 1, start + 2), (start + 3, start + 4, start + 5)]])
    return points, faces, spots[faces], new, spots[new]


def test_a_face_in_a_notch_lies_in_one_island_of_the_map():
    points, faces, spots, new, had = notched()
    long = lambda some: np.linalg.norm(some - np.roll(some, -1, axis=-2), axis=-1)
    assert long(had).max() > 0.5, "with the spots its corners have it would lie right across the map"
    found, beside = toon_tailor.spots_beside(points, faces, spots, np.zeros(len(faces), int), new)
    # As large as its neighbours, and one of them goes on in it: the side the two share is one line on the map.
    assert np.allclose(long(found[0]), 3 * long(points[new[0]]), atol=1e-6), long(found[0])
    place = toon_tailor.places_of(points)
    shared = [(mine, theirs) for mine in range(3) for theirs in range(3) if place[new[0][mine]] == place[faces[beside[0]][theirs]]]
    assert len(shared) == 2 and all(np.allclose(found[0][mine], spots[beside[0]][theirs]) for mine, theirs in shared)
    turned = lambda flat: np.sign(np.linalg.det([flat[1] - flat[0], flat[2] - flat[0]]))
    assert turned(found[0]) == turned(spots[beside[0]]), "the map is not mirrored on it"


def test_where_the_map_is_taken_it_gets_a_small_spot_of_its_neighbour():
    points, faces, spots, new, _ = notched(beside=True)
    (flat,), (beside,) = toon_tailor.spots_beside(points, faces, spots, np.zeros(len(faces), int), new)
    corners = spots[beside]
    shares = np.linalg.solve(np.vstack([corners.T, np.ones(3)]), np.vstack([flat.T, np.ones(3)]))
    assert (shares > 0.05).all(), "inside of the face beside it"
    assert set(toon_tailor.places_of(points)[faces[beside]]) & set(toon_tailor.places_of(points)[new[0]])
    # What lies on another map is not in the way.
    maps = np.r_[np.zeros(len(faces) - 2, int), 1, 1]
    free = toon_tailor.spots_beside(points, faces, spots, maps, new)[0]
    assert np.allclose(free, toon_tailor.spots_beside(*notched()[:3], np.zeros(len(faces) - 2, int), new)[0])


def test_where_its_corners_lie_together_they_stay_where_they_are():
    # A sheet on one island that lies a little bent on it, and two faces of its upper edge that are to be made anew, the second on from the first.
    number = np.arange(35).reshape(5, 7)
    points = np.stack([0.01 * (number % 7), 0 * number, 0.01 * (number // 7)], axis=-1).reshape(-1, 3).astype(float)
    spots = 0.2 + 4 * points[:, [0, 2]] + 0.004 * np.sin(300 * points[:, [2, 0]])
    a, b, c, d = number[:-1, :-1].ravel(), number[:-1, 1:].ravel(), number[1:, 1:].ravel(), number[1:, :-1].ravel()
    faces = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    gone = (faces == faces[21]).all(axis=1) | (faces == faces[24 + 21]).all(axis=1)
    found, beside = toon_tailor.spots_beside(points, faces[~gone], spots[faces[~gone]], np.zeros((~gone).sum(), int), faces[gone])
    assert np.allclose(found, spots[faces[gone]]) and (beside < (~gone).sum()).all()


def test_skin_high_over_a_bend_of_the_cloth_goes_under_it():
    """Beside the neck the cloth bends from the nape to the shoulder. What stands 15 mm over it there is not right over the nearest place of it."""
    across, along = np.linspace(-0.05, 0.05, 11), np.linspace(-0.05, 0.05, 11)
    points = np.array([[x, y, -0.7 * abs(x)] for y in along for x in across])
    number = np.arange(121).reshape(11, 11)
    corners = np.stack([number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]], axis=-1).reshape(-1, 4)
    faces, edge = np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]]), points[np.concatenate([number[0], number[-1]])]
    out = toon_tailor.unit(np.array([0.7, 0, 1.0]))
    skin = SimpleNamespace(points=(np.array([0.004, 0, -0.0028]) + 0.015 * out)[None], normals=out[None])
    under = skin.points + toon_tailor.tucked([(points, faces, edge)], skin, gives=np.ones(1, bool))
    assert under[0, 2] + 0.7 * abs(under[0, 0]) < -0.004, under
    assert not toon_tailor.tucked([(points, faces, edge)], skin, gives=np.zeros(1, bool)).any()


def test_a_face_that_reaches_out_from_under_a_cloth_stays_under_it():
    """The skin of the back is coarse: a face begins in sight beside the armhole and ends 4 cm under the cloth, which is hollow there."""
    along, across = np.linspace(0, 0.06, 25), np.linspace(-0.03, 0.03, 13)
    points = np.array([[x, y, 2 * x * x] for x in along for y in across])
    number = np.arange(len(points)).reshape(len(along), len(across))
    corners = np.stack([number[:-1, :-1], number[1:, :-1], number[1:, 1:], number[:-1, 1:]], axis=-1).reshape(-1, 4)
    faces = np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]])
    skin = SimpleNamespace(points=np.array([[-0.02, -0.01, 0], [-0.02, 0.01, 0], [0.04, -0.01, 0.0022], [0.04, 0.01, 0.0022]]),
                           normals=np.tile([0, 0, 1.0], (4, 1)), triangles=np.array([[0, 2, 3], [0, 3, 1]]))
    over = lambda step: max((skin.points[2, 2] + step[2, 2]) * (x + 0.02) / 0.06 - 2 * x * x for x in np.linspace(0.010, 0.038, 15))
    assert over(np.zeros((4, 3))) > 0.0006, "as it is, the face stands over the cloth"
    step = toon_tailor.tucked([(points, faces, points[number[0]], True)], skin)
    assert not step[:2].any() and (step[2:, 2] < 0).all(), "what is in sight stays, the corners under the cloth go in"
    assert over(step) < 0 and np.linalg.norm(step, axis=1).max() < 0.0041, "as far as it takes and no farther: the face is seen beside the binding"
    assert np.linalg.norm(toon_tailor.tucked([(points, faces, points[number[0]])], skin)[2:], axis=1).min() > 0.007, "beside an edge that is not on bare skin it goes in as all do"


def test_skin_in_a_crease_far_from_the_edges_holds_nothing_back():
    """In the crease of an armpit skin lies over the cloth right behind the seam. Nobody sees it, so what shares a face with it goes in like all skin under a cloth; beside an open
    edge that skin is in sight, and what shares a face with it goes in no farther than it takes."""
    line = np.linspace(-0.15, 0.15, 13)
    points = np.array([[x, y, 0.0] for y in line for x in line])
    number = np.arange(169).reshape(13, 13)
    corners = np.stack([number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]], axis=-1).reshape(-1, 4)
    faces = np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]])
    rim = np.concatenate([number[0], number[1:, -1], number[-1, -2::-1], number[-2:0:-1, 0]])
    at = points - (0, 0, 0.003)
    for middle, goes in ((number[6, 6], True), (number[6, 1], False)):
        skin = SimpleNamespace(points=at.copy(), normals=np.tile([0, 0, 1.0], (169, 1)), triangles=faces)
        skin.points[middle, 2] = 0.020
        step = toon_tailor.tucked([(points, faces, points[rim], True)], skin)
        beside = np.setdiff1d(faces[(faces == middle).any(axis=1)], np.append(rim, middle))
        deep = np.linalg.norm(step[beside], axis=1)
        assert not step[middle].any() and (deep.min() > 0.010 if goes else deep.min() < 0.005), (goes, deep)


def test_who_stands_has_the_legs_under_the_hips():
    look = SimpleNamespace(joints=JOINTS, bones=list(JOINTS))
    points = np.array([JOINTS["LeftUpLeg"], JOINTS["LeftLeg"], JOINTS["RightLeg"], JOINTS["Hips"]])
    follow = np.zeros((4, len(JOINTS)))
    for row, bone in enumerate(("LeftUpLeg", "LeftLeg", "RightLeg", "Hips")):
        follow[row, look.bones.index(bone)] = 1
    stood = toon_tailor.standing(points, follow, look)
    assert np.allclose(stood[[0, 3]], points[[0, 3]]) and np.allclose(stood[1] * toon_tailor.FLIP, stood[2])
    lean = np.degrees(np.arctan2((stood[1] - stood[0])[0], (stood[0] - stood[1])[2]))
    assert abs(lean + 2.5) < 0.1, "a little inward, as in every clip"


def test_the_arms_hang_from_shoulders_that_turn():
    look = SimpleNamespace(joints=JOINTS, bones=list(JOINTS), turns={"LeftShoulder": spun(20), "LeftArm": spun(30)})
    points = np.array([JOINTS["LeftArm"], JOINTS["LeftForeArm"], JOINTS["LeftForeArm"], JOINTS["RightForeArm"]])
    follow = np.zeros((4, len(JOINTS)))
    for row, bone in enumerate(("LeftShoulder", "LeftArm", "Spine", "RightArm")):
        follow[row, look.bones.index(bone)] = 1
    stood = toon_tailor.standing(points, follow, look)
    assert np.allclose(stood[2:], points[2:]), "neither the trunk nor an arm no clip turns"
    joint = JOINTS["LeftShoulder"] + spun(20) @ (JOINTS["LeftArm"] - JOINTS["LeftShoulder"])
    assert np.allclose(stood[0], joint) and np.allclose(stood[1], joint + spun(50) @ (JOINTS["LeftForeArm"] - JOINTS["LeftArm"]))


def test_a_seam_is_only_a_soft_shade_on_white_cloth():
    cloth = np.array([[[0.10, 0.10, 0.30]], [[0.96, 0.96, 0.94]]])
    navy, white = toon_tailor.calmer(SimpleNamespace(calm=0.7), cloth)[:, 0]
    assert navy > 0.97 and 0.3 < white < 0.45, (navy, white)
    assert (toon_tailor.calmer(SimpleNamespace(), cloth) == 1).all(), "who is not told so keeps the whole line"


if __name__ == "__main__":
    run_all(globals(), "toon_tailor")
