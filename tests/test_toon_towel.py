"""The towel over a shoulder, without Blender (`tools/toon_towel.py`): `python tests/test_toon_towel.py`.

What one would see: a towel in the skin or in the air over the shoulder, ends that follow the belly in where they should hang, a towel for a child on a broad
man, one as thin as paper, one that comes off the chest when the shoulder drops, and a picture on it. It is laid on a trunk made of rounds here, whose
measures are written down: a slope from the neck to the arm, a chest that stands out over a flat belly, a round back."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import toon_towel as towel  # noqa: E402
from toon_jewels import Surface  # noqa: E402

# A trunk from the neck down: height, half its breadth, how far its front is before the middle and how far its back behind it.
TRUNK = np.array([(1.42, 0.052, 0.050, 0.055), (1.37, 0.053, 0.050, 0.060), (1.34, 0.062, 0.050, 0.068), (1.32, 0.095, 0.054, 0.076), (1.29, 0.150, 0.066, 0.086), (1.25, 0.182, 0.088, 0.098),
                  (1.20, 0.188, 0.118, 0.106), (1.14, 0.182, 0.128, 0.104), (1.08, 0.172, 0.104, 0.092), (1.00, 0.160, 0.090, 0.080), (0.90, 0.158, 0.092, 0.086)])
NECK, ARM = np.array([0.0, 0.0, 1.33]), np.array([0.170, 0.0, 1.25])
STYLE = towel.TOWEL


def trunk(size=1.0, turns=96, rows=80):
    """The skin of the trunk, so many times as big: points and faces."""
    z = np.linspace(TRUNK[0, 0], TRUNK[-1, 0], rows)
    marks = TRUNK[::-1]
    wide, before, behind = (np.convolve(np.pad(np.interp(z, marks[:, 0], marks[:, k]), 2, mode="edge"), np.ones(5) / 5, "valid")[:, None] for k in (1, 2, 3))
    turn = 2 * np.pi * np.arange(turns) / turns
    ahead = -np.cos(turn)
    points = np.stack([wide * np.sin(turn), ahead * np.where(ahead < 0, before, behind), np.repeat(z[:, None], turns, axis=1)], axis=-1).reshape(-1, 3)
    row, column = (part.ravel() for part in np.meshgrid(np.arange(rows - 1), np.arange(turns), indexing="ij"))
    a, b = row * turns + column, row * turns + (column + 1) % turns
    return points * size, np.concatenate([np.stack([a, a + turns, b], axis=1), np.stack([b, a + turns, b + turns], axis=1)])


def hung(size=1.0, **more):
    """A trunk so big with the towel on it: (its skin, the towel's under side, the towel, the style). For the other shoulder the same trunk, as a mirror shows it."""
    style = {**STYLE, **more}
    points, faces = trunk(size)
    side = np.array([style["side"], 1, 1])
    points, faces = points * side, faces[:, ::style["side"]]
    sheet = towel.laid(points, faces, NECK * size, ARM * size * side, style)
    return Surface(points, faces), sheet, towel.thick(sheet, style), style


HUNG = hung()


def fan(faces):
    return np.array([(face[0], face[k], face[k + 1]) for face in faces for k in range(1, len(face) - 1)])


def holds(points, faces):
    a, b, c = (points[fan(faces)[:, k]] - points.mean(axis=0) for k in range(3))
    return float((a * np.cross(b, c)).sum() / 6)


def test_a_thread_goes_over_what_stands_out_and_hangs_from_there():
    # A shoulder with a hollow before it, a chest, and a belly that draws in: over the hollow straight, down from the chest straight.
    body = np.array([(0.02, 1.30), (0.00, 1.31), (-0.03, 1.26), (-0.05, 1.22), (-0.12, 1.18), (-0.13, 1.14), (-0.09, 1.05), (0.08, 1.20), (0.06, 1.05)])
    line = towel.drawn_over(body)
    assert line[0][0] == line[1][0] == -0.13 and line[-1][0] == line[-2][0] == 0.08
    inner = line[1:-1]
    assert np.allclose(inner, [(-0.13, 1.14), (-0.12, 1.18), (0.00, 1.31), (0.02, 1.30), (0.08, 1.20)])
    steps = np.diff(inner, axis=0)
    assert (np.diff(np.arctan2(steps[:, 1], steps[:, 0])) < 0).all(), "it bends one way only"


def test_it_is_one_closed_piece_that_looks_outwards():
    for _, sheet, made, style in (HUNG, hung(side=-1)):
        tri = fan(made.faces)
        edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
        assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all() and len(np.unique(tri)) == len(made.points)
        area = np.linalg.norm(np.cross(made.points[tri[:, 1]] - made.points[tri[:, 0]], made.points[tri[:, 2]] - made.points[tri[:, 0]]), axis=1) / 2
        assert area.min() > 1e-7 and len(tri) == made.triangles <= towel.TRIANGLES_MOST
        # What it holds is its length times its width times its thickness, about; less than nothing if it looked inwards.
        size = (sheet.front + sheet.behind) * style["wide"] * sheet.reach * style["thick"] * sheet.reach
        assert 0.7 * size < holds(made.points, made.faces) < 1.15 * size, holds(made.points, made.faces) / size
        assert made.uv.shape == (sum(map(len, made.faces)), 2) and made.uv.min() >= 0 and made.uv.max() <= 1


def test_it_lies_on_the_shoulder_and_not_in_it():
    for size in (1.0, 1.25):
        skin, sheet, made, _ = hung(size)
        assert skin.nearest(made.points)[2].min() > 0.0015, "nowhere in the skin"
        off = skin.nearest(sheet.grid.reshape(-1, 3))[2].reshape(sheet.grid.shape[:2])
        on = np.abs(sheet.far) < 0.35 * sheet.front
        assert off[on].min(axis=1).max() < 0.006 and np.median(off[on]) < 0.012, np.round(1000 * off[on], 1)


def test_its_ends_hang_straight_down():
    skin, sheet, _, _ = HUNG
    # Below the chest, that stands out 13 cm, the trunk draws in by 4: the towel does not.
    for end, way in ((sheet.grid[:4], 1), (sheet.grid[-4:], -1)):
        drop, aside = np.ptp(end[..., 2], axis=0), np.ptp(end[..., :2], axis=0).max(axis=1)
        assert drop.min() > 0.05 and (aside / drop).max() < 0.30, (drop, aside)
        assert (np.diff(end[..., 2], axis=0) * way > 0).all()
    # And they end about level, though the shoulder slopes by 6 cm under them.
    assert max(np.ptp(end[:, 2]) for end in (sheet.grid[0], sheet.grid[-1])) < 0.055
    assert np.ptp(sheet.grid[len(towel.FLAT) + 5][:, 2]) > 0.02


def test_it_is_as_big_as_the_body_asks():
    small, big = hung(1.0)[2].points, hung(1.25)[2].points
    assert np.allclose(np.ptp(big, axis=0) / np.ptp(small, axis=0), 1.25, atol=0.03)


def test_it_is_thick_all_over():
    _, sheet, made, style = HUNG
    count, flat = len(towel.ROUND), len(towel.FLAT)
    rounds = made.points[:len(sheet.grid) * count].reshape(len(sheet.grid), count, 3)
    over, under = rounds[:, :flat], rounds[:, flat + 3:2 * flat + 3][:, ::-1]
    high = np.linalg.norm(over - under, axis=2)
    assert np.allclose(high, style["thick"] * sheet.reach, rtol=0.02) and high.min() > 0.010
    # The groove between the two layers lies deeper than the round edge of either.
    edge = rounds[:, flat:flat + 3]
    out = np.einsum("rck,rk->rc", edge - rounds[:, flat - 1][:, None], towel.unit(rounds[:, flat - 1] - rounds[:, 0]))
    assert (out[:, 1] < out[:, 0]).all() and (out[:, 1] < out[:, 2]).all()


def test_on_the_other_shoulder_it_is_the_same():
    one, other = HUNG[2], hung(side=-1)[2]
    assert np.allclose(one.points * (-1, 1, 1), other.points, atol=1e-6)


def test_it_goes_with_the_skin_under_it():
    skin, sheet, made, _ = HUNG
    # The trunk, and an arm that takes the shoulder down with it from two thirds of the way out on, more and more.
    arm = towel.smooth_step(skin.points[:, 0], 0.09, 0.17) * towel.smooth_step(skin.points[:, 2], 1.12, 1.24)
    shares = np.stack([1 - arm, 0.6 * arm, 0.2 * arm, 0.1 * arm, 0.06 * arm, 0.04 * arm], axis=1)
    held = towel.held(sheet, made, skin, shares)
    assert np.allclose(held.sum(axis=1), 1) and ((held > 0).sum(axis=1) <= 4).all() and held.min() >= 0
    # Upper and under side go alike: it does not get thin.
    count, flat = len(towel.ROUND), len(towel.FLAT)
    rounds = held[:len(sheet.grid) * count].reshape(len(sheet.grid), count, -1)
    assert np.allclose(rounds[:, :flat], rounds[:, flat + 3:2 * flat + 3][:, ::-1])
    # The arm goes down by 25 degrees about its joint: no skin comes out over the towel, and it does not stand off the shoulder.
    c, s = np.cos(np.radians(25)), np.sin(np.radians(25))
    turned = lambda points: (points - ARM) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T + ARM
    moved = lambda points, much: (1 - much)[:, None] * points + much[:, None] * turned(points)
    assert turned(np.array([[0.4, 0, 1.25]]))[0, 2] < 1.2
    body, cloth = moved(skin.points, arm), moved(made.points, 1 - held[:, 0])
    top = np.concatenate([row * count + np.arange(flat) for row in range(len(sheet.grid))])
    room = Surface(body, skin.faces).nearest(cloth[top])[2].reshape(len(sheet.grid), flat)
    assert room.min() > 0.004 and room[np.abs(sheet.far) < 0.3 * sheet.front].max() < 0.045, np.round(1000 * room, 1)


def test_the_map_has_stripes_and_no_picture():
    _, sheet, _, style = HUNG
    colour = towel.terry(sheet, style)
    assert colour.shape == (512, 512, 3) and np.isfinite(colour).all() and 0 <= colour.min() and colour.max() <= 1
    for half, long in enumerate((sheet.front, sheet.behind)):
        left, bottom, right, top = towel.CELLS["face"][half]
        part = colour[int(bottom * 512) + 8:int(top * 512) - 8]
        far = (np.arange(512) + 0.5) / 512 * long
        # Across the towel it is one colour, but for the pile and the folds.
        assert (part.mean(axis=2).std(axis=0) < 0.06).all()
        teal = np.abs(part.mean(axis=0) / part.mean(axis=0).sum(axis=1, keepdims=True) - np.array(style["stripe"]) / sum(style["stripe"])).max(axis=1) < 0.03
        wanted = np.any([(far > low + 0.002) & (far < high - 0.002) for low, high in style["stripes"]], axis=0)
        beside = np.any([(far > low - 0.002) & (far < high + 0.002) for low, high in style["stripes"]], axis=0)
        assert teal[wanted].all() and not teal[~beside].any() and wanted.sum() > 60


if __name__ == "__main__":
    import time
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            start = time.time()
            test()
            print(f"ok {name} ({time.time() - start:.1f} s)", flush=True)
    print("toon_towel: all passed")
