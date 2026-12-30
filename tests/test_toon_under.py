"""Tests of tools/toon_under.py, the body under the old clothes. Run from the root of the repository with any python that has numpy:

    python tests/test_toon_under.py [words of the names of tests]

The person is made up (see `toon_dressed.py`), so how far a place is from the skin that nobody sees is known. The same check on the three bare people of the cast, their shoulders
hidden and an old top crumpled over them, found the ridge from neck to shoulder 1.7 to 5.8 mm off, 14 mm at the worst place: smooth, but no measure of anybody's muscles.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_clothes  # noqa: E402
import toon_dressed  # noqa: E402
import toon_tailor  # noqa: E402
import toon_under  # noqa: E402

OFF = toon_under.OFF


def round_of_the_shoulder():
    """How far the skin of the made-up person is from the joint of the arm, as `toon_under.CAP` has it of the cast: their shoulders are rounder than anybody's."""
    joint, along = toon_dressed.JOINTS["LeftArm"], toon_tailor.unit(toon_dressed.JOINTS["LeftForeArm"] - toon_dressed.JOINTS["LeftArm"])
    top = toon_tailor.unit(np.array([0, 0, 1.0]) - along[2] * along)
    ahead = np.cross(along, top)
    ahead = ahead * -np.sign(ahead[1])
    out = {}
    for angle in toon_under.CAP["male"]:
        way, gone = np.cos(np.radians(angle)) * ahead + np.sin(np.radians(angle)) * top, np.linspace(0, 0.12, 600)
        out[angle] = gone[np.flatnonzero(toon_dressed.far(joint + gone[:, None] * way) < 0).max()] / 0.040
    return out


toon_under.CAP = {sex: round_of_the_shoulder() for sex in toon_under.CAP}


def ball(count=400, wide=0.10, middle=(0.02, -0.01, 1.2)):
    """Places all over a ball, and the way out of it there."""
    step = np.arange(count) + 0.5
    height, turn = 1 - 2 * step / count, np.pi * (3 - 5 ** 0.5) * step
    out = np.stack([np.sqrt(1 - height ** 2) * np.cos(turn), np.sqrt(1 - height ** 2) * np.sin(turn), height], axis=1)
    return np.array(middle) + wide * out, out


def as_it_came(sex, **more):
    """The made-up person before their old top is laid down."""
    laid, toon_under.laid_down = toon_under.laid_down, lambda look: look.top
    try:
        return toon_dressed.made_up(sex, **more)
    finally:
        toon_under.laid_down = laid


def off_the_skin(points):
    """How far places are from where cloth lies on the made-up person (metres, negative inside)."""
    return toon_dressed.far(points) - OFF


def on_the_shoulder(look, points, within=0.06):
    return np.minimum(*(np.linalg.norm(points - look.joints[name], axis=1) for name in ("LeftArm", "RightArm"))) < within


def test_of_a_cube_the_middle_one_stays():
    points = np.array([[0.001, 0.001, 0.001], [0.009, 0.009, 0.009], [0.018, 0.018, 0.018], [0.031, 0.001, 0.001]])
    kept, way = toon_under.thinned(points, np.tile([0.0, 0.0, 2.0], (4, 1)), 0.02)
    assert sorted(map(tuple, kept.tolist())) == [(0.009, 0.009, 0.009), (0.031, 0.001, 0.001)], kept
    assert np.allclose(way, [0, 0, 1])
    none = toon_under.thinned(points[:0], points[:0], 0.02)
    assert none[0].shape == none[1].shape == (0, 3)


def test_a_surface_through_places_of_a_ball_is_a_ball():
    points, out = ball()
    keep = np.linalg.norm(out - (0, 0, 1), axis=1) > 0.45
    field = toon_under.Smooth(points[keep], out[keep])
    # Over the hole, where it was told nothing, too.
    assert np.abs(field(points[~keep])).max() < 0.0015, np.abs(field(points[~keep])).max()
    assert np.abs(field(points + 0.008 * out) - 0.008).max() < 0.0015 and np.abs(field(points - 0.008 * out) + 0.008).max() < 0.0015
    assert (toon_tailor.dot(field.out(points), out) > 0.99).all()
    down, way = field.onto(points + 0.03 * out)
    assert np.abs(field(down)).max() < 1.1e-4 and (toon_tailor.dot(way, out) > 0.99).all()
    # And through a place of which it knows no more than that it lies there.
    high = points[~keep].mean(axis=0) + (0, 0, 0.012)
    assert abs(toon_under.Smooth(points[keep], out[keep], high[None])(high[None])[0]) < 5e-4


def test_an_old_top_that_lies_well_stays_where_it_is():
    for sex in ("female", "male"):
        look = as_it_came(sex)
        new = toon_under.laid_down(look)
        moved = np.linalg.norm(new.points[:len(look.top.points)] - look.top.points, axis=1)
        assert np.percentile(moved, 95) < 0.003 and moved.max() < 0.015, (sex, np.percentile(moved, [50, 95, 100]))


def test_a_shoulder_nobody_sees_comes_back():
    for bare in (False, True):
        look = as_it_came("male", bare=bare, astray=0.035)
        new = toon_under.laid_down(look)
        there, was = on_the_shoulder(look, new.points), on_the_shoulder(look, look.top.points, 0.09)
        before, after = np.abs(off_the_skin(look.top.points[was])), np.abs(off_the_skin(new.points[there]))
        # (A top without sleeves has nothing so near to the joint.)
        assert bare or (before.max() > 0.04 and after.mean() < 0.004 and after.max() < 0.012), (before.max(), after.mean(), after.max())
        rest = np.abs(off_the_skin(new.points[~there]))
        assert np.percentile(rest, 95) < 0.006 and np.percentile(rest, 99) < 0.010, (bare, np.percentile(rest, [50, 95, 99]))


def test_no_face_of_it_looks_in_and_none_is_folded():
    look = as_it_came("male", astray=0.035)
    new = toon_under.laid_down(look)
    corners = new.points[new.triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    middle, step = corners.mean(axis=1), 0.001
    out = np.stack([toon_dressed.far(middle + step * axis) - toon_dressed.far(middle - step * axis) for axis in np.eye(3)], axis=1)
    size = np.linalg.norm(normal, axis=1)
    big = size > 1e-6
    assert (toon_tailor.dot(toon_tailor.unit(normal[big]), toon_tailor.unit(out[big])) > 0.5).mean() > 0.99
    # It covers the shoulder once: no more cloth there than the old one had before it was crumpled.
    area = lambda top: (np.linalg.norm(np.cross(*(top.points[top.triangles][:, [corner]] - top.points[top.triangles][:, [0]] for corner in (1, 2))), axis=-1)[:, 0]
                        * on_the_shoulder(look, top.points[top.triangles].mean(axis=1), 0.08)).sum()
    assert abs(area(new) / area(as_it_came("male").top) - 1) < 0.08, area(new) / area(as_it_came("male").top)


def test_what_belongs_to_a_point_stays_with_it():
    look = as_it_came("male", astray=0.035)
    old, new = look.top, toon_under.laid_down(look)
    count = len(old.points)
    assert len(new.triangles) == 4 * len(old.triangles)
    assert (new.part[:count] == old.part).all() and np.allclose(new.weights[:count], old.weights) and np.allclose(new.weights.sum(axis=1), 1)
    assert (new.part[new.triangles].max(axis=1) == new.part[new.triangles].min(axis=1)).all()
    # Trunk and sleeves are as well sewn to each other as they were, and the open edges are the same.
    shared = lambda top: len(np.intersect1d(*(toon_tailor.places_of(top.points)[some] for some in (top.part == 0, top.part > 0))))
    assert shared(new) == 2 * shared(old), (shared(new), shared(old))
    # (Two places of an edge may come to lie at one, and leave a ring of three beside it.)
    rings = [[ring for ring in toon_tailor.open_rings(top) if len(ring) > 10] for top in (old, new)]
    assert len(rings[0]) == len(rings[1]) == 4
    for one, two in zip(*rings):
        assert 1.6 * len(one) < len(two) <= 2 * len(one)
        assert np.linalg.norm(one.mean(axis=0) - two.mean(axis=0)) < 0.004, (one.mean(axis=0), two.mean(axis=0))


def test_a_long_sleeve_tells_of_the_arm_it_hides():
    look = as_it_came("male")
    arm = toon_tailor.unit(look.joints["LeftForeArm"] - look.joints["LeftArm"])
    gone = lambda p: (p * np.where(p[:, :1] < 0, (-1.0, 1, 1), (1.0, 1, 1)) - look.joints["LeftArm"]) @ arm
    neck = lambda p: p[:, 2] - 1.385 + 0.35 * (p[:, 1] + 0.005)
    sleeve = lambda p: np.where(p[:, 0] > 0.155, 1, np.where(p[:, 0] < -0.155, 2, 0)) * (p[:, 2] > 1.0)
    whole = toon_dressed.surface(lambda points: toon_dressed.far(points) - OFF, (-0.5, -0.25, 0.8), (0.5, 0.2, 1.5))
    trunk = lambda p: ((neck(p) < 0) | (np.abs(p[:, 0]) > 0.11)) & (np.abs(p[:, 0]) < 0.2)
    top = toon_dressed.worn(*whole, lambda p: (p[:, 2] > 0.88) & np.where(sleeve(p) > 0, gone(p) < 0.26, trunk(p)), sleeve)
    piece = toon_tailor.pieces_of(top)
    side = np.array([top.points[piece == number][:, 0].mean() for number in range(piece.max() + 1)])
    top.part = np.where(side > 0.1, 1, np.where(side < -0.1, 2, 0))[piece]
    # Of the arms the file has no more than the hands.
    skin = look.skin
    keep = (gone(skin.points) > 0.25) | (np.abs(skin.points[:, 0]) < 0.13)
    look.skin = SimpleNamespace(points=skin.points, triangles=skin.triangles[keep[skin.triangles].all(axis=1)], weights=skin.weights)
    look.top = toon_dressed.crumpled(top, 0.035)
    new = toon_under.laid_down(look)
    after = np.abs(off_the_skin(new.points[new.part > 0]))
    assert after.mean() < 0.003 and np.percentile(after, 99) < 0.013, (after.mean(), np.percentile(after, 99))


def test_a_new_top_does_not_lean_on_the_crumple():
    cut = []
    for astray in (0.0, 0.035):
        look = toon_dressed.person("male", astray=astray)
        cut.append((look, toon_clothes.cut_all(look)["top"][0].at))
    (look, one), (_, two) = cut
    apart = np.linalg.norm(one - two, axis=1)
    assert np.percentile(apart, 95) < 0.004 and apart.max() < 0.012, np.percentile(apart, [50, 95, 100])


if __name__ == "__main__":
    words = sys.argv[1:]
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not words or any(word in name for word in words)):
            start = time.time()
            test()
            print("ok", name, f"({time.time() - start:.1f} s)")
    print("toon_under: all passed")
