"""Hair drawn back into a bun (`tools/toon_hair_bun.py`), without Blender: `python tests/test_toon_hair_bun.py`.

On the made-up head of `toon_egg`: no scalp shows, nothing hangs before the face or over an ear, every piece looks outwards, as the game
draws it, and all the hair goes into a bun that sits behind the head and moves with it."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "tools")]
import toon_hair_bun as bun  # noqa: E402
from test_toon_hair_cuts import bare  # noqa: E402
from toon_egg import APART, BROW, CROWN, EAR, EAR_HALF, EGG, MIDDLE, inside_out, over_the_egg, person  # noqa: E402


def grow(name, times=1.0):
    points, faces, eyes, apart, brow = person(times)
    return bun.grow(points, faces, (eyes, apart), brow, bun.PEOPLE[name])


HAIR = {name: grow(name) for name in bun.PEOPLE}


def numbers(hair, kind):
    """The tags of all the locks of a kind."""
    return [number for number, one in enumerate(hair.locks, 1) if one.kind == kind]


def test_no_scalp_shows():
    for name, hair in HAIR.items():
        looked, spots = bare(hair)
        assert looked > 200 and not len(spots), f"{name}: scalp at {np.round(spots[:3], 2).tolist()}, {len(spots)} of {looked}"


def test_every_piece_looks_outwards():
    for name, hair in HAIR.items():
        assert inside_out(hair.whole, hair.head.skull.middle) == [], name


def test_the_face_and_the_ears_are_free():
    for name, hair in HAIR.items():
        points = hair.made.points
        ahead = points[points[:, 1] < MIDDLE[1]]
        assert not ((ahead[:, 2] < BROW + 0.25 * APART) & (np.abs(ahead[:, 0]) < 0.85 * APART)).any(), f"{name}: hair before the face"
        assert not ((np.linalg.norm((points[:, 1:] - EAR) / (EAR_HALF * 0.75), axis=1) < 1) & (over_the_egg(points) > 0.002)).any(), f"{name}: hair in the ears"
        assert over_the_egg(hair.whole.points[hair.whole.tag > 0]).min() > -0.0005, f"{name}: a lock in the head"


def test_it_lies_close_and_is_not_heavy():
    for name, hair in HAIR.items():
        high = (hair.made.points[:, 2].max() - CROWN) / APART
        assert 0.15 < high < 0.6, f"{name}: {high:.2f} over the skull"
        assert 4000 < hair.made.triangles < 18000, f"{name}: {hair.made.triangles} triangles"


def test_all_of_it_goes_under_the_bun():
    for name, hair in HAIR.items():
        ball = hair.knot
        # How far each point is from the line that stands out of the head through the middle of the bun, and how far along it.
        off = (hair.whole.points - ball.middle) / ball.radius
        along = off @ ball.way
        aside = np.where(along > -1.4, np.linalg.norm(off - along[:, None] * ball.way, axis=1), np.inf)
        ends = [aside[hair.whole.tag == number].min() for number in numbers(hair, "row")]
        assert max(ends) < 0.6, f"{name}: a lock ends beside the bun, {max(ends):.2f} of its radius from its middle"
        wound = hair.whole.points[np.isin(hair.whole.tag, numbers(hair, "bun"))]
        assert wound[:, 1].mean() > MIDDLE[1] + 0.9 * EGG[1], f"{name}: the bun is not behind the head"
        assert wound[:, 2].min() > MIDDLE[2] - 0.07, f"{name}: the bun is in the neck"


def test_the_head_carries_the_bun():
    hair = HAIR["surfista"]
    count = len(hair.made.points)
    found = bun.shares(hair, {"Head": np.full(count, 0.7), "Neck": np.full(count, 0.3)})
    ball = np.isin(hair.made.tag, numbers(hair, "bun")) | (hair.made.piece == 1)
    assert ball.any() and np.allclose(sum(found.values()), 1), "the shares of a point are not one together"
    assert (found["Neck"][ball] == 0).all(), "the bun bends with the neck"
    assert np.allclose(found["Neck"][~ball], 0.3), "the hair on the head is not carried as the skin under it"


def test_a_bigger_head_gets_bigger_hair():
    plain, big = HAIR["seu-ze"], grow("seu-ze", 1.06)
    wide = np.ptp(big.whole.points, axis=0) / np.ptp(plain.whole.points, axis=0)
    assert np.abs(wide - 1.06).max() < 0.02 and len(big.locks) == len(plain.locks), wide


def test_the_same_every_time():
    assert np.array_equal(grow("seu-ze").made.points, HAIR["seu-ze"].made.points)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_hair_bun: ok")
