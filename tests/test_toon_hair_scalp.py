"""The scalp the hair of the people of Rio grows on, and what the styles are made of: on a made-up head whose measures are written down."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_hair_scalp as scalps  # noqa: E402
from toon_egg import APART, BROW, CROWN, EAR, EAR_HALF, EGG, MIDDLE, person  # noqa: E402

POINTS, FACES, EYES, UNIT, BROWS = person()
HEADS = {line: scalps.Scalp(POINTS, FACES, (EYES, UNIT), BROWS, line) for line in scalps.LINES}
SOFT = HEADS["soft"]


def on_the_egg(x, z, front=True):
    """The place of its skin so far to the left and so high."""
    share = 1 - (x / EGG[0]) ** 2 - ((z - MIDDLE[2]) / (EGG[2] if z > MIDDLE[2] else 0.125)) ** 2
    return np.array([[x, MIDDLE[1] + (-1 if front else 1) * EGG[1] * np.sqrt(share), z]])


def test_the_common_head():
    """The marks of this head lie at the numbers of the common one, and the way there and back leads to the same place."""
    x, y, z = SOFT.on_common(np.array([[0, 0, CROWN], [EGG[0], EAR[0], EAR[1] + EAR_HALF[1]], [0, MIDDLE[1] + EGG[1], MIDDLE[2]]])).T
    assert abs(z[0] - scalps.HEIGHTS[3]) < 0.2 and abs(z[1] - scalps.HEIGHTS[1]) < 0.5 and abs(x[1] - scalps.HALF) < 0.4 and abs(y[2] - scalps.DEPTHS[2]) < 0.3, (x, y, z)
    some = np.random.default_rng(1).uniform(-14, 14, (200, 3))
    assert np.abs(SOFT.own(SOFT.common(some)) - some).max() < 1e-6
    # A head half as big again has the same places, half as much of them to a centimetre.
    points, faces, eyes, unit, brows = person(1.5)
    big = scalps.Scalp(points, faces, (eyes, unit), brows)
    assert abs(big.cm / SOFT.cm - 1.5) < 0.01, big.cm / SOFT.cm


def test_the_edge_of_the_hair():
    """Hair grows on the crown, the back of the head and over the ears; none on the brows, the cheeks, the ears or the neck."""
    hair = np.concatenate([[[0, MIDDLE[1], CROWN]], on_the_egg(0, 1.52, False), on_the_egg(0.01, 1.608), on_the_egg(0.05, 1.55, False)])
    bare = np.concatenate([on_the_egg(0, BROW), on_the_egg(0.03, 1.49), on_the_egg(0, 1.43, False), on_the_egg(-0.05, 1.47), [[EGG[0] + 0.014, EAR[0], EAR[1]], [0.3, 0, 1.36]]])
    for line, scalp in HEADS.items():
        assert scalp.depth(hair).min() > 0.5, (line, scalp.depth(hair))
        assert scalp.depth(bare).max() < -0.5, (line, scalp.depth(bare))
    # Nor under the head, where the ways from its middle go down the throat.
    down = np.random.default_rng(2).normal(size=(400, 3)) * (0.35, 0.35, 0.1) - (0, 0, 1)
    assert all(scalp.skin(down)[1].max() < -1 for scalp in HEADS.values())
    # In front it begins where the line says, and it counts in centimetres over the skin.
    heights = np.linspace(BROW, 1.60, 281)
    for line, scalp in HEADS.items():
        depth = scalp.depth(np.concatenate([on_the_egg(0, z) for z in heights]))
        edge = heights[np.argmax(depth > 0)]
        assert abs((edge - EYES[2]) / APART - scalps.LINES[line]["over"][0][1]) < 0.06, (line, (edge - EYES[2]) / APART)
        assert np.diff(depth).min() > -0.02
    # At the temples a receding one goes farther back.
    temple = on_the_egg(0.045, 1.583)
    straight, receding = (HEADS[line].depth(temple)[0] for line in ("straight", "receding"))
    assert straight > 0.5 and receding < straight - 1, (straight, receding)
    # Before the ear a man's sideburn goes down as far as the eyes and ends in a point there, a woman's ends higher; behind it, right before the
    # ear, the skin is bare. (A place at the side: so far on the way from the eyes to the ear, so far over the eyes.)
    head = HEADS["straight"].head
    def beside(share, up):
        y, z = head.eyes[1] + share * (head.ear_front - head.eyes[1]), EYES[2] + up * APART
        x = EGG[0] * np.sqrt(1 - ((y - MIDDLE[1]) / EGG[1]) ** 2 - ((z - MIDDLE[2]) / (EGG[2] if z > MIDDLE[2] else 0.125)) ** 2)
        return np.array([[x, y, z], [-x, y, z]])
    for line, at in (("straight", 0.83), ("receding", 0.87)):
        depth = lambda *place: HEADS[line].depth(beside(*place))
        assert depth(at, 0.12).min() > 0.3 and depth(at, -0.06).min() > 0.2, (line, depth(at, 0.12), depth(at, -0.06))
        assert depth(at, -0.34).max() < -0.2 and depth(1.02, -0.12).max() < -0.1 and depth(0.45, 0.0).max() < -0.2, (line, depth(at, -0.34), depth(1.02, -0.12), depth(0.45, 0.0))
    assert SOFT.depth(beside(0.97, 0.12)).min() > 0 > SOFT.depth(beside(0.74, 0.0)).max() and SOFT.depth(beside(0.94, -0.20)).max() < -0.1, (SOFT.depth(beside(0.97, 0.12)), SOFT.depth(beside(0.74, 0.0)))


def test_a_broad_neck_is_no_ear():
    """Under the ears of a man neck and jaw stand out as well: the ear ends at its lobe all the same, and begins where it did."""
    broad, low = POINTS.copy(), EAR[1] - EAR_HALF[1] - 0.004
    under = 1 - scalps.ramp(low - 0.006, low, POINTS[:, 2])
    broad[:, 0] += np.sign(POINTS[:, 0]) * 0.022 * under * (np.abs(POINTS[:, 0]) > 0.02)
    plain, head = HEADS["straight"].head, scalps.Scalp(broad, FACES, (EYES, UNIT), BROWS, "straight").head
    for one in ("ear_front", "ear_back", "ear_low", "ear_top"):
        assert abs(getattr(head, one) - getattr(plain, one)) < 0.10 * APART, (one, (getattr(head, one) - getattr(plain, one)) / APART)
    assert plain.ear_low - scalps.short.ears(broad, FACES, EYES, UNIT)[3] > 0.15 * APART, "a neck that does not stand out tells nothing"


def test_a_fade_is_bare_below_and_full_above():
    """Shaved hair is told by a share of 0.88 at the most, so that the skin shines through a little, and thins out in grains and not as an even shadow; not shaved it is as full as it was."""
    # (A line up the back of the head: farther aside, where this was looked at before, no place lay under the fade.)
    side = np.concatenate([on_the_egg(0.04, z, False) for z in np.linspace(1.44, 1.59, 451)])
    share, height = scalps.painted(SOFT, side, (0.6, 5.5)), SOFT.on_common(side)
    over = height[:, 2] - 153.3 + 3.5 * scalps.ramp(4, 9, height[:, 1])
    below, above = over < 0.6, over > 5.5
    assert below.sum() > 3 and share[below].max() < 0.01 and above.sum() > 150 and 0.82 < share[above].min() and share[above].max() <= 0.88, share.round(2)
    # From one to the other it grows, but for its grains: each finger's breadth more than the one before.
    way = [share[(over > low) & (over < low + 1)].mean() for low in np.arange(0.6, 5.5)]
    even = np.convolve(share, np.ones(27) / 27, "same")
    grains = np.abs(share - even)[(over > 1.5) & (over < 4.5)]
    assert np.diff(way).min() > 0.03 and 0.01 < grains.mean() < 0.12, (np.round(way, 2), grains.mean())
    assert scalps.painted(SOFT, side)[over > 4.9].min() > 0.9


def held(points, faces):
    """What a closed mesh holds: less than nothing if its faces look inwards. And how many of its sides have no neighbour."""
    a, b, c = (points[faces[:, k]] for k in range(3))
    rows = np.round(np.stack([np.concatenate([a, b, c]), np.concatenate([b, c, a])], axis=1), 5)
    long = np.linalg.norm(rows[:, 0] - rows[:, 1], axis=1) > 1e-4
    sides = {row.tobytes() for row in rows[long] + 0.0}
    return np.einsum("ij,ij->", a, np.cross(b, c)) / 6, sum(row[::-1].copy().tobytes() not in sides for row in rows[long] + 0.0)


def test_what_they_are_made_of_is_closed_and_looks_outwards():
    """The game draws the front of a face only."""
    sheet = scalps.Sheet((60, 40, 30))
    t = np.linspace(0, 1, 9)
    ways = np.stack([np.stack([4 * t, np.sin(3 * t), -9 * t], axis=1), np.stack([-3 * t, 2 * t * t, 6 * t], axis=1)])
    scalps.tubes(sheet, ways, 0.5, 0.4, np.array([[0, 1.0, 0], [0, 1.0, 0]]), 5)
    scalps.ring(sheet, np.array([1.0, 2, 3]), (0.2, 0.4, 1), 2.0, 0.4, (0.5, 0.5))
    scalps.cloud(sheet, np.zeros(3), np.array([[0, 0, 0.0], [1.5, 0, 0], [0, 1.2, 0.4]]), np.array([2.0, 1.4, 1.5]), 8, whole=True)
    for name, points, faces in zip(("tubes", "ring", "cloud"), sheet.points, (sheet.faces[0], sheet.faces[1] - len(sheet.points[0]), sheet.faces[2] - len(sheet.points[0]) - len(sheet.points[1]))):
        volume, open_sides = held(points, faces)
    
        assert volume > 1 and open_sides == 0, (name, volume, open_sides)
        assert held(points, faces[:, ::-1])[0] < 0
    made = sheet.made(SOFT)
    assert made.uv.min() >= 0 and made.uv.max() <= 1 and made.picture.shape == (1024, 1024, 3) and len(made.uv) == 3 * made.triangles


def test_the_lines_are_shares_of_the_head():
    """On a head with a higher skull the edge of the hair is higher by the same share, and eyes farther apart alone do not move it."""
    front = lambda scalp: scalp.head.edge[np.abs(scalp.head.edge[:, 0] - scalp.x0) < 0.004][:, 2].max() - EYES[2]
    high = POINTS.copy()
    high[:, 2] = np.where(high[:, 2] > EYES[2], EYES[2] + 1.15 * (high[:, 2] - EYES[2]), high[:, 2])
    tall = scalps.Scalp(high, FACES, (EYES, UNIT), EYES[2] + 1.15 * (BROWS - EYES[2]), "soft")
    assert abs(front(tall) / front(SOFT) - 1.15) < 0.03, (front(tall), front(SOFT))
    apart = scalps.Scalp(POINTS, FACES, (EYES, 1.1 * UNIT), BROWS, "soft")
    assert abs(front(apart) / front(SOFT) - 1) < 0.02, (front(apart), front(SOFT))


def test_nothing_stands_nearer_than_asked():
    """Strands keep off the skin all along their way."""
    roots = SOFT.sample(60, 2.0)
    assert 40 <= len(roots.points) <= 60 and scalps.nearest(roots.points, roots.points, 2)[1][:, 1].min() > 1.99, len(roots.points)
    ways = SOFT.fall(roots.points, roots.out, 20, 14, flow=SOFT.combed(roots, "middle"), room=0.6)
    far = np.linalg.norm(ways, axis=2)
    skin = SOFT.skin(ways / far[..., None])[0]
    on_head = SOFT.common(ways)[..., 2] > 153
    assert (far - skin)[:, 2:][on_head[:, 2:]].min() > 0.15, (far - skin)[:, 2:][on_head[:, 2:]].min()
    long = np.linalg.norm(np.diff(ways, axis=1), axis=2).sum(axis=1)
    assert np.abs(long - 20).max() < 0.01, long


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
