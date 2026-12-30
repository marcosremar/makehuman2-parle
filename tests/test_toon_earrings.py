"""What is on the ears, without Blender (`tools/toon_jewels.py`): `python tests/test_toon_earrings.py`.

What one would see: a hoop that misses the lobe, cuts into the jaw or is a line from the front, a stud that floats beside its ear, gold with stripes. All of
it hangs on the egg with two ears of `toon_egg`: the studs and hoops of the cast, and what the table of the people of Rio tells of theirs."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "tools")]
import toon_jewels as jewels  # noqa: E402
import toon_worn as worn  # noqa: E402
from toon_egg import person  # noqa: E402

HEAD = person(1.0)
FACE = worn.Face(HEAD[0], HEAD[1], HEAD[2], HEAD[3], HEAD[0][:3], HEAD[0][:3], HEAD[2] + (0, -0.03, -0.05))
ON_EARS = {kind: jewels.KINDS[kind][0](FACE, style) for kind, style in (("pearls", jewels.PEARLS), ("hoops", jewels.HOOPS))}
# And what the people of Rio have in the ears, as the table of them tells it.
CM = worn.table_cm(SimpleNamespace(head=0.235, unit=HEAD[3]))
OF_RIO = {name: jewels.of_rio(told, CM)[0] for name, told in (
    ("big rings", {"hoops": {"size": 2.0, "colour": (236, 184, 72)}}), ("small rings", {"hoops": {"size": 1.0, "colour": (236, 184, 72)}}),
    ("white studs", {"studs": {"colour": (244, 240, 232)}}), ("gold studs", {"studs": {"colour": (236, 184, 72)}}))}
RIO = {name: jewels.KINDS[style["kind"]][0](FACE, style) for name, style in OF_RIO.items()}
MADE = {**ON_EARS, **RIO}


def fan(faces):
    return np.array([(face[0], face[k], face[k + 1]) for face in faces for k in range(1, len(face) - 1)])


def test_every_piece_is_closed_and_looks_outwards():
    for name, made in MADE.items():
        sides = [side for face in made.faces for side in zip(face, face[1:] + face[:1])]
        assert len(set(sides)) == len(sides) and {(b, a) for a, b in sides} == set(sides), f"{name}: a hole in it"
        triangles = fan(made.faces)
        for piece in range(made.piece.max() + 1):
            own = made.points[triangles[made.piece[triangles[:, 0]] == piece]]
            a, b, c = np.moveaxis(own - own.mean(axis=(0, 1)), 1, 0)
            assert (a * np.cross(b, c)).sum() > 0, f"{name}: piece {piece} looks inwards"


def test_they_stay_within_what_they_may_cost():
    for name, made in MADE.items():
        kind = name if name in ON_EARS else OF_RIO[name]["kind"]
        assert made.triangles == sum(len(face) - 2 for face in made.faces) <= jewels.TRIANGLES_MOST[kind] <= 2000, (name, made.triangles)


def test_everybody_wears_something_there_is():
    for name, style in jewels.JEWELS.items():
        assert style["kind"] in jewels.KINDS and set(jewels.KINDS) == set(jewels.NAMES) == set(jewels.OLD) == set(jewels.TRIANGLES_MOST), name


def test_studs_and_hoops_hang_on_the_lobes():
    ear = FACE.points[FACE.ear]
    low, tall = ear[:, 2].min(), np.ptp(ear[:, 2])
    skin = jewels.Surface(FACE.points, FACE.faces)
    seen = lambda points: (points - FACE.middle) / FACE.apart
    for hand in (1, -1):
        place, out = jewels.lobe(FACE, hand)
        assert low + 0.03 * tall < place[2] < low + 0.12 * tall and hand * place[0] > 0 and hand * out[0] > 0.6 and FACE.ear_front < place[1] < FACE.ear_back, (hand, place, out)
        assert abs(skin.nearest(place[None])[2][0]) < 1e-6
    assert np.allclose(*(jewels.lobe(FACE, hand)[0][1:] for hand in (1, -1))), "one hangs lower than the other"
    # On the people of Rio a stud sits on the face of the lobe, before where a ring goes through, with skin all round it.
    for name in ("white studs", "gold studs"):
        stud, ring = (seen(RIO[kind].at) for kind in (name, "big rings"))
        front = ear[ear[:, 2] < low + 0.20 * tall, 1].min()
        assert (front + 0.03 < stud[:, 1]).all() and (stud[:, 1] < ring[:, 1] - 0.03).all(), (name, front, stud, ring)
    for kind, made in ON_EARS.items():
        for number, hand in enumerate((1, -1)):
            own, at = seen(made.points[made.of == number]), seen(made.at[number])
            _, _, far, _, _ = skin.nearest(own)
            assert (hand * own[:, 0] > 0).all() and far.min() < 0 < far.max(), f"{kind}: it does not hold on to the ear"
            free = own[:, 2] < at[2] - 0.2 if kind == "hoops" else (own - at) @ jewels.lobe(FACE, hand)[1] > 0.4 * jewels.PEARLS["size"]
            assert free.sum() > 8 and far[free].min() > 0, f"{kind}: {far[free].min():.3f} in the skin beside the ear"
        left, right = (seen(made.points[made.of == number]) for number in (0, 1))
        assert np.allclose(np.ptp(left, axis=0), np.ptp(right, axis=0), atol=0.02), kind


def beside_a_wall(gap):
    """The head with a wall that looks outwards beside each lobe, from a little under it, so far in from it as a jaw may be; and where the walls are."""
    near, start, corners = copy.copy(FACE), len(FACE.points), []
    for hand in (1, -1):
        x, y, z = jewels.lobe(FACE, hand)[0] - (hand * gap, 0, 0)
        corners += [(x, y + across, z + up) for across, up in ((-1, -0.12), (1, -0.12), (1, -1), (-1, -1))[::-hand]]
    near.points = np.concatenate([FACE.points, corners])
    near.faces = np.concatenate([FACE.faces, [(start + k, start + k + a, start + k + b) for k in (0, 4) for a, b in ((1, 2), (2, 3))]])
    near.ear = np.concatenate([FACE.ear, np.zeros(8, bool)])
    return near, (corners[0][0], corners[4][0])


COUNTED = lambda points: (points - FACE.middle) / FACE.apart


def test_an_ear_is_known_by_its_place_on_the_map():
    """The points of both ears, and none of the cheek under them; on a map that has something else there nothing is said."""
    from toon_body import EAR_REACH, EARS

    dice, ears = np.random.default_rng(3), FACE.ear
    spots = np.full((len(FACE.points), 2), np.inf)
    spots[~ears] = (0.3, 0.5) + 0.2 * dice.uniform(-1, 1, ((~ears).sum(), 2))
    side = (FACE.points[ears, 0] < 0).astype(int)
    turn = dice.uniform(0, 2 * np.pi, ears.sum())
    spots[ears] = np.array(EARS)[side] + (0.95 * EAR_REACH * np.sqrt(dice.uniform(0, 1, ears.sum())) * (np.cos(turn), np.sin(turn))).T
    assert (jewels.ear_by_map(spots, FACE.points) == ears).all()
    assert jewels.ear_by_map(np.full_like(spots, 0.3), FACE.points) is None
    # The middle of the face has come to lie where the ears should.
    assert jewels.ear_by_map(np.where(ears[:, None], (0.3, 0.5), EARS[0]), FACE.points) is None


def test_a_hoop_turns_out_of_the_way_of_the_neck():
    """The ears of the pilot's bodies lie closer to the head than those of the cast: a hoop turned as far as on those went into the jaw."""
    near, walls = beside_a_wall(0.09)
    free, held = ON_EARS["hoops"], jewels.hoops(near, jewels.HOOPS)
    for number, hand in enumerate((1, -1)):
        one, other = (COUNTED(made.points[made.of == number]) for made in (free, held))
        assert np.ptp(one[:, 0]) > 1.6 * np.ptp(other[:, 0]), "turned out of the way it is narrower from the front"
        under = other[other[:, 2] < COUNTED(held.at[number])[2] - 0.2]
        room = (hand * (under[:, 0] - walls[number])).min()
        assert jewels.HOOPS["room"] - 0.005 < room < jewels.HOOPS["room"] + 0.03, f"it turns as far as it has to, and no further: {room:.3f}"
        assert abs(one[:, 2].min() - other[:, 2].min()) < 1e-6, "it hangs no lower for that"


def test_a_ring_of_rio_leans_on_the_jaw_and_stays_open():
    """From the front and from between one sees a ring, and not a line, wherever the jaw is; and it still goes through the lobe."""
    style = OF_RIO["big rings"]
    radius = style["size"]
    near, walls = beside_a_wall(0.20)
    leaning = jewels.hoops(near, style)
    for number, hand in enumerate((1, -1)):
        ring, at = COUNTED(leaning.points[leaning.of == number]), COUNTED(leaning.at[number])
        across = np.linalg.norm(ring[:, None] - ring[None], axis=2).max()
        assert np.isclose(across, 2 * (radius + style["thick"]), rtol=0.03), f"it is as big as it is told: {across:.3f}"
        for way in (0, 38):
            aside = np.array([hand * np.cos(np.radians(way)), np.sin(np.radians(way)), 0])
            assert np.ptp(ring @ aside) > 0.42 * across, f"seen {way} degrees from the front it is a line"
        assert (hand * (ring[ring[:, 2] < at[2] - 0.12, 0] - walls[number])).min() > style["room"] - 0.006, "it goes into the jaw"
        assert np.linalg.norm(ring - at, axis=1).min() < 2 * style["thick"], "it does not hang from the lobe"
    # It leans; with nothing in the way, beside a head half as broad between the same ears, it hangs straight.
    hand_side = lambda made, number: COUNTED(made.points[made.of == number])
    middle = lambda made: hand_side(made, 0).mean(axis=0) - COUNTED(made.at[0])
    slim = copy.copy(FACE)
    slim.points = np.where(FACE.ear[:, None], FACE.points, FACE.points * (0.5, 1, 1))
    straight = jewels.hoops(slim, style)
    assert "swung" not in straight.found and middle(leaning)[0] > middle(straight)[0] + 0.08, (straight.found, middle(leaning), middle(straight))
    # The nearer the jaw the less it looks to the front: from there it is narrower and narrower.
    wide = [np.ptp(hand_side(jewels.hoops(beside_a_wall(gap)[0], style), 0)[:, 0]) for gap in (0.60, 0.20, 0.10, 0.05)]
    assert (np.diff(wide) < 1e-6).all() and wide[-1] < 0.8 * wide[0], np.round(wide, 3)


def test_the_skin_about_a_lobe_is_enough_for_a_ring():
    """All of the head is ten times as slow to ask, and says the same."""
    skin = jewels.Surface(FACE.points, FACE.faces)
    for name in ("big rings", "small rings"):
        size, thick = OF_RIO[name]["size"], OF_RIO[name]["thick"]
        for number, hand in enumerate((1, -1)):
            ring, part = COUNTED(RIO[name].points[RIO[name].of == number]), jewels.round_about(FACE, jewels.lobe(FACE, hand)[0], 4 * size + thick)
            assert 4 * len(part.faces) < 3 * len(skin.faces) and all(np.allclose(one, other) for one, other in zip(part.nearest(ring)[:3], skin.nearest(ring)[:3])), (name, hand)


def test_studs_have_the_colours_they_are_told():
    assert jewels.of_rio({}, CM) == [] == jewels.of_rio({"glasses": {"shape": "round", "colour": (0, 0, 0)}}, CM)
    for name, told in (("white studs", (244, 240, 232)), ("gold studs", (236, 184, 72)), ("big rings", (236, 184, 72))):
        style = OF_RIO[name]
        colour = 255 * np.median(jewels.KINDS[style["kind"]][1](RIO[name], style).reshape(-1, 3), axis=0)
        assert np.abs(colour - told).max() < 45, (name, colour)
    assert np.isclose(OF_RIO["big rings"]["size"], 2 * OF_RIO["small rings"]["size"])


def test_a_bigger_head_wears_bigger_ones():
    big = worn.Face(HEAD[0] * 1.2, HEAD[1], HEAD[2] * 1.2, HEAD[3] * 1.2, HEAD[0][:3], HEAD[0][:3], HEAD[2] * 1.2)
    for kind, style in (("pearls", jewels.PEARLS), ("hoops", jewels.HOOPS)):
        assert np.allclose(np.ptp(jewels.KINDS[kind][0](big, style).points, axis=0), 1.2 * np.ptp(ON_EARS[kind].points, axis=0), atol=2e-4), kind


def test_their_maps_are_small_and_a_pearl_is_light_from_above():
    for kind, style in (("pearls", jewels.PEARLS), ("hoops", jewels.HOOPS)):
        picture = jewels.KINDS[kind][1](MADE[kind], style)
        assert picture.shape == (128, 128, 3) and 0 <= picture.min() and picture.max() <= 1, kind
        rows = picture.mean(axis=(1, 2))
        assert kind == "hoops" or rows[-8:].mean() > rows[:40].mean() + 0.05 and picture.min() > 0.6, (kind, rows[-8:].mean(), rows[:40].mean())


def test_the_gold_of_rio_has_no_stripes():
    """The small hoops of the cast are twisted; on a ring as big as those of Rio the light that runs round it looked like stripes."""
    for name in ("big rings", "small rings"):
        picture = jewels.gold_map(RIO[name], OF_RIO[name])
        assert np.ptp(picture, axis=1).max() < 1e-9 and np.ptp(picture) < 1 and np.ptp(picture, axis=0).max() < 0.2, name
    assert np.ptp(jewels.gold_map(ON_EARS["hoops"], jewels.HOOPS), axis=1).max() > 0.2


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_earrings: ok")
