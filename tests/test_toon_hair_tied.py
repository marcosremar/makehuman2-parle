"""The gathered hair without Blender (`tools/toon_hair_tied.py`): `python tests/test_toon_hair_tied.py`.

What a player would see if it broke: scalp between the rows, a plait with a hole or with strands that do not go under each other, a tail
that hangs in the air or goes into the back, a seam every few centimetres of it. On the made-up head of `toon_egg`, with the body of
`toon_torso` under it: Ivone's plaits, tied on the top of the head, and Fabio's ropes, tied at the nape."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "tools")]
import toon_hair_base as base  # noqa: E402
import toon_hair_curls as curls  # noqa: E402
import toon_hair_short as short  # noqa: E402
import toon_hair_tied as tied  # noqa: E402
from toon_egg import APART, BROW, CROWN, EAR, EAR_HALF, EGG, MIDDLE, fan, inside_out, last_hit, over_the_egg  # noqa: E402
from toon_torso import BEHIND, BODY, JOINTS, off_the_body, thrown_back, whole_person  # noqa: E402

JOINTS = {bone: np.array([0, *place]) for bone, place in zip(("Neck", "Head"), JOINTS)}


def asked():
    """The eyes and the brows of the made-up person, as `grow` takes them."""
    _, _, eyes, apart, brow = whole_person()
    return (eyes, apart), brow


def grow(style, **more):
    points, faces, eyes, apart, brow = whole_person()
    return tied.grow(points, faces, (eyes, apart), brow, style, **more)


# How much further out than that of the made-up person the backs are that the rule is asked about (metres).
BACKS = (-0.12, -0.07, -0.05, -0.03, -0.01, 0.03)
PLAITS, ROPES = tied.PEOPLE["ivone"], tied.PEOPLE["fabio"]
HAIRS = [(PLAITS, grow(PLAITS)), (ROPES, grow(ROPES))]


def points_of(hair, kind):
    return hair.whole.points[np.isin(hair.whole.tag, [number for number, one in enumerate(hair.locks, 1) if one.kind == kind])]


def test_three_strands_change_places():
    turn, beat = np.meshgrid(np.linspace(0, 2 * np.pi, 60, endpoint=False), np.linspace(0, 1, 13))
    far, _ = tied.strands(turn, beat)
    third, _ = tied.strands(turn, beat + 1 / 3)
    assert np.abs(third - np.roll(far, -1, axis=-1)).max() < 1e-9, "a third of a beat on, each is not where the next one was"
    # What it is on the left it is on the right half a beat later, and it is as wide as it is told to be.
    outline = lambda turn, beat: tied.plaited(turn, beat)[0]
    assert np.abs(outline(turn, beat + 0.5) - outline(np.pi - turn, beat)).max() < 1e-9
    assert 0.47 < outline(turn, beat).max() < 0.53
    # Each of them lies on top somewhere.
    assert set(np.unique(far.argmax(axis=-1))) == {0, 1, 2}


def test_a_rope_is_round_and_uneven():
    turn, beat = np.meshgrid(np.linspace(0, 2 * np.pi, 60, endpoint=False), np.linspace(0, tied.BEATS, 97))
    far = tied.roped(turn, beat)[0]
    assert 0.34 < far.min() < 0.44 and 0.48 < far.max() < 0.58, (far.min(), far.max())
    # Thicker here, thinner there, and never as a plait: no strand of it stands out by itself.
    assert 0.03 < np.ptp(far.mean(axis=1)) < 0.12 and np.ptp(far, axis=1).max() < 0.14, (np.ptp(far.mean(axis=1)), np.ptp(far, axis=1).max())
    # The map that is painted from it begins again where it ends.
    assert np.abs(far[0] - far[-1]).max() < 1e-9


def test_a_tube_is_closed_and_faces_out():
    path = np.stack([np.zeros(40), 0.02 * np.sin(np.linspace(0, 2, 40)), np.linspace(0, -0.3, 40)], axis=1)
    for kind, thick in (("plait", (0.0, 0.0085)), ("rope", (0.0095, 0.0125))):
        points, faces, maps, beneath = tied.tube(kind, path, np.tile((0.0, -1.0, 0.0), (40, 1)), np.full(40, 0.02))
        count = {}
        for face in faces:
            for a, b in zip(face, face[1:] + face[:1]):
                count[a, b] = count.get((a, b), 0) + 1
        assert all(times == 1 and count.get((b, a)) == 1 for (a, b), times in count.items()), (kind, "an edge with one face, or turned over")
        corners = points[fan(faces)]
        assert (np.cross(corners[:, 0], corners[:, 1]) * corners[:, 2]).sum() / 6 > 0, (kind, "it shows its inside")
        assert len(maps) == len(faces) == len(beneath)
        # As broad as told; a plait is thinner than that, a rope round.
        side = points[:-2]
        far = np.hypot(*(side[:, 1:] - np.stack([np.interp(side[:, 2], path[::-1, 2], path[::-1, 1]), side[:, 2]], axis=1)).T).max()
        assert 0.018 < np.ptp(side[:, 0]) < 0.0225 and thick[0] <= far < thick[1], (kind, np.ptp(side[:, 0]), far)
        # The ends of a rope are round.
        ends = [np.linalg.norm(points[-2] - path[0]), np.linalg.norm(points[-1] - path[-1])]
        assert max(ends) < 1e-9 if kind == "plait" else min(ends) > 0.15 * 0.02, (kind, ends)


def test_every_face_looks_outwards():
    """The game draws the front of a face only: a plait turned inside out shows the inside of its far wall there."""
    for style, hair in HAIRS:
        middle, whole = hair.head.skull.middle, hair.whole
        assert not inside_out(whole, middle), inside_out(whole, middle)
        # The cover, the stump under the tie, a row, the tie, and of the tail a plait, its brush and the ring round it: each noticed.
        first = [int(whole.piece[whole.tag == number][0]) for number in (1, style["rows"][0] + 1, style["rows"][0] + 2)]
        some = sorted({0, 1, *first, first[-1] + 1, first[-1] + 2})
        faces = [face[::-1] if whole.piece[face[0]] in some else face for face in whole.faces]
        assert inside_out(SimpleNamespace(points=whole.points, piece=whole.piece, faces=faces), middle) == some


def test_no_scalp_shows():
    x, y = np.meshgrid(np.linspace(-2, 2, 33), np.linspace(-2, 2, 33))
    disc = np.stack([x, y], axis=-1).reshape(-1, 2)
    disc = disc[np.linalg.norm(disc, axis=1) < 2.2]
    for style, hair in HAIRS:
        spots = disc[hair.head.within(disc) > 0.05 * APART]
        skull = hair.head.skull
        far = last_hit(skull.middle, skull.way(spots), hair.made.points, fan(hair.made.faces))
        open_at = spots[far < skull.radius(spots)]
        assert len(spots) > 200 and not len(open_at), (style["seed"], len(spots), open_at[:4].round(2))
        # Between the rows one sees the dark cover: a head is not as smooth as this one, and comes through it where it lies too near.
        dark = fan([face for face in hair.whole.faces if hair.whole.piece[face[0]] < 2])
        inner = spots[hair.head.within(spots) > 0.25 * APART]
        over = last_hit(skull.middle, skull.way(inner), hair.whole.points, dark) - skull.radius(inner)
        assert over.min() > 0.035 * APART, (style["seed"], over.min() / APART)


def test_the_rows_run_from_the_edge_to_the_tie():
    for style, hair in HAIRS:
        for number, one in enumerate(hair.locks, 1):
            if one.kind == "row":
                row = hair.whole.points[hair.whole.tag == number]
                assert np.linalg.norm(row - hair.tie.middle, axis=1).min() < 1.1 * hair.tie.ring, (style["seed"], number)
                # It begins at the edge of the hair, on the skin, over an ear as well: a strip of bare cover showed there.
                assert np.abs(hair.head.within(hair.head.skull.disc(row[:8]))).max() < 0.17 * APART and np.abs(over_the_egg(row[:8])).max() < 0.27 * APART, (style["seed"], number)
        # Side by side they leave no more than a furrow at the forehead: gaps there showed as a black strip.
        ways, _, room = tied.swept(hair.head, hair.head.skull, hair.tie, style["rows"][0], 0.07 * APART, 0.13 * APART)
        ahead = (ways[:, 0, 1] < MIDDLE[1]) & (np.abs(ways[:, 0, 0]) < 0.8 * APART)
        assert ahead.sum() > 3 and (room[ahead, 4] < 1.15 * style["rows"][1] * APART).all(), (style["seed"], (room[ahead, 4] / APART).round(2))


def test_ropes_stand_up_over_the_forehead():
    """They come out of the skin, stand up in an arch, and lie on the head again long before the tie; those at the nape do not."""
    way = np.stack([np.zeros(50), np.linspace(0, 0.2, 50), np.zeros(50)], axis=1)
    lift = tied.arched(way, np.tile((0.0, 0.0, 1.0), (50, 1)), 0.02)[:, 2]
    assert lift[0] == 0 and 0.0195 < lift.max() <= 0.02 and 0.12 < lift.argmax() / 49 < 0.22 and np.abs(lift[18:]).max() < 1e-9, lift.round(4)
    plain = grow({key: value for key, value in ROPES.items() if key != "arch"})
    higher = []
    for number in range(1, ROPES["rows"][0] + 1):
        # The first third of each, long before it turns up into the tie.
        two = [row[:len(row) // 3] for row in (hair.whole.points[hair.whole.tag == number] for hair in (HAIRS[1][1], plain))]
        higher.append((two[1][0, 1], (over_the_egg(two[0]).max() - over_the_egg(two[1]).max()) / APART))
    higher = np.array(higher)
    # The two at the middle of the forehead, and those that begin behind the middle of the head.
    ahead, behind = np.argsort(higher[:, 0])[:2], higher[:, 0] > plain.head.skull.middle[1]
    assert behind.sum() > 5 and higher[ahead, 1].min() > 0.6 * ROPES["arch"] and np.abs(higher[behind, 1]).max() < 0.03, higher.round(3)


def test_the_tail_hangs_behind_the_body():
    for (style, hair), top, low in zip(HAIRS, (0.2, None), (1.0, 1.12)):
        tail = points_of(hair, "tail")
        assert over_the_egg(tail[tail[:, 2] > MIDDLE[2]]).min(initial=1) > 0.0 and off_the_body(tail[tail[:, 2] < BODY[0][0]]).min() > 0.0, (style["seed"], over_the_egg(tail).min(), off_the_body(tail).min())
        # From the top of the head it leaves the tie upward, from the nape it does not; it ends at different heights, over the small of the back.
        assert tail[:, 2].max() > hair.tie.middle[2] + top * APART if top else tail[:, 2].max() < hair.tie.middle[2] + 0.45 * APART, style["seed"]
        ends = [hair.whole.points[hair.whole.tag == number][:, 2].min() for number, one in enumerate(hair.locks, 1) if one.kind == "tail"]
        assert len(ends) == len(style["tail"]) and np.ptp(ends) > 0.7 * APART and min(ends) > low, (style["seed"], np.round(ends, 3))
        # It swings on its way down, in to the neck and out again.
        ways = [path for path, *_ in tied.tail(hair.head, hair.ground.raised(0.20 * APART), hair.tie, tied.Back(*whole_person()[:2], low, MIDDLE[2]), style)]
        bent = [np.abs(path[25:] - path[25] - np.linspace(0, 1, len(path) - 25)[:, None] * (path[-1] - path[25])).max() for path in ways]
        kinks = [np.linalg.norm(np.diff(path[25:], 2, axis=0), axis=1).max() for path in ways]
        assert min(bent) > 0.10 * APART and max(kinks) < 0.012 * APART, (style["seed"], np.round(bent, 4), np.round(kinks, 5))
        # Not in the air either: near to the back where it lies over it.
        below = tail[tail[:, 2] < 1.28]
        assert np.median(off_the_body(below)) < 0.9 * APART, (style["seed"], np.median(off_the_body(below)))


def test_the_face_and_the_ears_are_free():
    for style, hair in HAIRS:
        points = hair.made.points
        ahead = points[points[:, 1] < MIDDLE[1]]
        assert not ((ahead[:, 2] < BROW + 0.25 * APART) & (np.abs(ahead[:, 0]) < 0.85 * APART)).any(), style["seed"]
        in_the_ear = (np.linalg.norm((points[:, 1:] - EAR) / (EAR_HALF * 0.75), axis=1) < 1) & (over_the_egg(points) > 0.002) & (over_the_egg(points) < 0.03)
        assert not in_the_ear.any(), (style["seed"], in_the_ear.sum())


def test_nobody_looks_through_the_tie():
    """The rows leave the head for the tie: from every side there is something dark behind the gaps between them."""
    around = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for style, hair in HAIRS:
        points, faces, tie = hair.made.points, fan(hair.made.faces), hair.tie
        aside = np.array([1.0, 0, 0])
        other = np.cross(tie.way, aside)
        # Where the rows go in, inside of all of them, up to the middle of the tie.
        ways = tied.swept(hair.head, hair.ground, tie, style["rows"][0], *(high * APART for high in style["rows"][2:]))[0]
        for share in (0.90, 0.95, 1.0):
            spot = ways[:, round(share * 35)].mean(axis=0)
            far = last_hit(spot, np.cos(around)[:, None] * aside + np.sin(around)[:, None] * other, points, faces)
            assert (far > 0).all(), (style["seed"], share, np.flatnonzero(far <= 0))
        # Nor behind the stump, from one side through to the other, where the rows stand off the head on their way into the tie.
        pick = lambda *kinds: faces[np.array([True] + [one.kind in kinds for one in hair.locks])[hair.made.tag][faces[:, 0]]]
        rows, faces = pick("row"), pick("row", "tie")
        across, along = np.meshgrid(np.linspace(-1.4, 1.4, 17), np.linspace(-1.2, 0.2, 9))
        spots = tie.middle + (across.ravel()[:, None] * other + along.ravel()[:, None] * tie.way) * tie.ring
        outward = lambda spot: base.unit(spot - hair.head.skull.middle)[None]
        spots = np.array([spot for spot in spots if over_the_egg(spot[None])[0] > 0.002 and last_hit(spot, outward(spot), points, rows)[0] > 0])
        for side in (aside, -aside):
            far = np.array([last_hit(spot, side[None], points, faces)[0] for spot in spots])
            assert len(spots) > 12 and (far > 0).all(), (style["seed"], side, int((far <= 0).sum()), "of", len(spots))


def test_the_tail_trails_a_little():
    """What lies on the head goes with the skin under it, the tie with the head, and the tail is held back by the neck more and more."""
    for style, hair in HAIRS:
        count = len(hair.made.points)
        hangs = np.array([False] + [one.kind == "tail" for one in hair.locks])[hair.made.tag]
        found = tied.shares(hair, {"Head": np.full(count, 0.8), "Neck": np.full(count, 0.2) - 0.1 * hangs, "Spine2": 0.1 * hangs}, JOINTS)
        total = sum(found.values())
        assert set(found) == {"Head", "Neck"} and np.abs(total - 1).max() < 1e-9
        kind = np.array(["cover"] + [one.kind for one in hair.locks])[hair.made.tag]
        assert np.allclose(found["Neck"][kind == "row"], 0.2) and found["Neck"][kind == "tie"].max() < 0.01, (style["seed"], found["Neck"][kind == "tie"].max())
        tail = kind == "tail"
        neck = found["Neck"][tail][np.argsort(-hair.made.points[tail][:, 2])]
        assert neck[:50].max() < 0.01 and tied.NECK[0] - 0.01 < neck.max() <= tied.NECK[1] and (np.diff(neck) > -1e-9).all(), (style["seed"], neck[:50].max(), neck.max())


def test_the_tail_stays_out_of_the_back_when_the_head_goes_back():
    """Somebody who laughs throws the head far back: the neck by half of that. The tail hangs then behind the back and not in it."""
    for style, hair in HAIRS:
        count = len(hair.made.points)
        found = tied.shares(hair, {"Head": np.ones(count)}, JOINTS)
        tail = np.array([False] + [one.kind == "tail" for one in hair.locks])[hair.made.tag]
        bent = thrown_back(hair.made.points[tail], found["Neck"][tail])
        deep = off_the_body(bent[bent[:, 2] < BODY[2][0]]).min()
        assert deep > -0.010, f"{style['seed']}: {-1000 * deep:.0f} mm in the back"


def laughs(hair):
    """How much the end of the tail follows the neck, and how far its nearest points are off the back when somebody laughs (distances of the
    eyes; below 0 in it)."""
    points, tail = hair.made.points, np.array([False] + [one.kind == "tail" for one in hair.locks])[hair.made.tag]
    neck = tied.shares(hair, {"Head": np.ones(len(points))}, JOINTS)["Neck"][tail]
    there = thrown_back(points[tail], neck)
    there = there[there[:, 2] < JOINTS["Neck"][2]]
    return round(float(neck.max()), 2), np.quantile(there[:, 1] - hair.back.at(there), 0.01) / APART


def test_the_back_says_how_much_the_neck_holds():
    """Nobody writes that number down: a round back that comes far out behind the neck needs a tail that follows the neck, and behind a
    straight one that would stand off in the air when the head goes back. The same hair before backs that are further and further out."""
    for style, hair in HAIRS:
        points, faces, *_ = whole_person()
        found = []
        for further in BACKS:
            moved = points + np.array([0, further, 0]) * base.smooth_step(BODY[1][0] - points[:, 2:], 0.0, 0.08)
            found.append(laughs(SimpleNamespace(**{**vars(hair), "back": tied.Back(moved, faces, hair.back.low, MIDDLE[2])})))
        most, off = zip(*found)
        assert (np.diff(most) >= 0).all() and most[0] == tied.NECK[0] and most[-1] == tied.NECK[1], (style["seed"], found)
        # Where the rule is free to choose, the tail comes down on the back: not in it, and not a hand's breadth off.
        free = [far for share, far in found if tied.NECK[0] < share < tied.NECK[1]]
        assert len(free) > 2 and min(free) > -0.02 and max(free) < 0.15, (style["seed"], found)


def test_the_back_of_who_is_dressed():
    """Under a top the skin is cut away: the tail hangs behind the top all the same, and as it would behind the skin that was there."""
    points, faces, *_ = whole_person()
    under = (points[faces][:, :, 2] < BODY[0][0] + 0.001).all(axis=1)
    cut = faces[~under]
    top = points + 0.004 * base.unit((points - (0, BEHIND, 0)) * (1, 1, 0))
    hair = tied.grow(points, cut, *asked(), ROPES, trunk=(np.concatenate([points, top]), np.concatenate([cut, faces[under] + len(points)])))
    most, off = laughs(hair)
    bare = laughs(HAIRS[1][1])
    tail = points_of(hair, "tail")
    # The top is a little further out than the skin.
    assert abs(most - bare[0]) < 0.08 and off > bare[1] - 0.08 and off_the_body(tail[tail[:, 2] < BODY[0][0]]).min() > 0.003, (most, off, bare)


def test_it_is_not_heavy():
    """And not because the limit cut away what shows."""
    for style, hair in HAIRS:
        assert 9000 < hair.made.triangles <= short.TRIANGLES_MOST and not curls.short_of(hair.made), (style["seed"], hair.made.triangles)
        assert hair.made.points[:, 2].max() < CROWN + 1.6 * APART, (style["seed"], (hair.made.points[:, 2].max() - CROWN) / APART)
        assert hair.made.uv[:, 0].min() >= 0 and hair.made.uv[:, 0].max() <= 1 and len(hair.made.uv) == sum(len(face) for face in hair.made.faces)


def test_the_maps():
    for style, _ in HAIRS:
        colour, normal = tied.maps(style, 512)
        assert colour.shape == normal.shape == (512, 512, 3) and colour.min() >= 0 and colour.max() <= 1
        assert np.abs(np.linalg.norm(normal * 2 - 1, axis=2) - 1).max() < 1e-3
        edges = np.round(base.Mass.sides(tied.strips(style)[1]) * 512).astype(int)
        tubes, tie = slice(*edges[[tied.PLAITS, tied.PLAITS + 1]]), slice(*edges[[tied.CLOTH - 1, tied.CLOTH]])
        # A plait is longer than its strip: the strip goes on at the bottom where it left off at the top.
        step = np.abs(np.diff(colour[:, tubes], axis=0)).mean()
        assert np.abs(colour[0, tubes] - colour[-1, tubes]).mean() < 4 * step, (style["seed"], np.abs(colour[0, tubes] - colour[-1, tubes]).mean(), step)
        # The strands of a plait go under one another: dark lines on a lighter ground. A rope has none.
        light = colour[:, tubes].mean(axis=2)
        dark = np.percentile(light, 5) / np.percentile(light, 80)
        assert dark < 0.55 if style is PLAITS else dark > 0.60, (style["seed"], dark)
        assert np.abs(colour[:, tie].mean(axis=(0, 1)) - style["band"]).max() < 0.08
        # Whatever lies beside the tie on the map, also over its edge, is no plait: from afar the two would run together.
        assert tied.PLAITS == 0 and tied.CLOTH == -1 and len(style["tones"]) >= 2


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_hair_tied: ok")
