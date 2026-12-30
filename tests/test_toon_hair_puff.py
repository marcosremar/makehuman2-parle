"""Smooth hair with a curly tail (`tools/toon_hair_puff.py`), without Blender: `python tests/test_toon_hair_puff.py`.

What a player would see if it broke: scalp between the locks, a tail one looks into, curls in the neck or in the back, and with a cap on
hair that comes through the cloth and not out of its opening. On the made-up head of `toon_egg`, with the body of `toon_torso` under it."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "tools")]
import toon_hair_base as base  # noqa: E402
import toon_hair_curls as curls  # noqa: E402
import toon_hair_puff as puff  # noqa: E402
import toon_hair_short as short  # noqa: E402
import toon_hair_tied as tied  # noqa: E402
from test_toon_hair_cuts import LOOSE, RIM, bare, cap, under_the_cap  # noqa: E402
from toon_egg import APART, BROW, CROWN, EAR, EAR_HALF, EGG, MIDDLE, fan, inside_out, last_hit, over_the_egg  # noqa: E402
from toon_torso import BODY, JOINTS, off_the_body, whole_person  # noqa: E402

# The opening of the made-up cap, over the strap behind: how high over the middle of the head it begins and ends, and half its breadth.
LOW, HIGH, HALF = 0.046, 0.082, 0.036


def cap_with_an_opening():
    """The cap of `test_toon_hair_cuts` with a hole behind, and the hole as `toon_worn.opening_of` tells of it."""
    points, faces = cap(48, 120)
    middle = points[faces].mean(axis=1) - MIDDLE
    faces = faces[~((middle[:, 1] > 0) & (np.abs(middle[:, 0]) < HALF) & (middle[:, 2] > LOW) & (middle[:, 2] < HIGH))]
    high, half = (LOW + HIGH) / 2, LOOSE * EGG
    spot = np.array([0, half[1] * np.sqrt(1 - (high / half[2]) ** 2), high])
    return (points, faces), SimpleNamespace(middle=MIDDLE + spot, out=base.unit(spot / half ** 2), wide=HALF, tall=(HIGH - LOW) / 2)


def grow(name, **more):
    points, faces, eyes, apart, brow = whole_person()
    return puff.grow(points, faces, (eyes, apart), brow, puff.PEOPLE[name], **more)


CAP, OPENING = cap_with_an_opening()
HAIR = {"juliana": grow("juliana"), "renata": grow("renata"), "bia": grow("bia", hat=CAP, opening=OPENING)}


def points_of(hair, kind):
    return hair.whole.points[np.isin(hair.whole.tag, [number for number, one in enumerate(hair.locks, 1) if one.kind == kind])]


def in_the_opening(points):
    """Which points lie in a direction in which the cap is open."""
    away = points - MIDDLE
    there = away / np.linalg.norm(away / (LOOSE * EGG), axis=1)[:, None]
    return (there[:, 1] > 0) & (np.abs(there[:, 0]) < HALF) & (there[:, 2] > LOW) & (there[:, 2] < HIGH)


def test_no_scalp_shows():
    for name in ("juliana", "renata"):
        looked, spots = bare(HAIR[name])
        assert looked > 200 and not len(spots), f"{name}: scalp at {np.round(spots[:3], 2).tolist()}, {len(spots)} of {looked}"
    # Out of a cap, and through its opening as well.
    looked, spots = bare(HAIR["bia"], lambda ways: under_the_cap(MIDDLE + ways) & ~in_the_opening(MIDDLE + ways))
    assert looked > 40 and not len(spots), f"bia: scalp at {np.round(spots[:3], 2).tolist()}, {len(spots)} of {looked}"


def test_every_face_looks_outwards():
    for name, hair in HAIR.items():
        middle, whole = hair.head.skull.middle, hair.whole
        assert not inside_out(whole, middle), (name, inside_out(whole, middle))
        # The cover, the inside of the tail, a row, the tie and a curl: each noticed.
        first = [int(whole.piece[whole.tag == 1 + next(k for k, one in enumerate(hair.locks) if one.kind == kind)][0]) for kind in ("row", "tie", "curl")]
        some = sorted({0, 1, *first})
        turned = SimpleNamespace(points=whole.points, piece=whole.piece, faces=[face[::-1] if whole.piece[face[0]] in some else face for face in whole.faces])
        assert inside_out(turned, middle) == some, name


def test_the_face_and_the_ears_are_free():
    for name, hair in HAIR.items():
        points = hair.made.points
        ahead = points[points[:, 1] < MIDDLE[1]]
        assert not ((ahead[:, 2] < BROW + 0.25 * APART) & (np.abs(ahead[:, 0]) < 0.85 * APART)).any(), f"{name}: hair before the face"
        in_the_ear = (np.linalg.norm((points[:, 1:] - EAR) / (EAR_HALF * 0.75), axis=1) < 1) & (over_the_egg(points) > 0.002) & (over_the_egg(points) < 0.03)
        assert not in_the_ear.any(), (name, in_the_ear.sum())


def test_the_tail_hangs_from_the_tie():
    for name, hair in HAIR.items():
        tail, tie = points_of(hair, "curl"), hair.tie
        # Out of the head, the neck and the back, and near to them.
        beside = tail[tail[:, 2] > BODY[0][0] + 0.03]
        below = tail[tail[:, 2] < BODY[0][0]]
        assert over_the_egg(beside).min() > 0 and off_the_body(below).min(initial=1) > 0, (name, over_the_egg(beside).min(), off_the_body(below).min(initial=1))
        long, wide = (tie.middle[2] - tail[:, 2].min()) / APART, np.abs(tail[:, 0]).max() / APART
        asked, broad = hair.style["tail"][0], max(far for _, far in hair.style["round"])
        assert 0.55 * asked < long < 1.25 * asked and 0.9 * broad < wide < 1.6 * broad, (name, long, wide)
        # It begins in the ring, so that no light comes between the two.
        assert np.linalg.norm(hair.tail.path - tie.middle, axis=1).min() < 0.2 * tie.ring, name


def test_one_does_not_look_into_the_tail():
    """Curls all round it, and what is dark behind them only between two."""
    turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for name, hair in HAIR.items():
        points, faces = hair.made.points, fan(hair.made.faces)
        kind = np.array(["dark"] + [one.kind for one in hair.locks])[hair.made.tag][faces[:, 0]]
        shown = []
        for x in (0.25, 0.40, 0.55, 0.70, 0.85):
            start = hair.tail.at(np.array([x]), np.zeros(1), 0.0)[0][0]
            ways = hair.tail.at(np.full(24, x), turn)[0] - start
            ways = ways[np.linalg.norm(start + ways - hair.head.skull.middle, axis=1) > hair.ground.radius(hair.head.skull.disc(start + ways)) + 0.25 * APART]
            ways = base.unit(ways)
            far = {what: last_hit(start, ways, points, faces[kind == what]) for what in ("dark", "curl")}
            assert (np.maximum(far["dark"], far["curl"]) > 0).all(), (name, x, "open")
            shown.append(far["curl"] > far["dark"])
        shown = np.concatenate(shown)
        assert len(shown) > 60 and shown.mean() > 0.85, (name, shown.mean())


def test_nobody_looks_through_the_tie():
    """The tie stands off the head a little: what comes out of it fills it, and no sky shows between the two from the side."""
    for name, hair in HAIR.items():
        points, faces, tie = hair.made.points, fan(hair.made.faces), hair.tie
        aside = np.array([1.0, 0, 0])
        other, foot = np.cross(tie.way, aside), (tie.middle - hair.ground.at(tie.spot[None])[0]) @ tie.way
        across, along = np.meshgrid(np.linspace(-0.95, 0.95, 9), np.linspace(0, 1, 5))
        spots = tie.middle + across.ravel()[:, None] * other * tie.ring - along.ravel()[:, None] * tie.way * foot
        far = np.array([[last_hit(spot, side[None], points, faces)[0] for side in (aside, -aside)] for spot in spots])
        assert (far > 0).all(), (name, np.argwhere(far <= 0).tolist())


def test_all_of_it_goes_into_the_tie():
    for name, hair in HAIR.items():
        ends = [np.linalg.norm(hair.whole.points[hair.whole.tag == number] - hair.tie.middle, axis=1).min() / hair.tie.ring for number, one in enumerate(hair.locks, 1) if one.kind == "row"]
        assert len(ends) > 10 and max(ends) < 1.6, (name, np.round(ends, 2))


def test_it_comes_out_of_the_opening_of_a_cap():
    hair = HAIR["bia"]
    assert np.linalg.norm(hair.tie.middle - OPENING.middle) < OPENING.tall and hair.tie.ring < OPENING.tall, "the tie is not in the opening"
    for kind, spare in (("row", 0.0), ("curl", 0.0)):
        points = points_of(hair, kind)
        points = points[under_the_cap(points) & ~in_the_opening(points)]
        out = np.linalg.norm((points - MIDDLE) / (LOOSE * EGG), axis=1)
        # What lies on the head is under the cloth, what hangs over it.
        assert len(points) > 20 and (out.max() < 1 if kind == "row" else out.min() > 1), (kind, len(points), out.min(), out.max())


def test_a_scarf_has_a_knot():
    middle = HAIR["juliana"].tie.middle
    knot = [points_of(HAIR[name], "tie") for name in ("juliana", "renata")]
    assert np.ptp(knot[0][:, 0]) > 1.5 * np.ptp(knot[1][:, 0]), "no ends hang out of the knot"
    # One to each side, about as far.
    left, right = knot[0][:, 0].max() - middle[0], middle[0] - knot[0][:, 0].min()
    assert 0.6 < left / right < 1.6 and over_the_egg(knot[0]).min() > -0.002, (left, right, over_the_egg(knot[0]).min())


def test_it_is_not_heavy():
    for name, hair in HAIR.items():
        assert 6000 < hair.made.triangles <= short.TRIANGLES_MOST and not curls.short_of(hair.made), (name, hair.made.triangles)
        assert (points_of(hair, "row")[:, 2].max() - CROWN) / APART < 0.5, name


def test_the_tail_trails_a_little():
    for name, hair in HAIR.items():
        count = len(hair.made.points)
        found = tied.shares(hair, {"Head": np.full(count, 0.8), "Neck": np.full(count, 0.2)}, {bone: np.array([0, *place]) for bone, place in zip(("Neck", "Head"), JOINTS)})
        kind = np.where(np.isin(hair.made.piece, hair.inner), "inner", np.array(["row"] + [one.kind for one in hair.locks])[hair.made.tag])
        assert np.abs(sum(found.values()) - 1).max() < 1e-9 and np.allclose(found["Neck"][kind == "row"], 0.2), name
        order = np.flatnonzero(kind == "curl")[np.argsort(-hair.made.points[kind == "curl"][:, 2])]
        neck, high = found["Neck"][order], hair.made.points[order, 2]
        assert neck[:50].max() < 0.01 and neck.max() > 0.2, (name, neck[:50].max(), neck.max())
        # The dark inside goes where the curls round it go: held otherwise it slips out from under them when the head goes back.
        inner = kind == "inner"
        apart = np.abs(found["Neck"][inner] - np.interp(-hair.made.points[inner, 2], -high, neck)).max()
        assert inner.sum() > 100 and apart < 0.05, (name, inner.sum(), apart)


def test_the_maps():
    for name, style in puff.PEOPLE.items():
        colour, normal = puff.maps(style, 256)
        assert colour.shape == normal.shape == (256, 256, 3) and colour.min() >= 0 and colour.max() <= 1, name
        edges = np.round(base.Mass.sides(puff.strips(style)[1]) * 256).astype(int)
        assert np.abs(colour[:, edges[-2]:edges[-1]].mean(axis=(0, 1)) - style["band"]).max() < 0.08, name


def test_the_same_every_time():
    assert np.array_equal(grow("juliana").made.points, HAIR["juliana"].made.points)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_hair_puff: ok")
