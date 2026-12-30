"""The hair of sculpted locks without Blender (`tools/toon_hair_locks.py`, `tools/toon_hair_base.py`): `python tests/test_toon_hair_locks.py`.

What a player would see at once if it broke: the scalp through the hair, hair across an eye or out of the forehead, a lock left open
at its back, tips in the shoulders. It is grown here on a made-up head whose measures are written down, and on the same head made
bigger, as the body step of the pilot leaves it."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "tools")]
import toon_hair_base as base  # noqa: E402
import toon_egg  # noqa: E402
import toon_hair_locks as locks  # noqa: E402
import toon_torso  # noqa: E402
from toon_egg import fingerprint, inside_out  # noqa: E402

# A skull (an egg of these half axes), its middle, a neck and shoulders, near those of the cast.
SKULL, MIDDLE = np.array([0.080, 0.094, 0.098]), np.array([0.0, -0.054, 1.395])
CHIN, CROWN, EYE = 1.265, 1.493, np.array([0.0, -0.117, 1.375])
STYLE = locks.PEOPLE["lucia"]


def tube(rings, across=36):
    """A closed skin through `rings` of (middle x y z, half width, half depth): points and triangles."""
    turn = np.arange(across) * 2 * np.pi / across
    points = np.concatenate([np.stack([x + wide * np.sin(turn), y - deep * np.cos(turn), np.full(across, z)], axis=1) for (x, y, z), wide, deep in rings])
    faces = []
    for row in range(len(rings) - 1):
        for k in range(across):
            a, b = row * across + k, row * across + (k + 1) % across
            faces += [(a, b, b + across), (a, b + across, a + across)]
    return points, np.array(faces)


def person(times=1.0):
    """The points and triangles of the head, neck and shoulders, and its marks, `times` as big about the base of the neck."""
    rings = [((0, 0.02, 1.16), 0.17, 0.09), ((0, 0.01, 1.20), 0.11, 0.075), ((0, 0.0, 1.235), 0.050, 0.055), ((0, -0.01, 1.262), 0.047, 0.053)]
    # The egg of the skull from the jaw up. Under its middle the front goes on to the chin, while the back runs on into the neck, a
    # little hollow at the nape.
    for z in np.linspace(CHIN + 0.004, CROWN, 22):
        share = np.sqrt(max(1 - ((z - MIDDLE[2]) / (SKULL[2] if z > MIDDLE[2] else 0.145)) ** 2, 0.0004))
        down = max(0, (MIDDLE[2] - z) / (MIDDLE[2] - CHIN))
        front = MIDDLE[1] - SKULL[1] * share - 0.02 * down
        back = MIDDLE[1] + SKULL[1] - 0.012 * np.sin(np.pi * down) if down else MIDDLE[1] + SKULL[1] * share
        rings.append(((0, (front + back) / 2, z), SKULL[0] * share, (back - front) / 2))
    points, faces = tube(rings)
    foot = np.array([0, 0, 1.23])
    grown = lambda place: foot + (np.asarray(place, float) - foot) * times
    points = np.where(points[:, 2:] > foot[2], grown(points), points)
    return points, faces, base.Head(points, faces, grown(EYE), grown((0, -0.145, CHIN)), grown((0, -0.05, CROWN)))


def triangles(made):
    return np.array([(face[0], face[k], face[k + 1]) for face in made.faces for k in range(1, len(face) - 1)])


def open_edges(points, faces, piece=None):
    """The edges that have not one face on each side, points at one place counted as one, piece by piece. The under side of a lock has
    edges of its own (its light must not mix with that of the outside), so by its points alone every lock looks open."""
    rows = np.round(points, 9) if piece is None else np.column_stack([np.round(points, 9), piece])
    _, place = np.unique(rows, axis=0, return_inverse=True)
    place, count = place.ravel(), {}
    for face in faces:
        around = [place[k] for k in face]
        for a, b in zip(around, around[1:] + around[:1]):
            if a != b:
                count[a, b] = count.get((a, b), 0) + 1
    return [pair for pair, times in count.items() if times != count.get((pair[1], pair[0]), 0)]


def pieces(number):
    """The points of each piece of a lock (its number in HAIR.locks, from 1): the first are its root, the fourth from the end its tip."""
    mine = HAIR.made.tag == number
    return [HAIR.made.points[HAIR.made.piece == one] for one in np.unique(HAIR.made.piece[mine])]


def first_hit(start, ways, points, faces):
    """How far each ray (m x 3) goes before it meets the mesh; no meeting is endless."""
    a, e1, e2 = points[faces[:, 0]], points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
    found = np.full(len(ways), np.inf)
    for number, way in enumerate(ways):
        p = np.cross(way, e2)
        det = (e1 * p).sum(axis=1)
        det = np.where(np.abs(det) < 1e-14, np.inf, det)
        s = start - a
        u, q = (s * p).sum(axis=1) / det, np.cross(s, e1)
        v, far = (q @ way) / det, (e2 * q).sum(axis=1) / det
        good = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (far > 1e-6)
        if good.any():
            found[number] = far[good].min()
    return found


POINTS, FACES, HEAD = person()
HAIR = locks.grow(HEAD, STYLE)


def test_the_head_is_measured():
    assert abs(HEAD.size - (CROWN - CHIN)) < 1e-9 and np.abs(HEAD.axis - MIDDLE[:2]).max() < 0.004, (HEAD.size, HEAD.axis)
    # To the side, at the height of the middle, the skin is as far as the egg is wide; straight up, as the crown is high.
    assert abs(HEAD.dome(90.0, 90.0) - SKULL[0]) < 0.003 and abs(HEAD.dome(0.0, 0.0) - (CROWN - HEAD.middle[2])) < 0.004
    assert abs(HEAD.reach(90.0, MIDDLE[2]) - SKULL[0]) < 0.003 and abs(HEAD.reach(180.0, MIDDLE[2]) - SKULL[1]) < 0.004


def test_lucia_stays_as_she_is():
    """Her hair is approved: what the module learns for another person must not move a point of it. Who changes hers on purpose writes the
    new numbers here (last for the two rules at the end of `grow`: no lock through the one over it, no flakes)."""
    now, kept = fingerprint(HAIR.made), (10723, 16824, 8953, -255.52760321315634, -41.42456942956859, 398871.6226091592)
    assert now[:3] == kept[:3] and np.abs(np.subtract(now[3:], kept[3:])).max() < 1e-5, now


def test_every_face_looks_outwards():
    """The game draws the front of a face only: of a lock turned inside out it shows the dark under side, with ragged edges and gaps."""
    assert not inside_out(HAIR.made, HEAD.middle), inside_out(HAIR.made, HEAD.middle)
    # And one that is turned does not go unnoticed, nor does the cap, which has no inside to go by.
    for number in (0, 40):
        mine = {index for index, face in enumerate(HAIR.made.faces) if HAIR.made.piece[face[0]] == number}
        wrong = SimpleNamespace(points=HAIR.made.points, piece=HAIR.made.piece, faces=[face[::-1] if index in mine else face for index, face in enumerate(HAIR.made.faces)])
        assert inside_out(wrong, HEAD.middle) == [number]


def test_a_turned_piece_keeps_its_map():
    piece = base.lock(np.stack([np.zeros(9), np.linspace(0, 0.02, 9), np.linspace(0, -0.2, 9)], axis=1), np.tile((0.0, -1.0, 0.0), (9, 1)), 0.02, 0.01)
    points, faces, maps, beneath = locks.turned(piece)
    assert points is piece[0] and beneath is piece[3]
    for was, now, there, here in zip(piece[1], faces, piece[2], maps):
        assert now == (was[0], *was[:0:-1]) and dict(zip(was, there)) == dict(zip(now, here))


def test_the_hair_grows_with_the_head():
    big = locks.grow(person(1.2)[2], STYLE)
    assert abs(np.ptp(big.made.points[:, 0]) / np.ptp(HAIR.made.points[:, 0]) - 1.2) < 0.03
    assert len(big.made.points) == len(HAIR.made.points) and big.made.triangles == HAIR.made.triangles


def test_the_same_every_time():
    assert np.array_equal(locks.grow(HEAD, STYLE).made.points, HAIR.made.points)


def test_a_lock_is_closed_and_faces_out():
    path = np.stack([np.zeros(20), np.linspace(0, 0.02, 20), np.linspace(0, -0.2, 20)], axis=1)
    points, faces, maps, beneath = base.lock(path, np.tile((0.0, -1.0, 0.0), (20, 1)), 0.02, 0.01, roll=8, twist=10)
    assert not open_edges(points, faces), "an edge with one face, or turned over"
    corners = points[np.array([(face[0], face[k], face[k + 1]) for face in faces for k in range(1, len(face) - 1)])]
    assert (np.cross(corners[:, 0], corners[:, 1]) * corners[:, 2]).sum() / 6 > 0, "it shows its inside"
    uv = np.array([corner for face in maps for corner in face])
    assert uv.min() >= 0 and uv.max() <= 1 and len(maps) == len(faces) == len(beneath)
    # It ends in a point, and its under side is told from the one that shows.
    assert np.linalg.norm(points[-4] - path[-1]) < 1e-9 and any(beneath) and not all(beneath)


def test_every_piece_of_the_hair_is_closed():
    """But the cap, a shell whose edge lies on the scalp."""
    faces = [face for face in HAIR.made.faces if HAIR.made.tag[face[0]] != 0]
    assert not open_edges(HAIR.made.points, faces, HAIR.made.piece), len(open_edges(HAIR.made.points, faces, HAIR.made.piece))


def test_a_broad_lock_is_one_surface_until_it_parts():
    """Its points lie edge to edge from the root to a third of the way, with no step and no gap a player could see, and stand apart at
    the end."""
    for number, one in enumerate(HAIR.locks, 1):
        if hasattr(one, "broad"):
            wide, across, found = one.across + one.under + 3, one.across, pieces(number)
            rings = [points[:-4].reshape(-1, wide, 3) for points in found]
            for left, right in zip(rings, rings[1:]):
                gap = np.linalg.norm(left[:, across] - right[:, 0], axis=1) / HEAD.size
                assert gap[:len(gap) // 4].max() < 0.004 and gap[-1] > 0.02, (number, one.layer, gap.round(4))


def test_no_tip_folds_over():
    """A point that turns sharply from one ring to the next shows its end like a hook."""
    for number, one in enumerate(HAIR.locks, 1):
        for points in pieces(number) if hasattr(one, "broad") else ():
            middle = points[:-4].reshape(-1, one.across + one.under + 3, 3)[:, :one.across + 1].mean(axis=1)
            way = base.unit(np.diff(middle, axis=0))
            turn = np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1), -1, 1)))
            assert turn[-6:].max() < 20, (number, one.layer, turn[-6:].round())


def test_no_scalp_shows():
    """From the middle of the skull out, over the hairline and down to the nape, there is hair in every direction."""
    azimuth, along = np.meshgrid(np.arange(-180, 180, 12.0), (0.02, 0.1, 0.2, 0.27, 0.35, 0.45, 0.55))
    keep = along < np.interp(np.abs(azimuth), *STYLE["hairline"]) - 0.02
    ways = base.unit(HAIR.volume.skin(HAIR.volume.place(azimuth[keep], along[keep])) - HEAD.middle)
    far = first_hit(HEAD.middle, ways, HAIR.made.points, triangles(HAIR.made))
    assert np.isfinite(far).all(), f"{int((~np.isfinite(far)).sum())} of {len(far)} directions with no hair"


def test_the_face_is_free():
    """Nothing in front of the eyes, the nose or the mouth, and no hair inside the head but the roots."""
    points, faces = HAIR.made.points, triangles(HAIR.made)
    for x in (-0.045, -0.035, 0.035, 0.045, 0.0):
        for z in (EYE[2] - 0.010, EYE[2] + 0.010, 1.333, 1.30):
            assert np.isinf(first_hit(np.array([x, -0.5, z]), np.array([[0, 1.0, 0]]), points, faces[(points[faces][:, :, 1] < -0.10).any(axis=1)]))[0], (x, z)
    away = points - HEAD.middle
    fall = np.degrees(np.arctan2(np.hypot(away[:, 0], away[:, 1]), away[:, 2]))
    over = np.linalg.norm(away, axis=1) - HEAD.dome(np.degrees(np.arctan2(away[:, 0], -away[:, 1])), fall)
    assert np.percentile(over[fall < 85], 0.5) > -0.004, np.percentile(over[fall < 85], 0.5)


def test_the_roots_stay_behind_the_hairline():
    """A broad lock that starts at the forehead must not begin in front of it: its blunt end showed there as a dark block."""
    for number, one in enumerate(HAIR.locks, 1):
        if one.layer in ("master", "short"):
            root = np.concatenate([points[:one.across + 1] for points in pieces(number)]) - HEAD.middle
            azimuth = np.degrees(np.arctan2(root[:, 0], -root[:, 1]))
            line = HAIR.volume.skin(HAIR.volume.place(azimuth, np.interp(np.abs(azimuth), *STYLE["hairline"]))) - HEAD.middle
            fall = lambda ways: np.degrees(np.arctan2(np.hypot(ways[:, 0], ways[:, 1]), ways[:, 2]))
            assert (fall(root) - fall(line)).max() < 5, (number, one.layer, (fall(root) - fall(line)).max())


def test_it_does_not_read_as_a_row_of_cords():
    """A few locks far broader than the rest, and ends at many heights: of one width and one length it looked like noodles."""
    seen = [number for number, one in enumerate(HAIR.locks, 1) if one.layer in ("master", "short", "fringe")]
    tips = np.array([points[-4, 2] for number in seen for points in pieces(number)]) / HEAD.size
    assert np.ptp(tips) > 0.4 and np.histogram(tips, bins=np.arange(tips.min(), tips.max() + 0.08, 0.08))[0].max() < 0.6 * len(tips), np.sort(tips).round(2)
    assert max(one[2] for one in STYLE["masters"]) > 1.8 * max(one[2] for one in STYLE["short"])


def test_it_ends_over_the_shoulders_and_is_not_heavy():
    assert HAIR.made.points[:, 2].min() > CHIN - 0.25 * HEAD.size, HAIR.made.points[:, 2].min()
    assert HAIR.made.triangles <= 18000, HAIR.made.triangles
    # As high over the skull as the hair of a drawn character: about a fifth to a third of the head.
    assert 0.18 < (HAIR.made.points[:, 2].max() - CROWN) / HEAD.size < 0.33


def test_no_lock_goes_into_the_neck():
    """The nape is where the hair lies nearest to the skin: a lock told to sink or to curl in far deeper than there is room for stays
    out of it all the same."""
    plan = np.stack([np.zeros(40), -np.linspace(0.5, 0.98, 40)], axis=1)
    room = lambda path: (np.hypot(*(path[:, :2] - HEAD.axis).T) - HEAD.reach(np.full(len(path), 180.0), path[:, 2])).min()
    for words in ({"sink": 0.10}, {"flick": -0.10}, {"sink": 0.05, "flick": -0.05, "most": 0.5}):
        assert room(locks.run(HAIR.volume, plan, **words)[0]) > 0, (words, room(locks.run(HAIR.volume, plan, **words)[0]))


def test_the_ends_follow_the_neck():
    share = locks.neck_share(HEAD, HAIR.made.points, STYLE)
    assert share.max() <= 1 and share[HAIR.made.points[:, 2] > EYE[2]].max() < 0.01 and share[HAIR.made.points[:, 2].argmin()] > 0.8


def test_the_maps():
    tones, wide = locks.strips(STYLE)
    colour, normal = base.strand_maps(STYLE["palette"], tones, size=256, seed=1, strips=wide)
    assert colour.shape == normal.shape == (256, 256, 3) and colour.min() >= 0 and colour.max() <= 1
    assert np.abs(np.linalg.norm(normal * 2 - 1, axis=2) - 1).max() < 1e-3 and (normal[:, :, 2] > 0.5).all()
    # The tip is the bottom row. No strip is more than half as dark or light again as it is told to be.
    edges = np.round(256 * base.Mass.sides(wide)).astype(int)
    assert colour[:20].mean() > colour[-8:].mean(), "the root is not darker than the tip"
    light = [colour[:, left:right].mean() for left, right in zip(edges, edges[1:])]
    assert np.corrcoef(light, tones)[0, 1] > 0.8, (np.round(light, 3), "the tones of the strips are not in order")
    # Lúcia is a medium brown: neither ginger nor grey, the tips hardly lighter than the rest.
    red, green, blue = colour[:, :-12].reshape(-1, 3).mean(axis=0)
    hue, rich = 60 * (green - blue) / (red - blue), (red - blue) / red
    assert 20 < hue < 29 and 0.45 < rich < 0.70 and 0.25 < red < 0.45, (hue, rich, red)
    uv = HAIR.made.uv
    assert uv.min() >= 0 and uv.max() <= 1 and len(uv) == sum(len(face) for face in HAIR.made.faces)


def another(name):
    """The hair of another person on the head of `toon_egg`, which has ears, with the slighter body of `toon_torso` under it: (head, hair,
    its triangles)."""
    if name not in OTHERS:
        style = locks.PEOPLE[name]
        points, faces, eyes, _, _ = toon_torso.whole_person()
        head = base.Head(points, faces, eyes, (0, -0.145, toon_torso.CHIN), (0, -0.05, toon_egg.CROWN), down=style["down"])
        hair = locks.grow(head, style)
        OTHERS[name] = head, hair, triangles(hair.made)
    return OTHERS[name]


OTHERS = {}
CUTS = [name for name in locks.PEOPLE if name != "lucia"]
# Who wears it behind the ears.
BEHIND_THE_EARS = {"dona-rosa"}


def test_every_other_cut():
    """What no player may see in any of them: scalp within the hairline, hair before the eyes, the nose or the mouth, a lock left open or
    turned inside out, hair in the neck, the shoulders or the back, more of it than a head may have."""
    for name in CUTS:
        (head, hair, faces), style = another(name), locks.PEOPLE[name]
        made, eye = hair.made, toon_egg.EYES
        assert 8000 < made.triangles <= 17900, (name, made.triangles)
        assert not inside_out(made, head.middle), (name, inside_out(made, head.middle))
        assert not open_edges(made.points, [face for face in made.faces if made.tag[face[0]] != 0], made.piece), name
        azimuth, along = np.meshgrid(np.arange(-180, 180, 12.0), (0.02, 0.1, 0.2, 0.27, 0.35, 0.45, 0.55))
        keep = along < np.interp(np.abs(azimuth), *style["hairline"]) - 0.02
        ways = base.unit(hair.volume.skin(hair.volume.place(azimuth[keep], along[keep])) - head.middle)
        far = first_hit(head.middle, ways, made.points, faces)
        assert np.isfinite(far).all(), (name, f"{int((~np.isfinite(far)).sum())} of {len(far)} directions with no hair")
        ahead = faces[(made.points[faces][:, :, 1] < -0.10).any(axis=1)]
        for x in (-0.045, -0.035, 0.035, 0.045, 0.0):
            for z in (eye[2] - 0.010, eye[2] + 0.010, eye[2] - 0.045, eye[2] - 0.080):
                assert np.isinf(first_hit(np.array([x, -0.5, z]), np.array([[0, 1.0, 0]]), made.points, ahead))[0], (name, x, z)
        # Before the ears the cap ends in the skin. Where no lock lies over its edge that is the hairline, and over the skin it looks like
        # a broken line.
        edge = made.points[made.tag == 0][-style["cap"][0]:]
        edge = edge[edge[:, 1] < toon_egg.EAR[0] - 2.5 * toon_egg.EAR_HALF[0]]
        assert len(edge) > 20 and toon_egg.over_the_egg(edge).max() < 0, (name, toon_egg.over_the_egg(edge).max())
        out = toon_torso.off_the_body(made.points[made.points[:, 2] < toon_torso.BODY[0][0]])
        assert out.min() > 0.002, (name, "in the neck, the shoulders or the back", round(1000 * out.min(), 1), "mm")


def as_laid(name):
    """The hair of a person before the two rules that go over all the locks, to see that they find something to do: (head, hair)."""
    if ("as laid", name) not in OTHERS:
        head = HEAD if name == "lucia" else another(name)[0]
        rules, locks.tucked, locks.tidied = (locks.tucked, locks.tidied), lambda head, parts, points, layer: points, lambda head, parts, points, layer: points
        try:
            OTHERS["as laid", name] = head, locks.grow(head, locks.PEOPLE[name])
        finally:
            locks.tucked, locks.tidied = rules
    return OTHERS["as laid", name]


def come_through(head, hair, count=900):
    """Looks out of the head from places all over the broad locks, where no broad one lies further out, for a lock that should only fill
    what they leave open: (how many places were asked, the layers and numbers of the locks met there)."""
    made, faces, random = hair.made, triangles(hair.made), np.random.default_rng(5)
    layer = np.array(["cap"] + [one.layer for one in hair.locks])[made.tag[faces[:, 0]]]
    filling = np.isin(layer, locks.FILLING)
    broad = faces[~filling & (layer != "cap")]
    corners = made.points[broad]
    turned = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(turned, axis=1)
    some = random.choice(len(broad), count, p=size / size.sum())
    places = np.einsum("nk,nkx->nx", random.dirichlet((1, 1, 1), count), corners[some])
    away = places - head.middle
    ways = base.unit(np.where(away[:, 2:] < 0, away * (1, 1, 0), away))
    asked, met = 0, []
    for place, way in zip(places[(turned[some] * ways).sum(axis=1) > 0], ways[(turned[some] * ways).sum(axis=1) > 0]):
        if np.isinf(first_hit(place + 1e-4 * way, way[None], made.points, broad)[0]):
            asked += 1
            for number in np.unique(made.tag[faces[filling][:, 0]]) if np.isfinite(first_hit(place + 1e-4 * way, way[None], made.points, faces[filling])[0]) else ():
                if np.isfinite(first_hit(place + 1e-4 * way, way[None], made.points, faces[made.tag[faces[:, 0]] == number])[0]):
                    met.append((hair.locks[number - 1].layer, int(number)))
    return asked, met


def test_a_filling_lock_stays_under_the_ones_over_it():
    """The broad locks are what one is to see. In the photographs the corner of a lock below them came through the middle of one, a dark
    diamond on the cheek, and beside it whole plates of them hid the smooth ends of the broad ones."""
    for name in locks.PEOPLE:
        head, hair = (HEAD, HAIR) if name == "lucia" else another(name)[:2]
        asked, met = come_through(head, hair)
        assert asked > 200 and not met, (name, asked, len(met), sorted(set(met)))
    # As they are laid they do come through: else this would find nothing in any hair.
    asked, met = come_through(*as_laid("lucia"))
    assert len(met) > 0.05 * asked, (asked, met)


def two_locks(low, away=lambda height: 0.109):
    """A broad lock down the side of the head to 1.32 m, and a narrow one that ends at `low`, `away(height)` metres from the middle; the broad
    one is 0.112 away. Gives the points and how the two are put together."""
    mass, sizes, heights = base.Mass((1.0,)), [], np.linspace(1.46, low, 30)
    mass.add((np.array([[0.0, 0, 1.40], [0.01, 0, 1.40], [0, 0.01, 1.40]]), [(0, 1, 2)], [((0, 0), (1, 0), (0, 1))], [True]), dark=True)
    for path, wide in ((np.stack([np.broadcast_to(away(heights), 30), np.full(30, MIDDLE[1]), heights], axis=1), 0.010), (np.stack([np.full(30, 0.112), np.full(30, MIDDLE[1]), np.linspace(1.46, 1.32, 30)], axis=1), 0.035)):
        mass.add(base.lock(path, np.tile((1.0, 0, 0), (30, 1)), wide, 0.006, stations=20, across=6, under=1), tag=len(sizes) + 1)
        sizes.append((20, 6, 1))
    made = mass.made()
    return made, locks.parts_of(made, sizes)


def test_the_patches_of_a_picture():
    """Who is round whom, to seven tenths of its edge at least; beyond the edge of the picture there is nobody."""
    picture = np.array([[5, 5, 5, 5, 5, 0], [5, -1, -1, 5, 7, 0], [5, 5, -1, 5, 7, 7], [5, 5, 5, 5, 5, 5], [2, 2, 5, 3, 5, 3], [2, 2, 5, 5, 5, 3]])
    patch, count, round_it = locks.patches(picture)
    assert ((count[patch] == [[21, 21, 21, 21, 21, 0], [21, 3, 3, 21, 3, 0], [21, 21, 3, 21, 3, 3], [21] * 6, [4, 4, 21, 1, 21, 2], [4, 4, 21, 21, 21, 2]]) | (picture == 0)).all(), count[patch]
    assert (np.unique(patch[picture == 7]).size, np.unique(patch[picture == 3]).size, np.unique(patch[picture == 5]).size) == (1, 2, 1)
    assert (round_it[patch] == [[0] * 6, [0, 5, 5, 0, 0, 0], [0, 0, 5, 0, 0, 0], [0] * 6, [0, 0, 0, 5, 0, 0], [0] * 6]).all(), round_it[patch]
    # However it winds, a patch is one.
    snake = np.zeros((41, 40), int)
    snake[::2], snake[1::4, -1], snake[3::4, 0] = 1, 1, 1
    assert len(np.unique(locks.patches(snake)[0][snake == 1])) == 1


def test_a_corner_does_not_come_through():
    """What lies under a broad lock and is bent so that a piece of it stands out through the middle of that lock: seen from any side the dark
    diamond of the photographs."""
    made, parts = two_locks(1.33, lambda height: 0.103 + 0.016 * np.exp(-((height - 1.39) / 0.012) ** 2))
    faces, layer = triangles(made), np.array(["cap", "middle", "master"])[made.tag]
    heights = np.linspace(1.345, 1.435, 31)
    met = lambda points: np.array([[first_hit(np.array([0.6, MIDDLE[1], height]), np.array([[-1.0, 0, 0]]), points, faces[made.tag[faces[:, 0]] == number])[0] for height in heights] for number in (1, 2)])
    under, over = met(made.points)
    assert 0.004 < (over - under).max() < 0.012, over - under
    points = locks.tidied(HEAD, parts, made.points, layer)
    under, over = met(points)
    assert (under > over).all() and np.array_equal(points[made.tag == 2], made.points[made.tag == 2]), over - under
    # It stays the lock it was, a little further in, and is not touched where it lies right.
    moved = np.linalg.norm(points - made.points, axis=1)[made.tag == 1]
    assert 0.004 < moved.max() < 0.025 and (moved < 1e-9).mean() > 0.2, moved
    # A point of a broad lock does no more: this one is as small. But a short lock that lies on another for longer shows by right.
    # And so does one of two filling locks.
    for names in (("cap", "short", "master"), ("cap", "middle", "inner")):
        under, over = met(locks.tidied(HEAD, parts, made.points, np.array(names)[made.tag]))
        assert (under > over).all(), (names, over - under)
    made, parts = two_locks(1.33, lambda height: 0.103 + 0.016 * base.smooth_step(height, 1.45, 1.42) - 0.016 * base.smooth_step(height, 1.36, 1.335))
    assert np.array_equal(locks.tidied(HEAD, parts, made.points, np.array(["cap", "short", "master"])[made.tag]), made.points)


def test_an_end_shows_as_a_lock_or_not_at_all():
    """A tip that looked out from under the fringe for a centimetre hung there like a flake and caught the light."""
    hangs, nobody = (0.016, 0.046, 0.076), np.zeros(2, bool)
    seen = np.array([locks.looked_at(HEAD, parts, made.points, nobody)[0] for made, parts in (two_locks(1.32 - out) for out in hangs)])
    # Of the lower one what hangs out, to the next ring, and no wider than it is; the upper one from the root to the end.
    assert np.abs(np.diff(seen[:, 0, 0]) - np.diff(hangs)).max() < 0.012 and 0.016 <= seen[0, 0, 0] < 0.036 and seen[:, 0, 1].max() < 0.020, seen
    assert seen[:, 1, 0].min() > 0.13 and 0.03 < seen[:, 1, 1].min() < 0.07, seen
    # Hidden and long it is left as it is, and so is one that is there to fill; the flake goes, and its root and the way there stay.
    for out, name in ((-0.03, "fringe"), (0.016, "fringe"), (0.016, "under"), (0.046, "fringe"), (0.076, "fringe")):
        made, parts = two_locks(1.32 - out)
        points = locks.tidied(HEAD, parts, made.points, np.array(["cap", name, "master"])[made.tag])
        moved = np.abs(points - made.points).max(axis=1)
        if (out, name) == (0.016, "fringe"):
            lower = made.tag == 1
            assert moved[~lower].max() == 0 and moved[lower][:40].max() < 1e-9 and points[lower][:, 2].min() > made.points[lower][:, 2].min() + 0.016, moved
            shows, wide = locks.looked_at(HEAD, parts, points, nobody)[0][0]
            assert shows == 0 or shows > 0.05, (shows, wide)
        else:
            assert moved.max() == 0, (out, name)


def faults(head, hair):
    """What one sees from all sides of the same two faults in a whole hair: (the ends that are flakes, how many places of filling locks in the
    middle of another)."""
    layer = np.array(["cap"] + [one.layer for one in hair.locks])[hair.made.tag[hair.parts.tips]]
    filling = np.isin(layer, locks.FILLING)
    ends, (corners, _, _) = locks.looked_at(head, hair.parts, hair.made.points, filling)
    shows, wide = ends.T / head.size
    return [(str(layer[k]), int(k) + 1, shows[k].round(3), wide[k].round(3)) for k in np.flatnonzero(~filling & (shows > 0) & (shows < 0.10) & (wide > 0.02) & (wide < 0.04))], len(corners)


def test_nothing_comes_through_or_hangs_loose():
    for name in locks.PEOPLE:
        flakes, corners = faults(*((HEAD, HAIR) if name == "lucia" else another(name)[:2]))
        assert not flakes and corners < 5, (name, flakes, corners)
    # As they are laid there are both: else this would find nothing in any hair.
    laid = [faults(*as_laid(name)) for name in locks.PEOPLE]
    assert sum(len(flakes) for flakes, _ in laid) > 0 and sum(corners for _, corners in laid) > 20, laid


def test_the_ears_show_or_not():
    """Dona Rosa wears hers behind the ears: seen from the side the front of an ear is free, and hair goes down behind it. The others wear
    it over them."""
    turn, share = (table.ravel() for table in np.meshgrid(np.linspace(0, 2 * np.pi, 10, endpoint=False), (0.3, 0.75)))
    for name in CUTS:
        _, hair, faces = another(name)
        for side in (1, -1):
            beside = faces[(hair.made.points[faces][:, :, 0] * side > toon_egg.EGG[0]).any(axis=1)]
            covered = np.array([np.isfinite(first_hit(np.array([side * 0.6, *(toon_egg.EAR + toon_egg.EAR_HALF * how * np.array([np.cos(at), np.sin(at)]))]), np.array([[-side, 0.0, 0]]), hair.made.points, beside)[0]) for at, how in zip(turn, share)])
            if name in BEHIND_THE_EARS:
                assert not covered[np.cos(turn) < -0.5].any() and covered.mean() < 0.6, (name, side, covered)
            else:
                assert covered.mean() > 0.8, (name, side, covered)


def test_long_hair_stays_out_of_the_back_when_the_head_goes_back():
    """Somebody throws the head back to laugh: what comes down to the back hangs down then, and does not go into it. (Not far, that is: the
    neck bends too, and the chest of this body is stiff, which in a real clip gives way.) The hair over the eyes goes with the head all the
    same, and nothing bends like a hinge: over a tenth of the head's height the share grows by a third at most."""
    for name in locks.PEOPLE:
        (head, hair, _), style = another(name), locks.PEOPLE[name]
        points = hair.made.points
        share = locks.neck_share(head, points, style)
        assert share.min() >= 0 and share.max() <= 1 and share[points[:, 2] > toon_egg.EYES[2]].max() < 0.01, (name, share.min(), share.max())
        steps = np.zeros((40, 3)) + np.linspace(0, 1, 40)[:, None] * (0, 0, head.size) + (0, 0, head.chin[2] - 0.5 * head.size)
        along = locks.neck_share(head, steps, style)
        assert np.abs(np.interp(steps[:, 2] + 0.1 * head.size, steps[:, 2], along) - along).max() < 0.34, (name, "a hinge")
        thrown = toon_torso.thrown_back(points, share)
        behind = thrown[(thrown[:, 2] < toon_torso.BODY[0][0]) & (thrown[:, 1] > toon_torso.BEHIND)]
        deep = -toon_torso.off_the_body(behind).min() if len(behind) else 0
        assert len(behind) > 300 and deep < 0.020, (name, f"{1000 * deep:.0f} mm in the back", len(behind))


def test_wavy_hair_swings_as_one():
    """Locks side by side go out and in at the same height, or the hair looks torn; and on the two sides of the head not quite, or it
    looks drawn in by a string all round."""
    head, hair, _ = another("sandra")
    style = locks.PEOPLE["sandra"]
    sway, swell, waves = style["waves"][0]
    line = lambda azimuth: np.stack([np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth))]) * np.linspace(0.30, 0.95, 80)[:, None]
    words = {"swell": swell * head.size, "waves": waves, "together": True}
    out = lambda azimuth, phase: np.linalg.norm(locks.run(hair.volume, line(azimuth), phase=phase, **words)[0] - locks.run(hair.volume, line(azimuth))[0], axis=1)
    assert np.corrcoef(out(120, 0.1), out(135, 0.1))[0, 1] > 0.9
    phases = {one.phase > 0 for one in hair.locks if one.layer == "master"}
    assert phases == {True, False} and np.ptp([one.phase for one in hair.locks if one.layer == "master"]) > 1.2 * style["drift"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    print("test_toon_hair_locks: ok")
