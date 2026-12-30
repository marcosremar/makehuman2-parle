"""Every short cut of `tools/toon_hair_short.py`, without Blender: `python tests/test_toon_hair_cuts.py`.

`test_toon_hair_short.py` looks at the cut of Carlos from all sides; this one asks of each of the others what no player may see: scalp,
hair in an eye or an ear, a lock in the head or in the air, too much of it. And of the hair under a cap that none of it comes through the
cap, that what is out of it still looks whole, and that what the cap hides is not in the file. On the made-up head of `toon_egg`, a cut
to a process."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "tools")]
import toon_hair  # noqa: E402
import toon_hair_base as base  # noqa: E402
import toon_hair_short as short  # noqa: E402
from toon_egg import APART, BROW, CROWN, EAR, EAR_HALF, EGG, EYES, MIDDLE, UNDER, fan, fingerprint, inside_out, last_hit, over_the_egg, person  # noqa: E402

# The cap: the head so much bigger, down to so high over its middle, as those of the cast.
LOOSE, RIM = 1.16, 0.028


# Each cut as it was approved, as six numbers (`fingerprint`): what the module learns for one person must not move a point of another. Who
# changes one on purpose writes its new numbers here; the test says them. (Carlos's is not among them yet: it is new.)
APPROVED = {
    "heitor": (9478, 12740, 6757, -217.8692, 135.1341, 1334661.4854),
    "paulo": (6667, 9265, 4835, -192.4113, 31.3947, 414909.4533),
    "roberto": (8142, 11295, 5919, -129.6668, 7.6793, 917609.6050),
    "vendedor-mate": (6987, 9556, 5034, -207.5825, 96.0970, 472663.3998),
    "andre": (8755, 12401, 6479, -232.0056, 91.6146, 1009735.0977),
    "marcelo": (8913, 12434, 6479, -200.1991, 52.3279, 1043629.1622),
    "seu-jorge": (7017, 9806, 5209, -189.5620, 137.9588, 309498.3583),
    "tiao": (6133, 8678, 4563, -196.0525, 54.0247, -10424.3761),
    "artista": (5860, 8320, 4373, -216.4502, 96.0560, -61405.3662),
    "guia": (6029, 8539, 4489, -212.6082, 91.6291, 136662.7172),
    "peladeiro": (5879, 8285, 4342, -225.9147, 152.8211, -85938.9006),
    "seu-nelson": (5827, 8296, 4399, -216.2589, 126.6296, -3393.0612),
    "mariana": (6415, 9017, 4724, -227.5139, 65.4855, 366841.1446),
    "banhista": (3183, 4770, 2474, -169.6479, 113.4430, -80849.1456),
}
# And the maps of CUT, colour and normal, 128 dots wide.
MAPS = (-87.9085, -366.8859)


def grow(name, hat=None, **other):
    points, faces, eyes, apart, brow = person()
    return short.grow(points, faces, (eyes, apart), brow, {**short.PEOPLE[name], **other}, hat)


def cap(rows=24, across=60):
    """A cap as a mesh: (points, triangles)."""
    turn, fall = np.meshgrid(np.arange(across) * 2 * np.pi / across, np.linspace(0, np.arccos(RIM / (LOOSE * EGG[2])), rows))
    points = MIDDLE + LOOSE * EGG * np.stack([np.sin(fall) * np.sin(turn), -np.sin(fall) * np.cos(turn), np.cos(fall)], axis=-1).reshape(-1, 3)
    row, column = np.meshgrid(np.arange(rows - 1), np.arange(across), indexing="ij")
    a, b = row * across + column, row * across + (column + 1) % across
    return points, np.concatenate([np.stack([a, a + across, b + across], -1).reshape(-1, 3), np.stack([a, b + across, b], -1).reshape(-1, 3)])


def under_the_cap(points, spare=0.0):
    """Which points lie in a direction the cap covers, `spare` metres or more over its rim."""
    away = points - MIDDLE
    away = away / np.linalg.norm(away / (LOOSE * EGG), axis=1)[:, None]
    return away[:, 2] > RIM + spare


def bare(hair, covered=lambda ways: np.zeros(len(ways), bool)):
    """The directions within the edge of the hair where the last thing met from the middle of the head is skin."""
    x, y = np.meshgrid(np.linspace(-2, 2, 33), np.linspace(-2, 2, 33))
    spots = np.stack([x, y], axis=-1).reshape(-1, 2)
    spots = spots[(np.linalg.norm(spots, axis=1) < 2.2)]
    spots = spots[hair.head.within(spots) > 0.05 * APART]
    ways = hair.head.skull.way(spots)
    spots, ways = spots[~covered(ways)], ways[~covered(ways)]
    far = last_hit(hair.head.skull.middle, ways, hair.made.points, fan(hair.made.faces))
    return len(spots), spots[far < hair.head.skull.radius(spots)]


def wrong(name):
    """What is wrong with a cut, in words."""
    hair = grow(name)
    points, u, said, bald = hair.made.points, APART, [], short.PEOPLE[name]["bald"]
    if not (3000 if bald else 5000) < hair.made.triangles <= 18000:
        said.append(f"{hair.made.triangles} triangles")
    if hair.made.triangles > 0.98 * short.TRIANGLES_MOST:
        said.append("so many triangles that some of what shows had to go")
    if bald and (points[:, 2].max() > CROWN - 0.3 * u or points[points[:, 2] > EYES[2] + 0.5 * u, 1].min() < MIDDLE[1] - 0.45 * EGG[1]):
        said.append("hair on a bald head")
    now = fingerprint(hair.made)
    if name in APPROVED and np.abs(np.subtract(now, APPROVED[name])).max() > 0.001:
        said.append(f"not the cut it was: {now}")
    looked, spots = bare(hair)
    if looked < (100 if bald else 200) or len(spots):
        said.append(f"scalp at {np.round(spots[:3], 2).tolist()}, {len(spots)} of {looked}")
    if over_the_egg(hair.whole.points[hair.whole.tag > 0]).min() < -0.0005:
        said.append("a lock in the head")
    inward = inside_out(hair.whole, hair.head.skull.middle)
    if inward:
        said.append(f"{len(inward)} of {hair.whole.piece.max() + 1} pieces inside out: {inward[:6]}")
    ahead = points[points[:, 1] < MIDDLE[1]]
    if ((ahead[:, 2] < BROW + 0.25 * u) & (np.abs(ahead[:, 0]) < 0.85 * u)).any():
        said.append("hair before the face")
    if ((np.linalg.norm((points[:, 1:] - EAR) / (EAR_HALF * 0.75), axis=1) < 1) & (over_the_egg(points) > 0.002)).any():
        said.append("hair in the ears")
    for number, one in enumerate(hair.locks, 1):
        lock = hair.whole.points[hair.whole.tag == number]
        over = np.linalg.norm(lock - hair.ground.middle, axis=1) - hair.ground.radius(hair.ground.disc(lock))
        if one.kind != "leaf" and over.min() > 0.03 * u:
            said.append(f"a {one.kind} in the air")
    # A lock combed back out of the edge begins on it, and no corner of its root lies on the skin before it; nor of the broad ones below.
    for number, one in enumerate(hair.locks, 1):
        if one.kind == "under" or getattr(one, "bare", 0) > 0.5:
            for piece in np.unique(hair.whole.piece[hair.whole.tag == number]):
                # Its points are ring after ring from the root, and four more.
                spots = hair.whole.points[hair.whole.piece == piece]
                root = hair.head.within(hair.ground.disc(spots[:(len(spots) - 4) // (len(one.at) - 1)])).min() / u
                if root < -0.03:
                    said.append(f"the root of a {one.kind} {-root:.2f} before the edge")
    # The long hair goes down into the short with no ledge, at the sides and behind.
    far = np.linspace(0, 1.9, 60)
    steep = min(np.diff(hair.head.height(far[:, None] * np.array([np.cos(turn), np.sin(turn)]))).min() / u / (far[1] - far[0]) for turn in np.radians((0, 45, 90, 135, 180)))
    if steep < -1.75:
        said.append(f"a ledge of {steep:.2f}")
    return name, said, round((points[:, 2].max() - CROWN) / u, 2)


def capped(name):
    """The same under a cap."""
    plain, hair = grow(name), grow(name, cap())
    points, said = hair.made.points, []
    inside = points[under_the_cap(points)]
    out = np.linalg.norm((inside - MIDDLE) / (LOOSE * EGG), axis=1).max()
    if len(inside) < 50 or out > 1:
        said.append(f"hair {1000 * (out - 1) * EGG[0]:.1f} mm through the cap ({len(inside)} points)")
    if over_the_egg(hair.whole.points[hair.whole.tag > 0]).min() < -0.0005:
        said.append("a lock pressed into the head")
    looked, spots = bare(hair, lambda ways: under_the_cap(MIDDLE + ways, 0.0))
    if looked < 40 or len(spots):
        said.append(f"scalp out of the cap at {np.round(spots[:3], 2).tolist()}, {len(spots)} of {looked}")
    # What the cap hides from the root to the point is left out, and only that.
    hidden = [one.kind for number, one in enumerate(plain.locks, 1) if under_the_cap(plain.whole.points[plain.whole.tag == number], 0.012).all()]
    if len(plain.locks) - len(hair.locks) < 0.7 * len(hidden) or not hidden:
        said.append(f"of {len(hidden)} locks the cap hides {len(plain.locks) - len(hair.locks)} are left out")
    shown = [not under_the_cap(hair.whole.points[hair.whole.tag == number], 0.012).all() for number in range(1, len(hair.locks) + 1)]
    if np.mean(shown) < 0.8:
        said.append(f"only {np.mean(shown):.2f} of the locks reach out of the cap")
    return name, said, round((inside[:, 2].max() - CROWN) / APART, 2)


def test_the_edge_towards_the_face_lies_down():
    """From the front one looks along the sides of a head: the edge of a short lock towards the face lies lower there than its other one, or
    one looks under it. On a bald head, with no hair before it, it lies on what is below it."""
    for name in ("banhista", "mariana", "heitor"):
        hair, lower, stands = grow(name), [], []
        over = np.linalg.norm(hair.whole.points - hair.ground.middle, axis=1) - hair.ground.radius(hair.ground.disc(hair.whole.points))
        for number, one in enumerate(hair.locks, 1):
            if one.kind != "leaf":
                continue
            for piece in np.unique(hair.whole.piece[hair.whole.tag == number]):
                # Its points are ring after ring from the root, and four more.
                mine = np.flatnonzero(hair.whole.piece == piece)
                size = (len(mine) - 4) // (len(one.at) - 1)
                rings = mine[:size * (len(one.at) - 1)].reshape(-1, size)[2:]
                y, row = hair.whole.points[rings, 1], np.arange(len(rings))
                ahead, behind = rings[row, y.argmin(axis=1)], rings[row, y.argmax(axis=1)]
                place, span = hair.whole.points[ahead], hair.whole.points[behind] - hair.whole.points[ahead]
                # Those at the sides, where they hang: one that runs straight back has no edge towards the face.
                side = (np.abs(place[:, 0]) > 0.7 * EGG[0]) & (place[:, 1] < MIDDLE[1] + 0.6 * EGG[1]) & (span[:, 1] > 0.6 * np.linalg.norm(span, axis=1))
                lower.extend((over[behind] - over[ahead])[side])
                stands.extend(over[ahead][side])
        lower, stands = np.array(lower) / APART, np.array(stands) / APART
        assert len(lower) > 60 and (lower > 0).mean() > 0.85, (name, len(lower), (lower > 0).mean())
        assert not short.PEOPLE[name]["bald"] or stands.max() < 0.05, (name, stands.max())


def test_who_wears_what():
    """Nobody is sent to a style that does not know them, and no cut is written for nobody."""
    assert {name for name, style in toon_hair.STYLE_OF.items() if style == "short"} == set(short.PEOPLE), set(short.PEOPLE) ^ {name for name, style in toon_hair.STYLE_OF.items() if style == "short"}
    for name, style in toon_hair.STYLE_OF.items():
        assert (Path(toon_hair.__file__).parent / f"toon_hair_{style}.py").exists(), (name, style)


def test_a_hat_is_what_goes_over_the_crown():
    points, faces = cap()
    top = np.array([0.0, MIDDLE[1], CROWN])
    assert short.covers(points, faces, top) and not short.covers(points, faces, top + (0, 0, 0.1)) and not short.covers(points, faces, top + (0.2, 0, 0))
    # Glasses pushed up: two panes beside each other, higher than the crown and not over it.
    pane = np.array([[x, y, CROWN + 0.02] for x in (0.01, 0.05) for y in (-0.14, -0.10)])
    upright = np.array([[0, -0.10, CROWN + 0.02], [0, -0.09, CROWN + 0.02], [0, -0.09, CROWN + 0.04]])
    assert not short.covers(upright, np.array([[0, 1, 2]]), top)
    assert not short.covers(np.concatenate([pane, pane * (-1, 1, 1)]), np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]]), top)


def test_what_is_left_of_the_painted_hair():
    """Under the hair a person came with all of it, under long hair what lies behind, under a short cut none."""
    assert [toon_hair.paint_left(name) for name in ("somebody", "lucia", "marcelo")] == ["all", "behind", "none"]


def test_the_cover_is_as_light_as_the_hair_along_its_edge():
    """Dark there, it is a band round the head."""
    for name in ("seu-jorge", "vendedor-mate", "banhista"):
        hair, style = grow(name), short.PEOPLE[name]
        colour, _ = base.strand_maps(style["palette"], style["tones"], size=256, seed=style["seed"], contrast=style["contrast"], bump=style["bump"])
        corners, spots = hair.whole.uv, hair.whole.points[[number for face in hair.whole.faces for number in face]]
        tag = hair.whole.tag[[number for face in hair.whole.faces for number in face]]
        light = colour[np.clip((corners[:, 1] * 256).astype(int), 0, 255), np.clip((corners[:, 0] * 256).astype(int), 0, 255)].mean(axis=1)
        edge = (tag == 0) & (np.abs(hair.head.within(hair.ground.disc(spots))) < 0.05 * APART)
        locks = np.median(light[tag > 0])
        assert edge.sum() > 50 and light[edge].mean() > 0.75 * locks, (name, int(edge.sum()), light[edge].mean(), locks)


def before_the_locks(hair):
    """How broad the strip of cover is that shows between the skin of the forehead and the first lock, in metres, at places all along the edge
    of hair that is combed back; and how far from the edge the first lock is met."""
    head, step = hair.head, 0.02 * APART
    where = np.flatnonzero((head.edge[:, 2] > BROW + 0.65 * APART) & (head.line[:, 1] < 0.4))[::5]
    spots = head.line[where][:, None] + head.inward[where][:, None] * (np.arange(-3, 26) * step / head.skull.radius(head.line[where])[:, None])[..., None]
    ways, faces = head.skull.way(spots.reshape(-1, 2)), hair.made.faces
    cover, locks = (last_hit(head.skull.middle, ways, hair.made.points, fan([face for face in faces if (hair.made.tag[face[0]] == 0) == mine])).reshape(spots.shape[:2]) for mine in (True, False))
    skin = head.skull.radius(spots.reshape(-1, 2)).reshape(spots.shape[:2])
    lock = locks > np.maximum(cover, skin)
    first = np.where(lock.any(axis=1), lock.argmax(axis=1), lock.shape[1])
    before = np.arange(lock.shape[1]) < first[:, None]
    return ((cover > skin) & before).sum(axis=1) * step, (first - 3) * step


def test_hair_combed_back_begins_in_its_locks():
    """Where the forehead ends one sees the points of the locks on the skin; a strip of the cover before them is a band worn round the head."""
    for name in ("seu-jorge", "vendedor-mate"):
        strip, first = before_the_locks(grow(name))
        print("  ", name, "strip %.1f mm, the first lock %.1f mm in" % (1000 * np.percentile(strip, 90), 1000 * np.percentile(first, 90)))
        assert len(strip) > 20 and np.percentile(strip, 90) < 0.004 and np.percentile(first, 90) < 0.010, (name, np.round(1000 * strip, 1), np.round(1000 * first, 1))
    # That these measures see a band: the same hair without the row on its edge.
    strip, first = before_the_locks(grow("seu-jorge", combed=(0, 1, 1, 1)))
    assert np.percentile(strip, 90) > 0.008, np.round(1000 * strip, 1)


def test_an_opening_in_a_cap_holds_the_hair_down():
    """Behind, over the strap, there is a hole in a cap: what goes in there stays as near to the head as beside it."""
    points, faces = cap()
    middle = points[faces].mean(axis=1) - MIDDLE
    hole = (middle[:, 1] > 0.6 * EGG[1]) & (np.abs(middle[:, 0]) < 0.35 * EGG[0]) & (middle[:, 2] > RIM + 0.012) & (middle[:, 2] < RIM + 0.045)
    skull = grow("carlos").head.skull
    whole, open_behind = short.Hat(skull, points, faces), short.Hat(skull, points, faces[~hole])
    spots = skull.disc(MIDDLE + middle[hole])
    assert hole.sum() > 8 and np.isfinite(open_behind.inside(spots)).all(), int(hole.sum())
    assert np.abs(open_behind.inside(spots) - whole.inside(spots)).max() < 0.006, np.abs(open_behind.inside(spots) - whole.inside(spots)).max()
    # What is out of the cap stays out of it.
    assert (np.isfinite(open_behind.low) == np.isfinite(whole.low)).all()


def test_no_two_cuts_are_one():
    """Two people with one cut are told apart by their colour or by the seed at least."""
    seen = {}
    for name, style in short.PEOPLE.items():
        same = repr(sorted((key, value) for key, value in style.items()))
        assert same not in seen, (name, seen.get(same))
        seen[same] = name


def test_a_changed_cut_does_not_go_unnoticed():
    """Neither that nor a changed map: a hair's breadth in one of the numbers of a cut is another cut."""
    assert set(APPROVED) == set(short.PEOPLE) - {"carlos"}
    assert np.abs(np.subtract(fingerprint(grow("banhista", loose=short.PEOPLE["banhista"]["loose"] + 0.001).made), APPROVED["banhista"])).max() > 0.001
    painted = lambda **other: [float((some * np.random.default_rng(1).normal(size=some.shape)).sum()) for some in base.strand_maps(short.CUT["palette"], short.CUT["tones"], size=128, seed=6, contrast=0.8, bump=0.45, **other)]
    assert np.abs(np.subtract(painted(), MAPS)).max() < 0.001, painted()
    assert np.abs(np.subtract(painted(rim=(1.0, 1.0)), MAPS)).max() > 0.01


def test_every_cut():
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = [*[pool.submit(wrong, name) for name in short.PEOPLE], *[pool.submit(capped, name) for name in ("tiao", "guia", "carlos")]]
        found = [job.result() for job in jobs]
    for name, said, high in found:
        print("  ", name, "over the skull", high, "; ".join(said) or "right")
    assert not any(said for _, said, _ in found), [(name, said) for name, said, _ in found if said]


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_hair_cuts: ok")
