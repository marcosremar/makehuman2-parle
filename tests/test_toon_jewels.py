"""The string of pearls, without Blender (`tools/toon_jewels.py`): `python tests/test_toon_jewels.py`. What is on the ears has a file of its own,
`test_toon_earrings.py`: to lay the seven strings is most of the work of both.

What one would see: a string that hangs down the back in a heap, pearls that sink into the neck or float before it, a string with gaps, at rest or
once the shoulders come down. The string is laid on a bust made of rings here, plain, with a thick neck that leans to the front as a new posture may
have it, with a strap tied in a bow at the nape, and on necks as the cast has them, long and slim over low shoulders, with the joints halfway up and a
chin over them. With TOON_BODIES, a folder of finished files (cast-*.glb), it is laid on each of those too."""
import copy
import os
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "tools")]
import toon_glb  # noqa: E402
import toon_jewels as jewels  # noqa: E402
import toon_worn as worn  # noqa: E402

# A bust: height, half its breadth, half its depth, from the head down.
BUST = np.array([(1.46, 0.050, 0.058), (1.40, 0.049, 0.054), (1.35, 0.052, 0.054), (1.32, 0.062, 0.058), (1.30, 0.090, 0.064), (1.28, 0.130, 0.070), (1.24, 0.170, 0.082), (1.16, 0.185, 0.098), (1.05, 0.170, 0.100)])


def bust(thick=1.0, lean=0.0, turns=72, rows=90):
    """The skin of a bust: a neck so many times as thick, that leans so far to the front at its top. Points, faces, the joints at its foot and head."""
    z = np.linspace(BUST[0, 0], BUST[-1, 0], rows)
    marks = BUST[::-1]
    wide, deep = (np.convolve(np.pad(np.interp(z, marks[:, 0], marks[:, k]), 3, mode="edge"), np.ones(7) / 7, "valid") for k in (1, 2))
    more = 1 + (thick - 1) * np.clip((z - 1.27) / 0.06, 0, 1)
    turn = 2 * np.pi * np.arange(turns) / turns
    ahead = lean * np.clip((z - 1.28) / 0.15, 0, 1) ** 1.5
    points = np.stack([np.outer(wide * more, np.sin(turn)), -np.outer(deep * more, np.cos(turn)) - ahead[:, None], np.repeat(z[:, None], turns, axis=1)], axis=-1).reshape(-1, 3)
    row, column = (part.ravel() for part in np.meshgrid(np.arange(rows - 1), np.arange(turns), indexing="ij"))
    a, b = row * turns + column, row * turns + (column + 1) % turns
    faces = np.concatenate([np.stack([a, a + turns, b], axis=1), np.stack([b, a + turns, b + turns], axis=1)])
    return points, faces, np.array([0.0, 0.0, 1.315]), np.array([0.0, -lean * 0.65, 1.40])


# Necks as three of the cast have them, measured on their finished bodies: height, half its breadth, how far to the front and to the back it reaches; the joints
# at its foot and at the head, and how far apart the eyes are. The chin is over them, and the joints are up in the neck.
CAST = {
    "a slim man": ([(1.44, 0.050, -0.060, 0.100), (1.40, 0.039, -0.057, 0.106), (1.39, 0.040, -0.052, 0.106), (1.38, 0.042, -0.004, 0.107), (1.36, 0.036, 0.006, 0.111), (1.34, 0.037, 0.004, 0.118),
                    (1.33, 0.042, 0.002, 0.121), (1.32, 0.051, -0.002, 0.124), (1.31, 0.063, -0.007, 0.126), (1.30, 0.082, -0.014, 0.128), (1.29, 0.110, -0.021, 0.130), (1.28, 0.137, -0.029, 0.131),
                    (1.26, 0.165, -0.041, 0.131), (1.20, 0.180, -0.060, 0.128)], (1.361, 0.049), (1.436, 0.033), 0.074),
    "a heavy man": ([(1.37, 0.062, -0.070, 0.128), (1.316, 0.056, -0.067, 0.133), (1.306, 0.057, -0.061, 0.135), (1.296, 0.063, 0.009, 0.137), (1.286, 0.061, 0.012, 0.141), (1.266, 0.070, 0.013, 0.149),
                     (1.246, 0.087, 0.010, 0.156), (1.236, 0.100, 0.006, 0.159), (1.226, 0.119, 0.000, 0.161), (1.216, 0.147, -0.008, 0.163), (1.196, 0.180, -0.026, 0.166), (1.12, 0.200, -0.070, 0.168)],
                    (1.291, 0.067), (1.377, 0.049), 0.082),
    "a slim woman": ([(1.24, 0.040, -0.075, 0.070), (1.202, 0.034, -0.078, 0.072), (1.192, 0.032, -0.074, 0.073), (1.182, 0.030, 0.013, 0.075), (1.162, 0.0295, 0.011, 0.082), (1.152, 0.031, 0.005, 0.083),
                      (1.142, 0.036, -0.005, 0.085), (1.132, 0.044, -0.016, 0.088), (1.122, 0.060, -0.026, 0.090), (1.112, 0.087, -0.035, 0.089), (1.102, 0.106, -0.045, 0.087), (1.082, 0.127, -0.070, 0.084),
                      (1.05, 0.150, -0.084, 0.078)], (1.169, 0.031), (1.233, 0.015), 0.084)}


def of_the_cast(rows, foot, head, apart, turns=72):
    """The skin of such a neck, as `bust` gives it, and how far apart the eyes are."""
    marks = np.array(rows)[::-1]
    z = np.concatenate([np.linspace(one, two, 5)[:-1] for one, two in zip(marks[:-1, 0], marks[1:, 0])] + [marks[-1:, 0]])[::-1]
    wide, front, back = (np.interp(z, marks[:, 0], marks[:, k]) for k in (1, 2, 3))
    turn = 2 * np.pi * np.arange(turns) / turns
    points = np.stack([np.outer(wide, np.sin(turn)), ((front + back) / 2)[:, None] - np.outer((back - front) / 2, np.cos(turn)), np.repeat(z[:, None], turns, axis=1)], axis=-1).reshape(-1, 3)
    row, column = (part.ravel() for part in np.meshgrid(np.arange(len(z) - 1), np.arange(turns), indexing="ij"))
    a, b = row * turns + column, row * turns + (column + 1) % turns
    return points, np.concatenate([np.stack([a, a + turns, b], axis=1), np.stack([b, a + turns, b + turns], axis=1)]), np.array([0, *foot[::-1]]), np.array([0, *head[::-1]]), apart


def finished(path):
    """What a string asks of a finished file: a `Neck` on its skin and its top."""
    file = toon_glb.character(path)
    skin, eyes = next(mesh for mesh in file.meshes if mesh.name == "Body"), np.concatenate([mesh.points for mesh in file.meshes if mesh.part == "eye"])
    _, one, back = np.unique(np.round(skin.points, 5), axis=0, return_index=True, return_inverse=True)
    faces = back.ravel()[np.asarray(skin.triangles).reshape(-1, 3)]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    tops = [(mesh.points, np.asarray(mesh.triangles).reshape(-1, 3)) for mesh in file.meshes if mesh.name.startswith("Outfit_Top")]
    return jewels.Neck(skin.points[one], faces, file.joints["Neck"], file.joints["Head"], toon_glb.marks(skin.points, eyes).unit, together(*tops) if tops else None)


def fan(faces):
    return np.array([(face[0], face[k], face[k + 1]) for face in faces for k in range(1, len(face) - 1)])


def strap(points, faces, across=0.045, off=0.003):
    """A strip of cloth that goes up the front of the bust, over the shoulder at both sides and down the back."""
    middle = points[faces].mean(axis=1)
    on = faces[(np.abs(np.abs(middle[:, 0]) - across) < 0.016) & (points[faces][:, :, 2].max(axis=1) < 1.33)]
    used, corners = np.unique(on, return_inverse=True)
    return points[used] + off * jewels.Surface(points, faces).turned[used], corners.reshape(-1, 3)


def loop(points, faces, high, hand, stands=0.011):
    """The loop of a bow: a strip that stands off the nape at that height, less at its ends."""
    across, up = np.meshgrid(hand * np.linspace(0.004, 0.044, 9), high + np.linspace(-0.008, 0.008, 4), indexing="ij")
    start = np.stack([across.ravel(), np.full(across.size, 0.3), up.ravel()], axis=1)
    on = start - (0, 1, 0) * worn.first_hit(points, faces, start, (0, -1, 0))[:, None]
    off = 0.003 + (stands - 0.003) * np.sin(np.pi * np.linspace(0, 1, 9))[:, None].repeat(4, axis=1).ravel()
    a = (np.arange(8)[:, None] * 4 + np.arange(3)).ravel()
    return on + off[:, None] * jewels.Surface(points, faces).nearest(on)[1], np.concatenate([np.stack([a, a + 4, a + 1], axis=1), np.stack([a + 1, a + 4, a + 5], axis=1)])


def together(*meshes):
    starts = np.cumsum([0] + [len(points) for points, _ in meshes])
    return np.concatenate([points for points, _ in meshes]), np.concatenate([faces + start for (_, faces), start in zip(meshes, starts)])


STYLE = jewels.STRING
PLAIN, LEANING, STRAPPED = bust(), bust(1.25, 0.05), bust()
APART = 0.075
STRAP = strap(*STRAPPED[:2])
# Where the string comes to lie behind, there is the bow.
BOW = together(*(loop(*STRAPPED[:2], jewels.way_round(jewels.Neck(*STRAPPED, APART), STYLE["low"] * APART)[:, 2].max() + 0.004, hand) for hand in (1, -1)))
CLOTH = together(STRAP, BOW)
NECKS = {"plain": jewels.Neck(*PLAIN, APART), "thick and leaning": jewels.Neck(*LEANING, APART), "with a strap": jewels.Neck(*STRAPPED, APART, CLOTH),
         **{name: jewels.Neck(*of_the_cast(*some)) for name, some in CAST.items()}}
STRINGS = {name: jewels.string(neck, STYLE) for name, neck in NECKS.items()}
WOOD = jewels.string(NECKS["thick and leaning"], jewels.BEADS)
MADE = {**STRINGS, "wood": WOOD}
# What the trunk, the neck and the two shoulders hold of the plain bust, and how they go from the rest: `down`, the shoulders, and `aside`, the neck.
SMOOTH, (X, _, Z) = jewels.smooth_step, PLAIN[0].T
HOLDS_NECK = SMOOTH(Z, 1.31, 1.345)
HOLDS = np.stack([HOLDS_NECK, *((1 - HOLDS_NECK) * SMOOTH(side * X, 0.045, 0.065) * SMOOTH(Z, 1.16, 1.24) for side in (1, -1))], axis=1)
HOLDS = np.concatenate([1 - HOLDS.sum(axis=1, keepdims=True), HOLDS], axis=1)


def turned(middle, axis, degrees):
    """A turn about a place, by an axis of the world (0 to 2), as a bone goes from its rest (4 x 4)."""
    out, turn = np.eye(4), np.radians(degrees)
    one, two = [(1, 2), (2, 0), (0, 1)][axis]
    out[[one, two, one, two], [one, two, two, one]] = np.cos(turn), np.cos(turn), -np.sin(turn), np.sin(turn)
    out[:3, 3] = np.asarray(middle) - out[:3, :3] @ middle
    return out


def goes(down=0.0, aside=0.0):
    return np.stack([np.eye(4), turned(PLAIN[2], 2, aside), turned(np.array([0.02, 0, 1.30]), 1, down), turned(np.array([-0.02, 0, 1.30]), 1, -down)])


def test_the_nearest_place_of_a_surface():
    """Against the plain way: every face asked, at places all over it."""
    points, faces, *_ = PLAIN
    skin, dice = jewels.Surface(points, faces), np.random.default_rng(5)
    some = dice.uniform((-0.15, -0.10, 1.10), (0.15, 0.10, 1.42), (60, 3))
    place, out, far, face, share = skin.nearest(some)
    assert np.allclose((points[faces[face]] * share[..., None]).sum(axis=1), place, atol=1e-9) and (share > -1e-9).all() and np.allclose(share.sum(axis=1), 1)
    a, b, c = (points[faces[:, corner]] for corner in range(3))
    grid = np.array([(u / 12, v / 12) for u in range(13) for v in range(13 - u)])
    everywhere = (a[:, None] * (1 - grid.sum(axis=1))[None, :, None] + b[:, None] * grid[None, :, :1] + c[:, None] * grid[None, :, 1:]).reshape(-1, 3)
    least = np.array([np.linalg.norm(everywhere - one, axis=1).min() for one in some])
    assert (np.abs(far) <= least + 1e-9).all() and (least - np.abs(far)).max() < 0.0006, (np.abs(far) - least).max()
    # Out of the neck or in it.
    inside = np.hypot(some[:, 0] / np.interp(some[:, 2], BUST[::-1, 0], BUST[::-1, 1]), some[:, 1] / np.interp(some[:, 2], BUST[::-1, 0], BUST[::-1, 2]))
    clear = np.abs(inside - 1) > 0.15
    assert ((far < 0) == (inside < 1))[clear].all()


def test_the_tree_and_every_face_say_the_same():
    """In Blender there is no tree. With a few big faces among the small ones, as where a cloth of large squares lies on the skin."""
    points, faces = PLAIN[0], PLAIN[1]
    corners = np.array([(-0.3, -0.12, 1.15), (0.3, -0.12, 1.15), (0.3, -0.12, 1.45), (-0.3, -0.12, 1.45)])
    surface = jewels.Surface(np.concatenate([points, corners]), np.concatenate([faces, len(points) + np.array([(0, 1, 2), (0, 2, 3)])]))
    places = points[::37] + np.random.default_rng(3).normal(0, 0.012, (len(points[::37]), 3))
    tree = surface.nearest(places)
    found, sure = surface.by_the_tree(places, 32)
    assert jewels.cKDTree and sure.mean() > 0.9 and np.isin(len(surface.faces) - 1, found), sure.mean()
    known, jewels.cKDTree = jewels.cKDTree, None
    try:
        slow = surface.nearest(places)
    finally:
        jewels.cKDTree = known
    assert np.allclose(tree[0], slow[0], atol=1e-12) and np.allclose(tree[2], slow[2], atol=1e-12)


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
    """The necklace of the cast had more triangles than the whole body of who wears it."""
    for name, made in MADE.items():
        assert made.triangles == sum(len(face) - 2 for face in made.faces) <= jewels.TRIANGLES_MOST["string"] <= 2000, (name, made.triangles)


def test_pearls_lie_on_the_neck_and_not_over_it():
    for name, made in STRINGS.items():
        _, _, far, _, _ = NECKS[name].lies_on.nearest(made.at)
        # Between two straps it hangs as far off as they are thick, and behind it goes over the bow.
        off, most = (0.003, 0.5) if name == "with a strap" else (0, 0.7)
        assert np.mean(far < 1.25 * made.size + off) > most, f"{name}: the string floats: {np.round(far / made.size, 1)}"


def once_round(neck, made, name, low=STYLE["low"]):
    """Whether a string is one closed line round the base of a neck, outside of what it lies on, with nothing between one pearl and the next."""
    steps = np.linalg.norm(made.at - np.roll(made.at, -1, axis=0), axis=1) / (made.size + np.roll(made.size, -1))
    assert 0.93 < steps.min() and steps.max() < 1.08, (name, steps.min(), steps.max())
    room = (neck.lies_on.nearest(made.at)[2] / made.size).min()
    assert room > 0.85, f"{name}: a pearl has its middle {room:.2f} of its half out of the skin"
    # Once round, and never back.
    off = made.at - neck.base
    turn = np.arctan2(off[:, 0], -off[:, 1])
    gone = (np.roll(turn, -1) - turn + np.pi) % (2 * np.pi) - np.pi
    assert abs(gone.sum() - 2 * np.pi) < 1e-6 and gone.min() > 0, (name, np.degrees(gone.sum()), np.degrees(gone.min()))
    half = len(made.at) // 2
    front, back = made.at[0], made.at[half]
    assert abs(front[0] - neck.base[0]) < 0.006 and front[1] < neck.base[1] < back[1] and back[2] > neck.base[2] + 0.008, (name, front, neck.base, back)
    # As low before as its style says, and nowhere lower: it hangs to no side. As far to the left as to the right.
    assert abs(neck.base[2] - front[2] - low * neck.apart) < 0.006 and made.at[:, 2].min() > front[2] - 0.003, (name, neck.base[2] - front[2], low * neck.apart)
    assert abs((made.at[:, 0].min() + made.at[:, 0].max()) / 2 - neck.base[0]) < 0.008, name


def test_the_string_goes_once_round_the_base_of_the_neck():
    """It hung over one shoulder in a heap: it had sunk from a ring in the air about the joints of the neck, that are at the chin on a long neck over low
    shoulders."""
    for name, made in STRINGS.items():
        once_round(NECKS[name], made, name)
        assert made.size.argmax() == 0 and made.size.argmin() == len(made.at) // 2, name
    once_round(NECKS["thick and leaning"], WOOD, "wood", jewels.BEADS["low"])
    for name, (rows, *_) in CAST.items():
        marks, base = np.array(rows), NECKS[name].base[2]
        jaw = np.diff(marks[:, 2]).argmax()
        # On the slope of the shoulders, and not up the neck nor out on them.
        wide = np.interp(base, marks[::-1, 0], marks[::-1, 1]) / marks[jaw + 1:, 1].min()
        assert 1.3 < wide < 1.5 and base < marks[jaw, 0] - 0.03, (name, base, wide)


def test_it_hangs_as_low_where_the_planes_end():
    """Under a neck that widens slowly, as Bia's does, the base lies low, and a plane through it that goes down more steeply stays inside of the chest: there the
    string is as low before as its style says too, for all of it lies lower."""
    near = copy.copy(NECKS["plain"])
    few = np.flatnonzero(near.drops < 0.8 * STYLE["low"] * near.apart).max() + 1
    near.drops, near.leans = near.drops[:few], near.leans[:few]
    made = jewels.string(near, STYLE)
    front, back = made.at[0], made.at[len(made.at) // 2]
    assert abs(near.base[2] - front[2] - STYLE["low"] * near.apart) < 0.003 and made.at[:, 2].min() > front[2] - 0.003, (near.base, front)
    assert back[2] > front[2] + 0.02 and (near.lies_on.nearest(made.at)[2] / made.size).min() > 0.85, (front, back)


def test_it_does_not_go_past_where_it_hangs_right():
    """As on Bia: what is asked for a little lower sinks twice as fast, and asked for lower still it is high again."""
    real, neck, asked = jewels.way_round, NECKS["plain"], []

    def way(neck, low, *rest):
        over = low - STYLE["low"] * neck.apart
        asked.append(over)
        return real(neck, low - 0.013 + (over if over < 0.016 else -over), *rest)

    jewels.way_round = way
    try:
        made = jewels.string(neck, STYLE)
    finally:
        jewels.way_round = real
    once_round(neck, made, "plain")
    assert max(asked) < 0.016 and abs(asked[-1] - asked[-2]) < 0.001, np.round(1000 * np.array(asked), 1)


def test_on_finished_bodies():
    folder = os.environ.get("TOON_BODIES")
    for path in sorted(Path(folder).glob("cast-*.glb")) if folder else ():
        neck = finished(path)
        for style in (STYLE, jewels.BEADS):
            made = jewels.string(neck, style)
            once_round(neck, made, path.stem, style["low"])
        print(f"   {path.stem}: {made.found}")


def test_a_pearl_knows_what_it_lies_on():
    """Its weights come from there: from the skin, or from the strap that lies on it."""
    for name, made in STRINGS.items():
        points = NECKS[name].lies_on.points
        under = (points[made.on] * made.shares[..., None]).sum(axis=1)
        assert np.allclose(np.linalg.norm(under - made.at, axis=1), np.abs(made.off), atol=1e-6) and np.allclose(made.shares.sum(axis=1), 1), name
        count, many = len(made.at), np.bincount(made.piece)
        assert len(many) == count + 1 and np.ptp(many[:count]) == 0 and many[count] == 3 * count, many
        assert np.allclose([made.points[(made.piece == number) & (made.of == number)].mean(axis=0) for number in range(count)], made.at, atol=1e-6)
    on_cloth = (STRINGS["with a strap"].on >= len(PLAIN[0])).all(axis=1)
    assert 4 <= on_cloth.sum() <= 20, on_cloth.sum()


def test_the_thread_goes_through_every_pearl():
    """Where two pearls part, in a shrug, one sees a thread and no hole: it goes with them, three points with each."""
    for name, made in {**STRINGS, "wood": WOOD}.items():
        thread, of = (some[made.piece == len(made.at)] for some in (made.points, made.of))
        for number, place in enumerate(made.at):
            own = thread[of == number]
            assert len(own) == 3 and np.allclose(own.mean(axis=0), place, atol=1e-6) and np.linalg.norm(own - place, axis=1).max() < 0.25 * made.size[number], (name, number)


def test_pearls_beside_each_other_go_together():
    held = np.zeros((40, 6))
    held[:20, 0], held[20:, 1] = 1, 1
    held[5], held[25] = (0.3, 0, 0.3, 0.2, 0.15, 0.05), (0, 0.3, 0.05, 0.2, 0.15, 0.3)
    even = jewels.eased(held)
    assert np.allclose(even.sum(axis=1), 1) and (even >= 0).all() and (even > 0).sum(axis=1).max() == 4
    # Before one pearl was held whole by one bone and the next by another, at 19 and 20, and where the string closes.
    assert np.abs(even - np.roll(even, 1, axis=0)).max() < 0.45 and np.allclose(even[12], held[12]) and 0 < even[0, 1] < even[39, 1]
    assert np.allclose(jewels.eased(np.tile(held[5], (40, 1)) * (1, 1, 1, 1, 1, 0)), held[5] * (1, 1, 1, 1, 1, 0) / 0.95)


def test_bones_take_places_along():
    places = np.array([(0.10, -0.05, 1.28), (0.0, 0.1, 1.4)])
    moves = goes(down=10, aside=30)
    there, way = jewels.taken(places, np.array([(0, 0, 1.0, 0), (0.5, 0.5, 0, 0)]), moves)
    assert there[0, 2] < places[0, 2] - 0.01 and np.allclose(there[0], (moves[2] @ (*places[0], 1))[:3]) and np.allclose(way[0], moves[2, :3, :3])
    assert np.allclose(there[1], (places[1] + (moves[1] @ (*places[1], 1))[:3]) / 2)


def test_the_string_is_even_as_one_sees_it():
    """Nobody is seen with the arms held out, as at rest: once the shoulders come down the skin between them and the neck is longer, and the pearls on it
    parted."""
    neck, rest = NECKS["plain"], STRINGS["plain"]
    share = jewels.eased((HOLDS[rest.on] * rest.shares[..., None]).sum(axis=1))
    poses = [(2, goes(down=22)), (1, goes(down=22, aside=12)), (1, goes(down=22, aside=-12))]
    made = jewels.worn(copy.deepcopy(rest), neck.lies_on, HOLDS, share, poses)

    def look(some, moves):
        """How far each pearl is from the next (1: they touch), and how far out of the skin it is, in its own size."""
        at = jewels.taken(some.at, share, moves)[0]
        far = jewels.Surface(jewels.taken(PLAIN[0], HOLDS, moves)[0], PLAIN[1]).nearest(at)[2]
        return np.linalg.norm(at - np.roll(at, -1, axis=0), axis=1) / (some.size + np.roll(some.size, -1)), far / some.size

    (before, _), (after, out) = look(rest, poses[0][1]), look(made, poses[0][1])
    assert np.abs(before - 1).max() > 0.12, f"this bust shows nothing: {before.min():.2f} to {before.max():.2f}"
    assert 0.92 < after.min() and after.max() < 1.08 and out.min() > 0.8 and np.median(out) < 1.15, (after.min(), after.max(), out.min(), np.median(out))
    for moves in (poses[1][1], poses[2][1], goes(down=4), goes(down=28)):
        gaps, out = look(made, moves)
        assert 0.75 < gaps.min() and gaps.max() < 1.25 and out.min() > 0.6, (gaps.min(), gaps.max(), out.min())
    # Each pearl went whole, with its bit of the thread, and one without any clip stays where it was laid.
    assert np.allclose(made.points - rest.points, (made.at - rest.at)[made.of], atol=1e-9)
    assert np.array_equal(jewels.worn(copy.deepcopy(rest), neck.lies_on, HOLDS, share, []).points, rest.points)


def test_it_goes_over_a_strap_and_a_bow():
    """A loop of a bow is a thin thing that stands in the air: pearls got caught in Ivone's, before and behind it."""
    made, neck = STRINGS["with a strap"], NECKS["with a strap"]
    assert len(neck.small) == len(BOW[0]) and not len(NECKS["plain"].small)
    under = neck.lies_on.nearest(made.at)[0]
    near = np.linalg.norm(under[:, None] - neck.small, axis=2) < 0.8 * made.size[:, None]
    over = made.off - np.where(near, neck.stands, 0).max(axis=1)
    assert near.any(axis=1).sum() >= 6 and (over / made.size).min() > 0.8, np.round(over / made.size, 2)
    lift = made.off - made.size
    assert np.abs(lift - np.roll(lift, 1)).max() < 0.005, f"it goes up and down over the bow: {np.round(1000 * lift, 1)}"
    _, _, over_strap, _, _ = jewels.Surface(*STRAP).nearest(made.at)
    near = np.abs(over_strap) < 1.4 * made.size
    assert near.sum() >= 4 and (over_strap[near] / made.size[near]).min() > 0.8, np.round(over_strap[near] / made.size[near], 2)


def test_its_map_is_small_and_light_from_above():
    picture = jewels.pearl_map(STRINGS["plain"], STYLE)
    rows = picture.mean(axis=(1, 2))
    assert picture.shape == (128, 128, 3) and 0.6 < picture.min() and picture.max() <= 1 and rows[-8:].mean() > rows[:40].mean() + 0.05
    # The two woods of the surfer's string lie side by side, and a bead has one of them.
    picture = jewels.pearl_map(WOOD, jewels.BEADS)
    assert picture[30:80, :64].mean() < 0.4 < 0.6 < picture[30:80, 64:].mean()
    columns = [WOOD.uv[[at for at, corner in enumerate(corner for face in WOOD.faces for corner in face) if WOOD.piece[corner] == bead], 0] for bead in (0, 1, 6)]
    assert columns[0].min() > 0.5 and columns[1].max() < 0.5 and columns[2].min() > 0.5
    # The painted light of a pearl is on its upper outer side.
    made = STRINGS["plain"]
    corners = np.array([corner for face in made.faces for corner in face])
    light = made.uv[:, 1] > 0.9
    up = (made.points[corners[light]] - made.at[made.piece[corners[light]]]) @ (0, 0, 1)
    assert up.min() > 0, up.min()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_jewels: ok")
