"""What people wear on the head, without Blender (`tools/toon_worn.py`): `python tests/test_toon_worn.py`.

What a player would see at once if it broke: a frame that cuts through the cheek or floats before the nose, an arm that misses the ear,
skin through the cloth of a cap, a brim over the brows, a hole where a piece is seen from its back. Every shape in the table is made
here on the egg with two ears of `toon_egg`, which has a nose, brows and lids that shut here, and on other heads: a bigger one, one
whose ears sit elsewhere. Nothing may stand on the numbers of one body."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "tools")]
import toon_hair_short as short  # noqa: E402
import toon_worn as worn  # noqa: E402
from toon_hair_base import unit  # noqa: E402
from toon_egg import APART, BROW, CROWN, EAR, EAR_HALF, EAR_OUT, EGG, MIDDLE, fan, over_the_egg, person  # noqa: E402

NOSE = np.array([0.0, -0.170, 1.470])
COLOURS = ("frame", "tip", "light", "glass", "cloth", "thread", "under", "lining", "band", "roughness")
# One of each shape in the table, by the first who wears it: the others differ in their colours.
STYLES = {}
for person_name, person_style in worn.PEOPLE.items():
    if all({k: v for k, v in one.items() if k not in COLOURS or one["kind"] == "band"} != {k: v for k, v in person_style.items() if k not in COLOURS or person_style["kind"] == "band"} for one in STYLES.values()):
        STYLES[f"{person_style['kind']} of {person_name}"] = person_style
STYLES["cap over the old hair"] = {**worn.CAP, **worn.OLD_HAIR}
# And what the people of Rio wear, as the table of them tells it.
RIO = {
    "round glasses": {"glasses": {"shape": "round", "colour": (150, 58, 52)}},
    "square glasses": {"glasses": {"shape": "square", "colour": (30, 40, 64), "thick": 1.25}},
    "dark glasses pushed up": {"glasses": {"shape": "square", "lens": (26, 22, 24), "up": True}},
    "boater": {"hat": {"shape": "boater", "colour": (244, 238, 222), "band": (170, 26, 34)}},
    "straw hat": {"hat": {"shape": "straw", "colour": (222, 186, 120), "band": (150, 60, 40)}},
    "whole cap": {"cap": {"colour": (250, 196, 40), "button": (30, 30, 34)}},
}
CM = worn.table_cm(SimpleNamespace(head=0.235, unit=APART))
STYLES.update({f"{name} of Rio": worn.of_rio(told, CM)[0] for name, told in RIO.items()})


def head(times=1.0, hair=None, ears=0.0):
    """The egg with a nose, as a `Face`. Where nothing may touch: its skin, the brows, and the lids, that stand 16 mm before the middle of the
    globes when they are shut. `ears`: how much higher than on the egg they sit."""
    points, faces, eyes, apart, _ = person(1.0)
    if ears:
        # Those of the egg pushed in, and others pushed out.
        old, new = (np.clip((1 - np.linalg.norm((points[:, 1:] - EAR - (0, up)) / EAR_HALF, axis=1)) / 0.25, 0, 1) for up in (0.0, ears))
        points[:, 0] += np.sign(points[:, 0]) * EAR_OUT * (np.abs(points[:, 0]) > 0.04) * (new - old)
    away = np.hypot(points[:, 0] / 0.013, np.maximum(NOSE[2] - points[:, 2], (points[:, 2] - NOSE[2]) / 3.0) / 0.012)
    points[:, 1] -= (points[:, 1] < MIDDLE[1]) * 0.024 * np.exp(-away ** 2)
    x = np.linspace(0.012, 0.052, 21)
    brow = np.concatenate([np.stack([hand * x, np.interp(x, (0, 0.055), (-0.158, -0.135)), BROW - 0.004 * (x / 0.052) ** 2 + up], axis=1) for hand in (-1, 1) for up in (-0.006, 0.0)])
    near = points[(points[:, 1] < eyes[1] + 0.05) & (np.abs(points[:, 2] - eyes[2]) < 0.06)]
    turn, fall = np.meshgrid(np.linspace(0, 2 * np.pi, 24), np.linspace(0, 1.0, 8))
    lid = 0.016 * np.stack([np.sin(fall) * np.cos(turn), -np.cos(fall), np.sin(fall) * np.sin(turn)], axis=-1).reshape(-1, 3)
    front = np.concatenate([near, brow] + [eyes + (hand * apart / 2, -0.012, 0) + lid for hand in (-1, 1)])
    foot = np.array([0, 0, 1.36])
    grown = lambda some: foot + (np.asarray(some, float) - foot) * times
    return worn.Face(grown(points), faces, grown(eyes), apart * times, grown(front), grown(brow), grown(NOSE + (0, -0.004, 0)), (grown(hair[0]), hair[1]) if hair else None)


FACE = head()
MADE = {name: worn.KINDS[style["kind"]][0](FACE, style) for name, style in STYLES.items()}
of_kind = lambda kind: [(name, style, MADE[name]) for name, style in STYLES.items() if style["kind"] == kind]
SEEN = lambda points: (np.asarray(points) - FACE.middle) / FACE.apart


def pieces(made):
    """The points and the triangles of each piece."""
    triangles = fan(made.faces)
    whose = made.piece[triangles[:, 0]]
    return [(made.points, triangles[whose == number]) for number in range(made.piece.max() + 1)]


def test_everybody_wears_something_there_is():
    for name, style in worn.PEOPLE.items():
        assert style["kind"] in worn.KINDS and set(worn.KINDS) == set(worn.NAMES) == set(worn.OLD) == set(worn.TRIANGLES_MOST), name
        assert worn.NAMES[style["kind"]].startswith(worn.OLD[style["kind"]]), name


def test_every_piece_is_closed_and_looks_outwards():
    for name, made in MADE.items():
        sides = [side for face in made.faces for side in zip(face, face[1:] + face[:1])]
        assert len(set(sides)) == len(sides) and {(b, a) for a, b in sides} == set(sides), f"{name}: a hole in it"
        for number, (points, triangles) in enumerate(pieces(made)):
            a, b, c = np.moveaxis(points[triangles] - points[triangles].mean(axis=(0, 1)), 1, 0)
            assert (a * np.cross(b, c)).sum() > 0, f"{name}: piece {number} looks inwards"


def test_they_stay_within_what_they_may_cost():
    for name, style in STYLES.items():
        assert MADE[name].triangles == len(fan(MADE[name].faces)) <= worn.TRIANGLES_MOST[style["kind"]], (name, MADE[name].triangles)


def test_the_map_is_laid_and_painted():
    for name, style in STYLES.items():
        made, paint = MADE[name], worn.KINDS[style["kind"]][1]
        assert len(made.uv) == sum(len(face) for face in made.faces) and 0 <= made.uv.min() and made.uv.max() <= 1, name
        if paint:
            picture = paint(made, style)
            assert picture.shape[0] == picture.shape[1] in (512, 1024) and picture.shape[2] == 3 and 0 <= picture.min() and picture.max() <= 1, name
            assert np.ptp(picture[..., 1]) > 0.05, f"{name}: one colour all over"


def test_a_bigger_head_wears_the_same():
    """Everything counts in the distance between the eyes: a head made bigger by the body step gets the same things bigger."""
    big, first = head(1.15), {}
    for name, style in STYLES.items():
        if first.setdefault(style["kind"], name) != name:
            continue
        one, two = ((made.points - face.middle) / face.apart for face, made in ((FACE, MADE[name]), (big, worn.KINDS[style["kind"]][0](big, style))))
        assert np.abs(one - two).max() < 0.03, (name, np.abs(one - two).max())


# ---- glasses

def rims(style):
    front = worn.Front(FACE, style)
    return front, np.concatenate([front.ring * (hand, 1, 1) for hand in (1, -1)])


def test_a_frame_is_clear_of_the_face_in_all_its_shapes():
    """`Face.front` holds the skin, the brows and the lids wherever the shape keys take them."""
    both = np.concatenate([FACE.front, FACE.front * (-1, 1, 1)])
    for name, style, made in of_kind("glasses"):
        front, ring = rims(style)
        far = np.linalg.norm(both[:, None] - ring[None], axis=2).min(axis=1)
        assert far.min() >= 0.99 * style["rim"], f"{name}: the rim goes {style['rim'] - far.min():.3f} into the face"
        assert far.min() < 3 * style["rim"], f"{name}: the frame floats {far.min():.3f} before the face"
        # Behind a lens the lids have room, whether there is glass in it or not.
        across, up, ahead = ((FACE.front - front.middle) @ front.axes.T).T
        behind = np.hypot(across, up) < 0.9 * style["size"]
        assert behind.sum() > 50 and ahead[behind].max() < -0.025, (name, ahead[behind].max())
        # The bridge goes over the nose, not through it.
        bridge = SEEN(made.points[made.piece == (4 if style["lens"] else 2)])
        assert (bridge[:, 1] < FACE.ahead(bridge[:, 0], bridge[:, 2])).all() and np.abs(bridge[:, 0]).max() < 0.35, name


def test_an_arm_of_rio_is_one_straight_bar():
    """As on the pictures of the owner: it rises from the rim, more on a round frame than on a square one, passes the temple and ends in the head before the ear
    and over it, where the hair is."""
    for name in ("round glasses of Rio", "square glasses of Rio"):
        style = STYLES[name]
        marks, _ = worn.arm_path(FACE, style, worn.Front(FACE, style).at_turn(style["hinge"]), worn.lens_axes(style)[0])
        path = worn.smooth_path(marks, 60)
        way = path[-1] - path[0]
        assert abs(np.degrees(np.arctan2(way[2], way[1])) - style["slant"]) < 0.5, (name, way)
        off = np.linalg.norm(np.cross(path - path[0], unit(way)), axis=1)
        assert off.max() < 0.05 * np.linalg.norm(way), f"{name}: it is bent by {off.max():.3f}"
        out = path[:, 0] - FACE.side(path[:, 1], path[:, 2])
        assert out[:int(0.75 * len(out))].min() > style["arm"][1], f"{name}: it goes through the temple, {out[:int(0.75 * len(out))].min():.3f}"
        assert out[-1] < -style["arm"][1], f"{name}: one sees its end, {out[-1]:.3f}"
        assert path[-1, 1] < FACE.ear_front and path[-1, 2] > FACE.ear_top, (name, path[-1], FACE.ear_front, FACE.ear_top)
    assert STYLES["round glasses of Rio"]["slant"] > STYLES["square glasses of Rio"]["slant"] + 3


def test_an_arm_goes_over_its_ear():
    for name, style, _ in of_kind("glasses"):
        if "slant" in style:
            continue
        marks, number = worn.arm_path(FACE, style, worn.Front(FACE, style).at_turn(style["hinge"]), worn.lens_axes(style)[0])
        path = FACE.middle + FACE.apart * worn.smooth_path(marks, 60)
        there = path[np.abs(path[:, 1] - EAR[0]) < 0.6 * EAR_HALF[0]]
        assert there[:, 2].min() > EAR[1] + 0.6 * EAR_HALF[1], f"{name}: the arm goes through the ear"
        assert path[-1, 1] > EAR[0] + EAR_HALF[0] and path[-1, 2] < EAR[1] + EAR_HALF[1], f"{name}: the arm does not go down behind the ear"
        # Out of the skull all the way, and at the ear not far from it.
        out = over_the_egg(path)
        assert out.min() > 0 and out[np.argmin(np.linalg.norm(path - FACE.middle - FACE.apart * marks[number], axis=1))] < 0.09 * APART, (name, out.min())


def test_a_lens_swells_to_the_front_and_lets_one_see_through():
    """Every pair has glass in it, as a mesh of its own: a clear one hides next to nothing of the eye behind it and has its light beside the eye, a dark one is dark, but not a wall."""
    for name, style, made in of_kind("glasses"):
        front, _ = rims(style)
        assert made.lens.any() and style["lens"] in (True, "clear"), name
        left = made.points[made.lens & (made.points[:, 0] > FACE.middle[0])]
        ahead = ((left - FACE.middle) / FACE.apart - front.middle) @ front.axes[2]
        assert 0.02 < ahead.max() < 0.08 and ahead.min() > -0.02, (name, ahead.min(), ahead.max())
        frame, glass = worn.parted(made)
        assert len(frame.faces) + len(glass.faces) < len(made.faces) and not made.lens[frame.which].any() and made.lens[glass.which].all(), name
        assert np.array_equal(made.points[glass.which], glass.points) and len(glass.uv) == sum(map(len, glass.faces)) and 0 <= glass.uv.min() < 0.05 and 0.95 < glass.uv.max() <= 1, name
        triangles = fan(glass.faces)
        a, b, c = np.moveaxis(glass.points[triangles], 1, 0)
        assert (np.cross(b - a, c - a)[:, 1] < 0).mean() > 0.99, f"{name}: one sees a pane from the front"
        picture = worn.glass_map(style)
        veil = picture[..., 3]
        size = len(veil)
        behind = np.median(veil[int(0.35 * size):int(0.65 * size), int(0.35 * size):int(0.65 * size)])
        assert picture.shape == (size, size, 4) and 0 <= picture.min() and picture.max() <= 1, name
        assert 0.05 < behind < 0.16 and veil.max() > 0.6 if style["lens"] == "clear" else 0.75 < behind < 0.92, (name, behind, veil.max())
        if style["lens"] is True:
            picture = picture[..., :3]
            # A band of sky in it; those of Rio lie on the hair as one dark shape, with next to none.
            assert np.median(picture) < 0.25 and picture.max() > (0.25 if "glint" not in style else 1.15 * np.median(picture)), (name, np.median(picture), picture.max())


def test_clear_glasses_sit_as_high_as_the_brow():
    """The upper rim lies on the brow of whoever wears them, as on the pictures of the owner, and the eye stays well within the glass, however high a brow is."""
    style = STYLES["round glasses of Rio"]
    heights = []
    for lift in (-0.40, -0.08, 0.0, 0.06, 0.60):
        face = copy.copy(FACE)
        face.brows = FACE.brows + (0, 0, lift)
        front = worn.Front(face, style)
        half = front.outline[:, 1].max()
        heights.append(front.middle[2])
        share = 0.5 + front.middle[2] / (2 * half)
        assert 0.32 < share < 0.76, f"the eye is {share:.2f} of the way down the glass"
        wanted = face.brow([style["apart"] / 2])[0] + style["brow"]
        if style["drop"] < wanted - half < style["drop"] + style["rise"]:
            assert abs(front.middle[2] + half - wanted) < 0.02, "the rim is not on the brow"
    assert (np.diff(heights) > -1e-6).all() and heights[-1] - heights[0] > 0.12, heights


def test_both_sides_of_a_frame_are_one_mirrored():
    for name, _, made in of_kind("glasses"):
        flat = np.round((made.points - FACE.middle) / FACE.apart, 6)
        assert {tuple(row) for row in flat} == {tuple(row) for row in np.round(flat * (-1, 1, 1), 6) + 0.0}, name


def hair_over(times=1.16):
    """An egg of hair over the head, down to the ears."""
    turn, fall = np.meshgrid(np.arange(48) * 2 * np.pi / 48, np.linspace(0.02, 0.62 * np.pi, 30))
    points = MIDDLE + times * EGG * np.stack([np.sin(fall) * np.cos(turn), np.sin(fall) * np.sin(turn), np.cos(fall)], axis=-1).reshape(-1, 3)
    row, column = np.meshgrid(np.arange(29), np.arange(48), indexing="ij")
    a, b = row * 48 + column, row * 48 + (column + 1) % 48
    return points, np.concatenate([np.stack([a, a + 48, b], -1), np.stack([b, a + 48, b + 48], -1)], axis=0).reshape(-1, 3)


def test_arms_go_over_the_ears_where_no_hair_hides_them():
    points, faces = hair_over()
    high = points[faces].min(axis=1)[:, 2]
    for name in ("round glasses of Rio", "square glasses of Rio"):
        style, straight = STYLES[name], MADE[name]
        under = worn.glasses_with(FACE, style, (points, faces))
        assert np.array_equal(under.points, straight.points), f"{name}: with hair over their ends they are as on the pictures"
        end = straight.points[:, 2][straight.points[:, 1] > straight.points[:, 1].max() - 0.004].max()
        # Without any hair, and with some on the top of the head alone.
        for hair in (None, (points, faces[high > end + 0.012])):
            over = worn.glasses_with(FACE, style, hair)
            ends = over.points[over.points[:, 1] > EAR[0] + EAR_HALF[0]]
            assert len(ends) and ends[:, 2].min() < EAR[1] + EAR_HALF[1] and {*np.sign(ends[:, 0])} == {-1, 1}, f"{name}: both go down behind the ear"
            # (The inner side of a tip presses on the skin, by a millimetre.)
            assert over_the_egg(over.points).min() > -0.0015, f"{name}: they go into the head, {over_the_egg(over.points).min():.4f}"


def test_glasses_lie_on_the_hair():
    points, faces = hair_over()
    out = lambda some: np.linalg.norm((some - MIDDLE) / EGG, axis=1) / 1.16 - 1
    for name, style, made in of_kind("glasses"):
        if not style["pushed"]:
            continue
        laid = worn.glasses_on(FACE, style, points, faces)
        # The same mesh, point for point, and near enough the same map: the step of the hair only moves it.
        assert laid.faces == made.faces and np.abs(laid.uv - made.uv).max() < 0.08, (name, np.abs(laid.uv - made.uv).max())
        lens = laid.points[laid.lens]
        assert lens[:, 2].min() > BROW + 0.03 and lens[:, 1].max() < MIDDLE[1], f"{name}: the lenses are not over the forehead"
        assert -0.05 < out(lens).min() and out(lens).max() < 0.30, (name, out(lens).min(), out(lens).max())
        # The arms run on the hair, and only their ends go in.
        arm = laid.points[~laid.lens & (np.abs(laid.points[:, 0]) > 0.9 * APART)]
        assert len(arm) > 40 and np.median(out(arm)) > 0 and (out(arm) < -0.04).mean() < 0.35, (name, np.median(out(arm)), (out(arm) < -0.04).mean())


# ---- caps

def test_a_cap_and_a_hat_stand_clear_of_the_head():
    for kind in ("cap", "hat"):
        for name, style, made in of_kind(kind):
            above = made.points[made.points[:, 2] > FACE.middle[2] + FACE.apart * (made.crown.edge(np.pi) + 0.05)]
            assert over_the_egg(above).min() > 0.5 * style["room"] * APART, (name, 1000 * over_the_egg(above).min())
            assert made.points[:, 2].max() < CROWN + 0.6 * APART, f"{name}: a tower"


def test_a_cap_leaves_the_brows_and_the_ears_free():
    """Seen from the front, at the height of the eyes; and on a head whose ears sit elsewhere its edge goes where they are."""
    for name, style, made in of_kind("cap"):
        places, brows = SEEN(made.points), FACE.brows
        for x in np.arange(0.18, 0.76, 0.04):
            near = np.abs(np.abs(places[:, 0]) - x) < 0.05
            assert places[near & (places[:, 1] < FACE.skull.middle[1] - 0.8), 2].min() > brows[np.abs(np.abs(brows[:, 0]) - x) < 0.03, 2].max(), f"{name}: the brim hides the brow {x:.2f} from the middle"
        for up in (0.0, 0.012):
            face = head(ears=up)
            crown = worn.Crown(face, style)
            turn = np.arctan2(1.0, face.skull.middle[1] - np.linspace(face.ear_front, face.ear_back, 7))
            over = crown.edge(turn).min() - face.ear_top
            assert np.isclose(face.ear_top - FACE.ear_top, up / APART, atol=0.04) and 0.05 < over < 0.45, (name, up, over)


def test_a_cap_is_a_little_too_big():
    """As the hats of toys are: off the head by a finger all round, not by a hand."""
    for name, _, made in of_kind("cap"):
        out = over_the_egg(FACE.middle + FACE.apart * made.crown.smooth(np.radians([0, 60, 90, 130, 180, -130, -90, -60]), 0.15)) / APART
        assert 0.10 < out.min() and out.max() < 0.45, (name, out)


def test_the_seams_lie_deeper_than_the_cloth_beside_them():
    for name, style, made in of_kind("cap"):
        crown, rise = made.crown, np.full(6, 0.5)
        far = lambda turn: np.linalg.norm(crown.at(turn, rise) - crown.smooth(turn, rise), axis=1) * np.sign(((crown.at(turn, rise) - crown.smooth(turn, rise)) * crown.out(turn, rise)).sum(axis=1))
        seams = np.radians(60.0 * np.arange(6))
        assert (far(seams) < -0.5 * style["panels"][1]).all() and (far(seams + np.radians(30)) > 0.5 * style["panels"][0]).all(), name


def test_the_brim_hangs_at_its_sides_and_has_a_thick_even_edge():
    for name, style, made in of_kind("cap"):
        brim, side = made.brim, np.linspace(-1, 1, 81)
        edge = brim.at(side, np.ones(81))
        # Lowest at the sides, and there is no step in its line: it never turns by more than some degrees from one place to the next.
        assert edge[40, 2] - edge[:, 2].min() > 0.15 and edge[:, 1].argmin() == 40, name
        ways = np.diff(base_even(edge, 81), axis=0)
        ways /= np.linalg.norm(ways, axis=1, keepdims=True)
        assert np.degrees(np.arccos(np.clip((ways[1:] * ways[:-1]).sum(axis=1), -1, 1))).max() < 14, name
        assert 0.0028 < style["brim"][5] * APART < 0.0045, f"{name}: the edge is {1000 * style['brim'][5] * APART:.1f} mm thick"


def base_even(line, count):
    return worn.base.even(line, count)


def test_the_opening_behind_is_open_over_a_strap():
    middle, out, wide, tall = next(made for _, style, made in of_kind("cap") if style["open"]).crown.hole()
    for name, style, made in of_kind("cap"):
        triangles, across = fan(made.faces), np.cross((0, 0, 1.0), out)
        up = np.cross(out, across)
        # How far from outside one looks in at a place of the opening: across it, and up from its middle.
        looks = lambda side, high: worn.first_hit(SEEN(made.points), triangles, [middle + across * side * wide + up * high * tall + out], -out)[0] - 1.0
        for place in ((0, 0), (0.75, 0), (-0.75, 0), (0, 0.7), (0, -0.7), (0.5, 0.5), (-0.5, -0.5)):
            assert (looks(*place) > 0.8) == bool(style["open"]), f"{name}: something closes the opening at {place}, or it has one and must not"
        if not style["open"]:
            continue
        assert looks(0, -1.5) < 0.3 and looks(0, 1.6) < 0.4 and looks(1.5, 0) < 0.5, f"{name}: no strap under it, or no cloth over it and beside it"
        # A ponytail goes through it where the module says there is room for one.
        assert out[1] > 0.7 and np.allclose((middle[0], middle[2] - FACE.ear_top, 2 * tall), (0, 0.42, 0.36), atol=0.02) and abs(2 * wide - 1.1) < 0.15, (name, middle, out, wide, tall)


def test_one_sees_the_inside_of_a_cap():
    """Under the brim and through the opening there are faces that look at whoever looks in."""
    for name, _, made in of_kind("cap"):
        triangles = fan(made.faces)
        a, b, c = np.moveaxis(made.points[triangles], 1, 0)
        normal, middle = np.cross(b - a, c - a), (a + b + c) / 3
        down = normal[:, 2] / np.maximum(np.linalg.norm(normal, axis=1), 1e-12) < -0.7
        assert (down & (middle[:, 1] < MIDDLE[1] - 1.2 * EGG[1])).sum() > 40, f"{name}: no under side to the brim"
        assert (((normal * (middle - MIDDLE)).sum(axis=1) < 0) & (middle[:, 2] > BROW + 0.03)).sum() > 100, f"{name}: no inside"


# ---- the hat, the band, the stud

def test_a_hat_goes_over_the_hair_that_stays():
    points, faces = hair_over(1.10)
    style = worn.PEOPLE["mariana"]
    made = worn.hat(head(hair=(points, faces)), style)
    under = points[points[:, 2] > FACE.middle[2] + FACE.apart * (made.crown.edge(0.0) + 0.05)]
    # From every place of the hair one meets the hat on the way out.
    ways = under - MIDDLE
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    met = np.array([worn.first_hit(made.points, fan(made.faces), [start], way)[0] for start, way in zip(under[::9], ways[::9])])
    assert np.isfinite(met).all() and met.min() > 0.2 * style["room"] * APART, met.min()


def test_a_hat_has_a_broad_brim_and_a_ribbon():
    for name, style, made in of_kind("hat"):
        assert np.ptp(SEEN(made.points)[:, 0]) / 2 - made.crown.halves[0] > max(0.45, 0.88 * style["brim"][0]), (name, np.ptp(SEEN(made.points)[:, 0]) / 2, made.crown.halves)
        picture, (left, bottom, right, top) = worn.hat_map(made, style), worn.HAT_CELLS["ribbon"]
        ribbon = picture[int((bottom + top) / 2 * len(picture)), len(picture) // 2]
        assert np.abs(ribbon - style["band"]).max() < 0.12 and picture[int(0.9 * len(picture)), int(0.36 * len(picture))].mean() > 0.4, name


def test_nothing_of_the_inside_of_a_hat_comes_out():
    """Its inner wall once began too high, a third up the crown, and came out through the straw and the ribbon on its way down to the brim."""
    for name, style, made in of_kind("hat"):
        triangles, crown = fan(made.faces), made.crown
        foot, half = crown.smooth(np.zeros(1), np.zeros(1))[0, 2], style["brim"][3] / 2
        for turn in np.radians([0, 40, 90, 140, 180, 250]):
            if style["bow"] and abs(np.degrees(turn) - style["bow"][0]) < 40:
                continue
            way, low = np.array([np.sin(turn), -np.cos(turn), 0.0]), float(crown.edge(turn))
            for up in np.linspace(half + 0.03, style["ribbon"][0] - 0.02, 5):
                wall = float(np.linalg.norm((crown.smooth(np.array([turn]), crown.rise_at(np.array([turn]), low + up))[0] - (0, crown.middle, 0))[:2]))
                # From right before it: from farther out one would meet a brim that rolls up, or one that rises to the front.
                start = np.array([0, crown.middle, low + up]) + (wall + style["ribbon"][1] + 0.05) * way
                out = style["ribbon"][1] + 0.05 - worn.first_hit(SEEN(made.points), triangles, [start], -way)[0]
                assert abs(out - style["ribbon"][1]) < 0.012, f"{name}: {out:.3f} out of the straw, {np.degrees(turn):.0f} degrees round and {up:.2f} up"


def test_a_boater_is_one_stiff_thing():
    """Its brim lies in one plane and its top in another beside it, tipped back a little; its walls are as tall before as behind, whatever head is in it."""
    for name in ("boater of Rio", "straw hat of Rio"):
        style, made = STYLES[name], MADE[name]
        places, crown = SEEN(made.points), made.crown
        far = np.hypot(places[:, 0], places[:, 1] - crown.middle)
        # How high a place is in the hat as it would stand on a table.
        level = places[:, 2] - crown.slope * (crown.middle - places[:, 1])
        top = level[(level > crown.top - 0.25) & (far < 0.6)]
        assert np.ptp(top[top > top.max() - 0.12]) < 0.10, f"{name}: its top is not flat"
        brim = far > crown.reach(np.arctan2(places[:, 0], crown.middle - places[:, 1])) + 0.15
        assert brim.sum() > 100 and np.ptp(level[brim]) < 1.6 * style["brim"][3], f"{name}: its brim is not flat: {np.ptp(level[brim]):.3f}"
        assert abs(top.max() - level[brim].mean() - style["tall"]) < 0.05, f"{name}: not as tall as told"
        assert 5 < np.degrees(np.arctan(crown.slope)) < 15 and made.triangles < 2500


def test_a_boater_sits_high():
    """On the pictures of the owner its band is just over the edge of the hair."""
    for name in ("boater of Rio", "straw hat of Rio"):
        made = MADE[name]
        assert float(made.crown.edge(np.zeros(1))[0]) - FACE.brow([0.5])[0] > 0.5, f"{name}: low on the forehead"


def test_no_lock_comes_through_a_lens():
    """Glasses pushed up near the top of the head, on hair with a lock that stands out by 12 mm right where a lens lies: they go over it."""
    style = STYLES["dark glasses pushed up of Rio"]
    points, faces = hair_over()
    first = worn.glasses_on(FACE, style, points, faces)
    middle = first.points[first.lens & (first.points[:, 0] > 0)].mean(axis=0)
    out = MIDDLE + (points - MIDDLE) * (1 + 0.012 / 0.12 * np.exp(-(np.linalg.norm(points - middle, axis=1) / 0.016) ** 2))[:, None]
    laid = worn.glasses_on(FACE, style, out, faces)
    for some, hair in ((first, points), (laid, out)):
        lens = some.points[some.lens]
        away = unit(lens.mean(axis=0) - MIDDLE)
        # Seen from outside every place of a lens comes before the hair.
        over = worn.first_hit(hair, faces, lens + 0.3 * away, -away) - 0.3
        assert over.min() > -0.0015, f"a lock comes {-1000 * over.min():.1f} mm through a lens"
        assert lens[:, 2].max() > CROWN - 0.02, "not near the top of the head"
    assert np.linalg.norm(laid.points - first.points, axis=1).mean() > 0.003, "the lock lifts them"


def test_only_what_is_cloth_throws_no_light_back():
    """A cloth that shines comes out paler than its colour; metal, glass, plastic and straw would look like paper without it."""
    for name, style in STYLES.items():
        assert ("shine" in style) == (style["kind"] not in ("cap", "band")), name
        assert 0 < style.get("shine", 0.5) <= 0.5, name


def test_what_the_table_tells_comes_out():
    """In the colours it names, and nothing for what this module does not make."""
    assert worn.of_rio({}, CM) == [] and worn.of_rio({"hoops": {"size": 1.5, "colour": (236, 184, 72)}, "studs": {"colour": (240, 240, 245)}}, CM) == []
    both = worn.of_rio({**RIO["round glasses"], **RIO["boater"]}, CM)
    assert [style["kind"] for style in both] == ["glasses", "hat"]

    def colour(what, cell):
        name = f"{what} of Rio"
        style = STYLES[name]
        picture, (left, bottom, right, top) = worn.KINDS[style["kind"]][1](MADE[name], style), worn.__dict__[{"glasses": "GLASSES", "cap": "CAP", "hat": "HAT"}[style["kind"]] + "_CELLS"][cell]
        size = len(picture)
        if cell == "crown":
            # Round, and what is beside it in its square is only there for the edge.
            left, bottom, right, top = left + 0.3 * (right - left), bottom + 0.3 * (top - bottom), right - 0.3 * (right - left), top - 0.3 * (top - bottom)
        return 255 * np.median(picture[int(bottom * size) + 2:int(top * size) - 2, int(left * size) + 2:int(right * size) - 2].reshape(-1, 3), axis=0)

    # A wire is painted darker than it is told: the lamps make it lighter, a round thing that it is.
    for what, told in (("round glasses", (150, 58, 52)), ("square glasses", (30, 40, 64))):
        share = colour(what, "rim") / told
        assert 0.68 < share.min() and share.max() < 0.92 and np.ptp(share) < 0.04, (what, share)
    for what, cell, told, near in (("boater", "ribbon", (170, 26, 34), 30), ("straw hat", "ribbon", (150, 60, 40), 30),
                                   ("whole cap", "button", (30, 30, 34), 12), ("whole cap", "crown", (250, 196, 40), 25), ("boater", "upper", (244, 238, 222), 30), ("straw hat", "upper", (222, 186, 120), 40)):
        assert np.abs(colour(what, cell) - told).max() < near, (what, cell, colour(what, cell), told)
    thin, thick = (worn.of_rio({"glasses": {"shape": "round", "colour": (0, 0, 0), "thick": much}}, CM)[0] for much in (0.8, 1.4))
    assert thin["rim"] < worn.CLEAR["rim"] < thick["rim"] and thin["arm"][0] < thick["arm"][0]
    # Straw is lighter than told and nearly plain: on the crown, away from the ribbon, one hardly sees its rows.
    for what, told in (("boater", (244, 238, 222)), ("straw hat", (222, 186, 120))):
        style = worn.of_rio(RIO[what], CM)[0]
        assert (np.array(style["cloth"]) > np.array(told) / 255).all() and style["plait"] < 0.35 * (1.0 if what == "straw hat" else 0.5), (what, style["cloth"], style["plait"])
    # The brim goes by the size of the head, not by how far apart the eyes are.
    wide = [worn.of_rio(RIO["straw hat"], worn.table_cm(SimpleNamespace(head=0.235, unit=unit)))[0]["brim"][0] * unit for unit in (0.06, 0.09)]
    assert np.isclose(*wide), wide


def test_a_band_lies_round_the_head():
    for name, style, made in of_kind("band"):
        cloth = made.points[made.piece == 0]
        out = over_the_egg(cloth[cloth[:, 2] > MIDDLE[2] - 0.03])
        assert out.min() > 0 and out.max() < 0.45 * APART, (name, out.min(), out.max())
        middle = cloth[np.abs(cloth[:, 0]) < 0.01]
        front, back = middle[middle[:, 1] < MIDDLE[1]], middle[middle[:, 1] > MIDDLE[1]]
        assert front[:, 2].min() > BROW + 0.003 and back[:, 2].mean() < FACE.middle[2], f"{name}: over the brows before, down in the nape behind"
        over_ear = cloth[np.abs(cloth[:, 1] - EAR[0]) < 0.5 * EAR_HALF[0]]
        assert over_ear[:, 2].min() > EAR[1] + 0.8 * EAR_HALF[1], f"{name}: it lies on the ear"


def test_the_stud_sits_in_the_wing_of_the_nose():
    for name, style, made in of_kind("stud"):
        middle, size = made.points.mean(axis=0), style["size"] * APART
        assert middle[0] > 0.004 and np.linalg.norm(middle - NOSE) < 0.03, (name, middle)
        # Half in the skin and half out of it.
        far = np.array([FACE.wing(*((point[1:] - FACE.middle[1:]) / FACE.apart)) for point in made.points]) * FACE.apart + FACE.middle[0]
        inside = made.points[:, 0] < far
        assert 0.15 < inside.mean() < 0.75 and np.ptp(made.points, axis=0).max() < 2.2 * size, (name, inside.mean())


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_worn: ok")
