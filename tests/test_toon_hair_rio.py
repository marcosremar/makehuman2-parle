"""The thirteen styles of the people of Rio, each on a made-up head with a body under it whose measures are written down."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_hair  # noqa: E402
import toon_hair_rio as rio  # noqa: E402
import toon_hair_scalp as scalps  # noqa: E402
from toon_egg import APART, BROW, CROWN, MIDDLE, inside_out, over_the_egg, person  # noqa: E402
from toon_torso import off_the_body, whole_person  # noqa: E402

BLACK, LIGHT = (46, 34, 29), (((96, 62, 42), (196, 142, 84)), ((92, 60, 40), (176, 124, 74)))
LOOKS = {
    "top": dict(line="straight", colour=(52, 36, 28), clump=1.15, tall=2.0, cut=160.6),
    "coils": dict(line="straight", colour=BLACK, tall=1.05, cut=160.4),
    "afro": dict(line="straight", colour=(44, 33, 28), tall=2.9, clump=1.3, grid=30),
    "curls": dict(colour=(88, 56, 38), long=20, lift=1.05, streaks=0.3, streak_colours=LIGHT, pitch=6.0, turn=0.8, points=30, thick=0.94, apart=2.2, locks=48),
    "waves": dict(colour=(66, 43, 32), tip=(118, 80, 52), long=31),
    "box_braids": dict(colour=BLACK, long=36, thick=0.46, locks=100, apart=1.75),
    "dreads": dict(line="straight", colour=BLACK, long=17, streaks=0.24, streak_colours=LIGHT),
    "cornrows": dict(line="straight", colour=BLACK, locks=11, ends=6.0, beads=((236, 184, 72), (200, 52, 44))),
    "puffs": dict(colour=BLACK, at=((-6.2, 5.6, 166.0), (6.5, 5.6, 166.0)), size=3.9, clump=1.25, tie=(240, 150, 30)),
    "ponytail": dict(colour=(98, 64, 43), tip=(150, 104, 66), long=26, tie=(236, 84, 96), groove=0.0, lines=40, line_depth=0.3),
    "short": dict(line="straight", colour=BLACK, way="front", lift=1.7, quiff=1.0),
    "turban": dict(colour=(206, 34, 56), flowers=((252, 238, 226), (250, 190, 50), (246, 130, 170))),
    "bun": dict(colour=(98, 64, 43), size=3.1, tie=(240, 150, 30)),
    "bald": dict(line="straight"),
}
HANGING = ("curls", "waves", "box_braids", "dreads", "ponytail")
MOST = 15000
POINTS, FACES, EYES, UNIT, BROWS = whole_person()


class Asked(dict):
    """A look that remembers which of its words were read."""
    read = None

    def __init__(self, *some, **words):
        super().__init__(*some, **words)
        self.read = set()

    def get(self, word, other=None):
        self.read.add(word)
        return super().get(word, other)

    def __getitem__(self, word):
        self.read.add(word)
        return super().__getitem__(word)


# One head for all of those with the same edge: the measuring takes longer than most of the hair.
SCALPS = {line: scalps.Scalp(POINTS, FACES, (EYES, UNIT), BROWS, line) for line in ("soft", "straight")}


def grown(style, **other):
    look = Asked({"style": style, **LOOKS[style], **other})
    scalp = SCALPS[look.get("line", "soft")]
    sheet = rio.STYLES[look["style"]](scalp, look)
    return sheet and sheet.made(scalp), scalp, look


HAIR = {style: grown(style) for style in LOOKS}


def pieces(hair):
    """Which piece each point is of: what hangs together by faces has one number."""
    number = np.arange(len(hair.points))
    while True:
        least = number.copy()
        for k in range(3):
            np.minimum.at(least, hair.faces[:, k], number[hair.faces].min(axis=1))
        if (least == number).all():
            return np.unique(number, return_inverse=True)[1]
        number = least


def test_every_style_is_there():
    assert set(rio.STYLES) == set(LOOKS) and HAIR["bald"][0] is None
    for style, (hair, _, _) in HAIR.items():
        if hair:
            assert 1500 < hair.triangles <= MOST and np.isfinite(hair.points).all(), (style, hair.triangles)
            assert len(hair.uv) == 3 * hair.triangles and hair.uv.min() >= 0 and hair.uv.max() <= 1, style
            assert hair.picture.shape == (1024, 1024, 3) and hair.picture.min() >= 0 and hair.picture.max() <= 1, style
            print("  ", style, hair.triangles, "triangles")


def test_nothing_lies_across_the_map():
    """What is painted of one face must not wipe out what others show: a face of the round map is small on it."""
    for style, (hair, scalp, _) in HAIR.items():
        if hair:
            corners = hair.uv.reshape(-1, 3, 2)
            wide = np.ptp(corners, axis=1).max(axis=1)[corners[:, :, 0].min(axis=1) > 0.25]
            assert (wide > 0.06).sum() <= 0.02 * len(wide), (style, int((wide > 0.06).sum()), len(wide))
            # Straight down there is only the inside of the neck, till hair hangs behind it.
            ways = hair.points - scalp.middle
            assert style in HANGING or not (ways[:, 2] < -0.93 * np.linalg.norm(ways, axis=1)).any(), style


def test_the_faces_look_outwards():
    """The game draws the front of a face only."""
    from types import SimpleNamespace
    for style, (hair, scalp, _) in HAIR.items():
        if hair:
            whole = SimpleNamespace(points=hair.points, faces=hair.faces.tolist(), piece=pieces(hair))
            assert not inside_out(whole, scalp.middle), (style, inside_out(whole, scalp.middle)[:5])
            if style == "box_braids":
                whole.faces = [face[::-1] for face in whole.faces]
                assert len(inside_out(whole, scalp.middle)) == whole.piece.max() + 1


def test_the_face_is_free():
    for style, (hair, _, _) in HAIR.items():
        if hair:
            ahead = hair.points[hair.points[:, 1] < MIDDLE[1]]
            face = (ahead[:, 2] < BROW + 0.15 * APART) & (ahead[:, 2] > 1.43) & (np.abs(ahead[:, 0]) < 0.75 * APART)
            assert not face.any(), (style, int(face.sum()), ahead[face][:3])


def test_dreads_that_meet_leave_no_bare_skin_at_the_parting():
    """`meets`: over the forehead no place of the parting is far from a lock, on either side; roots laid by chance leave gaps there."""
    bare = {}
    for meets in (False, True):
        hair, scalp, look = grown("dreads", meets=meets)
        middle = scalps.unit(rio.parted(scalp, 0.0, 0.3, aside=0.0, back=1.0).points)
        ways = (hair.points - scalp.middle) / scalp.cm
        for side in (-1, 1):
            mine = ways[side * ways[:, 0] > 0]
            near = np.linalg.norm(middle[:, None] * scalp.skin(middle)[0][:, None, None] - mine[None], axis=2).min(axis=1)
            bare[meets, side] = near.max()
        assert hair.triangles <= 1.05 * MOST and "meets" in look.read, hair.triangles
    assert max(bare[True, -1], bare[True, 1]) < 1.0 < max(bare[False, -1], bare[False, 1]), bare


def test_what_hangs_keeps_out_of_the_body():
    for style in HANGING:
        hair, scalp, _ = HAIR[style]
        points = hair.points
        low = points[points[:, 2] < 1.36]
        assert style in ("curls", "dreads") or len(low) > 50, (style, len(low))
        assert not len(low) or off_the_body(low).min() > -0.004, (style, off_the_body(low).min())
        # On the head only the roots and the edge of what lies under all of it are in the skin.
        head = points[points[:, 2] > 1.42]
        assert np.percentile(over_the_egg(head), 1) > -0.008, (style, np.percentile(over_the_egg(head), 1))


def test_what_hangs_keeps_out_of_the_arms():
    """The arms stand off in the scene and hang when people stand about: what falls beside them there lies before or behind them then."""
    thick, turn, joints, points, faces, share = 0.042, np.linspace(0, 2 * np.pi, 20, endpoint=False), {}, [POINTS], [FACES], [np.zeros((len(POINTS), 2))]
    for side, name in enumerate(("Left", "Right")):
        joint, way = np.array([0.13 * (1 - 2 * side), -0.035, 1.26]), np.array([0.96 * (1 - 2 * side), 0.0, -0.28])
        joints[name + "Arm"], joints[name + "ForeArm"] = joint, joint + 0.24 * way
        # A tube, its faces outwards.
        round_it = np.cos(turn)[:, None] * np.cross(way, (0, 1, 0)) + np.sin(turn)[:, None] * np.array([0.0, 1.0, 0.0])
        rows = np.concatenate([joint + far * way + thick * round_it for far in np.linspace(0, 0.24, 9)])
        a = (np.arange(8)[:, None] * 20 + np.arange(20)).ravel()
        b = (np.arange(8)[:, None] * 20 + (np.arange(20) + 1) % 20).ravel()
        sides = np.concatenate([np.stack([a, b, b + 20], axis=1), np.stack([a, b + 20, a + 20], axis=1)])
        corners = rows[sides]
        out = (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) * (corners.mean(axis=1) - rows.mean(axis=0))).sum()
        faces.append((sides if out > 0 else sides[:, ::-1]) + sum(len(one) for one in points))
        points.append(rows)
        share.append(np.tile(np.eye(2)[side], (len(rows), 1)))
    held = rio.arms_as_held(np.concatenate(points), np.concatenate(faces), np.concatenate(share), joints)
    assert len(held) == len(rio.ARMS)
    first, last, ways = len(POINTS), len(POINTS) + 160, []
    for (there, sides), (out, ahead) in zip(held, rio.ARMS):
        assert np.abs(there[:first] - POINTS).max() == 0 and sides.min() >= first and len(sides) == 640
        assert np.abs(there[first:first + 20].mean(axis=0) - joints["LeftArm"]).max() < 1e-9
        way = there[last:last + 20].mean(axis=0) - joints["LeftArm"]
        ways.append(way / 0.24)
        assert np.abs(np.degrees([np.arctan2(way[0], -way[2]), np.arctan2(-way[1], -way[2])]) - (out, ahead)).max() < 0.01 and abs(np.linalg.norm(way) - 0.24) < 1e-9, way

    def deep(hair):
        """How far the hair goes into the arms, metres."""
        found = []
        for way in ways:
            for side in (1, -1):
                from_it = hair.points - np.array([side, 1, 1]) * joints["LeftArm"]
                along = from_it @ (way * (side, 1, 1))
                beside = np.linalg.norm(from_it - along[:, None] * (way * (side, 1, 1)), axis=1)
                found.append((thick - beside)[(along > 0.01) & (along < 0.23)].max())
        return max(found)

    kept, _ = rio.grow(POINTS, FACES, (EYES, UNIT), BROWS, {"style": "box_braids", **LOOKS["box_braids"]}, None, held)
    # (Without the arms the braids do go into them: else this would ask nothing.)
    assert deep(HAIR["box_braids"][0]) > 0.012 and deep(kept) < 0.006, (deep(HAIR["box_braids"][0]), deep(kept))
    assert [rio.arm_of(bone) for bone in ("LeftArm", "RightHandIndex1", "LeftShoulderHelper", "LeftShoulder", "RightUpLeg", "Head")] == ["Left", "Right", "Left", None, None, None], [rio.arm_of(bone) for bone in ("LeftArm", "RightHandIndex1", "LeftShoulderHelper", "LeftShoulder", "RightUpLeg", "Head")]


def test_it_is_as_large_as_it_was_drawn():
    """Its height over the scalp, how far it reaches down, and where shaved sides begin."""
    over = {style: 100 * (hair.points[:, 2].max() - CROWN) for style, (hair, _, _) in HAIR.items() if hair}
    assert 0.5 < over["coils"] < 2.2 and 1.4 < over["top"] < 4.0 and 2.4 < over["afro"] < 5.0 and over["cornrows"] < 2.0 and over["puffs"] > 3 and 1.5 < over["turban"] < 8, over
    down = {style: 100 * (CROWN - HAIR[style][0].points[:, 2].min()) for style in HANGING}
    # (Long curls end in a bow, higher behind the neck than beside it: they no longer reach as far down as dreads.)
    assert down["box_braids"] > down["ponytail"] > 20 and down["waves"] > down["dreads"] > down["curls"] > 20, down
    for style in ("top", "coils"):
        hair, scalp, look = HAIR[style]
        assert scalp.on_common(hair.points)[:, 2].min() > look["cut"] - 4, (style, scalp.on_common(hair.points)[:, 2].min())
    # Under a cap nothing grows from the top, and what is there lies close.
    capped, scalp, _ = grown("box_braids", under=160.8, rise=0.05, way="back", long=30)
    assert capped.points[:, 2].max() < HAIR["box_braids"][0].points[:, 2].max() - 0.015


def bare_places(hair, scalp, deep=1.5, parts=8):
    """The share of the scalp more than `deep` within the edge of the hair over which there is no hair."""
    ways = scalps.ball(parts)[0]
    skin, depth = scalp.skin(ways)
    asked = (depth > deep) & (scalp.common(ways * skin[:, None])[:, 2] > 155)
    ways, skin = ways[asked], skin[asked]
    a, b, c = np.moveaxis(((hair.points - scalp.middle) / scalp.cm)[hair.faces], 1, 0)
    one, two = b - a, c - a
    covered = np.zeros(len(ways), bool)
    for number, way in enumerate(ways):
        # Where the way from the middle of the head goes through a face.
        beside = np.cross(way, two)
        size = (one * beside).sum(axis=1)
        size = np.where(np.abs(size) < 1e-9, 1e-9, size)
        first = -(a * beside).sum(axis=1) / size
        over = np.cross(-a, one)
        second, far = (over @ way) / size, (two * over).sum(axis=1) / size
        # (A hair wider than it is: many ways go right along an edge two faces share, and rounding let them out between the two.)
        covered[number] = ((first >= -1e-6) & (second >= -1e-6) & (first + second <= 1 + 1e-6) & (far > skin[number] + 0.02)).any()
    return 1 - covered.mean()


def test_no_skin_shows_between_what_hangs():
    """Not everybody has hair painted under it. (Without what lies on the scalp there are gaps: else this would ask nothing.)"""
    looks = {"curls": {}, "waves": {}, "short waves": dict(long=14, wave=0.3, lift=0.5, inward=1.7), "combed back": dict(long=24, way="back", wave=0.5, lift=0.6)}
    grown_so = lambda name: grown("curls" if name == "curls" else "waves", **looks[name])[:2]
    for name in looks:
        assert bare_places(*grown_so(name)) == 0, (name, bare_places(*grown_so(name)))
    for name, other in (("coils", dict(cut=None)), ("afro", {})):
        bare = bare_places(*grown(name, **other)[:2], 1.0, 14)
        assert bare == 0, (name, bare)
    kept, rio.cover = rio.cover, lambda *some: None
    try:
        assert max(bare_places(*grown_so(name)) for name in looks) > 0.01
    finally:
        rio.cover = kept


def test_coils_go_down_to_the_edge():
    """Unless somebody says where the sides are shaved."""
    look = {word: value for word, value in LOOKS["coils"].items() if word != "cut"}
    sheet = rio.coils(SCALPS["straight"], {"style": "coils", **look})
    low = lambda hair: SCALPS["straight"].on_common(hair.points)[:, 2].min()
    assert low(sheet.made(SCALPS["straight"])) < 153 < low(HAIR["coils"][0]) - 2, (low(sheet.made(SCALPS["straight"])), low(HAIR["coils"][0]))


def test_a_bigger_head_gets_bigger_hair():
    points, faces, eyes, unit, brows = person(1.5)
    big, scalp = rio.grow(points, faces, (eyes, unit), brows, {"style": "top", **LOOKS["top"]})
    small, own = rio.grow(*person()[:2], (EYES, UNIT), BROWS, {"style": "top", **LOOKS["top"]})
    tall = [np.ptp(hair.points[:, 0]) for hair in (big, small)]
    assert abs(tall[0] / tall[1] - 1.5) < 0.06, tall


def test_the_colours():
    """As dark as it was asked for, and light locks and tips where they were."""
    for style in ("box_braids", "waves", "curls"):
        hair, _, look = HAIR[style]
        strips = [scalps.light(hair.picture[:, 64 * k:64 * (k + 1)].reshape(-1, 3) * 255).mean(axis=0) for k in range(4)]
        assert 0.6 < strips[0].mean() / scalps.dyed(look.get("colour")).mean() < (4.5 if style == "waves" else 1.6), (style, strips[0], scalps.dyed(look.get("colour")))
        assert not look.get("streaks") or strips[2].mean() > 1.5 * strips[0].mean(), style
    # Dark hair has hardly any colour of its own, light hair keeps its colour.
    dark, fair = ((scalps.light(some), scalps.dyed(some)) for some in ((48, 35, 30), (206, 168, 92)))
    assert dark[1][0] / dark[1][2] < 0.75 * dark[0][0] / dark[0][2] and np.allclose(fair[1] / fair[0], fair[1][0] / fair[0][0], rtol=0.02), (dark, fair)
    red = HAIR["turban"][0].picture[256:, 256:].reshape(-1, 3)
    assert np.mean((red[:, 0] > 0.5) & (red[:, 1] < 0.35)) > 0.25, "the ground of the cloth"


def test_what_carries_it():
    """What hangs goes with the head at the ears and with the body from the shoulders down, evenly between them; hair on a raised arm would go
    up with the hand, so that it is the shoulder's."""
    hair, scalp, _ = HAIR["box_braids"]
    shares, z = scalp.hangs(hair.points), hair.points[:, 2]
    assert np.abs(shares.sum(axis=1) - 1).max() < 1e-9 and 1.27 < scalp.shoulders < 1.33, scalp.shoulders
    assert shares[z > scalp.head.ear_low, 0].min() > 0.999 and shares[z < scalp.shoulders, 2].min() > 0.999
    assert [rio.of_the_trunk(bone) for bone in ("Head", "Spine2", "LeftShoulder", "LeftArm", "RightForeArm", "RightHandIndex1", "RightElbowHelper", "LeftUpLeg")] == ["Head", "Spine2", "LeftShoulder", "LeftShoulder", *["RightShoulder"] * 3, "Hips"]
    parts = {"Spine2": np.array([1, 0.5, 0.2, 0]), "LeftArm": np.array([0, 0.5, 0, 0]), "Head": np.array([0, 0, 0.8, 1])}
    found = rio.held(parts, np.array([[1.0, 0, 0], [0, 0, 1], [0.25, 0.5, 0.25], [0, 0, 1]]), np.array([0, 0, 1.0, 1]))
    assert np.abs(sum(found.values()) - 1).max() < 1e-9 and found["Head"].round(2).tolist() == [1, 0, 0.8, 1] and found["LeftShoulder"].tolist() == [0, 0.5, 0, 0], found


def borne(style, long):
    """Hair on the bones (`rio.shared`) of a made-up body whose skin is the head's down to the ears, then the neck's, and the back's from the shoulders down: shares, points, how far off the skin, scalp, faces."""
    hair, scalp, _ = HAIR[style]
    skin = POINTS[scalps.nearest(POINTS, hair.points)[0][:, 0], 2]
    far = np.linalg.norm(hair.points - POINTS[scalps.nearest(POINTS, hair.points)[0][:, 0]], axis=1) / scalp.cm
    high = scalps.ramp(scalp.shoulders, scalp.head.ear_low, skin)
    parts = {"Head": np.maximum(2 * high - 1, 0), "Neck": 1 - np.abs(2 * high - 1), "Spine2": np.maximum(1 - 2 * high, 0)}
    return rio.shared(parts, scalp, hair.points, far, long=long), hair.points, far, scalp, hair.faces, parts


def nodded(shares, points, scalp, degrees=40):
    """The points after the head has gone down by so much, a third of it in the neck."""
    low = np.array([scalp.x0, scalp.depths[1] + 2 * scalp.cm, scalp.shoulders + 4 * scalp.cm])
    out, turn, joint = np.zeros_like(points), np.eye(4), {"Neck": (low, degrees / 3), "Head": (low + (0, 0, 7 * scalp.cm), degrees * 2 / 3)}
    for bone in ("Spine2", "Neck", "Head"):
        if bone in joint:
            at, much = joint[bone][0], np.radians(joint[bone][1])
            one = np.eye(4)
            one[1:3, 1:3] = [[np.cos(much), -np.sin(much)], [np.sin(much), np.cos(much)]]
            one[:3, 3] = at - one[:3, :3] @ at
            turn = turn @ one
        out += shares.get(bone, np.zeros(len(points)))[:, None] * (points @ turn[:3, :3].T + turn[:3, 3])
    return out


def test_long_hair_is_no_helmet():
    """When somebody looks down the cap goes with the head and the ends behind stay where the back is: all of it the head's, they stood out behind a bare nape. And nothing is torn on the way."""
    for style, rise in (("curls", 0.35), ("waves", 0.10), ("ponytail", 0.22)):
        shares, points, far, scalp, faces, _ = borne(style, LOOKS[style]["long"])
        assert set(shares) <= {"Head", "Neck", "Spine2"} and np.abs(sum(shares.values()) - 1).max() < 1e-9, style
        assert shares["Head"][(far < 1) & (points[:, 2] > scalp.head.ear_low + 2 * scalp.cm)].min() > 0.99, style
        off = (far > 4) & (points[:, 1] > np.mean(scalp.depths[1:]))
        ends = off & (points[:, 2] < np.quantile(points[off, 2], 0.10))
        went = nodded(shares, points, scalp)[:, 2] - points[:, 2]
        helmet = nodded({"Head": np.ones(len(points))}, points, scalp)[:, 2] - points[:, 2]
        assert went[ends].mean() < rise * helmet[ends].mean(), (style, went[ends].mean(), helmet[ends].mean())
        edges = np.concatenate([faces[:, :2], faces[:, 1:]])
        long = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
        step = np.abs(shares["Head"][edges[:, 0]] - shares["Head"][edges[:, 1]]) / np.maximum(long / scalp.cm, 1.0)
        assert np.quantile(step, 0.99) < 0.40, (style, np.quantile(step, 0.99))


def test_long_hair_falls_when_the_head_goes_down():
    """The key `hairFalls`: with a bowed head the ends behind come near to the nape and the back, and do not stand out level; nothing goes into the neck, what lies on the skull and before the ears stays."""
    for style, nearer in (("curls", 0.75), ("waves", 0.85), ("ponytail", 0.75)):
        shares, points, far, scalp, _, parts = borne(style, LOOKS[style]["long"])
        joints = {"Neck": np.array([scalp.x0, scalp.depths[1] + 2 * scalp.cm, scalp.shoulders + 4 * scalp.cm])}
        joints["Head"] = joints["Neck"] + (0, 0, 7 * scalp.cm)
        high = scalps.ramp(scalp.shoulders, scalp.head.ear_low, POINTS[:, 2])
        solid = (POINTS, FACES, {"Head": np.maximum(2 * high - 1, 0), "Neck": 1 - np.abs(2 * high - 1), "Spine2": np.maximum(1 - 2 * high, 0)})
        look = {"style": style, **LOOKS[style]}
        step = rio.falls(points, shares, scalp, joints, solid, far, rio.tie_of(scalp, look))
        turns = rio.bones_bowed(joints)
        body, ways = scalp.solid_points(rio.carried_to(POINTS, solid[2], turns)[0], FACES)
        body = scalp.middle + body * scalp.cm
        def off(places):
            beside = scalps.nearest(body, places)[0][:, 0]
            return np.linalg.norm(places - body[beside], axis=1) / scalp.cm, ((places - body[beside]) * ways[beside]).sum(axis=1) / scalp.cm
        before, after = (off(rio.carried_to(places, shares, turns)[0]) for places in (points, points + step))
        ends = (far > 4) & (points[:, 1] > np.mean(scalp.depths[1:])) & (points[:, 2] < scalp.middle[2])
        assert after[0][ends].mean() < nearer * before[0][ends].mean(), (style, after[0][ends].mean(), before[0][ends].mean())
        assert np.quantile(after[1][ends], 0.02) > -0.5, (style, np.quantile(after[1][ends], 0.02))
        still = (far < 0.6) | (points[:, 1] < scalp.depths[1] - 0.5 * (scalp.depths[2] - scalp.depths[1]))
        assert np.abs(step[still]).max() < 1e-9, style


def test_short_hair_stays_with_the_head():
    """What is not long goes as it always went, whatever it is combed like."""
    shares, points, far, scalp, _, parts = borne("curls", 8.5)
    free, near = scalp.hangs(points), scalps.ramp(3.0, 0.8, far)
    for bone, number in (("Head", 0), ("Neck", 1)):
        assert np.allclose(shares[bone], parts[bone] * (near + (1 - near) * free[:, 2]) + (1 - near) * free[:, number]), bone


def test_a_braid_is_not_torn_between_chest_and_sleeve():
    """From one point of a braid to the next its shares change little, though what lies under it changes at once, and what is not low stays as it was."""
    points = np.stack([np.zeros(41), np.zeros(41), np.linspace(1.4, 1.0, 41)], axis=1)
    sleeve = (points[:, 2] < 1.2).astype(float)
    found = rio.without_steps({"Spine2": 1 - sleeve, "LeftShoulder": sleeve}, points, points[:, 2] < 1.35, 0.025)
    assert np.abs(np.diff(found["LeftShoulder"])).max() < 0.2 and np.abs(sum(found.values()) - 1).max() < 1e-9, found
    assert found["LeftShoulder"][0] == 0 and found["LeftShoulder"][-1] > 0.99 and (found["Spine2"][points[:, 2] >= 1.35] == 1).all()


def test_the_step_knows_them():
    """The old hair painted on their skin goes, and the beard gets the colour of the table."""
    assert toon_hair.paint_left("rio-ana-casa") == "none" and toon_hair.paint_left("lucia") != "none"
    who = {"sex": "male", "hair": {"style": "bald"}}
    assert rio.look_of(who) == {"style": "bald", "line": "straight"} and rio.look_of({**who, "scalp": {"line": "receding"}})["line"] == "receding"
    assert rio.look_of({**who, "sex": "female", "scalp": None})["line"] == "soft"
    if importlib.util.find_spec("toon_people"):
        assert max(toon_hair.colour_of("rio-ana-casa")) < 0.3 and len(toon_hair.colour_of("rio-diego-praia")) == 3


def test_the_words_of_the_table():
    """No look of the table says a word its style does not read: it would be lost without a sound."""
    try:
        import toon_people
    except ImportError:
        print("   no table of people here yet")
        return
    read = {style: set(look.read) | {"style"} for style, (_, _, look) in HAIR.items()}
    # (Some are only read beside others.)
    for style, other in (("top", dict(tip=BLACK)), ("coils", dict(tip=BLACK)), ("cornrows", dict(bun=2.9, ends=0))):
        read[style] |= grown(style, **other)[2].read
    for name in toon_people.PEOPLE:
        for look in toon_people.LOOKS:
            who = toon_people.person(f"{name}-{look}")
            lost = set(rio.look_of(who)) - read[who["hair"]["style"]]
            assert not lost, (name, look, who["hair"]["style"], lost)


def test_a_cap_of_coils_hangs_over_the_sides():
    """The more it is told to `hang`, the broader it is at the temples, seen from the front; and its lower edge there stays over the brows."""
    def broad(hair, scalp):
        places = scalp.on_common(hair.points)
        side = places[(places[:, 2] > 158) & (places[:, 2] < 163)]
        return side[:, 0].max() - side[:, 0].min()
    plain, (little, scalp, _), (much, _, _) = grown("top")[0], grown("top", hang=0.10, cushions=True), grown("top", hang=0.40, cushions=True)
    assert broad(much, scalp) > broad(little, scalp) + 2.0, (broad(little, scalp), broad(much, scalp))
    x, y, z = scalp.on_common(much.points).T
    brow = scalp.common(np.array([0.0, 0.0, (scalp.head.brow - scalp.middle[2]) / scalp.cm]))[2]
    assert z[(np.abs(x) > 8.5) & (y < 6)].min() > brow - 1.0
    assert much.triangles < 1.3 * plain.triangles


def test_a_curtain_leaves_the_face_free():
    """Braids of a `curtain` hang beside the face, and few of them are light."""
    hair, scalp, _ = grown("box_braids", curtain=True, thick=0.6, locks=13)
    x, y, z = scalp.on_common(hair.points).T
    assert not ((np.abs(x) < 5.0) & (y < -2) & (z < 159) & (z > 147)).any()
    assert z.min() < 140 and hair.triangles < 15000


def test_big_curls_are_a_bell():
    """`ribbons` are broadest near their lower end and not at the crown, end over the shoulders, and leave the middle of the face free."""
    hair, scalp, _ = grown("curls", ribbons=True, cloud=6.0, thick=1.05, points=30, locks=50, crown_locks=34)
    x, y, z = scalp.on_common(hair.points).T
    wide = [np.percentile(np.abs(x[(z > low) & (z < low + 3)]), 98) for low in (146, 155, 164)]
    assert wide[0] > wide[1] + 0.8 and wide[1] > wide[2] + 0.8, wide
    assert z.min() > 140, z.min()
    assert not ((np.abs(x) < 4.0) & (y < -3) & (z < 158) & (z > 147)).any()
    assert hair.triangles < 35000


def test_long_waves_leave_the_face_free():
    """As a `bell` waves come from the parting down beside the face, close to it at the temples and broader at the jaw."""
    hair, scalp, _ = grown("waves", bell=True, thick=0.8, points=24, locks=40, crown_locks=20, cloud=4.2)
    x, y, z = scalp.on_common(hair.points).T
    assert not ((np.abs(x) < 5.0) & (y < -2) & (z < 158) & (z > 147)).any()
    at = lambda low: np.percentile(np.abs(x[(z > low) & (z < low + 3)]), 95)
    assert at(142) > at(157) + 1.0, (at(142), at(157))


def test_short_curls_are_a_cap():
    """All of them short (`cap_of`) they end at the lobes, leave the face free and stand less far out than long ones."""
    hair, scalp, _ = grown("curls", ribbons=True, cap_of=0.60, off=0.33, locks=200, close=0.17, breadth=0.078)
    x, y, z = scalp.on_common(hair.points).T
    assert not ((np.abs(x) < 5.0) & (y < -2) & (z < 158) & (z > 147)).any()
    assert np.percentile(z, 1) > 148.5, np.percentile(z, 1)
    long = scalp.on_common(grown("curls", ribbons=True)[0].points)
    assert np.percentile(np.abs(x), 99) < np.percentile(np.abs(long[:, 0]), 99) - 1


def test_long_waves_begin_at_a_level_line():
    """From the edge over the forehead they go up and outward: nothing slants over its corners."""
    hair, scalp, _ = grown("waves", bell=True)
    x, y, z = scalp.on_common(hair.points).T
    assert not ((np.abs(x) < 5.0) & (y < -4) & (z < 161)).any()


def test_the_edge_of_a_scarf_is_one_line():
    """Over the forehead the lowest points of the cloth lie on its border, not in a saw."""
    hair, scalp, _ = grown("turban")
    x, y, z = scalp.on_common(hair.points).T
    out = np.linalg.norm(hair.points - scalp.middle, axis=1) / scalp.cm - scalp.skin((hair.points - scalp.middle) / np.linalg.norm(hair.points - scalp.middle, axis=1)[:, None])[0]
    low = z[(np.abs(x) < 4) & (y < -4) & (z < 162.6) & (out > 0.3)]
    assert len(low) > 6 and np.ptp(low) < 0.5, np.ptp(low)


def test_small_curls_leave_no_grains_beside_the_edge():
    """`curled` coils are one piece, without single grains on the shaved side, and bows are longer than they are thick."""
    hair, scalp, _ = grown("coils", clump=0.80, curled=1.05, lumps=True, grid=38)
    sizes = np.bincount(pieces(hair))
    assert sizes.max() > 0.99 * sizes.sum(), np.sort(sizes)[::-1][:5]
    random, out = np.random.default_rng(3), np.tile((0.0, 0.0, 1.0), (40, 1))
    places, thick, _ = rio.curled(np.stack([5.0 * np.arange(40), np.zeros(40), np.zeros(40)], axis=1), out, np.ones(40), 1.0, random, lambda some: np.ones(len(some), bool))
    bows = places[:240].reshape(40, 6, 3)
    long = np.linalg.norm(np.diff(bows, axis=1), axis=2).sum(axis=1)
    assert (long > 1.8 * thick[:240].reshape(40, 6).max(axis=1)).all() and long.max() > 1.8 * long.min(), (long.min(), long.max())
    # Flat along the head: far less up and down than they are long.
    assert (np.ptp(bows[..., 2], axis=1) < 0.6).all()


def test_a_top_that_melts_has_no_eaves():
    """`melts`: right over its lower edge the hair stands off the head less than half as far as without, and on top as far as before."""
    look = dict(hang=0.12, clump=1.0, curled=1.0, lumps=True)
    def off(hair, scalp, low, high):
        away = np.linalg.norm(hair.points - scalp.middle, axis=1)
        x, y, z = scalp.on_common(hair.points).T
        far = away / scalp.cm - scalp.skin((hair.points - scalp.middle) / away[:, None])[0]
        return np.percentile(far[(z > low) & (z < high) & (y > 0)], 90)
    (plain, scalp, _), (soft, _, _) = grown("top", **look), grown("top", melts=4.5, **look)
    low = scalp.on_common(plain.points)[:, 2].min() + 1.0
    assert off(soft, scalp, low, low + 1.5) < 0.6 * off(plain, scalp, low, low + 1.5), (off(soft, scalp, low, low + 1.5), off(plain, scalp, low, low + 1.5))
    assert abs(off(soft, scalp, 168, 175) - off(plain, scalp, 168, 175)) < 0.4


def test_a_curtain_closes_behind():
    """With some `behind` one does not look through between both halves of it to the middle of the back of the head."""
    def open_places(hair, scalp):
        x, y, z = scalp.on_common(hair.points).T
        back = (y > 4) & (np.abs(x) < 4)
        x, z = x[back], z[back]
        return sum(not ((np.abs(x - aside) < 0.9) & (np.abs(z - high) < 1.5)).any() for aside in np.arange(-2.0, 2.1, 1.0) for high in np.arange(141.0, 151.0, 2.0))
    bare, closed = grown("box_braids", curtain=True, thick=0.57, locks=15, front=6), grown("box_braids", curtain=True, thick=0.57, locks=15, front=6, behind=9)
    assert open_places(*closed[:2]) <= 1 < 5 < open_places(*bare[:2]), (open_places(*closed[:2]), open_places(*bare[:2]))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
