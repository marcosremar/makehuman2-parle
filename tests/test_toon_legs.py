"""What is worn on the legs (`tools/toon_legs.py`), cut for the made-up person of `toon_dressed.py`: run with `python tests/test_toon_legs.py` (numpy only).

What must hold on any body: a cuff is thick and lies near the leg, a trouser leg goes round sock and shoe, the seams of a long leg run where one looks for them and
its cloth lies true on the map, a slim leg stands off the skin at its outer side only, a straight one falls from the knee down and lies on the shoe, the waist stays
under the top, and without one it ends where the old one did.
Short legs hang loose and let nobody look through them, trunks end in a band on the skin and hang straight down from it, and what is printed on them is whole and level.
Shorts are cut from a whole body alone: down to so far over the knee, on both sides the same, over the wider one, under a belly in front. So are the trousers, jeans and very short ones of who takes
all the old clothes off: straight from the hip to a hem as high as told, or drawn in to the ankle."""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_clothes  # noqa: E402
import toon_legs  # noqa: E402
import toon_patterns  # noqa: E402
import toon_shoes  # noqa: E402
import toon_tailor  # noqa: E402
import toon_whole  # noqa: E402
from test_toon_shoes import first_met, off_the_skin  # noqa: E402
from toon_dressed import far, person, sewn, standing_over, surface, worn  # noqa: E402


def test_a_cuff_is_a_roll_of_cloth():
    made = sewn("female")[1]["bottom"]
    cuff, at = made.cloth.pieces["left cuff"].grid, made.cloth.at
    assert (np.linalg.norm(at[cuff[4]] - at[cuff[1]], axis=1) > 0.005).all()


def test_a_cuff_lies_near_the_leg():
    cloth = sewn("female")[1]["bottom"].cloth
    inside = far(cloth.at[cloth.pieces["left cuff"].grid[1, :-1]])
    assert 0.003 < inside.min() and 0.005 < np.median(inside) < 0.011, (inside.min(), np.median(inside), inside.max())
    legs = cloth.at[np.unique(np.concatenate([cloth.pieces[name].grid.ravel() for name in ("left", "left cuff")]))]
    fork = sewn("female")[1]["bottom"].cut.crotch[2]
    assert legs[legs[:, 2] < fork - 0.03][:, 0].min() > 0, "one leg does not go into the other"


def out_of_the_leg(look, cloth):
    """How far the left shoe and its sock come out of the trouser leg, over its hem: negative where all of it is inside (metres)."""
    shoe, _ = toon_shoes.plimsoll(look, toon_shoes.SHOES["plimsolls"])
    leg = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("left"))
    normals = toon_tailor.normals_of(leg.points, leg.triangles)
    places = shoe.at[np.unique(shoe.triangles())]
    places = places[places[:, 2] > cloth.at[cloth.pieces["left"].grid[0]][:, 2].max() + 0.004]
    assert len(places) > 20, "part of the shoe is in the leg"
    triangle, shares, place = toon_tailor.near(places, leg)
    normal = toon_tailor.unit((shares[:, :, None] * normals[leg.triangles[triangle]]).sum(axis=1))
    return toon_tailor.dot(places - place, normal).max()


def test_the_trousers_go_round_sock_and_shoe():
    look, made = sewn("male")
    assert out_of_the_leg(look, made["bottom"].cloth) < -0.0005, "none of it comes out of it"


def narrowed(look):
    """What the body step does to a man: the trousers narrow to the hem, and the shoe with its sock stays as wide as it was."""
    points = look.bottom.points
    for side, sign in (("Left", 1), ("Right", -1)):
        mine, knee, foot = points[:, 0] * sign > 0, look.joints[side + "Leg"], look.joints[side + "Foot"]
        down = np.clip((knee[2] - points[mine, 2]) / (knee - foot)[2], 0, 1)
        middle = (knee + down[:, None] * (foot - knee))[:, :2]
        points[mine, :2] = middle + (1 - 0.28 * toon_tailor.eased(down))[:, None] * (points[mine, :2] - middle)
    return toon_clothes.prepared(look)


def test_the_sock_goes_with_a_narrowed_leg():
    look = narrowed(person("male"))
    ring = lambda surface: np.ptp(surface.points[(np.abs(surface.points[:, 2] - 0.14) < 0.02) & (surface.points[:, 0] > 0), 0])
    assert ring(look.shoes) > 0.97 * ring(look.bottom), "the old sock is as wide as the leg is now"
    assert out_of_the_leg(look, toon_clothes.cut_all(look)["bottom"][0]) < -0.0005


def test_the_waist_stays_under_the_top():
    for sex in ("female", "male"):
        made = sewn(sex)[1]
        top, legs = made["top"].cut, made["bottom"]
        grid = legs.cloth.pieces["left"].grid
        places = legs.cloth.at[grid[-3:]]
        places = places[places[..., 2] > top.hem + 0.002]
        far_ = np.linalg.norm((places - top.body.origin)[..., :2], axis=-1)
        assert len(places) and (far_ < top.inside.far(top.body.height(places), top.body.angle(places)) - 0.0025).all(), sex
        assert legs.cloth.at[grid[-1]][:, 2].min() > top.hem + 0.02, "and goes up far enough: no skin is left there"


def lean(sex="female", calf=0.030, bend=0.045, foot=False):
    """The made-up person with legs as real ones are: seen from the side the knees lie farther back than hips and feet, and the calves stand out behind. Everything on them
    goes along. In long trousers, whoever they are, and with skin on their feet if these are to be put into new shoes."""
    look = person("male")
    if foot:
        look.skin = person("female").skin
    look.sex, turn = sex, lambda z, middle, wide: np.exp(-((z - middle) / wide) ** 2)
    for surface in (look.skin, look.bottom, look.shoes):
        z, y = surface.points[:, 2], surface.points[:, 1]
        surface.points[:, 1] = y + calf * turn(z, 0.32, 0.09) * toon_tailor.eased((y + 0.01) / 0.03) + bend * turn(z, 0.46, 0.22)
    for side in ("Left", "Right"):
        look.joints = {**look.joints, side + "Leg": look.joints[side + "Leg"] + (0, bend, 0)}
    return toon_clothes.prepared(look)


LEAN = {}


def slim():
    """The trousers of a woman on that person: (the person, the cloth, its cut)."""
    if not LEAN:
        look = lean()
        LEAN["made"] = look, *toon_legs.trousers(look, toon_legs.LEGS["slacks"]["female"])
    return LEAN["made"]


def test_the_seam_of_a_long_leg_runs_down_the_middle_of_its_side():
    _, cloth, cut = slim()
    legs = cloth.at[cut.left[2:cut.low - 3]]
    middle = (legs[..., 1].min(axis=1) + legs[..., 1].max(axis=1)) / 2
    seam = legs[:, legs.shape[1] // 2, 1]
    assert np.abs(seam - middle).max() < 0.006, "in the middle between front and back"
    turn = legs - legs.mean(axis=1, keepdims=True)
    side = np.abs(np.arctan2(turn[:, legs.shape[1] // 2, 1], turn[:, legs.shape[1] // 2, 0]))
    assert np.ptp(legs[:, :, 1], axis=1).max() > 0.12 and side.max() < 0.5, "the calf does stand out behind"


def test_the_cloth_of_a_long_leg_lies_true_on_its_map():
    # What is painted beside the side seam is as wide there as on the map: a stitch stays a stitch from the hip to the hem.
    _, cloth, cut = slim()
    uv, at, half = cloth.pieces["left"].uv, cloth.at[cut.left], cut.left.shape[1] // 2
    wide = np.linalg.norm(np.diff(at, axis=1), axis=2) / np.linalg.norm(np.diff(uv, axis=1), axis=2)
    beside = wide[:cut.low, half - 1:half + 1]
    assert 0.8 < beside.min() and beside.max() < 1.2, (beside.min(), beside.max())


def test_a_slim_leg_stands_off_the_skin_at_its_outer_side_only():
    look = lean(calf=0.0, bend=0.0)
    how = toon_legs.LEGS["slacks"]["female"]
    cloth, cut = toon_legs.trousers(look, how)
    rows, half = np.arange(5, cut.low - 6), cut.left.shape[1] // 2
    off = far(cloth.at[cut.left[rows]].reshape(-1, 3)).reshape(len(rows), -1)
    # The old trousers of the made-up person lie 12 mm off the skin; those of the cast that are slim lie on it.
    assert 0.005 < (off[:, half] - 0.012).min() and (off[:, half] - 0.012).max() < 0.013, off[:, half]
    assert np.abs(off[:, [0, -1]] - 0.012).max() < 0.005, "and between the legs it stays where it was"
    assert cloth.at[cut.left[:cut.low - 3]][..., 0].min() > 0.004, "one leg does not go into the other"


HUNG = {}


def hung(fall, shoes=None):
    """The trousers of a man on that person, that hang from the knee as much as `fall` says, over new shoes of that kind: (the person, the cloth, its cut, the left shoe)."""
    if (fall, shoes) not in HUNG:
        look = lean("male", foot=shoes not in (None, "plimsolls"))
        look = narrowed(look) if shoes == "loafers" else look
        shoe = toon_shoes.in_a_leg(look, dict(kind=shoes)) if shoes else None
        HUNG[fall, shoes] = look, *toon_legs.trousers(look, {**toon_legs.LEGS["slacks"]["male"], "fall": fall}, shoe=shoe), shoe
    return HUNG[fall, shoes]


def test_a_straight_leg_is_as_wide_from_the_knee_down_as_there():
    wide, deep, ahead = {}, {}, {}
    for fall in (0.0, 0.5, 1.0):
        look, cloth, cut, _ = hung(fall)
        rings = cloth.at[cut.left[:cut.low - 3]]
        height = np.linspace(cut.line[0, 2] + 0.10, look.joints["LeftLeg"][2], 12)
        by = lambda value: np.interp(np.append(height, cut.line[0, 2]), rings[..., 2].mean(axis=1), value)
        wide[fall], deep[fall], ahead[fall] = by(np.ptp(rings[..., 0], axis=1)), by(np.ptp(rings[..., 1], axis=1)), by(-rings[..., 1].min(axis=1))
        assert rings[..., 0].min() > 0.004, "one leg does not go into the other"
    # The shin of the made-up person is thinner under the knee than those of the cast: there it is as wide as at the knee, here it goes straight to the end.
    line = lambda size: np.interp(height, [cut.line[0, 2], look.joints["LeftLeg"][2]], size[[-1, -2]])
    assert (line(wide[0.0]) - wide[0.0][:-1]).max() > 0.015, ("the old one goes in under the knee", wide[0.0])
    assert (line(wide[1.0]) - wide[1.0][:-1]).max() < 0.002 and (line(deep[1.0]) - deep[1.0][:-1]).max() < 0.002, (wide[1.0], deep[1.0])
    for size in (wide, deep):
        assert 1.22 < size[1.0][-1] / size[0.0][-1] < 1.38 and 1.10 < size[0.5][-1] / size[0.0][-1] < 1.20, [value[-1] for value in size.values()]
    straight = np.interp(height, height[[0, -1]], ahead[1.0][[0, -2]])
    assert (straight - ahead[1.0][:-1]).max() < 0.004, ("the front does not go in between the knee and the hem", straight - ahead[1.0][:-1])


def test_a_straight_leg_lies_on_the_shoe():
    for kind in ("loafers", "plimsolls"):
        look, cloth, cut, shoe = hung(1.0, kind)
        hem, joint, floor = cloth.at[cut.left[0, :-1]], look.joints["LeftFoot"], shoe.points[:, 2].min()
        over, tip, heel = hem[:, 2] - toon_legs.top_of(shoe, hem), hem[:, 1].argmin(), hem[:, 1].argmax()
        edge = shoe.points[shoe.points[:, 1] > joint[1] + 0.02, 2].max()
        assert toon_legs.top_of(shoe, hem[[tip]] + (0, 0.006, 0))[0] > floor + 0.035, (kind, "its front lies over the shoe and not over its opening")
        assert 0.002 < over[tip] < 0.022, (kind, "on it", over[tip])
        # Over the sneaker there is a sock: that is the edge there.
        assert 0.015 < edge - hem[heel, 2] < (0.045 if kind == "loafers" else 0.08), (kind, "and behind it hangs down over the edge", edge - hem[heel, 2])
        triangle, shares, place = toon_tailor.near(hem, shoe)
        assert toon_tailor.dot(hem - place, toon_tailor.unit((shares[:, :, None] * shoe.normals[shoe.triangles[triangle]]).sum(axis=1))).min() > 0.003, (kind, "not in it")


def test_a_hem_reaches_over_the_edge_of_an_opening():
    # A shoe that is open from the heel to 90 mm before the joint of the foot: its sole is a flat piece there, and before that its top is another.
    flat = lambda behind, before, high: np.array([(-0.05, behind, high), (0.05, behind, high), (0.05, before, high), (-0.05, before, high)])
    shoe = SimpleNamespace(points=np.concatenate([flat(0.06, -0.09, 0.015), flat(-0.09, -0.20, 0.065), flat(0.06, -0.20, 0.0)]), triangles=np.array([(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]))
    turn = np.linspace(-np.pi, np.pi, 40, endpoint=False)
    # The second way up is that of a shin whose knee lies further back: with the hem goes up, it goes back by 6 mm.
    for radius, up, out in ((0.075, (0, 0, 1), 0.024), (0.085, (0, 0, 1), 0.014), (0.100, (0, 0, 1), 0.0), (0.085, (0, 0.25, 1), 0.020)):
        ring = np.stack([radius * np.sin(turn), -radius * np.cos(turn), np.full(40, 0.045)], axis=1)
        further, higher = toon_legs.lying(ring, np.cos(turn), 0.5 + 0.5 * np.cos(turn), np.array(up), shoe, np.array([0, 0, 0.08]), 0.004, 0.0)
        assert abs(further - out) < 0.0025, (radius, up, further)
        assert abs(0.045 + higher - 0.065 - 0.004) < 0.002, (radius, up, higher)


def test_no_skin_is_seen_between_a_straight_leg_and_a_low_shoe():
    look, cloth, cut, shoe = hung(1.0, "loafers")
    things = [(cloth.at, cloth.triangles("left")), (shoe.points, shoe.triangles), (look.skin.points, look.skin.triangles)]
    corners, kind = np.concatenate([points[faces] for points, faces in things]), np.repeat(np.arange(3), [len(faces) for _, faces in things])
    hem, met = cloth.at[cut.left[0, :-1]], []
    for turn in (-0.6, -0.3, 0.0, 0.3, 0.6):
        way = toon_tailor.unit(np.array([np.sin(turn), np.cos(turn), -0.30]))
        for place in hem[hem[:, 1] < look.joints["LeftFoot"][1] - 0.02]:
            for down in (0.002, 0.006, 0.012, 0.020):
                _, face = first_met(place - (0, 0, down) - 0.4 * way, way, corners)
                met += [] if face is None else [kind[face]]
    # Beside the instep the opening of a low shoe goes down: a little is seen there, and nearly nothing else but skin where the leg ends over the ankle.
    assert len(met) > 150 and np.mean(np.array(met) == 2) < 0.35, (len(met), np.mean(np.array(met) == 2))


def test_the_pockets_behind_lie_apart():
    # One on each side of the seam in the middle, also on who has wide hips and a narrow waist, and however far up under a top the trousers go.
    for hips, waist in ((0.17, 0.15), (0.17, 0.07), (0.13, 0.06), (0.21, 0.10)):
        height = np.linspace(0.80, 1.00, 12)
        wide = np.interp(height, (0.80, 0.92, 1.00), (hips, hips, waist))
        cloth = SimpleNamespace(at=np.stack([np.outer(wide, np.linspace(0, 1, 9)), np.zeros((12, 9)), np.repeat(height[:, None], 9, axis=1)], axis=-1).reshape(-1, 3))
        aside, high, across = toon_legs.pocket_behind(cloth, SimpleNamespace(left=np.arange(12 * 9).reshape(12, 9), waist=1.0))
        assert aside - across / 2 > 0.010 and aside + across / 2 < hips and 0.05 < across < 0.110 and 0.85 < high < 0.95, (hips, waist, aside, across, high)


def bare(sex):
    """The person with nothing on the trunk, as three men of the cast are."""
    look = person(sex)
    look.top = None
    return toon_clothes.prepared(look)


def test_without_a_top_the_waist_is_where_it_was():
    look = bare("male")
    rim = max(toon_tailor.open_rings(look.bottom), key=lambda ring: ring[:, 2].mean())[:, 2]
    cloth, cut = toon_legs.trousers(look, toon_legs.LEGS["slacks"]["male"])
    waist = cloth.at[np.concatenate([cut.left[-1], cut.right[-1]])]
    assert np.isfinite(cloth.at).all() and rim.min() - 0.012 < waist[:, 2].min() and waist[:, 2].max() < rim.max(), (waist[:, 2].min(), waist[:, 2].max(), rim.min(), rim.max())
    # One round about the body, in front as behind, none of it in the skin and as near to it as the old one.
    assert waist[:, 1].min() < -0.08 and waist[:, 1].max() > 0.08 and 0.001 < far(waist).min() and far(waist).max() < 0.022, (far(waist).min(), far(waist).max())


def bather(bulge=0.0):
    """The person with nothing on the trunk but trunks, that are one piece for both legs and may bulge in front (metres), and with hands beside them. There is skin on the trunk
    from a little under their edge up, at the sides from higher up, and on the legs to a little over their hems."""
    look = person("female")
    look.sex, look.top = "male", None
    look.bottom = worn(*surface(lambda points: far(points) - 0.016, (-0.3, -0.25, 0.5), (0.3, 0.2, 1.1)), lambda p: (p[:, 2] < 0.93) & (p[:, 2] > 0.56))
    hand = lambda points: np.linalg.norm((np.abs(points[:, 0]) - 0.30, points[:, 1], (points[:, 2] - 0.90) / 2), axis=0) - 0.035
    look.skin = worn(*surface(lambda points: np.minimum(far(points), hand(points)), (-0.45, -0.25, -0.02), (0.45, 0.2, 1.75)),
                     lambda p: (p[:, 2] > 0.895 + 0.030 * (np.abs(p[:, 0]) > 0.12)) | ((p[:, 2] < 0.62) & (np.abs(p[:, 0]) < 0.3)) | (hand(p) < 0.01))
    points = look.bottom.points
    points[:, 1] -= bulge * np.exp(-(points[:, 0] / 0.05) ** 2 - ((points[:, 2] - 0.85) / 0.035) ** 2) * (points[:, 1] < 0)
    return toon_clothes.prepared(look)


def whole(sex, belly=0.0, uneven=0.0):
    """Somebody as the clothes step gets them where all the old clothes come off (`toon_whole`): skin all over, and no old garment. They may stand out in front by a `belly` (metres), and at the right
    hip more than at the left one, on which the cloth is cut."""
    one = toon_whole.whole_one(sex)
    points, joints, triangles = one.points.copy(), dict(zip(one.bones, one.joints)), toon_whole.base_mesh().triangles
    away = lambda height: (points[:, 2] - joints["LeftUpLeg"][2] - height)
    points[:, 1] -= belly * np.exp(-0.5 * ((away(0.13) / 0.045) ** 2 + (points[:, 0] / 0.10) ** 2)) * (points[:, 1] < joints["Hips"][1])
    points[:, 0] -= uneven * np.exp(-0.5 * (away(0.05) / 0.06) ** 2) * toon_tailor.eased(-points[:, 0] / 0.08) * (points[:, 0] > -0.25)
    skin = SimpleNamespace(points=points, triangles=triangles, weights=one.weights, normals=toon_tailor.normals_of(points, triangles))
    return SimpleNamespace(name="whole", sex=sex, bones=one.bones, joints=joints, skin=skin, top=None, bottom=None, shoes=None, turns={})


CUT = {}


def short(kind, bulge=0.0):
    """Bermudas on the person, trunks on the bather or shorts on somebody whole: (the person, the cloth, its cut)."""
    if (kind, bulge) not in CUT:
        look = whole("male") if kind == "shorts" else person("female") if kind == "bermudas" else bather(bulge)
        CUT[kind, bulge] = look, *toon_legs.trousers(look, toon_legs.LEGS[kind]["male"])
    return CUT[kind, bulge]


def test_short_legs_hang_loose_at_their_outer_side():
    for kind in ("bermudas", "trunks"):
        _, cloth, cut = short(kind)
        hem, half = far(cloth.at[cut.left[0, :-1]]), cut.left.shape[1] // 2
        assert 0.017 < hem[half - 3:half + 4].min() and hem.max() < 0.036, (kind, hem.round(4))
        assert 0.003 < hem.min() and hem[[0, 1, -1]].max() < 0.012, (kind, "and next to nothing beside the other leg", hem[[0, 1, -1]])
        assert cloth.at[cut.left[:cut.low - 3]][..., 0].min() > 0.002, (kind, "one leg does not go into the other")


def thinned(look):
    """The same person with thighs that get thinner and thinner from the fork to the knee, and the old garment with them."""
    fork = 0.80
    for surface_ in (look.skin, look.bottom):
        points = surface_.points
        for side, sign in (("Left", 1), ("Right", -1)):
            hip, knee = look.joints[side + "UpLeg"], look.joints[side + "Leg"]
            mine = (points[:, 0] * sign > 0) & (np.abs(points[:, 0]) < 0.22) & (points[:, 2] < fork)
            height = points[mine, 2, None]
            middle = (hip + (hip[2] - height) / (hip - knee)[2] * (knee - hip))[:, :2]
            points[mine, :2] = middle + (1 - 0.35 * toon_tailor.eased((fork - height) / (fork - knee[2]))) * (points[mine, :2] - middle)
    return toon_clothes.prepared(look)


def test_loose_legs_fall_straight_down_from_the_hip():
    """However thin the thigh is in them. Seen from in front, on somebody who stands and whose thighs lean in, the hem is nearly as far out as the hip, and nothing between goes in farther."""
    for kind in ("bermudas", "trunks"):
        look = thinned(person("female") if kind == "bermudas" else bather())
        cloth, cut = toon_legs.trousers(look, toon_legs.LEGS[kind]["male"])
        hip, way = look.joints["LeftUpLeg"], toon_tailor.unit(look.joints["LeftLeg"] - look.joints["LeftUpLeg"])
        side, lean = toon_tailor.unit(np.cross((0, 1, 0), -way)), np.radians(5)
        beside = lambda places: (hip[0] - np.sin(lean) * ((places - hip) @ way) + np.cos(lean) * ((places - hip) @ side)).max()
        out = np.array([beside(cloth.at[row]) for row in cut.left[:cut.low + 4]])
        assert 0.92 < out[0] / out.max() < 1.0 and out[:cut.low].min() > 0.92 * out.max(), (kind, out.round(3))
        thigh = look.skin.points[(np.abs(look.skin.points[:, 2] - cloth.at[cut.left[0], 2].mean()) < 0.02) & (look.skin.points[:, 0] > 0) & (look.skin.points[:, 0] < 0.22)]
        assert beside(thigh) < 0.85 * out[0], (kind, "the thigh does not go so far out", beside(thigh), out[0])
        assert cloth.at[cut.left[:cut.low - 3]][..., 0].min() > 0.002, (kind, "and beside the other leg it is as it was")


def test_nobody_looks_through_a_wide_leg():
    """From below, past the hem, one sees the inside of the cloth or the leg: of a face only the outer side is drawn."""
    for kind in ("bermudas", "trunks", "shorts"):
        look, cloth, cut = short(kind)
        far = functools.partial(off_the_skin, look) if kind == "shorts" else globals()["far"]
        corners = np.concatenate([cloth.at[cloth.triangles()], look.skin.points[look.skin.triangles]])
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        hem, seen = cloth.at[cut.left[0, :-1]], 0
        inward = toon_tailor.unit((hem.mean(axis=0) - hem) * (1, 1, 0))
        for start, way_in, off in zip(hem, inward, far(hem)):
            if off < (0.009 if kind == "shorts" else 0.016):
                continue
            for lean_ in (-0.9, -0.4, 0.0, 0.4, 0.9):
                for turn in (-0.8, 0.0, 0.8):
                    way = toon_tailor.unit(np.array([0, 0, 1.0]) + lean_ * way_in + turn * np.cross(way_in, (0, 0, 1.0)))
                    begin = start + 0.5 * off * way_in - (0, 0, 0.004)
                    _, face = first_met(begin, way, corners)
                    assert face is not None and normal[face] @ way < 0, (kind, begin.round(3), way.round(2))
                    seen += 1
        assert seen > 100, (kind, seen)
        end = far(cloth.at[cloth.pieces["left inside"].grid[0, :-1]])
        assert -0.0085 < end.min() and end.max() < -0.002, (kind, "what closes it goes into the skin of this leg", end.min(), end.max())


def test_what_looks_at_the_skin_covers_nothing():
    """Of what the skin is hidden under each face looks away from the body: beside one that looks at it, skin that is well under the cloth would count as far over it."""
    for name, (look, cloth, cut) in {"a rolled hem": (*worn_by_her(),), "bermudas": short("bermudas"), "trunks": short("trunks")}.items():
        (points, faces, *_), = toon_clothes.covering({"bottom": SimpleNamespace(cloth=cloth, cut=cut, how={})})
        corners = points[faces]
        middle, normal = corners.mean(axis=1), toon_tailor.unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
        out = (far(middle + 0.002 * normal) - far(middle - 0.002 * normal)) / 0.004
        # But for the edge of a band, that turns in under the skin itself.
        inward = (out < -0.5) & (far(middle) > 0)
        assert inward.mean() < 0.01, (name, int(inward.sum()), len(out))


def worn_by_her():
    look, made = sewn("female")
    return look, made["bottom"].cloth, made["bottom"].cut


def test_the_torn_end_of_the_skin_is_under_the_cloth():
    """Over the hem the skin of the legs ends somewhere, and there it may stand out like the mouth of a trumpet, farther than the cloth hangs."""
    for name, (look, cloth, cut) in {"a rolled hem": (*worn_by_her(),), "bermudas": short("bermudas"), "trunks": short("trunks")}.items():
        made, old = {"bottom": SimpleNamespace(cloth=cloth, cut=cut, how={})}, look.skin.points
        legs = (np.abs(old[:, 0]) < 0.22) & (old[:, 2] < cut.crotch[2]) & (old[:, 2] > cut.hem_low)
        rise = np.where(legs, toon_tailor.eased((old[:, 2] - cut.hem_low - 0.012) / 0.030), 0)
        skin = SimpleNamespace(**{**vars(look.skin), "points": old + 0.032 * rise[:, None] * look.skin.normals})
        flared = SimpleNamespace(**{**vars(look), "skin": skin})
        cover, high = toon_clothes.covering(made), legs & (rise > 0.6)
        over = lambda step: np.nan_to_num(standing_over(skin.points[high] + step[high], cover[0][0], cover[0][1]), nan=-1)
        assert high.sum() > 20 and over(np.zeros_like(old)).max() > 0.006, (name, "it stands over it", int(high.sum()))
        assert over(toon_tailor.tucked(cover, skin)).max() > 0.004, (name, "and would stay there")
        step = toon_tailor.tucked(cover, skin, gives=toon_clothes.giving(flared, made))
        assert over(step).max() < -0.001, (name, "none of it is seen", over(step).max())
        bare = old[:, 2] < cut.hem_low - 0.004
        assert not step[bare].any(), (name, "and what is in sight stays")


def test_the_leg_one_looks_at_in_a_wide_one_stays():
    """From below one sees the leg up to where the cloth is closed inside: what is in sight there does not sink in, as it is not under the hem either."""
    for kind in ("bermudas", "trunks", "shorts"):
        look, cloth, cut = short(kind)
        made, at = {"bottom": SimpleNamespace(cloth=cloth, cut=cut, how={})}, look.skin.points
        step = np.linalg.norm(toon_tailor.tucked(toon_clothes.covering(made), look.skin, gives=toon_clothes.giving(look, made)), axis=1)
        for side, sign in (("left", 1), ("right", -1)):
            end = cloth.at[cloth.pieces[f"{side} inside"].grid[0, :-1]]
            leg = (at[:, 0] * sign > 0) & (np.abs(at[:, 0]) < 0.22) & (at[:, 2] < cut.crotch[2])
            beside = end[np.linalg.norm(at[leg][:, None, :2] - end[None, :, :2], axis=2).argmin(axis=1), 2]
            seen = at[leg][:, 2] < beside - 0.002
            assert seen.sum() > 20 and step[leg][seen].max() < 0.0005, (kind, side, "it stays", step[leg][seen].max())
            # Over that it goes in, but for what lies so far under a loose leg that it cannot come through.
            high = (at[leg][:, 2] > beside + 0.018) & (at[leg][:, 2] < cut.crotch[2] - 0.006)
            deep = np.nan_to_num(standing_over(at[leg][high], cloth.at, cloth.triangles("left", "right")), nan=0) < -0.027
            assert high.sum() > 20 and (deep | (step[leg][high] > 0.003)).all() and deep.mean() < 0.5, (kind, side, "over that it goes in")


def test_what_gives_is_of_the_legs_alone():
    look, _, cut = short("trunks")
    at, weights = look.skin.points, look.skin.weights.copy()
    legs = (at[:, 2] > cut.hem_low + 0.01) & (at[:, 2] < 0.62)
    # Skin of a hand, that hangs beside the thigh.
    hand = legs & (at[:, 0] > 0.13)
    weights[hand] = np.eye(len(look.bones))[look.bones.index("LeftHand")]
    gives = toon_legs.skin_inside(SimpleNamespace(**{**vars(look), "skin": SimpleNamespace(**{**vars(look.skin), "weights": weights})}), cut)
    assert (legs & ~hand).sum() > 20 and gives[legs & ~hand].all()
    assert hand.sum() > 5 and not gives[hand].any(), "a hand beside the leg stays, however near it is"
    assert not gives[at[:, 2] < cut.hem_low].any() and not gives[cut.under_edge(at) < 0.012].any(), "and so does what is in sight"


def test_the_skin_of_the_hips_is_under_the_band():
    """It ends torn a little under the edge of the band, and stands out there as well."""
    look, cloth, cut = short("trunks")
    made, skin = {"bottom": SimpleNamespace(cloth=cloth, cut=cut, how={})}, worn(*surface(far, (-0.3, -0.25, 0.8), (0.3, 0.2, 1.2)), lambda p: (p[:, 2] > 0.86) & (np.abs(p[:, 0]) < 0.2))
    skin.normals = toon_tailor.normals_of(skin.points, skin.triangles)
    rise, seen = toon_tailor.eased((0.905 - skin.points[:, 2]) / 0.02), cut.under_edge(skin.points) < 0
    skin.points = skin.points + 0.014 * rise[:, None] * skin.normals
    cover, high = toon_clothes.covering(made), rise > 0.9
    over = lambda step: np.nan_to_num(standing_over(skin.points[high] + step[high], cover[0][0], cover[0][1]), nan=-1)
    assert high.sum() > 20 and seen.sum() > 20 and over(toon_tailor.tucked(cover, skin)).max() > 0.004
    step = toon_tailor.tucked(cover, skin, gives=toon_clothes.giving(SimpleNamespace(**{**vars(look), "skin": skin}), made))
    assert over(step).max() < -0.001, over(step).max()
    assert np.linalg.norm(step[seen], axis=1).max() < 0.0005, "over the edge it stays"


def test_trunks_end_in_a_band_on_the_skin():
    _, cloth, cut = short("trunks")
    edge, end = cloth.at[cut.open[-1][:-1]], cloth.at[cloth.pieces["band"].grid[-1, :-1]]
    assert 0.0005 < far(edge).min() and far(edge).max() < 0.0065, ("on it all round", far(edge).min(), far(edge).max())
    assert far(end).max() < -0.001, ("and turned in under it", far(end).max())
    assert edge[:, 2].min() > 0.895 + 0.020, "it covers the end of the skin"
    front, back = edge[edge[:, 1].argmin(), 2], edge[edge[:, 1].argmax(), 2]
    assert 0.010 < back - front < 0.020, ("a little higher behind", back - front)
    seam = cloth.at[cloth.pieces["band"].grid[0, :-1]]
    assert far(seam).max() < 0.006 < far(cloth.at[cut.left[-3]]).max(), "under it the cloth goes out"


def test_the_front_hangs_straight_down_from_the_waist():
    for bulge in (0.0, 0.040):
        look, cloth, cut = short("trunks", bulge)
        front = cloth.at[cut.left[cut.low:, :cut.left.shape[1] // 2]]
        seam, thigh = front[:, 0], -front[(front[..., 0] > 0.07) & (front[..., 0] < 0.10), 1].min()
        # No further ahead than whichever of the two is, the waist or the thighs, that it hangs between.
        assert -seam[:, 1].min() < max(thigh, -seam[-1, 1]) + 0.006, (bulge, -seam[:, 1], thigh)
        between = np.interp(seam[3:-1, 2], [seam[2, 2], seam[-1, 2]], [min(thigh, -seam[-1, 1]), -seam[-1, 1]])
        assert (between + seam[3:-1, 1]).max() < 0.010, (bulge, "nor does it go in there", between, -seam[3:-1, 1])
        assert far(front[:-1].reshape(-1, 3)).min() > 0.0040 and far(front[-1]).min() > 0.0005, (bulge, "and it stays out of the skin")
    old = look.bottom.points[(np.abs(look.bottom.points[:, 0]) < 0.02) & (np.abs(look.bottom.points[:, 2] - 0.85) < 0.02), 1]
    assert -old.min() > max(thigh, -seam[-1, 1]) + 0.020, "the old ones do bulge"


def test_the_front_of_loose_ones_is_one_piece_down_to_the_fork():
    for kind in ("bermudas", "trunks", "shorts"):
        _, cloth, cut = short(kind)
        front = cloth.at[cut.left[:, :cut.left.shape[1] // 2]].reshape(-1, 3)
        ahead = lambda aside, height: -front[(np.abs(front[:, 0] - aside) < 0.012) & (np.abs(front[:, 2] - height) < 0.016), 1].min(initial=np.inf)
        for height, deep in ((0.10, 0.004), (0.07, 0.004), (0.04, 0.004), (-0.05, 0.015)):
            found = [ahead(aside, cut.crotch[2] + height) for aside in (0.015, 0.035, 0.055, 0.085)]
            assert min(found[:3]) > found[3] - deep, (kind, height, "between the thighs it does not go in", np.round(found, 3))


def test_the_cord_lies_on_the_cloth():
    _, cloth, _ = short("trunks")
    under = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("left", "right", "band"))
    normals = toon_tailor.normals_of(under.points, under.triangles)
    names = [name for name in cloth.pieces if name.startswith("cord")]
    assert len(names) == 5
    for name in names:
        places = cloth.at[np.unique(cloth.pieces[name].grid)]
        triangle, shares, place = toon_tailor.near(places, under)
        over = toon_tailor.dot(places - place, toon_tailor.unit((shares[:, :, None] * normals[under.triangles[triangle]]).sum(axis=1)))
        assert -0.0010 < over.min() < 0.0030 and over.max() < 0.0130, (name, over.min(), over.max())


def hem_over(look, hem):
    """A top that ends so much over the joints of the hips, as what is on the legs sees it: a round about the trunk, a finger off it."""
    low = look.joints["LeftUpLeg"][2] + hem
    heights, middle = np.arange(low - 0.004, low + 0.2, 0.006), np.array([0, look.joints["Hips"][1], 0])
    axes = toon_tailor.axes_of(toon_tailor.UP)
    trunk = SimpleNamespace(points=look.skin.points, triangles=look.skin.triangles[(np.abs(look.skin.points[:, 0]) < 0.24)[look.skin.triangles].all(axis=1)])
    round_ = toon_tailor.softened(toon_tailor.filled(toon_tailor.rounds(trunk, middle, axes, heights)), 9.0, 1.0) + 0.013
    return SimpleNamespace(hem=low, body=toon_tailor.Rounds(middle, axes, heights, round_), inside=toon_tailor.Rounds(middle, axes, heights, round_ - 0.003))


@functools.lru_cache(maxsize=None)
def shorts(sex, hem=None, belly=0.0, uneven=0.0, **more):
    """Shorts on somebody whole: (the person, the cloth, its cut, their measures). `hem`: how much over the joints of the hips a top ends that they wear over them; `more`: other measures."""
    look, how, over = whole(sex, belly, uneven), {**toon_legs.LEGS["shorts"][sex], **more}, None
    if hem is not None:
        over = hem_over(look, hem)
    return (look, *toon_legs.KINDS["shorts"].cut(look, how, over), how)


def test_shorts_are_cut_from_the_body_alone():
    for sex in ("female", "male"):
        look, cloth, cut, how = shorts(sex)
        points, joints = look.skin.points, look.joints
        assert np.isfinite(cloth.at[np.unique(cloth.triangles())]).all() and len(cloth.triangles()) < 5000, sex
        # So far over the knee as they are told to end, up to the hips, and the same on both sides.
        hem = cloth.at[cut.left[0, :-1]][:, 2] - joints["LeftLeg"][2]
        assert abs(np.median(hem) - how["over_knee"] * np.ptp(points[:, 2])) < 0.012, (sex, np.median(hem))
        edge = cloth.at[cut.open[-1][:-1]]
        sides = np.abs(edge[:, 0]) > 0.8 * np.abs(edge[:, 0]).max()
        assert np.abs(edge[sides][:, 2] - toon_legs.waist_of(look)).max() < 0.012, (sex, edge[sides][:, 2], toon_legs.waist_of(look))
        assert np.abs(cloth.at[cut.left] - cloth.at[cut.right][:, ::-1] * (-1, 1, 1)).max() < 1e-4, (sex, "symmetrical")
        # Nothing of it is in the skin, and the band, that covers the last row of the legs, lies on it.
        for name in ("left", "right"):
            assert off_the_skin(look, cloth.at[cloth.pieces[name].grid[:-1]].reshape(-1, 3)).min() > 0.0012, (sex, name)
        off = off_the_skin(look, edge)
        assert 0.0005 < off.min() and np.median(off) < 0.0065, (sex, off.min(), np.median(off), off.max())


def test_short_ones_end_as_far_over_the_knee_on_everybody():
    """Whether shins are long or short: by the floor or by the fork, the same shorts would end over the knee on one and at the middle of the thigh on another."""
    for kind, sex in (("shorts", "male"), ("shorts", "female"), ("denim_shorts", "female")):
        ends, how = [], toon_legs.LEGS[kind][sex]
        for longer in (0.0, 0.03):
            look = whole(sex)
            look = SimpleNamespace(**{**vars(look), "joints": {name: place + (0, 0, longer if name in ("LeftLeg", "RightLeg") else 0) for name, place in look.joints.items()}})
            cloth, cut = toon_legs.KINDS[kind].cut(look, how, None)
            ends.append(cloth.at[cut.left[0, [0, 1, -2]]][:, 2].mean())
        assert abs(ends[1] - ends[0] - 0.03) < 0.006, (kind, sex, ends)


def test_shorts_lie_over_the_wider_side():
    # Nobody is quite even: the narrower side alone would let the hip of the other out.
    look, cloth, cut, _ = shorts("female", uneven=0.012)
    lies = off_the_skin(look, np.concatenate([cloth.at[cut.open[-1]], cloth.at[cut.left[:-1]].reshape(-1, 3), cloth.at[cut.right[:-1]].reshape(-1, 3)]))
    assert lies.min() > 0.0005, lies.min()
    assert np.abs(cloth.at[cut.left] - cloth.at[cut.right][:, ::-1] * (-1, 1, 1)).max() < 1e-4


def test_the_band_of_shorts_goes_down_under_a_belly():
    """In front it lies lower by what the belly asks for; the sides go down with it by about half of that, so the two together say less than the front alone."""
    front, deep = {}, {}
    for belly in (0.0, 0.090):
        look, cloth, cut, _ = shorts("male", belly=belly)
        edge = cloth.at[cut.open[-1][:-1]]
        sides = np.median(edge[np.abs(edge[:, 0]) > 0.8 * np.abs(edge[:, 0]).max()][:, 2])
        front[belly] = edge[edge[:, 1].argmin(), 2]
        deep[belly] = sides - front[belly]
        assert off_the_skin(look, edge).min() > 0.0005, (belly, "and out of the skin all round")
    assert deep[0.0] < 0.015, ("without a belly it is nearly level", deep)
    assert 0.015 < front[0.0] - front[0.090] < toon_legs.SINKS + 0.002, front
    assert deep[0.090] > deep[0.0] + 0.007, ("more in front than at the sides", deep)


def test_shorts_fall_straight_from_the_hip_to_the_hem():
    # At the side no place between two others goes in behind the straight line between them, though the thigh does under the hip.
    for sex in ("female", "male"):
        _, cloth, cut, _ = shorts(sex)
        line = cloth.at[cut.left[:, cut.left.shape[1] // 2]]
        line = line[4:line[:, 2].searchsorted(cut.crotch[2] + 0.06)]
        for low in range(len(line) - 2):
            for high in range(low + 2, len(line)):
                share = (line[low + 1:high, 2] - line[low, 2]) / (line[high, 2] - line[low, 2])
                behind = line[low, 0] + share * (line[high, 0] - line[low, 0]) - line[low + 1:high, 0]
                assert behind.max() < 0.0030, (sex, low, high, behind.max())


def test_shorts_have_a_small_slit_at_the_side():
    _, cloth, cut, how = shorts("male", curve=(0.0, 0.0), slit=0.010)
    ring = cloth.at[cut.left[0, :-1]][:, 2]
    # The legs of somebody at rest stand apart, and the hem goes square to them: each place is compared with those two farther on at either side.
    over = ring - (np.roll(ring, 2) + np.roll(ring, -2)) / 2
    half = len(ring) // 2
    assert 0.6 * how["slit"] < over[half] < 1.2 * how["slit"], (over[half], "it goes up at the outer side")
    assert np.abs(np.delete(over, range(half - 3, half + 4))).max() < 0.2 * how["slit"], (over, "and nowhere else")


def test_short_legs_hang_side_by_side_on_who_stands():
    """At rest the legs of the files are apart. When somebody stands the inner sides of short legs touch from the fork to the hem: no light falls through, and one goes into the other only as far as
    the thighs in them do."""
    for kind, sex in (("shorts", "male"), ("shorts", "female"), ("denim_shorts", "female")):
        look, how = whole(sex), toon_legs.LEGS[kind][sex]
        cloth, cut = toon_legs.KINDS[kind].cut(look, how, None)
        hip, knee = look.joints["LeftUpLeg"], look.joints["LeftLeg"]
        turn = np.arctan2((knee - hip)[0], (hip - knee)[2]) + np.radians(2.5)
        across = lambda places: hip[0] + np.cos(turn) * (places - hip)[..., 0] + np.sin(turn) * (places - hip)[..., 2]
        ring = cloth.at[cut.left[:cut.low, :-1]]
        inner, thigh = across(ring).min(axis=1), look.skin.weights[:, look.bones.index("LeftUpLeg")] > 0.6
        thigh = look.skin.points[thigh & (look.skin.points[:, 2] > ring[..., 2].min()) & (look.skin.points[:, 2] < ring[..., 2].max())]
        assert min(-0.0040, across(thigh).min() - 0.0095) < inner.min() and inner.max() < 0.0012, (kind, sex, inner, across(thigh).min())


def test_short_legs_close_over_the_lap_of_who_sits():
    """The thighs come up by a right angle and go apart: the front of shorts between them goes up with them, where the skin under it stays on the hips, and the two legs stay side by side under the
    fork. Who stands looks as before, to half a millimetre."""
    for kind, sex in (("shorts", "male"), ("shorts", "female"), ("denim_shorts", "female")):
        look = whole(sex)
        cloth, cut = toon_legs.KINDS[kind].cut(look, toon_legs.LEGS[kind][sex], None)
        bones, before = list(look.bones), toon_tailor.follows(cloth, look, "bottom")
        stood = toon_tailor.standing(cloth.at, before, look)

        def seated(places, weights, apart=np.radians(14)):
            out = places * (1 - sum(weights[:, bones.index(side + "UpLeg")] for side in ("Left", "Right")))[:, None]
            for side, sign in (("Left", 1), ("Right", -1)):
                hip, c, s = look.joints[side + "UpLeg"], np.cos(apart), sign * np.sin(apart)
                x, y, z = (places - hip).T
                # (Up in front: what hung down points ahead, and then aside.)
                out += weights[:, [bones.index(side + "UpLeg")]] * (hip + np.stack([c * x - s * z, c * z + s * x, -y], axis=1))
            return out

        # Right under the fork, half way down to the hem: how far apart the fronts of the two legs are.
        rings = cut.left[cut.low // 2:cut.low, 1:6]
        slot = lambda weights: 2 * seated(cloth.at, weights)[rings][..., 0].min(axis=1)
        was = slot(before)
        after = toon_legs.on_the_lap(cloth, cut, look, before)
        seen = np.unique(cloth.triangles(*[name for name in cloth.pieces if "inside" not in name]))
        assert np.abs(toon_tailor.standing(cloth.at, after, look) - stood)[seen].max() < 0.0005, (kind, sex)
        assert np.abs(after.sum(axis=1) - 1)[np.unique(cloth.triangles())].max() < 1e-6, (kind, sex)
        now = slot(after)
        assert was[-1] > 0.020 and now[-1] < 0.004 and now.mean() < 0.85 * was.mean(), (kind, sex, was, now)


def test_the_seat_is_one_sheet():
    """Cloth spans the seat from one side to the other and does not follow the skin in between its halves; so nothing dark goes down the middle of it, right to the fork."""
    for kind, sex, shoe in BODY_ALONE + [("shorts", "male", None), ("shorts", "female", None)]:
        _, cloth, cut, _ = long_ones(kind, sex, shoe)
        half = cut.left.shape[1] // 2
        for row in range(cut.low, len(cut.left) - 1):
            x, y, z = cloth.at[cut.left[row, half:]].T
            if z.mean() < cut.crotch[2] + 0.045:
                continue
            between = x < x[y.argmax()]
            assert (y.max() - y[between]).max(initial=0) < 0.0045, (kind, sex, row, y.max() - y[between])


def test_the_hem_of_shorts_lies_level_on_who_stands():
    """In the pose of the files the legs stand apart: there it goes up to the outer side, by as much as the thighs come nearer to each other when somebody stands at ease."""
    for sex in ("female", "male"):
        _, cloth, cut, _ = shorts(sex, curve=(0.0, 0.0), slit=None)
        ring = cloth.at[cut.left[0, :-1]]
        line = np.polyfit(ring[:, 0], ring[:, 2], 1)[0]
        square = shorts(sex, curve=None, slit=None)
        other = square[1].at[square[2].left[0, :-1]]
        assert 0.8 * toon_legs.LEVEL < np.arctan(line) - np.arctan(np.polyfit(other[:, 0], other[:, 2], 1)[0]) < 1.2 * toon_legs.LEVEL, (sex, np.degrees(np.arctan(line)))


def test_the_hem_of_a_womans_shorts_is_a_soft_line():
    """It is lowest in front of the thigh and behind it, a little higher between the legs, and goes up into the seam at the side, in a bow and not in a step."""
    _, cloth, cut, how = shorts("female")
    straight = shorts("female", curve=(0.0, 0.0))
    up = cloth.at[cut.left[0, :-1]][:, 2] - straight[1].at[straight[2].left[0, :-1]][:, 2]
    around = len(up)
    assert abs(up[0] - how["curve"][0]) < 0.004 and abs(up[around // 2] - how["curve"][1]) < 0.004, (up[0], up[around // 2])
    for quarter in (around // 4, 3 * around // 4):
        assert abs(up[quarter]) < 0.003, ("not in front, nor behind", up[quarter])
    assert np.abs(np.diff(up, 2)).max() < 0.5 * how["curve"][1], ("in a bow", np.abs(np.diff(up, 2)).max())


def test_sports_shorts_stand_off_at_the_sides():
    """Beside the hip they are wider by what they are told to be, in front and behind they lie as they did, and up at the waist they do not stand off."""
    wide = {}
    for much in (0.0, 0.010):
        _, cloth, cut, _ = shorts("female", flare=much)
        # (Read between the rows: they lie two centimetres apart there, and the nearest one of either was another.)
        level, out, deep = cloth.at[cut.left][:, :, 2].mean(axis=1), cloth.at[cut.left][:, :, 0].max(axis=1), np.ptp(cloth.at[cut.left][:, :, 1], axis=1)
        wide[much] = [np.interp(height, level, out) for height in (cut.crotch[2] + 0.03, cut.waist - 0.004)] + [np.interp(cut.crotch[2] + 0.03, level, deep)]
    more = np.subtract(wide[0.010], wide[0.0])
    assert 0.005 < more[0] < 0.012 and abs(more[1]) < 0.0035 and abs(more[2]) < 0.004, more


def test_of_the_cord_one_sees_what_a_top_leaves():
    cords = lambda cloth: sorted(name for name in cloth.pieces if name.startswith("cord"))
    assert len(cords(shorts("male")[1])) == 5, "a bow on the band where there is no top"
    assert not cords(shorts("male", hem=0.0)[1]), "under a top one sees none on a man"
    for tied in (False, True):
        look, cloth, cut, how = shorts("female", hem=0.0, bow=tied)
        assert cords(cloth) == ["cord end one", "cord end two"] + ["cord knot", "cord loop one", "cord loop two"] * tied, cords(cloth)
        under = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("left", "right"))
        lies = SimpleNamespace(skin=SimpleNamespace(points=under.points, triangles=under.triangles, normals=toon_tailor.normals_of(under.points, under.triangles)))
        hem = look.joints["LeftUpLeg"][2]
        for name in cords(cloth):
            places = cloth.at[np.unique(cloth.pieces[name].grid)]
            assert off_the_skin(lies, places).max() < 0.0085, (name, "on the cloth", off_the_skin(lies, places).max())
            if "end" in name:
                assert hem - 1.3 * how["tails"] < places[:, 2].min() < hem - 0.6 * how["tails"] and np.abs(places[:, 0]).max() < 0.015, (name, "as long as told, in the middle")
            if tied:
                # The whole bow is in sight, right under the hem.
                assert hem - 0.014 < places[:, 2].max() < hem + 0.001, (name, places[:, 2].max() - hem)
            else:
                assert places[:, 2].max() > hem, (name, "from under the hem")
        if tied:
            one, two = (cloth.at[np.unique(cloth.pieces[f"cord loop {word}"].grid)] for word in ("one", "two"))
            assert one[:, 0].min() < -0.014 and two[:, 0].max() > 0.014 and max(np.ptp(one[:, 2]), np.ptp(two[:, 2])) < 0.7 * how["tails"], "a loop falls to either side, and is shorter than the ends"


def test_shorts_go_on_up_under_a_top():
    look, cloth, cut, how = shorts("female", hem=0.02)
    top = max(cloth.at[cut.left[-1]][:, 2].max(), cloth.at[cut.right[-1]][:, 2].max())
    assert look.joints["LeftUpLeg"][2] + 0.02 + 0.5 * how["waist_in"] < top, "far enough not to be looked into"
    # What goes on up there lies on the body too, though that goes out over a belly above the place where shorts end by themselves.
    look, cloth, cut, how = shorts("male", hem=0.070, belly=0.09)
    edge = off_the_skin(look, cloth.at[np.concatenate([cut.left[-1], cut.right[-1]])])
    assert -0.0015 < edge.min() and edge.max() < 0.012, (edge.min(), edge.max())
    # A top that ends higher up than shorts go does not hang over them: they end in their band.
    short_top = shorts("female", hem=0.16)
    assert "band" in short_top[1].pieces and abs(short_top[1].at[short_top[2].open[-1]][:, 2].max() - toon_legs.waist_of(short_top[0])) < 0.03


def test_shorts_under_a_belly_have_no_waist():
    """Narrow hips under a belly, thighs that stand out below them, a tee that ends in between: from its hem the shorts fall straight at the sides, and do not go in under it and out again."""
    def sides(belly):
        look, how = whole("male", belly=0.09), toon_legs.LEGS["shorts"]["male"]
        points, hip = look.skin.points, look.joints["LeftUpLeg"][2]
        out = 0.030 * np.exp(-0.5 * ((points[:, 2] - hip + 0.05) / 0.030) ** 2) * toon_tailor.eased(np.abs(points[:, 0]) / 0.12)
        points[:, 0] += np.sign(points[:, 0]) * out * (np.abs(points[:, 0]) < 0.24)
        look.skin.normals = toon_tailor.normals_of(points, look.skin.triangles)
        over = hem_over(look, 0.02)
        over.goes_over, over.belly = belly, belly
        cloth, cut = toon_legs.KINDS["shorts"].cut(look, how, over)
        at = cloth.at[cut.left]
        width = lambda height: max(np.interp(height, at[:, column, 2], at[:, column, 0]) for column in range(at.shape[1]))
        return [width(over.hem - low) for low in np.arange(0.0, 0.16, 0.01)]

    before, now = sides(False), sides(True)
    assert max(before) - before[0] > 0.025, ("what this test is about", before)
    assert max(now) - now[0] < 0.6 * (max(before) - before[0]) and np.diff(now).max() < 0.004 and max(now) - max(before) < 0.008, (now, before, "straight down, and hardly wider than they were")


def dressed_stout(thighs):
    """Tee and trousers, hung, on a man with a deep belly whose hips go in and whose thighs stand out below them by `thighs` metres each: (the person, what `toon_clothes.hung_on` gives)."""
    look = person("male", whole=True, stout=0.045)
    points, hip = look.skin.points, look.joints["LeftUpLeg"][2]
    points[:, 1] -= 0.09 * np.exp(-0.5 * (((points[:, 2] - hip - 0.13) / 0.075) ** 2 + (points[:, 0] / 0.11) ** 2)) * (points[:, 1] < look.joints["Hips"][1])
    points[:, 0] += np.sign(points[:, 0]) * thighs * (np.exp(-0.5 * ((points[:, 2] - hip + 0.14) / 0.045) ** 2) - np.exp(-0.5 * ((points[:, 2] - hip - 0.02) / 0.060) ** 2)) * toon_tailor.eased(np.abs(points[:, 0]) / 0.12) * (np.abs(points[:, 0]) < 0.26)
    look.skin.normals = toon_tailor.normals_of(points, look.skin.triangles)
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    plain = dict(pattern="plain", colours=dict(cloth=(200, 60, 60), trim=(240, 240, 240)))
    toon_clothes.OUTFITS["nobody"] = dict(top=dict(plain, kind="tee"), bottom=dict(plain, kind="trousers"))
    try:
        return look, toon_clothes.hung_on(look)
    finally:
        del toon_clothes.OUTFITS["nobody"]


def test_trousers_of_a_stout_man_have_no_waist_under_his_tee():
    """Narrow hips under a belly and thighs that stand out below them: on who stands tee and trousers fall at the sides in one line, and neither comes through the other."""
    def sides(plain):
        real = toon_legs.one_side
        toon_legs.one_side = (lambda *_: None) if plain else real
        try:
            look, hung = dressed_stout(0.030)
        finally:
            toon_legs.one_side = real
        legs, own, tee, theirs = hung["bottom"].cloth, hung["bottom"].follow, hung["top"].cloth, hung["top"].follow
        legs_at, tee_at = toon_tailor.standing(legs.at, own, look), toon_tailor.standing(tee.at, theirs, look)
        hem = tee_at[tee.pieces["front"].grid[0]][:, 2].min()
        width = lambda at, faces, height: across(at, faces, height)[1]
        return look, [width(legs_at, legs.triangles(), hem - low) for low in np.arange(0.004, 0.20, 0.01)], width(tee_at, tee.triangles("front", "back"), hem + 0.012)

    (look, before, _), (_, now, tee) = sides(True), sides(False)
    assert toon_legs.stoutly(look) > 0.9 and toon_legs.stoutly(whole("male")) == 0
    assert max(before) - before[0] > 0.008, ("what this test is about", np.round(before, 4))
    assert max(now) - now[0] < 0.6 * (max(before) - before[0]) and max(now) - max(before) < 0.004, (np.round(now, 4), np.round(before, 4), "one line, and hardly wider than they were")
    assert tee > now[0] - 0.002, ("the tee goes out with them", tee, now[0])


def test_a_stout_leg_narrows_to_the_hem():
    """The calf of a thick leg does not ask for a hem as wide as a tube; whoever is not stout has the leg as it was."""
    real, wide = toon_legs.stoutly, {}
    for stout in (0.0, 1.0):
        toon_legs.stoutly = lambda _: stout
        try:
            look, how = whole("male"), toon_legs.LEGS["trousers"]["male"]
            cloth, cut = toon_legs.KINDS["trousers"].cut(look, how)
        finally:
            toon_legs.stoutly = real
        ring = cloth.at[cut.left[2, :-1]]
        wide[stout] = np.ptp(ring[:, 0]) + np.ptp(ring[:, 1])
        assert off_the_skin(look, cloth.at[cut.left[:cut.low]].reshape(-1, 3)).min() > 0.0010, stout
    assert wide[1.0] < 0.93 * wide[0.0], wide


def test_the_parts_of_shorts_have_their_colours():
    colours = dict(cloth=(200, 60, 60), cord=(250, 250, 250), side=(60, 200, 60), hem=(60, 60, 200), waistband=(200, 200, 40), stripe=(40, 200, 200), light=(40, 200, 200), dark=(200, 40, 200))
    look = whole("male")
    look.name = "somebody"
    named = {pattern: about.colours for pattern, about in toon_legs.SHORTS.items()}
    assert set(toon_patterns.PATTERNS) < set(named) and not named["plain"], "plain, and every cloth there is"
    hue = lambda got, word: np.abs(got / np.maximum(got.max(axis=-1, keepdims=True), 1e-6) - np.array(colours[word]) / max(colours[word])).max(axis=-1) < 0.15
    for more in (("side", "hem", "waistband"), ()):
        entry = dict(kind="shorts", pattern="plain", colours={word: colours[word] for word in ("cloth", "cord", *more)})
        toon_clothes.OUTFITS["somebody"] = dict(bottom=entry)
        try:
            made = toon_clothes.cut_and_painted(look, 384)["bottom"]
        finally:
            del toon_clothes.OUTFITS["somebody"]
        found = {}
        for number, name in enumerate(("left", "right", "band")):
            part = made.sheet.part(name)
            there = made.sheet.there[part.box] if made.sheet.there.shape == made.sheet.colour.shape[:2] else np.ones(part.u.shape, bool)
            uv, got = made.cloth.pieces[name].uv, made.sheet.colour[part.box]
            some = (part.v > uv[..., 1].min() + 0.03) & (part.v < uv[..., 1].max() - 0.04)
            found[name] = {word: hue(got, word) for word in ("cloth", "side", "hem", "waistband")}
            if name != "band":
                over = toon_legs.beside(part, number)
                assert found[name]["side" if more else "cloth"][some & (over < -0.1 * toon_legs.STRIPE)].mean() > 0.9, (name, more, "the stripe down the side")
                away = (over > 0.5 * toon_legs.STRIPE) & (np.abs(part.u) < 0.09) & some
                assert found[name]["cloth"][away].mean() > 0.85, (name, more)
                low = (over > 0.5 * toon_legs.STRIPE) & (np.abs(part.u) < 0.09) & (part.v > 0.002) & (part.v < 0.009)
                assert found[name]["hem" if more else "cloth"][low].mean() > 0.8, (name, more, "the band at the hem")
        assert found["band"]["waistband" if more else "cloth"].mean() > 0.35, more


@functools.lru_cache(maxsize=None)
def long_ones(kind, sex, shoe=None, **more):
    """What is cut from somebody whole, as `shorts`; long legs over a shoe of that kind: (the person, the cloth, its cut, their measures)."""
    look, how = whole(sex), {**toon_legs.LEGS[kind][sex], **more}
    look.shoes = look.skin
    return (look, *toon_legs.KINDS[kind].cut(look, how, None, toon_shoes.in_a_leg(look, dict(kind=shoe)) if shoe else None), how)


BODY_ALONE = [("trousers", "male", "sneakers"), ("trousers", "female", "sneakers"), ("suit_trousers", "male", "dress_shoes"), ("suit_trousers", "female", None), ("jeans", "female", None),
              ("denim_shorts", "female", None)]


def test_what_is_worn_by_who_takes_all_off_is_cut_from_the_body():
    for kind, sex, shoe in BODY_ALONE:
        look, cloth, cut, how = long_ones(kind, sex, shoe)
        points = look.skin.points
        assert np.isfinite(cloth.at[np.unique(cloth.triangles())]).all() and len(cloth.triangles()) < 5000, (kind, sex, len(cloth.triangles()))
        assert np.abs(cloth.at[cut.left] - cloth.at[cut.right][:, ::-1] * (-1, 1, 1)).max() < 1e-4, (kind, sex, "symmetrical")
        lies = off_the_skin(look, np.concatenate([cloth.at[cut.left[:-1]].reshape(-1, 3), cloth.at[cut.right[:-1]].reshape(-1, 3)]))
        assert lies.min() > 0.0010, (kind, sex, "out of the skin", lies.min())
        hem = cloth.at[cut.left[0, :-1]][:, 2]
        if "over" in how:
            assert abs(np.median(hem) - points[:, 2].min() - how["over"] * np.ptp(points[:, 2])) < 0.016, (kind, sex, "its hem is as high as told", np.median(hem) - points[:, 2].min())
        else:
            # Very short ones: between the legs as far over the knee as told, under the fork, and at the outer side higher up.
            inner, outer = hem[[0, 1, -1]].mean(), hem[len(hem) // 2 - 1:len(hem) // 2 + 2].mean()
            assert abs(inner - look.joints["LeftLeg"][2] - how["over_knee"] * np.ptp(points[:, 2])) < 0.016 and inner < cut.crotch[2], (kind, inner, cut.crotch[2])
            assert 0.6 * how["rise"] < outer - inner < 1.4 * how["rise"], (kind, outer - inner)


def across(points, triangles, height):
    """How far aside (x) a surface goes at a height: from where to where."""
    corner, out = points[triangles], []
    for one, two in ((0, 1), (1, 2), (2, 0)):
        low, high = corner[:, one], corner[:, two]
        cuts = (low[:, 2] > height) != (high[:, 2] > height)
        share = (height - low[cuts, 2]) / (high[cuts, 2] - low[cuts, 2])
        out.append(low[cuts, 0] + share * (high[cuts, 0] - low[cuts, 0]))
    aside = np.concatenate(out)
    return np.array([aside.min(), aside.max()])


def test_long_legs_are_as_much_wider_than_the_leg_as_told():
    """Seen from in front they lie near the thigh, break at the knee and stand off the shin, on any leg; and they hang about as far from the other one as the leg in them, or nearer by what is told: with
    all of their width at the outer side somebody seems to stand with the legs apart. (That is the cut they begin with: `falls` 0. How they fall from there: `test_a_long_leg_falls_in_clean_lines`.)"""
    for kind, sex, shoe, loose in [(*one, None) for one in BODY_ALONE[:-1]] + [("trousers", "male", "sneakers", "wide")]:
        look, cloth, cut, how = long_ones(kind, sex, shoe, falls=0.0, **({"loose": loose} if loose else {}))
        points, tall, table = look.skin.points, np.ptp(look.skin.points[:, 2]) / 1000, np.transpose(toon_legs.WIDE if loose else how["loose"])
        leg = look.skin.triangles[(points[look.skin.triangles][:, :, 0] > 0.005).all(axis=1)]
        ends = [look.joints[name][2] for name in ("LeftUpLeg", "LeftLeg", "LeftFoot")]
        lowest = cloth.at[cut.left[0]][:, 2].max() + (sum(how["cuff"]) + 0.02 if how.get("cuff") else 0.02)
        for level in (0.75, 0.90, 1.05, 1.20, 1.35, 1.50, 1.65, 1.80):
            height = np.interp(level, (0, 1, 2), ends)
            if not lowest < height < cut.crotch[2] - 0.05:
                continue
            bare, worn = across(points, leg, height), across(cloth.at, cloth.triangles("left"), height)
            wider, nearer = (tall * np.interp(level, table[0], told) for told in table[1:])
            assert abs(np.ptp(worn) - np.ptp(bare) - max(wider, 2 * how["thick"])) < (0.009 if loose else 0.007), (kind, sex, loose, level, np.ptp(worn) - np.ptp(bare), wider)
            assert abs(bare.mean() - worn.mean() - nearer) < 0.007, (kind, sex, loose, level, bare.mean() - worn.mean(), nearer)


def test_a_long_leg_falls_in_clean_lines():
    """From the thigh to the hem the outer side, the front and the back are each one line: they go in at the knee no more than a few millimetres, and at the calf they do not go out again. One that follows the leg does."""
    for kind, sex, shoe in BODY_ALONE[:-1]:
        waves = {}
        for falls in (0.0, 1.0):
            look, cloth, cut, how = long_ones(kind, sex, shoe, falls=falls)
            knee, foot = look.joints["LeftLeg"], look.joints["LeftFoot"]
            # Seen along the leg, which leans at rest: how far each side is from the line of its joints.
            top, low = knee[2] + 0.09, max(foot[2] + 0.13, cloth.at[cut.left[0]][:, 2].max() + 0.05)
            if shoe:
                # (Over a shoe it breaks: under that it goes out in front.)
                low = max(low, cloth.at[cut.left[0]][:, 2].max() + 0.18)
            rows = [row for row in range(cut.low) if low < cloth.at[cut.left[row]][:, 2].mean() < top]
            line = {"outer": [cloth.at[cut.left[row]][:, 0].max() for row in rows], "front": [-cloth.at[cut.left[row]][:, 1].min() for row in rows], "back": [cloth.at[cut.left[row]][:, 1].max() for row in rows]}
            height = np.array([cloth.at[cut.left[row]][:, 2].mean() for row in rows])
            waves[falls] = {side: np.array(at) - np.interp(height, height[[0, -1]], np.array(at)[[0, -1]]) for side, at in line.items()}
        for side in ("outer", "front", "back"):
            assert waves[1.0][side].min() > -0.0060, (kind, sex, side, "it goes in nowhere", waves[1.0][side].round(4))
        assert max(np.ptp(wave) for wave in waves[1.0].values()) < 0.009 < 0.013 < max(np.ptp(wave) for wave in waves[0.0].values()), (kind, sex, waves)


def test_no_light_falls_between_the_legs_of_who_stands_upright():
    """In the clip everybody comes with the thighs hang straight down, neither apart nor leaning in. From the fork short legs are closed all the way to the hem then and long ones for a hand's breadth, with the weights they go by."""
    for kind, sex, shoe in BODY_ALONE + [("shorts", "male", None), ("shorts", "female", None)]:
        look, cloth, cut, _ = long_ones(kind, sex, shoe)
        look.whole = True
        cloth, cut = toon_legs.KINDS[kind].cut(look, toon_legs.LEGS[kind][sex], None, toon_shoes.in_a_leg(look, dict(kind=shoe)) if shoe else None)
        stood = toon_tailor.standing(cloth.at, toon_tailor.follows(cloth, look, "bottom"), look, 0.0)
        fork = stood[cut.left[cut.low, 0], 2]
        for row in range(cut.low):
            ring = stood[cut.left[row]]
            if cut.short or ring[:, 2].mean() > fork - 0.080:
                assert ring[:, 0].min() < 0.0008, (kind, sex, row, ring[:, 0].min())


def test_a_long_hem_is_level_and_goes_over_the_shoe():
    for kind, sex, shoe in BODY_ALONE[:3]:
        look, cloth, cut, _ = long_ones(kind, sex, shoe)
        hem = cloth.at[cut.left[0, :-1]]
        square = (hem - hem.mean(axis=0)) @ toon_tailor.unit(-cut.way[0])
        assert np.ptp(square) < 0.018, (kind, sex, "no bite out of its front", np.ptp(square))
        made = toon_shoes.in_a_leg(look, dict(kind=shoe))
        lies = SimpleNamespace(skin=SimpleNamespace(points=made.points, triangles=made.triangles, normals=made.normals))
        assert off_the_skin(lies, hem).min() > 0.0, (kind, sex, "and not in it", off_the_skin(lies, hem).min())


def test_a_long_leg_is_measured_down_to_the_ankle():
    """There the skin goes with the foot already, on one body higher up than on another. That must not make the leg of the trousers narrower; and its end does not hang on the foot."""
    look = whole("male")
    bones, height, low = list(look.bones), look.skin.points[:, 2], look.joints["LeftFoot"][2]
    share, weights = 0.6 * toon_tailor.eased((low + 0.11 - height) / 0.05), look.skin.weights.copy()
    for side in ("Left", "Right"):
        shin, foot = bones.index(side + "Leg"), bones.index(side + "Foot")
        weights[:, foot], weights[:, shin] = weights[:, foot] + share * weights[:, shin], (1 - share) * weights[:, shin]
    wide = []
    for one in (look.skin.weights, weights):
        person = SimpleNamespace(**{**vars(look), "shoes": look.skin, "skin": SimpleNamespace(**{**vars(look.skin), "weights": one})})
        cloth, cut = toon_legs.KINDS["trousers"].cut(person, toon_legs.LEGS["trousers"]["male"], None, toon_shoes.in_a_leg(person, dict(kind="sneakers")))
        wide.append([np.ptp(cloth.at[cut.left[row]][:, 0]) for row in range(8)])
    assert np.abs(np.subtract(*wide)).max() < 0.0015, wide
    free = toon_legs.foot_free(weights, bones)
    foot = [k for k, bone in enumerate(bones) if bone.startswith(("LeftFoot", "LeftToe"))]
    assert np.abs(free.sum(axis=1) - weights.sum(axis=1)).max() < 1e-6 and free[:, foot].sum(axis=1).max() < 0.3001


def test_the_end_of_a_long_leg_keeps_level_when_the_foot_turns():
    """Over a shoe that is open there nearly all of it hangs on the shin: with the bare foot of somebody on heels the hem came down in front in a point."""
    look, _, cut, _ = long_ones("suit_trousers", "female")
    bones = list(look.bones)
    foot = [k for k, bone in enumerate(bones) if bone.startswith(("LeftFoot", "LeftToe"))]
    follow = np.zeros((4, len(bones)))
    follow[:, foot[0]], follow[:, bones.index("LeftLeg")] = (0.0, 0.02, 0.4, 0.8), (1.0, 0.98, 0.6, 0.2)
    for on_shoe, most in ((False, 0.041), (True, 0.351)):
        cut.on_shoe = on_shoe
        out = toon_legs.off_the_foot(follow, cut, bones)
        assert out[:, foot].sum(axis=1).max() < most and np.abs(out.sum(axis=1) - 1).max() < 1e-6, (on_shoe, out[:, foot].sum(axis=1))


def test_the_pockets_of_jeans_lie_high_on_the_seat():
    """Their points are six centimetres under the joints of the hip, wherever the waist is: under a shirt that hangs out one sees half of a pocket at the least."""
    tips = []
    for upper in (0.0, 0.06):
        _, cloth, cut, _ = long_ones("jeans", "female", upper=upper)
        size, under = toon_legs.pocket_on(cloth, cut, "left", 3 * cut.left.shape[1] // 4)
        tips.append(cloth.at[cut.left[-1, 3 * cut.left.shape[1] // 4], 2] - under - size * 0.118 - cut.hip)
    assert max(np.abs(np.array(tips) + 0.064)) < 0.003 and 0.7 < size < 0.95, tips


def test_a_long_leg_of_the_body_alone_lets_nobody_look_in():
    """Over a low shoe, or ending over the ankle, it is closed inside: from below one sees the wrong side of the cloth or the leg."""
    for kind, sex, shoe in (("jeans", "female", None), ("suit_trousers", "female", None), ("denim_shorts", "female", None)):
        look, cloth, cut, _ = long_ones(kind, sex, shoe)
        end = off_the_skin(look, cloth.at[cloth.pieces["left inside"].grid[0, :-1]])
        assert -0.0090 < end.min() and end.max() < -0.0015, (kind, end.min(), end.max())


def painted(kind, sex, pattern, colours, more={}, size=512):
    look = whole(sex)
    look.name, look.shoes = "somebody", look.skin
    toon_clothes.OUTFITS["somebody"] = dict(bottom=dict(kind=kind, pattern=pattern, colours=colours, cut=more))
    try:
        return look, toon_clothes.cut_and_painted(look, size)["bottom"]
    finally:
        del toon_clothes.OUTFITS["somebody"]


def test_trousers_have_their_stripe_and_their_bands():
    colours = dict(cloth=(200, 60, 60), side=(60, 200, 60))
    look, made = painted("trousers", "male", "plain", colours, dict(bands=((0.27, 0.33, (60, 60, 200)),)))
    hue = lambda got, ink: np.abs(got / np.maximum(got.max(axis=-1, keepdims=True), 1e-6) - np.array(ink) / max(ink)).max(axis=-1) < 0.15
    floor = made.cut.stood[:, 2].min() if hasattr(made.cut, "stood") else 0
    for number, name in enumerate(("left", "right")):
        part, grid = made.sheet.part(name), made.cloth.pieces[name].grid
        got, uv = made.sheet.colour[part.box], made.cloth.pieces[name].uv
        knee = 0.55 * uv[made.cut.low, 0, 1]
        over = toon_legs.beside(part, number, True)
        some = (part.v > uv[..., 1].min() + 0.03) & (part.v < uv[..., 1].max() - 0.04)
        blue = hue(got, (60, 60, 200))
        green = hue(got, colours["side"])
        assert green[some & ~blue & (over < -0.1 * toon_legs.STRIPE)].mean() > 0.9, (name, "the stripe down the side")
        assert hue(got, colours["cloth"])[some & ~blue & (over > 0.5 * toon_legs.STRIPE) & (np.abs(part.u) < 0.07)].mean() > 0.85, (name, "and the cloth beside it")
        # It is one straight line all the way down: its middle lies on the seam at the side over the knee and under it, and that seam wavers by less than a centimetre on who wears it.
        for high in (part.v < 0.6 * knee, part.v > knee):
            assert abs(part.u[some & green & high].mean()) < 0.006, (name, "on the seam")
        seam = np.array([made.cloth.at[grid[row], 1][np.abs(uv[row, :, 0]).argmin()] for row in range(1, int(0.8 * made.cut.low))])
        assert np.abs(seam - np.polyval(np.polyfit(np.arange(len(seam)), seam, 1), np.arange(len(seam)))).max() < 0.010, (name, "straight", seam)
        # The band: level round the leg of who stands, between 27 and 33 cm over the floor they stand on in their shoes.
        up = np.interp(part.v[:, part.v.shape[1] // 2], uv[:, uv.shape[1] // 2, 1], made.cloth.at[grid[:, grid.shape[1] // 2], 2]) - look.skin.points[:, 2].min() + toon_legs.SOLE
        column = blue[:, np.abs(part.u[0]) < 0.05].mean(axis=1) > 0.5
        assert column.any() and abs(up[column].min() - 0.27) < 0.014 and abs(up[column].max() - 0.33) < 0.014, (name, up[column].min(), up[column].max())


def test_a_crease_is_pressed_into_the_legs_of_a_suit():
    for kind, there in (("suit_trousers", True), ("trousers", False)):
        _, made = painted(kind, "male", "plain", dict(cloth=(90, 90, 140)))
        part, uv = made.sheet.part("left"), made.cloth.pieces["left"].uv
        row = int(0.35 * part.v.shape[0])
        line, bump = part.u[row], made.sheet.bump[part.box][row]
        for column in (uv.shape[1] // 4, 3 * uv.shape[1] // 4):
            at = np.interp(part.v[row, 0], uv[:, column, 1], uv[:, column, 0])
            stands = bump[np.abs(line - at) < 0.0012].max() - bump[(np.abs(line - at) > 0.006) & (np.abs(line - at) < 0.012)].mean()
            assert (stands > 0.0006) == there, (kind, column, stands)


def test_pressed_legs_have_no_folds_across():
    """In dark cloth level folds over the knee look like stripes across a leg that has been pressed. Over the shoe it breaks all the same."""
    across, breaks = {}, {}
    for kind in ("suit_trousers", "trousers"):
        for sex in ("female", "male"):
            _, made = painted(kind, sex, "plain", dict(cloth=(90, 90, 140)))
            part, uv, low = made.sheet.part("left"), made.cloth.pieces["left"].uv, made.cut.low
            # Between the seam inside and the crease, from over the hem to well under the fork.
            columns = [int(share * (uv.shape[1] - 1)) for share in (0.10, 0.20)]
            v = part.v[:, 0]
            one, two = (np.interp(v, uv[:low + 1, column, 1], uv[:low + 1, column, 0]) for column in columns)
            strip = (part.u > np.minimum(one, two)[:, None]) & (part.u < np.maximum(one, two)[:, None])
            line = np.array([made.sheet.bump[part.box][row][strip[row]].mean() if strip[row].any() else np.nan for row in range(len(v))])
            fork = uv[low, 0, 1]
            across[kind, sex] = np.ptp(line[np.isfinite(line) & (v > 0.24 * fork) & (v < 0.72 * fork)])
            breaks[kind, sex] = np.ptp(line[np.isfinite(line) & (v > 0.04) & (v < 0.24 * fork)])
    assert max(across["suit_trousers", sex] for sex in ("female", "male")) < 0.0008, across
    assert breaks["suit_trousers", "male"] > 0.0010 and breaks["suit_trousers", "female"] < 0.0004, ("on her heels they end over the shoe", breaks)


def test_the_trousers_of_a_womans_suit_go_up_to_her_waist():
    """What is worn under an open jacket ends there: with lower ones one would see a hand of skin between the two."""
    look = whole("female")
    points, hip = look.skin.points, look.joints["LeftUpLeg"][2]
    wide = lambda level: np.ptp(points[(np.abs(points[:, 2] - level) < 0.008) & (np.abs(points[:, 0]) < 0.19)][:, 0])
    narrow = min(wide(level) for level in np.arange(hip + 0.06, hip + 0.22, 0.01))
    share = {kind: wide(long_ones(kind, "female", None)[2].waist) / narrow for kind in ("suit_trousers", "trousers")}
    assert share["suit_trousers"] < 1.12 < 1.16 < share["trousers"], share


def test_every_bottom_comes_in_the_colour_told():
    """The colours of the table are those one is to see, dark ones as well: a kind that made its cloth darker would part the trousers of a suit from what is told of them."""
    told = (28, 40, 78)
    for kind, sexes in toon_legs.LEGS.items():
        for sex, how in sexes.items():
            comes = toon_clothes.inks({"colours": {"cloth": told}})["cloth"]
            assert np.allclose(comes, told) and "tone" not in how, (kind, sex, comes)


def denim(told, **other):
    """The left leg of a woman's jeans in the colours `told`: what tells the paint at a `share` of the way from the side to the inner seam and `up` the leg (1 is the fork), and that of its
    turned-up end. The paint alone: the shade of what lies round about comes over it later (toon_clothes)."""
    how = {**toon_legs.LEGS["jeans"]["female"], **other}
    cloth, cut = toon_legs.KINDS["jeans"].cut(whole("female"), how, None)
    ink = np.array(told["cloth"], np.float32) / 255
    sheet = toon_tailor.Sheet(cloth, ink, {name: ink for name in set(cloth.plain.values()) - {None}}, size=512)
    sheet.places, sheet.there = toon_tailor.spread(sheet, cloth.at)
    sheet.stood = sheet.places
    toon_legs.CLOTHS["denim"].paint(sheet, cloth, cut, how, told)
    part, uv = sheet.part("left"), cloth.pieces["left"].uv
    fork, edge = uv[cut.low, 0, 1], min(uv[cut.low // 2, 0, 0], uv[cut.low // 2, -1, 0])
    at = lambda share, up: np.median(sheet.colour[part.box][(np.abs(part.u - share * edge) < 0.012) & (np.abs(part.v - up * fork) < 0.015)], axis=0)
    return at, np.median(sheet.colour[sheet.part("left cuff").box].reshape(-1, 3), axis=0)


def test_denim_is_washed_out_down_the_front():
    """Palest at the knee in the middle of the front, less so at the sides, at the hem and behind, in the hue of the cloth; and its turned-up end is the cloth again, a little lighter."""
    told = dict(cloth=(64, 98, 146), worn=(122, 150, 184), thread=(190, 156, 108))
    base, (at, cuff) = np.array(told["cloth"]) / 255, denim(told)
    knee, side, hem, behind = (at(*where) / base for where in ((0.5, 0.5), (0.06, 0.5), (0.5, 0.06), (-0.5, 0.5)))
    assert 1.15 < knee.mean() < toon_legs.LEGS["jeans"]["female"]["wash"] + 0.05, knee
    assert max(side.mean(), hem.mean(), behind.mean()) < knee.mean() - 0.15, (knee, side, hem, behind)
    assert np.ptp(knee) < 0.05, ("the hue of the cloth", knee)
    cuff = cuff / base
    assert 1.05 < cuff.mean() / hem.mean() < 1.45 and np.ptp(cuff) < 0.05, ("a little lighter than the cloth over it, and of its hue", cuff, hem)


def test_denim_without_a_wash_wears_in_the_tone_told():
    """The cast of before has patches of the tone told where denim wears, high on the thigh and down over the knee: long legs as well as short ones."""
    told = dict(cloth=(40, 40, 200), worn=(200, 40, 40), thread=(40, 40, 200))
    at, _ = denim(told, wash=None)
    worn = lambda share, up: (at(share, up)[0] - 40 / 255) / (160 / 255)
    # Low on a leg nothing wears.
    assert worn(0.5, 0.95) > 0.18 and worn(0.5, 0.55) > 0.22 and worn(0.5, 0.06) < 0.15, [worn(0.5, up) for up in (0.95, 0.55, 0.06)]


def test_the_hips_go_in_under_a_top_that_ends_on_them():
    """On who is heavy a full hip stands out under a hem that hangs straight: the skin under the shorts gives way there too. Who keeps an old garment keeps the hips of it."""
    look, cloth, cut, how = shorts("male", hem=0.0)
    inside, height = toon_legs.skin_inside(look, cut), look.skin.points[:, 2]
    above = (height > look.joints["LeftUpLeg"][2] + 0.004) & (height < cut.waist) & (np.abs(look.skin.points[:, 0]) < 0.12)
    assert cut.under and above.sum() > 20 and inside[above].mean() > 0.9, inside[above].mean()
    assert not inside[height > cut.waist + 0.03].any(), "nothing over the waist"
    assert not short("shorts")[2].under


def test_a_pattern_goes_on_over_the_seam_in_front():
    """The two halves of shorts are sewn together there: what goes across the cloth has to meet. Drawn on a strip about the seam both halves must be the same."""
    px, wide = 0.0010, 0.44
    _, uv = flat(wide)
    u, v = np.meshgrid(np.arange(-0.04, 0.04, px), np.arange(0.10, 0.40, px))
    inks = {word: (40 + 23 * number, 240 - 31 * number, 90 + 60 * (number % 3)) for number, word in enumerate(sorted({word for about in toon_patterns.PATTERNS.values() for word in about.colours}))}
    m, sheet, drawn = SimpleNamespace(low=8), SimpleNamespace(scale=1 / px), {}

    def catch(sheet_, cloth, m_, how, colours, kind, printed, band_of):
        for number, seam in ((0, -wide / 2), (1, wide / 2)):
            drawn[number] = printed(SimpleNamespace(u=u + seam, v=v, px=px), np.zeros(u.shape + (3,), np.float32), colours, uv, number)

    keep, lift = toon_legs.paint_legs, toon_legs.lifted
    toon_legs.paint_legs, toon_legs.lifted = catch, lambda sheet_, part_: 0.0
    try:
        for word, about in toon_patterns.PATTERNS.items():
            toon_legs.paint_shorts(sheet, None, m, dict(folded=0.012), dict(cloth=(200, 200, 200), **{name: inks[name] for name in about.colours}), word)
            assert np.ptp(drawn[0].reshape(-1, 3), axis=0).max() > 0.2, (word, "something is printed on it")
            assert np.abs(drawn[0] - drawn[1]).max() < 1e-3, (word, np.abs(drawn[0] - drawn[1]).max())
    finally:
        toon_legs.paint_legs, toon_legs.lifted = keep, lift


def flat(wide=0.44, high=0.46, px=0.0011):
    """A piece of cloth on the map, half of a pair of shorts, and the seams at its two sides."""
    count = int(wide / px)
    u, v = np.meshgrid((np.arange(count) - (count - 1) / 2) * px, np.arange(0, high, px))
    rows, columns = np.linspace(0, high, 20), np.linspace(-wide / 2, wide / 2, 31)
    return SimpleNamespace(u=u, v=v, px=px), np.stack(np.meshgrid(columns, rows), axis=-1)


def test_waves_go_round_level_and_run_out_before_the_seams_in_the_middle():
    part, uv = flat()
    colours = dict(wave=(255, 255, 255))
    drawn = toon_legs.waves(part, np.zeros(part.u.shape + (3,), np.float32), colours, uv, 0)[..., 0]
    assert np.abs(drawn - drawn[:, ::-1]).max() < 0.6, "the same on both sides of the seam at the side"
    assert drawn[:, np.abs(part.u[0]) > 0.215].max() < 0.05 and drawn[part.v[:, 0] > 0.455].max() < 0.05, "none at the seams in the middle, none under the band"
    lines = drawn[:, np.abs(part.u[0]) < 0.12] > 0.5
    painted = np.flatnonzero(lines.any(axis=1)) * part.px
    assert np.count_nonzero(np.diff(painted) > 0.020) == 6 and 0.04 < lines.mean() < 0.15, "level: between two lines there is a strip with nothing on it"
    assert painted.max() < part.v.max() - 0.022, "and none of which only the crests would come out from under the band"


def test_leaves_lie_all_over_the_cloth():
    part, uv = flat()
    colours = dict(leaf=(255, 0, 0), frond=(0, 255, 0))
    drawn = [toon_legs.leaves(part, np.zeros(part.u.shape + (3,), np.float32), colours, uv, number) for number in (0, 1)]
    for side in drawn:
        leaf, frond = side[..., 0] > 0.3, side[..., 1] > 0.5
        for row in range(0, leaf.shape[0] - 128, 96):
            for column in range(0, leaf.shape[1] - 128, 96):
                box = slice(row, row + 128), slice(column, column + 128)
                assert 0.04 < leaf[box].mean() < 0.50 and 0.05 < frond[box].mean() < 0.55 and (leaf | frond)[box].mean() < 0.80, (row, column, leaf[box].mean(), frond[box].mean())
    assert np.abs(drawn[0] - drawn[1]).mean() > 0.05, "not the same on both sides"


def test_every_cloth_of_short_ones_can_be_painted():
    colours = dict(cloth=(60, 120, 200), horn=(30, 60, 100), leaf=(20, 60, 100), frond=(120, 180, 240), wave=(240, 240, 240), cord=(250, 250, 250))
    for kind, pattern in (("bermudas", "chino"), ("bermudas", "leaves"), ("trunks", "plain"), ("trunks", "waves")):
        look = person("female") if kind == "bermudas" else bather()
        look.sex, look.name = "male", "somebody"
        about = toon_legs.KINDS[kind]
        entry = dict(kind=kind, pattern=pattern, colours={word: colours[word] for word in (*about.colours, *about.patterns[pattern].colours)})
        toon_clothes.OUTFITS["somebody"] = dict(bottom=entry)
        try:
            made = toon_clothes.cut_and_painted(look, 384)["bottom"]
        finally:
            del toon_clothes.OUTFITS["somebody"]
        x, y = made.sheet.plain["cloth"]
        base = np.array(colours["cloth"]) / 255
        assert np.isfinite(made.sheet.colour).all() and (made.sheet.colour[y:y + 12, x:x + 12] < 0.6 * base).all(), (kind, pattern, "it is dark in a wide leg")
        if kind == "trunks":
            band = made.sheet.part("band")
            assert np.ptp(made.sheet.bump[band.box]) > 0.0007, "gathered"
            rows, columns = made.sheet.bump[band.box].shape
            line = made.sheet.bump[band.box][rows // 3, 10:-10]
            turns = np.count_nonzero(np.diff(np.sign(np.diff(line))) < 0)
            assert np.ptp(part_u(made)) / 0.016 < turns < np.ptp(part_u(made)) / 0.005, ("by folds as wide as a finger is thick", turns)


def part_u(made):
    return made.cloth.pieces["band"].uv[0, :, 0]


if __name__ == "__main__":
    import time
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            start = time.time()
            test()
            print(f"ok {name} ({time.time() - start:.1f} s)", flush=True)
    print("toon_legs: all passed")
