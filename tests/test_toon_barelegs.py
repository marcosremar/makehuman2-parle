"""Bare legs and feet by measure (`tools/toon_barelegs.py`), on a made-up leg: run with `python tests/test_toon_barelegs.py` (numpy only).

What must hold for anybody: a leg comes out as wide and as deep as it was measured, with a knee that has a cap, a foot has its length, its width and its height and points where it should,
its joints and the shoe about it go along, both sides are alike, no face turns over, and over the thigh nothing moves."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_barelegs as legs  # noqa: E402
from toon_dressed import surface  # noqa: E402

UNIT = 0.0017
# The joints of a left leg in metres; it stands in a shoe with a sole of 2 cm, its foot turned a little outwards, and is a plain thin one: a tube with a long foot at its end.
HIP, KNEE, ANKLE, TOE = np.array([0.10, 0.0, 0.92]), np.array([0.09, -0.02, 0.50]), np.array([0.09, 0.0, 0.085]), np.array([0.105, -0.13, 0.03])
JOINTS = {"UpLeg": HIP, "Leg": KNEE, "Foot": ANKLE, "ToeBase": TOE}
FRONTS = (4.0, 8.0, 12.0)
TOES = [((0.082, -0.12, 0.034), (0.088, -0.185, 0.032), 0.0115), ((0.104, -0.12, 0.033), (0.115, -0.182, 0.029), 0.0044), ((0.120, -0.115, 0.032), (0.134, -0.175, 0.028), 0.0042),
        ((0.134, -0.11, 0.031), (0.152, -0.163, 0.027), 0.0040), ((0.147, -0.10, 0.030), (0.168, -0.146, 0.026), 0.0038)]
RODS = [(HIP + (0, 0, 0.12), KNEE, 0.062), (KNEE, ANKLE, 0.040), ((0.09, 0.045, 0.048), (0.09, -0.02, 0.060), 0.027), ((0.09, 0.0, 0.055), (0.100, -0.105, 0.038), 0.019), ((0.09, 0.02, 0.046), (0.135, -0.095, 0.036), 0.016)] + TOES


def rods(points, some=RODS, soft=0.004):
    """How far each point is from the skin of the made-up leg: negative inside."""
    total = np.zeros(len(points))
    for one, two, wide in some:
        one, two = np.array(one, float), np.array(two, float)
        t = np.clip((points - one) @ (two - one) / ((two - one) @ (two - one)), 0, 1)
        total += np.exp(-(np.linalg.norm(points - one - t[:, None] * (two - one), axis=1) - wide) / soft)
    return -soft * np.log(np.maximum(total, 1e-300))


def wanted():
    """What somebody was measured to have: a calf a third thicker than the shin, a knee, a shorter and broader foot than that of the made-up leg."""
    level = legs.LEG_LEVELS
    half = np.interp(level, (0.3, 0.8, 1.0, 1.1, 1.25, 1.5, 1.8, 1.9), (45, 33, 26, 27, 33, 25, 14, 13))
    rows = np.stack([-half, 1.02 * half, 1.1 * half - 4 * np.clip(level - 1, 0, 0.4) * 10, -1.05 * half], axis=1)
    high, long = legs.FOOT_HEIGHTS, (-13.0, 112.0)
    up = np.stack([-np.interp(high, (4, 30, 60, 100), (17, 14, 13, 16)), np.interp(high, (4, 30, 60, 100), (22, 18, 13, 16)), np.interp(high, (4, 15, 30, 45, 60, 100), (106, 92, 52, 26, 15, 14)),
                   -np.interp(high, (4, 20, 60, 100), (11, 13, 9, 14))], axis=1)
    share = legs.FOOT_SHARES
    prints = np.stack([-np.interp(share, (0, 0.2, 0.7, 1), (13, 15, 25, 12)), np.interp(share, (0, 0.2, 0.7, 1), (13, 15, 21, 8))], axis=1)
    return {"leg": rows, "turn": 2.0, "ankle": 32.0, "ends": long, "up": up, "print": prints, "top": np.interp(long[0] + share * np.ptp(long), (14, 15, 26, 52, 92, 106, 112), (100, 60, 45, 30, 15, 6, 3))}


def edges_of(faces):
    return np.unique(np.sort(np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]]), axis=1), axis=0)


def pair():
    """Both legs: points, faces, how much each goes with each leg, the joints."""
    points, faces = surface(rods, (0.0, -0.23, 0.0), (0.21, 0.12, 0.98), 0.0085)
    flip = np.array([-1.0, 1, 1])
    both, count = np.concatenate([points, points * flip]), len(points)
    left = np.arange(2 * count) < count
    return both, np.concatenate([faces, faces[:, ::-1] + count]), {"LeftUpLeg": left.astype(float), "RightUpLeg": 1.0 - left}, {
        side + name: place * ((1, 1, 1) if side == "Left" else flip) for side in ("Left", "Right") for name, place in JOINTS.items()}


POINTS, FACES, FOLLOWS, PLACES = pair()
EDGES, COUNT, WANTED = edges_of(FACES), len(POINTS) // 2, wanted()


def drawn(rows=WANTED, points=POINTS, floor=0.0):
    return legs.Legs(points, FACES, EDGES, FOLLOWS, PLACES, floor, UNIT, rows, {"Left": FRONTS, "Right": FRONTS})


DRAWN = drawn()
LEFT = FACES[(FACES < COUNT).all(axis=1)]


def line_of(made):
    """The line of the left leg that was drawn: its ankle is where the measures have it."""
    return legs.Line(HIP, KNEE, (*ANKLE[:2], (legs.STANDS + WANTED["ankle"]) * UNIT), 1.0, UNIT, FRONTS)


def foot_of(points, front=FRONTS[2]):
    """The left foot that was drawn, measured the way it should point."""
    turn, floor = np.radians(front + WANTED["turn"]), points[:COUNT][:, 2].min()
    return legs.foot_rows(points[:COUNT], points[LEFT], np.array([*ANKLE[:2], floor + WANTED["ankle"] * UNIT]), np.array([np.sin(turn), -np.cos(turn)]), 1.0, floor, UNIT)


def test_a_curve_goes_through_its_rows():
    levels = np.array([0.0, 0.5, 0.6, 1.5])
    rows = np.array([[1.0, 5], [2, 5], [0, 5], [4, 5]])
    at, fine = legs.curve(levels, rows), np.linspace(0, 1.5, 3001)
    assert np.allclose(at(levels), rows), at(levels)
    bend = np.abs(np.diff(at(fine)[:, 0], 2)).max()
    assert bend < 1e-3, ("no corner in it", bend)
    assert np.allclose(at(fine)[:, 1], 5)


def test_a_line_knows_its_places_again():
    """From the line of the joints and back, on both sides alike: what lies inside of one leg lies inside of the other."""
    some = np.random.default_rng(4).uniform((0.0, -0.1, 0.1), (0.2, 0.1, 0.9), (200, 3))
    flip, lines = np.array([-1.0, 1, 1]), [legs.Line(*(place * way for place in (HIP, KNEE, ANKLE)), sign, UNIT, FRONTS) for sign, way in ((1.0, np.ones(3)), (-1.0, np.array([-1.0, 1, 1])))]
    level = lines[0].level(some[:, 2])
    seen = lines[0].seen(some, level)
    assert np.allclose(lines[0].back(seen, level), some[:, :2]) and np.allclose(lines[0].height(level), some[:, 2])
    assert np.allclose(lines[1].seen(some * flip, level), seen), "the other side is its image in a mirror"
    out = lines[0].seen(np.array([[0.2, KNEE[1], KNEE[2]]]), np.ones(1))[0]
    assert out[0] > 50, ("to the outside is more", out)


def test_a_leg_is_as_wide_and_as_deep_as_measured():
    """At every level between the thigh and the foot, though the net has flat faces, and it was a tube before."""
    levels = np.arange(0.70, 1.66, 0.05)
    line, had = line_of(DRAWN), legs.leg_rows(POINTS[LEFT], legs.Line(HIP, KNEE, ANKLE, 1.0, UNIT, FRONTS), levels)
    got, want = legs.leg_rows(DRAWN.points[LEFT], line, levels), legs.fronted(WANTED["leg"])(levels)
    assert np.abs(had - want).max() > 6, "it was another leg"
    off = np.abs(got - want)
    assert off.max() < 1.1, f"{off.max():.1f} thousandths off at {levels[off.max(axis=1).argmax()]:.2f}"
    short = (np.abs(want) - np.abs(got)).mean()
    assert short < 0.25, f"a net cuts {short:.2f} thousandths off an outline"


def test_a_knee_has_a_cap():
    """In front a plate stands out, with a hollow on both sides and an edge under it, and the measured front stands upright there."""
    form, bare = legs.form_of(), legs.form_of({}, cap=False)
    size = lambda at, level, angle: np.linalg.norm(at(np.array([level]), np.array([float(angle)]))[0])
    middle = legs.CAP["middle"][0]
    assert abs(size(bare, middle, 0) - 1) < 0.01 and abs(size(bare, middle, 70) - 1) < 0.01, "without anything drawn it is an ellipse"
    for side in (-1, 1):
        assert size(form, middle, 0) - size(form, middle, 72 * side) > 0.035, (side, "beside the cap it is hollow")
    front = legs.fronted(WANTED["leg"])(np.array([middle - 0.045, middle, middle + 0.045, middle + 0.13]))[:, 2]
    plain = legs.curve(legs.LEG_LEVELS, WANTED["leg"])(np.array([middle + 0.0505, middle + 0.0505 + 0.08]))[:, 2]
    assert np.ptp(front[:3]) < 2.0 and front[2] - front[3] > plain[0] - plain[1] + 0.5, ("upright on the cap, and under it it draws in", front, plain)
    # The places of the net lie on its rim, where a form as small as that shows.
    rim = np.linspace(0.8, 1.25, 10)
    level = middle + rim * legs.CAP["half"][0]
    goes = legs.from_the_cap(*legs.netted(level, np.zeros(len(level))))
    assert np.abs(goes - 1).mean() < 0.6 * np.abs(rim - 1).mean() and (np.diff(goes) > 0).all(), goes
    far = np.array([[0.7, 20.0], [1.7, -100.0]])
    assert np.allclose(np.stack(legs.netted(*far.T), axis=1), far), "and farther off they stay"


def test_a_foot_is_as_long_as_wide_and_as_high_as_measured():
    got = foot_of(DRAWN.points)
    had = legs.foot_rows(POINTS[:COUNT], POINTS[LEFT], ANKLE, np.array([np.sin(0.12), -np.cos(0.12)]), 1.0, POINTS[:, 2].min(), UNIT)
    assert abs(np.ptp(had["ends"]) - np.ptp(WANTED["ends"])) > 5 and had["ends"][0] < WANTED["ends"][0] - 5, ("it was another foot", had["ends"])
    assert np.abs(np.subtract(got["ends"], WANTED["ends"])).max() < 3.0, (got["ends"], WANTED["ends"])
    ball = (legs.FOOT_SHARES > 0.15) & (legs.FOOT_SHARES < legs.BALL + 0.01)
    wide = np.ptp(got["print"], axis=1)[ball] / np.ptp(WANTED["print"], axis=1)[ball]
    assert np.abs(wide - 1).max() < 0.10, ("as wide as told from the heel to the ball", wide)
    behind = got["up"][2:7, 3] - WANTED["up"][2:7, 3]
    assert np.abs(behind).max() < 3.0, ("the heel does not stand out behind the leg", behind)
    over = (legs.FOOT_SHARES > 0.45) & (legs.FOOT_SHARES < 0.75)
    assert np.abs(got["top"][over] - WANTED["top"][over]).max() < 4.0, (got["top"][over], WANTED["top"][over])


def test_a_foot_stands_on_its_sole_and_points_where_it_should():
    for side, sign in legs.SIDES:
        some = DRAWN.points[:COUNT] if sign > 0 else DRAWN.points[COUNT:]
        low = some[:, 2].min() / UNIT
        assert abs(low - legs.STANDS) < 0.4, (side, low)
        way = legs.heading(some, np.array([*ANKLE[:2] * (sign, 1), WANTED["ankle"] * UNIT]), some[:, 2].min())
        turn = np.degrees(np.arctan2(way[0] * sign, -way[1]))
        assert abs(turn - (FRONTS[2] + WANTED["turn"])) < 5, (side, turn)
    low = drawn({**WANTED, "stands": 8.0}).points[:, 2].min() / UNIT
    assert abs(low - 8) < 0.4, ("on a thicker sole where that was measured", low)


def test_the_joints_of_a_foot_go_with_it():
    """The ankle and the toes keep their share of the length of the foot, so a clip that rolls it over the ball rolls it as before."""
    foot = DRAWN.feet[0]
    for name in ("Foot", "ToeBase"):
        had, now = (foot.was if which else foot.now for which in (1, 0))
        before = foot.share((JOINTS[name][:2] - foot.ankle[:2]) @ had[1] / UNIT, foot.had)
        after = foot.share((DRAWN.joints["Left" + name][:2] - foot.ankle[:2]) @ now[1] / UNIT, foot.gets)
        assert abs(before - after) < 1e-6, (name, before, after)
        assert abs((DRAWN.joints["Left" + name][2] - foot.stands) - (JOINTS[name][2] - foot.sole)) < 1e-9, (name, "as high over the sole")
        assert np.allclose(DRAWN.joints["Right" + name], DRAWN.joints["Left" + name] * (-1, 1, 1), atol=2e-4), name
    for name in ("LeftUpLeg", "LeftLeg"):
        assert np.array_equal(DRAWN.joints[name], PLACES[name]), name


def test_both_sides_are_alike_and_no_face_turns_over():
    flip = np.array([-1.0, 1, 1])
    off = np.abs(DRAWN.points[:COUNT] - DRAWN.points[COUNT:] * flip).max()
    assert off < 2e-4, f"{1000 * off:.2f} mm between the two sides"
    normal = lambda points: np.cross(points[LEFT[:, 1]] - points[LEFT[:, 0]], points[LEFT[:, 2]] - points[LEFT[:, 0]])
    had, now = normal(POINTS), normal(DRAWN.points)
    big = np.linalg.norm(had, axis=1) > np.median(np.linalg.norm(had, axis=1)) * 0.3
    # The toes are thin and lie close: what is looked at is all behind them.
    behind = (DRAWN.points[LEFT].mean(axis=1) - ANKLE)[:, :2] @ DRAWN.feet[0].now[1] / UNIT < WANTED["ends"][0] + 0.70 * np.ptp(WANTED["ends"])
    turned = ((had * now).sum(axis=1) < 0) & big & behind
    assert turned.mean() < 0.002, f"{turned.sum()} faces turned over"


def test_over_the_thigh_nothing_moves():
    level = legs.Line(HIP, KNEE, ANKLE, 1.0, UNIT).level(POINTS[:, 2])
    still = level < legs.TAKES_OVER[0] - 0.01
    assert still.sum() > 100 and np.abs(DRAWN.points[still] - POINTS[still]).max() < 1e-9
    # From there down it goes over into the drawn leg without a step: neighbours stay neighbours.
    way = DRAWN.points - POINTS
    step = np.linalg.norm(way[EDGES[:, 0]] - way[EDGES[:, 1]], axis=1) / np.maximum(np.linalg.norm(POINTS[EDGES[:, 0]] - POINTS[EDGES[:, 1]], axis=1), 0.004)
    some = (level[EDGES] > 0.3).all(axis=1) & (level[EDGES] < 0.66).all(axis=1)
    assert step[some].max() < 0.45, step[some].max()


def test_the_hollow_of_an_ankle_is_filled():
    """Beside the heel's string the skin runs straight over a dent; a bone that stands out stays."""
    foot = DRAWN.feet[0]
    seen, beside = foot.seen(POINTS[:COUNT]), edges_of(LEFT)
    out, mean = legs.outwards(seen, foot.triangles), legs.neighbours(beside, COUNT)
    spots = {side: np.argmin(np.linalg.norm(seen - (side * 22, -8, 38), axis=1)) for side in (1, -1)}
    far = {side: np.linalg.norm(seen - seen[spot], axis=1) for side, spot in spots.items()}
    marked = foot.back(seen + (-8.0 * np.exp(-(far[1] / 9) ** 2) + 4.0 * np.exp(-(far[-1] / 11) ** 2))[:, None] * out)
    hollow, bump, real = [], [], legs.ANKLE_ROUNDS
    for rounds in (0, real):
        legs.ANKLE_ROUNDS = rounds
        plain, made = (foot.seen(foot.tidy(some, beside)) for some in (POINTS[:COUNT], marked))
        hollow.append(((mean(made) - made) * legs.outwards(made, foot.triangles)).sum(axis=1)[far[1] < 12].max())
        bump.append((made - plain)[spots[-1]] @ out[spots[-1]])
    legs.ANKLE_ROUNDS = real
    assert hollow[1] < 0.25 * hollow[0] and bump[1] > 0.9 * bump[0], ("how hollow the dent and how high the bump is, without and with it", hollow, bump)


def test_a_shoe_goes_along():
    """What is about a foot goes with it, its sole stays on the floor and gets as thick as there is room, and over the ankle nothing is done to it."""
    points, _ = surface(lambda at: rods(at, soft=0.006) - 0.006, (0.0, -0.24, 0.0), (0.22, 0.12, 0.30), 0.012)
    points = points[points[:, 2] < 0.29]
    points[:, 2] = np.where(points[:, 2] < DRAWN.feet[0].sole + 0.003, 0.0, points[:, 2])
    out = DRAWN.goes(points, points + (0, 0.5, 0))
    high = points[:, 2] > (DRAWN.feet[0].bent_had + 61) * UNIT + DRAWN.feet[0].sole
    assert high.sum() > 10 and np.array_equal(out[high], points[high] + (0, 0.5, 0)), "up there it stays where it was told to be"
    sole = points[:, 2] < 1e-6
    assert sole.sum() > 50 and np.abs(out[sole, 2]).max() < 1e-6, ("the sole lies on the floor", np.abs(out[sole, 2]).max())
    halfway = DRAWN.goes(np.array([[0.09, -0.05, DRAWN.feet[0].sole / 2]]), np.zeros((1, 3)))[0, 2]
    assert abs(halfway / UNIT - legs.STANDS / 2) < 0.4, ("as thick as there is room under the foot", halfway / UNIT)
    # It is still round the foot: as far ahead of the toes and behind the heel as it was.
    foot = DRAWN.feet[0]
    ahead = lambda some, ways: (some[:, :2] - foot.ankle[:2]) @ ways[1] / UNIT
    low = points[:, 2] < 0.05
    room = ahead(points[low], foot.was).max() - foot.had["ends"][1], ahead(out[low], foot.now).max() - foot.gets["ends"][1]
    assert abs(room[0] - room[1]) < 2.5 and room[1] > 0.5, room


def test_who_was_not_measured_has_none():
    assert legs.measures_of("nobody of that name") is None
    turn = lambda degrees: np.array([[np.cos(np.radians(degrees)), -np.sin(np.radians(degrees)), 0], [np.sin(np.radians(degrees)), np.cos(np.radians(degrees)), 0], [0, 0, 1]])
    fronts = legs.fronts_of({side + part: turn(sign * degrees) for side, sign in legs.SIDES for part, degrees in (("UpLeg", 5), ("Leg", 10), ("Foot", 20))})
    assert np.allclose(fronts["Left"], (5, 10, 20)) and np.allclose(fronts["Right"], (5, 10, 20)), fronts


if __name__ == "__main__":
    import time
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            start = time.time()
            test()
            print(f"ok {name} ({time.time() - start:.1f} s)", flush=True)
    print("toon_barelegs: all passed")
