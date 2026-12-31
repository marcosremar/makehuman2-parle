"""Feet that stand stay where they are, on the floor and with the legs beside each other: `python tests/test_toon_steps.py`. The movements are made here, with the faults recorded ones have on another body."""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as moves  # noqa: E402
import toon_clear as C  # noqa: E402
import toon_limits  # noqa: E402
import toon_moves as M  # noqa: E402
import toon_smooth  # noqa: E402
import toon_steps as S  # noqa: E402
from toon_dressed import run_all  # noqa: E402

RATE, SPEED, STRIDE = 30, 1.2, 1.0  # the walk below: metres a second, seconds for two steps


def person(thigh=.06):
    """The stand-in of the other tests with legs, so thick, and shoes: heel to toe 25 cm."""
    b, points, normals, strong = moves.BODY, [], [], []; a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    for s in S.SIDES:
        for up, low, wide in (("UpLeg", "Leg", thigh), ("Leg", "Foot", .8 * thigh)):
            for k in np.linspace(0, 1, 40):
                p = b.at(s + up) * (1 - k) + b.at(s + low) * k; out = np.stack([np.sin(a), 0 * a, np.cos(a)], 1); points.append(p + wide * out); normals.append(out); strong += [s + up] * len(a)
        x = b.at(s + "Foot")[0]
        for z in np.linspace(-.07, .18, 26):
            for y in (0.0, .03):
                points.append([[x + w, y, z] for w in (-.04, -.02, 0, .02, .04)]); normals.append([[0, -1 if y == 0 else 1, 0]] * 5); strong += [s + ("ToeBase" if z > .10 else "Foot")] * 5
    p = np.concatenate(points); names = list(b.names); old = b.strong != "LeftFoot"; old &= b.strong != "RightFoot"
    body = M.Body(names, b.parent, b.local, b.turn, np.concatenate([b.points[old], p]), np.concatenate([b.strong[old], np.array(strong, object)]), np.concatenate([b.part[old], np.array(["skin"] * len(p), object)]))
    moves.skinned(body, slice(old.sum(), None), np.concatenate(normals)); worn = C.Worn.__new__(C.Worn)  # (what the feet ask of it; it has no cloth and no triangles)
    worn.body, worn.points, worn.order, worn.weights, worn.strong = body, body.points, body.shared, body.shares.astype(float), body.strong; return worn


def made(worn, hips, ankles, pitch, seconds, yaw=None):
    """A clip from where the hips and the ankles are at some times, and how far (degrees) the heels are up."""
    body, t = worn.body, np.arange(int(round(seconds * RATE)) + 1) / RATE; hip = np.array([hips(x) for x in t]); own = np.repeat(body.turn[None], len(t), 0); turned = np.zeros(len(t)) if yaw is None else np.array([yaw(x) for x in t])
    base = Rotation.from_rotvec(np.radians(turned)[:, None] * [0, 1, 0]).as_matrix(); own[:, 0] = base
    for s in S.SIDES:
        leg = S.Leg(worn, s); foot = np.array([ankles[s](x) for x in t]); joint = hip + base @ (leg.places[0] - body.place[0]); thigh, shank = S.bent(leg, joint, foot, base @ np.array([0, 0, 1.0])); sole = base @ Rotation.from_rotvec(np.radians([pitch[s](x) for x in t])[:, None] * [1, 0, 0]).as_matrix(); T = lambda m: np.swapaxes(m, 1, 2)
        a, b, c, _ = leg.bones; own[:, a], own[:, b], own[:, c] = T(base) @ thigh, T(thigh) @ shank, T(shank) @ sole
    return {"times": t.tolist(), "turns": {n: Rotation.from_matrix(own[:, i]).as_quat().tolist() for i, n in enumerate(body.names)}, "hips": hip.tolist()}


def walking(worn, hovers=.03, sways=.03, across=.10, off=0.0):
    """Two steps on the spot, as recorded ones come: the soles `hovers` over the floor, the swing of the hips taken away (the feet swing instead), the end `off` from the beginning."""
    def ankle(shift, side):
        def at(t):
            u = (t / STRIDE + shift) % 1; half = SPEED * STRIDE * .3; y = .08 + hovers
            if u < .6:
                z = half - SPEED * u * STRIDE
            else:
                k = (u - .6) / .4; e = k * k * (3 - 2 * k); z = -half + 2 * half * e; y += .10 * np.sin(np.pi * k) ** 2
            return np.array([side * across - sways * np.sin(2 * np.pi * t / STRIDE), y, z + off * t / STRIDE])
        return at

    def heel(shift):
        def at(t):
            u = (t / STRIDE + shift) % 1; return 25 * np.sin(np.pi * np.clip((u - .45) / .4, 0, 1)) ** 2 - 15 * np.sin(np.pi * np.clip(((u + .1) % 1) / .25, 0, 1)) ** 2
        return at
    return made(worn, lambda t: np.array([0, .90 + .01 * np.cos(4 * np.pi * t / STRIDE), 0]), {"Left": ankle(0, 1), "Right": ankle(.5, -1)}, {"Left": heel(0), "Right": heel(.5)}, STRIDE)


def running(worn, speed=2.6, hovers=.02, seconds=.7, stands=.30):
    """Two steps on the spot of somebody who runs: each foot is down for less than a third of the time, comes down fast on a heel that is hardly lower than the toes, and leaves over them."""
    half = speed * seconds * stands / 2

    def ankle(shift, side):
        def at(t):
            u = (t / seconds + shift) % 1; k = np.clip((u - stands) / (1 - stands), 0, 1); e = k * k * (3 - 2 * k); return np.array([side * .05, .08 + hovers + .16 * np.sin(np.pi * k) ** 2, half - speed * u * seconds if u < stands else -half + 2 * half * e])
        return at

    def heel(shift):
        def at(t):
            u = (t / seconds + shift) % 1; return 36 * np.sin(np.pi * np.clip((u - .2) / .5, 0, 1)) ** 2 - 10 * np.sin(np.pi * np.clip(((u + .08) % 1) / .16, 0, 1)) ** 2
        return at
    return made(worn, lambda t: np.array([0, .87 - .03 * np.cos(4 * np.pi * (t / seconds - stands / 2)), 0]), {"Left": ankle(0, 1), "Right": ankle(.5, -1)}, {"Left": heel(0), "Right": heel(.5)}, seconds)


WORN = person()


def soles(worn, clip, speed=(0, 0, 0)):
    """The places of both soles in a clip, over a floor the person goes across: {side: (frames, points, 3)}."""
    body = worn.body; t, own, hips = C.laid_out(body, clip); P, W = C.walk(body, own, hips); out = {}
    for s in S.SIDES:
        leg = S.Leg(worn, s); q = leg.points(W[:, leg.bones[2]] @ leg.rest[2].T, W[:, leg.bones[3]] @ leg.rest[3].T) + P[:, leg.bones[2], None]; out[s] = q + (np.array(speed) * t[:, None])[:, None]
    return out


def test_who_walks_stands_on_the_floor_and_does_not_slide():
    clip = walking(WORN); new, told = S.repaired(WORN, clip); assert abs(told["speed"][2] - SPEED) < .06 and told["speed"][:2] == [0, 0], told
    before, after = soles(WORN, clip), soles(WORN, new, told["speed"]); assert np.median(before["Left"][..., 1].min(1)) > .02
    for q in after.values():
        assert q[..., 1].min() > -.004, "nobody goes through the floor"
        flat = np.ptp(q[..., 1], axis=1) < .010; low = flat & (q[..., 1].min(1) < .004); assert low.sum() >= 6, "each foot stands flat for a while"
        step = np.linalg.norm(np.diff(q.mean(1), axis=0)[low[1:] & low[:-1]], axis=1); assert step.max() < .006 and step.mean() < .002, "and stays where it stands"
    assert told["slid"][1] < 3 and told["slid"][1] < told["slid"][0]


def test_the_weight_goes_over_the_leg_that_stands():
    new, told = S.repaired(WORN, walking(WORN)); hips = np.array(new["hips"])[:, 0]; t = np.array(new["times"]); left, right = (hips[(t > a) & (t < a + .15)].mean() for a in (.25, .75))
    assert left > .012 and right < -.012, ("the swing somebody took away is there again", left, right)


def test_a_clip_that_goes_round_ends_as_it_began():
    clip = walking(WORN, off=.02); new, told = S.repaired(WORN, clip); assert S.gap(WORN.body, clip) > .015 and S.gap(WORN.body, new) < 1e-4 and told["round"] >= 1.5
    P = [C.walk(WORN.body, *C.laid_out(WORN.body, new)[1:])[0]][0]; first, last = P[1] - P[0], P[-1] - P[-2]; assert np.linalg.norm(first - last, axis=1)[[not n.startswith("Left") for n in WORN.body.names]].max() < .02, "and it goes on as fast as it came (the left foot comes down there)"


def test_a_foot_of_who_runs_comes_down_without_a_corner():
    """Held out of the floor with a corner in its way, the foot stopped from one picture to the next and the knee snapped straight."""
    for speed in (2.3, 2.6, 3.0):
        new, told = S.repaired(WORN, running(WORN, speed)); body = WORN.body; P, _ = C.walk(body, *C.laid_out(body, new)[1:]); assert abs(told["speed"][2] - speed) < .15, told
        for s in S.SIDES:
            jolt = np.linalg.norm(np.diff(P[:, body.of[s + "Foot"]], 2, axis=0), axis=1).max() * RATE ** 2; assert jolt < 50, (speed, s, jolt)
        assert min(q[..., 1].min() for q in soles(WORN, new).values()) > -.001, "and it does not go through the floor for that"


def shaken(clip, seed, much=2.0):
    """The clip with the noise of a recording in its legs (degrees), evened as the first smoothing does it: what the steps get to see."""
    r = np.random.default_rng(seed); new = {**clip, "turns": dict(clip["turns"])}
    for bone in (s + b for s in S.SIDES for b in ("UpLeg", "Leg", "Foot")):
        x = r.normal(size=(len(clip["times"]) - 1, 3)); x -= gaussian_filter1d(x, 2, axis=0, mode="wrap"); x *= much / x.std(); new["turns"][bone] = (Rotation.from_quat(clip["turns"][bone]) * Rotation.from_rotvec(np.radians(np.concatenate([x, x[:1]])))).as_quat().tolist()
    return toon_smooth.repaired(WORN, new)[0]


def scraping(clip, speed):
    """How quickly (metres a second) a heel or a ball goes over the floor while it seems to stand: under 3 cm high and hardly going up or down for five pictures."""
    P, W = C.walk(WORN.body, *C.laid_out(WORN.body, clip)[1:]); worst = 0.0
    for leg in (S.Leg(WORN, s) for s in S.SIDES):
        for end in ("heel", "ball"):
            x = leg.end(P, W, end); v = np.diff(x, axis=0) * RATE + speed
            for a, b in S.runs((x[1:, 1] - np.percentile(x[:, 1], 8) < .03) & (abs(v[:, 1]) < .15), True):
                worst = max(worst, np.linalg.norm(v[np.arange(a + 1, b - 1) % len(v)][:, [0, 2]].mean(0)) if b - a >= 5 else 0)
    return worst


def test_a_run_whose_soles_are_never_seen_flat_gets_its_feet_out_of_the_floor():
    """Five pictures a stance and noise: no foot lay flat and went evenly, so nobody was seen to run and the heels stayed in the floor."""
    for speed, hovers, seconds, stands in ((2.6, .0, .6, .24), (3.2, .02, .6, .30), (2.6, .02, 2 / 3, .24), (3.2, .0, 2 / 3, .30)):
        clip = shaken(running(WORN, speed, hovers, seconds, stands), 7, 2.5); new, told = S.repaired(WORN, clip); low = min(q[..., 1].min() for q in soles(WORN, clip).values()); now = min(q[..., 1].min() for q in soles(WORN, new).values()); assert low < -.012 and now > -.002 and told["stances"] == 2, (speed, seconds, low, now, told)


def test_a_leg_that_lands_almost_straight_does_not_snap():
    """Close to the end of its length the knee snapped and the thigh nodded, though the foot went evenly; the last smoothing then put the heel into the floor."""
    for speed, hovers, seconds, stands, seed in ((2.6, .02, .7, .30, 1), (2.2, .02, .8, .35, 1), (2.2, .02, .8, .35, 3), (3.0, -.01, 2 / 3, .40, 3), (1.2, .0, 1.1, .6, 3)):
        new, told = S.repaired(WORN, shaken(running(WORN, speed, hovers, seconds, stands), seed)); over = max(toon_smooth.faults(np.array(new["turns"][s + b]), True)[0].max() for s in S.SIDES for b in ("UpLeg", "Leg", "Foot")); assert over < 1.3 and min(q[..., 1].min() for q in soles(WORN, new).values()) > -.002, (speed, seed, over, told)


def test_no_foot_scrapes_along_the_floor_beside_its_stance():
    for speed, hovers, seconds, stands, seed in ((2.6, .02, .7, .30, 1), (2.6, .02, .7, .30, 3), (2.2, .02, .8, .35, 2), (1.4, .02, 1.0, .6, 2)):
        new, told = S.repaired(WORN, shaken(running(WORN, speed, hovers, seconds, stands), seed)); fast = scraping(new, np.array(told["speed"])); assert fast < .10, (speed, seed, fast, told)


def test_a_foot_rises_as_recorded_and_only_as_much_more_as_the_floor_asks():
    """A sole a hand's breadth too low just when it leaves asked for that much there, and the whole step was thrown up for it, the heel to the seat."""
    high = .08 + .10 * np.sin(np.pi * np.arange(24) / 23) ** 2; at = np.arange(4, 20); need = np.zeros(16); need[1:4] = .05, .08, .04; more = S.raised(high, need, at, 0); assert (more >= need - 1e-9).all() and more.max() < .09 and more[8:].max() < .02, more
    foot = WORN.body.of["RightFoot"]; highest = lambda clip: C.walk(WORN.body, *C.laid_out(WORN.body, clip)[1:])[0][:, foot, 1].max()
    for when in (.10, .14, .18):  # the toes point down for a moment, just after they left
        clip = running(WORN, 1.2, .0, 1.1, .6); t = np.array(clip["times"]) / 1.1; clip["turns"]["RightFoot"] = (Rotation.from_quat(clip["turns"]["RightFoot"]) * Rotation.from_rotvec(np.radians(50 * np.exp(-.5 * (((t - when) % 1) / .035) ** 2))[:, None] * (1, 0, 0))).as_quat().tolist()
        new, told = S.repaired(WORN, clip); assert highest(new) < highest(clip) + .01 and soles(WORN, new)["Right"][..., 1].min() > -.002, (when, highest(clip), highest(new), told)


def test_who_walks_does_not_kick_up_the_foot_behind():
    """The recorded shin was thrown up level with the sole upright, like that of who jogs; and an upright sole asked for its whole length over the floor besides."""
    foot, long_ = {s: WORN.body.of[s + "Foot"] for s in S.SIDES}, sum(S.Leg(WORN, "Left").long)

    def kicked(speed, seconds, stands):
        clip = running(WORN, speed, .0, seconds, stands); t = np.array(clip["times"]) / seconds
        for s, shift in (("Left", 0), ("Right", .5)):
            u = (t + shift) % 1; much = np.exp(-.5 * ((u - stands - .13) / .07) ** 2); knee = Rotation.from_quat(clip["turns"][s + "Leg"]); ankle = Rotation.from_quat(clip["turns"][s + "Foot"])
            clip["turns"][s + "Leg"] = (knee * Rotation.from_rotvec(np.radians(28 * much)[:, None] * (1, 0, 0))).as_quat().tolist(); clip["turns"][s + "Foot"] = (ankle * Rotation.from_rotvec(np.radians(14 * much)[:, None] * (1, 0, 0))).as_quat().tolist()
        return clip
    high = lambda clip: max(np.ptp(C.walk(WORN.body, *C.laid_out(WORN.body, clip)[1:])[0][:, k, 1]) for k in foot.values()) / long_
    clip = kicked(1.3, 1.05, .6); new, told = S.repaired(WORN, clip); assert high(clip) > .22 and high(new) < .185 and min(q[..., 1].min() for q in soles(WORN, new).values()) > -.002, (high(clip), high(new), told)
    clip = kicked(3.0, .7, .3); new, told = S.repaired(WORN, clip); assert high(new) > .9 * high(clip), ("who runs does", high(clip), high(new), told)


def test_a_foot_counts_for_nothing_when_thighs_touch():
    """The many points of a sandal made the few of a thigh that lies in the other fewer still."""
    worn = person(.085); both = S.Both(worn); body = worn.body; own, hips = C.laid_out(body, made(worn, lambda t: np.array([0, .90, 0]), {s: (lambda t, x=x: np.array([x, .08, 0])) for s, x in (("Left", .06), ("Right", -.06))}, {s: (lambda t: 0.0) for s in S.SIDES}, 1.0))[1:]; deep = both.deep(own, hips)
    both.of = {s: at[worn.strong[at] != s + "Foot"] for s, at in both.of.items()}; alone = both.deep(own, hips); assert alone > .003 and abs(deep - alone) < .0001, (deep, alone)


def test_a_foot_that_is_not_held_to_the_last_picture_lets_the_knee_go_on():
    """Held on its toes while the hips already went up and on, a foot stopped the knee half way and it trembled as the foot left."""
    for seed in (1, 2, 3):
        new, told = S.repaired(WORN, shaken(running(WORN, 1.4, .02, 1.0, .6), seed)); over = max(toon_smooth.faults(np.array(new["turns"][s + b]), True)[0].max() for s in S.SIDES for b in ("UpLeg", "Leg", "Foot")); assert over < .8 and "calm" not in told and scraping(new, np.array(told["speed"])) < .08, (seed, over, told)


def test_a_second_time_changes_nothing_that_is_seen():
    new, told = S.repaired(WORN, walking(WORN)); again, told_ = S.repaired(WORN, new); a, b = soles(WORN, new), soles(WORN, again); assert max(abs(a[s] - b[s]).max() for s in a) < .012 and abs(new["speed"][2] - again.get("speed", new["speed"])[2]) < .03, (told, told_)


def test_nothing_trembles_and_no_joint_flips():
    new, _ = S.repaired(WORN, walking(WORN))
    for bone in ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RightLeg", "RightToeBase"):
        r = Rotation.from_quat(new["turns"][bone]); v = np.degrees((r[:-1].inv() * r[1:]).as_rotvec()); fast = np.linalg.norm(v, axis=1); beside = np.pad(fast, 1, mode="wrap"); assert (fast - np.maximum(beside[:-2], beside[2:])).max() < 6, bone


def test_thick_legs_pass_each_other():
    worn = person(.085); clip = walking(worn, across=.07); new, told = S.repaired(worn, clip); assert told["legs"][0] > 10 and told["legs"][1] < 8 and (told["wide"] or told["knees"]), told
    slim = S.repaired(WORN, walking(WORN))[1]; assert slim["wide"] == 0, "who has room keeps the steps"


def test_bones_keep_their_length_and_knees_bend_forwards():
    new, _ = S.repaired(WORN, walking(WORN)); body = WORN.body; P, W = C.walk(body, *C.laid_out(body, new)[1:])
    for s in S.SIDES:
        hip, knee, ankle = (P[:, body.of[s + n]] for n in ("UpLeg", "Leg", "Foot")); line = (ankle - hip) / np.linalg.norm(ankle - hip, axis=1)[:, None]; off = knee - hip - ((knee - hip) * line).sum(1)[:, None] * line; assert (off[:, 2] > 0).all()
        leg = S.Leg(WORN, s); assert abs(np.linalg.norm(ankle - knee, axis=1) - leg.long[1]).max() < 1e-4


def test_who_stands_well_is_left_alone():
    still = {s: (lambda t, x=x: np.array([x, .08, -.01])) for s, x in (("Left", .11), ("Right", -.11))}; none = {s: (lambda t: 0.0) for s in S.SIDES}; sway = lambda t: np.array([.02 * np.sin(np.pi * t), .93, 0]); clip = made(WORN, sway, still, none, 2.0)
    new, told = S.repaired(WORN, clip); assert new is clip and told == {}
    high = {s: (lambda t, f=f: f(t) + [0, .02, 0]) for s, f in still.items()}; new, told = S.repaired(WORN, made(WORN, lambda t: sway(t) + [0, .02, 0], high, none, 2.0)); assert told["sole"][0] > 15 and told["sole"][1] < 1 and "speed" not in told


def test_who_has_no_foot_on_the_floor_is_left_alone():
    up = {s: (lambda t, x=x: np.array([x, .40 + .1 * np.sin(7 * t + x * 20), .3 + .2 * np.sin(5 * t)])) for s, x in (("Left", .11), ("Right", -.11))}; none = {s: (lambda t: 40.0) for s in S.SIDES}; clip = made(WORN, lambda t: np.array([.1 * t, .9, 0]), up, none, 2.0); new, told = S.repaired(WORN, clip); assert new is clip and told == {}


def test_a_half_turn_that_was_taken_away_is_given_back():
    # Somebody turns to the left over three steps; the clip has only what the feet do under hips that always look ahead.
    turn = lambda t: 180 * np.clip((t - .3) / 1.4, 0, 1); steps = {"Left": [(0, 0), (.3, 0), (.6, 60), (1.0, 60), (1.3, 180), (2, 180)], "Right": [(0, 0), (.65, 0), (.95, 120), (1.35, 120), (1.65, 180), (2, 180)]}

    def foot(s, side):
        def at(t):
            when, where = np.array(steps[s]).T; a = np.interp(t, when, where); moving = min((abs(t - (p + q) / 2) / (q - p) for p, q, u, v in zip(when, when[1:], where, where[1:]) if u != v), default=1); y = .08 + .08 * max(1 - 4 * moving * moving, 0)
            return Rotation.from_rotvec([0, np.radians(a - turn(t)), 0]).apply([side * .11, y, 0]), a - turn(t)
        return at
    feet = {s: foot(s, 1 if s == "Left" else -1) for s in S.SIDES}; clip = made(WORN, lambda t: np.array([0, .90, 0]), {s: (lambda t, f=f: f(t)[0]) for s, f in feet.items()}, {s: (lambda t: 0.0) for s in S.SIDES}, 2.0)
    for s in S.SIDES:  # the feet look where they stand
        leg, body = S.Leg(WORN, s), WORN.body; a, b, c, _ = (body.names[i] for i in leg.bones); above = Rotation.from_quat(clip["turns"][a]) * Rotation.from_quat(clip["turns"][b]); clip["turns"][c] = (above.inv() * Rotation.from_rotvec([[0, np.radians(feet[s](t)[1]), 0] for t in clip["times"]])).as_quat().tolist()
    new, told = S.repaired(WORN, clip); assert abs(told["turn"] - 180) < 1 and told["slid"][1] < 4 < told["slid"][0], told
    ends = Rotation.from_quat([new["turns"]["Hips"][0], new["turns"]["Hips"][-1]]); assert abs((ends[0].inv() * ends[1]).magnitude() - np.pi) < .02


def past(clip):
    """How far the ankles go past what a person's do, degrees."""
    return max([v for k, v in toon_limits.measured(WORN.body, clip).items() if k.endswith("Foot")], default=0.0)


def joined(clip, most):
    """The last pictures go on into the first: neither the places nor how fast they go there change with a jump."""
    P = C.walk(WORN.body, *C.laid_out(WORN.body, clip)[1:])[0]; steps = np.linalg.norm(np.diff(np.concatenate([P[-4:-1], P[:4]]), 2, axis=0), axis=2); inside = np.linalg.norm(np.diff(P, 2, axis=0), axis=2)  # (a foot comes down as hard there as anywhere)
    return np.linalg.norm(P[0] - P[-1], axis=1).max() < 1e-4 and steps.max() < max(1.3 * inside.max(), most)


def dancing(whole=360.0, seconds=4.0, beats=8):
    """Somebody who steps from foot to foot and goes round once meanwhile, in time: the feet slide a little and turn under them all the time."""
    yaw = lambda t: 150 + whole * t / seconds; beat = seconds / beats

    def ankle(side, shift):
        def at(t):
            u = (t / beat / 2 + shift) % 1; up = .07 * np.sin(np.pi * np.clip((u - .6) / .4, 0, 1)) ** 2; a = np.radians(yaw(t)); return Rotation.from_rotvec([0, a, 0]).apply([side * .12, 0, .02 * np.sin(2 * np.pi * u)]) + [0, .09 + up, 0]
        return at
    return made(WORN, lambda t: np.array([.03 * np.sin(2 * np.pi * t / beat / 2), .90, 0]), {"Left": ankle(1, 0), "Right": ankle(-1, .5)}, {s: (lambda t: 0.0) for s in S.SIDES}, seconds, yaw)


def test_no_ankle_goes_past_what_a_person_can():
    for clip in (walking(WORN), walking(WORN, off=.02), dancing()):
        new, told = S.repaired(WORN, clip); assert told and past(new) < max(past(clip), 0) + 1, (past(clip), past(new), told); assert joined(new, .006), told


def test_a_foot_far_out_to_the_side_lies_on_its_edge_sooner_than_the_ankle_breaks():
    # A deep lunge: the leg slopes by 50 degrees, and the sole of the recorded foot follows it.
    ankles = {"Left": lambda t: np.array([.55 + .01 * np.sin(np.pi * t), .16, 0]), "Right": lambda t: np.array([-.13, .19, -.12])}; clip = made(WORN, lambda t: np.array([-.08, .57 + .005 * np.cos(np.pi * t), 0]), ankles, {"Left": lambda t: 0.0, "Right": lambda t: 45.0}, 2.0)
    body = WORN.body; a, b, c = (body.of["Left" + n] for n in ("UpLeg", "Leg", "Foot")); own = C.laid_out(body, clip)[1]; tilt = Rotation.from_rotvec([0, 0, np.radians(40)]).as_matrix(); shank = own[:, 0] @ own[:, a] @ own[:, b]; clip["turns"]["LeftFoot"] = Rotation.from_matrix(np.swapaxes(shank, 1, 2) @ tilt @ shank @ own[:, c]).as_quat().tolist()
    new, told = S.repaired(WORN, clip); assert told and past(clip) < 1 and past(new) < 1, (past(clip), past(new), told); assert soles(WORN, new)["Left"][..., 1].min() > -.004


def test_who_must_turn_a_foot_turns_no_more_than_that():
    x = np.concatenate([np.linspace(0, 60, 30), np.full(10, 60.0)]); y = S.lazily(x, 14, 30); assert abs(x - y).max() <= 14 + 1e-9 and abs(np.diff(y)).sum() < 33 and np.ptp(S.lazily(8 * np.sin(np.arange(40)), 14, 0)) == 0


if __name__ == "__main__":
    run_all(globals(), "steps")
