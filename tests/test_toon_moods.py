"""Being glad, typing on a phone, going through papers, drinking and looking about on a chair: the rim is at the lips, the phone lies in the hand whose thumb types, feet stand, nothing is in the body, and what goes round ends as it began: `python tests/test_toon_moods.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_walk as D  # noqa: E402
import toon_moods as T  # noqa: E402
import toon_named  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_moves import SIDES  # noqa: E402

B = D.B
DONE = {}
SEATED = ("parleSitDrink", "parleSitLook")


def made(name):
    if name not in DONE:
        DONE[name] = T.MOODS[name](B)
    return DONE[name]


def at(name, bone):
    return made(name)["all"][0][:, B.of[bone]]


def axes(name, bone):
    return made(name)["all"][1][:, B.of[bone]]


def facing(name, bone):
    """Where a part of the trunk or the head looks: to the left (radians), and down."""
    f = np.einsum("tij,j->ti", axes(name, bone) @ B.world[B.of[bone]].T, [0, 0, 1.0]); return np.arctan2(f[:, 0], f[:, 2]), -np.arcsin(f[:, 1])


def then(name, second):
    return int(np.argmin(abs(np.asarray(made(name)["times"]) - second)))


def test_all_are_sound_and_nothing_jolts():
    for name in T.MOODS:
        c = made(name); P, W = c["all"]; assert np.isfinite(P).all() and np.isfinite(W).all(), name; assert 3 <= c["times"][-1] <= 8, name
        for n in ("Hips", "Spine2", "Head", *(s + x for s in SIDES for x in ("Arm", "ForeArm", "Hand"))):
            R = Rotation.from_matrix(axes(name, n)); step = np.degrees((R[:-1].inv() * R[1:]).magnitude()); assert abs(np.diff(step)).max() < 8, (name, n, "jolts", abs(np.diff(step)).max())


def test_what_goes_round_ends_as_it_began():
    for name in T.MOODS:
        c = made(name); assert bool(c.get("loop")) == (name != "parleHappy"), name; P, W = c["all"]; assert np.linalg.norm(P[0] - P[-1], axis=1).max() < (.002 if c.get("loop") else .03), (name, np.linalg.norm(P[0] - P[-1], axis=1).max())
        if c.get("loop"):  # and goes on as fast as it came
            jump = np.linalg.norm((P[1] - P[0]) - (P[-1] - P[-2]), axis=1).max(); assert jump < .004, (name, "a knock where it goes round", jump)


def test_feet_stand_still():
    for name in T.MOODS:
        for s in SIDES:
            ball = at(name, s + "ToeBase"); assert np.ptp(ball, axis=0).max() < (.004 if name == "parleHappy" else .001), (name, s, np.ptp(ball, axis=0)); low = D.sole(made(name), s); assert low.min() > -.003 and low.max() < .006, (name, s, low.min(), low.max())


def test_arms_and_legs_are_not_in_the_body():
    for name in T.MOODS:
        for s, d in T.deep_arms(B, made(name)).items():
            assert d.max() < .010, (name, s, "arm in the body", d.max())


def test_no_wrist_is_broken():
    for name in T.MOODS:
        for s in SIDES:
            if name in SEATED and s == "Left" or name == "parleSitLook":
                continue  # a hand that lies on a thigh is the lap's, tested with it
            bend = abs(T.bent(B, made(name), s)).max(0); assert bend[0] < 60 and bend[1] < 40, (name, s, bend)


def test_glad_goes_down_first_then_up_with_the_arms_the_soles_on_the_floor():
    c = made("parleHappy"); t = np.asarray(c["times"]); hips = at("parleHappy", "Hips")[:, 1]; low = int(np.argmin(hips)); assert hips[0] - hips[low] > .040, "no run-up"; stands = low + int(np.argmax(hips[low:] > hips[0] - .003)); assert 0 < stands - low < .6 * T.FPS, "does not spring up out of it"; again = hips[stands:] < hips[0] - .012; assert (np.diff(again.astype(int)) == 1).sum() >= 2, "no bounce for joy"
    hands = {s: at("parleHappy", s + "Hand") for s in SIDES}
    for s in SIDES:
        for n in ("Foot", "ToeBase"):  # a sole that goes up as one board looks like a fall
            R = axes("parleHappy", s + n); assert np.degrees(Rotation.from_matrix(R @ R[0].T).magnitude()).max() < 3, (s, n, "the sole leaves the floor")
        k = lambda x: hands[s][int(np.argmin(abs(t - x))), 1]; assert min(k(1.0), k(1.87)) - k(1.64) > .05, (s, "the fists stand still while the knees bounce")
        up = hands[s][:, 1] > at("parleHappy", s + "Arm")[:, 1]; assert .8 < up.sum() / T.FPS < 3, (s, "up for", up.sum() / T.FPS); assert not up[t < t[low]].any(), "the arms are up before the knees bend"
    a, b = hands["Left"] * [-1, 1, 1], hands["Right"]; assert np.linalg.norm(a - b, axis=1).max() > .02, "the two arms do the very same"


def test_glad_has_real_fists_beside_the_face_and_the_elbows_lead_down():
    c = made("parleHappy"); P = c["all"][0]; head = at("parleHappy", "Head")
    for s in SIDES:
        k = B.skins[s]; hand = at("parleHappy", s + "Hand"); up = hand[:, 1] > at("parleHappy", s + "Arm")[:, 1]; v = c["shape"][s]; high = np.flatnonzero(up)
        for i in high[:: max(1, len(high) // 5)]:
            x = k.posed(v[i]); ends = [x[k.of(f + "3")].mean(0) for f in T.grip.FINGERS]; assert max(e[0] for e in ends) < B.knuckle * 1.15, (s, i, "a claw, not a fist", [e.round(3) for e in ends]); thumb = x[k.of("Thumb3")]; gap = min(np.linalg.norm(thumb[:, None] - x[k.of(f + "2")][None], axis=2).min() for f in ("Index", "Middle")); assert gap < .006, (s, i, "the thumb stands off the fist", gap)
        R = axes("parleHappy", "Head") @ B.world[B.of["Head"]].T; aside = np.einsum("tji,tj->ti", R, hand - head)[up]; assert (aside[:, 0] * T.SIDES[s]).min() > .10, (s, "the fist is before the face", (aside[:, 0] * T.SIDES[s]).min())
        fore = T.unit(hand - at("parleHappy", s + "ForeArm")); level = (abs(fore[:, 1]) < .30) & (fore[:, 2] > .85); assert level.mean() < .08, (s, "goes about with the arms held out ahead", level.mean())
    brow = dict(c["face"])["browInnerUp"] if "browInnerUp" in c["face"] else None; assert brow is not None, "the brows do not go up"


def test_the_phone_lies_in_the_hand_and_the_thumb_is_really_on_the_glass():
    c = made("parleTexting"); assert c["met"]["off its way"] < 1, c["met"]; w, _, h = np.array(T.PHONE) / 2; end = c["times"][-1]; s = "Right"; g = c["grips"][s]; assert g.told["touch"] >= 4 and g.told["poke"] < 2, g.told
    k = B.skins[s]; tip = np.flatnonzero(k.of("Thumb3")); q = [k.posed(v) for v in c["shape"][s]]; d = np.array([g.far(x)[tip].min() for x in q]); near = np.array([(x[tip][np.argmin(g.far(x)[tip])] - g.at) @ g.turn for x in q])
    assert (abs(near[:, 0]) < w + .008).all() and (abs(near[:, 2]) < h).all(), ("the thumb leaves the screen", abs(near).max(0)); assert d.min() > -.0015, ("the thumb is in the phone", d.min()); assert (near[:, 1] > 0).all(), "the thumb is behind it"
    taps = c["tapped"][s]; assert len(taps) >= 12 and taps == sorted(taps) and taps[-1] < end - .15, taps
    for a in taps:
        i = then("parleTexting", a); assert d[max(0, i - 1):i + 3].min() < .003, (a, "does not reach the glass", d[i - 1:i + 3])
    assert (d > .003).mean() > .3, "the thumb stays down"; spots = np.array([near[then("parleTexting", a)][[0, 2]] for a in taps]); assert np.ptp(spots, axis=0).max() > .010, "it is always the same letter"


def test_the_phone_that_stands_for_the_game_is_seen_from_the_front():
    c = toon_named.texting(B); P, _ = c["all"]; track = np.array(c["props"]["phone"]["track"], float); R_ = Rotation.from_quat(track[:, 3:]).as_matrix(); assert np.linalg.norm(P[0] - P[-1], axis=1).max() < .002, "does not go round"
    down = (np.asarray(c["times"]) < 3) | (np.asarray(c["times"]) > 4.6); assert -R_[down][:, 2, 1].max() > .55, ("it lies flat: who stands before them sees its edge", R_[down][:, 2, 1].max())
    high = (P[:, B.of["RightArm"], 1] - track[:, 1])[down] / B.reach; assert .10 < high.min() and high.max() < .42, ("at the chin, or on the belly", high.min(), high.max())
    out = abs(P[:, B.of["RightForeArm"], 0]) - abs(P[:, B.of["RightArm"], 0]); assert out.max() < .14, ("the elbow is far from the ribs", out.max()); feet = P[:, B.of["LeftFoot"], 0] - P[:, B.of["RightFoot"], 0]; assert feet.max() < 2.6 * (B.at("LeftUpLeg") - B.at("RightUpLeg"))[0], "the legs are wide"
    g = c["grips"]["Right"]; k = T.grip.skin(B, "Right"); tip = k.of("Thumb3"); d = np.array([g.far(k.posed(v))[tip].min() for v in c["shape"]["Right"]]); assert d.min() > -.0015, d.min()
    for a in c["tapped"]["Right"]:
        i = round(a * 30); assert d[max(0, i - 1):i + 3].min() < .004, (a, "does not reach the glass")


def test_who_types_has_straight_wrists_and_the_elbow_at_the_ribs():
    for s in SIDES:
        bend = abs(T.bent(B, made("parleTexting"), s)).max(0); assert bend[0] < 35 and bend[1] < 20, (s, "a folded wrist", bend)
    out = abs(at("parleTexting", "RightForeArm")[:, 0]) - abs(at("parleTexting", "RightArm")[:, 0]); assert out.max() < .09, ("the elbow is pushed out", out.max())


def test_who_types_looks_at_the_phone_and_once_up():
    c = made("parleTexting"); _, down = facing("parleTexting", "Head"); up = then("parleTexting", c["marks"]["up"] + .25); assert down[up] < down[0] - .15, "never looks up"; away = down < down[0] - .15; assert (np.diff(away.astype(int)) == 1).sum() == 1, "looks up more than once"
    x = at("parleTexting", "Hips")[:, 0]; assert np.ptp(x) > .015, "the weight stays where it is"
    for s in SIDES:
        assert (abs(at("parleTexting", s + "ForeArm")[:, 0]) < abs(at("parleTexting", s + "Arm")[:, 0]) + .14).all(), (s, "the elbow is far from the ribs")


def test_a_sheet_goes_from_the_top_to_behind_the_others():
    c = made("parleSortPapers"); place, W = c["pile"]; t = np.asarray(c["times"]); assert c["met"]["hand off its way"] < 1.5, c["met"]; tracks = [np.asarray(c["props"][f"sheet {j}"]["track"], float)[:, -7:-4] for j in (1, 2, 3)]
    seen = [np.einsum("tji,tj->ti", W, x - place) for x in tracks]
    for j in range(3):
        a, b = then("parleSortPapers", 2.2 * j + .05), then("parleSortPapers", 2.2 * j + 2.12); order = lambda i: [x[i, 1] for x in seen]; assert np.argmax(order(a)) == j and np.argmin(order(b)) == j, (j, order(a), order(b)); out = abs(seen[j][a:b, 0]).max(); assert .10 < out < .30, (j, "drawn aside by", out)
        behind = then("parleSortPapers", c["marks"]["behind"][j]); assert seen[j][behind, 1] < -.01, "it goes back through the others"
        still = [k for k in range(3) if k != j]; assert all(abs(seen[k][a:b, [0, 2]]).max() < .002 for k in still), "the others go along"
    apart = np.linalg.norm(at("parleSortPapers", "LeftHand") - at("parleSortPapers", "RightHand"), axis=1); assert apart.max() < .62, ("hands far apart", apart.max())


def test_sheets_lie_between_the_thumb_and_all_the_fingers():
    c = made("parleSortPapers")
    for s in SIDES:
        g = c["grips"][s]; k = B.skins[s]; x = k.posed(g.shape); d = g.far(x); y = (x - g.at) @ g.turn[:, 1]; thumb = k.of("Thumb3"); assert d[thumb].min() < T.grip.TOUCH and np.median(y[thumb]) > 0, (s, "the thumb is not on the sheet", d[thumb].min())
        for f in T.grip.FINGERS:
            on = k.of(f + "3"); assert -.0015 < d[on].min() < .003 and np.median(y[on]) < 0, (s, f, "is not on the back of it", d[on].min()); assert d[k.of(f)].min() > -.003, (s, f, "goes through it", d[k.of(f)].min())


def test_the_glass_is_in_the_palm_with_the_thumb_round_it_and_goes_straight_up():
    c = made("parleSitDrink"); g = c["grips"]["Right"]; assert g.told["palm"] and g.told["touch"] >= 4 and g.told["poke"] < 2, g.told; k = B.skins["Right"]; x = (k.posed(g.shape) - g.at) @ g.turn; thumb, fingers = x[k.of("Thumb3")].mean(0), x[k.of("Middle3")].mean(0); assert T.unit(thumb * [1, 0, 1]) @ T.unit(fingers * [1, 0, 1]) < .6, "the thumb lies on the side of the fingers"; assert x[k.of("Thumb3")][:, 1].max() < T.CUP[2] / 2 + .004, "the thumb is over the rim"
    q, _ = T.held_at(B, c, "Right", g); a, b = (then("parleSitDrink", c["marks"][n]) for n in ("go", "lips")); long = np.linalg.norm(np.diff(q[a:b + 1], axis=0), axis=1).sum(); assert long < 1.25 * np.linalg.norm(q[b] - q[a]), ("a way round to the mouth", long / np.linalg.norm(q[b] - q[a]))


def test_who_drinks_has_the_rim_at_the_lips_and_the_nose_free():
    c = made("parleSitDrink"); t = np.asarray(c["times"]); T0 = c["marks"]; i = (t > T0["lips"] + .08) & (t < T0["off"] - .15); far = np.linalg.norm(c["rim"] - c["lips"], axis=1); assert far[i].max() < .004, ("the rim is off the lips", far[i].max()); assert far[0] > .12 and far[-1] > .12, "never put back"
    q, F = T.held_at(B, c, "Right", c["grips"]["Right"]); lean = np.degrees(np.arccos(np.clip(F[:, 1, 1], -1, 1))); assert lean[0] < 12 and lean[i].max() > 30, ("the glass is not tipped", lean[0], lean[i].max()); assert lean[~((t > 1.0) & (t < 4.3))].max() < 14, "it spills"
    R = axes("parleSitDrink", "Head") @ B.world[B.of["Head"]].T; nose = np.einsum("tji,tj->ti", R, q - c["lips"]); _, high, _ = T.CUP; top = np.einsum("tji,tj->ti", R, F[:, :, 1]); rim = nose + top * high / 2; assert rim[i, 1].max() < .035, ("the far side of the rim is on the nose", rim[i, 1].max())
    _, down = facing("parleSitDrink", "Head"); assert down[i].min() < down[0] - .2, "the head does not go back"


def test_who_sits_looks_to_both_sides_the_chest_helping_and_the_hands_resting():
    c = made("parleSitLook"); yaw, _ = facing("parleSitLook", "Head"); chest, _ = facing("parleSitLook", "Spine2"); assert yaw.max() > .6 and yaw.min() < -.6, (yaw.max(), yaw.min()); assert np.radians(12) < chest.max() < np.radians(24) and np.radians(12) < -chest.min() < np.radians(24), np.degrees([chest.max(), chest.min()]); assert np.degrees(abs(np.diff(yaw))).max() * T.FPS < 130, "it is not calm"
    for name, sides in (("parleSitLook", SIDES), ("parleSitDrink", ("Left",))):
        for s in sides:
            thigh = np.einsum("tji,tj->ti", axes(name, s + "UpLeg"), at(name, s + "Hand") - at(name, s + "UpLeg")); assert np.ptp(thigh, axis=0).max() < .02, (name, s, "the hand slides on the thigh", np.ptp(thigh, axis=0))


def test_the_thumb_of_a_hand_on_a_thigh_lies_beside_the_fingers_and_is_not_turned_over():
    """It looked for the cloth alone, and turned over at its root it found it straight below: a peg in the trousers. From there too it comes back."""
    made("parleSitLook"); over = (-.9, -.3, -.5, .05, .4)
    with T.OwnChair(B):
        kept = dict(B.laps)
        try:
            for again in (False, True):
                if again:
                    for s in SIDES:
                        place, turn, told = B.laps[s]; told = list(told); told[3] = told[3].copy(); told[3][12:17] = over; B.laps[s] = place, turn, tuple(told)
                    assert min(T.out_of_joint(B, s, B.laps[s][2][3]) for s in SIDES) > 50 and max(T.out_of_joint(B, s, kept[s][2][3]) for s in SIDES) == 0, "more than any cloth that it misses costs it"
                    T.straightened(B)
                for s in SIDES:
                    v = B.laps[s][2][3]; k = B.skins[s]; x = k.posed(v); mid = lambda word: x[k.of(word)].mean(0)
                    way, index = T.unit(mid("Thumb3") - mid("Thumb1")), T.unit(mid("Index3") - mid("Index1")); assert T.thumb_turned(B, s, v) < 1.4, (s, again, T.thumb_turned(B, s, v)); assert way @ index > .5 and way[1] < .7, (s, again, way.round(2), index.round(2))
        finally:
            B.laps.update(kept)


def test_hips_stay_on_the_seat_the_thighs_too_and_the_back_near_its_rest():
    for name in SEATED:
        c = made(name); P, W = c["all"]
        with T.OwnChair(B):
            gap = T.walk.under(B, c, c["front"]); high = T.walk.SEAT; deep, wide = T.walk.CHAIR[1], T.walk.CHAIR[0]
        assert abs(gap + T.walk.PRESSED).max() < .004, (name, gap.min(), gap.max()); assert high < at(name, "LeftLeg")[0, 1] + .02, (name, "feet that dangle")
        for s in SIDES:  # flesh of the thigh over the front half of the seat: on it, not in the air
            on = np.flatnonzero(B.strong == s + "UpLeg"); r = B.of[s + "UpLeg"]; x = (B.points[on] - B.at(s + "UpLeg")) @ W[0, r].T + P[0, r]; front = x[(x[:, 2] < c["front"] - .01) & (x[:, 2] > c["front"] - .16)]; assert len(front) and front[:, 1].min() - high < .02, (name, s, "the thigh is in the air", front[:, 1].min() - high if len(front) else None)
        back = P[0, B.of["Spine1"], 2] - (c["front"] - deep); assert .03 < back < .24, (name, "the back from its rest", back)


def test_hands_on_the_thighs_lie_flat_and_make_no_ring():
    c = made("parleSitLook")
    for s in SIDES:
        k = B.skins[s]; x = k.posed(c["shape"][s][0]); gap = np.linalg.norm(x[k.of("Thumb3")].mean(0) - x[k.of("Index3")].mean(0)); assert gap > .025, (s, "thumb and first finger make a ring", gap)
        ends = np.array([x[k.of(f + "3")].mean(0) for f in T.grip.FINGERS]); assert ends[:, 0].min() > B.knuckle * 1.3, (s, "a hooked finger", ends.round(3))


if __name__ == "__main__":
    run_all(globals(), "people are glad, type, go through papers, drink and look about")
