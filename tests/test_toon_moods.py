"""Being glad, typing on a phone, going through papers, drinking and looking about on a chair: the rim is at the lips, two hands hold one phone and the thumbs stay over it, feet stand, nothing is in the body, and what goes round ends as it began: `python tests/test_toon_moods.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_walk as D  # noqa: E402
import toon_moods as T  # noqa: E402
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


def test_glad_goes_down_first_then_up_on_the_toes_with_the_arms():
    c = made("parleHappy"); t = np.asarray(c["times"]); hips = at("parleHappy", "Hips")[:, 1]; low, high = int(np.argmin(hips)), int(np.argmax(hips)); assert low < high and hips[0] - hips[low] > .015 and hips[high] - hips[0] > .008, "no run-up"
    hands = {s: at("parleHappy", s + "Hand") for s in SIDES}
    for s in SIDES:
        heel = at("parleHappy", s + "Foot")[:, 1]; assert heel.max() - heel[0] > .015, (s, "never on the toes")
        up = hands[s][:, 1] > at("parleHappy", s + "Arm")[:, 1]; assert .8 < up.sum() / T.FPS < 3, (s, "up for", up.sum() / T.FPS); assert not up[t < t[low]].any(), "the arms are up before the knees bend"
    a, b = hands["Left"] * [-1, 1, 1], hands["Right"]; assert np.linalg.norm(a - b, axis=1).max() > .02, "the two arms do the very same"


def test_both_hands_hold_one_phone_and_the_thumbs_stay_over_it():
    c = made("parleTexting"); assert c["met"]["both hands on one phone"] < 1, c["met"]; w, _, h = np.array(T.PHONE) / 2; end = c["times"][-1]
    for s in SIDES:  # by the skin of the thumb, seen from the phone
        g = c["grips"][s]; k = B.skins[s]; tip = np.flatnonzero(k.of("Thumb3")); q = [k.posed(v) for v in c["shape"][s]]; d = np.array([g.far(x)[tip].min() for x in q]); near = np.array([(x[tip][np.argmin(g.far(x)[tip])] - g.at) @ g.turn for x in q])
        assert (abs(near[:, 0]) < w + .008).all() and (abs(near[:, 2]) < h).all(), (s, "the thumb leaves the screen", abs(near).max(0)); assert d.min() > -.0015, (s, "the thumb is in the phone", d.min()); assert (near[:, 1] > 0).all(), (s, "the thumb is behind it")
        taps = c["tapped"][s]; assert len(taps) >= 6 and taps == sorted(taps) and taps[-1] < end - .15, (s, taps)
        for a in taps:
            i = then("parleTexting", a); assert d[max(0, i - 1):i + 3].min() < .003, (s, a, "does not reach the glass", d[i - 1:i + 3])
        assert (d > .006).mean() > .3, (s, "the thumb stays down")
    both = sorted((a, s) for s in SIDES for a in c["tapped"][s]); assert sum(x[1] != y[1] for x, y in zip(both, both[1:])) > len(both) / 3, "one thumb does it all"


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


def test_hips_stay_on_the_seat():
    for name in SEATED:
        c = made(name); gap = T.walk.under(B, c, c["front"]); assert abs(gap + T.walk.PRESSED).max() < .004, (name, gap.min(), gap.max())


if __name__ == "__main__":
    run_all(globals(), "people are glad, type, go through papers, drink and look about")
