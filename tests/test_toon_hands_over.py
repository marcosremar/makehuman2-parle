"""A hand that gives: its palm comes up and opens to the other, soon enough to be seen, nothing waits dead still, it goes back another way than it came, and nobody takes it for «stop». Each ruler is also held to a hand that does it wrong: `python tests/test_toon_hands_over.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_talk as Y  # noqa: E402
import toon_hands_over as H  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_moves import FINGERS, SIDES, unit  # noqa: E402

GIVES = 1.0, 1.75  # seconds in which the hand is there and waits
DONE = {}


def made(name, b=Y.BODY):
    if (name, b is Y.STOUT) not in DONE:
        DONE[name, b is Y.STOUT] = H.HANDS_OVER[name](b)
    return DONE[name, b is Y.STOUT]


def seen(b, c, side):
    """A hand as the other sees it, out of what is written in the movement, over time: the wrist from the eyes (metres: out to its own side, below them, ahead), how the palm faces (out, up, ahead), how far the wrist is bent and the four fingers are curled (degrees), how fast the wrist goes (m/s); `own`: the wrist from its shoulder as the chest has it; `middle`: the middle of the hand as the wrist."""
    P, W = Y.M.walked(b, c); k = SIDES[side]; h, e = P[side + "Hand"], P[side + "ForeArm"]; F = W[side + "Hand"] @ (b.world[b.of[side + "Hand"]].T @ b.hand[side]); rel = lambda a, z: np.degrees((Rotation.from_matrix(W[a]).inv() * Rotation.from_matrix(W[z])).magnitude())
    return dict(t=np.array(c["times"], float), at=(h - P["Head"] - [0, .08, .09]) * [k, -1, 1], middle=(h + .09 * F[:, :, 0] - P["Head"] - [0, .08, .09]) * [k, -1, 1], palm=F[:, :, 1] * [k, 1, 1], bent=np.degrees(np.arccos(np.clip((unit(h - e) * F[:, :, 0]).sum(1), -1, 1))), fast=np.r_[0, np.linalg.norm(np.diff(h, axis=0), axis=1)] * 30,
                own=np.einsum("tji,tj->ti", W["Spine2"] @ b.world[b.of["Spine2"]].T, h - P[side + "Arm"]), curl=np.mean([rel(side + "Hand", f"{side}Hand{f}1") + rel(f"{side}Hand{f}1", f"{side}Hand{f}2") + rel(f"{side}Hand{f}2", f"{side}Hand{f}3") for f in FINGERS], 0), trunk=rel_to_first(W["Spine2"]))


def rel_to_first(W):
    return np.degrees((Rotation.from_matrix(W[0]).inv() * Rotation.from_matrix(W)).magnitude())


def stays(at, near):
    """The longest time (seconds) for which a wrist does not leave a ball of that size round where it was."""
    return max(next((j - i for j in range(i, len(at)) if np.linalg.norm(at[j] - at[i]) > near), len(at) - i) for i in range(len(at))) / 30


def palm_up(b, c):
    x = seen(b, c, "Right"); on = (x["t"] > GIVES[0]) & (x["t"] < GIVES[1]); up, ahead = x["palm"][on, 1].min(), x["palm"][on, 2].max(); return up > .75 and ahead < .6, (round(up, 2), round(ahead, 2))


def wrists_sound(b, c):
    most = max(seen(b, c, s)["bent"].max() for s in SIDES); return most < 45, round(most)


def soon_there(b, c):
    """In a picture that ends beside the shoulders and under the chest 0.6 seconds after it set out, and till it has given."""
    x = seen(b, c, "Right"); size = b.reach / .46; on = (x["at"][:, 0] < .25) & (x["at"][:, 1] > .20) & (x["at"][:, 1] < .45 * max(1, size)); first = x["t"][on.argmax()] if on.any() else 9; return first <= .6 and on[(x["t"] >= .6) & (x["t"] < GIVES[1])].all(), round(float(first), 2)


def comes_closed_and_opens(b, c):
    """It comes up with the palm to oneself and the fingers in, forward from where it hung; there the palm rolls up and the fingers open, one after the other."""
    x = seen(b, c, "Right"); t = x["t"]; i, j = np.searchsorted(t, .45), np.searchsorted(t, 1.05); far, opens = x["at"][j, 2] - x["at"][0, 2], x["curl"][i:j].max() - x["curl"][j - 3:j + 15].min(); return far > .10 * b.reach / .46 and opens > 12 and x["palm"][i, 1] < .6, (round(far, 3), round(opens), round(x["palm"][i, 1], 2))


def the_rest_lives(b, c):
    """The other arm answers, later and lower, and the trunk goes along."""
    r, q = seen(b, c, "Right"), seen(b, c, "Left"); went = lambda x: np.linalg.norm(x["own"] - x["own"][0], axis=1); first = lambda x: x["t"][(went(x) > .05).argmax()]; on = (r["t"] > GIVES[0]) & (r["t"] < GIVES[1]); far = went(q).max(); late = first(q) - first(r); low = (q["at"] - r["at"])[on, 1].mean(); return far > .10 and .08 <= late <= .5 and low > .02 and r["trunk"].max() > 3, (round(far, 2), round(late, 2), round(low, 3), round(r["trunk"].max(), 1))


def stands_upright(b, c):
    """Who gives a thing across a counter hardly leans: in films of people the line of the trunk stays within 2.5 degrees of the upright."""
    P, W = Y.M.walked(b, c); u = unit((P["LeftArm"] + P["RightArm"]) / 2 - P["Hips"]); most = np.degrees(np.arccos(np.clip(u @ u[0], -1, 1))).max(); return most < 2.5, round(float(most), 1)


def never_frozen(b, c):
    x = seen(b, c, "Right"); on = (x["t"] > GIVES[0] - .1) & (x["t"] < GIVES[1] + .1); long = stays(x["at"][on], .010); return long < .55, round(long, 2)


def another_way_back(b, c):
    """At the same heights, how far the way down is from the way up."""
    x = seen(b, c, "Right"); p, t = x["at"], x["t"]; top = int(np.searchsorted(t, sum(GIVES) / 2)); up, down = p[:top], p[top:]; far = [np.linalg.norm(up[abs(up[:, 1] - h).argmin()] - down[abs(down[:, 1] - h).argmin()]) for h in np.linspace(p[:, 1].min() + .05, p[0, 1] - .08, 8)]; return np.median(far) > .035, round(float(np.median(far)), 3)


def unhurried(b, c):
    most = max(seen(b, c, s)["fast"].max() for s in SIDES); return most < 1.2, round(most, 2)


def ends_as_it_began(b, c):
    P, W = Y.M.walked(b, c); off = max(np.degrees((Rotation.from_matrix(W[n][0]).inv() * Rotation.from_matrix(W[n][-1])).magnitude()) for n in ("Hips", "Spine2", "Head", "RightArm", "RightForeArm", "RightHand", "LeftArm", "LeftForeArm", "LeftHand")); return off < 4, round(off, 1)


def again(c, when, only=lambda bone: True):
    """The movement with the pictures in another order (frames), for the bones that are meant."""
    when = np.asarray(when, int); return {**c, "times": c["times"][:len(when)], "hips": [c["hips"][i] for i in when], "turns": {n: [q[i] for i in when] if only(n) else q[:len(when)] for n, q in c["turns"].items()}}


def stopping(b, c):
    """The same arm with the fingers up and the palm to the other."""
    P, W = Y.M.walked(b, c); R = np.stack([[0, 1.0, .1], [0, -.1, 1.0], np.cross([0, 1.0, .1], [0, -.1, 1.0])], -1); R = Rotation.from_matrix(R / np.linalg.norm(R, axis=0)).as_matrix() @ b.hand["Right"].T @ b.world[b.of["RightHand"]]; own = np.swapaxes(W["RightForeArm"], 1, 2) @ R; on = slice(18, 60); q = [list(x) for x in c["turns"]["RightHand"]]; q[on] = Rotation.from_matrix(own[on]).as_quat().tolist(); return {**c, "turns": {**c["turns"], "RightHand": q}}


def leaning(b, c):
    """The same arms, with the whole trunk over the counter and back."""
    n = len(c["times"]); q = Rotation.from_rotvec(np.outer(.12 * np.sin(np.pi * np.arange(n) / (n - 1)), [1, 0, 0])) * Rotation.from_quat(c["turns"]["Hips"]); return {**c, "turns": {**c["turns"], "Hips": q.as_quat().tolist()}}


def wrong(b, c):
    """What each ruler has to tell: {ruler: the same hand, doing that wrong}."""
    n = len(c["times"]); i = np.arange(n); hold = int(GIVES[0] * 30) - 3, int(GIVES[1] * 30) + 3; top = int(sum(GIVES) / 2 * 30)
    return {palm_up: stopping(b, c), wrists_sound: stopping(b, c), soon_there: again(c, np.maximum(0, i - 12)), comes_closed_and_opens: again(c, 0 * i + 15, lambda bone: bone.startswith("RightHand") and bone != "RightHand"), the_rest_lives: again(c, 0 * i, lambda bone: bone.startswith("Left")), stands_upright: leaning(b, c), never_frozen: again(c, np.where(i < hold[0], i, np.where(i < hold[1], hold[0], i))),
            another_way_back: again(c, np.where(i < top, i, np.maximum(0, 2 * top - i))), unhurried: again(c, np.minimum(n - 1, 2 * i)), ends_as_it_began: again(c, i[:int(2.2 * 30)])}


def held_to(ruler):
    for b in (Y.BODY, Y.STOUT):
        good, told = ruler(b, made("parleGive", b)); assert good, (ruler.__name__, b is Y.STOUT, told)
    bad, told = ruler(Y.BODY, wrong(Y.BODY, made("parleGive"))[ruler]); assert not bad, (ruler.__name__, "does not tell a wrong one", told)


def test_the_palm_looks_up_and_not_at_the_other_where_it_gives():
    held_to(palm_up)


def test_no_wrist_is_broken():
    held_to(wrists_sound)


def test_the_hand_is_in_the_picture_when_the_word_is_said():
    held_to(soon_there)


def test_it_comes_up_closed_and_opens_to_the_other():
    held_to(comes_closed_and_opens)


def test_the_other_arm_and_the_trunk_answer():
    held_to(the_rest_lives)


def test_who_gives_stays_upright():
    held_to(stands_upright)


def test_round_a_belly_the_hand_points_further_inwards_and_stays_in_the_picture():
    """A belly holds the arm off the side: where the hand gives its middle is to be no more than 15 cm beside the face, or the picture ends before it."""
    b = Y.somebody(.235, .20); keep = H.broad; far = lambda c: (lambda x: float(x["middle"][(x["t"] > GIVES[0]) & (x["t"] < GIVES[1]), 0].max()))(seen(b, c, "Right")); good = H.give(b); H.broad = lambda b: 0.0
    try:
        bad = H.give(b)
    finally:
        H.broad = keep
    assert keep(b) > .9 and keep(Y.BODY) == 0 and far(good) < .15 < far(bad), (far(good), far(bad)); assert all(r(b, good)[0] for r in (palm_up, wrists_sound, unhurried, stands_upright))


def test_a_hand_that_waits_is_not_frozen():
    held_to(never_frozen)


def test_it_goes_back_another_way_than_it_came():
    held_to(another_way_back)


def test_no_hand_hurries():
    held_to(unhurried)


def test_it_ends_as_it_began():
    held_to(ends_as_it_began)


if __name__ == "__main__":
    run_all(globals(), "a hand gives, palm up, soon, alive, and goes back another way")
