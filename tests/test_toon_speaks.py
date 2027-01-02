"""What arms do while somebody speaks: seen in time and inside the picture, both arms alive and never a pair, back another way than they came, nobody as the next one. Each ruler is also held against a movement with just that fault: `python tests/test_toon_speaks.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_talk as Y  # noqa: E402
import toon_natural as N  # noqa: E402
import toon_speaks as S  # noqa: E402
import toon_talk as T  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_moves import SIDES, unit  # noqa: E402

PEOPLE = {"slim": Y.BODY, "stout": Y.STOUT}
WAYS = [(kind, lead) for kind in S.KINDS for lead in ("Right", "Left")]
DONE = {}


def made(kind="gives", lead="Right", who="slim", **more):
    key = kind, lead, who, *sorted(more.items())
    if key not in DONE:
        DONE[key] = S.acknowledge(PEOPLE[who], kind=kind, lead=lead, **more)
    return DONE[key]


def everybody():
    """Every way to do it, and the one the stout person has."""
    return [(f"{kind} {lead}", PEOPLE["slim"], made(kind, lead), lead) for kind, lead in WAYS] + [(f"stout {kind}", PEOPLE["stout"], made(kind, "Right", "stout"), "Right") for kind in S.KINDS]


# ---- the rulers: each tells one thing of a movement, good or bad
def seen(c, side):
    """The wrist from the eyes over time: outwards, under them, ahead (m)."""
    return (c["places"][side + "Hand"] - c["places"]["Head"] - S.EYES) * [SIDES[side], -1, 1]


def up(c, lead):
    """The pictures in which the leading hand is up: nearer to where it is highest than 6 cm."""
    under = seen(c, lead)[:, 1]; return np.flatnonzero(under < under.min() + .06)


def first_seen(c, lead):
    """When (s) the leading hand comes into a picture that ends 45 cm under the eyes, and for how long it is there."""
    p = seen(c, lead); there = (p[:, 1] < .45) & (p[:, 0] < .25); return np.argmax(there) / 30 if there.any() else 99, there.sum() / 30


def bounds(b, c, lead):
    """While the hand is up: what of all of it is farthest out, what is highest before the middle of the face, and that again once the palm has turned (m from the eyes)."""
    at, F = T.hand_at(b, c, lead); sk = T.grip.skin(b, lead); out = []; i = up(c, lead)
    for j in i[::3]:
        q = sk.posed(np.asarray(c["shape"][lead][j])) @ F[j].T + at[j] - c["places"]["Head"][j] - S.EYES; high = q[abs(q[:, 0]) < .045, 1].max(initial=-1); out.append([(SIDES[lead] * q[:, 0]).max(), high, high if j > i[0] + 11 else -1])
    return np.array(out).max(0)


def other_arm(c, lead):
    """How far (m) the hand and the elbow of the other arm go, seen from its shoulder."""
    z = S.OTHER[lead]; return [float(np.linalg.norm(np.ptp(c["places"][z + n] - c["places"][z + "Arm"], axis=0))) for n in ("Hand", "ForeArm")]


def pair(c, lead):
    """How much lower (m) the other hand stays, and how much later (s) it has gone its first 4 cm: a pair does both alike."""
    far = {s: c["places"][s + "Hand"] - c["places"][s + "Arm"] for s in SIDES}; starts = {s: np.argmax(np.linalg.norm(v - v[0], axis=1) > .04) / 30 for s, v in far.items()}; z = S.OTHER[lead]; return np.ptp(far[lead][:, 1]) - np.ptp(far[z][:, 1]), starts[z] - starts[lead]


def way_back(c, lead):
    """How far (m) the way down is from the way up, at the same heights, on the average."""
    p = c["places"][lead + "Hand"] - c["places"]["Spine2"]; top = int(p[:, 1].argmax()); heights = np.linspace(p[0, 1] + .08, p[top, 1] - .05, 9); a, z = p[:top + 1], p[top:][::-1]
    at = lambda q, h: np.array([np.interp(h, np.maximum.accumulate(q[:, 1]) + 1e-6 * np.arange(len(q)), q[:, j]) for j in (0, 2)]); return float(np.mean([np.linalg.norm(at(a, h) - at(z, h)) for h in heights]))


def held(b, c, lead):
    """While the hand is up: the longest time (s) it stands dead still, how far the palm turns and how far the fingers open and close (degrees)."""
    i = up(c, lead); _, F = T.hand_at(b, c, lead); chest = c["world"]["Spine2"] @ b.world[b.of["Spine2"]].T; h = np.einsum("tji,tj->ti", chest, c["places"][lead + "Hand"] - c["places"]["Spine2"]); dead = np.r_[0, (np.linalg.norm(np.diff(h, axis=0), axis=1) * 30 < N.DEAD).astype(int)][i]; edge = np.flatnonzero(np.diff(np.r_[0, dead, 0])); run = (edge[1::2] - edge[::2]).max(initial=0) / 30
    settled = i[i > i[0] + 6]; palm = F[settled, :, 1]; return run, float(np.degrees(np.arccos(np.clip(palm @ palm[0], -1, 1))).max()), float(np.degrees(np.ptp(np.asarray(c["shape"][lead])[settled][:, :12].reshape(-1, 4, 3).sum(2).mean(1))))


def calm(b, c, lead):
    """How far (degrees) the trunk tips sideways and the line of the shoulders off the level; how far (m) the leading wrist goes up and down in its strokes once it is there; and how long before the end (s) it is still up."""
    W = c["world"]["Spine2"] @ b.world[b.of["Spine2"]].T; line = c["places"]["LeftArm"] - c["places"]["RightArm"]; i = up(c, lead); y = c["places"][lead + "Hand"][:, 1] - c["places"]["Spine2"][:, 1]; low = np.flatnonzero(seen(c, lead)[:, 1] < .45)[-1]
    return float(np.degrees(np.abs(np.arctan2(W[:, 0, 1], W[:, 1, 1]))).max()), float(np.ptp(np.degrees(np.arctan2(line[:, 1], line[:, 0])))), float(np.ptp(y[i[3:-3]])), c["times"][-1] - low / 30


def order(b, c, lead):
    """On the way up, seen from the chest: when (s) the upper arm and the forearm have each done half of their turn, and how far (degrees) the hand then still hangs behind the forearm."""
    chest = c["world"]["Spine2"] @ b.world[b.of["Spine2"]].T; at = c["places"]; top = int(at[lead + "Hand"][:, 1].argmax()); own = lambda d: np.einsum("tji,tj->ti", chest, unit(d)); upper, fore, fingers = own(at[lead + "ForeArm"] - at[lead + "Arm"]), own(at[lead + "Hand"] - at[lead + "ForeArm"]), own(T.hand_at(b, c, lead)[1][:, :, 0]); half = []
    for d in (upper, fore):
        a = np.arccos(np.clip(d[:top + 1] @ d[0], -1, 1)); half.append(float(np.interp(.5 * a[-1], np.maximum.accumulate(a) + 1e-6 * np.arange(len(a)), np.arange(len(a)))))
    i = int(round(half[1])); rise = lambda d: float(np.degrees(np.arcsin(np.clip(d[i, 1], -1, 1)))); return half[0] / 30, half[1] / 30, rise(fore) - rise(fingers)


def fastest(c):
    return max(float(np.linalg.norm(np.diff(c["places"][s + "Hand"], axis=0), axis=1).max()) * 30 for s in SIDES)


def ends(b, c):
    """How far (degrees) any of the bones of the arms and the trunk ends from where it began, and how far (degrees) it begins from how one stands."""
    W = c["world"]; names = [n for n in W if not n.endswith(("Foot", "ToeBase"))]; turn = lambda A, B: float(np.degrees((Rotation.from_matrix(A).inv() * Rotation.from_matrix(B)).magnitude())); still = T.solve(b, .2, {})["world"]; return max(turn(W[n][0], W[n][-1]) for n in names), max(turn(still[n][0], W[n][0]) for n in names if "Arm" in n)


def palm_up(b, c, lead):
    """How far the palm looks up (1: to the sky, -1: to the floor) while the hand is up and has turned."""
    _, F = T.hand_at(b, c, lead); i = up(c, lead); return float(F[i[len(i) // 3]:i[-1] + 1, 1, 1].min())


# ---- what is asked of it
def test_the_hand_is_in_the_picture_in_time_and_stays_long_enough_to_be_read():
    for name, b, c, lead in everybody():
        when, long = first_seen(c, lead); assert when <= .50 and long >= .8, (name, when, long); assert .24 < seen(c, lead)[:, 1].min() < .35, (name, seen(c, lead)[:, 1].min())


def test_all_of_the_hand_is_inside_the_picture_and_clear_of_the_face():
    """Half the picture is 25 cm wide at the head, and the chin ends 11 cm under the eyes. A game that lifts a hand 10 cm over what stands on a counter laid it on the mouth, 6 cm under the eyes: a hand that stays stands aside of it."""
    for name, b, c, lead in everybody():
        out, passing, stays = bounds(b, c, lead); assert out < .25 and passing < -.14 and stays < -.19, (name, out, passing, stays)


def test_the_other_arm_lives_and_does_not_do_the_same():
    for name, b, c, lead in everybody():
        far, elbow_ = other_arm(c, lead); assert far > .045 and elbow_ > .012, (name, far, elbow_); lower, later = pair(c, lead); assert lower > .05 and later > .08, (name, lower, later)


def test_a_hand_comes_back_another_way_than_it_went():
    for name, b, c, lead in everybody():
        assert way_back(c, lead) > .03, (name, way_back(c, lead))


def test_a_hand_that_stays_is_not_frozen():
    for name, b, c, lead in everybody():
        still, turns_, opens = held(b, c, lead); assert still <= .15 and turns_ > 6 and opens > 6, (name, still, turns_, opens)


def test_hands_stay_up_with_small_strokes_over_a_calm_trunk():
    """People who stand and chat have a hand up nearly all the time and talk with strokes of some 10 cm (45 people measured), the line of their shoulders within some 3 degrees; a game that leaves a clip half a second before its end has the hand still there for the next one."""
    for name, b, c, lead in everybody():
        tips, line, stroke, left = calm(b, c, lead); assert tips < 3 and line < 4 and .045 < stroke < .12 and left < .62, (name, tips, line, stroke, left)


def test_no_hand_hurries():
    for name, b, c, lead in everybody():
        assert fastest(c) < 1.25, (name, fastest(c))


def test_it_begins_and_ends_as_one_stands():
    for name, b, c, lead in everybody():
        off, first = ends(b, c); assert off < 4 and first < 6, (name, off, first); assert 1.8 < c["times"][-1] < 2.5, c["times"][-1]


def test_the_palm_is_half_open_to_the_sky_and_never_to_the_floor():
    for name, b, c, lead in everybody():
        assert palm_up(b, c, lead) > .25, (name, palm_up(b, c, lead))


def test_the_nearer_joint_leads_and_the_fingers_follow_each_other():
    for name, b, c, lead in everybody():
        near, far, hangs = order(b, c, lead); assert .02 < far - near < .20 and 5 < hangs < 45, (name, near, far, hangs); assert 40 <= N.measured(b, c)[lead]["chain"] <= 160, (name, N.measured(b, c)[lead]["chain"])


def test_nobody_does_it_as_the_next_one():
    """In a game the same clip opened a third of all lines, and every head went to the same shoulder."""
    b = PEOPLE["slim"]; ways = []
    try:
        for b.take in range(60):
            ways.append(S.manner(b, 241))
    finally:
        b.take = 0
    left = np.mean([w["lead"] == "Left" for w in ways]); assert .10 < left < .42, left; assert {w["kind"] for w in ways} == set(S.KINDS); assert np.ptp([w["pace"] for w in ways]) > .10 and np.ptp([w["late"] for w in ways]) > .05; lean = np.array([w["lean"] * -SIDES[w["lead"]] for w in ways]); assert (lean > .01).mean() > .15 and (lean < -.005).mean() > .10, lean.round(3)
    assert S.manner(b, 241) == S.manner(b, 241) and S.manner(b, 241) != S.manner(PEOPLE["stout"], 241)


def test_the_rulers_tell_the_faults_they_are_for():
    """The same movement with one fault each: a ruler that lets it pass measures nothing."""
    b, good = PEOPLE["slim"], made(); n = len(good["times"]); again = lambda i: {**good, "places": {k: v[i] for k, v in good["places"].items()}, "world": {k: v[i] for k, v in good["world"].items()}, "shape": {k: np.asarray(v)[i] for k, v in good["shape"].items()}}; shifted = lambda **go: {**good, "places": {k: v + np.asarray(go.get(k, 0)) for k, v in good["places"].items()}}
    late = again(np.clip(np.arange(n) - 12, 0, n - 1)); assert first_seen(late, "Right")[0] > .50  # sets out 0.4 s too late
    aside = shifted(RightHand=[-.13, 0, 0]); assert bounds(b, aside, "Right")[0] > .25 or not seen(aside, "Right")[:, 0].max() < .25  # out to the side, as a hand 25 cm from the head is
    face = shifted(RightHand=[.10, .10, 0]); out = bounds(b, face, "Right"); assert out[1] > -.14 and out[2] > -.19  # before the mouth
    dead = {**good, "places": {k: (np.repeat(v[:1] - good["places"]["LeftArm"][:1], n, 0) + good["places"]["LeftArm"] if k in ("LeftHand", "LeftForeArm") else v) for k, v in good["places"].items()}}; assert other_arm(dead, "Right")[0] < .045  # the other arm hangs like a stick
    twin = {**good, "places": {**good["places"], "LeftHand": good["places"]["RightHand"] * [-1, 1, 1]}}; lower, later = pair(twin, "Right"); assert lower < .05 and later < .08  # both hands do the same
    top = int(good["places"]["RightHand"][:, 1].argmax()); back = again(np.r_[np.arange(top + 1), np.arange(top)[::-1]]); assert way_back(back, "Right") < .03  # the film run backwards
    i = up(good, "Right"); middle = int(i[len(i) // 2]); statue = np.arange(n); statue[i[0] + 2:i[-1] + 1] = middle; assert held(b, again(statue), "Right")[0] > .15
    assert fastest(again(np.minimum(np.arange(0, n, 2), n - 1))) > 1.25  # twice as fast
    sways = {**good, "world": {k: (Rotation.from_rotvec([0, 0, .14]).as_matrix() @ v if k == "Spine2" else v) for k, v in good["world"].items()}}; assert calm(b, sways, "Right")[0] > 3  # the trunk leans over, as it did in the clip this is made for
    gone = again(np.r_[np.arange(top + 4), np.repeat(n - 1, n - top - 4)]); assert calm(b, gone, "Right")[3] > .62  # down again at once
    assert ends(b, again(np.arange(n // 2)))[0] > 4  # left in the air
    stiff = {**good, "places": {**good["places"], "RightForeArm": np.roll(good["places"]["RightForeArm"] - good["places"]["RightArm"], 6, 0) + good["places"]["RightArm"]}}; near, far, _ = order(b, stiff, "Right"); assert not .02 < far - near < .20  # the forearm first, the upper arm after it
    pulled = {**good, "world": {**good["world"], "RightHand": np.roll(good["world"]["RightHand"], -6, 0)}}; assert order(b, pulled, "Right")[2] < 5  # the hand goes before the arm that carries it
    floor = {**good, "world": {k: (v @ Rotation.from_rotvec(np.pi * unit(b.world[b.of[k]].T @ b.hand["Right"][:, 0])).as_matrix() if k == "RightHand" else v) for k, v in good["world"].items()}}; assert palm_up(b, floor, "Right") < .25  # the palm to the floor


if __name__ == "__main__":
    run_all(globals(), "who speaks opens a hand, each in their own way")
