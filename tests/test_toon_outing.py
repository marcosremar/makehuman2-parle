"""Out of the house: things are held where they should be, look at who reads them, come to mouth, ear, reader and bag, and nothing slips or jumps: `python tests/test_toon_outing.py`."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as M  # noqa: E402
import toon_outing as O  # noqa: E402
import toon_shop as S  # noqa: E402
from toon_dressed import run_all  # noqa: E402

S.HOW, CHOSEN = S.HOW[9:10], S.chosen  # one way of the elbow is enough to try, and one slant of the phone
S.chosen = lambda ways, make, sides, a, z, few=3: CHOSEN([w for w in ways if w[0] not in (.45, .95)] or ways, make, sides, a, z, 1)
B, DONE = M.BODY, {}
SIDE, O.ear_side = O.ear_side, lambda b, S: b.at("Head") + [-.09, .05, .02]  # who is made up here has no head but a mouth


def made(name):
    if name not in DONE:
        DONE[name] = O.OUTING[name](B)
    return DONE[name]


def laid(c, name):
    """Where a thing is and how it lies, picture by picture."""
    q = np.array(c["props"][name]["track"], float); return q[:, :3], Rotation.from_quat(q[:, 3:]).as_matrix()


def head(c):
    return c["world"]["Head"] @ B.world[B.of["Head"]].T


def eyes(c):
    return c["places"]["Head"] + np.einsum("tij,j->ti", head(c), O.eyes_of(B) - B.at("Head"))


def off(a, b):
    """Degrees between directions."""
    return np.degrees(np.arccos(np.clip((a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1), -1, 1)))


def test_nothing_slips_in_the_hand_and_every_place_is_met():
    for name in O.OUTING:
        c = made(name); assert max(c["missed"].values()) < 1.5, (name, c["missed"])
        for what, x in c["props"].items():
            if not x.get("held") or what == "pole":
                continue
            [(a, z, who)] = x["held"]; i = slice(int(round(a * 30)), int(round(z * 30)) + 1); p, F = c["at"][who.capitalize()]; q, _ = laid(c, what); own = np.einsum("tji,tj->ti", F, q - p)[i]; assert np.linalg.norm(own - own[0], axis=1).max() < .0015, (name, what)


def test_all_stand_still_and_end_as_they_began():
    for name in O.OUTING:
        c = made(name); t = {k: Rotation.from_quat(v) if np.shape(v)[-1] == 4 else Rotation.from_matrix(v) for k, v in c["turns"].items()}
        for k, r in t.items():
            assert np.degrees((r[-1] * r[0].inv()).magnitude()) < (.1 if name == "parleHoldBar" else 6), (name, k)
        for s in ("Left", "Right"):
            assert np.ptp(c["places"][s + "Foot"], axis=0).max() < .001, name


def test_the_phone_looks_at_who_reads_it():
    for name, a, z in (("parlePixScan", 1.6, 2.6), ("parleSelfie", 1.6, 3.4)):
        c = made(name); p, W = laid(c, "phone"); i = slice(int(a * 30), int(z * 30)); assert off(W[i, :, 1], eyes(c)[i] - p[i]).max() < 25, name
    c = made("parleSelfie"); far = np.linalg.norm(laid(c, "phone")[0] - c["places"]["RightArm"], axis=1); assert far[60] > .8 * B.reach and far[60] > far[0] + .08


def test_the_phone_goes_to_mouth_and_ear():
    c = made("parleVoiceNote"); p, W = laid(c, "phone"); m, _ = O.mouth_of(B, c, 72); end = p[72] - W[72, :, 2] * -O.PHONE[2] / 2; assert np.linalg.norm(end - m) < .10
    c = made("parlePhoneCall"); p, W = laid(c, "phone"); i = slice(50, 130); R = head(c)[i]; own = np.einsum("tji,tj->ti", R, p[i] - c["places"]["Head"][i]); assert c["met"]["phone at the ear"][1] < 2 and np.linalg.norm(own - own[0], axis=1).max() < .002 and (own[:, 0] < -.05).all()  # it goes with the head that nods


def test_a_phone_lies_on_the_head_and_not_in_it():
    a = np.random.default_rng(3).normal(size=(6000, 3)); head_ = a / np.linalg.norm(a, axis=1)[:, None] * [.075, .12, .095] + [0, 1.6, 0]; b = SimpleNamespace(points=head_, strong=np.array(["Head"] * 6000), part=np.array(["skin"] * 6000), mouth=np.array([0, 1.55, .09]))
    for lean, turn in ((.45, .0), (.75, .3), (1.05, .6)):
        S = O.ear_lies(lean, turn); x = (head_ - SIDE(b, S)) @ S; w, t, h = np.array(O.PHONE) / 2; on = (abs(x[:, 0]) < w) & (abs(x[:, 2]) < h); gap = x[on, 1].min() - t; assert .001 < gap < .006 and S[1, 2] < -.3 and S[2, 2] > .3, (lean, turn, gap)  # the lower end goes down and to the front


def test_the_pastel_comes_to_the_lips_and_a_bite_of_it_stays_there():
    c = made("parleEat"); assert c["met"]["at the lips"][1] < 1.5
    p, W = laid(c, "pastel"); q, V = laid(c, "bite"); i = int(round(1.62 * 30)); assert np.allclose(p[:i], q[:i]) and np.allclose(W[:i], V[:i])
    m = [O.mouth_of(B, c, k)[0] for k in (i, 100)]; assert np.linalg.norm(q[100] - p[100]) > .10 and all(np.linalg.norm(q[k] - x) < .09 for k, x in zip((i, 100), m))


def test_the_fruit_is_taken_from_the_heap_and_lies_in_the_bag():
    c = made("parlePickFruit"); p, _ = laid(c, "orange"); b, _ = laid(c, "bag"); [(a, z, _)] = c["props"]["orange"]["held"]; i, j = int(round(a * 30)), int(round(z * 30)); assert np.allclose(p[:i], p[0]) and np.linalg.norm(p[i] - p[0]) < .003
    w, h, d = O.BAG; own = p[-1] - b[-1] + [0, O.STRAP, 0]; r = O.ORANGE; assert abs(own[0]) < w / 2 - r and abs(own[2]) < d / 2 - r + .001 and -h + r <= own[1] < -r  # all of it below the rim
    assert abs(p[j, 0] - b[j, 0]) < w / 2 - r and np.linalg.norm(np.diff(p, axis=0), axis=1).max() < .08


def test_the_menu_is_in_both_hands_and_read_with_a_finger():
    c = made("parleReadMenu"); assert c["apart"] < 1.6 and c["turned"] < 4 and all(v < 1.5 for _, v in c["met"].values() if v is not c["apart"])
    p, W = laid(c, "menu"); i = slice(45, 120); assert off(W[i, :, 1], eyes(c)[i] - p[i]).max() < 30


def test_left_right_and_left_again():
    c = made("parleLookBothWays"); z = head(c)[:, :, 2]; yaw = np.degrees(np.arctan2(z[:, 0], z[:, 2])); i, j = yaw[:60].argmax(), 50 + yaw[50:100].argmin(); assert yaw[i] > 50 and yaw[j] < -50 and yaw[95:125].max() > 45 and abs(yaw[-1]) < 3
    assert np.abs(np.diff(yaw, 2)).max() < 4  # no jerk of the head


def test_the_hand_stays_on_the_pole_while_the_body_gives_way():
    c = made("parleHoldBar"); assert c["met"]["the hand stays"][1] < 1.5; h = c["places"]["Hips"]; assert np.ptp(h[:, 0]) > .03
    for x in (h, c["places"]["Head"]):
        assert np.linalg.norm((x[1] - x[0]) - (x[-1] - x[-2])) < .0015  # round without a seam


def test_the_card_is_held_over_the_reader_and_never_in_it():
    c = made("parleTurnstile"); p, W = laid(c, "card"); at = np.array(c["props"]["machine"]["track"][0][:3]); n = O.about([1, 0, 0], np.array([-O.READER]))[0] @ [0, 1.0, 0]; w, t, h = np.array(O.grip.CARD) / 2
    high = np.stack([(p + W @ np.array([x * w, 0, z * h]) - at) @ n for x in (-1, 1) for z in (-1, 1)]); assert high.min() > .009 and high[:, 45:63].min(0).max() < .040


if __name__ == "__main__":
    run_all(globals(), "phone, food, fruit, menu, pole and card are where they belong")
