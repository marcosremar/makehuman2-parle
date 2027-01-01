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
import toon_walk  # noqa: E402
from toon_dressed import run_all  # noqa: E402

S.HOW, CHOSEN = S.HOW[9:10], S.chosen  # one way of the elbow is enough to try, and one slant of the phone
S.chosen = lambda ways, make, sides, a, z, few=3: CHOSEN([w for w in ways if w[0] not in (.75, .9)] or ways, make, sides, a, z, 1)
B, DONE = M.BODY, {}
SOLES = SimpleNamespace(at=B.at, stand=B.stand, points=np.concatenate([np.array([[x, y, z] for x in (-.04, .04) for y in (-.03, .03) for z in (-.05, 0, .04)]) * [1, 1, 1 + (j == "Foot")] + [B.at(s + j)[0], B.floor + .03, B.at(s + j)[2]] for s in O.SIDES for j in ("Foot", "ToeBase")]), strong=np.array([s + j for s in O.SIDES for j in ("Foot", "ToeBase") for _ in range(12)], object))
B.soles = {s: toon_walk.Foot(SOLES, s) for s in O.SIDES}  # nor soles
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
        if name == "parleTurnstile":  # that one goes on: each foot stays while it carries, and all of the body ends as far on as it says
            assert O.slipped(c) < .002, name; [np.testing.assert_allclose((c["places"][n][-1] - c["places"][n][0])[[0, 2]], c["went"], atol=.004) for n in ("LeftFoot", "RightFoot", "Hips", "Head")]; continue
        for s in ("Left", "Right"):
            assert np.ptp(c["places"][s + "Foot"], axis=0).max() < .001, name


def test_the_phone_looks_at_who_reads_it():
    for name, a, z in (("parlePixScan", 2.4, 3.1), ("parleSelfie", 1.6, 3.4)):
        c = made(name); p, W = laid(c, "phone"); i = slice(int(a * 30), int(z * 30)); assert off(W[i, :, 1], eyes(c)[i] - p[i]).max() < 25, name
    c = made("parleSelfie"); far = np.linalg.norm(laid(c, "phone")[0] - c["places"]["RightArm"], axis=1); assert far[60] > .8 * B.reach and laid(c, "phone")[0][60, 2] > laid(c, "phone")[0][0, 2] + .30


def test_a_phone_lies_in_the_hand_with_the_fingers_round_its_edge():
    g = O.phone_grip(B, 1.0); s = O.grip.skin(B, "Right"); p = (s.posed(g.shape) - g.at) @ g.turn; w, t, h = np.array(O.PHONE) / 2; assert g.told["touch"] == 5 and g.told["poke"] < .5, g.told
    round_ = sum(p[s.of(f + "3"), 0].min() < -w and p[s.of(f + "3"), 1].max() > -t for f in O.grip.FINGERS); assert round_ >= 3  # up beside the far edge, not flat behind it
    palm = p[s.of("")]; on = (abs(palm[:, 0]) < w) & (abs(palm[:, 2]) < h); assert -t - palm[on, 1].max() < .012 and p[s.of("Thumb3"), 1].max() > t  # no gap to the palm, the thumb over the glass


def test_a_call_is_held_with_the_elbow_low_and_no_more_folded_than_an_arm_goes():
    c = made("parlePhoneCall"); assert O.folded(c) < 152; i = slice(55, 130); assert (c["places"]["RightForeArm"][i, 1] < c["places"]["RightArm"][i, 1]).all()
    h = c["places"]["LeftHand"]; assert np.ptp(h[50:120, 1]) > .10  # the other hand talks along


def test_a_selfie_is_a_pose():
    c = made("parleSelfie"); h = c["places"]; up = lambda s: np.degrees(np.arccos(np.clip(-O.unit(h[s + "ForeArm"] - h[s + "Arm"])[60:100, 1], -1, 1))); assert up("Left").max() < 45  # both arms over 40 degrees are pressed down in the game
    assert (h["LeftHand"][60:95, 1] > h["LeftArm"][60:95, 1] - .12).all() and np.mean(c["face"]["mouthSmileLeft"][55:100]) > .7 and c["face"]["mouthSmileLeft"][0] == c["face"]["mouthSmileLeft"][-1] == 0


def test_the_phone_is_brought_to_the_sign_and_looks_at_it():
    c = made("parlePixScan"); p, W = laid(c, "phone"); t = c["props"]["table"]; sign = np.array(t["track"][0][:3]) if len(t["track"]) == 1 else None; a = slice(72, 100); assert sign is not None and np.ptp(p[a], axis=0).max() < .03
    assert (np.linalg.norm(p[a] - c["met_at"], axis=1) < .36).all() and off(-W[a, :, 1], c["met_at"] - p[a]).max() < 20  # its back, where the lens is, to the sign
    assert np.ptp(p[40:70, 0]) > .06; y = c["world"]["Head"] @ B.world[B.of["Head"]].T; down = np.degrees(-np.arcsin(y[102:, 1, 2])); assert ((down[1:-1] > down[:-2]) & (down[1:-1] >= down[2:]) & (down[1:-1] > 7)).sum() >= 2  # it looks for the code first; paid, two nods


def test_the_mouth_opens_for_the_bite_and_chews():
    f = made("parleEat")["face"]; j = np.array(f["jawOpen"]); assert j[43:47].max() > .5 and j[52] < .25 and j[0] == j[-1] == 0
    d = np.diff(j[58:140]); assert ((d[1:] < 0) & (d[:-1] >= 0)).sum() >= 4  # up and down, again and again


def test_a_face_goes_into_the_file_with_the_clip():
    import toon_glb
    doc = {"nodes": [{"name": "Body", "mesh": 0}, {"name": "Shoes", "mesh": 1}], "meshes": [{"weights": [0, .4], "extras": {"targetNames": ["jawOpen", "faceJaw"]}}, {}], "bufferViews": [], "accessors": []}; b = bytearray(); t = np.array([0, .5, 1.0])
    ch = toon_glb.faced(doc, t, {"jawOpen": [0, 1, 0]}); assert len(ch) == 1 and ch[0][:2] == ("Body", "weights") and np.allclose(ch[0][3], [[0, .4], [1, .4], [0, .4]])
    toon_glb.add_clips(doc, b, {"x": ch}); s = doc["animations"][0]["samplers"][0]; a = doc["accessors"][s["output"]]; assert a["type"] == "SCALAR" and a["count"] == 6 and doc["animations"][0]["channels"][0]["target"] == {"node": 0, "path": "weights"}


def test_the_phone_goes_to_mouth_and_ear():
    c = made("parleVoiceNote"); p, W = laid(c, "phone"); m, _ = O.mouth_of(B, c, 100); end = p[100] - W[100, :, 2] * -O.PHONE[2] / 2; i = slice(33, 40); assert off(head(c)[i, :, 2], p[i] - eyes(c)[i]).max() < 40  # the button is looked for first, then it is talked to
    assert np.linalg.norm(end - m) < .10
    c = made("parlePhoneCall"); p, W = laid(c, "phone"); i = slice(55, 130); R = head(c)[i]; own = np.einsum("tji,tj->ti", R, p[i] - c["places"]["Head"][i]); assert c["met"]["phone at the ear"][1] < 2 and np.linalg.norm(own - own[0], axis=1).max() < .002 and (own[:, 0] < -.05).all()  # it goes with the head that nods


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
    assert O.through(B, c, "menu", O.MENU, "Right", c["marks"]["line"], c["marks"]["off"]) < .5  # nothing of the hand comes out at the back
    p, W = laid(c, "menu"); i = slice(45, 120); assert off(W[i, :, 1], eyes(c)[i] - p[i]).max() < 30


def test_who_reads_looks_down_at_the_page_and_who_likes_it_smiles_as_it_is_chewed():
    f = made("parleReadMenu")["face"]; assert min(f["eyeLookDownLeft"][20:100]) > .4 and max(f["eyeLookDownRight"][115:135]) < .05  # and up again to ask for it
    f = made("parleEat")["face"]; assert min(f["mouthSmileLeft"][62:110]) > .3 and max(f["mouthStretchLeft"]) < .25


def test_the_mouth_is_seen_over_the_phone_and_the_fruit_goes_into_the_middle_of_the_bag():
    c = made("parleVoiceNote"); p, W = laid(c, "phone"); w, t, h = np.array(O.PHONE) / 2; i = 85; m, _ = O.mouth_of(B, c, i); near = (p[i] + W[i] @ [0, t, h])[1]; assert near < m[1] - .035, m[1] - near
    c = made("parlePickFruit"); p, _ = laid(c, "orange"); b, _ = laid(c, "bag"); j = int(round(c["props"]["orange"]["held"][0][1] * 30)); assert abs(p[j, 0] - b[j, 0]) < .07 and abs(p[j, 2] - b[j, 2]) < .03, p[j] - b[j]


def test_left_right_and_left_again():
    c = made("parleLookBothWays"); z = head(c)[:, :, 2]; yaw = np.degrees(np.arctan2(z[:, 0], z[:, 2])); i, j = yaw[:60].argmax(), 50 + yaw[50:100].argmin(); assert yaw[i] > 50 and yaw[j] < -50 and yaw[95:125].max() > 45 and abs(yaw[-1]) < 3
    assert np.abs(np.diff(yaw, 2)).max() < 4  # no jerk of the head


def test_the_hand_stays_on_the_pole_while_the_body_gives_way():
    c = made("parleHoldBar"); assert c["met"]["the hand stays"][1] < 1.5; h = c["places"]["Hips"]; assert np.ptp(h[:, 0]) > .06
    v = np.diff(h[:, 2]); assert np.abs(v).max() > .0035 and np.ptp(c["places"]["LeftHand"][:, 2]) > .07; g = O.grip.handle(B, "Right", O.POLE); assert g.told["poke"] < 2.5 and g.told["touch"] >= 4, g.told  # jolts that are seen, an arm that gives way too, a hand that is closed
    for x in (h, c["places"]["Head"]):
        assert np.linalg.norm((x[1] - x[0]) - (x[-1] - x[-2])) < .0015  # round without a seam


def test_the_card_is_held_over_the_reader_and_never_in_it():
    c = made("parleTurnstile"); p, W = laid(c, "card"); at = np.array(c["props"]["machine"]["track"][0][:3]); n = O.about([1, 0, 0], np.array([-O.READER]))[0] @ [0, 1.0, 0]; w, t, h = np.array(O.grip.CARD) / 2
    high = np.stack([(p + W @ np.array([x * w, 0, z * h]) - at) @ n for x in (-1, 1) for z in (-1, 1)]); a = slice(int(c["marks"]["touch"] * 30) + 3, int(c["marks"]["off"] * 30) - 1); own = np.stack([(p + W @ np.array([x * w, 0, z * h]) - at) @ O.about([1, 0, 0], np.array([-O.READER]))[0] for x in np.linspace(-1, 1, 9) for z in np.linspace(-1, 1, 13)]); over = (abs(own[..., 0]) < .0525) & (own[..., 2] > -.051) & (own[..., 2] < .033); assert over.any() and own[over][:, 1].min() > O.PAD - .0005 and high[:, a].max() < O.PAD + .0195 and off(W[a, :, 1], n).max() < 12  # flat on it, all four corners
    turn = c["turned_by"]; assert turn[0] == 0 and abs(turn[-1] - 2 * np.pi / 3) < .01 and np.diff(turn).min() >= 0 and c["went"][1] > .5 and turn[int(c["marks"]["walk"] * 30)] < .05


def test_the_arms_of_the_turnstile_give_way_to_a_belly_and_never_go_through_it():
    assert O.spokes(1.0)[0][2] > .3 and abs(O.spokes(0.0)[0] - [1, 0, 0]).max() < 1e-9  # ahead, as one goes
    g = np.random.default_rng(5).normal(size=(9000, 3)); skin = g / np.linalg.norm(g, axis=1)[:, None]
    for wide, deep, aside in ((.17, .13, .30), (.21, .20, .37)):  # slim, and with a wide belly
        clouds = [skin * [wide, .30, deep] + [aside, .02, z] for z in np.interp(np.arange(46), [6, 32], [-.42, .36])]; line = O.pushed(clouds, np.zeros(3)); off_ = [O.arms_off(c, np.zeros(3), x) for c, x in zip(clouds, line)]
        assert min(off_) > 0 and line[0] < .02 and abs(line[-1] - 2 * np.pi / 3) < .02 and np.diff(line).min() >= 0, (min(off_), line[[0, -1]])
        for c, x in zip(clouds, line):  # nor is any arm inside, where no skin is near
            for s in O.spokes(x):
                q = (s * np.linspace(.05, O.ARM, 30)[:, None] - c.mean(0)) / [wide, .30, deep]; assert (np.linalg.norm(q, axis=1) > .97).all()


def test_four_fingers_and_the_thumb_go_round_the_pole_at_the_height_of_the_chest():
    g = O.pole_grip(B); s = O.grip.skin(B, "Right"); p = s.posed(g.shape); assert g.told["touch"] == 5 and g.told["poke"] < .6, g.told
    for f in O.grip.FINGERS:  # the end of each beyond the bar, seen from the palm
        assert p[s.of(f + "3")][:, 1].mean() > g.at[1] + .5 * O.POLE and p[s.of(f + "2")][:, 0].mean() > g.at[0], f
    assert p[s.of("Thumb3")][:, 0].mean() < p[s.of("Index2")][:, 0].mean(); c = made("parleHoldBar"); h = c["places"]; assert h["RightHand"][:, 1].min() > B.high - .20
    F = c["at"]["Right"][1]; up = lambda f: (F @ p[s.of(f)].mean(0))[:, 1]; assert (up("Index2") > up("Pinky2") + .02).all() and (h["RightForeArm"][:, 1] < h["RightArm"][:, 1] - .05).all()  # the thumb above, the elbow below


def test_the_menu_is_near_and_has_print_on_its_outside():
    c = made("parleReadMenu"); p, _ = laid(c, "menu"); assert np.linalg.norm(p - eyes(c), axis=1)[45:120].max() < .60 and np.ptp(c["props"]["menu"]["pieces"][0]["points"], axis=0)[0] > .25
    under = [q for q in c["props"]["menu"]["pieces"][1:] if np.max(np.array(q["points"])[:, 1]) < 0]; assert len(under) > 20
    for s in ("Left", "Right"):  # the elbow hangs, it does not stand off like a wing
        h = c["places"]; u = O.unit(h[s + "ForeArm"] - h[s + "Arm"])[45:60]; assert np.degrees(np.arcsin(abs(u[:, 0]))).max() < 32, s


def test_the_code_is_seen_from_both_sides():
    dark = [np.array(q["points"]).mean(0) for q in O.placard() if q["color"] == "#15181b"]; z = np.array(dark)[:, 2]; mid = (z.min() + z.max()) / 2; assert (z < mid).sum() == (z > mid).sum() > 50


def test_the_phone_of_a_selfie_is_no_lower_than_the_eyes():
    c = made("parleSelfie"); p, _ = laid(c, "phone"); assert (p[50:100, 1] > eyes(c)[50:100, 1] - .02).all()


def test_a_wrist_is_straight_on_its_way_and_no_hand_hangs_hooked():
    for name, side, a, z in (("parleVoiceNote", "Right", 5.70, 5.95), ("parleSelfie", "Right", 5.30, 5.55), ("parlePixScan", "Right", .70, .95), ("parlePixScan", "Right", 4.0, 4.35), ("parlePickFruit", "Right", .70, 1.0), ("parlePhoneCall", "Right", 5.5, 5.75)):
        c = made(name); F = c["at"][side][1]; f = O.unit(c["places"][side + "Hand"] - c["places"][side + "ForeArm"]); i = slice(int(a * 30), int(z * 30) + 1); assert off(F[i, :, 0], f[i]).max() < 20, (name, a, off(F[i, :, 0], f[i]).max().round())
    c = made("parlePickFruit"); f = O.unit(c["places"]["LeftHand"] - c["places"]["LeftForeArm"]); down = c["at"]["Left"][1][:, 1, 0] - f[:, 1]; assert abs(down[10:90]).max() < .35, abs(down[10:90]).max()  # the hand with the bag goes on as its forearm comes


def test_at_an_ear_the_index_lies_along_the_back_of_the_phone():
    g = O.phone_grip(B, .35, low=.034); s = O.grip.skin(B, "Right"); v = O.along_back(B, g); p = (s.posed(v) - g.at) @ g.turn; tip, root = p[s.of("Index3")].mean(0), p[s.of("Index1")].mean(0); assert off(O.unit((tip - root) * [1, 0, 1]), np.array([0, 0, -1.0])) < 30 and abs(tip[0]) < O.PHONE[0] / 2
    gap = -p[s.of("Index3"), 1].max() - O.PHONE[1] / 2; assert -.001 < gap < .002, gap
    way = [g.out, g.off, g.near, v]; deep = max(-1000 * float(g.far(s.posed(a + (b - a) * u))[s.of("Index")].min()) for a, b in zip(way, way[1:]) for u in np.linspace(0, 1, 9)); assert deep < 1, deep  # over the edge, not through the phone
    a = np.random.default_rng(3).normal(size=(6000, 3)); head_ = a / np.linalg.norm(a, axis=1)[:, None] * [.075, .12, .105] + [0, 1.6, 0]; b = SimpleNamespace(points=head_, strong=np.array(["Head"] * 6000), part=np.array(["skin"] * 6000), mouth=np.array([0, 1.55, .09])); W = O.ear_lies(.7, .1); top = SIDE(b, W) - W[:, 2] * (O.PHONE[2] / 2 - .031); assert top[2] < -.005  # the upper end behind the middle of the head, where an ear is


def test_the_card_hand_comes_down_on_the_last_step_and_the_fingers_stay_before_the_reader():
    c = made("parleTurnstile"); p, _ = c["at"]["Right"]; assert p[-1, 1] < p[85, 1] - .15 and abs(p[-1, 1] - p[0, 1]) < .02
    g = c["grips"][0][2]; s = O.grip.skin(B, "Right"); i = 48; q, F = (x[i] for x in c["at"]["Right"]); hand = s.posed(g.shape) @ F.T + q; at = np.array(c["props"]["machine"]["track"][0][:3]); own = (hand - at) @ O.about([1, 0, 0], np.array([-O.READER]))[0]; low = own[own[:, 1] < .008]; assert low[:, 2].max() < -.049, low[:, 2].max()


def test_the_thumb_is_closed_round_the_pole_beside_the_index():
    g = O.pole_grip(B); s = O.grip.skin(B, "Right"); q = (s.posed(g.shape) - g.at) @ g.turn; end = q[s.of("Thumb3")]; assert (np.hypot(end[:, 0], end[:, 2]) - O.POLE).mean() < .014 and abs(abs(end[:, 1].mean()) - abs(q[s.of("Index3"), 1].mean())) < .035


if __name__ == "__main__":
    run_all(globals(), "phone, food, fruit, menu, pole and card are where they belong")
