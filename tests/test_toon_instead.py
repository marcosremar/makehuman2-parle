"""Our movement for a recording that does not read as its name (`tools/toon_instead.py`): every one of them is there and can be made: `python tests/test_toon_instead.py`."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_walk as D  # noqa: E402
import toon_clear as clear  # noqa: E402
import toon_collars as collars  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_instead as I  # noqa: E402
import toon_moods as moods  # noqa: E402
import toon_moves as M  # noqa: E402
import toon_named as named  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_outing import eyes_of  # noqa: E402

DONE = {}
APART = "parleThumbUp", "parleThink", "parleShrug", "parleYes", "parleClap", "parleSitDown", "parleStandUp", "parleDoorPush", "parleAngry"   # `test_toon_instead_more.py` makes them and looks at the same: all in one file would be too long
HERE = [ours for ours in dict.fromkeys(I.INSTEAD.values()) if ours not in APART]


def made(ours):
    """A movement of ours on the made-up person, made once."""
    if ours not in DONE:
        D.B.__dict__.pop("hung", None)
        name = next(name for name, one in I.INSTEAD.items() if one == ours)
        DONE[ours] = I.made(D.WORN, name)
    return DONE[ours]


def test_every_name_is_there_and_it_is_said_why():
    there = I.ours()
    assert set(I.WHY) | set(I.BETTER) == set(I.INSTEAD) and not set(I.WHY) & set(I.BETTER)
    for name, ours in I.INSTEAD.items():
        assert ours in there and not name.startswith("parle"), name
    assert I.made(None, "talking") is None, "a recording that reads stays"


def test_every_one_can_be_made(every=HERE):
    for ours in every:
        clip = made(ours)
        many = len(clip["times"])
        assert many > 30 and len(clip["hips"]) == many, ours
        for bone, keys in clip["turns"].items():
            keys = np.asarray(keys, float)
            assert keys.shape == (many, 4) and np.abs(np.linalg.norm(keys, axis=1) - 1).max() < 1e-3, (ours, bone)


def test_all_have_their_feet_in_the_same_places_and_all_have_a_face(every=HERE):
    feet = {side: D.B.stand(side + "Foot") for side in M.SIDES}
    for ours in every:
        clip = made(ours)
        P, _ = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
        for side in M.SIDES if "speed" not in clip and "went" not in clip and ours != I.INSTEAD["openingDoorInwards"] else ():  # (who sits has sat down from there; who walks goes on, and who opens a door goes through it; who sets off or comes to rest: `test_who_sets_off_...`)
            assert np.linalg.norm(P[:, D.B.of[side + "Foot"]] - feet[side], axis=1).max() < .004, (ours, side)
        face = clip["face"]
        assert all(len(line) == len(clip["times"]) for line in face.values()) and (ours in [I.INSTEAD[name] for name in ("shakeNo", "angryGesture", "shrugging")] or min(face["mouthSmileLeft"]) > .1), ours


def test_who_is_glad_smiles_and_who_reads_looks_down():
    for name in ("happyGesture", "thankful"):
        assert max(made(I.INSTEAD[name])["face"]["mouthSmileRight"]) > .6, name
    for name in ("textingStanding", "officePapers"):
        assert np.median(made(I.INSTEAD[name])["face"]["eyeLookDownLeft"]) > .1, name


def test_a_firm_yes_is_two_deep_nods_and_a_no_lasts():
    def turned(name):
        clip = made(I.INSTEAD[name])
        _, W = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
        ahead = (W[:, D.B.of["Head"]] @ D.B.world[D.B.of["Head"]].T)[:, :, 2]
        return np.degrees(np.arcsin(-ahead[:, 1])), np.degrees(np.arctan2(ahead[:, 0], ahead[:, 2]))
    assert I.INSTEAD["nodYesFirm"] != I.INSTEAD["acknowledging"]
    down, _ = turned("nodYesFirm")
    deep = down > 24
    assert (np.diff(deep.astype(int)) > 0).sum() == 2, "two of them"
    _, aside = turned("shakeNo")
    last = np.flatnonzero(np.abs(aside) > 15)[-1] / len(aside)
    assert aside.max() > 32 and aside.min() < -32 and last > .7, (aside.max(), aside.min(), last)


def test_a_hand_on_the_heart_is_not_at_the_throat():
    """It went by the joint of the arm alone: on shoulders that stand higher under the same neck it rose with them."""
    at = {"Neck": np.array([0, 1.39, 0])}
    who = lambda high: SimpleNamespace(high=high, reach=.40, at=at.get)
    low, high = named.on_breastbone(who(1.26)), named.on_breastbone(who(1.29))
    assert low < 1.26 and abs(high - low) < .004 and 1.39 - high > .15, (low, high)
    assert named.on_breastbone(who(1.20)) < 1.20, "and under a low shoulder it goes down with it"


def test_the_hand_of_who_thanks_lies_on_the_upper_chest_of_somebody_broad_too():
    """Let down by the belly it hovered before the middle of the chest, the forearm a level bar."""
    body = D.B
    body.belly = lambda: .15
    try:
        clip = named.thanks(body)
    finally:
        del body.belly
    assert max(clip["lies"].values()) < 2, (clip["lies"], "mm the palm and the fingers are off the cloth")
    P, W = clear.walk(body, *clear.laid_out(body, clip)[1:])
    skin, shape = grip.skin(body, "Right"), clip["shape"]["Right"]
    for when in (1.3, 2.0, 2.8):
        i = round(when * M.FPS)
        hand = W[i, body.of["RightHand"]] @ body.world[body.of["RightHand"]].T @ body.hand["Right"]
        chest = W[i, body.of["Spine2"]] @ body.world[body.of["Spine2"]].T
        own = (skin.posed(shape[i])[skin.of("")] @ hand.T + P[i, body.of["RightHand"]] - P[i, body.of["Spine2"]]) @ chest + body.at("Spine2")
        assert abs(own[:, 1].mean() - named.on_breastbone(body)) < .05, (when, own[:, 1].mean(), named.on_breastbone(body))
        fore = P[i, body.of["RightHand"]] - P[i, body.of["RightForeArm"]]
        assert np.degrees(np.arcsin(M.unit(fore)[1])) > 8, (when, "the forearm is level", fore.round(3))


def test_the_elbow_of_who_thanks_does_not_shoot_out_behind_the_back():
    P, _ = clear.walk(D.B, *clear.laid_out(D.B, made(I.INSTEAD["thankful"]))[1:])
    at = lambda bone: P[:, D.B.of[bone]]  # noqa: E731
    behind = (at("RightForeArm") - at("RightArm"))[:, 2]
    assert behind.min() > -.07, behind.min()


def test_who_is_glad_does_not_lean_back_on_bent_knees_and_is_so_to_the_end():
    P, _ = clear.walk(D.B, *clear.laid_out(D.B, made(I.INSTEAD["happyGesture"]))[1:])
    at = lambda bone: P[:, D.B.of[bone]]  # noqa: E731
    trunk, low = at("Neck") - at("Hips"), at("Hips")[:, 1] < at("Hips")[0, 1] - .025
    lean = np.degrees(np.arctan2(trunk[:, 2], trunk[:, 1]))
    assert low.any() and (lean[low] - lean[0]).min() > -2, (lean[low] - lean[0]).min()
    raised = np.flatnonzero(np.maximum(at("LeftHand")[:, 1] - at("LeftArm")[:, 1], at("RightHand")[:, 1] - at("RightArm")[:, 1]) > -.30)
    assert raised[-1] > .72 * len(P), raised[-1] / len(P)
    face = made(I.INSTEAD["happyGesture"])["face"]
    assert max(face["jawOpen"]) < .15 and max(face["cheekSquintLeft"]) > .6, "no row of teeth, and the cheeks go along"


def test_i_hear_you_is_no_firm_yes_and_a_woman_does_not_walk_as_a_man():
    def hand(name):
        P, _ = clear.walk(D.B, *clear.laid_out(D.B, made(I.INSTEAD[name]))[1:])
        return np.ptp(P[:, D.B.of["RightHand"]][:, 1])
    assert hand("acknowledging") > .15 > 2 * hand("nodYesFirm"), (hand("acknowledging"), hand("nodYesFirm"))
    man, woman = named.MANS, named.WOMANS
    assert woman.long < .9 * man.long and woman.roll > 2 * man.roll and woman.sway > 2 * man.sway and woman.bend[0] > man.bend[0] + .1


ENDS = (("maleStartWalk", "maleWalk", 0), ("startWalk", "walkFemale", 0), ("maleStopWalk", "maleWalk", -1), ("stopWalk", "walkFemale", -1))   # (the last: which picture is the standing one)


def laid(name):
    clip = made(I.INSTEAD[name])
    return (clip, *clear.walk(D.B, *clear.laid_out(D.B, clip)[1:]))


def test_who_sets_off_or_comes_to_rest_is_in_the_walk_to_the_picture():
    """Where they meet: every bone in its place and turned as in the walk, and as fast, the floor of the walk running back."""
    for name, walk, stands in ENDS:
        (clip, P, W), (round_, P0, W0) = laid(name), laid(walk)
        seam, went, pace = -1 - stands, np.array([clip["went"][0], 0, clip["went"][1]]) * (stands == 0), np.array(round_["speed"]) / M.FPS
        off = np.linalg.norm(P[seam] - went - P0[0], axis=1)
        turned = np.degrees(Rotation.from_matrix(np.swapaxes(W[seam], 1, 2) @ W0[0]).magnitude())
        assert off.max() < .005 and turned.max() < 3, (name, off.max(), turned.max())
        here, there = (P[-1] - P[-2], P0[-1] - P0[-2]) if stands == 0 else (P[1] - P[0], P0[1] - P0[0])
        assert np.linalg.norm(here - there - pace, axis=1).max() < .005, (name, "as fast", np.linalg.norm(here - there - pace, axis=1).max())


def test_who_sets_off_or_comes_to_rest_stands_as_everybody_and_slides_on_no_foot():
    for name, _, stands in ENDS:
        clip, P, _ = laid(name)
        went = np.array([clip["went"][0], 0, clip["went"][1]]) * (stands == -1)
        for side in M.SIDES:
            foot, ball = P[:, D.B.of[side + "Foot"]], P[:, D.B.of[side + "ToeBase"]]
            assert np.linalg.norm(foot[stands] - went - D.B.stand(side + "Foot")) < .004, (name, side)
            low = ball[:, 1] < ball[:, 1].min() + .004
            on = low[1:] & low[:-1] & (np.abs(np.diff(foot[:, 1])) < .002)   # (flat on the floor, and not rolling)
            slid = np.linalg.norm(np.diff(ball, axis=0)[:, [0, 2]], axis=1)[on]
            assert on.sum() > 10 and slid.max() < .004, (name, side, on.sum(), slid.max())
        ahead = np.diff(P[:, 0, 2])
        assert ahead.min() > -.002, (name, "never goes back", ahead.min())
        assert clip["went"][1] > .3


def test_the_back_of_a_phone_is_seen_broad_from_the_front_all_the_time():
    back = -Rotation.from_quat(np.asarray(made(I.INSTEAD["textingStanding"])["props"]["phone"]["track"], float)[:, 3:7]).as_matrix()[:, :, 1]
    assert back[:, 2].min() > .78 and np.abs(back[:, 0]).max() < .25, (back[:, 2].min(), np.abs(back[:, 0]).max())


def test_the_glass_of_a_phone_looks_at_the_eyes():
    clip = made(I.INSTEAD["textingStanding"])
    P, W = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
    track, head = np.asarray(clip["props"]["phone"]["track"], float), D.B.of["Head"]
    eyes = P[:, head] + (W[:, head] @ D.B.world[head].T) @ (eyes_of(D.B) - D.B.at("Head"))
    way = eyes - track[:, :3]
    looks = (Rotation.from_quat(track[:, 3:7]).as_matrix()[:, :, 1] * way).sum(1) / np.linalg.norm(way, axis=1)
    assert np.degrees(np.arccos(np.median(looks))) < 25


def test_an_arm_that_does_nothing_is_not_the_mirror_of_the_other():
    clip = made(I.INSTEAD["acknowledging"])
    P, _ = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
    left, right = (P[:, D.B.of[side + "Hand"]] - P[:, D.B.of[side + "Arm"]] for side in M.SIDES)
    assert np.abs(left[:, 2] - right[:, 2]).max() > .01


def test_a_glass_that_waits_stands_level():
    track = np.asarray(made(I.INSTEAD["drinking"])["props"]["glass"]["track"], float)
    up = Rotation.from_quat(track[[0, 10, -1], 3:7]).as_matrix()[:, :, 1]
    assert np.degrees(np.arccos(np.clip(up[:, 1], -1, 1))).max() < 8


def test_no_sheet_goes_through_another():
    wide, _, long = np.array(moods.SHEET) / 2
    props = made(I.INSTEAD["officePapers"])["props"]
    tracks = [np.asarray(props[f"sheet {j}"]["track"], float)[:, -7:] for j in (1, 2, 3)]
    grid = np.stack(np.meshgrid(np.linspace(-wide, wide, 9), [0], np.linspace(-long, long, 11)), -1).reshape(-1, 3)
    for one in tracks:
        for other in tracks:
            for a, b in zip(one, other) if one is not other else ():
                on = Rotation.from_quat(b[3:]).inv().apply(Rotation.from_quat(a[3:]).apply(grid) + a[:3] - b[:3])
                up = on[(np.abs(on[:, 0]) < wide) & (np.abs(on[:, 2]) < long), 1]
                assert not len(up) or min(up.max(), -up.min()) < .0005, (up.min(), up.max())


def test_sheets_are_shown_and_both_hands_stay_on_them():
    clip = made(I.INSTEAD["officePapers"])
    P, _ = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
    tracks = np.stack([np.asarray(clip["props"][f"sheet {j}"]["track"], float)[:, -7:] for j in (1, 2, 3)])
    face = Rotation.from_quat(tracks[:, :, 3:].reshape(-1, 4)).as_matrix()[:, :, 1]
    assert np.degrees(np.arccos(np.clip(face[:, 1], -1, 1))).min() > 25, "a sheet that lies flat is a line from before"
    for side in M.SIDES:
        far = np.linalg.norm(tracks[:, :, :3] - P[:, D.B.of[side + "Hand"]], axis=2).min(0)
        assert far.max() < .25, (side, far.max())


def test_who_holds_a_thing_with_both_hands_has_no_arm_that_hangs():
    import toon_answer
    count = len(made(I.INSTEAD["officePapers"])["times"])
    still = {"times": (np.arange(count) / M.FPS).tolist(), "turns": {bone: [[0, 0, 0, 1.0]] * count for bone in made(I.INSTEAD["officePapers"])["turns"]}, "hips": [[0, 0, 0]] * count, "loop": True}
    asked, was = [], toon_answer.rest.beside
    toon_answer.rest.beside = lambda worn, clip, name="", only=(): (asked.append(set(only)), (clip, {}))[1]
    try:
        for hand, free in (("both", set()), ("left", {"Right"}), ("right", {"Left"})):
            toon_answer.eased(D.WORN, {**still, "props": {"thing": {"track": [[0, 1, .3, 0, 0, 0, 1]] * count, "held": [[0, 1, hand]]}}})
            assert asked.pop() == free, hand
    finally:
        toon_answer.rest.beside = was


def test_the_thumb_types_while_the_fingers_stay_round_the_edge():
    """At every moment of a sheet of pictures the thumb was beside the phone, and nobody saw it type."""
    clip = made(I.INSTEAD["textingStanding"])
    t, track = np.asarray(clip["times"]), np.asarray(clip["props"]["phone"]["track"], float)[:, -7:]
    P, W = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
    turn = Rotation.from_quat(track[:, 3:]).as_matrix()
    tip = np.einsum("tji,tj->ti", turn, P[:, D.B.of["RightHandThumb3"]] - track[:, :3])
    over = np.abs(tip[:, 0]) < moods.PHONE[0] / 2 + .008
    shares = [int(round(share * (len(t) - 1))) for share in (0, .13, .26, .39, .65, .78, .91)]
    assert 3 <= over[shares].sum() < len(shares), over[shares]
    seen = np.swapaxes(W[:, D.B.of["RightHand"]], 1, 2)
    for finger in grip.FINGERS:
        end = seen @ W[:, D.B.of[f"RightHand{finger}3"]]
        assert np.abs(end - end[0]).max() < .02, finger


def test_who_drinks_has_the_rim_on_the_lower_lip_and_the_lips_apart():
    clip = made(I.INSTEAD["drinking"])
    t, track = np.asarray(clip["times"]), np.asarray(clip["props"]["glass"]["track"], float)[:, -7:]
    P, W = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
    head = W[:, D.B.of["Head"]] @ D.B.world[D.B.of["Head"]].T
    lips = P[:, D.B.of["Head"]] + np.einsum("tij,j->ti", head, D.B.mouth + moods.SIPS - D.B.at("Head"))
    up = Rotation.from_quat(track[:, 3:]).as_matrix()[:, :, 1]
    toward = lips - track[:, :3]
    flat = M.unit(toward - (toward * up).sum(1, keepdims=True) * up)
    _, wide, high = moods.CUP
    rim = track[:, :3] + up * high / 2 + flat * wide
    sips = (t > 2.3) & (t < 3.1)   # (from the first swallow on)
    assert np.linalg.norm(rim - lips, axis=1)[sips].max() < .008, np.linalg.norm(rim - lips, axis=1)[sips].max()
    assert np.asarray(clip["face"]["jawOpen"])[sips].min() > .3, "it is poured on a shut mouth"


def test_the_heel_behind_is_up_before_the_other_one_strikes_and_no_palm_is_shown_ahead():
    hands = D.B.hand
    for name in ("maleWalk", "walkFemale"):
        clip = made(I.INSTEAD[name])
        P, W = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
        since = lambda bone: W[:, D.B.of[bone]] @ D.B.world[D.B.of[bone]].T  # noqa: E731
        for share, behind in ((.39, "Left"), (.91, "Left"), (.39, "Right"), (.91, "Right")):
            i = int(round(share * (len(P) - 1)))
            if P[i, D.B.of[behind + "Foot"], 2] < P[i, D.B.of["Hips"], 2] - .1:
                pitch = np.degrees(np.arcsin(since(behind + "Foot")[i, 1, 2]))
                assert pitch < -10, (name, share, behind, pitch)
        for side in M.SIDES:
            i = (P[:, D.B.of[side + "Hand"]] - P[:, D.B.of[side + "Arm"]])[:, 2].argmax()
            along = since(side + "Hand")[i] @ hands[side][:, 0]
            fore = M.unit(P[i, D.B.of[side + "Hand"]] - P[i, D.B.of[side + "ForeArm"]])
            assert np.degrees(np.arccos(np.clip(along @ fore, -1, 1))) < 15, (name, side)


def test_arms_that_only_hang_stay_at_the_sides_of_who_says_yes_or_no():
    for name in ("nodYesFirm", "shakeNo"):
        P, _ = clear.walk(D.B, *clear.laid_out(D.B, made(I.INSTEAD[name]))[1:])
        for side, sign in M.SIDES.items():
            out = sign * (P[:, D.B.of[side + "ForeArm"]] - P[:, D.B.of[side + "Arm"]])[:, 0] / D.B.arm[side][0]
            assert out.max() < .55, (name, side, out.max())


def test_what_is_held_comes_with_it():
    for name, thing in (("officePapers", None), ("textingStanding", "phone"), ("drinking", None), ("sitDrinking", "glass"), ("sitChairIdle", "seat"), ("sitLookAround", "seat")):
        props = made(I.INSTEAD[name]).get("props")
        assert props and (thing is None or thing in props), (name, list(props or ()))


def test_who_walks_opens_the_knee_and_stands_on_the_foot():
    for name in ("maleWalk", "walkFemale"):
        clip = made(I.INSTEAD[name])
        assert clip["loop"] and clip["speed"][2] > .9 and clip["speed"][:2] == [0, 0], name
        P, _ = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
        at, dt = lambda bone: P[:, D.B.of[bone]], clip["times"][1]
        assert np.abs(P[0] - P[-1]).max() < 1e-3, "it goes round"
        for side in M.SIDES:
            hip, knee, foot, toes = (at(side + bone) for bone in ("UpLeg", "Leg", "Foot", "ToeBase"))
            bent = np.degrees(np.arccos(np.clip((M.unit(knee - hip) * M.unit(foot - knee)).sum(1), -1, 1)))
            still = np.abs(np.diff(toes[:, 2]) + clip["speed"][2] * dt) < .0015
            under = np.append(still, False) & (np.abs(foot[:, 2] - hip[:, 2]) < .12)
            assert still.mean() > .25, (name, side, "the foot that carries slips")
            assert under.any() and np.median(bent[under]) < 12 and bent[under].max() < 18, (name, side, bent[under].round())
            assert bent[(foot - hip)[:, 2].argmax() - len(bent) + 2] < 12, (name, side, "the heel strikes with a bent knee", bent.round())


def test_the_chest_turns_to_where_one_points_and_not_the_neck_alone():
    P, W = clear.walk(D.B, *clear.laid_out(D.B, made(I.INSTEAD["pointing"]))[1:])
    chest = W[:, D.B.of["Spine2"]] @ D.B.world[D.B.of["Spine2"]].T
    yaw = np.degrees(np.arctan2(chest[:, 0, 2], chest[:, 2, 2]))
    shows = slice(int(1.5 * M.FPS), int(2.6 * M.FPS))
    to = P[:, D.B.of["RightHand"]] - P[:, D.B.of["RightArm"]]
    assert to[shows, 0].max() < 0 and (yaw[shows] - yaw[0]).max() < -5, yaw[shows].round(1)


def test_a_hand_that_points_has_one_finger_out_and_the_others_folded():
    clip = made(I.INSTEAD["pointing"])
    P, _ = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
    at = lambda bone: P[int(2.2 * M.FPS), D.B.of["RightHand" + bone]]  # noqa: E731
    bent = lambda finger: np.degrees(np.arccos(np.clip(M.unit(at(finger + "2") - at(finger + "1")) @ M.unit(at(finger + "1") - P[int(2.2 * M.FPS), D.B.of["RightHand"]]), -1, 1)))  # noqa: E731
    assert bent("Index") < 30 and min(bent(finger) for finger in ("Middle", "Ring", "Pinky")) > bent("Index") + 30, [bent(finger).round() for finger in ("Index", "Middle", "Ring", "Pinky")]
    chest = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])[1][:, D.B.of["Spine2"]] @ D.B.world[D.B.of["Spine2"]].T
    yaw = np.degrees(np.arctan2(chest[:, 0, 2], chest[:, 2, 2]))
    assert -30 < yaw[int(2.2 * M.FPS)] < -10, yaw[::12].round(1)


def test_a_thumb_that_types_is_seen_beside_the_phone_between_two_letters():
    D.B.__dict__.pop("hung", None)
    clip = named.texting(D.B)
    hand, skin = clip["grips"]["Right"], grip.skin(D.B, "Right")
    tip = skin.of("Thumb3")
    near = np.array([((skin.posed(shape)[tip] - hand.at) @ hand.turn)[:, 0].mean() for shape in clip["shape"]["Right"]])
    half = named.PHONE[0] / 2
    for a in clip["tapped"]["Right"]:
        assert near[round(a * M.FPS)] < half, (a, "the letters are on the glass")
    assert (np.diff((near > half + .005).astype(int)) == 1).sum() >= 8, near.round(3)


def test_who_comes_to_rest_lets_the_arms_swing_out():
    for name in ("maleStopWalk", "stopWalk"):
        P, _ = clear.walk(D.B, *clear.laid_out(D.B, made(I.INSTEAD[name]))[1:])
        late = slice(int(.58 * len(P)), int(.9 * len(P)))
        for side in M.SIDES:
            hand = (P[:, D.B.of[side + "Hand"]] - P[:, D.B.of[side + "Arm"]])[late, 2]
            assert .015 < np.ptp(hand) < .15, (name, side, np.ptp(hand))


def spread_of(name):
    """How far (degrees) out of straight down both bones of each arm point, seen from ahead, and how far (m) each hand is ahead of its shoulder."""
    P, W = clear.walk(D.B, *clear.laid_out(D.B, made(I.INSTEAD[name]))[1:])
    at, out = lambda bone: P[:, D.B.of[bone]], {}
    for side, sign in M.SIDES.items():
        upper, fore = at(side + "ForeArm") - at(side + "Arm"), at(side + "Hand") - at(side + "ForeArm")
        out[side] = *(np.degrees(np.arctan2(sign * bone[:, 0], -bone[:, 1])) for bone in (upper, fore)), (at(side + "Hand") - at(side + "Arm"))[:, 2]
    return out, W


def test_the_arms_of_who_walks_swing_along_the_body_and_not_out_from_it():
    for name in ("maleWalk", "walkFemale"):
        arms, W = spread_of(name)
        for side, (upper, fore, ahead) in arms.items():
            before, behind = ahead.argmax(), ahead.argmin()
            assert fore[before] < 5 and fore[before] < fore[behind], (name, side, "the hand comes inward ahead", fore.round())
            assert upper.max() < 34 and upper[behind] < upper.max() + .1, (name, side, upper.round())
        yaw = {bone: np.degrees(np.arctan2(*(W[:, D.B.of[bone]] @ D.B.world[D.B.of[bone]].T)[:, [0, 2], 2].T)) for bone in ("Hips", "Spine2")}
        assert np.ptp(yaw["Spine2"] - yaw["Hips"]) > 30 and np.corrcoef(yaw["Spine2"], yaw["Hips"])[0, 1] < -.6, (name, "the shoulders turn against the hips")


def test_short_arms_swing_farther_and_nearly_straight_and_others_as_they_did():
    """Beside broad hips a short arm with the same angles went half as far, turned in behind the edge of the shirt, and bowed out at the elbow: nobody saw it swing."""
    body, real = D.B, D.B.reach
    for manner in (named.MANS, named.WOMANS):
        assert named.as_far(body, manner) is manner and named.short_arms(body) == 0
        told = []
        for reach in (real, .275 * body.high):
            kept = body.__dict__.pop("strolls", None)
            body.reach = reach
            try:
                P, _ = clear.walk(body, *clear.laid_out(body, named.walking(body, manner))[1:])
            finally:
                body.reach = real
                body.__dict__.pop("strolls", None)
                if kept is not None:
                    body.strolls = kept
            for side, sign in M.SIDES.items():
                shoulder, elbow, hand = (P[:, body.of[side + bone]] for bone in ("Arm", "ForeArm", "Hand"))
                ahead = (hand - shoulder)[:, 2]
                bend = np.degrees(np.arccos(np.clip((M.unit(elbow - shoulder) * M.unit(hand - elbow)).sum(1), -1, 1)))
                i = ahead.argmax()
                told.append((ahead.max(), -ahead.min(), bend.mean(), np.degrees(np.arctan2(sign * (hand - elbow)[i, 0], -(hand - elbow)[i, 1]))))
        usual, short = np.array(told[:2]), np.array(told[2:])
        assert (short[:, 0] > usual[:, 0] + .05).all() and (short[:, 1] > usual[:, 1] + .02).all(), (usual.round(3), short.round(3))
        assert (short[:, 2] < usual[:, 2] - 2).all() and (short[:, 3] > usual[:, 3] + 2).all(), (usual.round(3), short.round(3))


def test_who_sets_off_falls_ahead_before_the_foot_leaves_and_who_stops_settles():
    tips = lambda W, bone="Spine2": np.degrees(np.arcsin(-(W[:, D.B.of[bone]] @ D.B.world[D.B.of[bone]].T)[:, 1, 2]))
    for name, walk, stands in ENDS:
        _, P, W = laid(name)
        if stands == 0:
            toes = P[:, D.B.of["LeftToeBase"]]
            leaves = int(np.argmax(np.linalg.norm(toes - toes[0], axis=1) > .01))
            assert (tips(W) - tips(W)[0])[:leaves].max() > 6, (name, tips(W).round(1))
            assert (P[:, 0] - P[0, 0])[leaves, 2] > .03, (name, "the hips are on their way")
        else:
            for share in (.70, .84):
                i = round(share * (len(P) - 1))
                chest = np.degrees(Rotation.from_matrix(W[i, D.B.of["Spine2"]] @ W[-1, D.B.of["Spine2"]].T).magnitude())
                assert np.linalg.norm(P[i, 0] - P[-1, 0]) > .02 and chest > 2.5, (name, share, np.linalg.norm(P[i, 0] - P[-1, 0]), chest)
            assert np.linalg.norm(P[-2] - P[-1], axis=1).max() < .003, (name, "it stands at the end")


def heel_and_toes(P, W, side):
    """How high over the floor the heel and the tip of the toes of one sole are, picture by picture."""
    high = []
    for bone, rear in ((side + "Foot", True), (side + "ToeBase", False)):
        own = D.B.points[D.B.strong == bone]
        own = own[own[:, 1] < own[:, 1].min() + .02]
        own = own[own[:, 2] < np.quantile(own[:, 2], .2)] if rear else own[own[:, 2] > np.quantile(own[:, 2], .8)]
        i = D.B.of[bone]
        placed = P[:, None, i] + np.einsum("tij,kj->tki", W[:, i] @ D.B.world[i].T, own - D.B.at(bone))
        high.append(placed[:, :, 1].min(1) - own[:, 1].min())
    return high


def test_who_sets_off_or_comes_to_rest_lifts_the_foot_lands_on_the_heel_and_never_floats():
    for (name, _, stands), lift in zip(ENDS, (.100, .144, .113, .158)):
        _, P, W = laid(name)
        soles = {side: heel_and_toes(P, W, side) for side in M.SIDES}
        assert np.min([q for both in soles.values() for q in both], axis=0).max() < .004, (name, "one sole carries at every moment")
        heel, toes = soles["Left"]
        peak = int(np.argmax(heel[:-8 if stands == 0 else None]))
        down = peak + int(np.argmax(heel[peak:] < .001))
        assert down > peak and toes[down] > .020, (name, "the heel comes first", toes[down])
        swung, other = soles["Left" if stands == 0 else "Right"]
        swung = swung[:down] if stands == 0 else swung
        assert swung.max() > lift, (name, "lifted clearly", swung.max())
        if stands == -1:   # (the foot that closes up comes in by its toes, and sets the heel down after them)
            last = int(np.argmax(swung)) + int(np.argmax(other[np.argmax(swung):] < .001))
            assert swung[last] > .008 and np.diff(swung[last:]).min() > -.012, (name, swung[last:last + 6])


def test_the_arms_of_who_sets_off_go_with_the_first_step():
    for name, _, stands in ENDS[:2]:
        _, P, W = laid(name)
        heel, _ = heel_and_toes(P, W, "Left")
        peak = int(np.argmax(heel[:-8]))
        leaves, lands = int(np.argmax(heel > .01)), peak + int(np.argmax(heel[peak:] < .001))
        left, right = ((P[:, D.B.of[side + "Hand"]] - P[:, D.B.of[side + "Arm"]])[:, 2] for side in M.SIDES)
        apart = right - left
        assert apart[lands] > .2 and apart[(leaves + lands) // 2 + 2] > .33 * apart[lands], (name, apart[leaves:lands + 1].round(3))
        assert max(np.abs(np.diff(row)).max() for row in (left, right)) < .042, (name, "and do not fly")


def test_the_hand_of_who_thanks_goes_up_close_along_the_body():
    P, _ = clear.walk(D.B, *clear.laid_out(D.B, made(I.INSTEAD["thankful"]))[1:])
    ahead = (P[:, D.B.of["RightHand"]] - P[:, D.B.of["RightArm"]])[:, 2]
    assert ahead.max() < .24, ("not held out as to shake hands", ahead.max())


def test_who_points_or_is_glad_lifts_the_shoulder_with_the_arm_and_turns_the_chest_far_enough():
    _, W = spread_of("pointing")
    yaw = {bone: np.degrees(np.arctan2(*(W[:, D.B.of[bone]] @ D.B.world[D.B.of[bone]].T)[:, [0, 2], 2].T)) for bone in ("Head", "Spine2")}
    shows = slice(int(1.5 * M.FPS), int(2.6 * M.FPS))
    assert np.abs(yaw["Spine2"][shows]).min() > 24 and np.abs(yaw["Head"] - yaw["Spine2"])[shows].max() < 36, (yaw["Spine2"][shows].round(), yaw["Head"][shows].round())
    for name in I.SHOULDERED:
        up, lifted, *_ = collars.measured(collars.Pose(D.B, made(I.INSTEAD[name])), "Right")
        high = np.degrees(lifted) > 75
        assert high.sum() > 5 and np.degrees(up)[high].min() > 8, (name, np.degrees(up)[high].round())


def test_the_thumb_lies_on_the_glass_at_most_moments():
    D.B.__dict__.pop("hung", None)
    clip = named.texting(D.B)
    hand, skin = clip["grips"]["Right"], grip.skin(D.B, "Right")
    near = np.array([((skin.posed(shape)[skin.of("Thumb3")] - hand.at) @ hand.turn)[:, 0].mean() for shape in clip["shape"]["Right"]])
    assert (near < named.PHONE[0] / 2).mean() > .7, near.round(3)


def test_who_is_glad_pumps_the_fists_up_and_down_twice():
    P, _ = clear.walk(D.B, *clear.laid_out(D.B, made(I.INSTEAD["happyGesture"]))[1:])
    for side in M.SIDES:
        high = P[:, D.B.of[side + "Hand"], 1] - P[:, D.B.of[side + "Arm"], 1]
        part = lambda a, z: high[int(a * M.FPS):int(z * M.FPS)]  # noqa: E731
        ups, downs = (part(.8, 1.4).max(), part(1.7, 2.05).max(), part(2.15, 2.5).max()), (part(1.4, 1.8).min(), part(1.95, 2.25).min())
        assert min(ups[0] - downs[0], ups[1] - downs[0], ups[1] - downs[1], ups[2] - downs[1]) > .02, (side, np.round(ups, 3), np.round(downs, 3))


def test_who_points_looks_there_till_the_arm_comes_down():
    clip = made(I.INSTEAD["pointing"])
    P, W = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
    way = M.unit(P[:, D.B.of["RightHand"]] - P[:, D.B.of["RightArm"]])
    face = W[:, D.B.of["Head"]] @ D.B.world[D.B.of["Head"]].T @ [0, 0, 1.0]
    out = way[:, 0] < -.8
    assert out.mean() > .25 and face[out][:, 0].max() < -.25, (out.mean(), face[out][:, 0].max())


TALKS = "talkConversation", "talkHandsForward", "talkArmSide"


def arms_of(name):
    """Of a movement: where all is, and of each side the way of the upper arm and of the forearm (out, up, ahead) and how high the hand is over the joint of the arm (pictures)."""
    P, W = clear.walk(D.B, *clear.laid_out(D.B, made(I.INSTEAD[name]))[1:])
    at = lambda bone: P[:, D.B.of[bone]]  # noqa: E731
    return P, W, {side: (M.unit(at(side + "ForeArm") - at(side + "Arm")) * [k, 1, 1], M.unit(at(side + "Hand") - at(side + "ForeArm")) * [k, 1, 1], at(side + "Hand")[:, 1] - at(side + "Arm")[:, 1]) for side, k in M.SIDES.items()}


def beats(high, least=.05):
    """The pictures where a hand is at the top of a beat: higher than `least` over where it sinks to on both sides of it."""
    tops = [i for i in range(1, len(high) - 1) if high[i] >= high[i - 1] and high[i] > high[i + 1]]
    return [i for i in tops if all(high[i] - part[:(np.argmax(part > high[i]) or len(part))].min() > least for part in (high[i::-1], high[i:]))]


def test_who_talks_goes_round_from_standing_to_standing():
    for name in TALKS:
        P, _, arms = arms_of(name)
        assert np.abs(P[0] - P[-1]).max() < .006, (name, np.abs(P[0] - P[-1]).max())
        for side, (_, fore, _) in arms.items():
            assert max(fore[0, 1], fore[-1, 1]) < -.9, (name, side, fore[0], fore[-1])


def test_who_talks_keeps_the_elbows_near_and_points_no_forearm_at_who_looks_on():
    for name in TALKS:
        _, _, arms = arms_of(name)
        for side, (upper, fore, high) in arms.items():
            tops = beats(high)
            assert tops or (name, side) == ("talkArmSide", "Left"), (name, side)
            for i in tops:
                bent = np.degrees(np.arccos(np.clip(upper[i] @ fore[i], -1, 1)))
                assert upper[i, 1] < -.7 and 60 < bent < 120, (name, side, i, upper[i].round(2), round(bent))
                assert fore[i, 2] < .86 and fore[i, 0] > .35, (name, side, i, fore[i].round(2))


def test_one_hand_leads_and_the_other_answers_later_and_lower():
    for name, count in (("talkConversation", 3), ("talkHandsForward", 2)):
        _, _, arms = arms_of(name)
        right, left = (beats(arms[side][2], .03) for side in ("Right", "Left"))
        assert min(len(right), len(left)) >= count - 1, (name, right, left)
        for first, other in ((right[0], min(i for i in left if i > right[0])), (right[-1], min(i for i in left if i > right[-1]))):
            assert .08 * M.FPS < other - first < 1.5 * M.FPS and arms["Right"][2][first] - arms["Left"][2][other] > .02, (name, first, other)
        tops = [arms["Right"][2][i] for i in right]
        assert np.ptp(tops) > .03, (name, "all beats are as big", np.round(tops, 3))


def test_what_is_shown_at_the_side_is_between_waist_and_chest_and_the_eyes_go_there_and_come_back():
    clip = made(I.INSTEAD["talkArmSide"])
    P, W, arms = arms_of("talkArmSide")
    high = arms["Right"][2]; shown_ = high > high.max() - .15
    assert high.max() < .02 and shown_.mean() > .25, (high.max(), shown_.mean())
    assert (P[shown_, D.B.of["RightHand"], 1] > P[shown_, D.B.of["Hips"], 1]).all()
    eyes = np.asarray(clip["face"]["eyeLookOutRight"]); face = (W[:, D.B.of["Head"]] @ D.B.world[D.B.of["Head"]].T)[:, :, 2]
    gone = int(np.argmax(eyes > .3)); head = int(np.argmax(face[:, 0] < -.3)); hand = int(np.argmax(shown_))
    assert 0 < gone < head < hand, (gone, head, hand)
    assert abs(face[int(.6 * len(face)), 0]) < .2 and shown_[int(.55 * len(face))], "asks with the eyes while the hand is still there"


def test_no_two_cheers_of_who_is_glad_are_alike():
    _, _, arms = arms_of("happyGesture")
    first, second = (slice(int(a * M.FPS), int(z * M.FPS)) for a, z in ((.85, 1.15), (1.8, 2.15)))
    right, left = arms["Right"][2], arms["Left"][2]
    assert right[first].max() > .25 and min(left[first].max(), left[second].max()) > .08, (right[first].max(), left[first].max(), left[second].max())
    assert right[first].max() - left[first].max() > .08 and left[second].max() - right[second].max() > .05, (right[second].max(), left[second].max())
    assert right[first].max() - right[second].max() > .12


def test_the_hand_that_takes_a_sheet_holds_it_all_the_way():
    clip = made(I.INSTEAD["officePapers"])
    P, _, arms = arms_of("officePapers")
    half = np.array(moods.SHEET) / 2; tips = P[:, [D.B.of["RightHand" + finger + "3"] for finger in ("Thumb", "Index", "Middle")]]
    off = []
    for j in (1, 2, 3):
        track = np.asarray(clip["props"][f"sheet {j}"]["track"], float)[:, -7:]
        own = np.einsum("tji,tkj->tki", Rotation.from_quat(track[:, 3:]).as_matrix(), tips - track[:, None, :3])
        off.append(np.linalg.norm(np.maximum(np.abs(own) - half, 0), axis=2))
    near = np.min(off, axis=0)
    assert np.quantile(near.max(1), .9) < .042, np.round(np.quantile(near.max(1), (.5, .9, 1)), 3)
    assert all(upper[:, 1].max() < -.45 for upper, _, _ in arms.values()), [upper[:, 1].max() for upper, _, _ in arms.values()]


def stands(P):
    """How far (m, to the left) the hips are off the middle between both feet."""
    return P[:, D.B.of["Hips"], 0] - (P[:, D.B.of["LeftFoot"], 0] + P[:, D.B.of["RightFoot"], 0]) / 2


def test_who_talks_or_is_glad_stands_on_one_leg_and_then_on_the_other():
    for name in (*TALKS, "happyGesture", "officePapers"):
        P, _, _ = arms_of(name)
        off = stands(P); bound = .018 if name in TALKS[:2] + ("happyGesture",) else 0
        assert off.min() < -.02 and (off.max() > bound or name == "talkArmSide"), (name, off.min(), off.max())


def test_no_sole_turns_on_the_floor():
    """A foot that swivels while it stands slides, whatever weight is on it: it is lifted for that, or it stays."""
    for name in (every for every in HERE if "speed" not in made(every)):
        clip = made(name)
        P, W = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
        for side in M.SIDES:
            foot = W[:, D.B.of[side + "Foot"]] @ D.B.world[D.B.of[side + "Foot"]].T
            turn = np.degrees(np.unwrap(np.arctan2(foot[:, 0, 2], foot[:, 2, 2])))
            high = P[:, D.B.of[side + "Foot"], 1]
            stands_ = high < high.min() + .004
            assert np.ptp(turn[stands_]) < 2, (name, side, np.ptp(turn[stands_]))


def test_who_shows_something_leans_to_it_and_the_arm_goes_on():
    P, _, arms = arms_of("talkArmSide")
    many = len(P); shown_ = slice(int(.28 * many), int(.62 * many))
    assert stands(P)[int(.45 * many)] < -.04, "the weight is on the other side"
    step = np.linalg.norm(np.diff(P[:, D.B.of["RightHand"]] - P[:, D.B.of["RightArm"]], axis=0), axis=1)[shown_] * M.FPS
    assert np.median(step) > .04, ("a tray", step.round(3))


def test_the_hand_that_follows_is_lower_and_as_open():
    clip = made(I.INSTEAD["talkHandsForward"])
    _, _, arms = arms_of("talkHandsForward")
    big = int(np.argmax(arms["Right"][2]))
    assert (arms["Right"][2] - arms["Left"][2])[big:big + 8].min() > .02, "a mirrored shrug"
    i = int(.39 * len(clip["times"]))
    for side in M.SIDES:   # (how far the middle finger is closed)
        turns = [Rotation.from_quat(np.asarray(clip["turns"][f"{side}HandMiddle{j}"], float)[i]).as_matrix() for j in (2, 3)]
        rest = [D.B.turn[D.B.of[f"{side}HandMiddle{j}"]] for j in (2, 3)]
        assert sum(np.degrees(Rotation.from_matrix(r.T @ t).magnitude()) for r, t in zip(rest, turns)) < 60, (side, "a claw")


def test_fingers_behind_a_sheet_are_spread_and_far_in_and_the_sheet_is_no_board():
    b = D.B; wide, _, long = np.array(moods.SHEET) / 2
    made(I.INSTEAD["officePapers"])
    grips = [one for key, one in b.serves.items() if key[0] == "by its edge" and key[-1] == "Right"]
    for g in grips:
        skin = grip.skin(b, "Right"); on = (skin.posed(g.shape) - g.at) @ g.turn
        tips = np.array([on[skin.of(finger + "3")].mean(0) for finger in grip.FINGERS])
        assert (wide - np.abs(tips[:, 0])).max() > .05 and np.linalg.norm(np.diff(tips[:, [0, 2]], axis=0), axis=1).min() > .014, tips.round(3)
    assert grips
    points = np.concatenate([np.asarray(piece["points"]) for piece in moods.written(1)])
    low, high = points[points[:, 2] > .01], points[points[:, 2] < -.9 * long]
    assert np.abs(low[:, 1]).max() < .002 and high[:, 1].max() < -.01


def test_the_thumb_stays_close_to_the_glass_and_comes_down_on_it():
    D.B.__dict__.pop("hung", None)
    clip = named.texting(D.B)
    hand, skin = clip["grips"]["Right"], grip.skin(D.B, "Right")
    tip, shapes = skin.of("Thumb3"), clip["shape"]["Right"]
    off = np.array([hand.far(skin.posed(shape))[tip].min() for shape in shapes])
    down = [off[round(a * M.FPS)] for a in clip["tapped"]["Right"]]
    assert max(down) < .002 and off.max() < .016, (np.round(down, 3), off.max())
    for a in clip["tapped"]["Right"][1:]:   # (each letter is a stroke of its own)
        assert off[round((a - .18) * M.FPS):round(a * M.FPS)].max() > off[round(a * M.FPS)] + .002, a


def test_what_is_written_on_a_sheet_is_on_the_side_of_who_reads_it():
    clip = made(I.INSTEAD["officePapers"])
    _, W = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
    for one in clip["props"].values():
        paper = one["pieces"][0]["color"]
        white, ink = (np.concatenate([np.asarray(piece["points"], float) for piece in one["pieces"] if (piece["color"] == paper) == is_paper]) for is_paper in (True, False))
        along = np.unique(white[:, 2].round(4))
        middle = [white[abs(white[:, 2] - z) < 1e-3, 1].mean() for z in along]   # (it is no board: its middle is told along it)
        assert (ink[:, 1] - np.interp(ink[:, 2], along, middle)).min() > 0
        faces = Rotation.from_quat(np.asarray(one["track"], float)[:, -4:]).as_matrix()[:, :, 1]
        assert faces[:, 2].max() < -.3, "the page looks back to the reader"


def test_the_head_follows_the_sheet_that_goes_aside():
    clip = made(I.INSTEAD["officePapers"])
    _, W = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
    head = W[:, D.B.of["Head"]] @ D.B.world[D.B.of["Head"]].T
    yaw = np.degrees(np.arctan2(head[:, 0, 2], head[:, 2, 2]))
    at = lambda seconds: yaw[int(seconds * M.FPS)]
    for j in range(3):
        assert at(2.2 * j + .95) < at(2.2 * j + 1.9) - 5, (j, at(2.2 * j + .95), at(2.2 * j + 1.9))


def test_two_hands_that_talk_are_no_mirror_and_no_wrist_is_bent_back():
    for name in TALKS[:2]:
        P, _, arms = arms_of(name)
        for share in (.26, .39, .52, .78):
            i = int(share * (len(P) - 1))
            left, right = (arms[side][1][i] for side in ("Left", "Right"))
            assert np.linalg.norm(left * (-1, 1, 1) - right) > .18 if min(left[1], right[1]) > -.6 else True, (name, share, left, right)
        for side in M.SIDES:
            fore, hand = (M.unit(P[:, D.B.of[side + below]] - P[:, D.B.of[side + above]]) for above, below in (("ForeArm", "Hand"), ("Hand", "HandMiddle1")))
            assert np.degrees(np.arccos(np.clip((fore * hand).sum(1), -1, 1))).max() < 30, (name, side)
            out = np.degrees(np.arccos(np.clip(-arms[side][0][:, 1], -1, 1)))
            assert np.ptp(out) > 8, (name, side, "the elbow is glued to the ribs")


def test_the_fists_of_who_is_glad_are_shut():
    """Every finger ends on the palm, and the thumb lies over the first two, outside."""
    for side in M.SIDES:
        skin, shape = grip.skin(D.B, side), moods.fist(D.B, side)
        p = skin.posed(shape)
        palm = p[skin.of("") & (skin.normals[:, 1] > 0)]
        for finger in grip.FINGERS:
            end = p[skin.of(finger + "3")]
            near = np.linalg.norm(end[:, None] - palm[None], axis=2).min()
            assert near < .006, (side, finger, near)
        thumb = p[skin.of("Thumb3")].mean(0)
        first, second, third = (p[skin.of(finger + "2")] for finger in grip.FINGERS[:3])
        assert thumb[1] > second[:, 1].mean() and abs(thumb[2] - second[:, 2].mean()) < abs(thumb[2] - third[:, 2].mean()) + .004, (side, thumb)


if __name__ == "__main__":
    run_all(globals(), "what takes the place of a recording")
