"""Our movement for a recording that does not read as its name (`tools/toon_instead.py`): every one of them is there and can be made: `python tests/test_toon_instead.py`."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_walk as D  # noqa: E402
import toon_clear as clear  # noqa: E402
import toon_instead as I  # noqa: E402
import toon_moods as moods  # noqa: E402
import toon_moves as M  # noqa: E402
import toon_named as named  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_outing import eyes_of  # noqa: E402

DONE = {}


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


def test_every_one_can_be_made():
    for ours in dict.fromkeys(I.INSTEAD.values()):
        clip = made(ours)
        many = len(clip["times"])
        assert many > 30 and len(clip["hips"]) == many, ours
        for bone, keys in clip["turns"].items():
            keys = np.asarray(keys, float)
            assert keys.shape == (many, 4) and np.abs(np.linalg.norm(keys, axis=1) - 1).max() < 1e-3, (ours, bone)


def test_all_have_their_feet_in_the_same_places_and_all_have_a_face():
    feet = {side: D.B.stand(side + "Foot") for side in M.SIDES}
    for ours in dict.fromkeys(I.INSTEAD.values()):
        clip = made(ours)
        P, _ = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
        for side in M.SIDES if "speed" not in clip else ():  # (who sits has sat down from there; who walks goes on)
            assert np.linalg.norm(P[:, D.B.of[side + "Foot"]] - feet[side], axis=1).max() < .004, (ours, side)
        face = clip["face"]
        assert all(len(line) == len(clip["times"]) for line in face.values()) and (ours == I.INSTEAD["shakeNo"] or min(face["mouthSmileLeft"]) > .1), ours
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


def test_who_points_looks_there_till_the_arm_comes_down():
    clip = made(I.INSTEAD["pointing"])
    P, W = clear.walk(D.B, *clear.laid_out(D.B, clip)[1:])
    way = M.unit(P[:, D.B.of["RightHand"]] - P[:, D.B.of["RightArm"]])
    face = W[:, D.B.of["Head"]] @ D.B.world[D.B.of["Head"]].T @ [0, 0, 1.0]
    out = way[:, 0] < -.8
    assert out.mean() > .25 and face[out][:, 0].max() < -.25, (out.mean(), face[out][:, 0].max())


if __name__ == "__main__":
    run_all(globals(), "what takes the place of a recording")
