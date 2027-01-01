"""At home with doors and tools: the hand is on what it uses for as long as it uses it, doors turn round their hinge, tools stay where they belong, what goes round for ever has no seam: `python tests/test_toon_house.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as M  # noqa: E402
import toon_house as H  # noqa: E402
import toon_shop as S  # noqa: E402
import toon_sure as sure  # noqa: E402
from toon_dressed import run_all  # noqa: E402

DONE = {}


def chosen(ways, make, sides, a, z, few=3):
    """The ways looked at quickly, two of the best made: enough to try."""
    how = S.HOW[5]; quick = [(make(*w, how, True), w) for w in ways]; near = sorted(range(len(ways)), key=lambda i: max(quick[i][0]["missed"].values()) + max(S.bent(quick[i][0], s, a, z) for s in sides))[:: max(1, len(ways) // 6)][:4]
    return min((make(*ways[i], how) for i in near), key=lambda c: max(c["missed"].values()) + 3 * max(c["leans"]))


H.chosen = chosen


def made(name):
    if name not in DONE:
        DONE[name] = H.HOUSE[name](M.BODY)
    return DONE[name]


def track(c, thing):
    q = np.array(c["props"][thing]["track"], float); return q[:, :3], Rotation.from_quat(q[:, 3:]).as_matrix()


def between(c, a, z):
    return slice(int(round(c["marks"][a] * 30)), int(round(c["marks"][z] * 30)) + 1)


def test_the_finger_goes_in_with_the_button_and_no_further():
    c = made("parleRingBell"); p, _ = track(c, "button"); assert c["missed"]["on the button"] < 1.5, c["missed"]
    assert abs(np.ptp(p[:, 2]) - H.PRESS) < .0004 and abs(p[-1, 2] - p[0, 2]) < 1e-4  # it goes in and comes out


def test_three_knocks_and_away_from_the_door_between_them():
    c = made("parleKnock"); assert max(v for k, v in c["missed"].items() if k.startswith("knock")) < 1.5, c["missed"]
    at = H.foremost(M.BODY, ["Index", "Middle"], [0, 0, -1.0]); p, F = c["at"]["Right"]; z = np.array([(p[i] + F[i] @ at(c, "Right", i))[2] for i in range(70)]); hit = [int(round(c["met"][f"knock {i}"][0] * 30)) for i in (1, 2, 3)]
    for a, b in zip(hit, hit[1:]):
        assert z[a:b].min() < min(z[a], z[b]) - .035


def test_the_door_turns_round_its_hinge_with_the_hand_on_it():
    c = made("parleOpenFridge"); p, R = track(c, "door"); q, _ = track(c, "handle"); assert np.ptp(p, axis=0).max() < 1e-4 and np.ptp(np.linalg.norm(q - p, axis=1)) < 1e-3
    turned = np.degrees(np.arctan2(R[:, 0, 2], R[:, 2, 2])); assert 70 < turned.max() < 90 and abs(turned[0]) + abs(turned[-1]) < .1 and np.diff(turned).max() < 5 and c["missed"]["hand on the handle"] < 2, (turned.max(), c["missed"])


def test_the_drawer_comes_out_and_goes_in():
    c = made("parleOpenDrawer"); p, _ = track(c, "machine"); assert abs(np.ptp(p[:, 2]) - H.OUT) < .004 and np.ptp(p[:, :2], axis=0).max() < 1e-4 and np.linalg.norm(p[0] - p[-1]) < 1e-4 and c["missed"]["hand on the handle"] < 1.5, c["missed"]
    hips = np.array(c["hips"]); assert hips[:, 2].min() < hips[0, 2] - .008  # one bends to it, the hips going back


def test_the_cloth_stays_on_the_counter_under_the_hand():
    c = made("parleWipeTable"); p, R = track(c, "cloth"); assert np.ptp(p[:, 1]) < 1e-4 and np.ptp(p[:, 0]) > .15 and np.ptp(p[:, 2]) > .10 and R[:, 1, 1].min() > .9999 and c["missed"]["hand on the cloth"] < 1.5, c["missed"]


def test_the_spoon_goes_round_in_the_pot_and_not_through_it():
    c = made("parleStirPot"); q, R = track(c, "spoon"); at, _ = track(c, "soup"); u = np.linspace(.03, H.POT[1], 8)
    for y in u:  # wherever it is below the rim it is inside the wall
        along = (at[0, 1] + y - q[:, 1]) / R[:, 1, 1]; x = q + R[:, :, 1] * along[:, None]; assert np.hypot(*(x - at[0])[:, [0, 2]].T).max() < H.POT[0] + .001, y
    i = between(c, "loop", "round"); a = np.unwrap(np.arctan2(*(q[i] - q[i].mean(0))[:, [2, 0]].T)); assert abs(abs(a[-1] - a[0]) - 8 * np.pi) < .4 and c["missed"]["hand on the spoon"] < 2


def test_the_blade_stays_off_the_other_hand_and_stops_at_the_board():
    c = made("parleChop"); q, R = track(c, "knife"); n = len(q); hand = c["at"]["Left"][0]; edge = np.array([[0, H.KNIFE[1] / 2 + s * H.KNIFE[2], z] for s in np.linspace(.05, 1, 12) for z in (-.012, H.KNIFE[3] - .012)]); blade = np.einsum("tij,kj->tki", R, edge) + q[:, None]
    import toon_grip as grip
    s = grip.skin(M.BODY, "Left"); skin = s.posed(c["shape"]["Left"][0]); far = min(float(np.linalg.norm((skin @ c["at"]["Left"][1][i].T + hand[i])[:, None] - blade[i][None], axis=2).min()) for i in range(0, n, 6)); assert far > .012, far
    top = H.KITCHEN + H.BOARD; low = blade[:, :, 1].min(1); assert low.min() > top - .012 and sum((low[1:-1] < low[:-2]) & (low[1:-1] <= low[2:]) & (low[1:-1] < top + .02)) >= 6, (low.min() - top)


def test_slices_fall_one_after_the_other_and_lie_on_the_board():
    c = made("parleChop"); top = H.KITCHEN + H.BOARD; when = []
    for k in [k for k in c["props"] if k.startswith("slice")]:
        q, R = track(c, k); moved = np.linalg.norm(q - q[0], axis=1); when.append(int((moved > .004).argmax())); p = np.concatenate([np.array(x["points"]) for x in c["props"][k]["pieces"]]) @ R[-1].T + q[-1]; assert -.002 < p[:, 1].min() - top < .02, (k, p[:, 1].min() - top)
    assert len(when) == 6 and (np.diff(when) > 5).all(), when


def test_both_hands_stay_on_the_broom_and_the_broom_on_the_floor():
    c = made("parleSweep"); q, R = track(c, "broom"); assert max(c["missed"].values()) < 4 and -.001 < q[:, 1].min() < .001 and np.ptp(q[:, 0]) > .42, c["missed"]
    i = between(c, "loop", "round"); v = np.gradient(q[i, 0]); assert q[i, 1][v < -.004].mean() > q[i, 1][v > .004].mean() + .01  # it is lifted on its way back


def test_the_can_runs_over_the_earth_only():
    c = made("parleWaterPlant"); q, R = track(c, "can_"); earth = track(c, "plant")[0][0]; mouth = q + R @ H.ROSE; i = between(c, "run", "dry"); assert np.hypot(*(mouth[i] - earth)[:, [0, 2]].T).max() < .075, np.hypot(*(mouth[i] - earth)[:, [0, 2]].T).max()
    level = R[:, 1, 2] * -1; assert level[i].min() > .25 and level[0] < .35  # its nose is down while it runs
    for k in [k for k in c["props"] if k.startswith("drop")]:
        p = track(c, k)[0]; out = p[:, 1] > earth[1] + .01; assert not out[:int(c["marks"]["run"] * 30) - 3].any() and not out[-15:].any()


def wrist(c, side, a=None, z=None):
    return np.degrees(np.linalg.norm(c["wrist"][side][between(c, a, z) if a else slice(None)], axis=1)).max()


def place(c, bone):
    return np.asarray(c["places"][bone])


def test_a_fist_goes_wholly_round_what_it_holds():
    import toon_grip as grip
    for side in ("Right", "Left"):
        g = H.fist(M.BODY, H.STAFF, side, .2); s = grip.skin(M.BODY, side); q = (s.posed(g.shape) - g.at) @ g.turn; far = np.hypot(q[:, 0], q[:, 2]) - H.STAFF; assert far.min() > -.003, far.min()
        for f in grip.FINGERS:
            on = s.of(f) & (far < .012); assert far[s.of(f)].min() < .0025 and np.ptp(np.unwrap(np.sort(np.arctan2(q[on, 0], q[on, 2])))) > 1.6, (side, f)  # it bends round it and does not lie along it


def test_the_upper_hand_on_the_broom_is_below_the_chin():
    c = made("parleSweep"); b = M.BODY; top = c["at"]["Left"][0][:, 1]; low = c["at"]["Right"][0][:, 1]; assert top.max() < b.high - .05 and (top > low + .05).all() and place(c, "LeftForeArm")[:, 1].max() < b.high, (top.max() - b.high)
    assert max(wrist(c, s) for s in H.SIDES) < 45


def test_who_opens_the_fridge_steps_back_and_the_arm_stays_an_arm():
    c = made("parleOpenFridge"); foot = place(c, "RightFoot")[:, 2]; assert foot[0] - foot.min() > .15 and abs(foot[0] - foot[-1]) < .004
    i = between(c, "touch", "off"); u, f = (place(c, a)[i] - place(c, z)[i] for a, z in (("RightForeArm", "RightArm"), ("RightHand", "RightForeArm"))); bend = np.degrees(np.arccos((u * f).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(f, axis=1))); assert bend.max() < 118 and wrist(c, "Right", "touch", "off") < 45, bend.max()


def test_the_pelvis_hardly_tips_to_the_drawer():
    c = made("parleOpenDrawer"); up = np.asarray(c["world"]["Hips"]) @ M.BODY.world[M.BODY.of["Hips"]].T; assert np.degrees(np.arccos(up[:, 1, 1])).max() < 16 and wrist(c, "Right", "touch", "off") < 45


def test_the_knife_is_lifted_between_cuts():
    c = made("parleChop"); q, R = track(c, "knife"); tip = (q + R[:, :, 1] * .12)[:, 1]; hit = [int(round((c["marks"]["go"] + .5 * (i + .55)) * 30)) for i in range(6)]
    assert all(tip[a:z].max() - max(tip[a], tip[z]) > .045 for a, z in zip(hit, hit[1:]))


def test_the_spout_is_above_the_leaves():
    c = made("parleWaterPlant"); q, R = track(c, "can_"); mouth = q + R @ H.ROSE; tall = max(np.array(x["points"])[:, 1].max() for x in H.plant()) + track(c, "plant")[0][0, 1]; assert mouth[between(c, "run", "dry"), 1].min() > tall


def test_the_other_arm_lives():
    for name in ("parleRingBell", "parleKnock", "parleStirPot", "parleWipeTable"):
        p = place(made(name), "LeftHand"); assert np.linalg.norm(p - p[0], axis=1).max() > .08, name
    c = made("parleRingBell"); up = np.asarray(c["world"]["Head"]) @ M.BODY.world[M.BODY.of["Head"]].T; assert np.ptp(np.degrees(np.arctan2(up[:, 0, 1], up[:, 1, 1]))) > 10  # an ear to the door


def test_what_goes_round_for_ever_has_no_seam():
    for name in ("parleWipeTable", "parleStirPot", "parleSweep"):
        c = made(name); i = between(c, "loop", "round"); assert c["seam"] < 1.0, (name, c["seam"])
        for q in c["turns"].values():
            q = np.array(q); assert abs(abs(q[i.start] @ q[i.stop - 1]) - 1) < 1e-4
        assert np.allclose(np.array(c["hips"])[i.start], np.array(c["hips"])[i.stop - 1], atol=1e-4)


def test_all_fingers_of_a_fist_bend_alike_and_the_thumb_closes_it():
    import toon_grip as grip
    from scipy.spatial import cKDTree
    for radius, slant in ((H.STAFF, .2), (.007, 0.0), (H.KNIFE[0], .45)):
        g = H.fist(M.BODY, radius, "Right", slant); s = grip.skin(M.BODY, "Right"); v = g.shape; near = v[:12].reshape(4, 3); assert np.abs(np.diff(near[:, :2], axis=0)).max() < .6 and near[:, :2].sum(1).min() > .6, near.round(2)  # none straight beside closed ones
        p = s.posed(v); assert cKDTree(p[~s.of("Thumb")]).query(p[s.of("Thumb3")])[0].min() < .006 and p[s.of("Thumb3")][:, 1].max() > g.at[1] + radius, v[12:17].round(2)  # it goes over the bar, not beside it, and comes down on the fingers
        w, _ = H.loosed(M.BODY, g); u = ((v - w)[:12] / np.where(abs(v[:12] - [.12, .22, .10] * 4) > .1, v[:12] - np.array([.12, .22, .10] * 4), np.nan)); assert np.nanmax(u) - np.nanmin(u) < .01  # they open together


def bowed(c):
    """How far the trunk leans forward (degrees), one a picture."""
    up = np.asarray(c["world"]["Spine2"]) @ M.BODY.world[M.BODY.of["Spine2"]].T; return np.degrees(np.arctan2(up[:, 2, 1], up[:, 1, 1]))


def test_who_has_opened_a_thing_looks_into_it():
    for name, least in (("parleOpenFridge", 7), ("parleOpenDrawer", 3)):
        c = made(name); x = bowed(c)[between(c, "open", "close")]; assert np.ptp(x) > least, (name, np.ptp(x))


def test_the_palm_is_over_the_knife_and_the_elbow_low():
    c = made("parleChop"); p, F = c["at"]["Right"]; assert F[:, 1, 1].max() < -.25, F[:, 1, 1].max()  # the palm looks down
    S, E = place(c, "RightArm"), place(c, "RightForeArm"); assert (E[:, 1] < S[:, 1] - .05).all() and wrist(c, "Right") < 40, (S - E)[:, 1].min()


def lowest(c, side, i):
    import toon_grip as grip
    p, F = c["at"][side]; return float((grip.skin(M.BODY, side).posed(c["shape"][side][i]) @ F[i].T + p[i])[:, 1].min())


def test_the_hand_that_leans_on_something_is_really_on_it():
    for name, top, a, z in (("parleOpenDrawer", H.LOW + .105, "pull", "shut"), ("parleStirPot", H.KITCHEN, "loop", "round"), ("parleWipeTable", S.TOP, "loop", "round")):
        c = made(name); c["at"]["Left"] = S.hand_at(M.BODY, c, "Left"); i = between(c, a, z); far = [lowest(c, "Left", k) - top for k in range(i.start, i.stop, 8)]; assert max(map(abs, far)) < .008, (name, far)
        F = c["at"]["Left"][1][i]; assert np.degrees(np.arccos(-F[:, 1, 1])).max() < 35, (name, np.degrees(np.arccos(-F[:, 1, 1])).max())  # the palm, not its edge or the ends of its fingers


def test_hips_and_knees_go_down_to_the_drawer():
    c = made("parleOpenDrawer"); hips = np.array(c["hips"]); assert hips[0, 1] - hips[between(c, "touch", "shut"), 1].max() > .025


def test_who_sweeps_steps_with_the_strokes():
    c = made("parleSweep"); i = between(c, "loop", "round")
    for s in H.SIDES:
        q = place(c, s + "Foot")[:, [0, 2]]; assert np.linalg.norm(q - q[0], axis=1).max() > .10 and np.linalg.norm(q[i.start] - q[i.stop - 1]) < .002, s


def test_the_trunk_works_along():
    assert np.ptp(np.array(made("parleSweep")["hips"])[:, 0]) > .08  # from foot to foot
    c = made("parleChop"); x = bowed(c); hit = [int(round((c["marks"]["go"] + .5 * (i + .55)) * 30)) for i in range(6)]; assert all(np.ptp(x[a:z]) > .5 for a, z in zip(hit, hit[1:]))
    c = made("parleWaterPlant"); x = bowed(c); assert x[between(c, "run", "dry")].mean() > x[0] + 5


def test_the_button_is_never_swallowed_by_its_plate():
    c = made("parleRingBell"); button = track(c, "button")[0][:, 2]; assert button.max() + .004 < track(c, "wall")[0][0, 2]


def test_the_left_hand_has_a_place_to_be():
    for name, top, a, z in (("parleStirPot", H.KITCHEN, "loop", "round"), ("parleOpenDrawer", H.LOW + .105, "open", "close")):
        p = place(made(name), "LeftHand")[between(made(name), a, z)]; assert np.ptp(p, axis=0).max() < .012 and 0 < (p[:, 1] - top).min() < .09, (name, p[0] - [0, top, 0])


def test_the_things_are_known_to_the_measure():
    for name, thing in (("parleStirPot", "spoon"), ("parleChop", "knife"), ("parleWaterPlant", "can_")):
        assert thing in sure.FAR and made(name)["props"][thing]["held"]


def test_who_sweeps_stands_up_and_the_stick_ends_below_the_chin():
    c = made("parleSweep"); q, T = track(c, "broom"); tall = max(np.array(x["points"])[:, 1].max() for x in c["props"]["broom"]["pieces"]); end = (q + T[:, :, 1] * tall)[:, 1]; assert bowed(c).max() < 22 and end.max() < M.BODY.high + .02, (bowed(c).max(), end.max() - M.BODY.high)


def test_a_hand_goes_home_from_a_counter_beside_the_trunk():
    for name, side in (("parleWipeTable", "Right"), ("parleStirPot", "Right"), ("parleWipeTable", "Left"), ("parleOpenDrawer", "Left")):
        c = made(name); n = len(c["times"]); i = slice(int((c["marks"]["off"] if side == "Right" else n / 30 - 1.35) * 30) + 3, n); u = (place(c, side + "ForeArm") - place(c, side + "Arm"))[i] / M.BODY.arm[side][0]; out = np.degrees(np.arcsin(np.clip(H.SIDES[side] * u[:, 0], -1, 1))); assert out.max() < 50, (name, side, out.max())
        assert np.degrees(np.linalg.norm(c["wrist"][side][i], axis=1)).max() < 60, (name, side, np.degrees(np.linalg.norm(c["wrist"][side][i], axis=1)).max())


def test_the_spoon_is_taken_and_left_at_its_upper_end():
    c = made("parleStirPot"); q, T = track(c, "spoon"); [(a, z, _)] = c["props"]["spoon"]["held"]
    for i in (int(a * 30), int(z * 30)):
        p, F = c["at"]["Right"]; far = (p[i] + F[i] @ [.08, .02, 0] - q[i]) @ T[i, :, 1]; assert far > .23, far


def test_a_hand_comes_open_and_closes_when_it_is_there():
    for name, thing in (("parleOpenFridge", "handle"), ("parleOpenDrawer", "handle"), ("parleStirPot", "spoon")):
        c = made(name); T = c["marks"]; v = np.asarray(c["shape"]["Right"])[:, :12].reshape(-1, 4, 3).sum(2); at = lambda x: int(round(x * 30)); before, held, after = v[at(T["touch"] - .12)], v[at(T["touch"] + .20)], v[at(T["off"] + .12)]
        assert max(before.max(), after.max()) < .55 * held[:3].min() and (held[:3] > before[:3] + .5).all() and (held[:3] > after[:3] + .5).all(), (name, before.round(2), held.round(2), after.round(2))
        p, F = c["at"]["Right"]; q, R = track(c, thing); i, j = at(T["touch"] - .2), at(T["touch"] + .1); spot = F[j].T @ (q[j] - p[j]); far = p[i] + F[i] @ spot - q[i]; along = R[i][:, 0 if name == "parleOpenDrawer" else 1]; assert np.linalg.norm(far - (far @ along) * along) > .025, (name, far)


def test_the_spoon_lies_still_unless_it_is_held():
    c = made("parleStirPot"); q, _ = track(c, "spoon"); T = c["marks"]; a, z = int(T["touch"] * 30), int(round(T["off"] * 30)); assert np.linalg.norm(q[:a + 2] - q[0], axis=1).max() < .002 and np.linalg.norm(q[z:] - q[-1], axis=1).max() < .002


def test_the_hand_that_holds_what_is_cut_comes_nearer_to_the_knife():
    c = made("parleChop"); x = c["at"]["Left"][0]; i = [int(round((c["marks"]["go"] + .5 * (k + .55)) * 30)) for k in range(6)]; assert .015 < np.linalg.norm(x[i[-1]] - x[i[0]]) < .05 and all(np.linalg.norm(x[b] - x[a]) > .002 for a, b in zip(i, i[1:]))


def test_the_trunk_goes_the_way_of_the_cloth():
    c = made("parleWipeTable"); i = between(c, "loop", "round"); x = track(c, "cloth")[0][i, 0]; assert np.ptp(x) > .26 and np.corrcoef(x, place(c, "RightArm")[i, 0])[0, 1] > .6 and np.ptp(place(c, "RightArm")[i, 0]) > .05


def test_the_bristles_stay_a_shoe_before_the_feet():
    c = made("parleSweep"); b = M.BODY; q, _ = track(c, "broom"); toe = float(b.points[b.points[:, 1] < .10][:, 2].max()) - b.at("RightFoot")[2]; front = np.max([place(c, s + "Foot")[:, 2] for s in H.SIDES], axis=0) + toe; assert (q[:, 2] - .035 - front).min() > .05, (q[:, 2] - .035 - front).min()


def test_the_arm_without_work_stays_calm_beside_the_can_and_the_trunk_knocks_along():
    p = place(made("parleWaterPlant"), "LeftHand"); assert np.linalg.norm(p - p[0], axis=1).max() < .09
    c = made("parleKnock"); z = place(c, "RightArm")[:, 2]; hit = [int(round(c["met"][f"knock {i}"][0] * 30)) for i in (1, 2, 3)]; assert z[hit[2]] - z[hit[0]] > .008 and z[hit[2]] - z[hit[2] + 9] > .008  # into the blows and back


def test_the_thumb_closes_the_hand_that_works():
    import toon_grip as grip
    from scipy.spatial import cKDTree
    for radius, side, slant, how in ((.007, "Right", 0.0, "beside"), (H.JUG[0], "Right", .2, "over"), (H.STAFF, "Right", -.10, "over"), (H.STAFF, "Left", -.05, "over"), (H.STICK, "Right", 0.0, "over")):
        g = H.fist(M.BODY, radius, side, slant, thumb=how); s = grip.skin(M.BODY, side); p = s.posed(g.shape); tip = p[s.of("Thumb3")]; go = H.unit(tip[np.argsort(-np.linalg.norm(tip - p[s.of("Thumb2")].mean(0), axis=1))[:12]].mean(0) - p[s.of("Thumb2")].mean(0)); word = (side, radius, how)
        assert cKDTree(p[~s.of("Thumb")]).query(tip)[0].min() < .006 and go[0] > .45 and abs(go[2]) < .80, (word, go.round(2))  # it lies on the fingers and points where they go, not off along the bar nor straight away from the palm
        assert g.far(p).min() > -.0015 and (g.shape[:9].reshape(3, 3)[:, :2].sum(1) > 1.2).all() and g.shape[9:11].sum() > .7, (word, g.far(p).min(), g.shape[:12].round(2))  # every finger bent round it
        q = (p - g.at) @ g.turn; assert all(np.hypot(*q[s.of(f + "2")][:, [0, 2]].T).min() < radius + .006 and p[s.of(f + "2")][:, 0].mean() > g.at[0] for f in ("Index", "Middle", "Ring")), word  # round the far side of it


def test_the_spoon_goes_wide_and_the_shoulder_with_it():
    c = made("parleStirPot"); i = between(c, "loop", "round"); q, _ = track(c, "spoon"); assert min(np.ptp(q[i, 0]), np.ptp(q[i, 2])) > .11 and np.ptp(place(c, "RightArm")[i], axis=0).max() > .025, (np.ptp(q[i], axis=0), np.ptp(place(c, "RightArm")[i], axis=0))


def test_the_palm_comes_to_the_spoon_and_leaves_it_turned_to_it():
    c = made("parleStirPot"); T = c["marks"]; up = c["at"]["Right"][1][:, 1, 1]; near = [*range(int(T["touch"] * 30) - 8, int(T["touch"] * 30) + 1), *range(int(T["off"] * 30), int(T["off"] * 30) + 9)]; assert up[near].max() < .30, up[near].max()  # not under it, as if it offered something


def test_who_looks_into_the_drawer_turns_from_one_side_to_the_other():
    c = made("parleOpenDrawer"); i = between(c, "open", "close"); yaw = lambda n: np.degrees(np.arctan2(*(np.asarray(c["world"][n]) @ M.BODY.world[M.BODY.of[n]].T)[i][:, [0, 2], 2].T)); assert np.ptp(yaw("Spine2")) > 6 and np.ptp(yaw("Head")) > 18, (np.ptp(yaw("Spine2")), np.ptp(yaw("Head")))
    u = (place(c, "LeftForeArm") - place(c, "LeftArm"))[:int(c["marks"]["touch"] * 30)] / M.BODY.arm["Left"][0]; assert np.degrees(np.arcsin(np.clip(u[:, 0], -1, 1))).max() < 45, np.degrees(np.arcsin(u[:, 0])).max()


def test_a_stroke_of_the_broom_is_long_and_turns_the_trunk():
    c = made("parleSweep"); i = between(c, "loop", "round"); q, _ = track(c, "broom"); yaw = np.degrees(np.arctan2(*(np.asarray(c["world"]["Spine2"]) @ M.BODY.world[M.BODY.of["Spine2"]].T)[i][:, [0, 2], 2].T)); assert np.ptp(q[i, 0]) > .40 + .10 * float(np.clip((M.BODY.reach - .36) / .09, 0, 1)) and np.ptp(yaw) > 18, (np.ptp(q[i, 0]), np.ptp(yaw))


def test_the_water_falls_on_the_earth_beside_the_leaves():
    c = made("parleWaterPlant"); earth = track(c, "plant")[0][0]; leaves = np.concatenate([(p[f].mean(1) if k else p) for x in H.plant()[2:] for p, f in [(np.array(x["points"]), np.array(x.get("triangles", x.get("faces"))).reshape(-1, 3))] for k in (0, 1)]) + earth; seen = 0
    for k in [k for k in c["props"] if k.startswith("drop")]:
        p = track(c, k)[0]; p = p[p[:, 1] > earth[1] + .01]; seen += len(p); assert np.linalg.norm(p[:, None] - leaves[None], axis=2).min() > .008 and np.hypot(*(p - earth)[:, [0, 2]].T).max() < .075, k
    assert seen > 20


if __name__ == "__main__":
    run_all(globals(), "doors and tools at home")
