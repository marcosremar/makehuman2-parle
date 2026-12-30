"""Things in a shop: the hand comes exactly to the thing, the thing neither slips nor jumps, and two people hold the bottle at the very same place: `python tests/test_toon_shop.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as M  # noqa: E402
import toon_shop as S  # noqa: E402
from toon_dressed import run_all  # noqa: E402

S.GRIPS, S.HOW = [g for g in S.GRIPS if g[0] > -.3], S.HOW[1::4]  # enough to try
DONE = {}


def made(name):
    if name not in DONE:
        DONE[name] = S.SHOP[name](M.BODY)
    return DONE[name]


def held(c, name, side="Right"):
    """The thing as the hand has it, picture by picture, while it is held; and its whole track."""
    x = c["props"][name]; q = np.array(x["track"], float); [(a, z, _)] = x["held"]; i = slice(int(round(a * 30)), int(round(z * 30)) + 1); p, F = c["at"][side]; return np.einsum("tji,tj->ti", F, q[:, :3] - p)[i], q, i


def test_what_is_taken_and_put_down_stands_and_does_not_slip():
    for name in ("parleShelfTake", "parlePutDown"):
        c = made(name); own, q, i = held(c, "can"); assert max(c["missed"].values()) < 1.5 and np.linalg.norm(own - own[0], axis=1).max() < .0015, (name, c["missed"])
        still = q[:i.start] if i.start else q[i.stop:]; up = Rotation.from_quat(still[0, 3:]).as_matrix()[1, 1]; assert np.allclose(still, still[0]) and up > np.cos(np.radians(1.5)) and np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1).max() < .08
        top = 1.18 if name == "parleShelfTake" else S.TOP; assert abs(still[0, 1] - S.CAN[2] / 2 - top) < .002  # it stands on the board


def test_the_parcel_rides_with_both_hands_on_the_counter():
    c = made("parleSlide"); q = np.array(c["props"]["parcel"]["track"]); assert c["apart"] < 1 and c["turned"] < 2 and np.ptp(q[:, 1]) < 1e-4 and q[0, 0] - q[-1, 0] > .28


def test_two_people_have_the_bottle_at_the_same_place():
    a, b = made("parleHandOver"), made("parleReceive"); p, q = (np.array(c["props"]["bottle"]["track"])[int(1.86 * 30)] for c in (a, b)); w = a["partner"]; there = Rotation.from_rotvec([0, w["turn"], 0]).apply(q[:3]) + [w["at"][0], 0, w["at"][1]]; assert np.linalg.norm(there - p[:3]) < .003
    assert a["props"]["bottle"]["held"][0][1] > b["props"]["bottle"]["held"][0][0] + .1  # nobody lets go before the other has it


def test_the_speed_is_that_of_people():
    for c in (S.REACH, S.CARRY):
        c = np.array(c); assert c[0] == 0 and c[-1] == 1 and (np.diff(c) > 0).all() and np.diff(c).argmax() < 10


if __name__ == "__main__":
    run_all(globals(), "things in a shop are taken, put down, pushed and handed over")
