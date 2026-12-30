"""At the till: the thing stands where it is taken and left, never goes through the counter, the finger meets every key, and the drawer goes only as far as it is pushed: `python tests/test_toon_till.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as M  # noqa: E402
import toon_shop as S  # noqa: E402
import toon_till as L  # noqa: E402
from toon_dressed import run_all  # noqa: E402

S.HOW = S.HOW[1::2]  # enough to try
DONE = {}


def made(name):
    if name not in DONE:
        DONE[name] = L.TILL[name](M.BODY)
    return DONE[name]


def test_a_thing_stands_and_stays_over_the_counter():
    for name, thing, size, left in (("parleScan", "can", S.CAN, S.TOP), ("parleWeighPot", "pot", L.POT, S.TOP + .064), ("parleBagIn", "can", S.CAN, S.TOP + .125)):
        c = made(name); x = c["props"][thing]; q = np.array(x["track"], float); [(a, z, _)] = x["held"]; i, j = int(round(a * 30)), int(round(z * 30)); up = Rotation.from_quat(q[:, 3:]).as_matrix()[:, 1, 1]
        assert max(c["missed"].values()) < 1.5 and np.allclose(q[:i], q[0]) and np.allclose(q[j:], q[-1]), (name, c["missed"])
        assert min(up[0], up[-1]) > np.cos(np.radians(1.5)) and abs(q[0, 1] - size[2] / 2 - S.TOP) < .002 and abs(q[-1, 1] - size[2] / 2 - left) < .002, (name, up[[0, -1]], q[[0, -1], 1])
        assert (q[:, 1] - size[2] / 2 > S.TOP - .001).all() and np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1).max() < .08, name


def test_the_card_is_held_still_over_the_machine():
    c = made("parlePayNear"); q = np.array(c["props"]["card"]["track"], float); T = c["marks"]; still = q[int(T["touch"] * 30) + 2:int(T["off"] * 30) - 1, :3]; assert c["missed"]["tap"] < 1.5 and np.linalg.norm(still - still[0], axis=1).max() < .006, (c["missed"], np.ptp(still, axis=0))


def test_every_key_is_met_and_the_drawer_follows_the_hand():
    c = made("parleKeyIn"); assert max(c["missed"].values()) < 1.5, c["missed"]
    z = np.array(c["props"]["machine"]["track"], float)[:, 2]; T = c["marks"]; out = int(round(T["meet"] * 30)); assert abs(z[0] - z[-1]) < .002 and z[0] - z[out] > .06 and (np.diff(z[out:]) > -1e-6).all() and abs(np.diff(z)).max() < .03, (z[0], z[out], z[-1])


if __name__ == "__main__":
    run_all(globals(), "what is done at the till")
