"""The right hand of a body looks as the left one (`toon_grip.mated`), on the made-up person of `test_toon_walk.py`: `python tests/test_toon_hands.py`."""
import copy
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_walk as D  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_rest as rest  # noqa: E402
from toon_dressed import run_all  # noqa: E402

MIRROR = np.diag([1.0, 1, -1])


class Turned:
    """A body whose right hand has its skin laid on turned about its length, as those of the people have."""

    def __init__(self, body, roll):
        self.__dict__.update({name: v for name, v in body.__dict__.items() if name not in ("skins", "hand_roll")})
        self.kind = body
        self.skins = {side: copy.copy(grip.skin(body, side)) for side in ("Left", "Right")}
        one, two = self.skins["Left"], self.skins["Right"]
        two.points, two.normals, two.weights, two.strong = one.points @ MIRROR @ roll.T, one.normals @ MIRROR @ roll.T, one.weights, one.strong

    def __getattr__(self, name):
        return getattr(self.kind, name)


def test_the_turn_of_the_right_hand_on_its_bones_is_found():
    for degrees in (0, 29):
        roll = Rotation.from_rotvec([np.radians(degrees), 0, 0]).as_matrix()
        assert np.abs(grip.rolled(Turned(D.B, roll)) - roll).max() < .02, degrees


def test_its_fingers_point_as_those_of_the_left_one_seen_in_a_mirror():
    roll = Rotation.from_rotvec([np.radians(29), 0, 0]).as_matrix()
    body, shape = Turned(D.B, roll), grip.flat(rest.LOOSE)
    left, right, plain = grip.mated(body, "Left", shape), grip.mated(body, "Right", shape), grip.digits(body, "Right", shape)
    turned = lambda side, q: body.hand[side].T @ q @ body.hand[side]
    for bone, q in left.items():
        goal = MIRROR @ turned("Left", q) @ MIRROR
        now, was = (roll.T @ turned("Right", one) @ roll for one in (right["Right" + bone[4:]], plain["Right" + bone[4:]][0]))
        off = lambda one: np.degrees(Rotation.from_matrix(one.T @ goal).magnitude())
        assert off(now) < 1.5, (bone, off(now))
        assert off(was) > 3 or "Thumb" in bone, (bone, "the same numbers do not do it", off(was))


if __name__ == "__main__":
    run_all(globals(), "hands")
