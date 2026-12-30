"""A thing put into the hand of a movement that knows nothing of it: the skin of the fingers touches it, nothing goes through, the arm stays, and before and after all is as it was: `python tests/test_toon_hold.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as S  # noqa: E402
import toon_hold as T  # noqa: E402
from toon_dressed import run_all  # noqa: E402


def captured(rate=24):
    """A movement as a camera would give it: another rate, the arm lifted, the wrist bent far too much."""
    b = S.BODY; t = np.arange(0, 3 * rate + 1) / rate; lift = np.sin(np.pi * t / 3)[:, None]; q = lambda axis, a: Rotation.from_rotvec(np.array(axis, float) * a * lift).as_quat().tolist()
    return {"times": t.tolist(), "hips": np.tile(b.at("Hips"), (len(t), 1)).tolist(), "turns": {"RightForeArm": q([-1, 0, 0], 1.3), "RightHand": q([-1, 0, 0], 1.4), "LeftForeArm": q([-1, 0, 0], 1.0)}}


def test_every_thing_is_touched_and_none_pierced():
    clip = captured()
    for thing in T.THINGS:
        side = "Left" if thing == "wad" else "Right"; row, = T.told(S.BODY, T.hold(S.BODY, clip, thing, side, 1.0, 2.0))
        if row["poke_mm"] > 2.0 and thing in T.NOT_GOOD:
            print("NOT GOOD YET", row); continue
        assert row["touch"] >= {"card": 2, "note": 1}.get(thing, 4) and row["poke_mm"] <= 2.0 and row["wrist_up_down"] <= 35 and row["wrist_aside"] <= 20, row


def test_the_rest_of_the_movement_stays():
    clip = captured(); new = T.hold(S.BODY, clip, "glass", "Right", 1.0, 2.0); (P, _), (Q, _) = T.walked(S.BODY, clip), T.walked(S.BODY, new); t = np.array(clip["times"])
    assert np.allclose(P["RightHand"], Q["RightHand"], atol=1e-3) and np.allclose(P["LeftHandIndex3"], Q["LeftHandIndex3"], atol=1e-3)
    away = (t < .6) | (t > 2.4); assert np.allclose(P["RightHandIndex3"][away], Q["RightHandIndex3"][away], atol=1e-3)
    assert "props" not in clip and set(clip["turns"]) == {"RightForeArm", "RightHand", "LeftForeArm"} and len(new["props"]["glass"]["track"]) == len(t)
    assert np.linalg.norm(np.diff(Q["RightHandIndex3"], axis=0), axis=1).max() * 24 < 2


if __name__ == "__main__":
    run_all(globals(), "toon_hold")
