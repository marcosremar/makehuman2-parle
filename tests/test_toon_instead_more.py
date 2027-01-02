"""The other half of what takes the place of a recording (`tools/toon_instead.py`): what `test_toon_instead.py` asks of all of them, and who is angry: `python tests/test_toon_instead_more.py`."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import test_toon_instead as T  # noqa: E402
import toon_clear as clear  # noqa: E402
import toon_instead as I  # noqa: E402
import toon_moves as M  # noqa: E402
from toon_dressed import run_all  # noqa: E402


def test_they_can_be_made():
    T.test_every_one_can_be_made(T.APART)


def test_their_feet_stay_and_they_have_a_face():
    T.test_all_have_their_feet_in_the_same_places_and_all_have_a_face(T.APART)


def test_who_is_angry_beats_twice_with_closed_fists_and_does_not_smile():
    clip = T.made(I.INSTEAD["angryGesture"])
    P, _ = clear.walk(T.D.B, *clear.laid_out(T.D.B, clip)[1:])
    for side in M.SIDES:
        high = P[:, T.D.B.of[side + "Hand"], 1]
        up = high > high[0] + .5 * (high.max() - high[0])
        pace = np.sign(np.diff(high[up]))
        assert (np.diff(pace[pace != 0]) < 0).sum() == 2, (side, "up and down twice")
        bent = np.linalg.norm(Rotation.from_quat(clip["turns"][side + "HandMiddle2"]).as_rotvec(), axis=1)
        assert bent[up].max() > 1.2, side
    face = {key: np.asarray(line, float) for key, line in clip["face"].items()}
    means_it = face["browDownLeft"] > .6
    assert means_it.mean() > .4 and face["mouthSmileLeft"][means_it].max() < .05 and face["mouthFrownLeft"][means_it].min() > .3


if __name__ == "__main__":
    run_all(globals(), "what takes the place of a recording")
