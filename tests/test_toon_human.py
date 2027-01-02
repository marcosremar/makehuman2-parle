"""The numbers of real people beside ours: are the sums right on movements whose numbers are known, and does who talks with both hands stand among people where it shows most.

License information: data/licenses/makehuman_license.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Q

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]
import test_toon_talk as Y  # noqa: E402
import toon_human as H  # noqa: E402

AT = np.arange(0, 60, 1 / H.FPS)


def up_and_down(far=.8, takes=.6):
    """A hand that goes up by `far` and, a second and a half later, down again, every three seconds: each way a smooth step that takes `takes` seconds."""
    step = lambda u: np.clip(10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5, 0, 1); x = np.zeros(len(AT))
    for a in np.arange(.5, 58, 3.0):
        x += step(np.clip((AT - a) / takes, 0, 1)) - step(np.clip((AT - a - 1.5) / takes, 0, 1))
    return np.stack([0 * x, far * x], 1)


def test_a_stroke_is_as_long_and_takes_as_long_as_it_was_made():
    done = H.strokes(H.smooth(up_and_down(), 6), np.ones(len(AT), bool)); takes, far = np.median(done, 0); assert len(done) == 40 and abs(far - .8) < .03 and .48 < takes < .66, (len(done), takes, far)


def test_a_range_is_told_in_windows_and_not_over_the_whole():
    slow = AT / 60 * 30; assert abs(H.ranges(slow) - .9) < .02  # thirty degrees in a minute are one in two seconds
    sway = 4 * np.sin(2 * np.pi * AT); assert abs(H.ranges(sway) - 7.9) < .2


def test_people_are_told_from_the_least_to_the_most():
    for table in (H.TALK, H.LISTEN, H.FACE):
        for name, (what, low, mid, high, people) in table.items():
            assert low <= mid <= high and people >= 9 and what, name


def test_who_talks_stands_among_people_where_it_shows_most():
    told, out = H.beside(Y.BODY, Y.made("parleTalk")); assert len(told) >= 18 and len(out) <= 5, out
    for k in ("shoulders_tip", "shoulders_sway", "head_tips", "up", "under_eyes", "pace", "fastest"):
        assert k not in out, (k, told[k])


def test_who_sways_and_hangs_its_arms_is_found_out():
    c = Y.made("parleTalk"); stiff = {**c, "turns": {b: (np.tile(q[:1], (len(q), 1)) if "Arm" in b else q) for b, q in c["turns"].items()}}; told, out = H.beside(Y.BODY, stiff); assert "up" in out and told["up"][0] == 0, told
    lean = Q.from_euler("z", 9 * np.sin(np.pi * np.asarray(c["times"]))[:, None], degrees=True); swings = {**c, "turns": {**c["turns"], "Spine": (Q.from_quat(c["turns"]["Spine"]) * lean).as_quat()}}; assert "shoulders_tip" in H.beside(Y.BODY, swings)[1]
