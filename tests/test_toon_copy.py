"""A filmed reach laid on a body: the hand comes to the very place, in the time and with the speed curve of the film, and nothing is taken across a cut. The films stay out of here: these are made-up ones: `python tests/test_toon_copy.py`."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as M  # noqa: E402
import toon_copy as K  # noqa: E402
import toon_seen as S  # noqa: E402
from toon_dressed import run_all  # noqa: E402

BELL = lambda u: np.clip(u, 0, 1) ** 3 * (10 - 15 * np.clip(u, 0, 1) + 6 * np.clip(u, 0, 1) ** 2)  # noqa: E731


def reach():
    """Somebody who takes a thing: off at .3 s, there at 1.2, away with it at 1.4, before the body at 2.1; quick at first, slow at the end."""
    t = np.arange(76) / 30; go = BELL(((t - .3) / .9).clip(0, 1) ** .7)[:, None]; back = BELL((t - 1.4) / .7)[:, None]; S0 = np.array([-.35, 0, 0]); rest, there, held = S0 + [0, -.70, .30], S0 + [.05, -.45, .72], S0 + [.15, -.35, .50]
    wrist = rest + (there - rest) * go + (held - there) * back; elbow = S0 + (wrist - S0) * .5 + [-.10, -.20, -.10]; right = np.stack([np.tile(S0, (len(t), 1)), elbow, wrist], 1); still = np.zeros(len(t))
    return S.Seen(t, {"Right": right, "Left": right[:1].repeat(len(t), 0) * [-1, 1, 1]}, .05 * go[:, 0], still, still, np.zeros((len(t), 3)), .7, np.zeros((len(t), 2)))


def test_the_hand_gets_there_as_the_filmed_one_did():
    seen = reach(); when = (.3, 1.2, 1.4, 2.1); c = K.take(M.BODY, seen, "Right", *when, yaw=.2); T = c["marks"]; assert c["missed"] < 4 and T["touch"] - T["begin"] >= .55
    t = np.array(c["times"]); v = np.linalg.norm(np.gradient(c["places"]["RightHand"], axis=0), axis=1) * 30; i = (t >= T["begin"]) & (t <= T["touch"]); film = np.interp(.3 + (t[i] - T["begin"]) * .9 / (T["touch"] - T["begin"]), seen.t, seen.speed("Right"))
    assert np.corrcoef(film, v[i])[0, 1] > .9 and v[(t > T["touch"] + .1) & (t < T["lift"] - .05)].max(initial=0) < .12
    track = np.array(c["props"]["glass"]["track"]); before = track[t < T["touch"]]; assert np.allclose(before, before[0])  # it stands until it is taken
    assert K.sunk(c) < 2 and track[-1, 1] - K.SIZE[2] / 2 > K.TOP + .06  # and never goes into the counter


def test_the_left_hand_is_the_mirror():
    seen = reach(); left = seen.flipped(); a, b = (K.take(M.BODY, x, s, .3, 1.2, 1.4, 2.1, yaw=.2)["places"]["RightHand"] for x, s in ((seen, "Right"), (left, "Left"))); assert np.allclose(a, b, atol=1e-6)


def film(cut):
    """What `read` writes, of somebody who sways a little, the camera changed at 1 s or not."""
    t = np.arange(60) / 30; flat = np.zeros((60, 33, 2)) + np.linspace(300, 700, 33)[None, :, None]; flat[:, 11] = [600, 300]; flat[:, 12] = [400, 300]; flat[:, 23:25] = [500, 600]; flat += 2 * np.sin(6 * t)[:, None, None]; flat[t >= 1] += 260 if cut else 0
    path = Path(tempfile.mkdtemp()) / "x.npz"; np.savez(path, t=t, fps=30.0, flat=flat, world=np.random.default_rng(1).normal(size=(60, 33, 4)) * .01 + np.linspace(0, .4, 33)[None, :, None], hands=np.zeros((60, 2, 21, 3)), hands_flat=np.zeros((60, 2, 21, 2))); return path


def test_nothing_is_taken_across_a_cut():
    assert len(S.Seen.load(film(False), .2, 1.6).t) == 43
    try:
        S.Seen.load(film(True), .2, 1.6)
    except ValueError as e:
        assert "cut" in str(e)
    else:
        raise AssertionError("a cut went unseen")
    assert len(S.Seen.load(film(True), 1.05, 1.9).t) > 20


if __name__ == "__main__":
    run_all(globals(), "copy")
