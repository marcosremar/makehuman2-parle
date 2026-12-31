"""The folds in the skirt of a long coat (`toon_hang`): there are some, none in front or on the slit, none over the waist, and the same person always gets the same ones."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]
import toon_hang  # noqa: E402
from toon_dressed import run_all  # noqa: E402

HANGS = SimpleNamespace(middle=np.array([0.0, 0.02, 0.0]), top=0.95, low=0.50, much=1.0)


def ring(height, count=720):
    """Places on a round one can walk about, at a height, and at how many degrees from the front each lies."""
    turn = np.linspace(-180, 180, count, endpoint=False)
    return np.stack([0.18 * np.sin(np.radians(turn)), 0.02 - 0.18 * np.cos(np.radians(turn)), np.full(count, height)], axis=1), turn


def test_the_hem_has_folds_that_stand_out_by_a_finger():
    at, _ = ring(0.50)
    out = toon_hang.stands(at, HANGS, 7)
    assert 0.008 < out.max() - out.min() < 0.040, (out.max(), out.min())
    ridges = (out[1:-1] > out[:-2]) & (out[1:-1] >= out[2:]) & (out[1:-1] > 0.002)
    assert 6 <= ridges.sum() <= 14, ridges.sum()


def test_none_in_front_on_the_slit_or_over_the_waist():
    at, turn = ring(0.50)
    out = toon_hang.stands(at, HANGS, 7)
    assert np.abs(out[np.abs(turn) < 15]).max() < 0.002, "the two sides lie flat on each other"
    assert np.abs(out[np.abs(turn) > 176]).max() < 0.005, "and the slit behind hangs straight"
    assert np.abs(toon_hang.stands(ring(0.96)[0], HANGS, 7)).max() == 0


def test_who_wears_it_says_how_large_they_are():
    at, _ = ring(0.52)
    one, again, other = (toon_hang.stands(at, HANGS, seed) for seed in (3, 3, 4))
    assert np.array_equal(one, again) and np.abs(one - other).max() > 0.001


if __name__ == "__main__":
    run_all(globals(), "toon_hang")
