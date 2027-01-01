"""Our movement for a recording that does not read as its name (`tools/toon_instead.py`): every one of them is there and can be made: `python tests/test_toon_instead.py`."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_walk as D  # noqa: E402
import toon_instead as I  # noqa: E402
from toon_dressed import run_all  # noqa: E402

DONE = {}


def made(ours):
    """A movement of ours on the made-up person, made once."""
    if ours not in DONE:
        D.B.__dict__.pop("hung", None)
        DONE[ours] = I.ours()[ours][1](D.B)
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


def test_what_is_held_comes_with_it():
    for name, thing in (("officePapers", None), ("textingStanding", "phone"), ("drinking", None), ("sitDrinking", "glass"), ("sitChairIdle", "seat"), ("sitLookAround", "seat")):
        props = made(I.INSTEAD[name]).get("props")
        assert props and (thing is None or thing in props), (name, list(props or ()))


if __name__ == "__main__":
    run_all(globals(), "what takes the place of a recording")
