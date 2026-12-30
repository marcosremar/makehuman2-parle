"""How `tools/native_mouth_forward.py` finds lips that come forward, on the made-up head of `test_native_mouth.py` with a depth that says nothing about it. Needs numpy only."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_mouth  # noqa: E402
import native_mouth_forward  # noqa: E402
from test_native_mouth import EYES, speaker  # noqa: E402


def pouting(much, turned=15.0):
    """The speaker who says "pa" and "pu", whose lips come forward by `much` in "u" as the picture shows it, while the depth that is handed out stays as it was."""
    seen, phones = speaker(turned)
    aside = np.sin(np.radians(turned * np.sin(seen["times"])))
    for phone in phones:
        if phone["phone"] == "u":
            inside = (seen["times"] >= phone["from"]) & (seen["times"] < phone["to"])
            for point in native_mouth_forward.LIPS.values():
                seen["points"][inside, point, 0] += much * aside[inside] * EYES
    return seen, native_mouth.tokens(seen, phones, "x", "fr", {"a", "u"})


def test_lips_that_come_forward_are_seen_and_others_are_not():
    for much in (0.0, 0.07):
        seen, one = pouting(much)
        found = native_mouth_forward.forward(native_mouth_forward.asides(seen, one), ("a",), ("u",))
        assert all(abs(value - much) < 0.015 for value, _ in found.values()), (much, found)


def test_a_vowel_said_too_seldom_is_not_measured():
    seen, one = pouting(0.0)
    assert native_mouth_forward.forward(native_mouth_forward.asides(seen, one), ("a",), ("y",)) is None


def test_the_surer_one_weighs_more():
    mean, sure, count = native_mouth_forward.together([[0.05, 0.01], [0.03, 0.05]])
    assert 0.045 < mean < 0.05 and sure < 0.011 and count == 2


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
