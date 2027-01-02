"""What a face does in a movement (`tools/toon_faces.py`), on the made-up person of `test_toon_clear.py`: `python tests/test_toon_faces.py`."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_faces as F  # noqa: E402
from test_toon_free import WORN, clip_of  # noqa: E402
from toon_dressed import run_all  # noqa: E402


def face(name, seconds=4.0, **turns):
    return {key: np.array(line) for key, line in F.given(WORN.body, clip_of(seconds, **turns), name)["face"].items()}


def test_who_talks_moves_the_mouth_and_is_silent_at_both_ends():
    says = face("talking")["jawOpen"]
    assert says.max() > .25 and max(says[0], says[-1]) < .02
    opens = (np.diff((says > .12).astype(int)) > 0).sum()
    assert opens >= 5, opens
    inside = says[len(says) // 5: -len(says) // 3]
    assert np.mean(inside > .08) > .7, "the lips meet at every syllable"
    assert np.max(face("idle").get("jawOpen", 0)) < .05, "who only stands says nothing"


def test_a_face_that_looks_down_lifts_the_brows():
    even, low = face("idle"), face("idle", Head=lambda t: (np.radians(35), 0, 0))
    assert np.median(low["browInnerUp"]) > np.median(even["browInnerUp"]) + .2
    assert np.median(low["eyeLookDownLeft"]) > .2


def test_long_hair_falls_with_the_head_and_only_then():
    assert "hairFalls" not in face("idle") and "hairFalls" not in face("idle", Head=lambda t: (-np.radians(25), 0, 0))
    some, much = (np.median(face("idle", Head=lambda t, much=much: (np.radians(much), 0, 0))["hairFalls"]) for much in (20, 45))
    assert .2 < some < .6 and much > .9, (some, much)


def test_nobody_smiles_to_a_no():
    no = face("shakeNo")
    middle = len(no["mouthSmileLeft"]) // 2
    assert no["mouthSmileLeft"][middle] < .05 < no["mouthFrownLeft"][middle]


def test_nobody_smiles_in_tears_in_fear_or_in_anger():
    for name in ("crying", "disappointed", "terrified", "angryGesture", "talkArguing", "whateverGesture"):
        tells = face(name, LeftArm=lambda t: (0, 0, 1.2), RightArm=lambda t: (0, 0, -1.2))
        most = np.argmax(tells["mouthFrownLeft"])
        assert tells["mouthFrownLeft"][most] > .3 and tells["mouthSmileLeft"][most] < .05, name
    angry, glad = face("angryGesture"), face("cheering")
    assert angry["browDownLeft"].max() > .5 and angry["browInnerUp"].max() < .1 and glad["mouthSmileLeft"].min() > .8


def test_a_frown_that_is_meant_stays_and_nobody_else_frowns():
    clip = clip_of(3.0); many = len(clip["times"]); tells = lambda **f: {key: np.array(line) for key, line in F.given(WORN.body, {**clip, "face": {key: [much] * many for key, much in f.items()}})["face"].items()}
    plain, frown, sad = tells(mouthSmileLeft=.5), tells(browDownLeft=.45, browDownRight=.45, browInnerUp=.2), tells(mouthFrownLeft=.5, mouthFrownRight=.5)
    assert plain["browInnerUp"].min() >= F.EASE["browInnerUp"] and np.median(plain["mouthSmileLeft"]) == .5 and np.median(plain["mouthSmileRight"]) == F.EASE["mouthSmile"]
    assert np.median(frown["browInnerUp"]) < .25 and np.median(frown["browOuterUpLeft"]) < .05 and np.median(frown["browDownLeft"]) == .45
    assert np.median(sad["mouthSmileLeft"]) < .05 and sad["browInnerUp"].min() >= F.EASE["browInnerUp"]


if __name__ == "__main__":
    run_all(globals(), "the face of a movement")
