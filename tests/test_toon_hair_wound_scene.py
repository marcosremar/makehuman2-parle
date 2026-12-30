"""The step of the hair on a character in Blender (`toon_hair.apply`), for curls and for gathered hair: run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_hair_wound_scene.py`.

The questions of `test_toon_hair_scene.py`, asked of the hair of `toon_hair_curls`, `toon_hair_tied` and `toon_hair_puff`: nothing of the old
hair is left in the file, the new one hangs on the head and the neck, the rest of the character was not touched. Each style is grown once for all of
them. And one more: a band or a cap presses the curls down, glasses do not."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import test_toon_hair_scene as same  # noqa: E402
import toon_hair_curls  # noqa: E402
import toon_hair_puff  # noqa: E402
import toon_hair_tied  # noqa: E402

STYLES = {"curls": "Acc_Hair_Curls", "tied": "Acc_Hair_Tied", "puff": "Acc_Hair_Puff"}
toon_hair_curls.PEOPLE["small"] = toon_hair_curls.PEOPLE["dona-marta"]
toon_hair_tied.PEOPLE["small"] = toon_hair_tied.PEOPLE["ivone"]
toon_hair_puff.PEOPLE["small"] = toon_hair_puff.PEOPLE["renata"]
QUESTIONS = (same.test_the_old_hair_leaves_nothing, same.test_the_new_hair_hangs_on_the_head_and_the_neck, same.test_the_file_read_back)


def test_the_same_questions(grown=same.grown):
    for style, name in STYLES.items():
        found = grown(style)
        # Each asks for the character to be grown: they get the one there is.
        same.grown = lambda *_: found
        for question in QUESTIONS:
            question(style, name)
            print("ok", question.__name__, style, flush=True)
    same.grown = grown


def test_what_is_worn_on_the_curls():
    scene = same.toon_pilot.Scene(same.SOURCE)
    assert any("glass" in obj.name.lower() for obj in scene.worn) and toon_hair_curls.asked(scene)[1] is None
    # A band presses with its front only and its ends go under the curls; a cap presses everywhere.
    known = toon_hair_curls.PEOPLE["small"]
    toon_hair_curls.PEOPLE["small"] = {word: value for word, value in known.items() if word != "band_to"}
    scene = same.grown("curls", same.capped)[0]
    toon_hair_curls.PEOPLE["small"] = known
    cap = next(obj for obj in scene.worn if obj.name == "Acc_Cap")
    hair, cloth = scene.points(scene.hair[0]), scene.points(cap)
    assert toon_hair_curls.asked(scene)[1] is not None and hair[:, 2].max() < cloth[:, 2].max(), (hair[:, 2].max(), cloth[:, 2].max())


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_hair_wound_scene: ok")
