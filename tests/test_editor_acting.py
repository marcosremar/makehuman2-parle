"""What one can try on a finished person (`core/toon/acting.py`): run with `python tests/test_editor_acting.py`."""
import editor_small  # noqa: F401 - puts the fork on the path

from core.toon.acting import BY_HAND, CLIPS, FACES, OTHERS, between, by_groups, clip_label, group_label, speaking, spread
from core.toon.speech import SHAPES, Speech

# The names faces go by in what comes out of this fork, as glTF viewers and games know them: those of two sides, and those of one.
TWO = ("browDown", "browOuterUp", "cheekSquint", "eyeBlink", "eyeSquint", "eyeWide", "mouthFrown", "mouthPress", "mouthSmile", "mouthStretch")
ONE = ("browInnerUp", "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthRollLower", "mouthRollUpper")
THERE = tuple(name + side for name in TWO for side in ("Left", "Right")) + ONE + tuple(SHAPES)


def test_a_face_is_made_of_what_everybody_has():
    for name, look in FACES.items():
        found = spread(look.does, THERE)
        assert all(0 < much <= 1 for much in look.does.values()) and all(one.removesuffix("Left").removesuffix("Right") in TWO + ONE for one in look.does), name
        assert set(found) == {one for one in THERE for told in look.does if one in (told, told + "Left", told + "Right")}, name
        assert len(look.does) <= 7, "a few that belong together, or the face is a grimace"
    for moved in BY_HAND.values():
        assert all(name in TWO + ONE and all(label) for name, label in moved)
    assert FACES["calm"].does == {} and len({look.label for look in FACES.values()}) == len(FACES)


def test_a_name_without_a_side_is_both():
    assert spread({"mouthSmile": 0.5, "mouthSmileLeft": 0.8, "jawOpen": 0.2, "eyeWide": 0}, THERE) == {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.5, "jawOpen": 0.2}
    assert spread({"mouthSmile": 0.5, "browDown": 1.0}, ("mouthSmileLeft",)) == {"mouthSmileLeft": 0.5}, "what a figure can not do is left out"


def test_on_the_way_to_another_face():
    one, other = {"jawOpen": 0.6, "eyeWideLeft": 1.0}, {"jawOpen": 0.2, "browDownLeft": 0.8}
    assert between(one, other, 0) == {**one, "browDownLeft": 0.0} and between(one, other, 1) == {**other, "eyeWideLeft": 0.0}
    half = between(one, other, 0.5)
    assert {name: round(much, 9) for name, much in half.items()} == {"jawOpen": 0.4, "eyeWideLeft": 0.5, "browDownLeft": 0.4}


def test_who_speaks_keeps_the_face():
    laugh = spread(FACES["laugh"].does, THERE)
    speech = Speech("Papai compra pão.")
    shut = speaking(laugh, speech.at((speech.mouths[0].start + speech.mouths[0].end) / 2))
    assert speech.mouths[0].sound == "p" and "jawOpen" not in shut, "with a p the lips are shut, however one laughed"
    assert shut["viseme_PP"] == 1 and max(shut["mouthSmileLeft"], shut["cheekSquintLeft"]) < 1e-6 and shut["browInnerUp"] == laugh["browInnerUp"]
    opened = speaking(laugh, speech.at((speech.mouths[1].start + speech.mouths[1].end) / 2))
    assert speech.mouths[1].sound == "a" and all(0.1 < opened[name] < 0.4 * laugh[name] for name in ("mouthSmileLeft", "cheekSquintLeft")), "but a little of the smile stays"
    assert speaking({"eyeBlinkLeft": 0.5}, {"eyeBlinkLeft": 1.0})["eyeBlinkLeft"] == 1.0 == speaking({"eyeBlinkLeft": 1.0}, {})["eyeBlinkLeft"], "a blink goes over tired eyes"
    assert speaking({}, {"viseme_aa": 0.7}) == {"viseme_aa": 0.7}


def test_the_clips_by_what_they_are_for():
    every = [name for _, named in CLIPS.values() for name in named]
    assert len(set(every)) == len(every) == 58
    found = by_groups(["waving", "Kick", "idle", "sitDown", "walk", "Sitting_Talk"])
    assert found == {"still": ["idle"], "walking": ["walk"], "answering": ["waving"], "sitting": ["Sitting_Talk", "sitDown"], "others": ["Kick"]}, "none is lost, and no group is empty"
    assert list(by_groups(every)) == [group for group in CLIPS if CLIPS[group][1]] and by_groups([]) == {}


def test_each_has_a_name_one_can_read():
    for group, (label, named) in CLIPS.items():
        assert group_label(group) == label and all(label)
        for language in (0, 1):
            words = [names[language] for names in named.values()]
            assert len(set(words)) == len(words) and all(0 < len(word) <= 17 for word in words), (group, words)
    assert clip_label("shakeNo") == ("Não", "No") and clip_label("Kick") == ("Kick", "Kick") and group_label("others") == OTHERS


if __name__ == "__main__":
    editor_small.run(globals())
