"""What `tools/native_mouth_publish.py` makes of the tokens of a few people. Needs numpy only."""
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import native_mouth  # noqa: E402
import native_mouth_publish as publish  # noqa: E402


def person(name, vowels, shift=0.0):
    """`vowels`: (phone, word, what follows, opening, how many)."""
    rest = {measure: 0.5 for measure in native_mouth.MEASURES}
    said = [{"phone": phone, "word": word, "before": "t", "after": after, "from": 0.0, "to": 0.1, "speaker": name, "language": "en", "middle": {**rest, "open": opening + shift},
             "curve": {**{measure: [0.5] * 20 for measure in rest}, "open": [opening + shift] * 20}} for phone, word, after, opening, many in vowels for _ in range(many)]
    return {"speaker": name, "language": "en", "rest": rest, "tokens": said}


def published(*people):
    with tempfile.TemporaryDirectory() as folder:
        files = [Path(folder) / f"{one['speaker']}.json" for one in people]
        for file, one in zip(files, people):
            file.write_text(json.dumps(one), encoding="utf-8")
        return publish.publish(files, "en")


def test_the_names_the_r_and_the_hesitation():
    out = published(*(person(name, [("ɑ", "hot", "t", 0.1, 5), ("ɑː", "calm", "m", 0.1, 5), ("ɑ", "start", "ɹ", 0.2, 9), ("ɐ", "uh", "", 0.3, 9), ("ɔj", "going", "ŋ", 0.3, 9)]) for name in "abc"))
    assert set(out["vowels"]) == {"ɑ", "ɑɹ"} and out["vowels"]["ɑ"]["all"]["open"][0] == 0.1 and out["vowels"]["ɑ"]["speakers"] == 3
    assert out["vowels"]["ɑ"]["beside"]["after"] == {"t": 15, "m": 15}


def test_who_says_a_vowel_too_seldom_does_not_count():
    out = published(person("a", [("æ", "had", "d", 0.1, 20)]), person("b", [("æ", "had", "d", 0.1, 20)], 0.02), person("c", [("æ", "had", "d", 0.9, 3)]))
    assert out["vowels"]["æ"]["speakers"] == 2 and out["vowels"]["æ"]["all"]["open"][0] == 0.11 and out["short"] == {"æ": 43}
    assert out["curves"]["æ"]["speakers"] == 2 and out["curves"]["æ"]["open"] == [0.11] * 20 and out["curves"]["æ"]["wide"] == [1.0] * 20


def test_nothing_of_one_person_is_in_the_repository():
    """The tables are of all speakers together, and the lists of sources hold only what a licence asks to be named."""
    folder = Path(__file__).resolve().parents[1] / "data/native_mouth"
    for file in folder.glob("*.json"):
        told = json.loads(file.read_text(encoding="utf-8"))
        if file.stem.startswith("sources-"):
            assert set(told) <= {"speakers", "origin_said", "credits"} and all(set(one) <= {"title", "author", "licence", "address", "nasa_id"} for one in told["credits"]), file.name
        else:
            assert not re.search(r'"(by_speaker|people|(pt|fr|en)-\d+)"', json.dumps(told)), file.name


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
