"""New people beside the forty-three (`tools/toon_new.py`): run with `python tests/test_toon_new.py` (plain Python with numpy; some seconds)."""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "tools"), str(HERE)]
import toon_figure  # noqa: E402
import toon_heads  # noqa: E402
import toon_new  # noqa: E402
import toon_new_people  # noqa: E402
import toon_people  # noqa: E402
import toon_words  # noqa: E402

LOOKS = toon_people.LOOKS


def test_nobody_is_added_before_they_are_asked_for():
    assert len(toon_people.WORDS) == 43 and not set(toon_new_people.NEW) & set(toon_people.WORDS)
    before = toon_words.of("sofia")
    assert toon_new.known("nina") and len(toon_people.WORDS) == 44
    assert toon_words.of("sofia") == before, "somebody new changes nobody else"
    assert "nina" in toon_heads.TARGETS and "nina" in toon_figure.FIGURES
    assert not toon_new.known("ninguem")


def test_a_name_that_is_taken_is_refused():
    for name in ("sofia", "mei", "Ana Maria"):          # one of the table, one of the heads made by hand, and no name for a file
        try:
            toon_new.add(name, toon_new_people.NEW["yumi"])
        except ValueError:
            continue
        raise AssertionError(name)


def test_everybody_new_has_their_looks():
    for name in toon_new_people.NEW:
        assert toon_new.known(name), name
        for look in LOOKS:
            who = toon_people.person(f"parle-{name}-{look}")
            assert who["person"] == "parle-" + name and who["outfit"] and who["tone"] == toon_new_people.NEW[name]["tone"], (name, look)
    assert toon_people.person("parle-aisha-casa")["outfit"]["top"]["kind"] == "dress"
    assert toon_people.person("parle-sofia-casa")["outfit"]["top"]["kind"] != "dress"


def test_the_corners_of_the_mouth_go_up():
    for name in toon_new_people.NEW:
        toon_new.known(name)
        assert toon_heads.TARGETS[name]["head"]["relief"]["corner_up"] > 0, name


def test_a_phrase_becomes_somebody():
    one, left = toon_new.from_phrase("homem negro, careca, barba branca")
    assert not left and one["sex"] == "male" and one["tone"] == "deep-warm" and one["hair"] == {"style": "bald"} and one["years"] >= 60
    assert one["beard"]["kind"] == "full" and min(one["beard"]["colour"]) > 200, one["beard"]
    one, left = toon_new.from_phrase("mulher de 28 anos, negra, alta, rosto oval, cabelo black power, vestido amarelo florido")
    assert not left and one["years"] == 28 and "tall" in one["form"] and one["hair"]["style"] == "afro" and one["looks"]["casa"]["outfit"]["top"]["kind"] == "dress"
    one, left = toon_new.from_phrase("moça ruiva, cabelo comprido liso, mãos grandes")
    assert left == ["large hands"] and one["tone"] == "fair" and one["finish"]["hair"]["swing"] == 0
    # What stays unknown is said, and a wish that stands for several words is one line that can be read.
    one, left = toon_new.from_phrase("mulher curvilínea, corpo de barril, olhos redondos, xispeteó")
    assert "xispeteó" in " ".join(left) and toon_words.told(one["form"])


def test_a_phrase_is_found_again_as_a_file():
    one, _ = toon_new.from_phrase("homem de 50 anos, gordo, bigode, camisa azul", "tadeu")
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "tadeu.json").write_text(json.dumps(one), encoding="utf-8")
        assert not toon_new.known("tadeu") and toon_new.known("tadeu", (folder,))
        who = toon_people.person("parle-tadeu-casa")
        assert who["beard"]["kind"] == "moustache" and who["outfit"]["top"]["kind"] == "shirt"
        # And opened as the editor opens them, from the document beside the finished file.
        (Path(folder) / "aberto.json").write_text(json.dumps(toon_people.document(who)), encoding="utf-8")
        assert toon_people.person(f"{folder}/aberto.json")["tone"] == who["tone"]


def test_the_same_seed_gives_the_same_person_and_every_one_can_be_told():
    assert toon_new.thrown_up(5) == toon_new.thrown_up(5)
    seen = set()
    for seed in range(200):
        one = toon_new.thrown_up(seed)
        toon_words.told(one["form"])
        assert one["tone"] in toon_people.TONES and one["eyes"] in toon_people.EYES and 18 <= one["years"] <= 76
        seen.add(repr((one["form"], one["tone"], one["hair"])))
    assert len(seen) > 195
    toon_new.add("sorteada", toon_new.thrown_up(2))
    assert toon_people.person("parle-sorteada-casa")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
