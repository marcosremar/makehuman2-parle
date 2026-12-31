"""The document of a person (`core/toon/person.py`): run with `python tests/test_editor_person.py`."""
import json
from types import SimpleNamespace

import editor_small
from editor_small import FOLDER, GLB

from core.toon import workshop
from core.toon.person import Person

# What others know of somebody by now is not looked at here.
workshop.files = lambda: []


def fails(call, *said):
    try:
        call()
    except ValueError as wrong:
        assert all(word in str(wrong) for word in said), wrong
    else:
        raise AssertionError("nothing was wrong with it")


def test_one_starts_from_a_finished_person():
    person = Person.start("cast-ana")
    assert person.get("base") == "cast-ana" and person.get("name") == "Ana", person.words
    assert Person.start("ana") == person, "with or without `cast-` before it"
    assert Person.start(str(GLB)) == person, "a GLB of the library is told by its name, so the document works on another computer"
    other = FOLDER / "somebody.glb"
    other.write_bytes(GLB.read_bytes())
    assert Person.start(str(other)).get("base") == other.as_posix(), "any other by its path"


def test_no_file_name_says_who_is_a_woman():
    """A list says it of the old cast, a table of the people of Rio, a document of anybody else; of whom none of them knows nothing is said."""
    said = {name: Person.start(name).said("sex") for name in ("cast-lia", "cast-seu-ze", "cast-ana", "cast-marcia", "carioca-h05", "lia")}
    assert said == {"cast-lia": "female", "cast-seu-ze": "male", "cast-ana": None, "cast-marcia": None, "carioca-h05": None, "lia": None}, said
    import toon_people
    for name in ("rio-ana-trabalho", "rio-tiao-trabalho"):
        assert Person.start(name).said("sex") == Person.start(f"cast-{name}").said("sex") == toon_people.person(name)["sex"], name
    beside = GLB.with_suffix(".json")
    for sex in ("male", "female"):
        Person({"sex": sex}).write(beside)
        person, read = Person.start("cast-ana"), Person.read(beside)
        beside.unlink()
        assert person.said("sex") == read.said("sex") == sex, "a woman is said to be one, too: that is not the same as nobody knowing"


def test_what_is_known_of_them_lies_beside_the_file():
    beside = GLB.with_suffix(".json")
    Person({"name": "Dona Ana", "old": True, "hair": {"style": "bun"}}).write(beside)
    person = Person.start("cast-ana")
    beside.unlink()
    assert person.get("name") == "Dona Ana" and person.get("old") is True and person.get("hair.style") == "bun" and person.get("base") == "cast-ana", person.words


def test_a_word_is_said_and_taken_out_again():
    person = Person({"base": "cast-ana"})
    before = person.copy()
    assert person.set("hair.colour", (90, 60, 40)) is None
    assert person.get("hair.colour") == [90, 60, 40] and person.set("hair.colour", [1, 2, 3]) == [90, 60, 40]
    assert person.set("hair.colour", None) == [1, 2, 3]
    assert person == before, "what stood empty round it goes too"
    assert person.set("outfit.top.colours.cloth", None) is None and person == before


def test_a_slider_at_rest_is_not_written():
    person = Person()
    assert person.get("shape.nose_wide") == 0.0
    person.set("shape.nose_wide", 0.4)
    assert person.shape() == {"nose_wide": 0.4}
    person.set("shape.nose_wide", 0)
    assert person.words == {} and person.shape() == {}
    person.set("blush", 0)
    assert person.get("blush") == 0 and Person().get("blush") == 0.5, "other words may well be 0"


def test_lists_grow_and_shrink():
    person = Person()
    person.set("tattoos.0", {"motif": "star", "size": 0.05})
    person.set("tattoos.1", {"motif": "heart"})
    person.set("tattoos.0.size", 0.08)
    assert [one["motif"] for one in person.get("tattoos")] == ["star", "heart"] and person.get("tattoos.0.size") == 0.08
    assert person.set("tattoos.0", None) == {"motif": "star", "size": 0.08}
    assert person.get("tattoos") == [{"motif": "heart"}]
    person.set("tattoos.7.motif", "wave")
    assert person.get("tattoos") == [{"motif": "heart"}, {"motif": "wave"}], "one far behind the last comes next"
    person.set("tattoos", [5])
    person.set("tattoos.0.size", 2)
    assert person.get("tattoos") == [{"size": 2}]


def test_what_one_gets_is_a_copy():
    person = Person({"hair": {"colour": [1, 2, 3]}})
    person.get("hair")["colour"][0] = 99
    person.said("hair.colour").append(4)
    assert person.get("hair.colour") == [1, 2, 3]


def test_the_file():
    path = FOLDER / "ana.json"
    person = Person({"base": "cast-ana", "name": "Ação", "shape": {"height": -0.25}})
    person.write(path)
    assert Person.read(path) == Person({**person.words, "kind": "toon-person", "version": 1})
    assert "Ação" in path.read_text(encoding="utf-8") and not list(FOLDER.glob("*.new"))
    path.write_text(json.dumps({"kind": "something else"}), encoding="utf-8")
    fails(lambda: Person.read(path), "not a person")
    path.write_text(json.dumps({"kind": "toon-person", "version": 99}), encoding="utf-8")
    fails(lambda: Person.read(path), "newer")


def test_a_shape_that_is_in_the_body_is_not_laid_over_it():
    from core.toon import describe
    path, words = FOLDER / "gordo.json", {"kind": "toon-person", "version": 1, "base": "parle-gordo-casa", "sex": "male", "years": 65, "form": "stout"}
    shape = describe.shape_of("stout", 65)
    for told, left in ((shape, {}), ({**shape, "belly": 0.9}, {**shape, "belly": 0.9})):
        path.write_text(json.dumps({**words, "shape": told}), encoding="utf-8")
        assert Person.read(path).shape() == left


def test_what_becomes_known_of_the_base_later():
    """Nobody wrote down what the old cast wears; those who make the parts tell it one after the other, and who was saved before keeps it."""
    before, after, files = FOLDER / "before.json", FOLDER / "after.json", workshop.files
    person = Person.start("cast-ana")
    person.set("blush", 0.8)
    person.write(before)
    workshop.files = lambda: [SimpleNamespace(), SimpleNamespace(came_with=lambda who: {"worn": {"glasses": {"colour": (1, 2, 3)}}} if who == "ana" else {})]
    try:
        assert Person.start("cast-ana").get("worn.glasses.colour") == [1, 2, 3] and Person.start("cast-bia").get("worn") == {}
        person = Person.read(before)
        assert person.get("worn.glasses.colour") == [1, 2, 3] and person.get("blush") == 0.8 and person.get("name") == "Ana", person.words
        person.set("worn.glasses", None)
        person.write(after)
        assert json.loads(after.read_text(encoding="utf-8"))["worn"] == {}, "that they are off is said"
        assert Person.read(after) == person and person.get("worn") == {}
    finally:
        workshop.files = files


def test_the_same_is_told_by_the_same_text():
    one, two = Person({"hair": {"style": "bun", "colour": [1, 2, 3]}, "sex": "female"}), Person({"hair": {"colour": (1, 2, 3), "style": "bun"}})
    assert one.says(("hair", "sex")) == two.says(("sex", "hair")), "the order is not told, and what is silent is"
    two.set("hair.colour", (1, 2, 4))
    assert one.says(("hair",)) != two.says(("hair",)) and one.says(("hair.style",)) == two.says(("hair.style",))


def test_the_generators_get_what_they_know():
    entry = Person({"hair": {"colour": [1, 2, 3], "streak_colours": [[[1, 1, 1], [2, 2, 2]]]}}).entry()
    assert entry["hair"]["colour"] == (1, 2, 3) and entry["hair"]["streak_colours"] == (((1, 1, 1), (2, 2, 2)),)
    assert entry["worn"] == {} and entry["sex"] == "female" and entry["blush"] == 0.5


def test_what_is_wrong_is_told():
    assert Person({"base": "x", "hair": {"colour": [1, 2, 3]}, "shape": {"height": 1.0}, "years": 62, "form": "round face"}).check() == []
    wrong = Person({"base": "x", "hare": 1, "hair": {"colour": [1, 2, 300]}, "shape": {"height": 1.5}, "sex": "?", "tattoos": {}, "years": 400, "form": 3}).check()
    assert len(wrong) == 7, wrong


if __name__ == "__main__":
    editor_small.run(globals())
