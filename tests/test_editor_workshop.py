"""Who makes the quick pieces, and the library (`core/toon/workshop.py`, `core/toon/library.py`): run with `python tests/test_editor_workshop.py`."""
import json
from dataclasses import replace
from types import SimpleNamespace

import editor_small
from editor_small import FOLDER, GLB

from core.toon import library, workshop
from core.toon.figure import Figure, factor
from core.toon.person import Person

ASKED = []


def make(part, person, figure, quick=True):
    ASKED.append(part)
    return [replace(figure.own[part][0], name=f"{part}-{len(ASKED)}", tint=(1, 0, 0, 1))]


HAIR = SimpleNamespace(READS={"hair": ("hair", "worn"), "brows": ("brows",)}, make=make,
                       tinted=lambda part, person, made, pieces: {piece.name: factor(person.get("hair.colour"), made.get("hair.colour")) for piece in pieces} if made.get("hair.colour") else None)


def shop():
    ASKED.clear()
    start = Person({"base": "cast-ana", "hair": {"style": "bun", "colour": [100, 80, 60]}})
    return workshop.Workshop(Figure.read(GLB, images=False), start, {"hair": HAIR, "brows": HAIR}), start.copy()


def test_only_what_hangs_on_the_change():
    here, person = shop()
    assert here.wanted(person) == [], "as the file has them nothing is to be made"
    person.set("hair.style", "afro")
    assert here.wanted(person) == ["hair"] and here.wanted(person, ["brows.thick"]) == [] and here.wanted(person, ["hair.style"]) == ["hair"] and here.wanted(person, ["hair"]) == ["hair"]
    person.set("brows", {"thick": 1.2})
    assert here.wanted(person, ["hair.style", "brows.thick"]) == ["hair", "brows"], "in the order they are made in"


def test_made_kept_and_given_back():
    here, person = shop()
    own = here.figure.piece("hair")
    person.set("hair.style", "afro")
    assert not here.quickly("hair", person)
    here.put("hair", person, here.make("hair", person))
    first = here.figure.piece("hair")
    assert first.name == "hair-1" and here.wanted(person) == []
    person.set("hair.style", "puffs")
    here.put("hair", person, here.make("hair", person))
    person.set("hair.style", "afro")
    assert here.wanted(person) == ["hair"] and here.quickly("hair", person) and here.figure.piece("hair") is first and ASKED == ["hair", "hair"], "what was made is not made twice"
    person.set("hair.style", "bun")
    assert here.quickly("hair", person) and here.figure.piece("hair") is own and here.wanted(person) == []


def test_who_comes_later_sees_what_came_before():
    """Glasses that are pushed up lie on the hair: on the new one, if both are made."""
    seen = []

    def glasses(part, person, figure, quick=True):
        seen.append(figure.piece("hair").name)
        return [replace(figure.own["worn"][0], name="glasses")]

    here, person = shop()
    here = workshop.Workshop(here.figure, person, {"worn": SimpleNamespace(READS={"worn": ("worn", "hair")}, make=glasses), "hair": HAIR})
    person.set("hair.style", "afro")
    assert here.wanted(person) == ["hair", "worn"]
    for part in here.wanted(person):
        here.put(part, person, here.make(part, person))
    assert seen == ["hair-1"] and here.wanted(person) == []


def test_a_colour_at_once():
    here, person = shop()
    person.set("hair.colour", [200, 80, 60])
    assert not here.quickly("hair", person), "it is shown, but it still has to be made"
    red, green, blue = here.figure.tints[here.figure.piece("hair").name]
    assert red > 2 and abs(green - 1) < 1e-9 and abs(blue - 1) < 1e-9
    here.put("hair", person, here.make("hair", person))
    assert not here.figure.tints, "the new piece has the colour itself"
    made = here.figure.piece("hair")
    person.set("hair.colour", [20, 20, 20])
    assert not here.quickly("hair", person) and here.figure.tints
    person.set("hair.colour", [200, 80, 60])
    assert here.wanted(person) == ["hair"] and here.quickly("hair", person) and not here.figure.tints and here.figure.piece("hair") is made, "tried, and back to the one it had"
    assert here.wanted(person) == [] and ASKED == ["hair"]
    person.set("hair.colour", [100, 80, 60])
    assert here.quickly("hair", person) and not here.figure.tints


def test_not_everything_is_kept():
    here, person = shop()
    before, workshop.KEPT = workshop.KEPT, 1
    for style in ("afro", "puffs", "curls"):
        person.set("hair.style", style)
        here.put("hair", person, here.make("hair", person))
    workshop.KEPT = before
    assert len(here.kept) == 1


def test_a_file_that_cannot_be_read_stops_nobody():
    import contextlib
    import io
    import core.toon.parts as parts
    folder = FOLDER / "parts"
    folder.mkdir()
    (folder / "broken_one.py").write_text("import nothing_of_that_name\n", encoding="utf-8")
    (folder / "good_one.py").write_text("READS = {'lashes': ('makeup',)}\n", encoding="utf-8")
    there, parts.__path__ = parts.__path__, [str(folder)]
    said = io.StringIO()
    with contextlib.redirect_stderr(said):
        found = workshop.makers()
    parts.__path__ = there
    assert set(found) == {"lashes"} and "nothing_of_that_name" in said.getvalue()


def test_the_library():
    assert [(entry.name, entry.title, entry.own, entry.picture) for entry in library.entries()] == [("cast-ana", "Ana", False, None)]
    person = Person({"base": "cast-ana", "name": "Dona Tião 2"})
    path = library.save(person)
    path.with_suffix(".png").write_bytes(b"x")
    assert path.name == "dona-tiao-2.json" and library.save(person, path) == path and library.save(person).name == "dona-tiao-2-2.json"
    copied = library.twice(path)
    assert Person.read(copied).get("name") == "Dona Tião 3" and copied.with_suffix(".png").read_bytes() == b"x", copied
    assert {entry.name for entry in library.entries() if entry.own} == {"dona-tiao-2", "dona-tiao-2-2", "dona-tiao-3"}
    library.forget(path)
    assert {entry.name for entry in library.entries() if entry.own} == {"dona-tiao-2-2", "dona-tiao-3"} and (path.parent / "lixo" / path.name).is_file()
    assert [entry.name for entry in library.without_picture()] == ["cast-ana"]
    library.PICTURES.mkdir(parents=True)
    (library.PICTURES / "cast-ana.png").write_bytes(b"x")
    assert library.without_picture() == [] and library.entries()[-1].picture == library.PICTURES / "cast-ana.png"
    # Whoever still has the hair or the clothes of an old file waits till they are made anew.
    beside = GLB.with_suffix(".json")
    there = beside.read_bytes() if beside.is_file() else None
    try:
        for kept, shown in (([], True), (["hair"], False)):
            beside.write_text(json.dumps({"kind": "toon-person", "version": 1, "name": "Ana", "kept_old": kept}), encoding="utf-8")
            assert any(entry.name == "cast-ana" for entry in library.entries()) == shown, kept
        assert Person.start("cast-ana").check() == [], "by the name one can open them still: who is made from them must not be lost"
    finally:
        beside.unlink() if there is None else beside.write_bytes(there)
    try:
        library.forget(GLB)
    except ValueError:
        pass
    else:
        raise AssertionError("that one is not one's own")


if __name__ == "__main__":
    editor_small.run(globals())
