"""
    License information: data/licenses/makehuman_license.txt

    The document of a person: a plain JSON file with all that was chosen for them and nothing that was worked out from it. The screen, the file for the game, the
    library, undo and many people at once all start from it, so none of them needs to know another.

    The words are those of `tools/toon_people.py` (sex, old, build, tone, eyes, brows, beard, scalp, wrinkles, freckles, blush, hair, worn, outfit: its docstring
    tells what each may say), and six more:

      base      whom one started from: a name of the library ("rio-ana-trabalho", "cast-lucia") or the path of a GLB. A document starts with all that is known of them. What
                a file does not say is as it is there, also if that becomes known only later; so what was taken off is written down as nothing (`"worn": {}`).
      shape     {slider: value from -1 to 1}; 0 is the base as it is, and is not written
      makeup    {kind: how it is}, tattoos [one after the other], mix {"of": [...]}: the lanes that make them say what is in them
      name      as it is shown

    A place in it is a path with dots: "hair.colour", "shape.nose_wide", "outfit.top.colours.cloth", "tattoos.0.size". Colours are red, green and blue, 0..255,
    lengths metres, if nothing else is said.

        person = Person.start("rio-ana-trabalho")      # or Person.read("ana.json")
        person.get("hair.colour")                      # a copy: only `set` changes something
        old = person.set("shape.nose_wide", 0.4)       # None takes a word out
        person.write("ana.json")

    In the editor nobody but `gui.toon.window.Editor.change` calls `set`: it keeps the way back.
"""
import copy
import json
import os
import re
from pathlib import Path

from core.toon import places

KIND, VERSION = "toon-person", 1
# What a person is of whom nobody said it, as in `toon_people.person`, and the words of the editor.
SILENT = {"base": "", "name": "", "job": "", "sex": "female", "old": False, "build": "average", "tone": None, "eyes": None, "brows": None, "beard": None, "scalp": None,
          "wrinkles": 0.0, "freckles": 0, "blush": 0.5, "hair": None, "worn": {}, "outfit": {}, "shape": {}, "makeup": {}, "tattoos": [], "mix": {}, "years": None, "form": "", "kept_old": []}
# Of the old cast the file does not say it (`tools/toon_pilot.py` has the same lists, but that one runs in Blender alone). Nobody else is taken for a woman or a man by the
# name of a file: who is in none of these lists has a document beside the GLB that says it, or nobody said it.
WOMEN = {"dona-rosa", "dona-marta", "lucia", "helena", "bia", "ivone", "juliana", "claudia", "lia", "mariana", "renata", "sandra"}
MEN = {"andre", "artista", "banhista", "carlos", "fabio", "guia", "heitor", "leo", "marcelo", "paulo", "peladeiro", "roberto", "seu-jorge", "seu-manoel", "seu-nelson", "seu-ze",
       "surfista", "tiao", "vendedor-mate"}
OLD = {"dona-marta", "seu-jorge", "seu-manoel", "seu-nelson", "seu-ze"}
# How their names are written, where the file can not say it.
SPELT = {"andre": "André", "claudia": "Cláudia", "fabio": "Fábio", "leo": "Léo", "lucia": "Lúcia", "seu-ze": "Seu Zé", "tiao": "Tião", "vendedor-mate": "Vendedor de mate"}


def plain(value):
    """The value as a JSON file holds it, and a copy: tuples and arrays are lists, the numbers of numpy numbers."""
    if isinstance(value, dict):
        return {str(word): plain(one) for word, one in value.items()}
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [plain(one) for one in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"{type(value).__name__} is nothing a document can hold")


def packed(value):
    """The value as the generators have it: what is a list in the file is a tuple there (a colour is a key of a dict in some of them)."""
    if isinstance(value, dict):
        return {word: packed(one) for word, one in value.items()}
    return tuple(packed(one) for one in value) if isinstance(value, list) else value


def worth_saying(words):
    """Without what is true of anybody of whom nobody said it. Whether somebody is a woman or a man stays said: else one could not tell it from what nobody knows."""
    return {word: value for word, value in words.items() if word not in SILENT or word == "sex" or value != SILENT[word]}


def not_twice(words):
    """The words of a file without a shape that is in the body already. The body of one of our own (`parle-...`) is built from the words of `form`; files of before 2026-12-31 told the same words
    once more as sliders, and laid over that body they made a stout man half as broad again. A shape somebody changed by hand is theirs and stays."""
    if words.get("shape") and words.get("form") and Path(str(words.get("base", ""))).name.startswith("parle-"):
        from core.toon import describe
        try:
            told = describe.shape_of(words["form"], words.get("years"))
        except KeyError:
            return words        # a line in words nobody knows here
        if words["shape"] == told:
            return {word: value for word, value in words.items() if word != "shape"}
    return words


class Person:
    def __init__(self, words=None):
        self.words = plain(words or {})

    # ---- where they come from

    @classmethod
    def start(cls, name):
        """Somebody to start from: a name of the library, one of the new people of Rio with their look ("rio-ana-trabalho", with or without `cast-` before it), or the path of
        a GLB. What is known of them is in the JSON file beside the GLB, else in the table of the people of Rio, else it is what the lists above and those who make the parts
        (`workshop.came_with`) know of the old cast."""
        path = places.glb(name)
        stem = path.stem if path else Path(str(name)).stem
        base = stem if places.glb(stem) == path else path.resolve().as_posix() if path else stem
        beside = path.with_suffix(".json") if path else None
        if beside and beside.is_file():
            told = json.loads(beside.read_text(encoding="utf-8"))
            if told.get("kind") == KIND:
                return cls({**not_twice(told), "base": base})
        who = re.sub("^cast-", "", stem)
        rio = cls.of_rio(who)
        if rio is not None:
            return cls({**rio, "base": base})
        from core.toon.workshop import came_with
        words = {**came_with(who), "base": base, "name": SPELT.get(who, who.replace("-", " ").title())}
        if stem != who and who in WOMEN | MEN:
            words["sex"] = "female" if who in WOMEN else "male"
            if who in OLD:
                words["old"] = True
        return cls(words)

    @staticmethod
    def of_rio(name):
        """The words of one of the people of Rio in one look, None for anybody else. What the look wears instead of every day is laid over the rest there."""
        if not name.startswith("rio-"):
            return None
        places.tools()
        try:
            import toon_people
            entry = toon_people.person(name)
        except (ImportError, KeyError):
            return None
        return worth_saying({word: value for word, value in entry.items() if word in SILENT and word != "base"})

    @classmethod
    def read(cls, path):
        words = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(words, dict) or words.get("kind") != KIND:
            raise ValueError(f"{Path(path).name} is not a person of this editor")
        if words.get("version", 1) > VERSION:
            raise ValueError(f"{Path(path).name} was written by a newer editor")
        return cls(worth_saying({**cls.of_base(words), **not_twice(words)}))

    @classmethod
    def of_base(cls, words):
        """What is known of whom they were started from."""
        return cls.start(words["base"]).words if words.get("base") else {}

    def write(self, path):
        """Writes the file whole or not at all: a full disk in the middle of it must not cost the one that was there."""
        path, beside = Path(path), Path(f"{path}.new")
        gone = {word: SILENT.get(word) for word in self.of_base(self.words) if word not in self.words}
        words = {"kind": KIND, "version": VERSION, **gone, **{word: value for word, value in self.words.items() if word not in ("kind", "version")}}
        beside.write_text(json.dumps(words, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(beside, path)

    def copy(self):
        return Person(self.words)

    # ---- one word

    def said(self, path):
        """What the document itself says there (a copy); None if nothing."""
        at = self.words
        for word in str(path).split("."):
            if isinstance(at, dict):
                at = at.get(word)
            elif isinstance(at, list) and word.isdigit() and int(word) < len(at):
                at = at[int(word)]
            else:
                return None
        return copy.deepcopy(at)

    def get(self, path, other=None):
        """What the document says there (a copy), else `other`, else what is true of somebody of whom nobody said it."""
        said = self.said(path)
        if said is None:
            words = str(path).split(".")
            said = other if other is not None else SILENT.get(path) if len(words) == 1 else 0.0 if words[0] == "shape" else None
        return copy.deepcopy(said)

    def set(self, path, value):
        """Says it, and gives back what was said there before (None: nothing). None takes the word out, and so does a slider at 0; what stood empty round it goes
        too, so two people of whom the same is true have the same document."""
        words, value = str(path).split("."), plain(value)
        if words[0] == "shape" and len(words) == 2 and value == 0:
            value = None
        way, at = [], self.words
        for word, after in zip(words[:-1], words[1:]):
            inner = at[int(word)] if isinstance(at, list) and word.isdigit() and int(word) < len(at) else at.get(word) if isinstance(at, dict) else None
            if not isinstance(inner, (dict, list)) or isinstance(inner, list) and not after.isdigit():
                if value is None:
                    return None
                inner = [] if after.isdigit() else {}
                if isinstance(at, list) and int(word) >= len(at):
                    word = str(len(at))
                    at.append(inner)
                else:
                    at[int(word) if isinstance(at, list) else word] = inner
            way.append((at, word))
            at = inner
        word = words[-1]
        if isinstance(at, list):
            number = int(word)
            old = copy.deepcopy(at[number]) if number < len(at) else None
            if value is None:
                del at[number:number + 1]
            elif number < len(at):
                at[number] = value
            else:
                at.append(value)
        else:
            old = at.pop(word, None) if value is None else at.get(word)
            if value is not None:
                at[word] = value
        for holder, name in reversed(way):
            inner = holder[int(name)] if isinstance(holder, list) else holder[name]
            if inner or isinstance(holder, list):
                break
            del holder[name]
        return old

    # ---- the whole

    def shape(self):
        """{slider: value} of those that are not at rest."""
        return self.get("shape") or {}

    def says(self, words):
        """What it says at those places ("hair", "outfit.top"), as text: the same text for two people of whom the same is true. By it one knows whether a piece that
        was made for somebody still is theirs."""
        return json.dumps({word: self.get(word) for word in sorted(words)}, sort_keys=True, ensure_ascii=False)

    def entry(self):
        """The person as the steps in Blender look somebody up (`toon_people.person`): with all that is silent, and tuples for lists."""
        return packed({**SILENT, **self.words})

    def check(self):
        """What is wrong with the document, as sentences; nothing if it can be built."""
        wrong = []
        for word, value in self.words.items():
            silent = SILENT.get(word)
            if word not in SILENT and word not in ("kind", "version"):
                wrong.append(f"nobody knows the word {word}")
            elif isinstance(silent, (dict, list, str)) and not isinstance(value, type(silent)):
                wrong.append(f"{word} is a {type(value).__name__}, not a {type(silent).__name__}")
        for name, value in (self.words.get("shape") or {}).items():
            if not isinstance(value, (int, float)) or not -1 <= value <= 1:
                wrong.append(f"the slider {name} stands at {value}, not between -1 and 1")
        for path, value in walked(self.words):
            if path[-1] in ("colour", "tip", "band", "lens", "tie", "button") or len(path) > 1 and path[-2] in ("colours", "streak_colours"):
                numbers = value if isinstance(value, list) else [value]
                flat = [one for part in numbers for one in (part if isinstance(part, list) else [part])]
                if any(not isinstance(one, (int, float)) or not 0 <= one <= 255 for one in flat):
                    wrong.append(f"{'.'.join(path)} is no colour: {value}")
        years = self.words.get("years")
        if years is not None and (isinstance(years, bool) or not isinstance(years, (int, float)) or not 0 <= years <= 110):
            wrong.append(f"years is how old somebody is, from 0 to 110, not {years}")
        if self.words.get("sex", "female") not in ("female", "male"):
            wrong.append(f"the sex is female or male, not {self.words['sex']}")
        return wrong

    def __eq__(self, other):
        return isinstance(other, Person) and self.words == other.words


def walked(value, path=()):
    """Every word that is not itself a dict, with the way to it."""
    for word, one in value.items():
        if isinstance(one, dict):
            yield from walked(one, (*path, word))
        else:
            yield (*path, word), one
