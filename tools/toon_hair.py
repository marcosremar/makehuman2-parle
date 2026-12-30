"""
    License information: data/licenses/makehuman_license.txt

    The hair step of the pilot (`toon_pilot`): which style of hair each person wears. A style is a module `tools/toon_hair_<style>.py`
    with `apply(scene)`: it grows the hair on the head as it stands in the scene and takes the old one off. Those of Rio (`scene.who`, `toon_people`) say in
    their entry what they wear, and `toon_hair_rio` makes it.

    The hair a file came with never stays in silence: it may be anybody's work. Whose entry says no style gets a `plain` look, and the log
    says so; for one of the old cast without a style here the step ends with who it is (`missing`). To compare with the old hair one says
    plainly that it is to stay, `TOON_KEEP_OLD=hair`: then the scene says so too (`scene.kept_old`), for the document of that file.
"""
import importlib
import os
from pathlib import Path

STYLE_OF = {name: style for style, names in {
    "locks": ("lucia", "dona-rosa", "sandra"),
    "curls": ("dona-marta", "claudia"),
    "tied": ("ivone", "lia", "fabio", "leo"),
    "bun": ("seu-ze", "surfista", "helena"),
    "puff": ("juliana", "bia", "renata"),
    "short": ("carlos", "heitor", "paulo", "roberto", "vendedor-mate", "andre", "marcelo", "seu-jorge", "tiao", "artista", "guia", "peladeiro", "seu-nelson", "banhista", "mariana"),
    "rio": ("seu-manoel",),
}.items() for name in names}
# Those of the old cast who get theirs from the generator of the people of Rio (`toon_hair_rio`), in the words of an entry of `toon_people`.
SAID = {"seu-manoel": {"sex": "male", "old": True, "hair": {"style": "short", "way": "back", "lift": 1.2, "quiff": 0.3, "colour": (168, 164, 160)}}}
# The styles that lie on the skin all along their edge.
CLOSED = ("short", "curls", "tied", "bun", "puff", "rio")


def plain(sex="female", old=False, colour=None):
    """The look of somebody of whom nobody said one: hair under which no skin shows, whoever paints that, in dark brown, or grey for the old."""
    colour = [int(one) for one in colour or ((150, 146, 142) if old else (78, 50, 35))]
    if sex == "female":
        return {"style": "waves", "long": 20, "lift": 0.65, "colour": colour}
    return {"style": "coils", "tall": 1.1, "colour": colour}


def settled(who):
    """The entry of a person with a style of hair in it, and what is to be said about that: None if they had one."""
    hair = who.get("hair") or {}
    if hair.get("style"):
        return who, None
    chosen = plain(who.get("sex") or "female", bool(who.get("old")), hair.get("colour"))
    return {**who, "hair": chosen}, f"nobody said a style: a plain one was chosen, {chosen['style']} in {tuple(chosen['colour'])}"


def written(name):
    """The style one of the old cast has here, if its module is there; else None."""
    style = STYLE_OF.get(name)
    return style if style and (Path(__file__).resolve().parent / f"toon_hair_{style}.py").exists() else None


def entry(name):
    """What the table says of somebody, by the name of their scene; None for the old cast, who are not in it."""
    try:
        return importlib.import_module("toon_people").person(name)
    except ImportError:
        return None


def missing(name, who=None):
    """What is missing before one of the old cast can have hair of ours, as a sentence; None if nothing is. Nothing ever is for `who` has an entry
    (in the table or a document), whatever they are called: `settled` gives them some."""
    if who is not None or written(name) or entry(name):
        return None
    style = STYLE_OF.get(name)
    why = f"tools/toon_hair_{style}.py is not there" if style else "toon_hair.STYLE_OF names no style for them"
    return f"{name} has no hair of ours: {why}. TOON_KEEP_OLD=hair keeps what the file came with, only to compare."


def kept_old():
    """Whether somebody said that the old hair is to stay."""
    return "hair" in os.environ.get("TOON_KEEP_OLD", "").replace(",", " ").split()


def paint_left(name, who=None):
    """How much of the hair painted on a person's old map the skin step leaves: "all" of it under the hair they came with, what lies
    "behind" under a style that hangs free of the neck, "none" under one that closes on the skin: there the old hairline would show.
    Nothing is left to those of the table or of a document (`who`, their entry): their scalp is painted anew."""
    if who or entry(name):
        return "none"
    style = STYLE_OF.get(name)
    return "all" if style is None else "none" if style in CLOSED else "behind"


def colour_of(name, who=None):
    """The colour (sRGB, 0..1) of the new hair a person wears, all of it as one: the mean of its palette from the root to the tip and of the tones of its
    strips. The skin step paints a beard in it, and the scalp under hanging locks. None for one who keeps the hair they came with, and
    for one of the table of whose hair nothing is seen. `who`: their entry, for a person of a document is not in the table."""
    who = who or entry(name)
    if who:
        who, _ = settled(who)
        colour = (who.get("scalp") or {}).get("colour") if who["hair"]["style"] in ("bald", "turban") else who["hair"]["colour"]
        return colour and [value / 255 for value in colour]
    style = written(name)
    if style is None:
        return None
    if name in SAID:
        return [value / 255 for value in SAID[name]["hair"]["colour"]]
    numbers = importlib.import_module(f"toon_hair_{style}").PEOPLE[name]
    palette, tone = [(0, numbers["palette"][0][1]), *numbers["palette"], (1, numbers["palette"][-1][1])], sum(numbers["tones"]) / len(numbers["tones"])
    return [tone * sum((b - a) * (one[k] + two[k]) / 2 for (a, one), (b, two) in zip(palette, palette[1:])) for k in range(3)]


def apply(scene):
    if getattr(scene, "who", None):
        scene.who, said = settled(scene.who)
        if said:
            scene.say("hair:", said)
        return importlib.import_module("toon_hair_rio").apply(scene)
    lacking = missing(scene.name)
    if lacking and not kept_old():
        raise SystemExit(lacking)
    if lacking:
        scene.kept_old = (*getattr(scene, "kept_old", ()), "hair")
        scene.say("THE OLD HAIR WAS KEPT, for comparing only:", lacking)
        return
    if scene.name in SAID:
        # Only for this one step: to the others they are still one of the old cast.
        before, scene.who = getattr(scene, "who", None), SAID[scene.name]
        try:
            return importlib.import_module("toon_hair_rio").apply(scene)
        finally:
            scene.who = before
    importlib.import_module(f"toon_hair_{written(scene.name)}").apply(scene)
