"""
    License information: data/licenses/makehuman_license.txt

    What the people of the table (`toon_people`) wear in other cities: one file a city, `tools/toon_city_<name>.py`, found by itself, so that a new one touches no other file.

        python tools/toon_cities.py                                  the cities, their looks, and what the rules have against any of them
        python tools/toon_cities.py --who ana --for paris_cafe       what she wears there
        python tools/toon_cities.py --draw [city ...]                draws the prints of the cities into data/toon_prints (wants Pillow and the free fonts of `FONTS`)
        python tools/toon_cities.py --json cidades.json              the list the game reads, as that of `toon_wardrobe`

    A look is built as those of the wardrobe are: `toon_pilot --as parle-ana-paris_cafe`, the city and the situation with a low line between them.

    Every file of a city has one table:

        CITY = dict(name="paris", called="Paris",
                    looks={"cafe": dict(of=cafe, called="café", formal=1, out=True, warm=1), ...},
                    prints={"paris-canal": dict(lines=..., font=..., wide=..., share_of_height=0.10), ...})

    `of` gives a look (`toon_people.wears`) for somebody: it is called with what `toon_wardrobe.about` tells (`her`, `years`, `manner`, the colours `own` and `with_`, `who`), as the situations of the wardrobe are.
    `prints` are as `toon_people.PRINTS` has them, their names beginning with that of the city; `share_of_height` is how wide one is seen, as a share of who wears it (`toon_prints.WIDE`).
    `drawings` (not needed) are more of what `toon_motifs.DRAWINGS` has: a name, how tall it is as a share of its width, and who draws it.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import toon_prints  # noqa: E402
import toon_slack  # noqa: E402
import toon_sculpt  # noqa: E402
import toon_wardrobe  # noqa: E402

CITIES = {told["name"]: told for told in (importlib.import_module(path.stem).CITY for path in sorted(HERE.glob("toon_city_*.py")))}
# Every look of every city by its word, `paris_cafe`.
SITUATIONS = {f"{name}_{word}": {**told, "city": name} for name, city in CITIES.items() for word, told in city["looks"].items()}
PRINTS = {name: about for city in CITIES.values() for name, about in city.get("prints", {}).items()}
DRAWINGS = {name: drawn for city in CITIES.values() for name, drawn in city.get("drawings", {}).items()}
toon_prints.WIDE.update({name: about["share_of_height"] for name, about in PRINTS.items()})
# Free fonts (the first that is there): those of Windows, which the prints of Rio are drawn with, are not on every machine.
FONTS = {"hand": ("Lobster Two:bold", "Kaushan Script", "FreeSerif:bold:italic"), "narrow": ("Yanone Kaffeesatz:bold", "Liberation Sans Narrow:bold"),
         "letter": ("Caladea:bold", "DejaVu Serif:bold"), "heavy": ("Montserrat:black", "Inter Display:black", "DejaVu Sans:bold"), "serif": ("Quattrocento:bold", "Caladea:bold", "DejaVu Serif:bold"), "sign": ("League Spartan:semibold", "Inter:medium", "DejaVu Sans")}


# What falls in folds.
DRAPES = ("tee", "long_tee", "shirt", "jumper", "dress", "skirt", "suit", "blazer", "coat", "hoodie", "bomber", "denim_jacket", "overcoat", "trench", "leather",
          "trousers", "suit_trousers", "jeans", "shorts", "denim_shorts")

# What falls by itself (`toon_drape`), in a city whose CITY says `simulated`: what hangs in folds, a dress, a skirt. (Not trousers, suits, coats and leather: seen side by side
# they lost by it. Nor what is quilted or knitted.) The tailored ones get the finer mesh alone (`toon_finer`).
FALLS = ("dress", "skirt")
TAILORED = ("suit", "blazer", "coat", "overcoat", "trench", "leather")
# And `sculpted`: trousers and shorts with folds in their mesh, by kinds and how much of them each (`toon_sculpt.MUCH`).


def look_of(who, look):
    """What somebody of the table wears for a look of a city (`paris_cafe`)."""
    if who not in toon_wardrobe.PEOPLE_BY_NAME or look not in SITUATIONS:
        raise KeyError(f"{who}, {look}: one of {', '.join(toon_wardrobe.PEOPLE_BY_NAME)}, and one of {', '.join(SITUATIONS)}")
    told = SITUATIONS[look]["of"](toon_wardrobe.about(who))
    city = CITIES[look.split("_")[0]]
    for word, kinds in (("draped", DRAPES), ("simulated", FALLS)):
        if city.get(word):
            told = with_word(told, word, city[word], kinds)
    if city.get("simulated"):
        told = with_word(told, "finer", 1.0, TAILORED)
    if city.get("slack"):
        for kind, much in toon_slack.MUCH.items():
            told = with_word(told, "slack", city["slack"] * much, (kind,))
        for kind, much in toon_slack.SLEEVES.items():
            told = with_word(told, "sleeve_slack", city["slack"] * much, (kind,))
    if city.get("sculpted"):
        for kind, much in toon_sculpt.MUCH.items():
            told = with_word(told, "sculpted", city["sculpted"] * much, (kind,))
        told = toon_sculpt.in_shade(told)
    return told


def with_word(look, word, much, kinds):
    """A look whose garments of some `kinds` have a word in their cut: `draped`, cloth that falls in large folds, `simulated`, cloth that falls by itself, `finer`, more faces, or `sculpted`, trousers with folds
    in their mesh."""
    outfit = {part: {**one, "cut": {**one.get("cut", {}), word: much}, "firm": {**one.get("firm", {}), word: much}} if part in ("top", "bottom") and one["kind"] in kinds else one
              for part, one in look["outfit"].items()}
    return {**look, "outfit": outfit}


def objections(look, word):
    """What the rules of the wardrobe have against a look."""
    return toon_wardrobe.objections(look, "formal" if SITUATIONS[word].get("formal", 0) >= 3 else None)


def listed(people=None):
    """The list the game reads: {"cities": what each is called, "situations": what each look is, "people": {person: {look: {"as", "top", "bottom", "shoes"}}}}."""
    return {"cities": {name: city["called"] for name, city in CITIES.items()},
            "situations": {word: {name: value for name, value in told.items() if name != "of"} for word, told in SITUATIONS.items()},
            "people": {who: {word: {"as": f"parle-{who}-{word}", **toon_wardrobe.in_short(look_of(who, word))} for word in SITUATIONS} for who in people or toon_wardrobe.PEOPLE_BY_NAME}}


def font_file(names):
    """The file of the first of some fonts that is on this machine, as `fc-match` finds it."""
    import subprocess

    for name in names:
        family, file = subprocess.run(["fc-match", "-f", "%{family}|%{file}", name], capture_output=True, text=True, check=True).stdout.split("|")
        if name.split(":")[0].lower() in family.lower():
            return file
    raise SystemExit(f"none of these fonts is here: {', '.join(names)}")


def draw(cities):
    """The prints of some cities (all of them if none is told) as pictures, by `toon_motifs`."""
    import toon_motifs

    toon_motifs.FONT_FOLDER, toon_motifs.FONTS = Path("/"), {word: font_file(names) for word, names in FONTS.items()}
    toon_motifs.DRAWINGS.update(DRAWINGS)
    for name, about in PRINTS.items():
        if not cities or name.split("-")[0] in cities:
            toon_prints.saved_picture(toon_prints.FOLDER / f"{name}.png", toon_motifs.print_of(about))
            print(name)


def main(argv=None):
    parser = argparse.ArgumentParser(description="What people wear in other cities.")
    parser.add_argument("--who", nargs="*", help="people by their names (all of them if none is told)")
    parser.add_argument("--for", dest="wanted", help="one look: " + ", ".join(SITUATIONS))
    parser.add_argument("--draw", nargs="*", metavar="CITY", help="draws the prints of these cities, or of all")
    parser.add_argument("--json", metavar="FILE", help="writes the list of all looks for the game")
    told = parser.parse_args(argv)
    if told.draw is not None:
        draw(told.draw)
        return 0
    if told.json:
        Path(told.json).write_text(json.dumps(listed(told.who), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return 0
    people = told.who or toon_wardrobe.PEOPLE_BY_NAME
    if told.wanted:
        for who in people:
            print(json.dumps({"who": who, "as": f"parle-{who}-{told.wanted}", **toon_wardrobe.in_short(look_of(who, told.wanted))}, ensure_ascii=False))
        return 0
    for name, city in CITIES.items():
        print(f"{city['called']}: {', '.join(f'{name}_{word}' for word in city['looks'])}")
    wrong = [(who, word, what) for who in people for word in SITUATIONS for what in objections(look_of(who, word), word)]
    for row in wrong:
        print("{} {}: {}".format(*row))
    print(f"{len(wrong)} objections")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
