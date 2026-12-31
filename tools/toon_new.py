#!/usr/bin/env python3
"""
    License information: data/licenses/makehuman_license.txt

    New people, beside the forty-three of `toon_people`: whom nobody drew before and who are like none of those.

      python tools/toon_new.py --out FOLDER nina caio ...                              those of `toon_new_people`, finished (`--look casa`), with a picture of each
      python tools/toon_new.py --out FOLDER --as marina "mulher negra de 28 anos, alta, magra, cabelo black power, vestido amarelo"        somebody told in Portuguese
      python tools/toon_new.py --out FOLDER --random 6 --seed 1                         somebody nobody asked for by name: words thrown together (`thrown_up`), each unlike the ones before
      python tools/toon_new.py --check                                                  how near the face of each of the new ones is to whoever is most like them (`likeness`)

    `add(name, one)` lays an entry into the tables all the steps look into (`toon_people.PEOPLE` and WORDS, the wardrobe's TASTE); after that `toon_start --variant nina` and `toon_pilot --as parle-nina-casa`
    know them like any other. Nobody is added before they are asked for (`known`): the tables of the forty-three stay what they are. A phrase becomes such an entry by `from_phrase` and is kept
    as <name>.json in the folder of the result, or in the folders TOON_NEW names, where the steps find it again.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# (Before numpy: many small products of matrices, and four of these run side by side.)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(TOOLS)]
import toon_people  # noqa: E402

SKIN = 13380


def folders():
    return [Path(one) for one in os.environ.get("TOON_NEW", "").split(os.pathsep) if one]


def packed(value):
    """A colour is a key in some of the steps: what is a list in a file is a tuple here."""
    return {word: packed(one) for word, one in value.items()} if isinstance(value, dict) else tuple(map(packed, value)) if isinstance(value, list) else value


def known(name, beside=()):
    """Whether there is somebody of that name; one of the new people is laid into the tables on the way. `beside`: more folders to look in."""
    if name in toon_people.WORDS:
        return True
    import toon_new_people

    if name in toon_new_people.NEW:
        add(name, toon_new_people.NEW[name])
        return True
    for folder in [*map(Path, beside), *folders()]:
        if (folder / f"{name}.json").is_file():
            one = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
            if one.get("kind") != "toon-person":          # that is what the chain lays beside a finished file, no entry
                add(name, packed(one))
                return True
    return False


def add(name, one):
    """Lays somebody into the tables: `one` has what an entry of `toon_people.PEOPLE` has, and `years`, `form` (a line in the words of `toon_words.WORDS`), and if anybody wants `taste`."""
    import toon_heads
    import toon_new_people
    import toon_wardrobe
    import toon_words

    if not (name.isascii() and name.isalpha() and name.islower()):
        raise ValueError(f"{name}: a name here is small letters without accents")
    if name in toon_people.WORDS or name in toon_heads.PEOPLE_AND_TARGETS:
        raise ValueError(f"{name} is there already")
    toon_words.told(one["form"])
    style, own = toon_new_people.STYLE[one["sex"]], one.get("face") or by_words(one["form"])
    toon_words.NEW[name] = {"row": toon_words.on_top(style.get("row", {}), own.get("row", {})), **{part: toon_words.laid_over(style.get(part, {}), own.get(part, {})) for part in ("head", "eyes", "paint")}}
    entry = {word: value for word, value in one.items() if word not in ("years", "form", "taste", "face", "finish")}
    if entry.get("beard"):
        entry["beard"] = {"hairs": True, **entry["beard"]}
    toon_people.PEOPLE["rio-" + name] = {"old": one["years"] >= 65, "build": "average", "base": None, "job": "", "code": "", **entry}
    toon_people.WORDS[name] = (one["years"], one["form"])
    toon_wardrobe.TASTE[name] = one.get("taste", ("classic", toon_people.NAVY, toon_people.CREAM))
    toon_wardrobe.PEOPLE_BY_NAME = (*toon_wardrobe.PEOPLE_BY_NAME, name)
    if "finish" in one:
        toon_people.OWN[name] = one["finish"]
    toon_words.fill()


def by_words(form):
    """The face of somebody of whom nothing is said by hand: the outline their words tell once more by half. What is `akin` to all takes much of it back, and new people looked like brothers and sisters."""
    import toon_words

    told = toon_words.summed([(toon_words.WORDS[word], much) for word, much in toon_words.told(form)])["face"]
    return {"row": {"face": tuple(round(float(one), 3) for one in np.exp(np.clip(0.5 * told, -0.12, 0.16)))}}


# ---- told in Portuguese

# What `core/toon/describe.py` calls a thing the faces and figures here have no word for: the nearest there is (nothing: it is told as not made).
NEAREST = {"curvy": "slim waist, broad hips, a little large bust", "pear-shaped": "narrow shoulders, broad hips", "barrel-shaped": "deep chest, round belly", "giant": "very tall, strong", "of low stature": "short", "big jaw": "strong jaw, broad chin",
           "broad back": "broad shoulders", "broad waist": "a little full", "chin set forward": "strong chin", "chin set back": "weak chin", "hanging cheeks": "double chin", "low forehead": "a little broad face", "broad forehead": "heart-shaped face",
           "round eyes": "large eyes", "bulging eyes": "large eyes", "heavy lids": "a little narrow eyes", "almond eyes": "a little slanted eyes", "hooked nose": "long nose", "short legs": "long trunk", "fierce brows": "low brows", "round seat": "broad hips",
           "average": ""}
BLACK_HAIR, WHITE_FROM = (46, 34, 29), 60
LEG = dict(kind="trousers", pattern="plain", colours=dict(cloth=(62, 64, 70), button=(90, 60, 40)))
SHOE = dict(kind="sneakers", colours=dict(shoe=(240, 240, 236), detail=(240, 240, 236), sole=(244, 242, 236)))


def form_of(told):
    """(the line of the figure and the face in the words of `toon_words.WORDS`, what of it nothing here can make)."""
    import toon_words

    line, left = [], []
    for word, much in told.form:
        size = "very " if much > 1.1 else "a little " if much < 0.9 else ""
        near = word if word in toon_words.WORDS else NEAREST.get(word)
        if near is None:
            left.append(word)
        else:
            # (Of a word that stands for several each keeps its own measure.)
            line += [size + near] if "," not in near and not near.startswith(("a little ", "very ")) else near.split(", ") if near else []
    return ", ".join(dict.fromkeys(line)), left


def from_phrase(text, name="alguem"):
    """(an entry for `add`, what of the words was not understood or cannot be made) of somebody told in Portuguese."""
    import toon_new_people
    import toon_words

    told = toon_people.describe().read(text)
    sex, form, words = told.sex or "female", *form_of(told)[:1], told.words
    left, her = [*told.missed, *form_of(told)[1]], (told.sex or "female") == "female"
    hair, beard = dict(words.get("hair") or {}), dict(words.get("beard") or {})
    light = lambda colour: colour is not None and min(colour) > 105 and max(colour) - min(colour) < 30
    # Whose hair or beard is told grey or white and whose years nobody told is no youth.
    years = told.years or (WHITE_FROM + 4 if light(beard.get("colour")) or light(hair.get("colour")) else 30)
    colour = tuple(hair.get("colour") or (BLACK_HAIR if years < WHITE_FROM + 5 else (152, 147, 143)))
    if beard:
        # (The reader tells what is painted a quarter darker than the hair is.)
        beard["colour"] = tuple(min(round(part / 0.72), 236) for part in beard["colour"]) if light(beard.get("colour")) else beard.get("colour") or tuple(round(0.85 * part) for part in colour)
    if not hair.get("style"):
        hair = {"style": "waves", "long": 20, **hair} if her else {"style": "short", "way": "side", "lift": 1.4, **hair}
    if not her and hair["style"] == "waves" and hair.get("long", 20) <= 13:
        # Short hair of a man is combed; the falling locks are made for long hair.
        hair = dict(style="short", way="side", lift=1.4)
    if hair["style"] != "bald":
        hair["colour"] = colour
    if hair["style"] == "bald" and beard and light(beard["colour"]):
        # The brows of who is bald go with the beard.
        colour = tuple(round(0.85 * part) for part in beard["colour"])
    shade = tuple(max(round(0.85 * part), 20) for part in colour)
    one = dict(name=name.capitalize(), job="", sex=sex, years=int(years), form=form, tone=words.get("tone") or ("fair" if colour[0] > 150 and colour[0] - colour[2] > 60 else "light-brown"), eyes=words.get("eyes") or "brown", in_dresses=True,
               brows={"colour": tuple(round(0.75 * part) for part in colour), **{word.removeprefix("brows."): value for word, value in words.items() if word.startswith("brows.") and value is not None}}, hair=hair)
    line = (words.get("scalp") or {}).get("line")
    if hair["style"] != "bald":
        one["scalp"] = {"line": "soft" if her else "straight", **({"line": line} if line == "receding" else {}), **{word: value for word, value in (words.get("scalp") or {}).items() if word == "fade"}, "colour": shade}
    if beard and not her:
        one["beard"] = {"strength": 0.86, **beard}
    elif beard:
        left.append("barba")
    for word in ("freckles", "wrinkles", "blush"):
        if words.get(word) is not None:
            one[word] = words[word]
    worn = {word.removeprefix("worn."): value for word, value in words.items() if word.startswith("worn.") and value}
    if worn:
        one["worn"] = worn
    if hair["style"] == "waves" and hair.pop("wave", None) == 0.0:
        long = hair.get("long", 20)
        one["finish"] = dict(scalp=dict(line="parted"), hair=dict(toon_new_people.BOB) if long <= 13 else dict(toon_new_people.STRAIGHT, hem=round(float(np.interp(long, (13, 20, 31), (147, 142, 134))), 1)))
    outfit = {part: words[f"outfit.{part}"] for part in ("top", "bottom", "shoes") if words.get(f"outfit.{part}")}
    if "top" not in outfit:
        outfit = {"top": dict(kind="tee", pattern="plain", colours=dict(cloth=(70, 110, 130))), **outfit}
    if "bottom" not in outfit and outfit["top"]["kind"] != "dress":
        outfit["bottom"] = dict(LEG)
    outfit.setdefault("shoes", dict(SHOE))
    sea = toon_people.swim((40, 110, 130), edge=(244, 242, 236)) if her else (None, toon_people.shorts((40, 110, 130)))
    one["looks"] = dict(trabalho=dict(outfit=outfit), casa=dict(outfit=outfit), praia=toon_people.wears(*sea, toon_people.flipflops((40, 110, 130), insole=(244, 242, 236))))
    if form:
        toon_words.told(form)
    return one, left


# ---- thrown together

FACES = ("round face", "oval face", "long face", "square face", "heart-shaped face", "broad face, soft jaw", "narrow face, high cheekbones")
NOSES = ("small nose", "broad nose", "thin nose", "round nose", "snub nose", "large nose", "flat nose", "long nose, a little thin nose")
MOUTHS = ("full lips", "a little thin lips", "wide mouth", "a little small mouth", "smiling mouth", "very full lips")
LOOKING = ("large eyes", "a little narrow eyes", "slanted eyes", "deep-set eyes", "eyes set wide", "")
BODIES = ("slim", "tall, slim", "athletic", "a little full", "stout", "short, a little full", "tall, strong", "full, broad shoulders", "")
CLOTHS = ((70, 120, 96), (188, 60, 58), (40, 70, 110), (236, 170, 50), (150, 110, 170), (236, 150, 130), (30, 140, 140), (238, 226, 200), (60, 62, 70), (120, 160, 200))


def thrown_up(seed, sex=None):
    """An entry for `add` thrown together: the same seed always gives the same person. Skin, hair and iris are thrown each for itself, but light hair and light eyes only where there are such people."""
    throw = np.random.default_rng(seed)
    one_of = lambda some: some[int(throw.integers(len(some)))]
    sex, years = sex or ("female", "male")[seed % 2], int(np.clip(throw.normal(36, 15), 18, 76))
    her, tone = sex == "female", one_of(tuple(toon_people.TONES))
    dark = list(toon_people.TONES).index(tone) < 6
    colour = (150, 145, 140) if years > 60 else one_of(((46, 34, 29), (58, 39, 29)) if dark else ((46, 34, 29), (84, 55, 38), (122, 82, 54), (168, 124, 72), (160, 74, 38)))
    form = ", ".join(filter(None, (one_of(BODIES), one_of(FACES), one_of(NOSES), one_of(MOUTHS), one_of(LOOKING))))
    curly = ({"style": "afro", "tall": 3.6, "clump": 1.2, "grid": 24}, {"style": "box_braids", "long": 30, "locks": 100}, {"style": "curls", "long": 18}, {"style": "cornrows", "locks": 11, "ends": 0, "bun": 2.9}) if her else (
        {"style": "coils", "tall": 1.0}, {"style": "dreads", "long": 14}, {"style": "bald"}, {"style": "cornrows", "locks": 9, "ends": 3})
    smooth = ({"style": "waves", "long": 31}, {"style": "waves", "long": 13}, {"style": "ponytail", "long": 24}, {"style": "curls", "long": 18}) if her else (
        {"style": "short", "way": "side", "lift": 1.4}, {"style": "short", "way": "back", "lift": 1.8}, {"style": "short", "way": "front", "lift": 1.9, "quiff": 0.8}, {"style": "bald"})
    hair = dict(one_of(curly if dark else smooth))
    one = dict(name=f"N{seed}", job="", sex=sex, years=years, form=form, tone=tone, eyes=one_of(("dark", "brown", "light-brown") if dark else ("brown", "honey", "green", "blue", "grey")), in_dresses=True,
               brows=dict(thick=round(float(throw.uniform(0.85, 1.35)), 2), arch=round(float(throw.uniform(0.8, 1.15)), 2), colour=tuple(round(0.75 * part) for part in colour)), hair=hair)
    if hair["style"] != "bald":
        hair["colour"], one["scalp"] = colour, dict(line="soft" if her else "straight", colour=tuple(round(0.85 * part) for part in colour))
    if hair["style"] == "waves":
        one["finish"] = dict(scalp=dict(line="parted"), hair=dict(toon_new_people().BOB if hair["long"] < 20 else {**toon_new_people().STRAIGHT, "swing": one_of((0.0, 0.045))}))
    if not her and throw.random() < 0.5:
        one["beard"] = dict(kind=one_of(("full", "goatee", "stubble", "moustache")), strength=0.82, colour=tuple(round(0.95 * part) for part in colour) if years <= 60 else (222, 217, 212))
    if throw.random() < 0.25:
        one["worn"] = dict(glasses=dict(shape=one_of(("round", "square")), colour=one_of(((40, 40, 46), (120, 40, 50), (90, 60, 40)))))
    cloth = one_of(CLOTHS)
    top = toon_people.dress(cloth) if her and throw.random() < 0.25 else toon_people.tee(cloth) if her or throw.random() < 0.6 else toon_people.shirt(cloth)
    outfit = toon_people.wears(top, None if top["kind"] == "dress" else toon_people.jeans(one_of(("blue", "dark", "light", "black"))), toon_people.sneakers((240, 240, 236)))
    one["looks"] = dict(trabalho=outfit, casa=outfit, praia=toon_people.wears(*(toon_people.swim(cloth) if her else (None, toon_people.shorts(cloth))), toon_people.flipflops(cloth, insole=(244, 242, 236))))
    return one


def toon_new_people():
    import toon_new_people as people

    return people


# ---- how new they are

def face_of(name):
    """The skin of the face of somebody (n x 3), in gaps between the eyes from the middle between them: what is before the ears, from the chin to over the brows."""
    import toon_heads
    import toon_start

    known(name)
    points = toon_start.shaped(toon_people.PEOPLE["rio-" + name]["sex"], variant=name)
    marks = toon_heads.marks_of(points)
    return (points[:SKIN] - marks.middle) / marks.unit


def of_face(points):
    """Which points of the net that is: told once, by the plain head, so that they are the same in all."""
    # (Metres before the turn: x aside, y up, z ahead.)
    return (np.abs(points[:, 0]) < 1.0) & (points[:, 1] < 0.7) & (points[:, 1] > -1.6) & (points[:, 2] > -0.9)


def likeness(names, others):
    """{name: (how far the face is from the one most like it, in hundredths of the gap between the eyes, who that is)}: the mean distance of the points of the two faces."""
    from concurrent.futures import ProcessPoolExecutor

    everybody = list(dict.fromkeys([*names, *others]))
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        faces = dict(zip(everybody, pool.map(face_of, everybody)))
    sex = {name: toon_people.PEOPLE["rio-" + name]["sex"] for name in everybody if known(name)}
    which = of_face(np.mean(list(faces.values()), axis=0))
    out = {}
    for name in names:
        far = [(100 * float(np.linalg.norm((faces[name] - faces[other])[which], axis=1).mean()), other) for other in everybody if other != name and sex[other] == sex[name]]
        out[name] = min(far)
    return out


def check():
    old, new = list(toon_people.WORDS), list(toon_new_people().NEW)
    found = likeness([*new, *old], [])
    usual = sorted(found[name][0] for name in old)
    print(f"the {len(old)} of before: each is {usual[0]:.1f} to {usual[-1]:.1f} from whoever is most like them, {np.median(usual):.1f} in the middle")
    for name in new:
        far, other = found[name]
        print(f"{name:10s} {far:5.1f} from {other}{'' if far >= usual[0] else '   TOO LIKE'}")
    return all(found[name][0] >= usual[0] for name in new)


# ---- from the words to the file

def finished(name, sex, out, look, views):
    """Runs the chain for somebody: <out>/<name>/<name>.glb with their document beside it, and pictures. Whether all went well."""
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    around = {**os.environ, "TOON_CAST": str(folder), "TOON_OUT": str(folder / "work"), "TOON_SLOT": "", "TOON_NEW": os.pathsep.join([str(out), *map(str, folders())])}
    with open(folder / "log.txt", "w", encoding="utf-8") as log:
        for command in ([str(TOOLS / "toon_start.py"), str(folder), "--only", sex, "--variant", name],
                        [str(TOOLS / "toon_pilot.py"), "--", str(folder / f"{name}.glb"), "--as", f"parle-{name}-{look}", *(["--photos", str(folder), "--views", views] if views else [])]):
            if subprocess.run([sys.executable, *command], env=around, stdout=log, stderr=subprocess.STDOUT).returncode:
                return False
    return True


def main(argv=None):
    asked = argparse.ArgumentParser(description="New people")
    asked.add_argument("who", nargs="*", help="names of toon_new_people, or with --as one phrase")
    asked.add_argument("--out", type=Path)
    asked.add_argument("--as", dest="name", help="the name of whoever the phrase tells")
    asked.add_argument("--random", type=int, default=0)
    asked.add_argument("--seed", type=int, default=1)
    asked.add_argument("--look", default="casa")
    asked.add_argument("--views", default="donobusto,donocorpo")
    asked.add_argument("--check", action="store_true")
    told = asked.parse_args(argv)
    if told.check:
        return 0 if check() else 1
    if not told.out or not (told.who or told.random):
        asked.error("wanted: --out FOLDER and names, or --as NAME \"a phrase\", or --random N")
    told.out = told.out.resolve()
    told.out.mkdir(parents=True, exist_ok=True)
    entries = {}
    if told.name:
        entries[told.name], left = from_phrase(" ".join(told.who), told.name)
        if left:
            print("not understood, or nothing here can make it:", ", ".join(left))
    for number in range(told.random):
        seed = told.seed + number
        entries["novo" + "".join(chr(97 + int(digit)) for digit in str(seed))] = thrown_up(seed)
    for name, one in entries.items():
        place = told.out / f"{name}.json"
        add(name, one)
        place.write_text(json.dumps(one, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    names = list(entries) or told.who
    for name in names:
        if not known(name):
            asked.error(f"nobody knows {name}: there are {', '.join(toon_new_people().NEW)}")
    good = True
    for name in names:
        fine = finished(name, toon_people.PEOPLE["rio-" + name]["sex"], told.out, told.look, told.views)
        print(f"{name}: {'ok' if fine else 'WRONG, see log.txt'} {told.out / name}", flush=True)
        good &= fine
    return 0 if good else 1


if __name__ == "__main__":
    sys.modules.setdefault("toon_new", sys.modules[__name__])       # run as a program it is the same module for the others
    raise SystemExit(main())
