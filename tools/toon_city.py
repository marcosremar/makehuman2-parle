"""
    License information: data/licenses/makehuman_license.txt

    The words the files of the cities (`toon_city_<name>.py`, see `toon_cities`) have in common, beside those of `toon_people` and `toon_wardrobe`: more cloths and shoes, and what is worn over the clothes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_people  # noqa: E402
from toon_people import PEOPLE, pattern, sneakers  # noqa: E402
from toon_wardrobe import kept  # noqa: E402

# One of these at a time.
HATS = ("hat", "cap", "beret", "flatcap", "beanie")
# Hair that a hat would have to press flat.
FULL = ("curls", "afro", "puffs", "turban", "ponytail")


def with_on(p, **things):
    """What is worn on the head, in the ears and over the clothes: that of every day, and these; a hat takes the place of a cap, and None takes a thing off."""
    worn = {**kept(p.who), **things}
    if any(things.get(word) for word in HATS):
        worn = {word: how for word, how in worn.items() if word not in HATS or word in things}
    return {word: how for word, how in worn.items() if how is not None}


def shirt(cloth, **cut):
    """A shirt of the city: its collar is turned down all round, close to the neck, where that of Rio stands open behind. (`firm`: words of its cut that hold on everybody.)"""
    neat = dict(stand=(0.017, 0.017), leaf=(0.048, 0.034), leaf_to=0.90, uneven=(0.0, 0.0), slant=8.0, even=True, off=(0.0060, 0.0045))
    garment = toon_people.shirt(cloth)
    return {**garment, "cut": {**garment.get("cut", {}), **neat, **cut}, "firm": {**neat, **cut}}


# The folds of an apron, from its one side to the other: where (radians from the middle), how deep, how far it leans.
PLEATS = ((-1.32, 0.9, 0.10), (-0.86, 1.0, -0.10), (-0.44, 0.5, 0.06), (0.02, 0.8, -0.12), (0.52, 1.1, 0.10), (0.92, 0.5, 0.04), (1.30, 1.0, -0.08))


def aproned(garment, colour, long=0.80, waist=False, **more):
    """The apron of a café, tied round the hips over the shirt, whose hem goes in under its band, or round the `waist`, which it draws in; it falls in a few folds and has a pocket sewn on."""
    told = dict(long=long, up=0.012, half=88.0, band=0.030, tucked=True, folds=0.0180, pinch=0.014, pleats=PLEATS, gathers=0.0026, bow=0.045, round=0.10, pocket=(0.085, 0.115, 0.065))
    if waist:
        told.update(folds=0.0190)
    told.update(more)
    close = dict(docked=0.108, waist=0.03, swing=None, hang=(0.30, 0.0, 0.20), drape=0.0, tail=(0.0, 2)) if waist else dict(docked=0.018, tail=(0.045, 2))
    return {**garment, "colours": {**garment["colours"], "apron": colour, "cord": tuple(int(ink + 0.07 * (255 - ink)) for ink in colour), "shade": tuple(int(0.45 * ink) for ink in colour)}, "cut": {**garment.get("cut", {}), **close, "apron": told}}


# Of what the buckle of a belt is.
BRASS = (206, 168, 92)


def dress(cloth):
    """One of the dresses of a city: with a buckle of brass on its belt."""
    gown = toon_people.dress(cloth)
    return {**gown, "colours": {**gown["colours"], "button": BRASS}}


def tucked(top, below, band=None):
    """A top put into a skirt: the skirt begins in the waist with its band, of the colour `band`, over the top, which lies close there."""
    below = {**below, "colours": {**below["colours"], "button": BRASS, **({"band": band} if band else {})}}
    close = dict(docked=0.110, swing=None, hang=(0.30, 0.0, 0.20), waist=0.03, drape=0.0, tail=None, off_legs=None, under_hips=0.0)
    return {**top, "whole": True, "cut": {**top.get("cut", {}), **close}}, {**below, "whole": True, "cut": {**below.get("cut", {}), "belted": True, "band": (0.036, 0.0060, 0.0)}}


def curly(p):
    """Whether a hat would have to press a head full of hair flat."""
    return PEOPLE["rio-" + p.who]["hair"]["style"] in FULL


def unlike(cloth, *below):
    """The first of these trousers whose colour is plainly another than that of this garment's cloth (a trouser nearly of the colour of the jacket looks like a suit gone wrong), or the last of them."""
    ink = cloth["colours"]["cloth"] if isinstance(cloth, dict) else cloth
    far = [trouser for trouser in below if sum(abs(a - b) for a, b in zip(ink, trouser["colours"]["cloth"])) >= 60]
    return (far or below[-1:])[0]


# ---- cloths (`toon_cloths_tiles`)

def tweed(cloth, stripe, repeat=0.045): return pattern("herringbone", dict(cloth=cloth, stripe=stripe), repeat=repeat)
def small_check(cloth, stripe, repeat=0.034): return pattern("houndstooth", dict(cloth=cloth, stripe=stripe), repeat=repeat)
def plaid(cloth, stripe, other, line, repeat=0.105): return pattern("plaid", dict(cloth=cloth, stripe=stripe, other=other, line=line), repeat=repeat)


# ---- shoes

def flats(shoe, bow=None): return dict(kind="flats", colours=dict(shoe=shoe, sole=(60, 48, 42), bow=bow or shoe))
def loafers(shoe): return dict(kind="loafers", colours=dict(shoe=shoe, rubber=tuple(int(0.6 * part) for part in shoe), sole=(48, 38, 34), inside=(150, 112, 80)))
def boots(shoe): return dict(kind="boots", colours=dict(shoe=shoe))
def rope_soles(shoe): return sneakers(shoe, detail=shoe, sole=(214, 188, 140))
