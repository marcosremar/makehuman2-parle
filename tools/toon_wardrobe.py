"""
    License information: data/licenses/makehuman_license.txt

    The wardrobe of the people of Rio (`toon_people`): one place that says what somebody wears where, and in which weather.

        python tools/toon_wardrobe.py --who katia --for festa                        what she wears to a party
        python tools/toon_wardrobe.py --who tiao --weather rain --hour 18            what he goes out in now
        python tools/toon_wardrobe.py --json docs/cartoon/guarda-roupa.json          the list the game reads: person -> situation -> look
        python tools/toon_wardrobe.py --check                                        every look of everybody by the rules below

    `look_of(who, situation)` gives a look as the table of the people has one (`toon_people.wears`: the garments, and what is worn on the head where that is another). The three they have there, `trabalho`,
    `casa` and `praia`, are theirs word for word; the others are made here, each by a function of SITUATIONS from who it is for: man or woman, how old, and what is said of them in TASTE, a manner
    and two colours of their own. What somebody has of their own for a situation, and no rule would give, stands in OWN_LOOKS. Nothing is thrown: who asks twice gets the same, and so does another machine.

    The new looks are built as the old ones are: `toon_pilot --as parle-katia-festa` (`toon_people.person` asks here for a look it does not have).

    `situation_for(who, wanted, weather, hour, formality)` chooses: rain and cold change what one goes out in, but not what one works, sleeps or marries in; and `outfit_for` gives that look at once.
    `objections(look)` are the rules on what goes with what. A look that breaks one is not worn: `look_of` falls back on the garments of a plainer one (`PLAINER`) till nothing is wrong.
"""
import argparse
import colorsys
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_people import (  # noqa: E402
    BLACK, BLUE, BROWN, CORAL, CREAM, GOLD, GREEN, GREY, LILAC, LIME, LOOKS, NAVY, ORANGE, PEOPLE, PINE, PINK, RED, SAND, SKY, TEAL, WHITE, WINE, WORDS, YELLOW, checks, chintz, denim_shorts, confetti, dots,
    dress, dress_shoes, flipflops, foliage, heels, jeans, made, shirt, shorts, slides, slivers, sneakers, stripes, suit, tee, trousers, wears)

# How each of them dresses (`classic`: quiet and well cut, `bold`: colours and patterns, `sporty`, `young`: loose, of the street), their own colour, and the one that goes with it.
TASTE = {
    "rafael": ("classic", NAVY, WINE), "bruno": ("sporty", TEAL, CORAL), "thiago": ("classic", (62, 66, 76), GOLD), "diego": ("young", (96, 146, 52), YELLOW), "marcos": ("classic", (92, 122, 150), (150, 84, 50)),
    "lucas": ("sporty", BLUE, YELLOW), "pedro": ("bold", RED, CREAM), "gabriel": ("young", (58, 60, 70), LIME), "carlos": ("classic", TEAL, (52, 52, 58)), "joao": ("sporty", GREEN, WHITE),
    "rafa": ("classic", (56, 120, 150), SAND), "manoel": ("classic", (84, 112, 88), (150, 128, 96)), "jorge": ("bold", RED, WHITE), "tiao": ("bold", WINE, GOLD), "nelson": ("classic", (70, 104, 80), CREAM),
    "ze": ("classic", (70, 110, 160), (176, 96, 54)), "beto": ("bold", (24, 60, 110), YELLOW), "roberto": ("classic", (124, 50, 54), (252, 206, 44)), "heitor": ("classic", (24, 52, 104), (40, 130, 130)),
    "andre": ("young", (110, 70, 130), (238, 234, 220)), "wellington": ("sporty", (214, 40, 60), BLACK), "valdir": ("classic", (60, 96, 70), (250, 206, 60)), "robson": ("sporty", (40, 50, 90), ORANGE),
    "edson": ("bold", (130, 50, 56), (222, 186, 120)), "kaua": ("young", (40, 150, 150), CORAL),
    "ana": ("classic", (188, 28, 42), CREAM), "beatriz": ("classic", (92, 128, 176), CORAL), "juliana": ("classic", (184, 124, 72), NAVY), "camila": ("sporty", (20, 110, 150), CORAL),
    "larissa": ("bold", ORANGE, GREEN), "fernanda": ("sporty", (24, 44, 96), YELLOW), "mariana": ("classic", (30, 72, 168), (222, 164, 50)), "patricia": ("bold", (104, 48, 134), YELLOW),
    "renata": ("classic", (90, 40, 96), (180, 150, 214)), "gabriela": ("young", (40, 110, 100), (200, 60, 60)), "sofia": ("young", (214, 70, 70), NAVY), "marta": ("classic", (134, 92, 158), (236, 214, 226)),
    "rosa": ("bold", (34, 112, 70), PINK), "yasmin": ("young", (140, 100, 190), YELLOW), "jaqueline": ("bold", (206, 26, 34), GOLD), "katia": ("bold", (214, 36, 112), GOLD), "luana": ("young", (190, 64, 150), YELLOW),
    "thais": ("sporty", (30, 150, 150), (236, 84, 96)),
}
CHARCOAL, STONE, MILK, STEEL = (52, 54, 62), (196, 184, 162), (246, 244, 238), (92, 104, 120)


# ---- who it is for

def about(who):
    """What the looks are made from: `sex`, `years`, `manner`, the colours `own` and `with_`, and whether somebody is `heavy`."""
    sex, (years, form), (manner, own, with_) = PEOPLE["rio-" + who]["sex"], WORDS[who], TASTE[who]
    return argparse.Namespace(who=who, sex=sex, her=sex == "female", years=years, manner=manner, own=own, with_=with_, heavy="stout" in form)


def one_of(who, what, *choices):
    """One of some things that are all as good, always the same one for a person: neighbours of the table get different ones."""
    names = [name for name in TASTE if PEOPLE["rio-" + name]["sex"] == PEOPLE["rio-" + who]["sex"]]
    return choices[(names.index(who) * 5 + sum(map(ord, what))) % len(choices)]


def lighter(colour, much): return tuple(round(part + (255 - part) * much) for part in colour)
def darker(colour, much): return tuple(round(part * (1 - much)) for part in colour)


def calm(colour, much=0.35):
    """The same colour with less of it: towards the grey that is as light."""
    grey = 0.30 * colour[0] + 0.59 * colour[1] + 0.11 * colour[2]
    return tuple(round(part + (grey - part) * much) for part in colour)


def light(colour): return (0.30 * colour[0] + 0.59 * colour[1] + 0.11 * colour[2]) / 255


def deep(colour, most=0.30):
    """A dark tone of a colour, for coats, suits and trousers."""
    much = light(colour)
    return colour if much <= most else tuple(round(part * most / much) for part in colour)


def apart_from(cloth, *choices):
    """The first of these colours that is neither nearly the same as `cloth` nor quarrels with it."""
    good = [colour for colour in choices if sum(abs(a - b) for a, b in zip(cloth, colour)) >= 60 and not clash(cloth, colour)]
    return (good or choices)[0]


def jeans_for(cloth, *washes):
    """The first pair of jeans, of these washes, that goes with a top of that colour."""
    pairs = [jeans(wash) for wash in dict.fromkeys((*washes, "dark", "blue", "black", "light"))]
    best = apart_from(cloth, *(pair["colours"]["cloth"] for pair in pairs))
    return next(pair for pair in pairs if pair["colours"]["cloth"] == best)


# ---- the garments the table of the people has no word for

def layer(kind, cloth, cut=None, **colours):
    """One of `toon_layers`, on its colours; `front`, `back` and `bands` as on a T-shirt."""
    more = {word: colours.pop(word) for word in ("front", "back", "bands") if word in colours}
    return made(kind, cloth, colours, cut, **more)


def horn_on(cloth):
    """The horn of the buttons of a coat, so that one sees them on its cloth: dark on a pale one, pale on a dark one."""
    ground = cloth["colours"]["cloth"] if isinstance(cloth, dict) else cloth
    return (74, 48, 34) if sum(ground) > 330 else (186, 150, 108)


def coat(cloth, under, **cut): return made("coat", cloth, dict(button=horn_on(cloth)), cut, under=made("blouse", under, {}))
def skirt(cloth, **cut): return made("skirt", cloth, {}, cut)
def boots(shoe): return dict(kind="boots", colours=dict(shoe=shoe))
def wellingtons(shoe): return dict(kind="wellingtons", colours=dict(shoe=shoe))


def with_a_tie(garments, tie, stripe=None):
    """A suit with a tie: (jacket, trousers)."""
    jacket, below = garments
    return {**jacket, "colours": {**jacket["colours"], "tie": tie, **({"tie_stripe": stripe} if stripe else {})}}, below


def with_an_apron(garment, apron, long=0.80):
    return {**garment, "colours": {**garment["colours"], "apron": apron}, "cut": {**garment.get("cut", {}), "apron": dict(long=long)}}


def closed(p, colour=None):
    """Closed shoes for every day, in a colour of theirs."""
    colour = colour or one_of(p.who, "closed", MILK, (60, 62, 70), deep(p.own), (120, 84, 58))
    return sneakers(colour, detail=p.with_ if p.her else lighter(colour, 0.5) if light(colour) < 0.6 else STEEL)


# ---- the situations

def festa(p):
    """A night out: she in a dress of heavy crepe or in something with a pattern, he in a dark shirt with leaves, a plain one that shows its colour, or a jacket without a tie."""
    if p.her:
        gold = lambda ink: (212, 170, 90) if light(ink) < 0.5 else (90, 60, 40)
        ink = {"classic": deep(p.own, 0.24), "bold": p.own, "sporty": deep(p.own, 0.34), "young": deep(p.own, 0.30)}[p.manner]
        cloth = ink if p.manner != "bold" else one_of(p.who, "festa", ink, confetti(darker(ink, 0.12), lighter(ink, 0.72), darker(ink, 0.45)))
        # Another tone of its own colour for the belt and what is tied at the neck, and a buckle of metal.
        tone = darker(ink, 0.45) if light(ink) > 0.16 else lighter(ink, 0.35)
        how = dict(fabric="crepe", belted=True, band=(0.030, 0.0066, 0.0), longer=0.14 if p.years >= 50 else -0.10, wider=0.75)
        gown = dict(dress(cloth), cut=how)
        gown["colours"] = {**gown["colours"], "trim": tone, "band": tone, "button": (214, 176, 98)}
        return wears(gown, None, heels(gold(ink) if p.manner != "classic" else deep(ink, 0.12)))
    if p.manner == "classic":
        under = lighter(p.with_, 0.55) if light(p.own) < 0.4 else MILK
        jacket, below = suit(deep(p.own, 0.22), MILK if p.years > 60 else under)
        return wears(jacket, trousers(apart_from(deep(p.own, 0.22), CHARCOAL, (104, 100, 98), STONE)), dress_shoes((60, 38, 28)))
    if p.manner == "bold":
        ground = deep(p.own, 0.20)
        return wears(shirt(foliage(ground, lighter(p.own, 0.18), p.with_, darker(p.with_, 0.25))), trousers(BLACK), dress_shoes((52, 34, 28)))
    if p.manner == "young":
        return wears(shirt(slivers(BLACK, p.own, p.with_, lighter(p.own, 0.35))), jeans("black"), sneakers(MILK))
    return wears(shirt(deep(p.own, 0.30), collar=None), jeans_for(deep(p.own, 0.30), "dark", "light"), sneakers(MILK))


def formal(p):
    """A wedding, an office, a court: a suit and tie; a blazer with a skirt to the knee or with trousers."""
    if p.her:
        ink = deep(calm(p.own, 0.25), 0.26)
        under = MILK if p.manner != "bold" else lighter(p.with_, 0.55)
        jacket = made("blazer", ink, {}, {}, under=made("blouse", under, {}))
        if one_of(p.who, "formal", True, False, True):
            return wears(jacket, skirt(ink, longer=0.10, wider=-0.35), heels(deep(ink, 0.10)))
        return wears(jacket, made("suit_trousers", ink, {}), heels(deep(ink, 0.10)))
    ink = one_of(p.who, "suit", CHARCOAL, (30, 40, 70), (58, 46, 42), (44, 48, 54))
    tie = deep(p.own, 0.34) if light(p.own) > 0.16 and p.own not in (CHARCOAL,) else deep(p.with_, 0.36)
    jacket, below = with_a_tie(suit(ink, MILK if p.years > 40 else one_of(p.who, "under", MILK, (206, 220, 236))), tie, lighter(tie, 0.55) if one_of(p.who, "stripe", True, False) else None)
    return wears(jacket, below, dress_shoes((52, 34, 28) if ink[0] > ink[2] else (34, 30, 30)))


def esporte(p):
    """To run, to the gym, to the football pitch: a light top with sleeves of another colour over shorts or leggings; from fifty on, and who feels the cold, a track suit."""
    if p.years >= 50:
        ink = deep(p.own, 0.30)
        return wears(layer("track_top", ink, trim=darker(ink, 0.25), side=MILK), trousers(ink, side=MILK), sneakers(MILK, detail=p.own))
    if p.her:
        top = tee(p.own, trim=p.with_, sleeves=None)
        return wears(top, {**trousers(BLACK if light(p.own) > 0.12 else CHARCOAL, side=p.own), "cut": dict(wider=-0.75, longer=0.15)}, sneakers(p.with_, detail=p.own))
    top = tee(lighter(p.own, 0.05), trim=p.with_, sleeves=p.with_ if one_of(p.who, "sleeves", True, False) else None, bands=[(0.44, 0.50, p.with_)] if one_of(p.who, "band", False, True) else None)
    below = BLACK if light(p.own) > 0.14 else (150, 154, 160)
    return wears(top, shorts(below, side=p.with_, waistband=below), sneakers(MILK, detail=p.own))


def frio(p):
    """The few cold days of July: a coat over a polo neck, a knitted jumper, or a jumper with a hood."""
    if p.manner == "classic":
        ink = deep(calm(p.own, 0.30), 0.32)
        below = jeans("dark") if p.years < 60 and not (ink[2] > ink[0] and light(ink) < 0.24) else trousers(apart_from(ink, (74, 70, 68), (150, 136, 116)))
        return wears(coat(ink, lighter(calm(p.with_, 0.2), 0.45)), below, sneakers((74, 54, 44), sole=(60, 48, 42)) if not p.her else sneakers(MILK, detail=ink))
    if p.manner == "bold":
        ink = calm(p.own, 0.15)
        warm = lighter(p.with_, 0.25)
        cloth = stripes((ink, 3), (warm, 1), repeat=0.085, level=True) if one_of(p.who, "frio", True, False) else ink
        return wears(layer("jumper", cloth, trim=deep(p.own, 0.24)), jeans("dark") if light(ink) > 0.25 else trousers(STONE), closed(p, (96, 66, 50)))
    ink = one_of(p.who, "hood", calm(p.own, 0.2), deep(p.own, 0.30), (150, 154, 162))
    return wears(layer("hoodie", ink, trim=darker(ink, 0.12), cord=MILK if light(p.with_) < 0.35 else lighter(p.with_, 0.25), lining=lighter(calm(p.with_, 0.3), 0.1)), jeans_for(ink, one_of(p.who, "wash", "blue", "dark", "black")), closed(p))


def chuva(p):
    """A raincoat with its hood, buttoned up, dark jeans, and rubber boots."""
    ink = one_of(p.who, "coat", (246, 190, 40), deep(p.own, 0.34), (28, 62, 110), (190, 44, 48), (34, 104, 88), calm(p.own, 0.10), (222, 110, 40)) if p.years < 60 else one_of(p.who, "coat", (28, 62, 110), (86, 96, 74), (246, 190, 40))
    boot = darker(ink, 0.10) if p.her else darker(deep(p.with_, 0.22), 0.35)
    return wears(layer("raincoat", ink, button=darker(ink, 0.35), lining=darker(p.with_, 0.15)), jeans_for(ink, "dark", "light"), wellingtons(boot))


def escola(p):
    """Who goes to school wears a white T-shirt with blue sleeves, of no school there is, and jeans; at the university everybody comes as they are, and later in life one goes to an evening course in something tidy."""
    if p.years <= 18:
        return wears(tee(MILK, trim=(34, 76, 150), sleeves=(34, 76, 150)), jeans("blue"), sneakers((40, 44, 56), sole=MILK))
    if p.years < 30:
        ink = deep(calm(p.own, 0.15), 0.36)
        if p.manner in ("young", "sporty"):
            return wears(layer("hoodie", ink, trim=darker(ink, 0.12), cord=MILK, front="letras") if not p.her or p.manner == "sporty" else tee(stripes((MILK, 2), (ink, 1), repeat=0.042, level=True), trim=ink),
                         jeans("blue"), sneakers(MILK, detail=p.own))
        return wears(tee(ink, trim=None, front="letras") if p.her else shirt(checks(lighter(ink, 0.45), ink, lighter(p.with_, 0.1))), jeans("light" if light(ink) < 0.45 else "dark"), closed(p, MILK))
    if p.her:
        return wears(layer("jumper", lighter(calm(p.own, 0.25), 0.25), trim=calm(p.own, 0.25), cut=dict(close=0.0062)), jeans("dark"), closed(p, MILK))
    # (Not what he goes to work in: checks if that is plain, and plain if it is not.)
    works = PEOPLE["rio-" + p.who]["looks"]["trabalho"]["outfit"]
    ink = lighter(calm(p.own, 0.2), 0.55)
    top = shirt(checks(lighter(calm(p.own), 0.60), calm(p.own), lighter(p.with_, 0.15))) if works["top"].get("pattern", "plain") == "plain" else shirt(ink)
    return wears(top, trousers(apart_from(ink, (88, 82, 74), STONE)) if works["bottom"]["kind"] == "jeans" else jeans("blue"), closed(p, (92, 66, 48)))


def dormir(p):
    """Pyjamas: a top with long sleeves and trousers of the same cloth, plain above a pattern, or on hot nights a wide T-shirt over shorts."""
    pale = lighter(calm(p.own, 0.25), 0.62)
    ink = calm(p.own, 0.15)
    slippers = slides(calm(p.with_, 0.2)) if not p.her else flipflops(ink, pale)
    if p.years < 28:
        cloth = one_of(p.who, "night", dots(pale, ink), stripes((pale, 3), (ink, 1), repeat=0.036), checks(pale, lighter(ink, 0.3), ink))
        return wears(tee(pale, trim=ink, longer=0.030), shorts(cloth, waistband=ink), slippers)
    cloth = one_of(p.who, "night", stripes((pale, 5), (ink, 1), repeat=0.046), dots(pale, ink, repeat=0.040), checks(pale, lighter(ink, 0.35), ink))
    if one_of(p.who, "matching", True, False):
        return wears(layer("long_tee", cloth, trim=ink), trousers(cloth), slippers)
    return wears(layer("long_tee", pale, trim=ink), trousers(cloth), slippers)


def cozinha(p):
    """A cook: the white jacket with its two rows of buttons, small checks on the legs, an apron and the tall cap."""
    look = wears(with_an_apron(layer("whites", (244, 243, 240), button=(60, 62, 68) if not p.her else p.own, trim=p.own if p.manner in ("bold", "young") else None), MILK if p.manner == "classic" else deep(p.own, 0.24), 0.72),
                 trousers(checks((226, 226, 224), (120, 124, 132), (62, 66, 74), repeat=0.034)), sneakers((40, 40, 44), sole=(40, 40, 44)))
    # (The cap only where there is no hair it would have to press down.)
    hair = PEOPLE["rio-" + p.who]["hair"]
    if hair["style"] != "bald" and "under" not in hair:
        return look
    return {**look, "worn": {**{word: how for word, how in kept(p.who).items() if word != "cap"}, "hat": dict(shape="toque", colour=(246, 245, 242), band=(232, 231, 228))}}


def saude(p):
    """Who works in a clinic or a hospital: a tunic with a V at the neck and a pocket, trousers of the same cloth, white shoes."""
    ink = one_of(p.who, "tunic", (66, 146, 158), (62, 104, 160), (92, 148, 116), (146, 62, 86), (116, 96, 160))
    return wears(layer("scrubs", ink, trim=darker(ink, 0.16)), {**trousers(ink), "cut": dict(wider=0.15)}, sneakers(MILK, detail=ink))


def garcom(p):
    """Who waits at table: a white shirt with its sleeves turned up, or a black top with long sleeves, black trousers and a long apron tied round the hips."""
    apron = one_of(p.who, "apron", (34, 34, 38), deep(p.own, 0.26), (120, 84, 58), deep(p.with_, 0.26), (70, 82, 74))
    if p.her:
        apron = deep(p.own, 0.30) if apron == (34, 34, 38) else apron
        return wears(with_an_apron(layer("long_tee", (40, 40, 44), cut=dict(longer=-0.010)), apron, 0.90), trousers((34, 34, 38)), sneakers((36, 36, 40), detail=MILK))
    return wears(with_an_apron(shirt(MILK), apron, 0.90), trousers((36, 36, 40)), dress_shoes((34, 30, 30)))


# Every situation by its word: who makes the look, what it is in English, how formal it is (0 at home .. 3), whether it is worn `out` in the street and so gives way to rain and cold, how warm it is (0 .. 2),
# and whether it is the dress of a trade, that holds in any weather.
SITUATIONS = {
    "trabalho": dict(of=None, called="work", formal=1, out=False, warm=0, trade=True), "casa": dict(of=None, called="home", formal=0, out=True, warm=0),
    "praia": dict(of=None, called="beach", formal=0, out=True, warm=0),
    "festa": dict(of=festa, called="party", formal=2, out=True, warm=0), "formal": dict(of=formal, called="formal", formal=3, out=False, warm=1),
    "esporte": dict(of=esporte, called="sport", formal=0, out=True, warm=0), "frio": dict(of=frio, called="cold", formal=1, out=True, warm=2), "chuva": dict(of=chuva, called="rain", formal=1, out=True, warm=2),
    "escola": dict(of=escola, called="school", formal=1, out=True, warm=1), "dormir": dict(of=dormir, called="sleep", formal=0, out=False, warm=1),
    "cozinha": dict(of=cozinha, called="cook", formal=1, out=False, warm=1, trade=True), "saude": dict(of=saude, called="health", formal=1, out=False, warm=0, trade=True),
    "garcom": dict(of=garcom, called="waiter", formal=2, out=False, warm=1, trade=True),
}
# The looks that are made here, as the old three are in `toon_people.LOOKS`.
MORE_LOOKS = tuple(word for word, told in SITUATIONS.items() if told["of"])
# Whose look for a situation is taken from when a rule forbids their own.
PLAINER = {"festa": "escola", "esporte": "casa", "frio": "escola", "chuva": "frio", "escola": "casa", "formal": "festa"}
# What only one of them would wear: (person, situation) -> a function of `about` that gives the look.
OWN_LOOKS = {
    # A samba dancer of the old guard: all in white, with the red band on his hat.
    ("pedro", "festa"): lambda p: wears(shirt(slivers(CREAM, (196, 60, 60), (30, 110, 80), GOLD)), trousers(MILK), dress_shoes((232, 228, 218)), hair={"style": "bald"},
                                        worn={"hat": dict(shape="boater", colour=(244, 238, 222), band=(170, 26, 34))}),
    ("kaua", "formal"): lambda p: wears(shirt(MILK), trousers((36, 40, 56)), dress_shoes((44, 36, 34))),
}


def kept(who):
    """What somebody wears on the head and in the ears every day."""
    return dict(PEOPLE["rio-" + who].get("worn") or {})


def look_of(who, situation, strict=True):
    """The look of a person of the table for a situation, one of SITUATIONS. (`strict`: what the rules forbid is not worn, see `objections`.)"""
    if who not in PEOPLE_BY_NAME or situation not in SITUATIONS:
        raise KeyError(f"{who}, {situation}: one of {', '.join(PEOPLE_BY_NAME)}, and one of {', '.join(SITUATIONS)}")
    if SITUATIONS[situation]["of"] is None:
        return PEOPLE["rio-" + who]["looks"][situation]
    look = OWN_LOOKS.get((who, situation), SITUATIONS[situation]["of"])(about(who))
    if strict and objections(look, situation) and situation in PLAINER:
        return look_of(who, PLAINER[situation])
    return look


PEOPLE_BY_NAME = tuple(name.removeprefix("rio-") for name in PEOPLE)


# ---- what goes with what

SUITS, OPEN, WARM, LONG = ("suit", "blazer"), ("slides", "sandals", "flipflops"), ("coat", "jumper", "hoodie", "raincoat"), ("trousers", "jeans", "suit_trousers")
SHORT = ("shorts", "denim_shorts", "bermudas", "trunks")
NEUTRAL = 0.22


def hue_of(colour):
    """(hue 0..1, how strong a colour is 0..1, how light 0..1)."""
    hue, _, _ = colorsys.rgb_to_hsv(*(part / 255 for part in colour))
    return hue, (max(colour) - min(colour)) / 255, light(colour)


def clash(one, two):
    """Whether two colours quarrel: both strong, and neither near to each other nor across the circle from one another. Whites, greys, blacks, browns and blue denim go with everything."""
    (h1, s1, _), (h2, s2, _) = hue_of(one), hue_of(two)
    apart = min(abs(h1 - h2), 1 - abs(h1 - h2))
    return s1 > 0.55 and s2 > 0.55 and 0.10 < apart < 0.17


def objections(look, situation=None):
    """What is wrong with a look, in words; an empty list where all is well."""
    outfit, out = look["outfit"], []
    kind = {word: garment["kind"] for word, garment in outfit.items()}
    top, bottom, shoes = (outfit.get(word) for word in ("top", "bottom", "shoes"))
    if kind.get("top") in SUITS and kind.get("shoes") in (*OPEN, "boots", "wellingtons"):
        out.append("a jacket over bare feet or rubber boots")
    if kind.get("top") in (*SUITS, *WARM) and kind.get("bottom") in SHORT:
        out.append("a warm or a formal top over short trousers")
    if kind.get("top") in WARM and kind.get("shoes") in OPEN:
        out.append("dressed for the cold on bare feet")
    if kind.get("bottom") in SHORT and kind.get("shoes") in ("heels", "dress_shoes", "boots", "wellingtons"):
        out.append("short trousers over the shoes of a suit")
    if situation == "chuva" and kind.get("shoes") in (*OPEN, "heels"):
        out.append("open shoes in the rain")
    if situation == "dormir" and kind.get("shoes") not in OPEN:
        out.append("to bed in shoes")
    if situation == "formal" and kind.get("top") not in (*SUITS, "shirt"):
        out.append("no jacket and no shirt where one is asked for")
    if top and bottom:
        drawn = lambda garment: (garment["pattern"], garment["colours"].get("cloth"), garment["colours"].get("stripe"), garment.get("cut", {}).get("order"), garment.get("cut", {}).get("repeat"))
        same = drawn(top) == drawn(bottom)
        if top["pattern"] != "plain" and bottom["pattern"] not in ("plain", "denim") and not same:
            out.append("two patterns that are not of one cloth")
        if clash(top["colours"]["cloth"], bottom["colours"]["cloth"]):
            out.append("a top and trousers whose colours quarrel")
        if not same and kind["bottom"] not in ("suit_trousers", "skirt") and situation not in ("esporte", "dormir", "saude", "garcom"):
            one, two = top["colours"]["cloth"], bottom["colours"]["cloth"]
            if sum(abs(a - b) for a, b in zip(one, two)) < 36:
                out.append("a top and trousers that are nearly of one colour and are not")
    return out


# ---- which one now

HOT, COOL = 24.0, 19.0


def situation_for(who, wanted=None, weather=None, hour=None, formality=None):
    """Which look somebody wears now. `wanted`: what for, a word of SITUATIONS or its English name; `weather`: "rain", "cold", "sun" or degrees; `hour` 0 to 24; `formality` 0 to 3, how dressed up one has to be at
    the least. Rain goes over cold, both only over what is worn in the street; at night who is at home sleeps; a trade and a wedding are dressed for as they are."""
    names = {told["called"]: word for word, told in SITUATIONS.items()}
    if wanted is None:
        night = hour is not None and (hour >= 23 or hour < 6)
        office = hour is not None and 8 <= hour < 18
        wanted = "dormir" if night else "trabalho" if office else "casa"
        if formality is not None and not night:
            wanted = {0: wanted, 1: "trabalho", 2: "festa", 3: "formal"}[int(min(max(formality, 0), 3))]
        # Who has nowhere to be and goes out in the rain is dressed for it.
        if not night and weather in ("rain", "chuva"):
            return "chuva"
    wanted = names.get(wanted, wanted)
    if wanted not in SITUATIONS:
        raise KeyError(f"{wanted}: one of {', '.join(SITUATIONS)}, or {', '.join(names)}")
    told = SITUATIONS[wanted]
    if formality is not None and told["formal"] < formality:
        wanted = "formal" if formality >= 3 else "festa" if formality >= 2 else wanted
        told = SITUATIONS[wanted]
    if told["out"]:
        if weather in ("rain", "chuva"):
            return "chuva"
        cold = weather in ("cold", "frio") or isinstance(weather, (int, float)) and weather < COOL
        if cold and told["warm"] < 2 and wanted != "esporte":
            return "frio"
    return wanted


def outfit_for(who, wanted=None, weather=None, hour=None, formality=None):
    """What somebody wears now, as the pilot and the game want it: `situation`, `as_` (what `--as` is given) and the `look`."""
    situation = situation_for(who, wanted, weather, hour, formality)
    return dict(situation=situation, as_=f"parle-{who}-{situation}", look=look_of(who, situation))


# ---- for the game

def in_short(look):
    """A look in a few words for the list: of each garment its kind, its pattern and its first colour, and what is on the head."""
    out = {word: [garment["kind"], garment.get("pattern", "plain"), "#%02x%02x%02x" % tuple((garment["colours"].get("cloth") or garment["colours"].get("shoe")))] for word, garment in look["outfit"].items()}
    head = [word for word in ("hat", "cap") if word in (look.get("worn") or {})]
    return {**out, **({"head": head[0]} if head else {})}


def listed(people=None):
    """The list the game reads: {"situations": what each is, "people": {person: {situation: {"as", "top", "bottom", "shoes"}}}}."""
    return {"situations": {word: {name: value for name, value in told.items() if name != "of"} for word, told in SITUATIONS.items()},
            "people": {who: {situation: {"as": f"parle-{who}-{situation}", **in_short(look_of(who, situation))} for situation in SITUATIONS} for who in people or PEOPLE_BY_NAME}}


def written(told):
    """The list as text, one look a line."""
    out = ['{"situations": {'] + [f"  {json.dumps(word)}: {json.dumps(about_, ensure_ascii=False)}," for word, about_ in told["situations"].items()]
    out[-1] = out[-1][:-1]
    out.append(' }, "people": {')
    for number, (who, looks) in enumerate(told["people"].items()):
        rows = [f"    {json.dumps(word)}: {json.dumps(look, ensure_ascii=False)}" for word, look in looks.items()]
        out.append(f"  {json.dumps(who)}: {{\n" + ",\n".join(rows) + "}" + ("," if number < len(told["people"]) - 1 else ""))
    return "\n".join(out) + "\n}}\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="What the people of Rio wear where, and in which weather.")
    parser.add_argument("--who", nargs="*", help="people by their names (all of them if none is told)")
    parser.add_argument("--for", dest="wanted", help="what for: " + ", ".join(f"{word} ({told['called']})" for word, told in SITUATIONS.items()))
    parser.add_argument("--weather", help="rain, cold, sun, or degrees")
    parser.add_argument("--hour", type=float, help="the time of day, 0 to 24")
    parser.add_argument("--formality", type=int, help="how dressed up at the least, 0 to 3")
    parser.add_argument("--json", metavar="FILE", help="writes the list of all looks for the game")
    parser.add_argument("--check", action="store_true", help="tells what the rules have against any look, and ends with 1 if there is something")
    told = parser.parse_args(argv)
    weather = float(told.weather) if told.weather and told.weather.lstrip("-").replace(".", "", 1).isdigit() else told.weather
    if told.json:
        Path(told.json).write_text(written(listed(told.who)), encoding="utf-8")
        print(told.json)
        return 0
    if told.check:
        wrong = [(who, situation, what) for who in told.who or PEOPLE_BY_NAME for situation in MORE_LOOKS for what in objections(look_of(who, situation, strict=False), situation)]
        for row in wrong:
            print("{} {}: {}".format(*row))
        print(f"{len(wrong)} objections")
        return 1 if wrong else 0
    for who in told.who or PEOPLE_BY_NAME:
        now = outfit_for(who, told.wanted, weather, told.hour, told.formality)
        print(json.dumps({"who": who, "situation": now["situation"], "as": now["as_"], **in_short(now["look"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
