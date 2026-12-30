"""
    License information: data/licenses/makehuman_license.txt

    What stands in for the things of the people of Rio (`toon_people`) that the chain cannot make yet: the nearest one it made for the cast of before,
    in the colours of the person. So everybody can be made from the first day on, end to end, and one sees what is missing.

    `prepare(scene)` writes under the name of the person into the lists of the steps (`OUTFITS`, `STYLE_OF`, the `PEOPLE` of a style and of `toon_worn`,
    `JEWELS`) what is found there for the cast of before. A step that has learned to read `scene.who` does not come to look there, so nothing has to be
    changed here when it does; a garment whose kind and pattern the modules know is passed on as it is told. This file goes when nobody needs it any more:
    `missing(who)` tells what is still borrowed.
"""
import importlib
from types import SimpleNamespace

import numpy as np

WHITE, PALE = (246, 246, 244), (236, 236, 232)
# For each style of hair of the table the one of the cast before that is nearest: whose it is, of a man and of a woman.
HAIR = {
    "top": ("heitor", "claudia"), "coils": ("heitor", "claudia"), "afro": ("claudia", "claudia"), "curls": ("claudia", "dona-rosa"),
    "waves": ("sandra", "sandra"),
    "dreads": ("leo", "ivone"), "cornrows": ("fabio", "ivone"), "box_braids": ("ivone", "ivone"), "puffs": ("juliana", "bia"), "ponytail": ("lia", "lia"),
    "short": ("roberto", "mariana"), "turban": ("claudia", "claudia"), "bald": (None, None),
}

shade = lambda colour, much: tuple(int(round(min(255, part * much))) for part in colour)
part_of = lambda colour: tuple(part / 255 for part in colour)


def known(word, garment, sex):
    """Whether the modules can make a garment as it is told: its kind, for this sex, its pattern and with the colours it names."""
    kind = importlib.import_module("toon_clothes").GARMENTS[word].get(garment["kind"])
    if kind is None or (word != "shoes" and (sex not in kind.how or garment["pattern"] not in kind.patterns)):
        return False
    return set(kind.colours) | (set() if word == "shoes" else set(kind.patterns[garment["pattern"]].colours)) <= set(garment["colours"])


def top(garment, sex):
    kind, pattern, colours = garment["kind"], garment["pattern"], garment["colours"]
    cloth, fall = colours["cloth"], dict(fall=0.6) if garment.get("cut", {}).get("longer") else {}
    if sex == "male" and kind in ("shirt", "suit"):
        under = garment["under"]["colours"]["cloth"] if kind == "suit" else WHITE
        out = dict(cloth=cloth, button=colours.get("button", shade(cloth, 0.7)), under=under)
        shirt = lambda pattern, **more: dict(kind="shirt", pattern=pattern, cut=dict(long=0.92) if kind == "suit" else {}, colours={**out, **more})
        if pattern == "checks":
            return shirt("checks", dark=cloth, light=colours["line"], cloth=colours["stripe"])
        return shirt("lines", line=colours["stripe"]) if pattern == "stripes" else shirt("plain")
    if kind == "dress":
        ink = lambda *names: next((colours[name] for name in names if name in colours), cloth)
        colours = dict(cloth=cloth, flower=ink("flower", "leaf"), other=ink("other"), middle=ink("middle", "third"))
        return dict(kind="dress", pattern="flowers", colours=colours)
    trim = colours.get("trim") or colours.get("edge") or (garment["under"]["colours"]["cloth"] if "under" in garment else None)
    return dict(kind="tee", pattern="plain", cut=fall, colours=dict(cloth=cloth, **(dict(trim=trim) if trim else {})))


def bottom(garment, sex, bare):
    kind, pattern, colours, cloth = garment["kind"], garment["pattern"], garment["colours"], garment["colours"]["cloth"]
    kinds = importlib.import_module("toon_clothes").GARMENTS["bottom"]
    short = "bermudas" if "bermudas" in kinds else "shorts"
    if bare:   # a man without a top
        told = dict(cloth=cloth, cord=colours.get("cord", WHITE))
        if pattern == "promenade":
            return dict(kind="trunks", pattern="waves", colours=dict(told, wave=colours["wave"]))
        return dict(kind="trunks", pattern="plain", colours=told)
    if kind in ("denim_shorts", "jeans"):
        return dict(kind=short if kind == "denim_shorts" else "trousers", pattern="denim", colours=dict(colours))
    long, horn = kind in ("trousers", "suit_trousers"), shade(cloth, 0.7)
    cut = dict(fall=1.0) if long and sex == "male" else {} if long or sex == "male" else dict(cuff=None)
    if pattern == "foliage" and not long:
        return dict(kind=short, pattern="leaves", cut=cut, colours=dict(cloth=cloth, horn=horn, leaf=colours["leaf"], frond=colours["other"]))
    return dict(kind="trousers" if long else short, pattern="chino", cut=cut, colours=dict(cloth=cloth, horn=horn))


def shoes(garment, sex):
    kind, colours = garment["kind"], garment["colours"]
    kinds = importlib.import_module("toon_clothes").GARMENTS["shoes"]
    if kind in ("slides", "sandals"):
        return dict(kind="sandals", colours=dict(shoe=colours["strap"], insole=colours["insole"], stitch=shade(colours["strap"], 1.25)))
    if kind == "sneakers":
        shoe, detail, sole = colours["shoe"], colours["detail"], colours["sole"]
        colours = dict(shoe=shoe, rubber=sole, sole=shade(sole, 0.8), tab=detail, line=detail, sock=PALE, lace=detail if sex == "male" else WHITE)
        return dict(kind="plimsolls" if "plimsolls" in kinds else "sneakers", colours=colours)
    shoe = colours.get("shoe", WHITE)
    if kind == "dress_shoes":
        return dict(kind="loafers", colours=dict(shoe=shoe, rubber=shade(shoe, 0.7), sole=shade(shoe, 0.5), inside=(84, 72, 66)))
    return dict(kind="flats", colours=dict(shoe=shoe, sole=shade(shoe, 0.6), bow=shade(shoe, 0.85)))


def outfit(who):
    """The outfit of a person in the words the modules know today."""
    told, sex = who["outfit"], who["sex"]
    make = {"top": lambda one: top(one, sex), "bottom": lambda one: bottom(one, sex, sex == "male" and "top" not in told), "shoes": lambda one: shoes(one, sex)}
    out = {word: garment if known(word, garment, sex) else make[word](garment) for word, garment in told.items()}
    if out.get("top", {}).get("kind") == "tee" and out["top"]["pattern"] == "stripes":
        # The stripes of before are told by how far apart and how broad they are.
        cut, rows = told["top"]["cut"], dict(told["top"]["cut"]["order"])
        out["top"] = {**out["top"], "cut": {**cut, "stripe": (cut["repeat"], cut["repeat"] * rows["stripe"] / sum(rows.values()))}}
    return out


def hair(who):
    """The style of `toon_hair` and its numbers for a person: those of somebody else, in their own colours; (None, None) for who has none."""
    toon_hair = importlib.import_module("toon_hair")
    like = HAIR[who["hair"]["style"]][who["sex"] == "female"]
    if like is None:
        return None, None
    style, root = toon_hair.STYLE_OF[like], part_of(who["hair"].get("colour", (46, 34, 29)))
    if who["hair"]["style"] == "turban":
        root = part_of((46, 34, 29))
    tip = part_of(who["hair"]["tip"]) if who["hair"].get("tip") else tuple(min(1, 1.7 * part + 0.02) for part in root)
    numbers = importlib.import_module(f"toon_hair_{style}").PEOPLE[like]
    return style, {**numbers, "palette": importlib.import_module("toon_hair_short").shades(tuple(0.62 * part for part in root), tip)}


def worn(who):
    """What a person wears on the head, and in the ears, as `toon_worn` and `toon_jewels` tell it; None for nothing."""
    toon_worn, toon_jewels = importlib.import_module("toon_worn"), importlib.import_module("toon_jewels")
    told, on, ears = who["worn"], None, None
    cloth = lambda colour: {word: part_of(shade(colour, much)) for word, much in dict(cloth=1.0, under=0.85, lining=0.75, thread=1.15).items()}
    if "glasses" in told:
        about = told["glasses"]
        frame = part_of(about.get("colour", (34, 30, 32)))
        on = toon_worn.SUN if about.get("up") else {**toon_worn.WIRE, "rim": 0.034, "size": 0.40, "pads": False}
        on = {**on, "outline": about["shape"], "frame": frame, "tip": frame}
    if "cap" in told:
        on = {**toon_worn.CAP, **cloth(told["cap"]["colour"])}
    if "hat" in told:
        on = {**toon_worn.HAT, "cloth": part_of(told["hat"]["colour"]), "band": part_of(told["hat"]["band"])}
    if who["hair"]["style"] == "turban":
        on = {**toon_worn.BAND, "cloth": part_of(who["hair"]["colour"])}
    if "hoops" in told:
        ears = {**toon_jewels.HOOPS, "size": toon_jewels.HOOPS["size"] * told["hoops"]["size"] / 1.3, "cloth": part_of(told["hoops"]["colour"])}
    if "studs" in told:
        ears = {**toon_jewels.PEARLS, "cloth": part_of(told["studs"]["colour"])}
    return on, ears


def missing(who):
    """What of a person is borrowed: the garments no module knows, and the hair as long as there is no `toon_hair_rio`."""
    out = [f"{garment['kind']} {garment.get('pattern', '')}".strip() for word, garment in who["outfit"].items() if not known(word, garment, who["sex"])]
    style = who["hair"]["style"]
    if style != "bald":
        try:
            importlib.import_module("toon_hair_rio")
        except ImportError:
            out.append(f"hair {style}")
    return out


# The garments of today are measured on those a character came in, and are as long as they were. What the file somebody of Rio is made from wore says nothing
# of them: it may have had no top, or one without sleeves. Theirs are cut out of the skin, which is whole (`toon_whole`): how far off it (metres), how far
# down the thigh, how far down the upper arm the sleeves go (shares), how much over the joints of the hips a waistband lies and how much under them a top ends.
OFF, THIGH, SLEEVE, RIM, HEM = 0.008, {"male": 0.72, "female": 0.40}, 0.50, 0.085, 0.040
SHORT = {"shorts", "bermudas", "trunks"}


def piece(points, triangles, weights, some):
    """Some of the triangles as a surface of their own, with only the points they need: the largest that hangs together, for along an edge a few lie alone."""
    from toon_tailor import pieces_of, places_of
    place, some = places_of(points), np.flatnonzero(some)
    number = pieces_of(SimpleNamespace(points=points[: place.max() + 1], triangles=place[triangles[some]]))[place[triangles[some, 0]]]
    some = some[number == np.bincount(number).argmax()]
    used, faces = np.unique(triangles[some], return_inverse=True)
    return SimpleNamespace(points=points[used], triangles=faces.reshape(-1, 3), weights=weights[used])


def put_together(*surfaces):
    start = np.cumsum([0] + [len(one.points) for one in surfaces])
    return SimpleNamespace(points=np.concatenate([one.points for one in surfaces]), weights=np.concatenate([one.weights for one in surfaces]),
                           triangles=np.concatenate([one.triangles + number for one, number in zip(surfaces, start)]))


def spanned(trunk, joints):
    """The trunk of a top cut out of the skin, that no longer goes into the hollows of it: between the breasts and along the spine cloth goes straight across, so
    each point is taken out to the tightest belt round its height. Not over the armpits, where a belt would stand off the pit of the neck, nor at the armholes."""
    from toon_tailor import ANGLES, UP, Rounds, axes_of, filled, rounds
    arm, points = joints["LeftArm"], trunk.points
    middle, heights = np.array([0.0, points[:, 1].mean(), 0.0]), np.arange(points[:, 2].min() + 0.005, arm[2], 0.01)
    radius = filled(rounds(trunk, middle, axes_of(UP), heights))
    # How far out the body goes each way, and of all lines drawn there across that way the nearest one.
    ways = np.linspace(-np.pi, np.pi, 360, endpoint=False)[:, None]
    leans = np.cos(ANGLES - ways)
    far = (radius[:, None] * leans).max(axis=2)
    belt = np.where(leans > 0.05, far[:, :, None] / np.maximum(leans, 0.05), np.inf).min(axis=1)
    more = Rounds(middle, axes_of(UP), heights, np.maximum(belt / radius, 1))
    share = np.clip((arm[2] - 0.02 - points[:, 2]) / 0.06, 0, 1) * np.clip((0.85 - np.abs(points[:, 0]) / arm[0]) / 0.20, 0, 1)
    times = 1 + share * (more.far(points[:, 2], more.angle(points)) - 1)
    return SimpleNamespace(points=middle + (points - middle) * np.stack([times, times, np.ones(len(times))], axis=1), triangles=trunk.triangles, weights=trunk.weights)


def out_of_the_skin(skin, joints, bones, sex, word, long=False):
    """The old garment of somebody who has none ("top", or "bottom", that goes to the ankles if it is `long`): the skin it would cover, `OFF` metres off it."""
    from toon_tailor import normals_of, places_of
    share = lambda *names: skin.weights[:, [number for number, bone in enumerate(bones) if bone.startswith(names)]].sum(axis=1)
    points, hip = skin.points, joints["LeftUpLeg"]
    out = points + OFF * normals_of(points, skin.triangles, places_of(points))
    every = lambda some: some[skin.triangles].all(axis=1)
    arms = share("LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand")
    if word == "bottom":
        ends = joints["LeftFoot"][2] + 0.02 if long else hip[2] + THIGH[sex] * (joints["LeftLeg"][2] - hip[2])
        return piece(out, skin.triangles, skin.weights, every((points[:, 2] < hip[2] + RIM) & (points[:, 2] > ends) & (arms < 0.3)))
    neck = joints["Neck"]
    # The collar leans: at the pit of the neck it is 3 cm under the joint, behind as high as the joint.
    under = points[:, 2] < neck[2] - 0.012 + 0.30 * (points[:, 1] - neck[1])
    trunk = under & (share("Head") < 0.3) & (points[:, 2] > hip[2] - HEM)
    beyond, sleeves = np.zeros(len(points), bool), []
    for side in ("Left", "Right"):
        joint, elbow = joints[side + "Arm"], joints[side + "ForeArm"]
        far = (points - joint) @ (elbow - joint) / ((elbow - joint) @ (elbow - joint))
        mine = share(side + "Arm", side + "ForeArm", side + "Hand")
        sleeves.append((mine > 0.35) & (far > 0.0) & (far < SLEEVE))
        beyond |= (mine > 0.35) & (far >= SLEEVE)
    # A triangle over the line of the armhole belongs to the sleeve: the two pieces meet there.
    on_arm = [some[skin.triangles].any(axis=1) & every(trunk | some) & ~beyond[skin.triangles].any(axis=1) for some in sleeves]
    body = every(trunk) & ~on_arm[0] & ~on_arm[1] & ~beyond[skin.triangles].any(axis=1)
    return put_together(spanned(piece(out, skin.triangles, skin.weights, body), joints), *(piece(out, skin.triangles, skin.weights, some) for some in on_arm))


def measured(look, outfit):
    """The old garments of a person of Rio for the new ones to be cut by."""
    of = lambda word, **more: out_of_the_skin(look.skin, look.joints, look.bones, look.sex, word, **more)
    look.top = of("top") if "top" in outfit else None
    look.bottom = of("bottom", long=outfit["bottom"]["kind"] not in SHORT) if "bottom" in outfit else None
    look.whole = True
    return look


def prepare(scene):
    toon_outfits, toon_hair, toon_worn, toon_jewels = (importlib.import_module(name) for name in ("toon_outfits", "toon_hair", "toon_worn", "toon_jewels"))
    name, who = scene.name, scene.who
    toon_outfits.OUTFITS[name] = outfit(who)
    style, numbers = hair(who)
    if style:
        toon_hair.STYLE_OF[name] = style
        importlib.import_module(f"toon_hair_{style}").PEOPLE[name] = numbers
    on, ears = worn(who)
    if on:
        toon_worn.PEOPLE[name] = on
    if ears:
        toon_jewels.JEWELS[name] = ears
    scene.say("borrowed from the cast of before:", ", ".join(missing(who)) or "nothing")
