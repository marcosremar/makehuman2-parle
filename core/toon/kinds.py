"""
    License information: data/licenses/makehuman_license.txt

    Ready-made shapes, a snub nose, a square face, a stout body, and the rules by which people nobody has seen yet are put together out of them. The kinds, how often
    they come and what goes together are made up by us, and can be read and changed here. The middling measures at the end (MIDDLING, GIRTH, HEAD, HIPS) are
    still empty: they are to be read off the standard heads and bodies of this repository.

        FAMILIES["nose"].kinds                              # the noses there are; the tabs show them as pictures to choose from
        changes(marks, "nose", "snub")                      # {"shape.nose_tip_up": 0.85, ...}: that nose for this person, for `Editor.change_all`
        chosen(marks, "nose", person.shape())               # "snub", if theirs is that one
        stranger(numpy.random.default_rng(7), woman=True)   # somebody by lot: which kind of everything, how much of it, how old

    A kind is a few sliders of `core/toon/shape.py`, told from a middling person: a thin nose has the same breadth on everybody, however broad theirs was before. What somebody has of it
    already is taken off (`of_their_own`); where that can not be told, it is laid on what they have.
"""
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from core.toon import shape


@dataclass(frozen=True)
class Kind:
    name: str
    label: tuple                  # Portuguese, English
    values: dict                  # {slider: value}, told from a middling person
    often: tuple = (10, 10)       # how often it comes by lot among women and among men, against the others of its family; 0: never


@dataclass(frozen=True)
class Family:
    name: str
    label: tuple                  # what one chooses from it: ("Tipo de nariz", "Kind of nose")
    short: tuple                  # what it is: ("Nariz", "Nose")
    tab: str                      # "body" or "face"
    kinds: tuple
    also: tuple = ()              # sliders that belong to it and that no kind of it moves: only chance does
    moved: tuple = field(init=False)
    sliders: tuple = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "moved", tuple(dict.fromkeys(name for kind in self.kinds for name in kind.values)))
        object.__setattr__(self, "sliders", self.moved + self.also)

    def kind(self, name):
        return next(kind for kind in self.kinds if kind.name == name)


def family(name, label, short, tab, *kinds, also=()):
    return Family(name, label, short, tab, tuple(Kind(*kind) for kind in kinds), also)


# ---- what there is. Each: its name, how it is called, its sliders, how often it comes (women, men).

FAMILIES = {one.name: one for one in (
    family("build", ("Tipo de corpo", "Build"), ("Peso e formas", "Weight and forms"), "body",
           ("slim", ("Magro", "Slim"), {"weight": -0.28, "muscle": -0.30, "shoulders_wide": -0.15, "neck_thick": -0.10, "waist_wide": -0.10}, (20, 18)),
           ("middling", ("Comum", "Average"), {"weight": 0.0}, (24, 24)),
           ("athletic", ("Atlético", "Athletic"), {"weight": -0.14, "muscle": 0.50, "waist_wide": -0.15, "buttocks": 0.10}, (14, 20)),
           ("strong", ("Forte", "Strong"), {"weight": 0.06, "muscle": 1.0, "chest_wide": 0.20, "neck_thick": 0.20}, (2, 12)),
           ("curvy", ("Violão", "Curvy"), {"weight": 0.04, "waist_wide": -0.45, "hips_wide": 0.45, "bust_big": 0.40, "buttocks": 0.40, "thighs": 0.25}, (14, 0)),
           ("plump", ("Cheio", "Plump"), {"weight": 0.36}, (16, 14)),
           ("stout", ("Gordo", "Stout"), {"weight": 0.78}, (10, 12)),
           ("pear", ("Pera", "Pear"), {"weight": 0.10, "hips_wide": 0.70, "thighs": 0.60, "buttocks": 0.35, "shoulders_wide": -0.40, "chest_wide": -0.25, "bust_big": -0.20}, (8, 2)),
           ("barrel", ("Barril", "Barrel"), {"weight": 0.30, "belly": 0.55, "chest_deep": 0.45, "calves": -0.35, "thighs": -0.30, "hips_wide": -0.15}, (0, 10)),
           also=("upper_arms", "forearms", "back_broad", "bust_high", "shoulders_high")),
    family("proportion", ("Proporção", "Proportions"), ("Altura e proporção", "Height, proportions"), "body",
           ("natural", ("Natural", "Natural"), {"head_big": 0.0, "legs_long": 0.0}, (60, 60)),
           ("big_head", ("Cabeçudo", "Big head"), {"head_big": 0.55, "legs_long": -0.25, "neck_long": -0.20, "hands_big": 0.15}, (8, 8)),
           ("long_legs", ("Pernudo", "Long legs"), {"legs_long": 0.80, "torso_long": -0.25, "head_big": -0.22, "neck_long": 0.25, "tall": 0.25}, (14, 10)),
           ("short", ("Baixinho", "Short"), {"tall": -0.80, "legs_long": -0.45, "head_big": 0.25, "arms_long": -0.25}, (12, 10)),
           ("giant", ("Grandão", "Giant"), {"tall": 0.95, "head_big": -0.38, "hands_big": 0.55, "feet_big": 0.40, "arms_long": 0.25}, (4, 12)),
           ("doll", ("Boneco", "Doll"), {"head_big": 0.55, "legs_long": -0.55, "neck_long": -0.45, "hands_big": 0.55, "feet_big": 0.55, "arms_long": -0.30}, (0, 0)),
           also=("ankles", "wrists", "knees")),
    family("face", ("Formato do rosto", "Shape of the face"), ("Formato do rosto", "Shape of the face"), "face",
           ("oval", ("Oval", "Oval"), {"jaw_wide": -0.20, "jaw_corner": -0.35, "chin_wide": -0.10, "cheeks_full": 0.05, "face_long": 0.08}, (30, 20)),
           ("round", ("Redondo", "Round"), {"face_wide": 0.40, "cheeks_full": 0.45, "jaw_wide": 0.45, "jaw_corner": -0.55, "chin_wide": 0.25, "face_long": -0.35, "chin_long": -0.30, "face_round": 0.50}, (20, 16)),
           ("square", ("Quadrado", "Square"), {"jaw_wide": 0.60, "jaw_corner": 0.55, "chin_wide": 0.70, "cheeks_full": -0.15, "forehead_wide": 0.20, "face_long": 0.05}, (6, 24)),
           ("heart", ("Coração", "Heart"), {"forehead_wide": 0.40, "cheekbones_out": 0.30, "jaw_wide": -0.60, "jaw_corner": -0.50, "chin_wide": -0.60, "chin_long": 0.15}, (22, 6)),
           ("long", ("Comprido", "Long"), {"face_long": 0.60, "face_wide": -0.40, "chin_long": 0.40, "cheeks_full": -0.35, "jaw_wide": -0.15}, (12, 18)),
           ("broad_jaw", ("Queixudo", "Big jaw"), {"jaw_wide": 0.60, "chin_wide": 0.75, "chin_long": 0.45, "chin_out": 0.35, "forehead_wide": -0.40, "temples": -0.30, "jaw_corner": 0.35}, (2, 14)),
           also=("cheekbones_high", "skull_high", "skull_wide", "forehead_high", "forehead_out")),
    family("eyes", ("Tipo de olho", "Kind of eyes"), ("Olhos", "Eyes"), "face",
           ("large", ("Grandes", "Large"), {"eyes_big": 0.70, "eyes_high": 0.25, "eyes_deep": -0.15}, (24, 12)),
           ("small", ("Pequenos", "Small"), {"eyes_big": -0.70, "eyes_deep": 0.15}, (10, 20)),
           ("round", ("Redondos", "Round"), {"eyes_wide": -0.40, "eyes_high": 0.55, "eyes_big": 0.15}, (14, 14)),
           ("almond", ("Amendoados", "Almond"), {"eyes_wide": 0.50, "eyes_high": -0.25, "eyes_tilt": 0.35}, (24, 16)),
           ("slanted", ("Puxados", "Slanted"), {"eyes_tilt": 0.75, "eyes_high": -0.40, "eyes_wide": 0.35}, (14, 14)),
           ("drooping", ("Caídos", "Drooping"), {"eyes_tilt": -0.70, "eyes_high": -0.15}, (14, 24)),
           also=("eyes_apart", "eyes_up")),
    family("brows", ("Tipo de sobrancelha", "Kind of brows"), ("Sobrancelhas", "Brows"), "face",
           ("calm", ("Calmas", "Calm"), {"brows_up": 0.0, "brows_tilt": 0.0}, (40, 40)),
           ("high", ("Altas", "High"), {"brows_up": 0.60, "brow_bone": -0.30, "brows_apart": 0.15}, (24, 10)),
           ("fierce", ("Bravas", "Fierce"), {"brows_tilt": 0.55, "brows_up": -0.35, "brows_apart": -0.45, "brow_bone": 0.45}, (12, 26)),
           ("sad", ("Tristes", "Sad"), {"brows_tilt": -0.75, "brows_up": 0.15, "brows_apart": -0.10}, (12, 12))),
    family("nose", ("Tipo de nariz", "Kind of nose"), ("Nariz", "Nose"), "face",
           ("small", ("Pequeno", "Small"), {"nose_long": -0.35, "nose_wide": -0.35, "nose_out": -0.35, "nose_tip_big": -0.50, "nose_tip_up": 0.25, "nose_wings": -0.35}, (26, 8)),
           ("thin", ("Fino", "Thin"), {"nose_wide": -0.60, "nose_wings": -0.65, "nose_bridge_wide": -0.60, "nose_tip_big": -0.40, "nose_root": 0.30, "nose_out": 0.15}, (18, 14)),
           ("broad", ("Largo", "Broad"), {"nose_wide": 0.70, "nose_wings": 0.60, "nose_tip_big": 0.35, "nose_bridge_wide": 0.35, "nostrils": 0.35, "nose_out": -0.10}, (18, 22)),
           ("snub", ("Arrebitado", "Snub"), {"nose_tip_up": 0.45, "nose_bridge": -0.45, "nose_long": -0.25, "nose_root": -0.10}, (20, 10)),
           ("hooked", ("Aquilino", "Hooked"), {"nose_bridge": 0.50, "nose_tip_up": -0.45, "nose_out": 0.30, "nose_long": 0.25, "nose_root": 0.25, "nose_wide": -0.10}, (6, 20)),
           ("bulbous", ("Batata", "Bulbous"), {"nose_tip_big": 0.80, "nose_wings": 0.35, "nose_out": 0.25, "nose_wide": 0.25, "nose_bridge_wide": -0.20}, (8, 20))),
    family("mouth", ("Tipo de boca", "Kind of mouth"), ("Boca", "Mouth"), "face",
           ("small", ("Pequena", "Small"), {"mouth_wide": -0.50, "lip_upper": 0.05, "lip_lower": 0.10}, (16, 12)),
           ("full", ("Carnuda", "Full"), {"lip_upper": 0.75, "lip_lower": 0.75, "mouth_bow": 0.30, "mouth_out": 0.25}, (28, 16)),
           ("thin", ("Fina", "Thin"), {"lip_upper": -0.35, "lip_lower": -0.45, "mouth_wide": 0.10}, (10, 26)),
           ("wide", ("Larga", "Wide"), {"mouth_wide": 0.80, "lip_lower": 0.10}, (16, 24)),
           ("heart", ("Coração", "Heart"), {"mouth_bow": 0.90, "lip_upper": 0.40, "lip_lower": 0.35, "mouth_wide": -0.35}, (16, 2)),
           ("smiling", ("Sorridente", "Smiling"), {"mouth_corners": 0.60, "mouth_wide": 0.30}, (14, 16)),
           also=("mouth_up",)),
    family("ears", ("Tipo de orelha", "Kind of ears"), ("Orelhas", "Ears"), "face",
           ("small", ("Pequenas", "Small"), {"ears_big": -0.60, "ears_out": -0.30}, (40, 26)),
           ("large", ("Grandes", "Large"), {"ears_big": 0.85, "ears_out": 0.15}, (10, 24)),
           ("standing_off", ("De abano", "Sticking out"), {"ears_out": 0.70, "ears_big": 0.25}, (8, 18)),
           also=("ears_up",)),
)}

OF = {slider: one.name for one in FAMILIES.values() for slider in one.sliders}          # to which family a slider belongs; those no kind and no chance moves go with their neighbours
OF |= {"under_chin": "face", "skull_back": "face"}

# ---- the rules of the lot

# What goes together: who is of the first kind is of the second so many times as often as anybody else.
TOGETHER = (
    ("build", "stout", "face", "round", 3.5), ("build", "plump", "face", "round", 2.5), ("build", "stout", "face", "long", 0.2), ("build", "stout", "face", "heart", 0.3),
    ("build", "slim", "face", "long", 2.0), ("build", "slim", "face", "round", 0.4), ("build", "strong", "face", "square", 2.5), ("build", "strong", "face", "broad_jaw", 3.0),
    ("build", "strong", "face", "heart", 0.3), ("build", "slim", "nose", "bulbous", 0.5), ("build", "stout", "nose", "bulbous", 1.6), ("build", "stout", "nose", "thin", 0.5),
    ("build", "barrel", "proportion", "long_legs", 0.3), ("build", "stout", "proportion", "long_legs", 0.3), ("build", "slim", "proportion", "long_legs", 1.8),
    ("build", "strong", "proportion", "giant", 2.0), ("build", "stout", "proportion", "short", 1.6), ("face", "long", "nose", "hooked", 2.0), ("face", "long", "nose", "small", 0.5),
    ("face", "round", "nose", "hooked", 0.4), ("face", "broad_jaw", "mouth", "small", 0.3), ("face", "heart", "mouth", "heart", 2.0), ("eyes", "slanted", "brows", "high", 1.5),
    ("eyes", "drooping", "brows", "sad", 2.0),
)
# How old: how often that is so, and what it does to a shape, laid on all the rest.
AGES = {
    "young": (35, {"cheeks_full": 0.10, "eyes_big": 0.10, "nose_long": -0.08, "neck_thick": -0.10, "bust_high": 0.15}),
    "grown": (45, {}),
    "old": (20, {"under_chin": 0.27, "eyes_high": -0.24, "eyes_tilt": -0.21, "eyes_deep": 0.17, "brows_up": -0.14, "brows_tilt": -0.18, "nose_long": 0.22, "nose_tip_up": -0.26, "nose_tip_big": 0.16,
                 "ears_big": 0.34, "lip_upper": -0.23, "lip_lower": -0.17, "mouth_corners": -0.20, "cheeks_full": -0.14, "jaw_corner": 0.12, "waist_wide": 0.24, "belly": 0.21, "bust_high": -0.39,
                 "tall": -0.12, "shoulders_high": -0.15, "shoulders_wide": -0.11, "neck_long": -0.18, "buttocks": -0.19}),
}
# A child is only made of somebody (`mix.Lot.relative`), never by lot.
CHILD = {"tall": -1.0, "head_big": 0.4, "legs_long": -0.25, "shoulders_wide": -0.45, "chest_wide": -0.15, "chest_deep": -0.13, "bust_big": -0.6, "hips_wide": -0.2, "muscle": -0.25, "neck_thick": -0.25,
         "hands_big": -0.2, "feet_big": -0.12, "eyes_big": 0.32, "nose_long": -0.34, "nose_out": -0.25, "nose_wide": -0.13, "nose_bridge": -0.3, "chin_long": -0.33, "chin_out": -0.2, "jaw_wide": -0.11,
         "cheeks_full": 0.26, "face_long": -0.23, "mouth_wide": -0.18, "brow_bone": -0.22, "ears_big": 0.07}
# How much of a kind somebody has, from least to most: few are the thing itself.
AMOUNT = (0.55, 1.05)
# And what is left to chance, whatever kind somebody is: how far a slider commonly goes from there. What is not named here goes by the number of its tab.
CHANCE = {"face": 0.17, "body": 0.13, "tall": 0.38, "head_big": 0.12, "legs_long": 0.20, "weight": 0.10, "muscle": 0.16, "eyes_apart": 0.22, "eyes_up": 0.20, "mouth_up": 0.22, "ears_up": 0.25, "arms_long": 0.10,
          "nose_long": 0.22, "nose_wide": 0.20, "skull_wide": 0.10, "bust_big": 0.22, "hands_big": 0.12, "feet_big": 0.12}

# ---- what somebody has of it already

# What is middling, for a woman and for a man, in eye distances from the middle between the eyes: to be read off the two standard heads of this repository (`tools/toon_heads.py`), a pair for each
# name (hers, his). (Which place of a face, along which way.) Until then nobody is told to have anything of it already. The numbers that stood here came from elsewhere and are not to come back.
MIDDLE_AT = {"nose_wide": ("wing", 0), "nose_out": ("tip", 1), "nose_long": ("under", 2), "mouth_wide": ("corner", 0), "jaw_wide": ("jaw", 0), "face_long": ("foot", 2)}
MIDDLING = {}
# Of a body: how far waist and belly stand out together, in thousandths of the stature; how large the distance of the eyes is and how high the hips are, in shares of it. From the standard bodies too.
GIRTH = HEAD = HIPS = None


def of_their_own(marks):
    """{slider: value}: how far somebody is from a middling person already, for those sliders of which that can be told. Kept with the marks."""
    if getattr(marks, "_their_own", None) is None:
        marks._their_own = _of_their_own(marks)
    return marks._their_own


def _of_their_own(marks):
    known, out = shape.known(marks), {}
    body = getattr(known, "body", None)
    woman = body.woman if body is not None else 0.5
    between = lambda pair: pair[1] + woman * (pair[0] - pair[1])
    if hasattr(known, "tip"):
        places = {"wing": known.wing, "tip": known.tip, "under": (0.0, known.tip[1] + 0.1, known.under), "corner": known.corner, "jaw": known.jaw, "foot": known.foot}
        for name, (spot, way), (hers, his) in ((name, MIDDLE_AT[name], pair) for name, pair in MIDDLING.items()):
            place = np.array(places[spot], float)
            # How far a nose stands out is told from the lips behind it.
            now = place[way] - (known.front if spot == "tip" else 0.0)
            does = shape.SLIDERS[name].field((marks.middle + marks.unit * place)[None], marks, "any")[0, way] / marks.unit
            if abs(does) > 0.01:
                out[name] = float((now - between((hers, his))) / does)
    if body is not None and None not in (GIRTH, HEAD, HIPS):
        rows = shape.between(shape.STOUT_MAN, shape.STOUT_WOMAN, body)
        now = (shape.line(0.36, *body.rows[:, :2].T) - shape.line(0.20, body.rows[:, 0], body.rows[:, 2])) * 1000 / body.stature
        out["weight"] = float((now - between(GIRTH)) / (rows[5, 1] + rows[4, 2]))
        # Longer legs lift the hips and the crown alike.
        share, longer = (body.hip[2] - body.floor) / body.stature, float(shape.step(body.hip[None], marks, {"legs_long": 1.0})[0, 2]) / body.stature
        out["legs_long"] = float((share - between(HIPS)) / ((share + longer) / (1 + longer) - share))
        if hasattr(marks, "unit"):
            out["head_big"] = float((marks.unit / body.stature / between(HEAD) - 1) / shape.SLIDERS["head_big"].grows)
    return {name: min(max(value, -1.5), 1.5) for name, value in out.items()}


def values(marks, name, kind):
    """{slider: value}: that kind of that family for this person, as far as their sliders go."""
    own, out = of_their_own(marks), {}
    for slider, value in FAMILIES[name].kind(kind).values.items():
        low, high = shape.ends(slider, marks)
        out[slider] = round(float(np.clip(value - own.get(slider, 0.0), low, high)), 3)
    return out


def changes(marks, name, kind):
    """What changes in a document then, {path: value}: the sliders of the family of which the kind says nothing go back to rest."""
    told = values(marks, name, kind)
    return {f"shape.{slider}": told.get(slider) or None for slider in FAMILIES[name].moved}


def shape_of(told, more=None, marks=None):
    """{slider: value}: the shape of somebody who is told in kinds, `told` {family: name or (name, how much of it)}, and in sliders beside that, `more` {slider: value}, all of it from a middling
    person; laid on the one with these marks (None: they are middling themselves), and no further than the sliders go."""
    out, own = {}, of_their_own(marks) if marks is not None else {}
    for name, kind in (told or {}).items():
        kind, much = (kind, 1.0) if isinstance(kind, str) else kind
        for slider, value in FAMILIES[name].kind(kind).values.items():
            out[slider] = out.get(slider, -own.get(slider, 0.0)) + much * value
    for slider, value in (more or {}).items():
        out[slider] = out.get(slider, -own.get(slider, 0.0)) + value
    ends = {slider: shape.ends(slider, marks) if marks is not None else (shape.SLIDERS[slider].low, shape.SLIDERS[slider].high) for slider in out}
    return {slider: round(float(np.clip(value, *ends[slider])), 3) for slider, value in out.items()}


def chosen(marks, name, now):
    """Which kind of that family somebody has whose sliders stand at `now`; None if it is none of them."""
    for kind in FAMILIES[name].kinds:
        told = values(marks, name, kind.name)
        if all(abs(now.get(slider, 0.0) - told.get(slider, 0.0)) < 0.002 for slider in FAMILIES[name].moved):
            return kind.name
    return None


# ---- by lot

def stranger(dice, woman, age=None, told=None, more=None):
    """Somebody by lot, told from a middling person: `values` {slider: value}, `kinds` {family: name}, `age`. `dice` is a generator of numpy: the same one throws the same person. What was said of
    them is not thrown: `told` {family: (name, how much of it)}, `more` {slider: value}; the rest goes with it as TOGETHER says."""
    sex, out, kinds = 0 if woman else 1, {}, {}
    thrown = lambda names, odds: names[int(dice.choice(len(names), p=np.array(odds, float) / sum(odds)))]
    age = age or thrown(list(AGES), [often for often, _ in AGES.values()])
    for name, one in FAMILIES.items():
        odds = [kind.often[sex] * np.prod([times for first, is_, second, then, times in TOGETHER if second == name and then == kind.name and kinds.get(first) == is_]) for kind in one.kinds]
        kind, much = thrown(one.kinds, odds), float(dice.uniform(*AMOUNT))
        if name in (told or {}):
            kind, much = one.kind(told[name][0]), told[name][1]
        kinds[name] = kind.name
        for slider in one.sliders:
            out[slider] = out.get(slider, 0.0) + much * kind.values.get(slider, 0.0) + CHANCE.get(slider, CHANCE[one.tab]) * float(np.clip(dice.normal(), -2.0, 2.0))
    for slider, value in AGES[age][1].items():
        out[slider] = out.get(slider, 0.0) + value * float(dice.uniform(0.7, 1.1))
    for slider, value in (more or {}).items():
        # What was said counts, and no chance beside it.
        out[slider] = value + sum(kinds_much[1] * FAMILIES[name].kind(kinds_much[0]).values.get(slider, 0.0) for name, kinds_much in (told or {}).items())
    return SimpleNamespace(values=out, kinds=kinds, age=age)
