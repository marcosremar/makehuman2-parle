"""
    License information: data/licenses/makehuman_license.txt

    What a person can wear on the head, in the ears and before the eyes: what there is, what one may choose of each thing, what goes together, and the quick pieces of it for
    the screen (`make`, as `core/toon/workshop.py` asks for them). The tab of the accessories shows it as pictures, and people that are drawn by lot take theirs from it. Only
    what a generator makes stands here (`tools/toon_worn.py`, `tools/toon_jewels.py`); a new thing is one more entry in THINGS, and a test asks the generators whether they
    know its words.

        thing = THINGS["sunglasses"]
        thing.label                                  # ("Óculos escuros", "Sunglasses")
        [ask.word for ask in thing.asks]             # ["shape", "colour", "lens", "thick"]: the row for a colour changes `worn.glasses.colour`
        worn_by(person)                              # {"cap": {"colour": [...]}}: the things they have on, and what is said of each
        put_on(person, "boater")                     # {"worn.cap": None, "worn.hat": {...}}: what changes then, for `editor.change_all`: one step back
        take_off("boater")                           # {"worn.hat": None}
        in_the_way(person, "cap")                    # why they can not wear it as they are, in words for the window; None if they can
        clashes(person)                              # [("cap", "sunglasses_up")]: what a document from elsewhere says that can not be

    In the document a thing is a word under `worn` with its own words in it, those of `tools/toon_people.py`. So there is one pair of glasses and one hat at a time, and which
    it is is told by what is said of it: glasses with a `lens` are dark, with `up` they are pushed up into the hair.

    Each thing takes a place on the body. Who puts on another one there loses the first, but glasses on the head come down on the nose when a hat is put on, as one does it.
    What two things of the same word have in common stays: the frame is still red when one goes from round glasses to square ones.
"""
import copy
import importlib.util
import weakref
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np

READS = {"worn": ("worn", "hair")}          # the hair, for glasses lie on it or have their arms in it
if importlib.util.find_spec("core.toon.parts.hair") is None:
    # As long as nobody makes hair here, that of the file goes under a hat. Who makes it asks for `under_a_hat` at the end.
    READS["hair"] = ("worn.hat", "worn.cap")
# What is offered first: any other colour can be had. Red, green and blue, 0..255.
FRAMES = ((28, 26, 30), (70, 46, 34), (150, 92, 48), (176, 130, 60), (196, 198, 204), (150, 58, 52),
          (104, 30, 44), (30, 40, 64), (44, 96, 156), (36, 88, 70), (214, 120, 144), (238, 234, 226))
LENSES = ((26, 22, 24), (74, 48, 34), (40, 60, 48), (38, 58, 96), (88, 32, 44))
STRAWS = ((244, 238, 222), (222, 186, 120), (178, 132, 80), (112, 76, 52), (52, 48, 46))
RIBBONS = ((170, 26, 34), (150, 60, 40), (32, 32, 36), (28, 40, 78), (24, 134, 80), (250, 196, 40), (244, 242, 236), (240, 110, 150))
CLOTHS = ((32, 32, 36), (244, 242, 236), (98, 100, 106), (28, 40, 78), (28, 84, 180), (206, 38, 48),
          (238, 104, 28), (250, 196, 40), (24, 134, 80), (240, 110, 150), (206, 184, 150), (112, 76, 52))
METALS = ((236, 184, 72), (206, 208, 214), (226, 160, 132), (206, 38, 48), (244, 242, 236), (32, 32, 36))
PEARLS = ((244, 240, 232), (240, 240, 245), (236, 184, 72), (206, 208, 214), (240, 170, 186), (52, 52, 60))


@dataclass(frozen=True)
class Ask:
    """Something one may choose of a thing: a word in the document and a row in the tab."""
    word: str
    label: tuple                  # Portuguese, English
    kind: str                     # "colour", "size" or "choice"
    start: object = None          # what is said when the thing is put on; None: nothing, and then it is as `usual`
    among: tuple = ()             # the colours that are offered, or what one chooses among: (value, label)
    low: float = 0.0              # of a size, how small and how large it may be
    high: float = 0.0
    usual: object = None
    more: bool = False            # seldom needed: under "Mais"


@dataclass(frozen=True)
class Thing:
    name: str
    word: str                     # in the document, under `worn`
    group: str                    # one of GROUPS
    label: tuple                  # Portuguese, English
    short: tuple                  # the same under a picture of it, where there is room for ten letters
    takes: str                    # the place on the body it needs for itself
    piece: str                    # what its mesh is called in the file for the game
    asks: tuple                   # of Ask
    says: tuple = ()              # what makes it this thing and no other of its word: (word, value)
    needs: tuple = ()             # words without which it is not this one
    gives_way_as: str = ""        # what it is when another thing needs its place; nothing: it is taken off


GROUPS = {"face": ("Rosto", "Face"), "head": ("Cabeça", "Head"), "ears": ("Orelhas", "Ears")}
SHAPE = Ask("shape", ("Formato", "Shape"), "choice", "round", (("round", ("Redondo", "Round")), ("square", ("Quadrado", "Square"))))
FRAME = Ask("colour", ("Armação", "Frame"), "colour", (70, 46, 34), FRAMES)
# A dark pair whose frame nobody chose has it in the colour of its lenses.
DARK_FRAME = Ask("colour", ("Armação", "Frame"), "colour", None, FRAMES)
LENS = Ask("lens", ("Lentes", "Lenses"), "colour", (26, 22, 24), LENSES)
THICK = Ask("thick", ("Grossura da armação", "Thickness of the frame"), "size", low=0.8, high=1.4, usual=1.0, more=True)
STRAW, RIBBON = Ask("colour", ("Palha", "Straw"), "colour", (244, 238, 222), STRAWS), Ask("band", ("Fita", "Ribbon"), "colour", (170, 26, 34), RIBBONS)

# Of two that fit what a document says the first is meant.
THINGS = {thing.name: thing for thing in (
    Thing("sunglasses_up", "glasses", "face", ("Escuros na cabeça", "Sunglasses pushed up"), ("Na cabeça", "Pushed up"), "crown", "Acc_Glasses",
          (SHAPE, DARK_FRAME, LENS, THICK), says=(("up", True),), gives_way_as="sunglasses"),
    Thing("sunglasses", "glasses", "face", ("Óculos escuros", "Sunglasses"), ("Escuros", "Dark"), "eyes", "Acc_Glasses", (SHAPE, DARK_FRAME, LENS, THICK), needs=("lens",)),
    Thing("round_glasses", "glasses", "face", ("Óculos redondos", "Round glasses"), ("Redondos", "Round"), "eyes", "Acc_Glasses", (FRAME, THICK), says=(("shape", "round"),)),
    Thing("square_glasses", "glasses", "face", ("Óculos quadrados", "Square glasses"), ("Quadrados", "Square"), "eyes", "Acc_Glasses", (FRAME, THICK),
          says=(("shape", "square"),)),
    Thing("cap", "cap", "head", ("Boné", "Cap"), ("Boné", "Cap"), "crown", "Acc_Cap",
          (Ask("colour", ("Boné", "Cap"), "colour", (28, 40, 78), CLOTHS), Ask("button", ("Botão de cima", "Button on top"), "colour", None, CLOTHS, more=True))),
    Thing("boater", "hat", "head", ("Chapéu de sambista", "Boater"), ("Sambista", "Boater"), "crown", "Acc_Straw_Hat", (STRAW, RIBBON), says=(("shape", "boater"),)),
    Thing("straw_hat", "hat", "head", ("Chapéu de palha", "Straw hat"), ("Palha", "Straw"), "crown", "Acc_Straw_Hat",
          (replace(STRAW, start=(222, 186, 120)), replace(RIBBON, start=(150, 60, 40))), says=(("shape", "straw"),)),
    Thing("hoops", "hoops", "ears", ("Argolas", "Hoops"), ("Argolas", "Hoops"), "lobes", "Acc_Earrings",
          (Ask("size", ("Tamanho", "Size"), "size", 1.3, low=1.0, high=2.0), Ask("colour", ("Cor", "Colour"), "colour", (236, 184, 72), METALS))),
    Thing("studs", "studs", "ears", ("Brincos de pérola", "Pearl studs"), ("Pérolas", "Pearls"), "lobes", "Acc_Earrings",
          (Ask("colour", ("Cor", "Colour"), "colour", (244, 240, 232), PEARLS),)),
)}
# The order in which they are shown: one group after the other, and first what is seen most.
SHELF = ("round_glasses", "square_glasses", "sunglasses", "sunglasses_up", "cap", "boater", "straw_hat", "hoops", "studs")
# What of the hair needs a place for itself, and what is told to who would put something there.
OF_THE_HAIR = {"turban": ("crown", ("O turbante cobre a cabeça. Para usar isto, troque o cabelo.", "The turban covers the head. To wear this, choose other hair."))}


def called(word, told):
    """Which thing that is of which a document says `told` under `word`; None if it is none of these (then it is left as it is)."""
    for thing in THINGS.values():
        if thing.word == word and all(told.get(one) == value for one, value in thing.says) and all(told.get(one) for one in thing.needs):
            return thing
    return None


def worn_by(person):
    """{name of the thing: what is said of it} of all a person has on, in the order in which it is said."""
    found = {}
    for word, told in (person.get("worn") or {}).items():
        thing = called(word, told)
        if thing:
            found[thing.name] = told
    return found


def told_of(thing, before=None):
    """What a document says of a thing that is just put on: what it had in common with the one `before` it, else what one begins with."""
    kept = {}
    for ask in thing.asks:
        had = (before or {}).get(ask.word)
        if had is not None and (ask.kind != "choice" or any(had == value for value, _ in ask.among)):
            kept[ask.word] = had
        elif ask.start is not None:
            kept[ask.word] = ask.start
    return {**kept, **dict(thing.says)}


def in_the_way(person, name):
    """Why a person can not wear that thing with the hair they have (Portuguese, English); None if they can. Other things are never in the way: they go."""
    takes, why = OF_THE_HAIR.get(person.get("hair.style"), (None, None))
    return why if THINGS[name].takes == takes else None


def put_on(person, name):
    """{path: value} of all that changes in the document when a person puts that thing on; nothing if it is there already or can not be worn (`in_the_way`)."""
    thing, worn = THINGS[name], worn_by(person)
    if name in worn or in_the_way(person, name):
        return {}
    changes = {}
    for other in (THINGS[one] for one in worn):
        if other.word != thing.word and other.takes == thing.takes:
            changes[f"worn.{other.word}"] = told_of(THINGS[other.gives_way_as], worn[other.name]) if other.gives_way_as else None
    return {**changes, f"worn.{thing.word}": told_of(thing, person.get(f"worn.{thing.word}"))}


def take_off(name):
    """{path: value} for a thing that goes."""
    return {f"worn.{THINGS[name].word}": None}


def clashes(person):
    """Two and two what a document says that can not be worn together, by name; with the hair it is (thing, "hair")."""
    worn = [THINGS[name] for name in worn_by(person)]
    two = [(one.name, other.name) for number, one in enumerate(worn) for other in worn[number + 1:] if one.takes == other.takes]
    return two + [(one.name, "hair") for one in worn if in_the_way(person, one.name)]


# What the cast of before has on in their files, as far as there are words for it: so that it stays on when they get something more. Once somebody changes one of these
# things, it is made anew as those of today are.
CAME_WITH = {
    "lucia": {"glasses": {"shape": "round", "colour": (50, 35, 28), "lens": (27, 21, 20), "up": True}},
    "sandra": {"glasses": {"shape": "square", "colour": (40, 32, 32), "lens": (26, 20, 19), "up": True}},
    "seu-jorge": {"glasses": {"shape": "round", "colour": (156, 106, 55)}}, "seu-manoel": {"glasses": {"shape": "round", "colour": (255, 199, 79)}},
    "paulo": {"glasses": {"shape": "square", "colour": (255, 199, 79)}},
    "tiao": {"cap": {"colour": (204, 184, 148)}}, "artista": {"cap": {"colour": (204, 184, 148)}}, "guia": {"cap": {"colour": (230, 230, 226)}},
    "bia": {"cap": {"colour": (230, 230, 226)}, "studs": {"colour": (240, 231, 214)}}, "peladeiro": {"cap": {"colour": (32, 32, 34)}},
    "seu-nelson": {"cap": {"colour": (32, 32, 34)}},
    "mariana": {"hat": {"shape": "straw", "colour": (233, 194, 119), "band": (18, 27, 69)}},
    "dona-marta": {"hoops": {"size": 1.55, "colour": (237, 176, 69)}}, "claudia": {"hoops": {"size": 1.55, "colour": (237, 176, 69)}},
}


def came_with(who):
    """What one of the cast of before ("lucia") wears in their file, in the words of a document; {} for anybody else. `Person.start` asks for it."""
    return {"worn": copy.deepcopy(CAME_WITH[who])} if who in CAME_WITH else {}


# ---- the quick pieces

# What came with the cast of before without a word for it, and the place it takes: it goes when something else is put there.
OLD_TAKES = {"Acc_Turban_Band": "crown"}
# What some files of the cast of before call theirs.
OLD_NAMES = {"elvs_twisty_hoops1": "Acc_Earrings", "toigo_pearl_earrings": "Acc_Earrings", "toigo_pearl_necklace": "Acc_Necklace"}
# How many points the map of a cap or a hat has on the screen; the file has twice as many each way.
QUICK_MAP = 512
# How many painted things are kept, for the way back and for a colour that is chosen twice.
PAINTED = 24
# And how many pieces of hair under a hat.
PRESSED = 12
HEADS = weakref.WeakKeyDictionary()       # {figure: Head}


def generators():
    """Those that make things for the head and those for the ears. They take a second to be read: only who makes something asks for them."""
    from core.toon import places
    places.tools()
    import toon_jewels
    import toon_worn
    return toon_worn, toon_jewels


def style_of(told, cm):
    """What a word of the document is as a generator takes it, and that generator. `cm`: what a centimetre of the table of the people is on this head."""
    for tool in generators():
        for style in tool.of_rio(told, cm):
            return style, tool
    raise ValueError(f"no generator makes {', '.join(told)}")


class Head:
    """The head of a figure as the generators see one (`toon_worn.Face`), with all that was made on it so far."""

    def __init__(self, figure):
        self.figure = weakref.proxy(figure)
        self.forms, self.painted, self.pressed, self.inside = {}, OrderedDict(), OrderedDict(), (None, None)
        tool, jewels = generators()
        marks, skin = figure.marks, figure.own["skin"][0]
        points, brows = np.asarray(skin.points, float), np.concatenate([np.zeros((0, 3)), *(piece.points for piece in figure.own["brows"])])
        self.cm = tool.table_cm(marks)
        self.face = tool.Face(points, np.asarray(skin.triangles), marks.middle, marks.unit, in_every_shape(figure), brows, marks.nose)
        # The lobes are found by the map of the skin, as for the people of Rio, and on a skin with another map by the form of the ears.
        spots = None if skin.uv is None else np.asarray(skin.uv, float) * (1, -1) + (0, 1)
        ear = None if spots is None else jewels.ear_by_map(spots, (points - marks.middle) / marks.unit)
        self.of_ears = copy.copy(self.face)
        if ear is not None:
            self.of_ears.ear = ear[self.face.near]

    def form(self, thing, told):
        """The piece without its paint, and what the painter wants to know: made once for each form, whatever its colours are."""
        colours = {ask.word for ask in thing.asks if ask.kind == "colour"}
        # Glasses lie on the hair, or have their arms in it.
        hair = [piece for piece in self.figure.pieces if piece.part == "hair"] if thing.word == "glasses" else []
        # (By its name, not its word: dark glasses have something in their rims.)
        key = (thing.name, *((word, value) for word, value in sorted(told.items()) if word not in colours), *(id(piece.points) for piece in hair))
        if key not in self.forms:
            style, tool = style_of({thing.word: told}, self.cm)
            face = self.of_ears if thing.takes == "lobes" else self.face
            made = tool.glasses_with(face, style, as_one(hair)) if thing.word == "glasses" else tool.KINDS[style["kind"]][0](face, style)
            # (The hair is kept with it: another one that takes the place of these arrays in memory would have their number.)
            # (Glasses are two pieces: the frame, and the panes one sees through.)
            parts = tool.parted(made) if thing.word == "glasses" else (made,)
            self.forms[key] = tuple(self.unpainted(thing, part, style, made) for part in parts if part), made, hair
        return key, self.forms[key]

    def under(self, piece, hat):
        """A piece of hair with what would come through a hat pressed in under it (the hat as a `Piece`), as the file has it."""
        key = id(piece.points), id(hat.points)
        if key not in self.pressed:
            from toon_hair_short import Hat
            seen = lambda points: (np.asarray(points, float) - self.face.middle) / self.face.apart
            if self.inside[0] is not hat:
                self.inside = hat, Hat(self.face.skull, seen(hat.points), np.asarray(hat.triangles))
            rest, skull = seen(piece.points), self.face.skull
            deep = beside_as_well(rest, np.linalg.norm(rest - self.inside[1].under(rest, 0.05), axis=1), np.asarray(piece.triangles))
            away = rest - skull.middle
            far = np.linalg.norm(away, axis=1)
            # Not into the skin.
            stays = np.maximum(far - deep, np.minimum(far, skull.radius(skull.disc(rest)) + 0.015))
            now = self.face.middle + self.face.apart * (skull.middle + away * (stays / np.maximum(far, 1e-9))[:, None])
            # (Those it was made of are kept with it, as above.)
            self.pressed[key] = replace(piece, points=now.astype(np.float32), normals=None), piece, hat
            while len(self.pressed) > PRESSED:
                self.pressed.popitem(last=False)
        return self.pressed[key][0]

    def unpainted(self, thing, part, style, made):
        from core.toon import follow
        from core.toon.figure import Piece, Surface, length_one, places_of

        points, triangles, uv, from_which = as_drawn(part)
        bones, weights = follow.with_joint(points, self.figure, "Head")
        keys = with_the_skin(self.figure, made.at, made.of[from_which]) if thing.takes == "lobes" else {}
        return Piece(name=thing.piece, part="worn", points=points.astype(np.float32), triangles=triangles, uv=uv.astype(np.float32), rough=style["roughness"],
                     normals=length_one(Surface(triangles, places_of(points)).facing(points.astype(np.float32))), bones=bones, weights=weights, keys=keys)

    def pieces(self, thing, told, quick=True):
        """A thing as it is drawn, in its colours: one piece, and of glasses the panes as a second."""
        form, (bare, made, _) = self.form(thing, told)
        style, tool = style_of({thing.word: told}, self.cm)
        key = form, repr(sorted(told.items())), quick
        if key not in self.painted:
            paint = tool.KINDS[style["kind"]][1]
            small = {"size": QUICK_MAP} if quick and style["kind"] in ("cap", "hat") else {}
            # The painters count their rows from below.
            as_image = lambda picture: np.ascontiguousarray(np.round(255 * np.clip(picture[::-1], 0, 1)).astype(np.uint8))
            self.painted[key] = [replace(bare[0], image=as_image(paint(made, style, **small)))]
            self.painted[key] += [replace(glass, name=thing.piece + tool.LENS, image=as_image(tool.glass_map(style)), rough=0.35, seen_through="BLEND") for glass in bare[1:]]
        self.painted.move_to_end(key)
        while len(self.painted) > PAINTED:
            self.painted.popitem(last=False)
        return self.painted[key]


def in_every_shape(figure):
    """Where the skin and the brows near the eyes go in every expression at full weight (n x 3): no glasses may touch it."""
    marks, found = figure.marks, []
    for piece in (*figure.own["skin"], *figure.own["brows"]):
        rest = np.asarray(piece.points, float)
        near = (np.abs(rest[:, 2] - marks.middle[2]) < 0.9 * marks.unit) & (rest[:, 1] < marks.middle[1] + 0.8 * marks.unit)
        found.append(rest[near])
        for told in piece.keys.values():
            places, moves, _ = told
            found.append((rest[places] + moves)[near[places]])
    return np.concatenate(found)


def as_one(pieces):
    """The points and the triangles of all of them; None if there are none."""
    starts = np.cumsum([0, *(len(piece.points) for piece in pieces)])
    if not pieces:
        return None
    return np.concatenate([piece.points for piece in pieces]).astype(float), np.concatenate([np.asarray(piece.triangles) + start for piece, start in zip(pieces, starts)])


def as_drawn(made):
    """What a generator made as the card draws it: one point for each place on the map a point has, triangles, that map with its first row above, and which point each one
    was."""
    corners, sizes = np.concatenate([np.asarray(face) for face in made.faces]), np.array([len(face) for face in made.faces])
    rows = np.column_stack([corners, np.round(np.asarray(made.uv) * 2 ** 16)]).astype(np.int64)
    _, first, number = np.unique(rows @ (1 << 40, 1 << 20, 1), return_index=True, return_inverse=True)
    starts, number = np.cumsum(sizes) - sizes, number.ravel()
    triangles = []
    for k in range(1, sizes.max() - 1):
        start = starts[sizes > k + 1]
        triangles.append(np.stack([number[start], number[start + k], number[start + k + 1]], axis=1))
    return np.asarray(made.points)[corners[first]], np.concatenate(triangles).astype(np.int32), np.asarray(made.uv)[first] * (1, -1) + (0, 1), corners[first]


def beside_as_well(points, deep, triangles, slope=0.8, rounds=16):
    """How far each point of a mesh goes in, if some go in by `deep`: those beside them as well, by less and less as the way to them gets longer. Hair that is held down by the
    edge of a hat stands out again a little below it, and not at once: that looked like the teeth of a comb."""
    from core.toon.figure import places_of
    place = places_of(points)
    one, other = np.concatenate([place[triangles[:, pair]] for pair in ([0, 1], [1, 2], [2, 0], [1, 0], [2, 1], [0, 2])]).T
    at, goes = np.zeros((place.max() + 1, 3)), np.zeros(place.max() + 1)
    at[place] = points
    np.maximum.at(goes, place, deep)
    less = slope * np.linalg.norm(at[one] - at[other], axis=1)
    for _ in range(rounds):
        was = goes.copy()
        np.maximum.at(goes, one, was[other] - less)
        if np.array_equal(was, goes):
            break
    return goes[place]


def with_the_skin(figure, at, of):
    """The expressions of what sits in the skin at the places `at` (k x 3), `of` telling for each point which of them: it goes there as one, and never sinks in."""
    skin = figure.own["skin"][0]
    far = np.linalg.norm(np.asarray(skin.points, float) - np.asarray(at)[:, None], axis=2)
    near = np.argsort(far, axis=1)[:, :4]
    share = 1 / (np.take_along_axis(far, near, axis=1) + 1e-4)
    share, keys = share / share.sum(axis=1, keepdims=True), {}
    for name, told in skin.keys.items():
        places, moves, _ = told
        step = np.zeros((len(skin.points), 3))
        step[places] = moves
        way = (step[near] * share[..., None]).sum(axis=1)
        if np.linalg.norm(way, axis=1).max() > 0.0002:
            there = np.flatnonzero(np.linalg.norm(way, axis=1)[of] > 1e-6)
            keys[name] = there, way[of][there], np.zeros((len(there), 3))
    return keys


def head_of(figure):
    if figure not in HEADS:
        HEADS[figure] = Head(figure)
    return HEADS[figure]


def name_of(piece):
    """What the mesh of a piece is called: a file has one piece more for each material."""
    name = piece.name.split("+")[0]
    return OLD_NAMES.get(name, name)


def make(part, person, figure, quick=True):
    """All that a person wears of these things. What they have on as at the start is what the file has, untouched; so is what no word tells of, till something else is put in
    its place."""
    from core.toon.person import Person

    if part == "hair":
        return under_a_hat(figure.own["hair"], person, figure)
    start = Person.start(person.get("base")).get("worn") or {}
    pieces, told_of_file = [], {called(word, told).piece for word, told in start.items() if called(word, told)}
    # Glasses have to be made anew for another hair; but those the cast of before has on the nose go over the ears, and suit any.
    same_hair = [id(piece.points) for piece in figure.pieces if piece.part == "hair"] == [id(piece.points) for piece in figure.own["hair"]]
    suits = lambda thing: same_hair or thing.word != "glasses" or person.get("old") and thing.name != "sunglasses_up"
    for word, told in (person.get("worn") or {}).items():
        thing = called(word, told)
        own = [piece for piece in figure.own["worn"] if thing and name_of(piece) == thing.piece]
        if own and start.get(word) == told and suits(thing):
            pieces += own
        elif thing:
            pieces += head_of(figure).pieces(thing, told, quick)
    gone, taken = told_of_file | {name_of(piece) for piece in pieces}, {THINGS[name].takes for name in worn_by(person)}
    return pieces + [piece for piece in figure.own["worn"] if name_of(piece) not in gone and OLD_TAKES.get(name_of(piece)) not in taken]


def tinted(part, person, made, pieces):
    """A colour that is just being chosen, for what has only one: what the light of it is multiplied by."""
    from core.toon.figure import factor

    now, before, found = person.get("worn") or {}, made.get("worn") or {}, {}
    for word, told in now.items():
        thing, was = called(word, told), before.get(word)
        if not (thing and was) or thing != called(word, was):
            continue
        other = {one for one in {*told, *was} if told.get(one) != was.get(one)}
        if other == {"colour"} and not {"band", "button", "lens"} & set(told):
            found.update({piece.name: factor(told["colour"], was["colour"]) for piece in pieces if name_of(piece) == thing.piece and not piece.seen_through})
    return found


def hat_on(person, figure):
    """The hat or the cap a person wears as it sits, a `Piece` without its colours; None if they wear none."""
    for name, told in worn_by(person).items():
        if THINGS[name].word in ("hat", "cap"):
            return head_of(figure).form(THINGS[name], told)[1][0][0]
    return None


def under_a_hat(pieces, person, figure):
    """Hair as it is under what a person wears on the head: what would come through it goes in under it, and a cloth that was tied round it is taken off. Without a hat it
    stays as it is."""
    hat = hat_on(person, figure)
    return [head_of(figure).under(piece, hat) for piece in pieces if OLD_TAKES.get(name_of(piece)) != "crown"] if hat else list(pieces)
