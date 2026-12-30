"""
    License information: data/licenses/makehuman_license.txt

    Who makes the quick pieces of the screen: another hair, a shirt, a skin with a tattoo. A file in `core/toon/parts` makes one or more of the parts of a figure
    (`ORDER`) from what the document says, with the same generator as the file for the game. It has

        READS = {"hair": ("hair", "worn", "sex"), "brows": ("brows",)}          # which parts it makes, and the places of the document each of them hangs on

        def make(part, person, figure, quick=True):                             # its pieces: at rest, on the figure as its file has it, with no slider in it
            from toon_hair_rio import ...                                       # (what is slow to import is imported here: the window reads this file as well)
            return [Piece(...), ...]

    and, if it can:

        def tinted(part, person, made, pieces):                                 # what somebody is just choosing, shown before anything is made: for each piece, by its
            return {piece.name: factor(person.get("hair.colour"), made.get("hair.colour")) for piece in pieces}    # name, what its light is multiplied by, or another image
                                                                                # (h x w x 3 or 4, uint8) in the place of its own. `made`: whom the pieces were made for

        def came_with(who):                                                     # of the old cast nobody wrote down what they have on: what this file knows of it, in
            return {"worn": {"glasses": {...}}} if who == "lucia" else {}       # the words of the document. `who` is "lucia" for `cast-lucia`

    `make` changes nothing it is given and keeps nothing about the person; it may keep what it cut, under a key of all that it was cut from. It is called again when
    something else is said at one of its places, and never while that is as it was with the base: then the pieces of the GLB are shown (`Workshop.quickly`).

    The parts are made in the order of `ORDER`, and each is on the figure before the next one is made. So who comes later may look at what came before, as
    glasses that are pushed up lie on the hair (`figure.piece("hair")`), if its places are those of the other one as well: {"worn": ("worn", "hair")}.

    In the program all of it runs in a process beside the window (`core/toon/helper.py`), where `make` may take its time and print what it likes. While nobody asks
    anything there, that process goes through

        def ahead(person, figure):                                              # may be left out: what somebody will probably want next is cut now, so that it is there then
            for kind in ("tee", "shirt"):
                yield cut(figure, kind)                                         # a step of a second at the most, kept where `make` finds it; what is there already takes no time
"""
import importlib
import pkgutil
import traceback
from collections import OrderedDict

import core.toon.parts as parts

# Long hair lies on the garment that is worn, and a hat on the hair; the maps of a skin take the longest, and nobody waits for them.
ORDER = ("top", "bottom", "shoes", "hair", "worn", "skin", "eyes", "brows", "lashes", "mouth", "beard")
# What was made before is kept for the way back, up to so many bytes.
KEPT = 160_000_000


def files():
    """The files there are in `core/toon/parts`. One that cannot be read is told of where the program was started, and the others go on."""
    found = []
    for entry in pkgutil.iter_modules(parts.__path__):
        try:
            found.append(importlib.import_module(f"core.toon.parts.{entry.name}"))
        except Exception:  # noqa: BLE001 - somebody else's file: whatever is wrong with it, the others go on
            traceback.print_exc()
    return found


def makers():
    """{part: the file that makes it}, in the order they are made in."""
    found = {part: file for file in files() for part in getattr(file, "READS", {})}
    return {part: found[part] for part in ORDER if part in found}


def came_with(who):
    """What somebody of the old cast has on, as far as one of the files knows it: {word of the document: what it says}."""
    found = {}
    for file in files():
        try:
            found.update(file.came_with(who) if hasattr(file, "came_with") else {})
        except Exception:  # noqa: BLE001 - as above
            traceback.print_exc()
    return found


def meet(one, other):
    """Whether two places of a document have anything to do with each other: "hair" and "hair.colour" do."""
    return one == other or one.startswith(f"{other}.") or other.startswith(f"{one}.")


def weight(pieces):
    """How many bytes they hold; what several of them have in common counts once."""
    arrays = {id(one): one.nbytes for piece in pieces for one in (piece.points, piece.triangles, piece.uv, piece.image, piece.relief, piece.normals, piece.weights) if one is not None}
    return sum(arrays.values())


class Workshop:
    """For one figure: what is shown of whom, and what has to be made. `start` is the person as the GLB has them."""

    def __init__(self, figure, start, found=None):
        self.figure, self.start = figure, start.copy()
        found = makers() if found is None else found
        self.makers = {part: found[part] for part in ORDER if part in found}
        self.made = {}                     # part: the person its pieces were made for; not there: they are those of the GLB
        self.tried = set()                 # the parts that show a colour or an image somebody is only trying
        self.kept = OrderedDict()          # (part, what was said): pieces

    def reads(self, part):
        return self.makers[part].READS[part]

    def key(self, part, person):
        return part, person.says(self.reads(part))

    def shown(self, part):
        """For whom the pieces are that are shown."""
        return self.made.get(part, self.start)

    def wanted(self, person, paths=None):
        """The parts that are not as this person has them; with `paths`, the places that changed, only those that hang on one of them."""
        touched = lambda read: paths is None or any(meet(path, read) for path in paths)
        return [part for part in self.makers if any(touched(read) for read in self.reads(part)) and (part in self.tried or self.key(part, person) != self.key(part, self.shown(part)))]

    def needed(self, parts):
        """These parts, and those before them that one of them may look at, in the order they are made in. Who looks at the pieces of another part has to be made anew with it,
        so something it hangs on is something the other one hangs on as well."""
        order, found = list(self.makers), set(parts)
        for number, part in reversed(list(enumerate(order))):
            if part in found:
                found |= {other for other in order[:number] if any(meet(one, two) for one in self.reads(part) for two in self.reads(other))}
        return [part for part in order if part in found]

    def ready(self, part, person):
        """Shows that part if nothing has to be made for it: it is shown already, the file has it, or it was made before. Gives back whether that was so."""
        key = self.key(part, person)
        if key == self.key(part, self.shown(part)):
            return True
        if key == self.key(part, self.start):
            self.figure.back(part)
            self.made.pop(part, None)
            return True
        if key in self.kept:
            self.put(part, person, self.kept[key])
            return True
        return False

    def quickly(self, part, person):
        """What can be shown at once: what is `ready` (then it is done: True), else what `tinted` says: a colour or an image."""
        pieces = [piece for piece in self.figure.pieces if piece.part == part]
        if part in self.tried:
            for piece in pieces:
                self.figure.tints.pop(piece.name, None)
            self.tried.discard(part)
        if self.ready(part, person):
            return True
        tinted = getattr(self.makers[part], "tinted", None)
        shown = tinted and tinted(part, person, self.shown(part), pieces)
        if shown:
            self.figure.tints.update(shown)
            self.tried.add(part)
        return False

    def make(self, part, person):
        """The pieces, however long that takes."""
        return self.makers[part].make(part, person, self.figure, True)

    def put(self, part, person, pieces):
        """Shows them, and keeps them for the way back."""
        self.figure.put(part, pieces)
        self.tried.discard(part)
        self.made[part] = person.copy()
        self.keep(self.key(part, person), pieces)

    def keep(self, key, pieces):
        self.kept[key] = pieces
        self.kept.move_to_end(key)
        while len(self.kept) > 1 and weight([piece for found in self.kept.values() for piece in found]) > KEPT:
            self.kept.popitem(last=False)
