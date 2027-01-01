"""
    License information: data/licenses/makehuman_license.txt

    What a garment is made of, as the eye sees it: the stitches of a jersey, the slanting ribs of a twill, the felt of a wool, the slubs of a linen. A cloth of one colour without
    any of it looks like smooth plastic, whatever folds it has. Numpy alone.

        toon_weave.laid_on(sheet, cloth, toon_weave.fabric_of(kind, how))

    `toon_clothes.in_the_light` calls it once for every garment, after its painter, so a new kind has a cloth without a line of its own: `BY_KIND` says which, `jersey` for who is not in there, and
    an outfit may name another, `cut=dict(fabric="wool")`. `FABRICS` has them all.

    One point of the map is about a millimetre, so no thread can be drawn as fine as it is: the weave is that of a doll's clothes, some millimetres from rib to rib, low in the relief and lower still
    in the colour. From two steps away the ribs melt into each other, and what is left is the soft unevenness of a dyed cloth (`cloudy`), without which it looks sprayed on.

    A fabric is a function of a part of the map (`u` across and `v` up it, metres, `px` one point) and gives its form, about -1..1. With it go: `yarn` and `seen`, what its threads draw in the colour that is seen from farther off than its ribs, and how clearly; `lean`, how much its flanks lean at the most (as a share: 0.2 is
    eleven degrees; so a coarse one stands higher than a fine one that is seen as well), `dark`, by how much its hollows are darker, and `cloudy`.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_tailor import blurred, larger, mixed, mottled, spread  # noqa: E402

# No rib is drawn narrower than so many points of the map: finer ones beat with its points in broad false waves.
FINEST = 3.6


def period(part, wide):
    """How far it is from rib to rib, in metres: as told, or as fine as the map can show."""
    return max(wide, FINEST * part.px)


def seed_of(part): return sum(map(ord, part.name))


def rough(part, tall, wide, more=0):
    """Chance that is `tall` and `wide` metres from one patch to the next, about -1..1."""
    return mottled(part.u.shape, seed_of(part) + more, (max(tall / part.px, 1.2), max(wide / part.px, 1.2)))


def stitches(part, wide, tall):
    """Knitted cloth: columns of stitches side by side, each a row of small V."""
    wide, tall = period(part, wide), period(part, tall)
    across = part.u / wide
    aside = np.abs((across % 1.0) - 0.5) * 2
    legs = np.cos(2 * np.pi * (part.v / tall - 0.55 * aside))
    # The two legs of a V stand up from the gap between one column and the next.
    return 0.9 * (1 - 2 * aside ** 3) * (0.80 + 0.20 * legs) + 0.1 * legs


def jersey(part): return 0.75 * stitches(part, 0.0040, 0.0040) + 0.25 * rough(part, 0.003, 0.003)
def knit(part): return stitches(part, 0.0105, 0.0085)


def slanted(part, tall, wide, lean, more=0):
    """Chance in threads that slant: `tall` metres long, `wide` across, and `lean` metres aside for each up."""
    form, count = rough(part, tall, wide, more), part.u.shape[1]
    # (Row by row pushed aside, by shares of a point: by whole ones a thread would go up in steps.)
    aside = (np.arange(len(form)) * lean) % count
    whole = np.floor(aside).astype(int)
    share, column = (aside - whole)[:, None], np.arange(count)[None] + whole[:, None]
    return ((1 - share) * np.take_along_axis(form, column % count, 1) + share * np.take_along_axis(form, (column + 1) % count, 1)).astype(np.float32)


def twill(part, line=0.0044, lean=0.8):
    """Ribs that slant, none quite as long or as thick as the next. (All alike and in step, as they were, they beat with the points of a picture wherever the cloth is stretched over a hip: swirls as of a finger.)"""
    line = max(line, 4.2 * part.px)
    in_step = np.sin(2 * np.pi * (part.u + lean * part.v) / line + 1.2 * slanted(part, 0.012, 0.010, lean, 3))
    # (And in step enough to be ribs: threads by chance alone, long and all one way, were a fur.)
    return 0.72 * in_step + 0.30 * slanted(part, 0.006, 0.5 * line, lean, 5)


def poplin(part):
    """Fine plain weave: threads both ways, none quite as thick as the next."""
    return 0.55 * rough(part, 0.013, 0.0014) + 0.55 * rough(part, 0.0014, 0.013, 7)


def crepe(part): return 0.7 * rough(part, 0.0022, 0.0022, 9) + 0.4 * rough(part, 0.010, 0.0030, 4)


def linen(part): return 0.60 * rough(part, 0.022, 0.0018) + 0.60 * rough(part, 0.0018, 0.019, 7)


def wool(part, wide=0.030):
    """A suiting: ribs that slant one way and then the other, herringbone, under a soft felt."""
    wide = max(wide, 12 * part.px)
    zigzag = np.abs((part.u / wide) % 1.0 - 0.5) * wide
    return 0.65 * np.sin(2 * np.pi * (part.v + 1.0 * zigzag) / period(part, 0.0056)) + 0.35 * rough(part, 0.003, 0.003)


def suiting(part):
    """A worsted, pressed smooth: fine ribs that slant steeply, clear and all alike. (Broad herringbone under a felt was the cloth of a winter coat, and a suit of it looked like foam.)"""
    line = 4.6 * part.px
    return 0.9 * np.sin(2 * np.pi * (part.u + 0.5 * part.v) / line) + 0.1 * rough(part, 0.003, 0.003)


def sport(part):
    """Knit that stretches with who wears it: fine even ribs upright, nearly smooth."""
    return 0.85 * np.sin(2 * np.pi * part.u / (4.2 * part.px)) + 0.15 * rough(part, 0.003, 0.003, 2)


def fleece(part): return 0.6 * rough(part, 0.0040, 0.0040) + 0.4 * rough(part, 0.009, 0.009, 3)


def leather(part, wide=0.0038):
    """Grain: small cushions, none like the next, with creases between them."""
    wide = max(wide, 3.0 * part.px)
    x, y = part.u / wide, part.v / wide
    column, row = np.floor(x).astype(int), np.floor(y).astype(int)
    least, second = np.full(x.shape, np.inf), np.full(x.shape, np.inf)
    chance = np.random.default_rng(5).random((64, 64, 2))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            middle = chance[(row + j) % 64, (column + i) % 64]
            far = np.hypot(column + i + 0.15 + 0.7 * middle[..., 0] - x, row + j + 0.15 + 0.7 * middle[..., 1] - y)
            least, second = np.minimum(least, far), np.minimum(second, np.maximum(least, far))
    return 1.6 * np.clip((second - least) / 0.45, 0, 1) ** 0.6 - 0.8 + 0.2 * rough(part, 0.020, 0.014, 5)


def nylon(part): return 0.7 * rough(part, 0.016, 0.026) + 0.3 * rough(part, 0.007, 0.010, 3)


def quilt(part, wide=0.052):
    """Padded and sewn in diamonds."""
    a, b = (part.u + part.v) / wide, (part.u - part.v) / wide
    cushion = np.abs(np.sin(np.pi * a) * np.sin(np.pi * b)) ** 0.5
    return 2 * cushion - 1


def slub(part):
    """Cotton knit of a yarn that is now a hair thicker and now thinner: short soft streaks that lie across."""
    return 0.70 * rough(part, 0.0026, 0.026, 31) + 0.45 * rough(part, 0.0030, 0.009, 32)


def brushed(part):
    """Chino, brushed and worn: short fine threads that slant, in a soft grain. (Long ones showed how the cloth is stretched over a hip, in waves.)"""
    return 0.30 * slanted(part, 0.0045, 0.0024, 0.8, 33) + 0.60 * rough(part, 0.0050, 0.0046, 34)


def pebbled(part): return 0.80 * rough(part, 0.0030, 0.0030, 35) + 0.35 * rough(part, 0.0085, 0.0075, 36)


def made(form, lean, dark, cloudy, yarn=None, seen=0.0): return SimpleNamespace(form=form, lean=lean, dark=dark, cloudy=cloudy, yarn=yarn, seen=seen)


FABRICS = {
    "jersey": made(jersey, 0.20, 0.040, 0.008, slub, 0.024), "knit": made(knit, 0.46, 0.110, 0.020), "twill": made(twill, 0.13, 0.025, 0.010, brushed, 0.014), "poplin": made(poplin, 0.16, 0.030, 0.014),
    "linen": made(linen, 0.22, 0.048, 0.014), "wool": made(wool, 0.24, 0.065, 0.030), "suiting": made(suiting, 0.09, 0.030, 0.010), "sport": made(sport, 0.075, 0.020, 0.006), "fleece": made(fleece, 0.24, 0.040, 0.014), "leather": made(leather, 0.095, 0.045, 0.030),
    "nylon": made(nylon, 0.20, 0.020, 0.012), "quilt": made(quilt, 0.42, 0.100, 0.015),
    # The jersey of a T-shirt: so fine that from two steps away one sees none of its stitches. With those of the common one, darker in their hollows, a white tee was streaked with grey from the chest to the hem, and with
    # clouds it looked unwashed; with nothing at all it was putty. What one sees is the uneven yarn.
    "fine_jersey": made(jersey, 0.050, 0.004, 0.004, slub, 0.015),
    # A heavy matt cotton: clear ribs, rubbed uneven, and no paler where it faces who looks, which made wax of a twill.
    "drill": made(lambda part: 0.75 * twill(part) + 0.45 * rough(part, 0.0022, 0.0022, 5), 0.30, 0.080, 0.018),
    # Denim has its colours from its painter (`toon_legs.washed`); here it gets the relief alone. Satin is smooth.
    # Crepe has a fine grain and falls heavily: with the little it shines (`satin`) it is what an evening dress is made of; quite smooth it was latex.
    "crepe": made(crepe, 0.13, 0.034, 0.006, pebbled, 0.026),
    "denim": made(twill, 0.20, 0.030, 0.0), "satin": None, "smooth": None,
}

# ---- what a cloth is dyed like: seen from across a room, where no weave is

# What a paler thread goes towards.
# (Grey, not blue: a red cloth went pink with that.)
PALE = np.float32((0.80, 0.79, 0.80))


def herringbone(part, wide=0.0155, tall=0.0078):
    """Broad stripes of ribs that slant one way and then the other, tone on tone, each stripe as a whole hardly paler or darker than the next: more, and from two steps away it was a suit with pinstripes that waver."""
    wide, tall = max(wide, 8 * part.px), max(tall, 4.5 * part.px)
    row = part.u / wide
    zigzag = np.abs(row % 2.0 - 1.0) * wide
    return 0.80 * np.sin(2 * np.pi * (part.v + 0.9 * zigzag) / tall) + 0.10 * np.sin(np.pi * row)


def worsted(part):
    """The cloth of a suit: that herringbone, seen through the soft flecks of a wool. (Clear and by itself it was printed on a skin of plastic.)"""
    return 0.55 * herringbone(part) + 0.55 * felted(part)


def mouline(part):
    """A yarn twisted of two tones: short soft streaks along the leg, and none across."""
    return 0.62 * rough(part, 0.034, 0.0030, 21) + 0.38 * rough(part, 0.011, 0.0022, 22)


def felted(part):
    """A wool of many tones, felted: small soft flecks, and none of them a line."""
    return 0.70 * rough(part, 0.0050, 0.0042, 23) + 0.45 * rough(part, 0.022, 0.018, 24)


def dye(pale, drawn, much, form, shine=0.0, gleam=0.0, bloom=0.0): return SimpleNamespace(pale=pale, drawn=drawn, much=much, form=form, shine=shine, gleam=gleam, bloom=bloom)


# `pale`: how much of a paler thread the whole cloth has, that near black is dark cloth and no hole in the picture; `drawn` and `much`: what the two tones of the yarn draw, and how clearly; `form`: how much paler it is
# where a body turns it up to the light or to the one who looks, and `shine` the narrow light down the middle of a limb, on what is stretched over it. `gleam`: how much stronger its own colour is there, which a clear red or blue needs in place of the grey. `bloom`: how much paler it is where it turns away from who looks: the nap of a
# matt wool, whose edges catch the light and whose middle does not. (Paler and stronger in the middle, with dark sides, a suit shone as plastic does, without any shine.) All of the others are shares of `PALE`: what they do to near black is
# much, to white next to nothing, and a pale cloth needs none of it.
DYED = {
    "suiting": dye(0.022, worsted, 0.017, 0.006, bloom=0.045), "twill": dye(0.030, mouline, 0.016, 0.066), "wool": dye(0.030, felted, 0.026, 0.060), "sport": dye(0.016, None, 0.0, 0.060, 0.100),
    "jersey": dye(0.0, None, 0.0, 0.016, 0.0, 0.07), "fine_jersey": dye(0.0, None, 0.0, 0.016, 0.0, 0.07), "crepe": dye(0.0, None, 0.0, 0.020, 0.030, 0.16),
    "drill": dye(0.040, felted, 0.024, 0.026),
}


def dye_of(sheet, cloth, name):
    """How much of a paler thread shows at every place of the map, and how much stronger its own colour is there (size x size x 2, shares), None for a cloth that is dyed evenly. No colour changes it: the paint of a garment is a sum of its colours
    (`toon_clothes.taken_apart`)."""
    dyed_, own = DYED.get(name), UNDER_A_JACKET if "lapel" in cloth.pieces else {}
    if dyed_ is None:
        return None
    seen = [piece for piece in cloth.pieces if piece not in cloth.hidden and piece not in cloth.upon and piece not in own and not any(word in piece for word in OWN_FORM)]
    normals = cloth.normals(*seen)
    ways, _ = spread(sheet, normals)
    # (As round as the body under it, not as its folds: these have a shade of their own.)
    ahead, up = (blurred(larger(ways[..., axis]), 9) for axis in (1, 2))
    out = np.zeros(sheet.colour.shape[:2] + (2,), np.float32)
    for piece in seen:
        part = sheet.part(piece)
        front, high = np.abs(ahead[part.box]), up[part.box]
        share = dyed_.pale + dyed_.form * (0.75 * np.clip(front, 0, 1) ** 3 + 0.6 * np.clip(high, 0, 1)) + dyed_.shine * np.clip(front, 0, 1) ** 14 + dyed_.bloom * (1 - np.clip(front, 0, 1)) ** 2
        if dyed_.drawn:
            share = share + dyed_.much * np.clip(dyed_.drawn(part), -1.6, 1.6)
        out[part.box] = np.stack([np.clip(share, 0, 0.35), dyed_.gleam * np.clip(front, 0, 1) ** 6], axis=-1)
    return out


def dyed(sheet, share):
    """The colours a painter left, with the paler thread in them (`dye_of`)."""
    if share is not None:
        sheet.colour = (mixed(sheet.colour, PALE, share[..., 0]) + share[..., 1:] * sheet.colour).astype(np.float32)


# What each kind of garment is made of, if the outfit does not say.
BY_KIND = {
    "shirt": "poplin", "camp_shirt": "poplin", "blouse": "poplin", "dress": "linen", "sundress": "linen", "skirt": "twill", "apron": "linen",
    "suit": "suiting", "blazer": "suiting", "suit_trousers": "suiting", "coat": "wool", "overcoat": "wool", "trench": "twill", "whites": "twill", "scrubs": "poplin",
    "trousers": "twill", "slacks": "twill", "shorts": "twill", "bermudas": "twill", "trunks": "nylon", "jeans": "denim", "denim_shorts": "denim", "denim_skirt": "denim", "denim_jacket": "denim",
    "jumper": "knit", "hoodie": "fleece", "track_top": "nylon", "raincoat": "smooth", "puffer": "nylon", "bomber": "twill", "leather": "leather",
}
# Bands of ribs, cords and what is drawn on them have a form of their own already.
OWN_FORM = ("band", "cuff", "rib", "cord", "strings")


# Of what is worn under a jacket, a piece of the same garment: the shirt is no wool, and a tie is silk.
UNDER_A_JACKET = {"bib": "poplin", "collar": "poplin", "tie": "smooth"}


def fabric_of(kind, how):
    """The name of the cloth of a garment, from its kind and its measures (`how`), in which an outfit may have named one."""
    # Trousers cut as close as leggings are no twill: nobody could put them on.
    if kind == "trousers" and (how.get("wider") or 0) <= -0.5 and not how.get("fabric"):
        return "sport"
    if how.get("satin") and not how.get("fabric"):
        return "satin"
    name = how.get("fabric") or ("denim" if how.get("wash") else BY_KIND.get(kind, "jersey"))
    if name not in FABRICS:
        raise KeyError(f"no fabric is called {name}: there are {', '.join(FABRICS)}")
    return name


def laid_on(sheet, cloth, name):
    """The cloth `name` on every piece of a painted map that is seen: its form in the relief, its hollows and its clouds in the colour."""
    own = UNDER_A_JACKET if "lapel" in cloth.pieces else {}
    for piece in cloth.pieces:
        fabric = FABRICS[own.get(piece, name)]
        if fabric is None or piece in cloth.hidden or piece in cloth.upon or any(word in piece for word in OWN_FORM):
            continue
        part = sheet.part(piece)
        form = np.asarray(fabric.form(part), np.float32)
        # As high as makes its flanks lean as told, whatever the size of the map: 2 % of them may lean more.
        steep = np.percentile(np.hypot(*np.gradient(form)), 98) / part.px
        sheet.bump[part.box] += form * (fabric.lean / max(steep, 1e-6))
        shade = 1 + fabric.dark * np.clip(form, -1, 0.4)
        if fabric.cloudy:
            shade = shade + fabric.cloudy * (rough(part, 0.045, 0.035, 11) + 0.6 * rough(part, 0.012, 0.010, 13))
        if fabric.yarn:
            shade = shade + fabric.seen * np.clip(fabric.yarn(part), -2, 2)
        sheet.colour[part.box] *= np.clip(shade, 0.7, 1.08)[..., None].astype(np.float32)
