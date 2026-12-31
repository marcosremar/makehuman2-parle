"""
    License information: data/licenses/makehuman_license.txt

    What is worn for the weather, for sport and for work, for the clothes step (`toon_clothes`), on the trunk of `toon_tops` and the library `toon_tailor`: knitted jumpers, hooded ones, track tops, raincoats,
    the jacket of a cook, the tunic of a nurse, the long top of pyjamas; and what is tied over them, an apron. Numpy alone.

    All of them are one cut (`layered`): the trunk and the neckline of a T-shirt, or a stand-up collar, with long sleeves or short ones, off the body by what is worn under it (`over`). What makes each
    of them what it is, is told by its measures: a hem and cuffs knitted in ribs that draw the cloth in (`ribbed`), a zip or a row of buttons down the front (`closes`), a hood that lies on the
    shoulders (`hood`), a pocket for both hands (`pouch`) or one on the breast (`breast`), stripes down the sleeves (`side` among its colours).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_legs  # noqa: E402
import toon_tops  # noqa: E402
import toon_weave  # noqa: E402
from toon_prints import sewn_on  # noqa: E402
from toon_skirts import at_rest  # noqa: E402
from toon_tailor import (  # noqa: E402
    ANGLES, EDGE_PX, UP, Rounds, axes_of, bands, cover, eased, filled, flattened, laid_on, met_from_the_front, mixed, near, normals_of, off_skin, rolled, rounds, seam_on, softened, spanned, standing, stitched, strongest, turned_in, unit)
from toon_tops import (  # noqa: E402
    ALL_OVER, BAND_LIT, ELBOW_FOLDS, LONG_CREASES, SLEEVE_CREASES, SLEEVE_FOLDS, TOPS, TRUNK_LIT, banded, button_at, cut_top, drawn_near, ends_of, evened_caps, fallen, into_the_armholes, lay_top, level_for, long_sleeves, measured, of_this_body, off_arm, over_all_skin, paint_print,
    pressed, pulls, said, seam_at_the_cloth, set_sleeves, settled, sunk, taken_in)

# The measures, as in `toon_tops.TOPS`, and those only these have. In metres: `over`, how far the cloth goes off the body for what is under it; `ribbed`, how deep the ribs at the hem and at the cuffs are, and
# `drawn_in`, how far they draw the cloth in and how far it stands out over them; `closes`: "zip", "snaps" (a flap with press studs), "double" (two rows of buttons, crossed over), None; `hood`, how far it
# falls down the back; `pouch`, half as wide as it is at the bottom and at the top, and how high; `breast`, the pocket on the heart side as (half as wide, deep). `rib` is how far the ribs are apart.
SLEEVE = dict(arm_out=0.006, arm_lean=6.0, close=0.0070, long=0.95, cuff=0.045, fuller=0.0055, slim=0.0170)
COLLAR = ((0.04, 0.0046), (0.30, 0.0066), (0.66, 0.0076), (0.92, 0.0074), (1.0, 0.0058), (0.97, 0.0036), (0.74, 0.0014), (0.55, -0.0018))
OF = {
    "jumper": dict(fabric="ribs", over=0.0030, thick=0.0046, folded=0.018, ribbed=0.044, drawn_in=(0.0060, 0.0075), rib=0.0088, soft=0.8),
    "hoodie": dict(over=0.0040, thick=0.0048, folded=0.018, ribbed=0.048, drawn_in=(0.0060, 0.0100), rib=0.0082, hood=0.125, pouch=(0.112, 0.076, 0.130), soft=0.8),
    "long_tee": dict(over=0.0012, thick=0.0034, folded=0.018, cuff=0.026, fuller=0.002, soft=1.0),
    "track_top": dict(over=0.0035, thick=0.0040, folded=0.016, ribbed=0.034, drawn_in=(0.0050, 0.0045), rib=0.0070, closes="zip", neck="high", seen=0.036, band=0.036, band_up=-0.004, band_profile=COLLAR, inside=0.25, soft=0.7),
    "raincoat": dict(over=0.0060, thick=0.0040, folded=0.024, cuff=0.034, fuller=0.0, long=1.0, flaps=(0.058, 0.036, 0.105), hood_full=0.72, crisp=1.0, gleam=0.34, closes="snaps", neck="high", seen=0.036, band=0.024, band_up=-0.004, band_profile=COLLAR, inside=0.25, hood=0.150, soft=0.8, further=0.095,
                     slim=0.0135, close=0.0085),
    "whites": dict(over=0.0035, thick=0.0040, folded=0.022, cuff=0.050, fuller=0.0, closes="double", neck="high", seen=0.036, band=0.030, band_up=-0.004, band_profile=COLLAR, inside=0.25, soft=0.6, further=0.012),
    "scrubs": dict(over=0.0015, thick=0.0036, folded=0.022, long=None, breast=(0.040, 0.085), soft=0.8, round=(0.0130, 0.0800, 1.0, 0.0150), vee=True, further=0.010),
}
LAYERS = {kind: {sex: {**{word: value for word, value in TOPS["tee"][sex].items() if kind == "scrubs" or word != "sleeve_long"}, **({} if kind == "scrubs" else SLEEVE), **own} for sex in ("female", "male")}
          for kind, own in OF.items()}
# A jumper has ribs from the neck to the hem, plain furrows without a row across them: those of the common knit were a blurred grid on a belly, where the cloth is drawn over it.
toon_weave.FABRICS["ribs"] = toon_weave.made(lambda part: 1 - 2 * (0.5 - 0.5 * np.cos(2 * np.pi * part.u / toon_weave.period(part, 0.0105))) ** 1.6 + 0.06 * toon_weave.rough(part, 0.004, 0.004), 0.40, 0.100, 0.010)
# What is told of a T-shirt for somebody's own figure (`toon_words.cut_of`) holds for these as well, but not this.
NOT_OF_A_TEE = ("puff", "sleeve_long", "folded", "thick")


def worn_as(kind, cut):
    """The cut of a T-shirt for somebody's figure as the cut of one of these: the same hang, a hem as much lower as it is longer."""
    out = {word: value for word, value in cut.items() if kind == "scrubs" and word == "sleeve_long" or word not in NOT_OF_A_TEE}
    own = OF[kind]
    if own.get("neck") == "high":
        out.pop("round", None)
    elif "round" in out:
        aside, deep, full, wide = out["round"]
        # A band of ribs is broader than that of a T-shirt; the neckline of a tunic goes down in a point.
        out["round"] = own["round"] if own.get("vee") else (aside + 0.0010, deep - 0.002, full, 0.0165 if own.get("ribbed") else wide)
    out["lower"] = out.get("lower", 0.0) + own.get("further", 0.0) + (0.012 if own.get("ribbed") else 0.0)
    return out


# ---- the cut

def off_the_body(cloth, m, much):
    """The trunk and the sleeves farther out by what is worn under them, less and less towards the neck."""
    names = ("front", "back", "left", "right")
    place = np.unique(cloth.triangles(*names))
    far = np.linalg.norm(cloth.at[place][:, None] - cloth.at[m.neck][None], axis=2).min(axis=1)
    cloth.at[place] += (much * eased((far - 0.004) / 0.05))[:, None] * cloth.normals(*names)[place]


def drawn_by_ribs(cloth, m, deep, in_, out):
    """The hem and the cuffs drawn in by their ribs, `deep` metres of them, and the cloth over them fuller."""
    much = lambda up: 0.5 * out * np.exp(-0.5 * ((up - deep - 0.022) / 0.018) ** 2) - in_ * eased((deep + 0.004 - up) / 0.012)
    for grid in (m.front, m.back):
        place = np.unique(grid[grid >= 0])
        up = cloth.at[place][:, 2] - m.hem
        place, up = place[up < 3 * deep], up[up < 3 * deep]
        way = (cloth.at[place] - m.body.origin) * (1, 1, 0)
        cloth.at[place] += much(up)[:, None] * unit(way)


def in_even_columns(cloth, rows=5):
    """The places of the ribs slid along each row until they lie one over the other: at the fork those of the lowest rows had run together to within a millimetre, one even past the next, and the ribs that are
    drawn between them went into a bundle at the middle of the back."""
    for name in ("front", "back"):
        grid = cloth.pieces[name].grid
        gone = [np.append(0.0, np.cumsum(np.linalg.norm(np.diff(cloth.at[grid[row]], axis=0), axis=1))) for row in range(rows + 1)]
        for row in range(rows):
            line = cloth.at[grid[row]].copy()
            cloth.at[grid[row][1:-1]] = np.stack([np.interp(gone[rows] / gone[rows][-1] * gone[row][-1], gone[row], line[:, axis]) for axis in range(3)], axis=1)[1:-1]


# How much farther than elsewhere ribs lie off the trousers behind, metres: as a leg goes back, the seat comes out.
BEHIND_IN_A_STRIDE = 0.0070


def gathered(cloth, m, how, legs, look, own=None, theirs=None):
    """The ribs of the hem close round the hips, over what is worn on them, and the cloth over them falls down on them as a soft roll. Comes after the hem lies as it stays (`toon_clothes.hung_on`)."""
    deep, high = how["ribbed"], 0.110
    # (Behind with a little more air. What the seat goes out as the legs come together is given below, on who stands.)
    air = how["thick"] + 0.0015 + 0.0015 * np.maximum(-np.cos(ANGLES), 0) ** 0.7
    # (And over the fly: its end came through them.)
    air = air + 0.0060 * np.exp(-0.5 * (np.angle(np.exp(1j * ANGLES)) / 0.16) ** 2)
    some, up, _ = drawn_near(cloth, m, legs, look, air, lambda up, _: 1 - eased((up - deep) / high), deep + high)
    # The ribs are one band, as wide at its lower edge as at its seam: row by row they followed what is under them, in over the fork and out over the pockets, and had a step at each side and a pinch behind.
    way = (cloth.at[some] - m.body.origin) * (1, 1, 0)
    wide, turn = np.linalg.norm(way, axis=1), m.body.angle(cloth.at[some])
    ribs = up < deep + 0.002
    band = np.array([wide[ribs & (np.abs((turn - angle + np.pi) % (2 * np.pi) - np.pi) < np.radians(9))].max(initial=0.0) for angle in ANGLES])
    band = softened(np.where(band > 0, band, np.nan)[None] if (band > 0).all() else filled(np.where(band > 0, band, np.nan)[None]), 12.0, even=False)[0]
    much = 1 - eased((up - deep - 0.002) / 0.030)
    # (By no more than this, or it would cut into the thighs at the sides; and never out, for ribs draw: a tee, that rests on the hips as well, lay closer than they did.)
    wide = wide + much * np.clip(np.interp(turn, ANGLES, band, period=2 * np.pi) - wide, -0.009, -0.0025)
    roll = how["drawn_in"][1] * np.exp(-0.5 * ((up - deep - 0.020) / 0.014) ** 2)
    wide = wide + roll
    if getattr(look, "whole", False):
        # What is full over ribs that grip stands out over them all round, and goes in to the waist from there: on who is narrow over the hips it went on up from the band without a step, and nobody saw that that draws.
        over = up - deep
        full = np.interp(turn, ANGLES, band, period=2 * np.pi) - 0.0025 + 0.48 * how["drawn_in"][1] * eased((over - 0.002) / 0.022) - 0.30 * np.maximum(over - 0.022, 0) - 0.030 * eased((over - 0.040) / 0.040)
        wide = np.where(over > 0.002, np.maximum(wide, full), wide)
    cloth.at[some, :2] = m.body.origin[:2] + (wide[:, None] * unit(way))[:, :2]
    if getattr(look, "whole", False):
        in_even_columns(cloth)
        if legs is not None and own is not None:
            # Behind on who stands: as the legs come together the seat goes out, and the trousers looked through the ribs at the middle of the back.
            stood, below = standing(cloth.at, own, look), standing(legs.at, theirs, look)
            low = stood[np.concatenate([m.front[0], m.back[0]])][:, 2].min()
            heights = np.arange(low - 0.010, low + deep + 0.040, 0.006)
            under = rounds(SimpleNamespace(points=below, triangles=legs.triangles()), m.body.origin, m.body.axes, heights)
            some = np.unique(np.concatenate([piece[:6].ravel() for piece in (m.front, m.back)]))
            some = some[some >= 0]
            way = (stood[some] - m.body.origin) * (1, 1, 0)
            need = Rounds(m.body.origin, m.body.axes, heights, softened(spanned(filled(under)), 9.0, 1.0)).far(m.body.height(stood[some]), m.body.angle(stood[some]))
            more = np.clip(need + how["thick"] - np.linalg.norm(way, axis=1), 0, 0.016)
            stood[some] += more[:, None] * unit(way)
            # Then by the places of the trousers themselves: the edge of a pocket falls between those lines, and stood out through the ribs in two spots. Behind they keep the room a stride takes.
            at = below[np.isfinite(below).all(axis=1) & (below[:, 2] > low + 0.001) & (below[:, 2] < heights[-1])]
            turn, tall = m.body.angle(at), m.body.height(at)
            # (The hem is not everywhere as low as at its lowest place.)
            edge = np.concatenate([m.front[0], m.back[0]])
            ring = np.argsort(m.body.angle(stood[edge]))
            fits = at[:, 2] > np.interp(turn, m.body.angle(stood[edge])[ring], stood[edge][ring, 2], period=2 * np.pi)
            at, turn, tall = at[fits], turn[fits], tall[fits]
            over = rounds(SimpleNamespace(points=stood, triangles=cloth.triangles("front", "back")), m.body.origin, m.body.axes, heights)
            far = Rounds(m.body.origin, m.body.axes, heights, filled(over)).far(tall, turn)
            room = 0.0030 + BEHIND_IN_A_STRIDE * np.maximum(-np.cos(turn), 0)
            short = np.clip(np.linalg.norm((at - m.body.origin) * (1, 1, 0), axis=1) + room - far, 0, 0.012)
            row, column = np.clip(np.rint((tall - heights[0]) / 0.006).astype(int), 0, len(heights) - 1), np.abs((turn[:, None] - ANGLES + np.pi) % (2 * np.pi) - np.pi).argmin(axis=1)
            lack = np.zeros(over.shape)
            np.maximum.at(lack, (row, column), short)
            lack = np.max([np.roll(np.pad(lack, ((2, 2), (0, 0)))[2 + up_:len(lack) + 2 + up_], aside, axis=1) for up_ in (-2, -1, 0, 1, 2) for aside in (-1, 0, 1)], axis=0)
            lack = Rounds(m.body.origin, m.body.axes, heights, np.maximum(lack.max(axis=0), 0)[None] * eased((heights[-1] - heights) / 0.024)[:, None]).far(m.body.height(stood[some]), m.body.angle(stood[some]))
            cloth.at[some] = at_rest(stood[some] + lack[:, None] * unit(way), own[some], look)


def snug(cloth, look, m, how):
    """The cuffs of ribs, close round the wrists: `drawn_in`, and still off the skin."""
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        ring = cloth.at[grid[:5]]
        middle = ring[:, :-1].mean(axis=1, keepdims=True)
        way = unit(ring - middle)
        share = np.array([1.0, 1.0, 1.0, -0.6, -0.5])[:, None, None]
        cloth.at[grid[:5]] = ring - share * how["drawn_in"][0] * 0.6 * way
        cloth.at[grid[:5]] = laid_clear(look.skin, cloth.at[grid[:5]], 0.0036)


def kind_of_coat(how):
    """Whether it is cut as a raincoat is, with cuffs that are done up."""
    return how.get("closes") == "snaps"


def laid_clear(skin, places, gap):
    return off_skin(skin, places.reshape(-1, 3), gap).reshape(places.shape)


def hooded(cloth, m, how, outside):
    """A hood that lies on the shoulders and falls down the back: a soft roll round the neck, open before the throat, that grows wider behind and ends in a point between the shoulder blades."""
    from toon_jackets import marched
    begins, count = np.radians(how.get("hood_from", 15.0)), 36
    turn = np.linspace(begins, 2 * np.pi - begins, count + 1)
    start = m.collar.at(turn) if "neck" in m.edges else m.collar.at(how.get("hood_up", how["band_up"]), turn, 0.0012)
    start = laid_on(outside, start, 0.0)
    behind = eased((np.minimum(turn, 2 * np.pi - turn) - np.radians(55)) / np.radians(125))[:, None]
    # Out from the neck, and behind more and more straight down the back.
    ends = eased(np.minimum(turn - begins, 2 * np.pi - begins - turn) / np.radians(26))[:, None]
    middle = start.mean(axis=0)
    way = unit((start - middle) * (1, 1, 0))
    way = unit((1 - 0.80 * behind) * way + 0.80 * behind * np.array([0.0, 0.35, -1.0]))
    wide = (0.014 + 0.016 * ends + how["hood"] * behind ** 1.3)[:, 0]
    path = np.concatenate([start[None], marched(outside, start, way, wide, 16)])
    share, rows = np.linspace(0, 1, 17), np.array([1.0, 0.995, 0.96, 0.88, 0.74, 0.58, 0.42, 0.27, 0.14, 0.05, 0.0])
    # (`hood_full`: one of thin rubber lies flatter than one of fleece, or it is a tyre.)
    full = how.get("hood_full", 1.0)
    # At its two ends before the throat it is sewn down: left open there one looked in under it, through a small dark hole beside the collar.
    shut = eased(np.minimum(turn - begins, 2 * np.pi - begins - turn) / np.radians(14))[:, None]
    high = (0.005 * shut + full * (0.010 * ends + 0.022 * behind))
    rise = 0.004 * shut + (0.4 + 0.6 * full) * (0.012 * ends + 0.016 * behind)
    grid = np.full((len(rows) + 3, count + 1), -1)
    grid = cloth.piece("hood", grid)
    three, shares_ = [], []
    places = []
    for row in rows:
        at = np.stack([np.stack([np.interp(row, share, path[:, column, axis]) for axis in range(3)]) for column in range(count + 1)])
        triangle, among, on_it = near(at, outside)
        normal = unit((among[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
        lift = high * np.sin(np.pi * np.clip(row, 0, 1) ** 0.62) ** 0.75
        places.append(on_it + (0.0004 - 0.0012 * (1 - shut) + lift) * normal + rise * (1 - row) ** 2.2 * UP)
        three.append(outside.triangles[triangle])
        shares_.append(among)
    # The edge of the opening, folded in, and down inside to the neck.
    out = unit((start - middle) * (1, 1, 0))
    crest = places[-1]
    for down, inward in ((0.0012, 0.0040), (0.0050, 0.0062), (0.0140, 0.0058)):
        places.append(crest - np.minimum(down, rise + 0.0025 * (1 - shut)) * UP - inward * out * np.maximum(ends, 0.35 * shut))
        three.append(three[-1])
        shares_.append(shares_[-1])
    # (The rows go from the hem up: from its free edge on the back to the neck.)
    cloth.at[grid] = np.stack(places)
    # Evened out, but for the edge that lies on the back.
    for _ in range(4):
        some = cloth.at[grid]
        some[1:-1, 1:-1] += 0.35 * ((some[:-2, 1:-1] + some[2:, 1:-1] + some[1:-1, :-2] + some[1:-1, 2:]) / 4 - some[1:-1, 1:-1])
        cloth.at[grid] = some
    cloth.at[grid] = (cloth.at[grid] + cloth.at[grid[:, ::-1]] * (-1, 1, 1)) / 2
    cloth.pair(grid, grid[:, ::-1])
    cloth.like.append((grid.ravel(), np.stack(three).reshape(-1, 3), np.stack(shares_).reshape(-1, 3)))
    rolled(cloth, "hood")
    m.hood, m.over = grid, [*getattr(m, "over", []), cloth.at[grid[0]]]


def strings(cloth, m, outside, apart=0.026, plain=None, lift=0.0024):
    """The two ends of the cord of a hood, that hang down in front."""
    top = cloth.at[m.neck][:, 2].min()
    # (Clear of the hood that lies over the neckline: under its edge the eyelets were not seen, and the cords came from behind it.)
    lies = cloth.at[np.unique(m.hood[m.hood >= 0])] if hasattr(m, "hood") else np.zeros((0, 3))
    lies = lies[(np.abs(np.abs(lies[:, 0]) - apart) < 0.012) & (lies[:, 1] < np.median(lies[:, 1]))]
    top = min(top, lies[:, 2].min(initial=top) - 0.003)
    for name, side, long, sway in (("cord one", -1, 0.100, 0.0050), ("cord two", 1, 0.078, -0.0036)):
        # It comes out of its hole, falls in a slack bow and ends in a knot; one is longer than the other.
        share = np.linspace(0, 1, 9)
        x, z = side * (apart + 0.009 * share ** 1.5) + sway * np.sin(1.35 * np.pi * share), top - 0.004 - long * share
        at = met_from_the_front(outside, x, z)
        up = unit(laid_on(outside, at, 1.0) - laid_on(outside, at, 0.0))
        toon_legs.tube(cloth, name, at + lift * up, up, 0.0021 * (1 + 1.1 * np.exp(-((share - 0.90) / 0.045) ** 2) + 0.25 * (share > 0.93)))
        if plain:
            cloth.plain[name] = plain
        # An eyelet of metal, clear below the edge of the hood: of the colour of the cloth nobody saw one, and the cords began on it.
        button_at(cloth, name + " hole", at[0], outside, 0.0074, 0.0006, plain="zip metal", sewn=False)
    nowhere(cloth)


def caps_laid(cloth, m):
    """The heads of long sleeves on the map as long as they are: each column up from the sleeve by the way along the cloth. Pressed flat with the rest of the sleeve, the rows behind a thick shoulder lay on each
    other, and the knit was drawn three times over there, as a dark ring."""
    begins = -m.bend[0] - 2
    for name in ("left", "right"):
        piece = cloth.pieces[name]
        gone = np.cumsum(np.linalg.norm(np.diff(cloth.at[piece.grid[begins:]], axis=0), axis=2), axis=0)
        piece.uv[begins + 1:, :, 1] = piece.uv[begins, :, 1] + gone


def goes_as_a_band(cloth, rows=9, times=30):
    """The ribs of a hem go round both legs in one: from the one thigh to the other their weights change over the breadth of the seat. They changed within two columns at the fork, and as the legs came together the
    ribs were pushed into a bundle there."""
    for name in ("front", "back"):
        grid = cloth.pieces[name].grid[:rows]
        # The rows over the ribs by and by as the rest of the cloth goes.
        much = np.clip((rows - np.arange(rows)) / 3, 0, 1)[:, None] * 0.5
        shares = np.stack(np.broadcast_arrays(much / 2, 1 - much, much / 2), axis=-1)
        shares = np.broadcast_to(shares, (rows, grid.shape[1] - 2, 3)).reshape(-1, 3)
        cloth.like += [(grid[:, 1:-1].ravel(), np.stack([grid[:, :-2], grid[:, 1:-1], grid[:, 2:]], axis=-1).reshape(-1, 3), shares)] * times


def nowhere(cloth):
    """The ends of a cord are one place each, and the numbers left over there had none: Blender's search for what is nearest to nothing gives nothing, and no hooded top was ever finished."""
    lost = ~np.isfinite(cloth.at).all(axis=1)
    cloth.at[lost] = cloth.at[np.flatnonzero(~lost)[0]]


def domed(cloth, name, start, outside, wide, sides=14):
    """A button covered with cloth: a small dome, that turns down to what it is sewn on."""
    turn = np.linspace(0, 2 * np.pi, sides + 1)[:-1]
    up = np.radians(np.array([0, 28, 52, 74, 90]))
    toon_tops.plate_at(cloth, name, start, outside, wide * np.stack([np.cos(turn), np.sin(turn)], axis=1), [(0.93, 0.0002), *((np.cos(some), 0.0010 + 0.60 * wide * np.sin(some)) for some in up)], 0.0002, "button")


def closed_with(cloth, m, how, outside, normals):
    """What closes the front: a zip, a flap with press studs, or the two rows of buttons of a cook."""
    uv, middle = cloth.pieces["front"].uv, cloth.pieces["front"].uv.shape[1] // 2
    tip, place = uv[-1, middle, 1], uv[:, middle, 0]
    if how["closes"] == "double":
        for number, share in enumerate(np.linspace(0.93, 0.30, 5)):
            height = m.hem + share * (outside.points[m.front[-1, middle]][2] - m.hem)
            for side in (-1, 1):
                wide = 0.052 + 0.010 * share
                at = met_from_the_front(outside, np.array([side * wide]), np.array([height]))[0]
                # (Small domes: as flat plates they were red dots.)
                domed(cloth, f"button {number} {side}", at, outside, 0.0074)
        return
    half, high = (0.0085, 0.0022) if how["closes"] == "zip" else (0.024, 0.0036)
    # (Closer together at the top, where the cloth bends from the breast to the neck: between two far ones it came out over the flap.)
    up = np.concatenate([[0.0, 0.0008], np.linspace(0.02, tip - 0.075, 14), tip - np.array([0.060, 0.047, 0.036, 0.026, 0.017, 0.009, 0.0010, -0.0004])])
    across = np.interp(up, uv[:, middle, 1], place)
    flat = np.stack(np.broadcast_arrays(across[:, None] + np.array([-half, -half + 0.0016, half - 0.0016, half])[None], up[:, None]), axis=-1)
    tall = np.zeros(flat.shape[:2])
    tall[1:-1, 1:3] = high
    sewn_on(cloth, "placket", "front", flat, tall, normals)
    if how["closes"] == "zip":
        toon_tops.slider_at(cloth, met_from_the_front(outside, np.array([0.0]), np.array([outside.points[m.front[-1, middle]][2] - 0.030]))[0], outside, 0.0022)
    if how["closes"] == "snaps":
        top = outside.points[m.front[-1, middle]][2] - 0.020
        for number, height in enumerate(np.linspace(top, m.hem + 0.075, 5)):
            button_at(cloth, f"button {number}", met_from_the_front(outside, np.array([0.0]), np.array([height]))[0], outside, 0.0070, 0.0036, sewn=False)


def pockets_on(cloth, m, how, normals):
    """The pocket for both hands on the belly, and the one on the breast."""
    uv, middle = cloth.pieces["front"].uv, cloth.pieces["front"].uv.shape[1] // 2
    if how.get("pouch"):
        low, top, tall = how["pouch"]
        size = min(np.ptp(uv[2, :, 0]) / 2 * 0.62 / low, 1.0)
        base = how.get("ribbed", how["folded"]) + 0.010
        # (As many places as the cloth under it has: over a coarser grid the belly came through in three spots.)
        share = np.array([0.0, 0.015, 0.14, 0.27, 0.40, 0.56, 0.70, 0.84, 0.985, 1.0])
        half = size * np.interp(share, (0, 0.40, 1.0), (low, low, top))
        across = np.array([-1.0, -0.975, -0.80, -0.60, -0.40, -0.20, 0.0, 0.20, 0.40, 0.60, 0.80, 0.975, 1.0])
        flat = np.stack([half[:, None] * across[None], np.broadcast_to((base + size * tall * share)[:, None], (len(share), len(across)))], axis=-1)
        high = np.zeros(flat.shape[:2])
        # It hangs a little fuller in the middle, and gapes where the hands go in.
        high[1:-1, 1:-1] = 0.0056 + 0.0036 * (np.sin(np.pi * share[1:-1, None]) * np.cos(0.5 * np.pi * across[None, 1:-1])) ** 0.7
        high[4:-1, 1:3], high[4:-1, -3:-1] = np.maximum(high[4:-1, 1:3], 0.0090), np.maximum(high[4:-1, -3:-1], 0.0090)
        sewn_on(cloth, "pouch", "front", flat, high, normals)
        m.pouch = flat
    if how.get("flaps"):
        # Two pockets on the hips, of which one sees the flaps; each hangs down a little to the side.
        half, deep, over = how["flaps"]
        m.flaps, broad = [], np.ptp(uv[2, :, 0])
        half = min(half, 0.140 * broad)
        for name, side in (("flap one", -1), ("flap two", 1)):
            across, down = np.array([-1.0, -0.96, -0.5, 0.0, 0.5, 0.96, 1.0]) * half, np.array([-deep, -deep + 0.0016, -0.5 * deep, -0.0016, 0.0])
            flat = np.stack(np.broadcast_arrays(uv[2, middle, 0] + side * 0.215 * broad + across[None], how["folded"] + over + down[:, None] - 0.10 * side * across[None]), axis=-1)
            high = np.zeros((5, 7))
            # (Two layers of cloth that lie flat, a shade farther off at the lower edge: twice as high they were cushions.)
            high[1:-1, 1:-1] = 0.0026
            high[1, 1:-1] = 0.0036
            sewn_on(cloth, name, "front", flat, high, normals)
            m.flaps.append(flat)
    if how.get("breast"):
        half, deep = how["breast"]
        aside, top = 0.235 * np.ptp(uv[how["low"], how["under"]:-how["under"], 0]), uv[how["low"], middle, 1] + 0.030
        across, down = np.array([-1.0, -0.96, 0.0, 0.96, 1.0]) * half, np.array([-deep, -deep + 0.0016, -0.5 * deep, -0.0016, 0.0])
        flat = np.stack(np.broadcast_arrays(aside + across[None], top + down[:, None]), axis=-1)
        high = np.zeros((5, 5))
        high[1:-1, 1:-1] = 0.0042
        high[-2, 1:-1] = 0.0062
        sewn_on(cloth, "breast", "front", flat, high, normals)
        m.breast = flat


def layered(look, how):
    """Any of these: trunk, sleeves, band or collar, hems, and what is told on them."""
    cloth, m = cut_top(look, how)
    (long_sleeves if how.get("long") else set_sleeves)(cloth, m, look, how)
    settled(cloth, m, look, how)
    lay_top(cloth, m, level_for(how))
    if how.get("long") and getattr(look, "whole", False):
        caps_laid(cloth, m)
    if how.get("ribbed") and getattr(look, "whole", False):
        # The ribs on the map as they are on the hips (`in_even_columns`): pressed flat, their lowest rows ran past themselves at the middle of the back.
        for name in ("front", "back"):
            flat = cloth.pieces[name].uv
            share = (flat[5, :, 0] - flat[5, 0, 0]) / (flat[5, -1, 0] - flat[5, 0, 0])
            flat[:5, :, 0] = flat[:5, :1, 0] + share * (flat[:5, -1:, 0] - flat[:5, :1, 0])
    soft = how.get("soft", 1.0)
    trunk, creases = pulls(cloth, m, look, float(kind_of_coat(how)))
    m.folds = [(name, line, high * soft, *rest) for name, line, high, *rest in trunk + SLEEVE_FOLDS if name in ("front", "back") or not how.get("long")]
    m.folds += [(name, line, high * (1.25 if how.get("ribbed") else 1.0), *rest) for name, line, high, *rest in of_this_body(m, "elbow", ELBOW_FOLDS, 0.70)] if how.get("long") else []
    thick = 1.15 if how.get("ribbed") else 0.9
    # Thick cloth lies in the same creases, broader ones.
    m.soft = [(name, line, thick * high, thick * wide, way) for name, line, high, wide, way in (of_this_body(m, "long", LONG_CREASES, 0.50, 1.25) + creases if how.get("long") else creases + of_this_body(m, "short", SLEEVE_CREASES, 0.45, 1.25))
              if not (how.get("ribbed") and line[0][1] == 0.0)]
    if how.get("crisp"):
        # Stiff thin cloth does not flow: it breaks in narrow folds with a sharp edge.
        m.folds = [(name, line, 1.35 * high, 0.72 * wide, *rest) for name, line, high, wide, *rest in m.folds]
        m.soft = [(name, line, 1.35 * high, 0.75 * wide, way) for name, line, high, wide, way in m.soft]
    m.gleam = how.get("gleam", 0)
    pressed(cloth, m.folds, m.neck)
    taken_in(cloth, m)
    off_arm(cloth, m, how)
    over_all_skin(cloth, m, look)
    off_the_body(cloth, m, how["over"])
    if how.get("seen") and getattr(look, "whole", False):
        seam_at_the_cloth(cloth, m, how)
    if not how.get("long") and getattr(look, "whole", False):
        fallen(cloth, m, look, how)
    if how.get("long"):
        into_the_armholes(cloth, m)
        if getattr(look, "whole", False):
            evened_caps(cloth, m)
    if how.get("ribbed"):
        if getattr(look, "whole", False):
            goes_as_a_band(cloth)
        drawn_by_ribs(cloth, m, how["ribbed"], *how["drawn_in"])
        if getattr(look, "whole", False):
            in_even_columns(cloth)
        snug(cloth, look, m, how)
    elif kind_of_coat(how):
        # A press stud closes the cuff about the wrist.
        snug(cloth, look, m, {**how, "drawn_in": (0.0090, 0.0)})
    m.inside = measured(cloth, m)
    banded(cloth, m, how)
    if "trim" in how["colours"] or "band" in how["colours"]:
        cloth.plain["band"] = "trim"
    normals = cloth.normals("front", "back", "left", "right")
    outside = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("front", "back", "left", "right"), normals=normals)
    hem, above = (np.concatenate([m.front[row], m.back[row, 1:]]) for row in (0, 1))
    turned_in(cloth, "hem", hem, above, how["thick"], how["folded"])
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        turned_in(cloth, f"{name} hem", grid[0], grid[1], how["thick"], min(how["folded"], 0.4 * how["cuff"]) if how.get("long") else how["folded"])
    for word in ("hem", "left hem", "right hem"):
        if "trim" in how["colours"] and (how.get("ribbed") or word != "hem"):
            cloth.plain[word] = "trim"
    if how.get("closes"):
        closed_with(cloth, m, how, outside, normals)
    pockets_on(cloth, m, how, normals)
    if how.get("hood"):
        hooded(cloth, m, how, outside)
        if how.get("closes") is None:
            strings(cloth, m, outside)
        elif kind_of_coat(how):
            strings(cloth, m, outside, 0.036, "lining" if "lining" in how["colours"] else "button")
    m.open = ends_of(cloth)
    m.lit = {"band": BAND_LIT, **TRUNK_LIT, **({"hood": 0.55} if how.get("hood") else {})}
    return cloth, m


# ---- paint

def in_ribs(sheet, part, box_share, along, apart, deep=0.0012, dark=0.17):
    """Ribs that go up the cloth, where `box_share` (0..1 for each point of the piece) says."""
    # Broad ribs with a narrow furrow between two.
    wave = np.cos(2 * np.pi * along / apart)
    wave = 1 - 2 * (0.5 - 0.5 * wave) ** 1.7
    sheet.bump[part.box] += (deep * wave * box_share).astype(np.float32)
    sheet.colour[part.box] *= (1 - dark * np.maximum(-wave, 0) * box_share)[..., None].astype(np.float32)


def paint_layer(sheet, cloth, m, how, colours):
    """Its cloth as a T-shirt's, and on it the ribs, the stripes down the sleeves, the zip, the flap, the seams of the pockets and those of the hood."""
    ground, trim, side = said(colours, "cloth", "trim", "side")
    zip_, inside = said(colours, "zip", "lining")
    zip_ = np.array([0.80, 0.81, 0.83], np.float32) if zip_ is None else zip_
    deep, flat_bump = how.get("ribbed"), sheet.bump[sheet.part("band").box].copy()
    paint_print(sheet, cloth, m, {**how, "folded": deep or how["folded"], "cuff": (deep and 0.9 * deep) or (how["cuff"] if how.get("long") else how["folded"])}, colours)
    if deep:
        for name in ("front", "back", "left", "right"):
            part = sheet.part(name)
            uv = cloth.pieces[name].uv
            hem, along = np.full(uv.shape[1], 0.9 * deep), part.u
            if name in ("front", "back"):
                # On who stands: as the legs come together the cloth behind is pushed together in the middle, and drawn on it at rest the ribs were bunched there and their seam hung down in a point.
                stood = m.stood[cloth.pieces[name].grid[:8]]
                way = stood - np.concatenate([m.stood[cloth.pieces[side].grid[0]] for side in ("front", "back")]).mean(axis=0)
                # The seam at one height over the edge, but for the slow rise of that; the ribs straight up, by the angle round the hips.
                edge = np.polynomial.Polynomial.fit(np.linspace(-1, 1, uv.shape[1]), stood[0, :, 2], 4)(np.linspace(-1, 1, uv.shape[1]))
                hem = np.array([np.interp(edge[column] + 0.96 * deep, stood[:, column, 2], uv[:8, column, 1]) for column in range(uv.shape[1])])
                turn = np.unwrap(np.arctan2(way[..., 1], way[..., 0]), axis=1)
                turn *= np.linalg.norm(way[1, :, :2], axis=1).mean() * np.sign(turn[1, -1] - turn[1, 0])
                # Every row by itself, for between two rows a column leans.
                rows, high = np.stack([np.interp(part.u[0], uv[row, :, 0], turn[row]) for row in range(8)]), np.stack([np.interp(part.u[0], uv[row, :, 0], uv[row, :, 1]) for row in range(8)])
                along = np.stack([np.interp(part.v[:, column], high[:, column], rows[:, column]) for column in range(part.u.shape[1])], axis=1)
            line = np.stack([uv[1, :, 0], hem], axis=1)
            share = cover(part.v - np.interp(part.u, *line.T), part.px)
            if trim is not None:
                sheet.colour[part.box] = mixed(sheet.colour[part.box], trim, share)
            in_ribs(sheet, part, share, along, how["rib"])
            seam_on(sheet, part, line, 0.0014, 0.0026, colour_deep=0.22)
        in_ribs(sheet, sheet.part("band"), 1.0, sheet.part("band").u, 0.75 * how["rib"], 0.0008, 0.12)
    if side is not None:
        for name in ("left", "right"):
            part, uv = sheet.part(name), cloth.pieces[name].uv
            middle = uv.shape[1] // 2
            line = np.interp(part.v, uv[:, middle, 1], uv[:, middle, 0])
            off = part.u - line
            low = deep or how["cuff"]
            stripes = np.maximum(cover(np.abs(off - 0.0105) - 0.0055, part.px), cover(np.abs(off + 0.0105) - 0.0055, part.px))
            sheet.colour[part.box] = mixed(sheet.colour[part.box], side, stripes * cover(low - part.v, part.px))
    part, uv = sheet.part("front"), cloth.pieces["front"].uv
    middle = uv.shape[1] // 2
    line = np.interp(part.v, uv[:, middle, 1], uv[:, middle, 0])
    off, thread = part.u - line, 0.80 * ground
    if how.get("closes") == "zip":
        teeth = cover(np.abs(off) - 0.0032, part.px)
        tape = cover(np.abs(off) - 0.0085, part.px)
        sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.72 * ground, 0.8 * tape)
        sheet.colour[part.box] = mixed(sheet.colour[part.box], zip_, teeth)
        sheet.colour[part.box] *= (1 - 0.35 * teeth * (0.5 + 0.5 * np.cos(2 * np.pi * part.v / 0.0062)))[..., None].astype(np.float32)
        band, ring = sheet.part("band"), cloth.pieces["band"].uv[0]
        there = band.u - ring[(np.abs(cloth.at[m.neck[:-1]][:, 0]) + 10 * (cloth.at[m.neck[:-1]][:, 1] > cloth.at[m.neck][:, 1].mean())).argmin(), 0]
        sheet.colour[band.box] = mixed(sheet.colour[band.box], zip_, cover(np.abs(there) - 0.0032, band.px))
    elif how.get("closes") == "snaps":
        for at in (-0.0240, 0.0240):
            seam_on(sheet, part, np.stack([uv[:, middle, 0] + at, uv[:, middle, 1]], axis=1), 0.0012, 0.0026, thread, 0.0040, 0.22)
    elif how.get("closes") == "double":
        # The upper half is cut over to the one side: its edge runs down beside the outer row of buttons.
        top = uv[-1, middle, 1]
        # (In one soft bow, and up to where the collar is sewn on there: it had a corner beside the second button and ended a finger under the collar on who has a bust.)
        end = float(np.interp(uv[-1, middle, 0] + 0.062, uv[-1, middle:, 0], uv[-1, middle:, 1])) + 0.006
        share = np.linspace(0, 1, 25)
        aside = np.interp(share, (0, 0.55, 0.86, 1), (0.074, 0.077, 0.078, 0.062))
        for _ in range(8):
            aside[1:-1] = (aside[:-2] + 2 * aside[1:-1] + aside[2:]) / 4
        edge = np.stack([np.interp(share * end, uv[:, middle, 1], uv[:, middle, 0]) + aside, share * end], axis=1)
        seam_on(sheet, part, edge, 0.0020, 0.0032, thread, 0.0050, 0.30)
        domes_shaded(sheet, cloth, m, part)
        plain_collar(sheet, cloth, m, how, ground if trim is None else trim, edge, flat_bump)
    for flat, open_ in ((getattr(m, "pouch", None), "sides"), (getattr(m, "breast", None), "top"), *((flat, "under") for flat in getattr(m, "flaps", []))):
        if flat is not None:
            ring = np.concatenate([flat[:, 0], flat[-1, 1:], flat[-2::-1, -1], flat[0, -2::-1]])
            seam_on(sheet, part, ring, 0.0016, 0.0030, thread, 0.0046, 0.30)
    if "hood" in cloth.pieces:
        part, uv = sheet.part("hood"), cloth.pieces["hood"].uv
        sheet.colour[part.box] = ground
        middle = uv.shape[1] // 2
        seam_on(sheet, part, uv[:, middle], 0.0012, 0.0028, thread, 0.0050, 0.20)
        edge = uv[len(uv) - 4]
        seam_on(sheet, part, edge - (0, 0.014), 0.0010, 0.0024, thread, 0.0, 0.10)
        # (Of a raincoat its edge is bound with the lining.)
        dark = 0.62 * ground if inside is None else inside
        sheet.colour[part.box] = mixed(sheet.colour[part.box], dark, cover(np.interp(part.u, edge[:, 0], edge[:, 1]) + (-0.0045 if kind_of_coat(how) else 0.001) - part.v, part.px))


def domes_shaded(sheet, cloth, m, part):
    """The buttons of a cook: dark where they turn down to the cloth, a light on their upper side, and under each its shade on the front."""
    x, y = sheet.plain["button"]
    down, round_ = np.mgrid[-EDGE_PX:20, -EDGE_PX:20] / 12.0
    box = (slice(y - EDGE_PX, y + 20), slice(x - EDGE_PX, x + 20))
    # (The patch may lie at the end of the map, which cuts off some of its edge.)
    tall, wide = sheet.colour[box].shape[:2]
    down, round_ = np.clip(down, 0, 1)[:tall, :wide], np.clip(round_, 0, 1)[:tall, :wide]
    sheet.colour[box] *= (0.50 + 0.50 * eased((down - 0.12) / 0.50))[..., None].astype(np.float32)
    # (Columns go round it from the wearer's left, rows from its foot to its middle: above, a quarter of the way round.)
    gleam = 0.38 * np.exp(-((round_ - 0.32) / 0.13) ** 2 - ((down - 0.66) / 0.16) ** 2)
    sheet.colour[box] = mixed(sheet.colour[box], np.float32((0.95, 0.95, 0.95)), gleam.astype(np.float32))
    flat = np.zeros((len(cloth.at), 2))
    front = cloth.pieces["front"]
    flat[front.grid[front.grid >= 0]] = front.uv[front.grid >= 0]
    surface = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front"))
    for name in cloth.pieces:
        if name.startswith("button "):
            triangle, shares, _ = near(cloth.at[cloth.pieces[name].grid[0, :-1]].mean(axis=0)[None], surface)
            u, v = (shares[0, :, None] * flat[surface.triangles[triangle[0]]]).sum(axis=0)
            far = np.hypot(part.u - u, 0.92 * (part.v - v + 0.0016))
            sheet.colour[part.box] *= (1 - 0.34 * np.exp(-(np.maximum(far - 0.0070, 0) / 0.0026)))[..., None].astype(np.float32)


def plain_collar(sheet, cloth, m, how, ink, edge, bump):
    """The stiff collar of a cook: the cloth of the jacket, not ribs, stitched along its upper edge, and open where the front is: that runs on into it. (Knitted in ribs, its edge was a row of teeth.)"""
    part, uv = sheet.part("band"), cloth.pieces["band"].uv
    sheet.bump[part.box] = bump
    sheet.colour[part.box] = ink
    inner = eased((part.v - uv[-2, 0, 1]) / 0.0025)
    sheet.colour[part.box] *= (1 - how["inside"] * inner)[..., None].astype(np.float32)
    thread, high = 0.80 * ink, uv[4, :, 1].mean()
    stitched(sheet, part, np.abs(part.v - (high - 0.0045)), part.u - part.u.min(), 0.0, thread)
    # Right above the edge of the upper half of the front it ends, and lies over its other end.
    front = cloth.pieces["front"]
    grid, flat = front.grid, front.uv
    sewn = np.flatnonzero(grid[-1] >= 0)
    near_ = sewn[np.argmin(np.abs(flat[-1, sewn, 0] - edge[-1, 0]))]
    column = np.flatnonzero(cloth.pieces["band"].grid[0] == grid[-1, near_])
    if len(column):
        u = uv[0, column[0], 0]
        seam_on(sheet, part, np.array([(u, uv[0, 0, 1]), (u, high)]), 0.0018, 0.0028, thread, 0.0046, 0.30)


# ---- what is tied over it

def tied_over(cloth, m, how, hung, legs, follow, look):
    """An apron tied round the hips over the top (`apron`: how far it goes down, as a share of the way from its band to the knee): a band all round, and from it one cloth in front that falls straight over
    what it hangs on. Comes after the hem of the top lies as it stays (`toon_clothes.hung_on`). Gives the weights of the whole garment: the band goes as the cloth it is tied on, the rest more and more as the
    thighs. All of it is drawn on who stands, where the thighs are side by side, and carried back from there (`at_rest`): drawn on legs that are apart it was in a fold as soon as they came together."""
    told, before, bones = how["apron"], len(cloth.at), list(look.bones)
    trunk = SimpleNamespace(points=standing(cloth.at, hung, look), triangles=cloth.triangles("front", "back"))
    below = SimpleNamespace(points=standing(legs.at, follow, look), triangles=legs.triangles("left", "right") if "left" in legs.pieces else legs.triangles())
    knee, hip = (standing(look.joints[word][None], np.eye(len(bones))[[bones.index(word)]], look)[0] for word in ("LeftLeg", "LeftUpLeg"))
    # (`tucked`: its band lies on the hem of the shirt, which looks put into the trousers then.)
    top = max(m.hem + (told.get("up", 0.008) if told.get("tucked") else 0.050), hip[2] + 0.020)
    low, wide = top - told.get("long", 0.80) * (top - knee[2]), told.get("band", 0.030)
    heights = np.arange(low - 0.016, top + 0.060, 0.008)
    origin, axes = m.body.origin, m.body.axes
    if told.get("tucked"):
        hung = drawn_under(cloth, trunk, below, hung, look, origin, axes, top, told.get("pinch", 0.006), hip)
    far = np.fmax.reduce([rounds(trunk, origin, axes, heights), rounds(below, origin, axes, heights)])
    far[~np.isfinite(far).any(axis=1)] = np.nanmean(far)
    far = spanned(filled(far))
    # It falls: from above down no nearer to the middle than it was higher up, but for what a belly holds off.
    for row in range(len(heights) - 2, -1, -1):
        # (Before the legs like a board from a table; at the sides, where nothing carries it, it comes in to the hip under it.)
        far[row] = np.maximum(far[row], far[row + 1] - ((0.05 + 0.15 * np.cos(ANGLES) ** 2) if told.get("pleats") else 0.20) * (heights[row + 1] - heights[row]))
    far = np.maximum(softened(far, 9.0, 2.0), far - 0.0010)
    # (The cloth of the trousers bends in between the points of the apron: a trifle more air down there.)
    around = Rounds(origin, axes, heights, far)
    half = np.radians(told.get("half", 74.0))
    # One that goes round the hips has as many threads to the hand, and lies a little farther off the tail of the shirt under it.
    columns, clear = 2 * int(round((36 if told.get("pleats") else 26) * max(half / np.radians(74.0), 1.0) / 2)), 0.0062 + (0.0044 if "up" in told else 0.0012 if told.get("tucked") else 0.0)
    rows = np.concatenate([[low, low + 0.012], np.linspace(low + 0.05, top - 0.004, 12)])
    turn = np.linspace(-half, half, columns + 1)
    # (With no tail to hold it off, more air towards the hem, or the knee that goes ahead comes through.)
    air = 0.0120 if told.get("tucked") else 0.0030
    down = np.clip((top - rows) / (top - low), 0, 1)[:, None]
    # Its folds are not all alike: they begin under the band, and are deepest at the hem.
    # (`gathers`: small ones that the string draws in, which run out a hand below it.)
    waves = told.get("gathers", 0.0) * np.exp(-(((down - 0.10) / 0.20) ** 2)) * (1 + np.cos(23 * turn + 1.2 * np.sin(3 * turn))) + told.get("folds", 0.0036) * down ** told.get("early", 1.3) * (1 + (0.7 * np.cos(told.get("many", 7) * turn) + 0.3 * np.cos(1.7 * told.get("many", 7) * turn + 0.8 * down)))
    if told.get("pleats"):
        # (`pleats`: folds that fall each its own way: where, how deep, how far it leans as it falls. They spread towards the hem, and between them the cloth lies back.)
        fall = sum(deep * np.exp(-(((turn - at - lean * down) / (0.075 + 0.085 * down)) ** 2)) for at, deep, lean in told["pleats"])
        waves = told.get("folds", 0.0036) * eased(down / 0.55) * fall + told.get("gathers", 0.0) * eased((down - 0.045) / 0.05) * np.exp(-(((down - 0.08) / 0.12) ** 2)) * (1 + np.cos(23 * turn + 1.2 * np.sin(3 * turn)))
    places = np.stack([around.at(np.full(columns + 1, height), turn, clear + air * share + wave) for height, share, wave in zip(rows, down[:, 0], waves)])
    grid = cloth.piece("apron", np.full(places.shape[:2], -1))
    cloth.at[grid] = places
    cloth.falls = waves
    if told.get("round"):
        # The corners below are cut round: there its hem goes up to the sides.
        up = told["round"] * (top - low) * np.abs(turn / half) ** 5
        cloth.at[grid] = np.stack([around.at(height + up * share ** 3, turn, clear + air * share + wave) for height, share, wave in zip(rows, down[:, 0], waves)])
    cloth.pair(grid, grid[:, ::-1])
    if told.get("pocket"):
        pocket(cloth, around, top, rows, down[:, 0], waves, turn, told["pocket"], clear, bool(told.get("tucked")))
    ring = np.concatenate([grid[-1:0:-1, 0], grid[0], grid[1:, -1]])
    inner = np.concatenate([grid[-1:0:-1, 1], [grid[1, 1]], grid[1, 1:-1], [grid[1, -2]], grid[1:, -2]])
    # The band, once round, over the edge of that.
    profile = tuple((share, off + (clear - 0.0062 if off > 0.001 else 0.0)) for share, off in ((-0.10, 0.0056), (0.0, 0.0088), (0.5, 0.0094), (1.0, 0.0086), (1.06, 0.0056), (0.96, 0.0002)))
    round_ = np.linspace(-np.pi, np.pi, 49)[:-1]
    belt = np.full((len(profile), 49), -1)
    belt[:, :-1] = cloth.piece("apron band", belt[:, :-1])
    belt[:, -1] = belt[:, 0]
    cloth.piece("apron band", belt)
    for row, (share, off) in enumerate(profile):
        cloth.at[belt[row, :-1]] = around.at(np.full(48, top - 0.010 + share * wide), round_, off)
    # Behind it is tied in a bow, whose ends hang down; or before (`bow`: how far aside of the middle, metres), the string once round the waist and back.
    middle, tied, share = top - 0.010 + 0.5 * wide, np.linspace(0.03, 0.97, 13) * 2 * np.pi, np.linspace(0, 1, 7)
    if "bow" in told:
        behind = lambda x, z, off: around.at(np.asarray(z, float), np.arctan2(np.asarray(x, float) + told["bow"], around.far(middle, 0.0)), np.asarray(off) + clear - 0.0040)
    else:
        behind = lambda x, z, off: around.at(np.asarray(z, float), np.pi - np.arctan2(np.asarray(x, float), around.far(middle, np.pi)), off)
    if "bow" in told:
        ribboned(cloth, behind, middle)
    else:
        lines = [(f"string {name}", side * (0.004 + 0.022 * (1 - np.cos(tied))), middle + 0.011 * np.sin(tied) - 0.007 * (1 - np.cos(tied)), 0.0034, 0.0135 + 0.004 * np.sin(tied / 2)) for name, side in (("one", -1), ("two", 1))]
        lines += [(f"string end {name}", side * (0.004 + 0.018 * share), middle - long * share, 0.0034, 0.0130 - 0.0030 * share) for name, side, long in (("one", -1, 0.090), ("two", 1, 0.075))]
        lines.append(("string knot", np.linspace(-0.007, 0.007, 5), np.full(5, middle), 0.0056, 0.0140))
        for name, x, z, thick, off in lines:
            # (Before, one looks at it: a broader ribbon.)
            thick = 1.35 * thick if "bow" in told else thick
            toon_legs.tube(cloth, name, behind(x, z, off), np.tile([0.0, 1.0, 0.0], (len(x), 1)), thick)
            cloth.plain[name] = "cord" if "bow" in told else "apron"
    turned_in(cloth, "apron hem", ring, inner, 0.0026, 0.010)
    cloth.plain["apron hem"] = "apron"
    # Its wrong side: from behind one looks at it between and beside the legs.
    # (In gathers every thread of it, or it cut across them and came out in front.)
    wall = grid[1:, ::-1] if told.get("gathers") else grid[1:, ::-2]
    lining = cloth.piece("apron inside", np.full(wall.shape, -1))
    cloth.at[lining] = cloth.at[wall] - (0.0030 if told.get("gathers") else 0.0022) * cloth.normals("apron")[wall]
    cloth.hidden.add("apron inside")
    cloth.plain["apron inside"] = "apron"
    flattened(cloth, ("apron",), {"apron": UP}, grid[0], {"apron": columns // 2})
    rolled(cloth, "apron band")
    # How it goes.
    mine = np.arange(before, len(cloth.at))
    # (The ends of its strings are one place each: the numbers left over there have none.)
    at = np.where(np.isfinite(cloth.at[mine]), cloth.at[mine], places[0, 0])
    triangle, shares, _ = near(at, trunk)
    own = (shares[:, :, None] * hung[trunk.triangles[triangle]]).sum(axis=1)
    # Below its band each side goes with the thigh under it, and what hangs between them evenly with both.
    left = eased(0.5 + 1.1 * at[:, 0] / hip[0])
    both = np.zeros(own.shape)
    both[:, bones.index("LeftUpLeg")], both[:, bones.index("RightUpLeg")] = left, 1 - left
    front = np.isin(mine, np.concatenate([grid.ravel(), lining.ravel(), cloth.pieces["apron hem"].grid.ravel(), *(cloth.pieces[name].grid.ravel() for name in cloth.pieces if name.startswith("apron pocket"))]))
    share = np.where(front, 0.96 * eased((top - 0.012 - at[:, 2]) / 0.100), 0.0)[:, None]
    follow = np.concatenate([hung, strongest((1 - share) * own + share * both)])
    cloth.at[mine] = at_rest(at, follow[mine], look)
    return follow


def ribboned(cloth, on, middle):
    """The bow of an apron tied in front, of the band's own broad ribbon: two loops that stand up like cushions from a knot, and two ends that hang under it. `on` lays (aside, height, off) on the band."""
    across, along = np.linspace(-1, 1, 9), np.linspace(0, 1, 11)
    for name, side, long, falls in (("string one", -1, 0.050, 0.34), ("string two", 1, 0.046, 0.22)):
        # Narrow in the knot, broad at two thirds, round at its end; a crease runs out of the knot.
        half = 0.0035 + 0.0125 * np.sin(np.pi * along ** 1.25 * 0.93) ** 0.8
        ahead, up = long * along[None] * np.ones((9, 1)), across[:, None] * half[None]
        high = 0.0118 + 0.0085 * np.sqrt(np.clip(1 - across[:, None] ** 2, 0, 1)) * np.sin(np.pi * np.clip(0.12 + 0.88 * along, 0, 1)) ** 0.6 * (1 - 0.45 * np.exp(-((across[:, None] / 0.28) ** 2)) * (1 - along) ** 0.7)
        x, z = side * (ahead * np.cos(falls) + up * np.sin(falls)), middle - ahead * np.sin(falls) + up * np.cos(falls)
        laid_ribbon(cloth, name, on, x[:, ::side], z[:, ::side], high[:, ::side])
        # One looks into the loop from its side: the dark of its hollow, a drop that opens from the knot.
        open_, wide = np.linspace(0.20, 0.80, 9), 0.46 * np.sin(np.pi * np.linspace(0.06, 0.96, 9) ** 1.3)
        ahead, up, over = (np.array([[np.interp(share, along, table[row]) for share in open_] for row in range(9)]) for table in (ahead, up, high))
        some = np.linspace(-1, 1, 5)[:, None] * wide[None]
        up, over = (np.array([[np.interp(some[row, k], across, table[:, k]) for k in range(9)] for row in range(5)]) for table in (up, over))
        ahead = ahead[:5]
        x, z = side * (ahead * np.cos(falls) + up * np.sin(falls)), middle - ahead * np.sin(falls) + up * np.cos(falls)
        laid_ribbon(cloth, name.replace("string", "string hollow"), on, x[:, ::side], z[:, ::side], over[:, ::side] + 0.0009, "shade")
    share, wide = np.linspace(1, 0, 9), np.linspace(-1, 1, 7)
    for name, side, long in (("string end one", -1, 0.092), ("string end two", 1, 0.076)):
        # (Cut aslant below.)
        ahead = long * share[:, None] + side * 0.0045 * wide[None] * share[:, None] ** 4
        x = side * (0.003 + 0.019 * share[:, None] ** 0.8) + (0.0042 + 0.0032 * share[:, None]) * wide[None]
        high = 0.0085 + 0.0045 * (1 - wide[None] ** 4) + 0.0016 * np.sin(7 * share[:, None] + side) * share[:, None]
        laid_ribbon(cloth, name, on, x, middle - ahead, high)
    x, z = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 7))
    laid_ribbon(cloth, "string knot", on, 0.0068 * x * (1 - 0.12 * z ** 2), middle + 0.0085 * z * (1 - 0.15 * x ** 2), 0.0125 + 0.0095 * np.sqrt(np.clip(1 - 0.5 * x ** 4 - 0.5 * z ** 4, 0, 1)) * (1 - 0.9 * np.maximum(x ** 8, z ** 8)))


def laid_ribbon(cloth, name, on, x, z, high, colour="cord"):
    """One piece of a ribbon on the cloth: its edges lie down on it."""
    grid = cloth.piece(name, np.full(x.shape, -1))
    cloth.at[grid] = np.stack([on(*row) for row in zip(x, z, high)])
    cloth.hidden.add(name)
    cloth.plain[name] = colour


def drawn_under(cloth, trunk, below, hung, look, origin, axes, top, pinch, hip):
    """What the band of an apron does to the shirt under it (`trunk`, on who stands): at the band it is drawn in by `pinch` metres, and under it the tail lies close on what is worn below. Hanging free there
    it held the apron off like a barrel, and came out beside it in scraps. Gives its weights: in front the tail goes with the thighs as the apron over it does, or its hem came through that at every step."""
    heights = np.arange(trunk.points[np.isfinite(trunk.points[:, 2]), 2].min() - 0.016, top + 0.090, 0.006)
    own = rounds(trunk, origin, axes, heights)
    under = rounds(below, origin, axes, heights) + 0.0022
    much = eased((top + 0.004 - heights) / 0.030)[:, None]
    # (Over the edge of the trousers nothing lies under the tail: there it goes on straight up from that edge.)
    for row in range(1, len(heights)):
        under[row] = np.where(np.isfinite(under[row]), under[row], under[row - 1])
    inward = np.where(np.isfinite(own) & np.isfinite(under), np.maximum(own - under, 0), 0) * much
    tied = pinch * np.exp(-0.5 * ((heights - top - 0.004) / 0.022) ** 2)[:, None]
    move = Rounds(origin, axes, heights, softened(np.maximum(inward, tied * np.ones_like(inward)), 6.0, 1.5))
    some = np.flatnonzero(np.isfinite(trunk.points).all(axis=1) & (trunk.points[:, 2] < heights[-1] - 0.006))
    # (Of the sleeves nothing: a cuff may hang as low as the band.)
    sleeves = [piece.grid.ravel() for name, piece in cloth.pieces.items() if name.split(" ")[0] in ("left", "right", "cuff")]
    some = np.setdiff1d(some, np.concatenate(sleeves)) if sleeves else some
    places = trunk.points[some]
    aside = (places - origin) - ((places - origin) @ axes[2])[:, None] * axes[2]
    new = places - move.far(move.height(places), move.angle(places))[:, None] * unit(aside)
    trunk.points[some] = new
    left = eased(0.5 + 1.1 * new[:, 0] / hip[0])
    both = np.zeros((len(some), hung.shape[1]))
    both[:, list(look.bones).index("LeftUpLeg")], both[:, list(look.bones).index("RightUpLeg")] = left, 1 - left
    ahead = np.cos(move.angle(places))
    share = (0.96 * eased((top - 0.012 - new[:, 2]) / 0.100) * eased((ahead + 0.35) / 0.45))[:, None]
    hung = hung.copy()
    hung[some] = strongest((1 - share) * hung[some] + share * both)
    cloth.at[some] = at_rest(new, hung[some], look)
    return hung


def pocket(cloth, around, top, rows, down, waves, turn, told, clear, told_tucked=False):
    """The pocket sewn on an apron (`told`: half as wide, how tall, how far under the band, metres): a second cloth on the first, open above, with a seam down its middle; its edge goes into the cloth under it."""
    half, tall, under = told
    radius = float(np.nanmean(around.at(np.full(3, top - under - tall / 2), np.linspace(-0.2, 0.2, 3), 0.0)[:, 1] - around.origin[1])) or 0.1
    aside = np.linspace(-1, 1, 19)
    angle = np.arctan(aside * half / abs(radius))
    high = np.array([-0.02, 0.0, 0.04, 0.10, 0.35, 0.65, 0.90, 0.97, 1.0, 1.0, 0.94])
    # How far it stands off the apron: nothing at its sides and below, a little more at its mouth, which goes in again behind its edge.
    off = np.array([-0.0015, 0.0010, 0.0024, 0.0028, 0.0032, 0.0040, 0.0056, 0.0078, 0.0076, 0.0030, 0.0008])
    sides = np.clip((1 - np.abs(aside)) / 0.07, 0, 1) ** 0.5
    seam = 1 - 0.75 * np.exp(-0.5 * (aside / 0.03) ** 2)
    base = lambda height: clear + np.interp(height, rows, (0.0120 if told_tucked else 0.0030) * down) + np.array([np.interp(height, rows, waves[:, k]) for k in range(waves.shape[1])])
    grid = cloth.piece("apron pocket", np.full((len(high), len(aside)), -1))
    for row, (share, out) in enumerate(zip(high, off)):
        height = top - under - tall * (1 - share)
        lies = np.interp(angle, turn, base(height))
        cloth.at[grid[row]] = around.at(np.full(len(aside), height), angle, lies + (out * seam + 0.0015) * sides - 0.0015)
    rolled(cloth, "apron pocket")


def between(table, rows, columns):
    """What a table says between its places, straight from one to the next; beyond its ends, what they say. (Blender has no scipy.)"""
    rows, columns = np.clip(rows, 0, table.shape[0] - 1), np.clip(columns, 0, table.shape[1] - 1)
    r, c = np.minimum(rows.astype(int), table.shape[0] - 2), np.minimum(columns.astype(int), table.shape[1] - 2)
    down, along = rows - r, columns - c
    return (1 - down) * ((1 - along) * table[r, c] + along * table[r, c + 1]) + down * ((1 - along) * table[r + 1, c] + along * table[r + 1, c + 1])


def shaded_apron(sheet, cloth, told, ink):
    """What makes one cloth look like three: the shade under the band and round the pocket, the hem turned up below, and the band sewn along both its edges."""
    part, uv = sheet.part("apron"), cloth.pieces["apron"].uv
    middle = uv.shape[1] // 2
    under = np.interp(part.u, *(uv[-1, ::1 if uv[-1, -1, 0] > uv[-1, 0, 0] else -1].T)) - 0.006 - part.v
    dark = 0.42 * np.exp(-np.maximum(under, 0) / 0.0055)
    if told.get("pocket"):
        half, tall, low = told["pocket"]
        aside, high = part.u - uv[-1, middle, 0], part.v - (uv[-1, middle, 1] - low - 0.5 * tall)
        off = np.hypot(np.maximum(np.abs(aside) - half, 0), np.maximum(np.abs(high) - 0.5 * tall, 0))
        dark = np.maximum(dark, np.where(high < 0, 0.40, 0.26) * np.exp(-off / 0.0045))
    sheet.colour[part.box] *= (1 - dark)[..., None].astype(np.float32)
    seam_on(sheet, part, uv[0] + (0.0, 0.017), 0.0014, 0.0030, 0.72 * ink + 0.06, 0.0046, 0.26)
    band, own = sheet.part("apron band"), cloth.pieces["apron band"].uv
    for share in (0.16, 0.84):
        seam_on(sheet, band, (1 - share) * own[1] + share * own[3], 0.0010, 0.0024, 0.72 * ink + 0.06, 0.0046, 0.20)


def paint_apron(sheet, cloth, how, colours):
    """The apron: plain cloth with a hem sewn all round, a pocket for the pad of who takes the orders."""
    ink, = said(colours, "apron")
    for name in ("apron", "apron band", "apron pocket"):
        if name in cloth.pieces:
            sheet.colour[sheet.part(name).box] = ink
    if "stripes" in how["apron"]:
        # A butcher's: narrow stripes that run down, on the cloth and on its pocket; the band is cut across them and has none.
        line, period, wide = how["apron"]["stripes"]
        for name in ("apron", "apron pocket"):
            if name in cloth.pieces:
                part = sheet.part(name)
                along = part.u - cloth.pieces[name].uv[0, cloth.pieces[name].uv.shape[1] // 2, 0]
                sheet.colour[part.box] = mixed(sheet.colour[part.box], np.array(line, np.float32) / 255, bands(along, period, wide, part.px))
    part, uv = sheet.part("apron"), cloth.pieces["apron"].uv
    if how["apron"].get("gathers"):
        # Its folds are told to the shade too: of one colour and lit from before, they were not seen.
        for name in ("apron", "apron pocket"):
            if name not in cloth.pieces:
                continue
            on, own = sheet.part(name), cloth.pieces[name].uv
            to = (on.u - own[:, own.shape[1] // 2, 0].mean() + uv[0, uv.shape[1] // 2, 0], on.v)
            if name != "apron":
                drop = uv[-1, uv.shape[1] // 2, 1] - how["apron"]["pocket"][2] - own[8, own.shape[1] // 2, 1]
                to = (to[0], on.v + drop)
            rows = np.interp(to[1], uv[:, uv.shape[1] // 2, 1], np.arange(len(uv)))
            columns = np.interp(to[0], uv[len(uv) // 2, :, 0], np.arange(uv.shape[1])) if uv[0, -1, 0] > uv[0, 0, 0] else np.interp(-to[0], -uv[len(uv) // 2, :, 0], np.arange(uv.shape[1]))
            sheet.relief[on.box] += (0.85 * between(cloth.falls, rows, columns)).astype(np.float32)
    ring = np.concatenate([uv[::-1, 0], uv[0, 1:], uv[1:, -1]])
    seam_on(sheet, part, ring, 0.0, 0.0022, 0.72 * ink + 0.06, 0.012, 0.0)
    if how["apron"].get("pleats"):
        shaded_apron(sheet, cloth, how["apron"], ink)
    if "apron pocket" in cloth.pieces:
        # Sewn on all round and down its middle, with a second row of stitches under its mouth.
        part, own = sheet.part("apron pocket"), cloth.pieces["apron pocket"].uv
        thread = 0.70 * ink + 0.22
        seam_on(sheet, part, np.concatenate([own[8:1:-1, 1], own[2, 1:-1], own[2:9, -2]]), 0.0010, 0.0022, thread, 0.0036, 0.20)
        seam_on(sheet, part, own[6], 0.0010, 0.0022, thread, 0.0036, 0.16)
        seam_on(sheet, part, own[1:9, own.shape[1] // 2], 0.0012, 0.0026, colour_deep=0.24)
        return
    middle, top = uv[-1, uv.shape[1] // 2]
    half, tall = 0.090, 0.120
    base = top - 0.060 - tall
    seam_on(sheet, part, np.array([(middle - half, base + tall), (middle - half, base), (middle + half, base), (middle + half, base + tall), (middle - half, base + tall)]), 0.0018, 0.0032, 0.72 * ink + 0.06, 0.0046, 0.34)
    seam_on(sheet, part, np.array([(middle, base), (middle, base + tall)]), 0.0012, 0.0026, colour_deep=0.24)


# ---- the words

COLOURS = ("trim", "sleeves", "side", "zip", "button", "lining", "apron", "cord", "shade")
KINDS = {word: SimpleNamespace(how=LAYERS[word], cut=layered, laid=True, sewn=OF[word].get("neck") == "high", colours=("cloth",), patterns={
    name: SimpleNamespace(paint=paint_layer, colours=names, may=COLOURS, rough=rough, hollow=0.16, back=0.4) for name, names in ALL_OVER.items()})
    for word, rough in (("jumper", 0.95), ("hoodie", 0.93), ("long_tee", 0.90), ("track_top", 0.62), ("raincoat", 0.60), ("whites", 0.86), ("scrubs", 0.86))}
# (Its gleam is painted, `toon_tops.gleaming`.)
KINDS["raincoat"].shine = 0
KINDS["hoodie"].colours = ("cloth", "cord")
