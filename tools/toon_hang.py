"""The folds that the skirt of a long coat falls in from the waist or from its belt (numpy only). They are modelled and not simulated: where each runs down is told by hand (`FOLDS`), who wears it says how
large each one is (`toon_sculpt.seed_of`), so that nobody's coat is that of the next. The threads of a coat as it is cut lie three centimetres apart, and a fold was lost between them: they are laid
in the net that `toon_finer` parts, twice as many round the body, and their hollows are told on the map as well.

Only a coat that `toon_outer.hangs_long` has hung (`cloth.hangs`) and that has a finer net is treated so."""
import numpy as np

import toon_finer
from toon_sculpt import seed_of
from toon_tailor import blurred, eased, larger, spread, standing

# Where round the body each fold runs down (degrees from the middle in front, how far aside it has gone at the hem), how much of a fold it is, how broad at the hem (degrees), and how far down it begins (share of the
# way from the waist to the hem). Two low ones in front, outside of the buttons: none where the two sides lie one over the other, nor on the slit behind.
FOLDS = ((40, 5, 0.8, 5.5, 0.10), (59, 5, 1.0, 6.0, 0.0), (80, 2, 0.7, 5.5, 0.25), (101, -3, 1.0, 6.0, 0.0), (123, 4, 0.8, 5.5, 0.15), (145, -3, 1.0, 6.0, 0.0),
         (-46, -4, 1.0, 6.0, 0.0), (-67, -4, 0.7, 5.5, 0.20), (-88, -2, 1.0, 6.0, 0.05), (-110, 3, 0.8, 5.5, 0.0), (-131, -4, 1.0, 6.0, 0.10), (-152, 3, 0.8, 5.5, 0.0),
         (25, 3, 0.50, 5.0, 0.15), (-28, -4, 0.60, 5.5, 0.05))
# How high a ridge stands over the hollows beside it at the hem (metres), and how much darker a hollow is for each metre it lies lower than what is about it.
HIGH, SHADE = 0.0300, 18.0
# How the net of such a coat is parted: also round the body.
PARTED = {**toon_finer.PARTED, "front": (2, 2), "back": (2, 2)}


def stands(at, hangs, seed):
    """How far out of its smooth round each place goes (metres), for places as one stands."""
    down = np.clip((hangs.top - at[..., 2]) / max(hangs.top - hangs.low, 0.05), 0, 1)
    turn = np.degrees(np.arctan2(at[..., 0], hangs.middle[1] - at[..., 1]))
    large, out = 0.65 + 0.7 * np.random.default_rng(seed).random(len(FOLDS)), np.zeros(down.shape)
    for (where, aside, share, broad, begins), own in zip(FOLDS, large):
        far = (turn - where - aside * down + 180) % 360 - 180
        wide = broad * (0.50 + 0.50 * down)
        # A ridge that is steeper on the one side, and beside it on both sides a hollow.
        ridge = np.exp(-0.5 * (far / (wide * np.where(far * aside > 0, 0.75, 1.15))) ** 2) - 0.45 * np.exp(-0.5 * (far / (1.9 * wide)) ** 2)
        out += own * share * ridge * eased((down - begins) / 0.75)
    return hangs.much * HIGH * out


def hung(cloth, follow, look, how):
    """The coat with its folds: the places it was cut with are moved, and those between them are told to lie on the folds and not midway."""
    hangs = cloth.hangs
    hangs.seed = seed_of(look, how)
    cloth.finer = toon_finer.parted(cloth, PARTED)
    names = [name for name in ("front", "back") if name in cloth.pieces]
    trunk = np.unique(cloth.triangles(*[name for name in cloth.pieces if name.split(" ")[0] not in ("left", "right", "belt", "buckle")]))
    hangs.stood = standing(cloth.at, follow, look)
    fine = toon_finer.parted_places(cloth, cloth.finer)
    there = {}
    for name in names:
        grid = cloth.pieces[name].grid
        ways = toon_finer.spread_out(np.where((grid >= 0)[..., None], follow[grid], np.nan), *cloth.finer[name])
        there[name] = moved(fine[name].reshape(-1, 3), ways.reshape(-1, ways.shape[-1]), look, hangs).reshape(fine[name].shape)
    cloth.at[trunk] = moved(cloth.at[trunk], follow[trunk], look, hangs)
    toon_finer.put_between(cloth, there)


def moved(at, follow, look, hangs):
    """Places at rest, each gone out as its fold wants it as one stands."""
    from toon_skirts import at_rest
    good = np.isfinite(at).all(axis=1) & np.isfinite(follow).all(axis=1)
    out = at.copy()
    stood = standing(at[good], follow[good], look)
    way = (stood - hangs.middle) * (1, 1, 0)
    stood = stood + stands(stood, hangs, hangs.seed)[:, None] * way / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
    out[good] = at_rest(stood, follow[good], look)
    return out


def told_on(sheet, cloth):
    """The hollows a breath darker and the ridges a breath paler, once the map is painted: lit from in front a fold is hardly seen."""
    drawn, there = spread(sheet, cloth.hangs.stood, names=("front", "back"))
    high = np.where(there, stands(drawn, cloth.hangs, cloth.hangs.seed), 0)
    high = larger(high)
    sheet.colour *= (1 + np.clip(SHADE * (high - blurred(high, 30)), -0.16, 0.08))[..., None].astype(np.float32)
