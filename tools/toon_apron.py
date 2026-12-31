"""The apron of a café, tied in front (numpy only): one cloth that hangs from a band drawn close round the hips, in folds that are modelled and not drawn. For the clothes step (`toon_layers.tied_over`), of
aprons whose measures have the word `pleats`: how deep their folds are, 1 for a stout linen.

Nothing is simulated. The cloth goes straight down from its band, or from what holds it off; under the band the string draws it into small gathers, no two alike, and out of some of these come its folds (`folds_of`),
narrow above and broad at the hem, of which some run out half way. Who wears it says where they are (`toon_sculpt.seed_of`): the same person always gets the same ones."""
from types import SimpleNamespace

import numpy as np

from toon_sculpt import seed_of
from toon_skirts import at_rest
from toon_tailor import ANGLES, UP, Rounds, bands, eased, filled, flattened, larger, mixed, near, no_less, rolled, rounds, seam_on, softened, spanned, spread, standing, strongest, turned_in, unit

# How many threads go across the cloth and round the band.
ACROSS, ROUND = 92, 96
# The band in section: how high (share of it) and how far off what it is tied on (metres).
BAND = ((0.02, 0.0002), (-0.05, 0.0018), (-0.04, 0.0040), (0.07, 0.0052), (0.50, 0.0047), (0.93, 0.0052), (1.04, 0.0040), (1.05, 0.0016), (0.96, 0.0002))
# How far the cloth stays off what is under it, how much more at its hem (the knee that goes ahead comes there), and how thick its hem is, metres.
CLEAR, AIR, HEM = 0.0105, 0.0105, 0.0056
# How far the edge of the trousers goes in under the shirt over the band (metres).
DRAWN_IN = 0.014


# ---- the folds

def folds_of(seed, half, long, much):
    """The folds of a cloth `half` as wide and `long` as it hangs (metres), and its gathers: of the ones (where, lean, bend, high, narrow, broad, which side is steep, from, to), of the others (where, lean, high, wide,
    how far down)."""
    chance = np.random.default_rng(seed)
    many = int(np.clip(round(2 * half / 0.080 + chance.uniform(-0.5, 0.5)), 5, 8))
    slot = 2 * half / many
    # Deep ones and shallow ones, never two of a size side by side; and every third of them runs out on the way.
    high = np.where(np.arange(many) % 2 == chance.integers(2), 1.0, 0.70) * chance.uniform(0.82, 1.18, many)
    to = np.full(many, 2.0)
    short = np.arange(chance.integers(1, 3), many - 1, 3)
    to[short] = chance.uniform(0.52, 0.80, len(short))
    start = np.zeros(many)
    start[chance.integers(1, many - 1)] = 0.16
    at = -half + slot * (np.arange(many) + 0.5 + chance.uniform(-0.26, 0.26, many))
    folds = [(at[k], 0.10 * at[k] + chance.uniform(-0.022, 0.022), chance.uniform(-0.014, 0.014), much * high[k], chance.uniform(0.0070, 0.0100), slot * chance.uniform(0.20, 0.29),
              chance.choice((-1, 1)) * chance.uniform(0.06, 0.22), start[k], to[k]) for k in range(many)]
    gathers, x = [], -half + 0.010
    while x < half - 0.008:
        gathers.append((x, chance.uniform(-0.10, 0.10), chance.uniform(0.0016, 0.0050), chance.uniform(0.0045, 0.0066), chance.uniform(0.026, 0.095)))
        x += chance.uniform(0.013, 0.026)
    fine = [(chance.uniform(-half, half), chance.uniform(-0.18, 0.18), chance.uniform(0.0003, 0.0009), chance.uniform(0.0016, 0.0028), chance.uniform(0.012, 0.045)) for _ in range(int(70 * half / 0.25))]
    return SimpleNamespace(folds=folds, gathers=gathers, fine=fine, long=long)


def falls(told, x, down):
    """How far the folds stand out at places `x` aside and `down` metres under the band."""
    down = np.maximum(down, 0)
    share, out = np.clip(down / told.long, 0, 1.1), np.zeros(np.broadcast(x, down).shape)
    for at, lean, bend, high, narrow, broad, steep, start, to in told.folds:
        t = np.clip((share - start) / (1 - start), 0, None)
        off = x - at - lean * share - bend * np.sin(np.pi * share)
        wide = (narrow + (broad - narrow) * eased(t) ** 0.8) * (1 + steep * np.tanh(off / 0.008))
        # (One with a round back, and beside it a hollow.)
        form = np.exp(-(off / wide) ** 2) - 0.30 * np.exp(-((np.abs(off) - 1.9 * wide) / (0.8 * wide)) ** 2)
        much = (0.20 + 0.80 * eased(t / 0.62)) if not start else eased(t / 0.55)
        out += high * much * (1 - 0.85 * eased((share - to + 0.30) / 0.34)) * form
    # (In a hollow it comes no nearer to the thigh than a little, or that came through on who sits.)
    out = np.where(out < 0, 0.0022 * np.tanh(out / 0.0022), out)
    return out + tucks(told.gathers, x, down)


def tucks(some, x, down):
    out = np.zeros(np.broadcast(x, down).shape)
    for at, lean, high, wide, far in some:
        out += high * np.exp(-((x - at - lean * down) / (wide * (1 + 7 * down))) ** 2) * np.exp(-(down / far) ** 1.6)
    return out


# ---- the cloth

def tied(cloth, m, how, hung, legs, follow, look):
    """The apron over a top (see `toon_layers.tied_over`, whose place this takes): its band, the cloth, its pocket and its bow. Gives the weights of the whole garment."""
    told, before, bones = how["apron"], len(cloth.at), list(look.bones)
    trunk = SimpleNamespace(points=standing(cloth.at, hung, look), triangles=cloth.triangles(*(name for name in cloth.pieces if name.split(" ")[0] not in ("left", "right", "cuff"))))
    below = SimpleNamespace(points=standing(legs.at, follow, look), triangles=legs.triangles())
    knee, hip = (standing(look.joints[word][None], np.eye(len(bones))[[bones.index(word)]], look)[0] for word in ("LeftLeg", "LeftUpLeg"))
    # Its band lies on the hem of the shirt, which looks put into the trousers then.
    top, wide = max(m.hem + told["up"], hip[2] + 0.020), told["band"]
    origin, axes = m.body.origin, m.body.axes
    heights = np.arange(top - 0.080, top + 0.110, 0.002)
    lowest, highest = lambda far: heights[np.isfinite(far).argmax(axis=0)], lambda far: heights[len(heights) - 1 - np.isfinite(far)[::-1].argmax(axis=0)]
    hem, edge = lowest(rounds(trunk, origin, axes, heights)), highest(rounds(below, origin, axes, heights))
    # A shirt that ends over the edge of the trousers, or at the sides over the band, is pulled down to them, and the band lies on both: there one saw the skin, or what is worn under it.
    bare = hem > edge - 0.006
    top = min(top, max(edge[bare].min() + 0.004, top - 0.020)) if bare.any() else top
    lack = np.clip(hem - np.minimum(np.where(bare, edge - 0.006, np.inf), top + 0.002), 0, 0.060)
    # (Of the sleeves nothing.)
    some = np.setdiff1d(np.arange(len(trunk.points)), np.concatenate([[-1], *(piece.grid.ravel() for name, piece in cloth.pieces.items() if name.split(" ")[0] in ("left", "right", "cuff"))]))
    if lack.any():
        pulled = Rounds(origin, axes, heights[:2], np.tile(no_less(no_less(lack)), (2, 1)))
        places = trunk.points[some]
        trunk.points[some, 2] -= pulled.far(np.full(len(some), heights[0]), pulled.angle(places)) * eased((top + 0.110 - places[:, 2]) / 0.110)
    # Its tail is put into the trousers, as far as these go up: behind, where no apron is, it hung out under the band like a rag.
    if np.isfinite(edge).all():
        ends = Rounds(origin, axes, heights[:2], np.tile(softened(np.minimum(edge - 0.007, top - 0.004)[None], 6.0, 0.0)[0], (2, 1)))
        places = trunk.points[some]
        with np.errstate(invalid="ignore"):
            end = ends.far(np.full(len(some), heights[0]), ends.angle(np.nan_to_num(places)))
            trunk.points[some, 2] = np.where(places[:, 2] < end, end - 0.004 * np.tanh((end - places[:, 2]) / 0.030), places[:, 2])
    # The skin counts too, where it is that of the trunk.
    own = [number for number, bone in enumerate(bones) if bone.startswith(("Hips", "Spine", "LeftUpLeg", "RightUpLeg"))]
    skin = look.skin.triangles[(look.skin.weights[:, own].sum(axis=1) > 0.9)[look.skin.triangles].all(axis=1)]
    below = SimpleNamespace(points=np.concatenate([below.points, standing(look.skin.points, look.skin.weights, look)]), triangles=np.concatenate([below.triangles, skin + len(below.points)]))
    # The edge of the trousers, which goes up under the shirt over the band, is drawn in there: at every step it goes with the thighs, and came out through the shirt as a dark line over the band.
    stood, edged = standing(legs.at, follow, look), np.unique(legs.triangles())
    edged = edged[stood[edged, 2] > top + 0.012]
    away = (stood[edged] - origin) - ((stood[edged] - origin) @ axes[2])[:, None] * axes[2]
    legs.at[edged] = at_rest(stood[edged] - DRAWN_IN * eased((stood[edged, 2] - top - 0.012) / 0.024)[:, None] * unit(away), follow[edged], look)
    low, base = top - told["long"] * (top - knee[2]), top - 0.010
    hung = drawn_under(cloth, trunk, below, hung, look, origin, axes, top, told["pinch"], hip)
    heights = np.arange(low - 0.036, top + 0.070, 0.006)
    met = np.fmax.reduce([rounds(trunk, origin, axes, heights), rounds(below, origin, axes, heights)])
    met[~np.isfinite(met).any(axis=1)] = np.nanmean(met)
    met = filled(met)
    # The band is drawn tight: it lies on the hips all round, and goes straight over a hollow only where that is shallow.
    close = softened(met, 14.0, 1.6)
    most = np.stack([met[:-2], met[1:-1], met[2:]]).max(axis=0)
    close = np.maximum(np.minimum(softened(spanned(met), 14.0, 1.6), close + 0.004), np.concatenate([met[:1], most, met[-1:]]) + 0.0006)
    belted = Rounds(origin, axes, heights, close)
    # (What is there is pressed in, and a button it touches as a whole: that came through the band at every step.)
    height, angle = belted.height(trunk.points), belted.angle(trunk.points)
    beneath = np.flatnonzero(np.isfinite(trunk.points).all(axis=1) & (height > base - 0.004) & (height < base + 1.02 * wide) & np.isin(np.arange(len(trunk.points)), trunk.triangles))
    pressed = belted.at(height[beneath], angle[beneath], -0.0005)
    far = np.linalg.norm(trunk.points[beneath] - origin - height[beneath, None] * axes[2], axis=1) > belted.far(height[beneath], angle[beneath]) - 0.0005
    trunk.points[beneath[far]] = pressed[far]
    cloth.at[beneath[far]] = at_rest(pressed[far], hung[beneath[far]], look)
    for piece in cloth.pieces.values():
        some = np.unique(piece.grid[piece.grid >= 0])
        if len(some) and np.isfinite(trunk.points[some]).all() and np.ptp(trunk.points[some], axis=0).max() < 0.022 and np.isin(some, beneath).any():
            trunk.points[some] = belted.at(height[some], angle[some], -0.0040)
            cloth.at[some] = at_rest(trunk.points[some], hung[some], look)
    # From there the cloth falls: in front it comes back to the thighs little by little, and at the sides, where it is the outline, it goes in with the hips. Straight down from the widest place it stood like a barrel.
    hang, over = close.copy(), softened(spanned(met), 9.0, 2.0)
    ahead = 1.0 + 0.6 * np.abs(np.sin(ANGLES)) ** 2
    air = CLEAR + AIR * np.clip((top - heights) / (top - low), 0, 1)
    for row in range(int(np.searchsorted(heights, base)) - 1, -1, -1):
        fresh = eased((base - heights[row]) / 0.024)
        # (At the sides it lies nearer: there every finger of air is outline, and it stood out under the band like a barrel.)
        hang[row] = np.maximum(np.maximum(over[row], met[row]) + 0.0012 + (air[row] - 0.0012) * fresh * (1 - 0.65 * np.abs(np.sin(ANGLES)) ** 3), hang[row + 1] - 0.16 * ahead * (heights[row + 1] - heights[row]))
    under = heights < base
    hang[under] = np.maximum(softened(hang, 12.0, 2.0)[under], hang[under] - 0.0010)
    around = Rounds(origin, axes, heights, hang)
    half = np.radians(told["half"])
    turn = np.linspace(-half, half, ACROSS + 1)
    middle = base + 0.5 * wide
    line = belted.at(np.full(ACROSS + 1, middle), turn, 0.005)
    aside = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    aside -= aside[ACROSS // 2]
    long = base - low
    folds = folds_of(seed_of(look, how), 0.5 * (aside[-1] - aside[0]), long, told["folds"] * told["pleats"])
    # Threads lie close under the band, where the gathers are, and at the hem.
    down = np.concatenate([[long, long - 0.007], np.linspace(long - 0.018, 0.052, 19), np.linspace(0.044, 0.012, 5), [0.006, 0.0, -0.008]])
    share = np.clip(down / long, 0, 1)
    pocket = told.get("pocket")

    def waves(x, down):
        """The folds at a place: what a pocket is sewn on lies flatter, and they are no knobs on the outline."""
        flat = 0.0
        if pocket:
            flat = 0.62 * eased((pocket[0] + 0.030 - np.abs(x)) / 0.045) * eased((down - pocket[2] + 0.045) / 0.050) * eased((pocket[2] + pocket[1] + 0.055 - down) / 0.090)
        return falls(folds, x, down) * eased((down + 0.002) / 0.014) * (1 - flat) * (1 - 0.80 * eased((np.abs(x) / aside[-1] - 0.52) / 0.30))

    fallen = waves(aside[None], down[:, None])
    # The hem follows the folds: it hangs lower where one comes out, goes up to the sides, where its corners are cut round, and is nowhere quite level.
    chance = np.random.default_rng(seed_of(look, how) + 7).uniform(0, 2 * np.pi, 3)
    slow = 0.0032 * np.sin(2 * np.pi * aside / 0.31 + chance[0]) + 0.0018 * np.sin(2 * np.pi * aside / 0.127 + chance[1])
    up = told["round"] * long * np.abs(turn / half) ** 5 - 0.25 * (fallen[0] - np.median(fallen[0])) + 0.6 * slow
    high = base - down[:, None] + up[None] * share[:, None] ** 3
    lies = np.where(down[:, None] < 0.001, 0.0010, 0.0) + fallen
    grid = cloth.piece("apron", np.full(lies.shape, -1))
    cloth.at[grid] = around.at(high, turn[None], lies)

    def on(x, z, off):
        """Places on the apron as it hangs, or on its band: `x` aside of the middle, `z` high, `off` it (metres)."""
        x, z, off = np.broadcast_arrays(*(np.asarray(some, float) for some in (x, z, off)))
        angle = np.interp(x, aside, turn)
        cloth_ = around.far(z, angle) + waves(x, base - z) * (z < base)
        band = belted.far(z, angle) + 0.0052 * eased((z - base + 0.012) / 0.012) * eased((base + wide + 0.012 - z) / 0.012)
        return around.at(z, angle, np.maximum(cloth_, band) - around.far(z, angle) + off)

    turned_in(cloth, "apron hem", np.concatenate([grid[-1:0:-1, 0], grid[0], grid[1:, -1]]), np.concatenate([grid[-1:0:-1, 1], [grid[1, 1]], grid[1, 1:-1], [grid[1, -2]], grid[1:, -2]]), HEM, 0.010)
    cloth.plain["apron hem"] = "apron"
    # Its wrong side: from behind one looks at it beside the legs. (Every thread that runs down: a longer step cut through the folds.)
    wall = grid[np.unique(np.r_[1, 2:len(grid) - 1:3, len(grid) - 1])][:, ::-1]
    lining = cloth.piece("apron inside", np.full(wall.shape, -1))
    cloth.at[lining] = cloth.at[wall] - 0.0036 * cloth.normals("apron")[wall]
    cloth.hidden.add("apron inside")
    cloth.plain["apron inside"] = "apron"
    # The band, once round, over the edge of that.
    belt = np.full((len(BAND), ROUND + 1), -1)
    belt[:, :-1] = cloth.piece("apron band", belt[:, :-1])
    belt[:, -1] = belt[:, 0]
    cloth.piece("apron band", belt)
    for row, (part, off) in enumerate(BAND):
        cloth.at[belt[row, :-1]] = belted.at(np.full(ROUND, base + part * wide), np.linspace(-np.pi, np.pi, ROUND + 1)[:-1], off)
    if pocket:
        pocketed(cloth, on, base, pocket)
    bowed(cloth, on, middle, told["bow"])
    flattened(cloth, ("apron",), {"apron": UP}, grid[0], {"apron": ACROSS // 2})
    rolled(cloth, "apron band")
    # What the painter asks: where on the cloth each place of it is, and how far it stands out there.
    places = np.zeros((len(cloth.at), 3))
    places[grid] = np.stack(np.broadcast_arrays(aside[None], down[:, None], fallen), axis=-1)
    cloth.apron = SimpleNamespace(folds=folds, places=places)
    # How it goes: the band as the cloth it is tied on, the rest more and more as the thighs, each side with its own and what hangs between them evenly with both.
    mine = np.arange(before, len(cloth.at))
    at = np.where(np.isfinite(cloth.at[mine]), cloth.at[mine], cloth.at[grid[0, 0]])
    triangle, shares, _ = near(at, trunk)
    own = (shares[:, :, None] * hung[trunk.triangles[triangle]]).sum(axis=1)
    left = eased(0.5 + 1.1 * at[:, 0] / hip[0])
    both = np.zeros(own.shape)
    both[:, bones.index("LeftUpLeg")], both[:, bones.index("RightUpLeg")] = left, 1 - left
    go = np.where(np.isin(mine, belt), 0.0, 0.96 * eased((top - 0.012 - at[:, 2]) / 0.100))[:, None]
    follow = np.concatenate([hung, strongest((1 - go) * own + go * both)])
    cloth.at[mine] = at_rest(at, follow[mine], look)
    return follow


def drawn_under(cloth, trunk, below, hung, look, origin, axes, top, pinch, hip):
    """What the band of an apron does to the shirt under it (`trunk`, on who stands): at the band it is drawn in by `pinch` metres, and under it the tail lies close on what is worn below. Hanging free there
    it held the apron off like a barrel, and came out beside it in scraps. Gives its weights: in front the tail goes with the thighs as the apron over it does, or its hem came through that at every step."""
    heights = np.arange(trunk.points[np.isfinite(trunk.points[:, 2]), 2].min() - 0.016, top + 0.090, 0.006)
    own = rounds(trunk, origin, axes, heights)
    under = rounds(below, origin, axes, heights) + 0.0036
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
    # (The folds of trousers stand out of that evened round, and their edge or the hip may stand out of the shirt: over them it stays, or they came through.)
    least, round_ = Rounds(origin, axes, heights, np.where(np.isfinite(under), under, 0) * (np.isfinite(own) & (own > under - 0.024))), move.angle(new)
    lack = least.far(move.height(new), round_) - np.linalg.norm((new - origin) - ((new - origin) @ axes[2])[:, None] * axes[2], axis=1)
    new = new + (np.clip(lack, 0, 0.022) * eased((top + 0.075 - move.height(new)) / 0.025))[:, None] * unit(aside)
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


def pocketed(cloth, on, base, told):
    """The pocket (`told`: half as wide, how tall, how far under the band, metres): a second cloth sewn on at three sides. Its mouth sags between its corners and stands off, and it is a little full below."""
    half, tall, under = told
    aside = np.sin(np.linspace(-1, 1, 23) * np.pi / 2 * 0.90) / np.sin(np.pi / 2 * 0.90)
    # Up it, 0 its lower edge, 1 its mouth; over that the hem of the mouth goes in again and down behind it.
    high = np.array([-0.015, 0.0, 0.035, 0.09, 0.20, 0.34, 0.50, 0.66, 0.80, 0.90, 0.97, 1.0, 1.0, 0.97, 0.86])
    off = np.array([-0.0020, 0.0012, 0.0036, 0.0052, 0.0064, 0.0064, 0.0062, 0.0070, 0.0088, 0.0104, 0.0116, 0.0112, 0.0084, 0.0066, 0.0020])
    grid = cloth.piece("apron pocket", np.full((len(high), len(aside)), -1))
    sides = np.clip((1 - np.abs(aside)) / 0.10, 0, 1) ** 0.5
    # (Sewn through down its middle: a place for the pad and one for the pen.)
    seam = 1 - 0.62 * np.exp(-0.5 * ((aside - 0.30) / 0.035) ** 2) * np.interp(np.arange(len(high)), (0, 9, 12), (1, 0.75, 0.55))[:, None]
    sag = -0.0085 * (1 - aside ** 2) * np.clip(high, 0, 1)[:, None] ** 4
    round_ = 0.006 * np.abs(aside) ** 8 * (1 - np.clip(high, 0, 1)[:, None]) ** 6
    x = half * aside[None] * (1 - 0.025 * np.clip(high, 0, 1)[:, None])
    cloth.at[grid] = on(x, base - under - tall * (1 - high[:, None]) + sag + round_, (off[:, None] * seam + 0.0020) * sides - 0.0020)
    rolled(cloth, "apron pocket")


def bowed(cloth, on, middle, aside):
    """The bow, `aside` of the middle, of the band's own ribbon: a knot, two loops one looks into and two ends that fall on the cloth, each its own way."""
    place = lambda at: on(1.32 * at[..., 0] - aside, middle + 1.32 * at[..., 1], 1.25 * at[..., 2])
    along = np.linspace(0, 1, 23)
    for name, side, long, falls_, opens in (("string one", -1, 0.060, 0.32, 0.0190), ("string two", 1, 0.053, 0.10, 0.0170)):
        # Out from the knot over the top, round at the end and back below, nearer to the cloth; it is turned so that one sees its back and a little of its hollow.
        out, up = long * np.sin(np.pi * along) ** 0.85, opens * np.sin(2 * np.pi * along) * np.sin(np.pi * along) ** 0.35
        one, turn = np.array([side * np.cos(falls_), -np.sin(falls_), 0.0]), 0.95
        two = np.array([side * np.sin(falls_) * np.cos(turn), np.cos(falls_) * np.cos(turn), np.sin(turn)])
        line = out[:, None] * one + up[:, None] * two + (0, 0, 0.0150) + np.outer(np.sin(np.pi * along) ** 2, (0, -0.002, 0.0035))
        wide = 0.0044 + 0.0082 * np.sin(np.pi * along) ** 0.8
        # (So that its first side is the one that looks away from its hollow.)
        way = np.cross(one, two)
        way = way if np.dot(np.cross(line[6] - line[5], way), line[5] - line.mean(axis=0)) > 0 else -way
        ribboned(cloth, name, place, line, way, wide, 0.0011, inner="shade")
    share = np.linspace(0, 1, 13)
    for name, side, long, twist in (("string end one", -1, 0.082, 0.5), ("string end two", 1, 0.066, -0.4)):
        line = np.stack([side * (0.002 + 0.021 * share ** 0.75) + 0.0022 * np.sin(5.5 * share + side), -0.004 - long * share, 0.0095 - 0.0052 * share ** 0.6 + 0.0022 * np.sin(6 * share + 1.5 * side)], axis=1)
        way = np.stack([np.cos(twist * np.sin(4 * share)), 0.30 * side * share, np.sin(twist * np.sin(4 * share)) * 0.5], axis=1)
        # (Cut aslant below.)
        ribboned(cloth, name, place, line, way, 0.0044 + 0.0052 * share ** 0.7, 0.0010, slant=0.005 * side)
    # The knot: a turn of the ribbon, drawn in at both sides, with two creases across.
    rows, columns = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(-1, 1, 11), indexing="ij")
    full = np.sqrt(np.clip(1 - 0.62 * rows ** 4 - 0.38 * columns ** 4, 0, 1)) * (1 - np.maximum(np.abs(rows), np.abs(columns)) ** 10)
    creases = 1 - 0.13 * np.exp(-((columns - 0.32 - 0.12 * rows) / 0.13) ** 2) - 0.10 * np.exp(-((columns + 0.40 - 0.16 * rows) / 0.12) ** 2)
    at = np.stack([0.0092 * columns * (1 - 0.16 * (1 - rows ** 2)) + 0.0012 * rows, 0.0118 * rows * (1 - 0.14 * columns ** 2), -0.0010 + 0.0260 * full * creases], axis=-1)
    grid = cloth.piece("string knot", np.full(at.shape[:2], -1))
    cloth.at[grid] = place(at)
    cloth.hidden.add("string knot")
    cloth.plain["string knot"] = "cord"


def ribboned(cloth, name, place, line, way, half, thick, inner=None, slant=0.0):
    """A ribbon along a line (n x 3: aside, up, off), `half` as wide each way of `way` and `thick` each way of its middle, closed all round; `inner`: the colour of the side that looks back, if it has its own.
    `slant`: by how much its last end is cut."""
    along, way = unit(np.gradient(line, axis=0)), np.broadcast_to(np.asarray(way, float), line.shape)
    way = unit(way - (way * along).sum(axis=1)[:, None] * along)
    out = np.cross(along, way)
    # A little hollow, as what is folded and pressed; thick at its edges too, where it is sewn.
    across = np.array([-1.0, -0.94, -0.5, 0.0, 0.5, 0.94, 1.0])
    over = thick * np.array([0.0, 1.0, 0.9, 0.75, 0.9, 1.0, 0.0])
    ring = np.concatenate([np.stack([across, over], axis=1), np.stack([across[-2:0:-1], -over[-2:0:-1]], axis=1), [[-1.0, 0.0]]])
    at = line[:, None] + (half[:, None] * ring[None, :, 0])[..., None] * way[:, None] + ring[None, :, 1, None] * out[:, None]
    if slant:
        at[-3:] += (np.array([0.2, 0.6, 1.0])[:, None] * slant * ring[None, :, 0])[..., None] * along[-3:, None]
    flat = lambda end: line[end] + (half[end] * ring[:, 0])[:, None] * way[end] + (slant * ring[:, 0])[:, None] * along[end] * (end == -1)
    at = np.concatenate([flat(0)[None], at, flat(-1)[None]])
    # Its faces look away from its line.
    turned = np.dot(np.cross(at[1, 3] - at[1, 2], at[2, 2] - at[1, 2]), out[0]) < 0
    grid = np.full(at.shape[:2], -1)
    grid[:, :-1] = cloth.piece(name, grid[:, :-1])
    grid[:, -1] = grid[:, 0]
    cloth.at[grid] = place(at)
    faces = grid[:, ::-1] if turned else grid
    del cloth.pieces[name]
    # (Of the round the first seven are its one side.)
    parts = [(name, faces, "cord")]
    if inner:
        one, two = (faces[:, -7:], faces[:, :-6]) if turned else (faces[:, :7], faces[:, 6:])
        parts = [(name, one, "cord"), (name.replace("string", "string hollow"), two, inner)]
    for word, some, colour in parts:
        cloth.piece(word, some)
        cloth.hidden.add(word)
        cloth.plain[word] = colour


# ---- the paint

def painted(sheet, cloth, told, ink):
    """Plain cloth, or a butcher's stripes; what the threads of the mesh cannot hold of its gathers, the shade of its folds, under the band and round the pocket, and the hems and seams."""
    for name in ("apron", "apron band", "apron pocket"):
        if name in cloth.pieces:
            sheet.colour[sheet.part(name).box] = ink
    if "stripes" in told:
        # Narrow ones that run down, on the cloth and on its pocket; the band is cut across them and has none.
        line, period, wide = told["stripes"]
        for name in ("apron", "apron pocket"):
            if name in cloth.pieces:
                part = sheet.part(name)
                along = part.u - cloth.pieces[name].uv[0, cloth.pieces[name].uv.shape[1] // 2, 0]
                sheet.colour[part.box] = mixed(sheet.colour[part.box], np.array(line, np.float32) / 255, bands(along, period, wide, part.px))
    part, uv = sheet.part("apron"), cloth.pieces["apron"].uv
    if told.get("flowers"):
        # Stitched ones along the hem and thinly over it, as on the Sunday aprons of the fishing towns.
        from toon_scarves import flowered
        across, up = np.broadcast_arrays(part.u - uv[..., 0].min(), part.v - uv[..., 1].min())
        sheet.colour[part.box] = flowered(np.array(sheet.colour[part.box], np.float32), across, up, told["flowers"])
    # (The body of the garment may have got more places since.)
    known = np.zeros((len(cloth.at), 3))
    known[:len(cloth.apron.places)] = cloth.apron.places
    aside, down, out = (larger(layer)[part.box].astype(float) for layer in np.moveaxis(spread(sheet, known, names=("apron",))[0], -1, 0))
    fine = tucks(cloth.apron.folds.fine, aside, np.maximum(down, 0))
    sheet.bump[part.box] += fine.astype(np.float32)
    sheet.relief[part.box] += (0.75 * out + fine).astype(np.float32)
    # The shade under the band, and round the pocket.
    dark = 0.40 * np.exp(-np.maximum(down - 0.001, 0) / 0.0060)
    if "pocket" in told:
        half, tall, under = told["pocket"]
        beside = np.hypot(np.maximum(np.abs(aside) - half, 0), np.maximum(np.abs(down - under - 0.5 * tall) - 0.5 * tall, 0))
        dark = np.maximum(dark, np.where(down > under + 0.5 * tall, 0.38, 0.24) * np.exp(-beside / 0.0050))
        inside = eased((down - under) / 0.004) * eased((under + 0.016 - down) / 0.006) * (np.abs(aside) < half)
        dark = np.maximum(dark, 0.62 * inside)
    sheet.colour[part.box] *= (1 - dark)[..., None].astype(np.float32)
    thread, ring = 0.72 * ink + 0.06, np.concatenate([uv[::-1, 0], uv[0, 1:], uv[1:, -1]])
    # The hem, turned up a finger wide and sewn: a little puffed between its seam and its edge.
    seam_on(sheet, part, uv[0] + (0.0, 0.016), 0.0014, 0.0030, thread, 0.0040, 0.20)
    seam_on(sheet, part, ring, 0.0, 0.0022, None, 0.0, 0.06)
    band, own = sheet.part("apron band"), cloth.pieces["apron band"].uv
    for one, two, share in ((3, 4, 0.30), (4, 5, 0.70)):
        seam_on(sheet, band, (1 - share) * own[one] + share * own[two], 0.0010, 0.0024, thread, 0.0036, 0.18)
    if "apron pocket" in cloth.pieces:
        part, own = sheet.part("apron pocket"), cloth.pieces["apron pocket"].uv
        seam_on(sheet, part, np.concatenate([own[11:1:-1, 1], own[2, 1:-1], own[2:12, -2]]), 0.0010, 0.0022, 0.70 * ink + 0.16, 0.0030, 0.18)
        seam_on(sheet, part, own[9], 0.0012, 0.0026, 0.70 * ink + 0.16, 0.0036, 0.16)
        seam_on(sheet, part, own[1:12, 15], 0.0010, 0.0026, colour_deep=0.22)
