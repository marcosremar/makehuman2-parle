"""
    License information: data/licenses/makehuman_license.txt

    What is worn in the street of a big city when it is cool, for the clothes step (`toon_clothes`): a quilted jacket, a jacket of leather, one of denim, a bomber with its sleeves in another
    colour, a long coat of wool and a trench coat with its belt. A scarf goes over any of them (`toon_scarves`). On the library `toon_tailor`. Numpy alone.

    Two ways of cutting. The short jackets (`short`) are the trunk of `toon_layers`: closed in front by a zip or by buttons, with a band of ribs or a collar that is turned down. The coats and the jacket of
    leather (`tailored`) are the open jacket of `toon_jackets`, with its lapels, over a jumper with a polo neck, and get here what makes them what they are: the belt, the tabs on the
    shoulders, the zip that runs aslant, two rows of buttons.

    Everything that stands off the cloth is a piece of its own (`toon_prints.sewn_on`), everything that only shows is painted along the threads of the grids, so it sits right on every body.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_jackets  # noqa: E402
import toon_slack  # noqa: E402
import toon_layers  # noqa: E402
import toon_legs  # noqa: E402
from toon_prints import on_the_breast, sewn_on, upon  # noqa: E402
from toon_skirts import at_rest  # noqa: E402
from toon_tailor import (  # noqa: E402
    ANGLES, blurred,
    UP, Rounds, alike, axes_of, cover, dot, eased, far_from, filled, met_from_the_front, mixed, mottled, near, normals_of, off_skin, ridge, rolled, rounds, seam_on, softened, spanned, standing, stitched, strongest, turned_in, unit)
from toon_tops import ALL_OVER, BAND_LIT, ELBOW_FOLDS, LONG_CREASES, TOPS, banded, button_at, cut_top, ends_of, into_the_armholes, lay_top, level_for, long_sleeves, measured, off_arm, over_all_skin, pressed, pulls, said, settled, taken_in, without_arms  # noqa: E402

# The measures of the short ones, as in `toon_layers.OF`. `quilts`: (how many rows of the grid one of them is high, how far it stands out in metres), `leaf_of`: the collar that is turned down (how broad behind
# and in front), `chest`: the pockets on the breast as (from the middle, share of the way up, half as wide as they are, how deep, how deep the flap is), `welts`: the slits for the hands (from the middle, share of
# the way up, how long, how much they lean).
SHORT = {
    "puffer": dict(fabric="smooth", over=0.0060, thick=0.0100, folded=0.016, cuff=0.020, fuller=0.0, closes="zip", neck="high", band=0.046, band_up=-0.006, inside=0.25, soft=0.25, low=24, quilts=(4, 0.0155), slim=0.0260, close=0.0110,
                   sleeve_rows=26, band_profile=((0.02, 0.0050), (0.16, 0.0125), (0.40, 0.0150), (0.52, 0.0110), (0.64, 0.0145), (0.86, 0.0125), (1.0, 0.0080), (0.98, 0.0030), (0.74, 0.0010), (0.50, -0.0018)), further=0.020),
    "bomber": dict(fabric="twill", over=0.0045, thick=0.0060, folded=0.016, ribbed=0.046, drawn_in=(0.0060, 0.0065), rib=0.0056, closes="studs", neck="high", seen=0.036, band=0.026, band_up=-0.004, inside=0.25, soft=0.9, slim=0.0220, close=0.0090,
                   band_profile=toon_layers.COLLAR, welts=(0.62, 0.26, 0.110, 0.34)),
    "denim_jacket": dict(fabric="poplin", over=0.0035, thick=0.0062, folded=0.014, cuff=0.044, fuller=0.0050, closes="buttons", neck="high", seen=0.030, band=0.020, band_up=-0.006, inside=0.25, soft=0.7, slim=0.0200, close=0.0085, further=-0.004,
                         waisted=0.038, square=0.0210, pads=(0.0050, 0.0080), head=0.0024, chest=(0.47, 0.70, 0.046, 0.088, 0.034), leaf_of=(0.042, 0.074)),
}


def of_a_tee(kind, sex):
    own = dict(SHORT[kind])
    if sex == "female" and "chest" in own:
        # (Smaller, and nearer to the buttons: over a bust those of a man went round to the side, drawn out, and a corner stood off in the air.)
        own["chest"] = (0.40, 0.72, 0.035, 0.070, 0.027)
    return {**{word: value for word, value in TOPS["tee"][sex].items() if word != "sleeve_long"}, **toon_layers.SLEEVE, **own}


# The long ones, on the coat of `toon_jackets`. `belt`: how high it is and how broad; `tabs` on the shoulders; `zip`: aslant over the front.
COAT = toon_jackets.A_COAT
LONG = {
    "overcoat": {sex: {**COAT[sex], "under_hips": 0.225, "low": 20, "turn": 0.016, "closes": 0.70, "gap": ((0.70, -0.004), (0.24, -0.007), (0.0, -0.012)), "lapel": (0.064, 0.038, 0.046), "collar_wide": 0.042,
                       "aslant": ((0.70, 0.024), (0.0, 0.024)), "buttons": ((0.66, 0.0), (0.50, 0.0), (0.34, 0.0)), "button": 0.0158, "flaps": (0.62, 0.42, 0.056, 0.040), "flap_proud": 0.0060, "proud": 0.0052, "lapel_edge": 0.0038} for sex in COAT},
    "trench": {sex: {**COAT[sex], "fabric": "poplin", "under_hips": 0.205, "low": 20, "turn": 0.014, "closes": 0.88, "gap": ((0.88, -0.004), (0.24, -0.005), (0.0, -0.008)), "lapel": (0.066, 0.036, 0.046), "collar_wide": 0.044,
                     "buttons": ((0.84, 0.052), (0.84, -0.052), (0.52, 0.056), (0.52, -0.056), (0.30, 0.068), (0.30, -0.068)), "button": 0.0145, "flaps": None, "aslant": ((0.88, 0.072), (0.52, 0.078), (0.0, 0.080)), "belt": (0.680, 0.036), "tabs": True, "proud": 0.0050, "lapel_edge": 0.0034} for sex in COAT},
    "leather": {sex: {**COAT[sex], "under_hips": -0.032, "low": 14, "closes": 0.36, "gap": ((0.36, -0.004), (0.0, -0.004)), "aslant": ((0.36, 0.046), (0.0, 0.030)), "turn": 0.004, "lapel": (0.076, 0.036, 0.046), "collar_wide": 0.040, "over": 0.0065,
                      "buttons": (), "flaps": None, "welt": None, "thick": 0.0042, "zips": True, "hem_belt": (0.021, 0.026), "vent": None, "proud": 0.0050, "lapel_edge": 0.0036, "sleeve_buttons": None} for sex in COAT},
}


def worn_as(kind, cut, coat):
    """The cut of a T-shirt (`cut`) or of a coat (`coat`) for somebody's figure, as `toon_words.cut_of` gives them, as the cut of one of these."""
    if kind == "leather":
        return dict(coat)
    if kind in LONG:
        # It is as wide as the hips from there on, and falls straight to its hem.
        (ahead, _, behind), begins, _, over = coat["swing"]
        return {**coat, "swing": ((ahead + 0.006, 0.040, behind + 0.010), begins, -0.105, over), "taken": 0.30, "cone": 0.85}
    own = SHORT[kind]
    out = {word: value for word, value in cut.items() if word not in (*toon_layers.NOT_OF_A_TEE, "round")}
    out["lower"] = out.get("lower", 0.0) + own.get("further", 0.0) + (0.012 if own.get("ribbed") else 0.0)
    return out


# ---- the short ones

def ironed(cloth, look):
    """What the clothes step does to the sides of every top at its very end (`toon_clothes.off_the_arms`), done now: later it would take the quilts and the fall of a long coat out again."""
    import toon_clothes
    toon_clothes.evened_up(cloth.at, [cloth.pieces[name].grid for name in ("front", "back")], -np.inf, look.pit)
    cloth.evened = True


def quilted(cloth, m, how):
    """Every so many rows of the grid a seam all round, and between two of them the cloth full of down: farthest out half-way."""
    rows, high = how["quilts"]
    normals = cloth.normals("front", "back", "left", "right")
    much = np.zeros(len(cloth.at))
    for name in ("front", "back"):
        grid = cloth.pieces[name].grid
        for row in range(len(grid)):
            some = grid[row][grid[row] >= 0]
            # Towards the shoulders there is less down in it.
            much[some] = np.abs(np.sin(np.pi * row / rows)) ** 0.75 * (1 - 0.55 * eased((row / (len(grid) - 1) - 0.72) / 0.28))
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        for row in range(len(grid) - 1):
            much[grid[row]] = np.abs(np.sin(np.pi * row / rows)) ** 0.75 * (1 - 0.6 * eased((row / (len(grid) - 1) - 0.66) / 0.30))
    # No two places are as full: the down lies in lumps.
    x, y, z = np.nan_to_num(cloth.at).T
    much *= 1 + 0.16 * np.sin(x / 0.021 + 3.1 * np.sin(z / 0.043)) * np.cos(y / 0.027 + z / 0.031)
    cloth.at = np.where(np.isfinite(cloth.at), cloth.at + (high * much)[:, None] * np.nan_to_num(normals), cloth.at)


def leaf_on(cloth, m, how, outside):
    """A collar that is turned down over the band: from the fold on top of that out and down on the shoulders, broadest at its two points in front."""
    band = cloth.pieces["band"].grid
    ring = cloth.at[band[:, :-1]]
    crest = ring[ring[..., 2].mean(axis=1).argmax()]
    middle = crest.mean(axis=0)
    turn = np.arctan2(crest[:, 0] - middle[0], -(crest[:, 1] - middle[1])) % (2 * np.pi)
    order = np.argsort(turn)
    columns, begins = 34, np.radians(9)
    ask = begins + (2 * np.pi - 2 * begins) * np.linspace(0, 1, columns + 1)
    line = np.stack([np.interp(ask, turn[order], crest[order, axis], period=2 * np.pi) for axis in range(3)], axis=1)
    front = np.minimum(ask, 2 * np.pi - ask)
    behind, ahead = how["leaf_of"]
    wide = behind + (ahead - behind) * (1 - eased((front - begins) / np.radians(75)))
    # Its ends are cut aslant, from the neck out to the points: cut straight down it was a band with no points at all.
    aslant = 0.55 * (1 - eased((front - begins) / np.radians(65)))[:, None] * np.sign(np.pi - ask)[:, None] * np.array([1.0, 0, 0])
    way = unit((line - middle) * (1, 1, 0))
    # The point in front looks down and a little aside.
    drop = eased((front - begins) / np.radians(50))[:, None]
    grid = cloth.piece("leaf", np.full((7, columns + 1), -1))
    share = np.linspace(1, 0, 7)
    for row, s in enumerate(share):
        far = (s * wide)[:, None]
        at = line + 0.0022 * way + far * (way * (0.42 + 0.22 * drop) - np.array([0, 0, 1.0]) * (0.86 - 0.10 * drop) + aslant) + (0.0030 * np.sin(np.pi * min(s * 1.2, 1)) * np.array([0, 0, 1.0]))
        # Down to the jacket it lies on, and never in it. (As one cloth: each place lifted by itself, the collar was all lumps on a sloping shoulder. And more than once: over full
        # shoulders the points in front came out of the first time still half in the jacket.)
        for turn_ in range(5):
            triangle, shares, on_it = near(at, outside)
            normal = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
            off = ((at - on_it) * normal).sum(axis=1)
            gap = 0.0052 + 0.0012 * np.sin(np.pi * s)
            lift = np.where((off < gap) & (s > 0.10), gap - off, 0)[:, None] * normal
            if turn_ < 4:
                for _ in range(5):
                    wide_ = np.pad(lift, ((1, 1), (0, 0)), mode="edge")
                    lift = (wide_[:-2] + 2 * wide_[1:-1] + wide_[2:]) / 4
            at = at + lift
        cloth.at[grid[row]] = at
    cloth.pair(grid, grid[:, ::-1])
    outer = np.concatenate([grid[-1:0:-1, 0], grid[0], grid[1:, -1]])
    inner = np.concatenate([grid[-1:0:-1, 1], [grid[1, 1]], grid[1, 1:-1], [grid[1, -2]], grid[1:, -2]])
    turned_in(cloth, "leaf edge", outer, inner, 0.0034, 0.010)
    rolled(cloth, "leaf")
    mine = np.concatenate([grid.ravel(), cloth.pieces["leaf edge"].grid[:3].ravel()])
    goes_with(cloth, mine, outside)


def goes_with(cloth, mine, outside):
    """These places go in every pose as the cloth they lie on."""
    triangle, shares, _ = near(cloth.at[mine], outside)
    cloth.like.append((mine, outside.triangles[triangle], shares))


def down_the_front(cloth, m, how, outside, normals):
    """A flap down the middle with its buttons: of metal on denim, press studs on a bomber."""
    uv, middle = cloth.pieces["front"].uv, cloth.pieces["front"].uv.shape[1] // 2
    tip, place = uv[-1, middle, 1], uv[:, middle, 0]
    half = 0.0185
    up = np.concatenate([[0.0, 0.0010], np.linspace(0.02, tip - 0.02, 16), [tip - 0.0012, tip + 0.0004]])
    across = np.interp(up, uv[:, middle, 1], place)
    flat = np.stack(np.broadcast_arrays(across[:, None] + np.array([-half, -half + 0.0016, half - 0.0016, half])[None], up[:, None]), axis=-1)
    tall = np.zeros(flat.shape[:2])
    tall[1:-1, 1:3] = 0.0030
    sewn_on(cloth, "placket", "front", flat, tall, normals)
    top = outside.points[m.front[-1, middle]][2] - 0.022
    low = m.hem + how.get("ribbed", how.get("waisted", 0.03)) * 0.5
    for number, height in enumerate(np.linspace(top, low, 6)):
        button_at(cloth, f"button {number}", met_from_the_front(outside, np.array([0.0]), np.array([height]))[0], outside, 0.0094, 0.0030, sides=16, sewn=False)


def welt_lines(cloth, how):
    """Where the slits for the hands are on the map of the front, each from its lower end to its upper one."""
    uv = cloth.pieces["front"].uv
    middle, low = uv.shape[1] // 2, how["low"]
    aside, share, long, lean = how["welts"]
    wide = np.nanmax(np.abs(uv[low, how["under"]:-how["under"], 0] - uv[low, middle, 0]))
    height = share * uv[low, middle, 1]
    for side in (1, -1):
        base = np.array([np.interp(height, uv[:, middle, 1], uv[:, middle, 0]) + side * aside * wide, height + 0.02])
        yield side, base, base + np.array([-side * np.sin(lean), np.cos(lean)]) * long


def welts_on(cloth, m, how, normals):
    """The strip along each slit for the hands: folded cloth that stands up over the front, highest where the hand goes in."""
    for side, base, end in welt_lines(cloth, how):
        along, wide = (end - base) / np.linalg.norm(end - base), 0.0125
        out = np.array([along[1], -along[0]]) * side
        far, across = np.array([0.0, 0.03, 0.25, 0.5, 0.75, 0.97, 1.0]) * np.linalg.norm(end - base), np.array([-0.0008, 0.10 * wide, 0.90 * wide, wide + 0.0008])
        if side < 0:
            across = across[::-1]
        flat = base + far[:, None, None] * along + across[None, :, None] * out
        high = np.zeros(flat.shape[:2])
        high[1:-1, 1:3] = (0.0072, 0.0044) if side > 0 else (0.0044, 0.0072)
        sewn_on(cloth, "welt left" if side > 0 else "welt right", "front", flat, high, normals)


def stretched(cloth, name, at, half):
    """How much longer than on the map a piece is about the place `at` of it, across and up."""
    out = []
    for way in ((1, 0), (0, 1)):
        three, shares = upon(cloth, name, np.array([at - np.multiply(half, way), at, at + np.multiply(half, way)]))
        there = (shares[..., None] * cloth.at[three]).sum(axis=1)
        out.append(np.linalg.norm(np.diff(there, axis=0), axis=1).sum() / (2 * half))
    return np.array(out)


def on_the_chest(cloth, m, how, outside, normals):
    """The two pockets on the breast, each with a flap that ends in a point and a button. They are as large on everybody: laid on the map alone they were drawn wide over a bust."""
    aside, share, half, deep, flap = how["chest"]
    uv = cloth.pieces["front"].uv
    middle, low = uv.shape[1] // 2, how["low"]
    wide = np.nanmax(np.abs(uv[low, how["under"]:-how["under"], 0] - uv[low, middle, 0]))
    top = uv[low, middle, 1] * (share + 0.25)
    m.chest = []
    for name, side in (("chest left", 1), ("chest right", -1)):
        at = np.array([np.interp(top, uv[:, middle, 1], uv[:, middle, 0]) + side * aside * wide, top])
        real = 1 / np.clip(stretched(cloth, "front", at - (0, 0.4 * deep), 0.8 * half), 0.9, 1.8)
        across = np.array([-1.0, -0.95, -0.5, 0.0, 0.5, 0.95, 1.0])
        tip = 1 - np.minimum(np.abs(across) / 0.95, 1)
        rows = lambda heights, wider, point: np.stack(np.broadcast_arrays(across[None] * half * wider, np.array(heights)[:, None] - point * np.where(np.arange(5) < 2, 1.0, 0.0)[:, None] * tip), axis=-1) * real + at
        bag = rows([0.014 - deep, 0.0158 - deep, -0.5 * deep, -0.0016, 0.0], 1.0, 0.014)
        high = np.zeros((5, 7))
        high[1:-1, 1:-1] = 0.0042
        sewn_on(cloth, name, "front", bag, high, normals)
        lid = rows([0.012 - flap, 0.0138 - flap, -0.5 * flap, 0.0, 0.0016], 1.06, 0.012)
        high = np.zeros((5, 7))
        high[1:-1, 1:-1] = np.array([0.0088, 0.0076, 0.0058])[:, None]
        sewn_on(cloth, name + " flap", "front", lid, high, normals)
        three, shares = upon(cloth, "front", (lid[1, 3] + (0, 0.0100) * real)[None])
        button_at(cloth, "button " + name.replace(" ", "-"), (shares[..., None] * cloth.at[three]).sum(axis=1)[0], outside, 0.0062, 0.0084, sides=14, sewn=False)
        m.chest.append((bag, lid))


# How much of the hollow under the breast a jacket hangs over, and of that between the two.
HANGS, SPANS = 0.80, 0.85


def off_the_bust(cloth, m, how):
    """The front of a jacket hangs from where the breast stands out farthest and is spanned from the one side of it to the other: heavy cloth does not follow it in again, and laid on it all round it was a balloon."""
    trunk = np.unique(np.concatenate([grid[grid >= 0] for grid in (m.front, m.back)]))
    middle = np.array([0.0, float(cloth.at[trunk, 1].mean()), 0.0])
    low, high = m.hem + how.get("ribbed", 0.0) + 0.004, m.hole[:, 2].min() + 0.045
    heights = np.arange(low, high, 0.006)
    surface = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front", "back"))
    far = softened(filled(rounds(surface, middle, axes_of(UP), heights)), 5.0, 1.0)
    across = np.where(np.cos(ANGLES) > 0, far + SPANS * np.maximum(spanned(far) - far, 0), far)
    down = across + HANGS * np.maximum(toon_jackets.taut(across, np.repeat(heights[:, None], far.shape[1], axis=1)) - across, 0)
    # In front alone, less and less towards the sides and up to where the arms begin.
    ahead = eased((np.cos(ANGLES) - 0.10) / 0.45)
    more = softened((down - far) * ahead * eased((heights[-1] - heights) / 0.035)[:, None], 6.0, 1.5)
    more = Rounds(middle, axes_of(UP), heights, np.maximum(more, 0))
    some = trunk[(cloth.at[trunk, 2] > low) & (cloth.at[trunk, 2] < high)]
    cloth.at[some] += more.far(cloth.at[some, 2], more.angle(cloth.at[some]))[:, None] * unit((cloth.at[some] - middle) * (1, 1, 0))


def shut(look, how):
    """One of the short jackets."""
    cloth, m = cut_top(look, how)
    long_sleeves(cloth, m, look, how, rows=how.get("sleeve_rows", 18))
    settled(cloth, m, look, how)
    lay_top(cloth, m, level_for(how))
    soft = how["soft"]
    trunk, creases = pulls(cloth, m, look, 1.0)
    m.folds = [(name, line, high * soft, *rest) for name, line, high, *rest in trunk]
    m.folds += [(name, line, high * 1.3 * soft, *rest) for name, line, high, *rest in ELBOW_FOLDS]
    m.soft = LONG_CREASES + creases
    pressed(cloth, m.folds, m.neck)
    taken_in(cloth, m)
    off_arm(cloth, m, how)
    over_all_skin(cloth, m, look)
    toon_layers.off_the_body(cloth, m, how["over"])
    off_the_bust(cloth, m, how)
    if how.get("square"):
        # Stiff cloth keeps the shoulders it is cut with: laid on round and sloping ones, collar, shoulder and sleeve were all one bell.
        toon_jackets.padded(cloth, look, how["pads"])
        # The more they slope the more is built on them: half of it on the level ones, which were puffed up by all of it.
        ring, end = cloth.at[m.neck], cloth.at[m.left][cloth.at[m.left][:, 2].argmax()]
        beside = ring[ring[:, 0].argmax()]
        slope = (beside[2] - end[2]) / (end[0] - beside[0])
        toon_jackets.set_in(cloth, m, look, {**how, "square": how["square"] * (0.5 + 0.5 * eased((slope - 0.45) / 0.35))})
    into_the_armholes(cloth, m)
    if how.get("square"):
        toon_jackets.headed(cloth, m, how)
    if how.get("ribbed"):
        toon_layers.drawn_by_ribs(cloth, m, how["ribbed"], *how["drawn_in"])
        toon_layers.snug(cloth, look, m, how)
    if how.get("quilts"):
        ironed(cloth, look)
        quilted(cloth, m, how)
        cloth.full = 0.045
        for name in ("left", "right"):
            # (The last of it lies loose round the wrist, or that came through as the hand turned.)
            ends = cloth.pieces[name].grid[:5]
            ends = ends[ends >= 0]
            cloth.at[ends] = off_skin(look.skin, cloth.at[ends], 0.0110)
    m.inside = measured(cloth, m)
    banded(cloth, m, how)
    if how.get("ribbed"):
        cloth.plain["band"] = "trim"
    names = ("front", "back", "left", "right")
    normals = cloth.normals(*names)
    outside = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles(*names), normals=normals)
    hem, above = (np.concatenate([m.front[row], m.back[row, 1:]]) for row in (0, 1))
    turned_in(cloth, "hem", hem, above, how["thick"], how["folded"])
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        turned_in(cloth, f"{name} hem", grid[0], grid[1], how["thick"], min(how["folded"], 0.4 * how["cuff"]))
    if how.get("ribbed"):
        cloth.plain.update({word: "trim" for word in ("hem", "left hem", "right hem")})
    if how["closes"] == "zip":
        toon_layers.closed_with(cloth, m, how, outside, normals)
    else:
        down_the_front(cloth, m, how, outside, normals)
    if how.get("welts"):
        welts_on(cloth, m, how, normals)
    if how.get("chest"):
        on_the_chest(cloth, m, how, outside, normals)
    if how.get("leaf_of"):
        leaf_on(cloth, m, how, outside)
    m.open = ends_of(cloth)
    m.lit = {name: share for name, share in (("band", BAND_LIT), ("leaf", 0.4)) if name in cloth.pieces}
    return cloth, m


# ---- the long ones and the jacket of leather

def tailored(look, how):
    """A coat, a trench coat or a jacket of leather: the open jacket, and on it what is its own."""
    if how.get("aslant") and how.get("under_hips", 0) > 0.1:
        # How far a thigh goes aside at rest, against how it hangs as one stands (`standing`).
        way = look.joints["LeftLeg"] - look.joints["LeftUpLeg"]
        how.update(legs_apart=(0.90 * float(np.tan(np.arctan2(way[0], -way[2]) + np.radians(2.5))), float(look.joints["LeftUpLeg"][2]) - 0.03))
    cloth, m = toon_jackets.jacket(look, how)
    names = ("front", "back", "left", "right")
    normals = cloth.normals(*names)
    outside = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("front", "back"), normals=normals_of(cloth.at, cloth.triangles("front", "back")))
    # The collar of what is worn under it stays under it: round a broad neck its foot came out over the shoulder, a dark hole behind the lapel.
    some = np.unique(cloth.triangles("band", "bib"))
    triangle, shares, place = near(cloth.at[some], outside)
    normal = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
    gap = cloth.at[some] - place
    over = dot(gap, normal)
    inside = np.linalg.norm(gap - over[:, None] * normal, axis=1) < 0.002
    cloth.at[some] -= np.where(inside, np.clip(over + 0.005, 0, 0.02), 0)[:, None] * normal
    if how.get("under_hips", 0) > 0.1:
        ironed(cloth, look)
    if how.get("belt"):
        belted(cloth, m, how, outside)
        m.lit.update({"belt": 0.45, "belt end": 0.45, "buckle": 0.6})
    if how.get("tabs"):
        strapped(cloth, m, how, outside)
    if how.get("zips"):
        belted(cloth, m, how, outside)
        studded(cloth, m, look, how, outside)
        m.lit.update({"belt": 0.45, "buckle": 0.6})
    return cloth, m


def zip_lines(cloth, m, how):
    """Where the zips of a jacket of leather run on the map of its front, each from its lower end up: one for the hand on each side and one on the breast of the left."""
    uv, low = cloth.pieces["front"].uv, how["low"]
    middle, half = uv.shape[1] // 2, np.nanmax(uv[low // 2, :, 0])
    rise = uv[low, middle, 1] if np.isfinite(uv[low, middle, 1]) else np.nanmax(uv[low, :, 1])
    return [np.array(line) for line in (((0.66 * half, 0.26 * rise), (0.46 * half, 0.52 * rise)), ((-0.66 * half, 0.26 * rise), (-0.46 * half, 0.52 * rise)), ((0.34 * half, 0.77 * rise), (0.66 * half, 0.88 * rise)))]


def studded(cloth, m, look, how, outside):
    """What is of metal on a jacket of leather, and the straps on its shoulders: a press stud on each point of the lapels and of the collar, one on each strap, and the pull of each zip."""
    lapel = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("lapel"))
    lapel.normals = normals_of(lapel.points, lapel.triangles)
    for number, share in enumerate((toon_jackets.NOTCH[0], toon_jackets.NOTCH[2])):
        column = int(np.argmin(np.abs(m.shares - share)))
        for side, at in (("left", column), ("right", m.lapel.shape[1] - 1 - column)):
            inward = at + (-1 if number == 0 else 1) * (1 if side == "left" else -1)
            place = 0.62 * cloth.at[m.lapel[1, at]] + 0.38 * cloth.at[m.lapel[2, inward]]
            button_at(cloth, f"button {side} {number}", place, lapel, 0.0058, 0.0004, plain="buckle", sewn=False)
    for number, line in enumerate(zip_lines(cloth, m, how)):
        way = unit(line[0] - line[1])
        pull_at(cloth, f"pull {number}", "front", line[1], way, outside.normals)
    line = closing_zip(cloth, m)
    if len(line) > 1:
        pull_at(cloth, "pull closing", "front", line[-1], unit(line[0] - line[-1]), outside.normals)
    for name in ("left", "right"):
        line = cuff_zip(cloth, name)
        # (The surface told is the trunk alone: a sleeve has its own. Named after it, as all that goes with a sleeve is.)
        pull_at(cloth, f"{name} pull", name, line[-1], unit(line[0] - line[-1]), normals_of(cloth.at, cloth.triangles(name)))


def closing_zip(cloth, m):
    """Where the zip a jacket of leather is closed with runs on the map of its front, from the hem up, beside the edge that lies over the other."""
    place = {number: spot for number, spot in zip(cloth.pieces["front"].grid.ravel(), cloth.pieces["front"].uv.reshape(-1, 2))}
    return np.array([place[number] for number in m.left_edge[1:m.first + 1] if number in place]).reshape(-1, 2) + (0.0070, 0)


def cuff_zip(cloth, name):
    """Where the zip of a sleeve runs on the map of that, from its lower end up."""
    # (In metres, not in rows: with a finer mesh as many rows were half as long, and the pull hung beside it.)
    low, high = np.nanmin(cloth.pieces[name].uv, axis=(0, 1)), np.nanmax(cloth.pieces[name].uv, axis=(0, 1))
    u = low[0] + (0.25 if name == "left" else 0.75) * (high[0] - low[0])
    return np.stack([np.full(6, u), low[1] + np.linspace(0.008, 0.088, 6)], axis=1)


def pull_at(cloth, name, host, at, way, normals):
    """The slider of a zip and the tongue of metal that hangs from it, `way` down on the map: narrow where it hangs, broad and round at its end."""
    off = np.array([way[1], -way[0]])
    along = np.array([-0.0050, -0.0046, 0.0036, 0.0040, 0.0075, 0.0200, 0.0262, 0.0285, 0.0288]) * 0.84
    wide = np.array([0.0040, 0.0040, 0.0036, 0.0018, 0.0021, 0.0040, 0.0042, 0.0026, 0.0026]) * 0.84
    high = np.array([0.0000, 0.0042, 0.0046, 0.0030, 0.0028, 0.0034, 0.0036, 0.0034, 0.0000])
    across = np.array([-1, -0.80, 0.80, 1])
    flat = at + along[:, None, None] * way + (wide[:, None] * across[None])[..., None] * off
    tall = np.zeros(flat.shape[:2])
    tall[:, 1:3] = high[:, None]
    sewn_on(cloth, name, host, flat, tall, normals)
    cloth.plain[name] = "buckle"
    # (Of its own colour: with a place on the map of the leather it was of leather, with the teeth of the zip on it.)
    cloth.hidden.add(name)


# The straps on the shoulders of a trench coat: how long, half as wide as they are; those round its sleeves: how far over the hem, half as high as they are, how far they stand off (metres).
TABS, STRAPS = (0.054, 0.0165), (0.048, 0.0125, 0.0048)


def strapped(cloth, m, how, outside):
    """What a trench coat has from the soldiers: a strap on each shoulder, from the seam of the sleeve to a point under the collar with a button in it, and one round each sleeve, with a buckle behind."""
    long, half = TABS
    top = cloth.pieces["front"].grid
    ends = np.array([[row[row >= 0][0], row[row >= 0][-1]] for row in top[-3:] if (row >= 0).any()])
    for side, name in ((1, "tab left"), (-1, "tab right")):
        # Where the seams of the shoulder and of the sleeve meet: the outermost place of the uppermost row.
        start = max((cloth.at[place] for place in ends.ravel()), key=lambda at: side * at[0] + at[2])
        along = np.array([0.0, 0.03, 0.35, 0.70, 0.90, 1.0]) * long
        narrow = np.array([1.0, 1.0, 1.0, 1.0, 0.72, 0.10])
        across = np.array([-1.0, -0.94, 0.0, 0.94, 1.0])
        ask = start + np.stack(np.broadcast_arrays(-side * along[:, None] + side * 0.004, narrow[:, None] * half * across[None], 0.35 * along[:, None]), axis=-1)
        triangle, shares, place = near(ask.reshape(-1, 3), outside)
        normal = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
        high = np.full(ask.shape[:2], 0.0046)
        high[:, (0, -1)], high[(0, -1), :] = -0.0010, -0.0010
        grid = cloth.piece(name, np.full(high.shape, -1))
        cloth.at[grid.ravel()] = place + high.ravel()[:, None] * normal
        if (cloth.normals(name)[grid[2, 2]] @ normal.reshape(*grid.shape, 3)[2, 2]) < 0:
            cloth.at[grid] = cloth.at[grid][:, ::-1]
        rolled(cloth, name)
        cloth.plain[name] = "cloth"
        goes_with(cloth, grid.ravel(), outside)
        # (A name of its own for each: `buttons_whole` takes together what begins with the same two words.)
        button_at(cloth, f"button {name.replace(' ', '-')}", place.reshape(*grid.shape, 3)[3, 2], outside, 0.0074, 0.0044, sides=14)
    up, half, high = STRAPS
    normals = cloth.normals("left", "right")
    for name in ("left", "right"):
        flat = cloth.pieces[name].uv
        low, one, two = np.nanmin(flat[..., 1]) + up, np.nanmin(flat[0, :, 0]), np.nanmax(flat[0, :, 0])
        u = np.linspace(one, two, flat.shape[1])
        rows = np.array([-1.0, -0.92, 0.0, 0.92, 1.0]) * half
        strip = np.stack(np.broadcast_arrays(u[None], low + rows[:, None]), axis=-1)
        sewn_on(cloth, f"{name} strap", name, strip, np.repeat(np.array([-0.0010, 0.92, 1.0, 0.92, -0.0010])[:, None] * np.array([1.0, high, high, high, 1.0])[:, None], len(u), axis=1), normals)
        # The buckle on it, where the sleeve looks out and back.
        middle, wide, tall = one + (0.36 if name == "left" else 0.64) * (two - one), 0.0105, 1.28 * half
        turn = np.linspace(0, 2 * np.pi, 17)
        square = np.stack([np.sign(np.cos(turn)) * np.abs(np.cos(turn)) ** 0.35 * wide, np.sign(np.sin(turn)) * np.abs(np.sin(turn)) ** 0.35 * tall], axis=1)
        ring = np.array([1.0, 0.97, 0.72, 0.70])[:, None, None] * square[None] + (middle, low)
        sewn_on(cloth, f"{name} strap buckle", name, ring, np.repeat(np.array([0.0, high + 0.0030, high + 0.0030, 0.0])[:, None], 17, axis=1), normals)
        # (Of its own colour, and so no longer a place on the map of the sleeve.)
        del cloth.upon[f"{name} strap buckle"]
        cloth.hidden.add(f"{name} strap buckle")
        cloth.plain[f"{name} strap buckle"] = "buckle"
        goes_with(cloth, cloth.pieces[f"{name} strap buckle"].grid.ravel(), SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles(name)))


def buttons_whole(cloth, follow, cut, look):
    """A button is of horn: it goes as a whole with the cloth under its middle. Each of its places by itself, where the front closes over two thighs it was drawn out to a point. `cut`: where its places lay when it was
    sewn on; its weights in `follow` are made one."""
    for name in {" ".join(name.split(" ")[:2]) for name in cloth.pieces if name.startswith("button")}:
        some = np.unique(np.concatenate([piece.grid.ravel() for word, piece in cloth.pieces.items() if word == name or word.startswith(name + " ")]))
        some = some[some >= 0]
        if not len(some) or "sleeve" in name:
            continue
        middle = standing(cloth.at[some], follow[some], look).mean(axis=0)
        follow[some] = follow[some].mean(axis=0)
        there = at_rest(middle[None], follow[some[:1]], look)[0]
        cloth.at[some] = cut[some] - cut[some].mean(axis=0) + there - (0, 0.0016, 0)


# Of the side of a long coat that lies over the other: how far before that (metres), over how broad a strip beside its edge the edge is put straight and the cloth brought before the other.
OVER_IT, BESIDE = 0.0050, 0.060


def laid_over(cloth, m, stood, cut, follow):
    """The front of a long coat as one stands (`stood`, changed, and with it `follow`): the edge of the upper side is one line from the first button to the hem, that side lies before the other all the way down, and the lip of the hem
    and of the edges lies behind the cloth it is folded from (as thick as it was `cut`). Moved by the two thighs, the under side had come out before the upper one near the hem: a torn corner."""
    rows = m.first + 1
    if rows < 5:
        return
    front = cloth.pieces["front"].grid
    column = int(np.flatnonzero(front[0] == m.left_edge[0])[0])
    left, right = front[:rows, column:], front[:rows, :column]
    edge = stood[m.left_edge[:rows]]
    # One line, by all of the edge but its lowest end, that had gone astray.
    steady = np.arange(rows) >= 2
    line = np.polyval(np.polyfit(edge[steady, 2], edge[steady, 0], 1), edge[:, 2])
    for row in range(rows):
        low = left[row][left[row] >= 0]
        beside = 1 - eased((stood[low, 0] - edge[row, 0]) / BESIDE)
        stood[low, 0] += (line[row] - edge[row, 0]) * beside
        # No two threads on one another: near the hem three of them had come together, a crease in the middle of the coat.
        near_ = low[:7]
        way = np.append(0, np.cumsum(np.linalg.norm(np.diff(stood[near_], axis=0), axis=1)))
        stepped = np.stack([np.interp(np.linspace(0, way[-1], len(near_)), way, stood[near_, axis]) for axis in range(3)], axis=1)
        flat = cloth.pieces["front"].uv[row, column:column + len(near_)]
        if np.isfinite(flat).all():
            cloth.pieces["front"].uv[row, column:column + len(near_)] = np.stack([np.interp(np.linspace(0, way[-1], len(near_)), way, flat[:, axis]) for axis in (0, 1)], axis=1)
        # (What a thread goes with it gets from where it lies now, or the hem had a step there in every other pose.)
        follow[near_] = strongest(np.stack([np.interp(np.linspace(0, way[-1], len(near_)), way, follow[near_, bone]) for bone in range(follow.shape[1])], axis=1))
        stood[near_] = stepped
        under = right[row][right[row] >= 0]
        order = np.argsort(stood[under, 0])
        end = stood[under, 0].max()
        behind = np.interp(stood[low, 0], stood[under[order], 0], stood[under[order], 1])
        much = 1 - eased((stood[low, 0] - end) / (0.6 * BESIDE))
        # (And the under side ends a little higher: its corner looked out under the hem.)
        stood[under, 2] += 0.008 * eased(1 - (edge[row, 2] - edge[0, 2]) / 0.10) * (1 - eased((line[row] - stood[under, 0] + 0.004) / 0.030))
        stood[low, 1] -= much * np.maximum(stood[low, 1] - (behind - OVER_IT), 0)
    ring = cloth.pieces["hem"].grid
    ends = np.isin(ring[3], np.concatenate([left[:, 0], left[0], right[0], right[:, -1], m.back[0]]))
    # The lip anew, from the cloth as it lies now.
    faces = cloth.triangles("front", "back")
    normal = normals_of(stood, faces)
    above = {int(a): int(b) for one, two in ((front[0], front[1]), (m.back[0], m.back[1]), (left[:, 0], left[:, 1]), (right[:, -1], right[:, -2])) for a, b in zip(one, two) if a >= 0 and b >= 0}
    for place in np.flatnonzero(ends):
        at = int(ring[3, place])
        if at not in above:
            continue
        lip = np.linalg.norm(cut[ring[1, place]] - cut[at])
        out = unit(stood[at] - stood[above[at]])
        up = unit(normal[at] - (normal[at] @ out) * out)
        # (And it goes with that in every pose: with weights of its own it hung out under the hem in steps.)
        follow[ring[:3, place]] = follow[at]
        stood[ring[2, place]] = stood[at] - 0.40 * lip * up + 0.44 * lip * out
        stood[ring[1, place]] = stood[at] - lip * up + 0.05 * lip * out
        # (Well inside: round the corner over a hip the cloth is drawn in when its net is made finer, and what is folded in came out there, a pale square.)
        stood[ring[0, place]] = stood[at] - (lip + 0.0050) * up - 0.012 * out


def turned(at, middle):
    """Which way each place lies from the middle, seen from above: 0 in front, more to the wearer's left."""
    return np.arctan2(at[:, 0] - middle[0], middle[1] - at[:, 1])


def hangs_long(cloth, m, look, follow, still=(), rises=(0.050, 0.170)):
    """The weights of a long coat, and its cut once more by them. Under the hips it goes with both thighs, from the one to the other evenly round the body. It is cut on legs that are apart, and as they come together
    its hem came in with them, so that it bulged at the hips: as one stands it now falls straight from there, and is carried back from that to the rest. (`still`: pieces that do not hang from it but lie on who wears it, as what is worn under an open one; `rises`: how far over the joints of the hips it begins to go with the thighs, and over how much it comes to go with them alone.)"""
    if "belt" not in cloth.pieces and not still:
        # (Without a belt nothing holds it at the waist: begun low, the fold in the lap of who sits was so deep that the trousers came through it.)
        rises = 0.095, 0.200
    cut = cloth.at.copy()
    bones, hip = list(look.bones), look.joints["LeftUpLeg"]
    trunk = np.unique(cloth.triangles(*[name for name in cloth.pieces if not {"left", "right"} & set(name.split(" ")[:1]) and name not in still]))
    at = cloth.at[trunk]
    both = np.zeros((len(trunk), len(bones)))
    left = eased(0.5 + 0.5 * at[:, 0] / hip[0])
    both[:, bones.index("LeftUpLeg")], both[:, bones.index("RightUpLeg")] = left, 1 - left
    share = 0.94 * eased((hip[2] + rises[0] - at[:, 2]) / rises[1])[:, None]
    legs = [number for number, bone in enumerate(bones) if bone.startswith(("LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg"))]
    own = follow[trunk].copy()
    # (What the hips had from one leg alone goes to the hips.)
    own[:, bones.index("Hips")] += own[:, legs].sum(axis=1)
    own[:, legs] = 0
    follow = follow.copy()
    follow[trunk] = strongest((1 - share) * own + share * both)
    follow = alike(cloth, follow)
    stood = standing(cloth.at, follow, look)
    faces = cloth.triangles("front", "back")
    places = np.unique(faces)
    middle = np.array([0.0, float(stood[places, 1].mean()), 0.0])
    top = hip[2] + 0.045
    if "belt" in cloth.pieces:
        # (Under a belt it falls from there on: begun at the hips, it went out twice on its way down.)
        belt = cloth.pieces["belt"].grid
        top = max(top, float(stood[np.unique(belt[belt >= 0]), 2].min()) - 0.030)
    heights = np.arange(stood[places, 2].min() - 0.01, top + 0.05, 0.01)
    far = softened(filled(rounds(SimpleNamespace(points=stood, triangles=faces), middle, axes_of(UP), heights)), 9.0, 2.0)
    # (Right at the hem by the places of the hem: a round so low goes through no more than half of the cloth, and what was guessed for the rest sent the front of a stout man's coat out in a lip.)
    rim = stood[np.unique(np.concatenate([m.front[0], m.back[0]]))]
    order, whole = np.argsort(turned(rim, middle)), int(np.searchsorted(heights, rim[:, 2].max() + 0.01))
    around = np.interp(ANGLES, turned(rim, middle)[order], np.linalg.norm((rim - middle)[order, :2], axis=1), period=2 * np.pi)
    share = np.clip((heights[whole] - heights[:whole]) / (heights[whole] - np.median(rim[:, 2])), 0, 1)[:, None]
    far[:whole] = (1 - share) * far[whole] + share * around
    want, first = far.copy(), int(np.searchsorted(heights, top))
    for row in range(first - 1, -1, -1):
        want[row] = np.maximum(far[row], want[row + 1] + 0.030 * (heights[row + 1] - heights[row]))
    # Nor does it go out in a bell under the seat and the belly.
    widest = want[max(first - 14, 0):first + 1].max(axis=0)
    down = np.maximum(heights[max(first - 14, 0)] - heights, 0)[:, None]
    want = np.where(down > 0, np.minimum(want, widest + 0.045 * down), want)
    if "belt" in cloth.pieces:
        # Straight from the belt to where it is widest: following the hips in between, it had a dent all round over the thighs.
        low = max(first - 18, 0)
        share = ((first - np.arange(low, first + 1)) / max(first - low, 1))[:, None]
        want[low:first + 1] = np.maximum(want[low:first + 1], (1 - share) * want[first] + share * want[low])
    more = Rounds(middle, axes_of(UP), heights, softened(want - far, 12.0, 2.0) * eased((top + 0.02 - heights) / 0.04)[:, None])
    some = trunk[stood[trunk, 2] < top + 0.02]
    out = (stood[some] - middle) * (1, 1, 0)
    stood[some] += more.far(stood[some, 2], more.angle(stood[some]))[:, None] * unit(out)
    # The edges in front do not fall in between the thighs: the cloth is spanned from the one to the other.
    flat = Rounds(middle, axes_of(UP), heights, softened(spanned(filled(rounds(SimpleNamespace(points=stood, triangles=faces), middle, axes_of(UP), heights))), 6.0, 2.0))
    lack = np.zeros(len(cloth.at))
    out = (stood[places] - middle) * (1, 1, 0)
    angle = flat.angle(stood[places])
    lack[places] = np.maximum(flat.far(stood[places, 2], angle) - np.linalg.norm(out, axis=1), 0) * eased((0.75 - np.abs(angle)) / 0.35) * eased((top - stood[places, 2]) / 0.05)
    # Its hem is level there as well: with the thighs it had come up in the middle.
    ring = np.unique(np.concatenate([m.front[0], m.back[0]]))
    if "vent" in cloth.pieces:
        # (But for the corner under the slit behind, that is lifted: made level with the rest it took the flap over it down with it, a spike under the hem.)
        ring = np.setdiff1d(ring, cloth.pieces["back"].grid[0, cloth.pieces["back"].grid.shape[1] // 2])
    level = np.median(stood[ring, 2])
    deep = eased((top - stood[:, 2]) / max(top - level, 0.05))
    turn = np.arctan2(stood[ring, 0], middle[1] - stood[ring, 1])
    if still:
        # (But for the two round corners of an open one, that stay round.)
        ring, turn = (some[np.abs(np.degrees(turn)) > 28] for some in (ring, turn))
    order = np.argsort(turn)
    lower = np.interp(np.arctan2(stood[trunk, 0], middle[1] - stood[trunk, 1]), turn[order], (level - stood[ring, 2])[order], period=2 * np.pi) * deep[trunk]
    # (The hem itself by what each place of it lacks: where one side lies over the other two of them share an angle, and it went up and down there.)
    own = np.isin(trunk, ring)
    lower[own] = level - stood[trunk[own], 2]
    triangle, shares, _ = near(stood[trunk], SimpleNamespace(points=stood, triangles=faces))
    much = (shares * lack[faces[triangle]]).sum(axis=1)
    stood[trunk] += much[:, None] * unit((stood[trunk] - middle) * (1, 1, 0))
    stood[trunk, 2] += lower
    if "belt" not in cloth.pieces:
        # The back hangs from the blades to the seat without following the waist in: half of that hollow is filled.
        behind = eased((-np.cos(ANGLES) - 0.1) / 0.6)
        blades = float(stood[m.left][:, 2].min()) - 0.02
        upper = np.arange(top - 0.10, blades, 0.01)
        own = softened(filled(rounds(SimpleNamespace(points=stood, triangles=faces), middle, axes_of(UP), upper)), 9.0, 2.0)
        share = np.linspace(0, 1, len(upper))[:, None]
        hollow = np.maximum((1 - share) * own[:1] + share * own[-1:] - own, 0)
        fuller = Rounds(middle, axes_of(UP), upper, 0.65 * hollow * behind[None] * (eased(share / 0.2) * eased((1 - share) / 0.2)))
        high = trunk[(stood[trunk, 2] > upper[0]) & (stood[trunk, 2] < upper[-1])]
        stood[high] += fuller.far(stood[high, 2], fuller.angle(stood[high]))[:, None] * unit((stood[high] - middle) * (1, 1, 0))
    # (Where its folds begin and end, for `toon_hang`.)
    cloth.hangs = SimpleNamespace(middle=middle, top=top, low=level, much=1.0 if "belt" in cloth.pieces else 0.42)
    stood[trunk] += hanging(stood[trunk], middle, top, level, 1.0 if "belt" in cloth.pieces else 0.55)[:, None] * unit((stood[trunk] - middle) * (1, 1, 0))
    if not still:
        laid_over(cloth, m, stood, cut, follow)
        follow = alike(cloth, follow)
    cloth.at[trunk] = at_rest(stood[trunk], follow[trunk], look)
    kept = {name: cloth.at[np.unique(cloth.triangles(name))].copy() for name in still if name in cloth.pieces}
    beside_the_arms(cloth, m, look, follow)
    for name, places in kept.items():
        cloth.at[np.unique(cloth.triangles(name))] = places
    if "belt" in cloth.pieces:
        belt_drawn(cloth, look, follow, trunk)
    buttons_whole(cloth, follow, cut, look)
    return follow


UNDER_IT = ("bib", "band", "under hem")


def hangs_open(cloth, m, look, follow):
    """An open coat falls as a long one (`hangs_long`), in one line from the chest to its hem; what one sees of the blouse in it stays where it is, on who wears it, and goes in at the waist."""
    before = cloth.at.copy()
    # (As one sits it folds in the lap: begun as low as in a long one, the thigh stood out through that fold beside the pocket.)
    follow = hangs_long(cloth, m, look, follow, UNDER_IT, (0.110, 0.200))
    falls_straight(cloth, look, follow)
    hangs_softly(cloth, look, follow)
    for name in ("left", "right"):
        # The sleeve goes along with its seam, less and less so down the arm: where the seam alone moved the cloth under the arm lay folded on itself.
        sleeve = cloth.pieces[name].grid
        went = cloth.at[sleeve[-1]] - before[sleeve[-1]]
        for row in range(1, 14):
            cloth.at[sleeve[-1 - row, :-1]] += (1 - eased(row / 14)) * went[:-1]
    below = getattr(look, "worn_below", None)
    return tucked_flat(cloth, look, follow, below) if below else follow


def falls_straight(cloth, look, follow, flare=0.035, much=(0.30, 0.85, 0.60)):
    """The sides of an open coat go from under the arms to the hem without a waist and nowhere in again, a little wider and wider. `much` of the hollow over the hips is filled: before, at the sides, behind."""
    trunk = np.unique(cloth.triangles(*[name for name in cloth.pieces if name.split(" ")[0] not in ("left", "right") and name not in UNDER_IT]))
    stood, faces = standing(cloth.at, follow, look), cloth.triangles("front", "back")
    places = np.unique(faces)
    middle, step = np.array([0.0, float(stood[places, 1].mean()), 0.0]), 0.01
    top = look.pit - 0.015
    heights = np.arange(stood[places, 2].min() - 0.01, top, step)
    far = softened(filled(rounds(SimpleNamespace(points=stood, triangles=faces), middle, axes_of(UP), heights)), 12.0, 1.5)
    full = toon_jackets.taut(far, np.repeat(heights[:, None], far.shape[1], axis=1))
    before, aside, behind = much
    ahead = np.cos(ANGLES)
    share = np.where(ahead > 0, aside + (before - aside) * eased((ahead - 0.25) / 0.45), aside + (behind - aside) * eased((-ahead - 0.25) / 0.45))
    want = far + share * (full - far)
    for row in range(len(heights) - 2, -1, -1):
        want[row] = np.maximum(want[row], want[row + 1] + flare * step * eased((heights[-1] - heights[row] - 0.05) / 0.08))
    more = Rounds(middle, axes_of(UP), heights, softened(want - far, 12.0, 1.5) * eased((top - heights) / 0.05)[:, None])
    some = trunk[stood[trunk, 2] < top]
    stood[some] += more.far(stood[some, 2], more.angle(stood[some]))[:, None] * unit((stood[some] - middle) * (1, 1, 0))
    cloth.at[some] = at_rest(stood[some], follow[some], look)


def hangs_softly(cloth, look, follow, deep=0.0230, uneven=0.0080):
    """The heavy folds of an open coat: a few broad ones that begin under the chest and the shoulder blades and open down to the hem, no two alike, `deep` at the hem (metres), and a hem that is `uneven` with them.
    What is sewn on it goes along: all of it is moved by one smooth rule of the place."""
    trunk = np.unique(cloth.triangles(*[name for name in cloth.pieces if name.split(" ")[0] not in ("left", "right") and name not in UNDER_IT]))
    stood = standing(cloth.at, follow, look)
    middle = np.array([0.0, float(stood[np.unique(cloth.triangles("front", "back")), 1].mean()), 0.0])
    top, low = look.pit - 0.03, float(np.nanmin(stood[trunk, 2]))
    some = trunk[stood[trunk, 2] < top]
    away = stood[some] - middle
    down, angle = (top - stood[some, 2]) / (top - low), np.degrees(np.arctan2(away[:, 0], -away[:, 1]))
    chance = np.random.default_rng(sum(map(ord, look.name)) + 3)
    out = np.zeros(len(some))
    # Where they are (degrees from the front), how wide, how much of `deep`, where they begin (share of the way down) and how far they lean on it.
    for at, wide, much, start, lean in ((32, 8, 0.55, 0.05, 9), (66, 9, 1.0, 0.10, -8), (103, 10, 0.75, 0.30, 7), (146, 11, 0.85, 0.02, -10)):
        for side in (1, -1):
            place, share = side * (at + chance.uniform(-6, 6)), np.clip((down - start - chance.uniform(-0.05, 0.05)) / (1 - start), 0, 1)
            off = (angle - place - side * lean * chance.uniform(0.6, 1.4) * (down - 1) + 180) % 360 - 180
            spread_ = wide * chance.uniform(0.85, 1.15) * (0.70 + 0.45 * share)
            out += deep * much * chance.uniform(0.75, 1.15) * eased(share) ** 0.8 * (np.exp(-(off / spread_) ** 2) - 0.35 * np.exp(-((np.abs(off) - 1.9 * spread_) / (0.8 * spread_)) ** 2))
    out = np.where(out < 0, 0.0030 * np.tanh(out / 0.0030), out)
    stood[some] += out[:, None] * unit(away * (1, 1, 0))
    # (Where a fold comes out the hem hangs a little lower.)
    stood[some, 2] -= uneven * (out / deep - 0.25) * eased((down - 0.55) / 0.45)
    cloth.at[some] = at_rest(stood[some], follow[some], look)


def tucked_flat(cloth, look, follow, below, room=0.0080):
    """The blouse goes in behind the front of the waistband all along its edge, as one stands: a row of its own close under that edge and one right over it, so the edge one sees is that of the trousers.
    (Its rows lay anywhere, and a face that began before the waistband and ended behind it came through that in a torn corner.)"""
    grid, hem = cloth.pieces["bib"].grid, cloth.pieces["under hem"].grid
    legs, stood = standing(below.points, below.weights, look), standing(cloth.at, follow, look)
    front = SimpleNamespace(points=legs, triangles=below.triangles)
    skin = SimpleNamespace(points=standing(look.skin.points, look.skin.weights, look), triangles=look.skin.triangles)
    skin.normals = normals_of(skin.points, skin.triangles)
    # The edge of the waistband before the belly, and its middle place in one round with those beside it: it lay a finger deeper there, a notch the blouse looked out of.
    ahead = np.unique(below.triangles)
    ahead = ahead[(np.abs(legs[ahead, 0]) < 0.05) & (legs[ahead, 1] < np.median(legs[ahead, 1]))]
    ahead = ahead[legs[ahead, 2] > legs[ahead, 2].max() - 0.008]
    edge, least = float(np.median(legs[ahead, 2])), np.abs(legs[ahead, 0])
    # (On broad hips the two places next to it lie as deep as it does.)
    inner, beside = ahead[least < 0.012], ahead[(least >= 0.012) & (least < 0.030)]
    if len(inner) and len(beside):
        to = legs[beside][np.argsort(np.abs(legs[beside, 0]))[:2]].mean(axis=0)
        inner = inner[legs[inner, 1] > to[1] + 0.003]
        legs[inner, 1:] = to[1:]
        # And what is under that edge, as far as it was hollow with it: the blouse looked out there in a speck.
        some = np.unique(below.triangles)
        some = some[(np.abs(legs[some, 0]) < 0.012) & (legs[some, 1] < to[1] + 0.030) & (legs[some, 2] > edge - 0.040) & (legs[some, 2] < edge - 0.0005)]
        wall = lambda x: met_from_the_front(front, np.full(len(some), x), legs[some, 2])[:, 1]
        hollow = wall(0.0) - (wall(-0.018) + wall(0.018)) / 2
        some, hollow = some[hollow > 0.002], hollow[hollow > 0.002]
        legs[some, 1] -= hollow
        inner = np.concatenate([inner, some])
        below.points[inner] = at_rest(legs[inner], below.weights[inner], look)
    before, moved = stood.copy(), []
    for column in range(grid.shape[1]):
        thread = grid[:, column]
        line = before[thread]
        if line[0, 2] > edge + 0.010 or (np.diff(line[:, 2]) <= 0).any():
            continue
        up = np.concatenate([edge + np.array([-0.030, -0.005, 0.008]), np.linspace(edge + 0.008, line[-1, 2], len(thread) - 2)[1:]])
        at = np.stack([np.interp(up, line[:, 2], line[:, axis]) for axis in range(3)], axis=1)
        at[:, 2] = up
        at[2:-1] = off_skin(skin, at[2:-1], 0.0045)
        met = met_from_the_front(front, at[:3, 0], np.minimum(up[:3], edge - 0.004))[:, 1]
        # (Behind the waistband by `room`, or by half the way to the skin where there is less; and over it no farther out than that is.)
        bare = met_from_the_front(skin, at[:3, 0], up[:3])[:, 1]
        at[:2, 1] = (met + np.clip(0.75 * (bare - met), 0.0036, room))[:2]
        at[2, 1] = min(met[2] + 0.0064, bare[2] - 0.0020)
        stood[thread[:-1]] = at[:-1]
        moved.append(thread[:-1])
    if not moved:
        return follow
    # Its hem goes along with the row it hangs on.
    stood[hem[:3]] = before[hem[:3]] + stood[hem[3]] - before[hem[3]]
    moved = np.unique(np.concatenate([*moved, hem.ravel()]))
    triangle, shares, _ = near(stood[moved], front)
    held = eased((edge + 0.060 - stood[moved, 2]) / 0.045)[:, None]
    follow = follow.copy()
    follow[moved] = strongest((1 - held) * follow[moved] + held * (shares[:, :, None] * below.weights[below.triangles[triangle]]).sum(axis=1))
    cloth.at[moved] = at_rest(stood[moved], follow[moved], look)
    return follow


def hanging(at, middle, top, low, much, wider=0.0160):
    """How far a long coat goes out towards its hem, to be wider there than at the hips (metres): nothing at `top`, all of it at the hem `low`. (Its folds: `toon_hang`.)"""
    down = np.clip((top - at[:, 2]) / max(top - low, 0.05), 0, 1)
    turn = np.degrees(np.arctan2(at[:, 0], middle[1] - at[:, 1]))
    return much * wider * down ** 0.85 * eased((np.abs(turn) - 12) / 40)


# How far the belt of a coat draws it in (metres, never into who wears it), and how high the gathers stand that come out from under it, and how far from it they are highest.
DRAWN, GATHERS = 0.0130, (0.0130, 0.026)


def belt_drawn(cloth, look, follow, trunk):
    """The belt lies on the coat all round, as one stands, and the coat is gathered under it: over the hollow of the back and beside the hips it hung in the air like a hoop."""
    stood = standing(cloth.at, follow, look)
    belt = cloth.pieces["belt"].grid
    places = stood[np.unique(belt)]
    low, high = places[:, 2].min(), places[:, 2].max()
    middle, axes = np.array([0.0, float(np.median(places[:, 1])), 0.0]), axes_of(UP)
    heights = np.arange(low - 0.24, high + 0.10, 0.006)
    coat = filled(rounds(SimpleNamespace(points=stood, triangles=cloth.triangles("front", "back")), middle, axes, heights))
    held = (heights > low - 0.004) & (heights < high + 0.004)
    # One round for the whole belt: what is spanned over the coat there, drawn in a little.
    line = softened(spanned(np.median(coat[held], axis=0)[None]), 10.0, even=False)[0] - DRAWN
    # But never in who wears it: a round belly came out over the belt and under it. (With what is worn under the coat: that lies on the skin.)
    within = without_arms(look)
    body = [filled(rounds(SimpleNamespace(points=standing(within.points, look.skin.weights, look), triangles=within.triangles), middle, axes, heights)) + 0.0085]
    if "bib" in cloth.pieces:
        reach = stood[np.unique(cloth.triangles("bib")), 2]
        body.append(np.where(((heights > reach.min()) & (heights < reach.max()))[:, None], rounds(SimpleNamespace(points=stood, triangles=cloth.triangles("bib")), middle, axes, heights), 0) + 0.0050)
    body = spread(np.nan_to_num(np.max(np.nan_to_num(body), axis=0)), np.maximum, 1)
    belly = body[held].max(axis=0)
    if (belly > line).any():
        line = softened(spanned(np.maximum(line, belly)[None]), 6.0, even=False)[0]
        line += max((belly - line).max(), 0)
    # From under it the cloth comes out in gathers, no two alike, that die away.
    # (Held a little beyond its edges too: the rows of the grid lie farther apart than that, and between two of them the coat over the seat stood out before the belt.)
    away = np.maximum(np.maximum(low - 0.013 - heights, heights - high - 0.013), 0)[:, None]
    near_it = np.exp(-0.5 * (away / 0.020) ** 2)
    pleats = 0.5 * np.cos(17 * ANGLES + 0.6) + 0.3 * np.cos(11 * ANGLES + 2.1) + 0.2 * np.cos(29 * ANGLES)
    plain = eased((np.abs(ANGLES) - 0.16) / 0.25)
    high_, far_ = GATHERS
    gathered = high_ * (away / far_) * np.exp(1 - away / far_) * (pleats * plain)[None]
    to = coat + near_it * (line[None] - coat)
    # From the belt down it goes out evenly, not at once like a bell.
    # (The lesser of the two, rounded where they meet: there it had a corner all round, like a hoop under the cloth.)
    slope = line[None] + 0.004 + 0.36 * np.maximum(low - heights, 0)[:, None]
    round_off = 0.016
    lesser = 0.5 * (to + slope - np.sqrt((to - slope) ** 2 + round_off ** 2))
    fades = eased((low - 0.012 - heights) / 0.03)[:, None]
    to = np.where((heights < low)[:, None], (1 - fades) * np.minimum(to, slope) + fades * lesser, to)
    # (The gathers come last: what holds the cloth to an even slope took them away under the belt, where they are deepest.)
    to = to + gathered
    below = getattr(look, "worn_below", None)
    if below:
        # Never nearer than what is worn under it: the waistband of the jeans came through behind.
        under = filled(rounds(SimpleNamespace(points=standing(below.points, below.weights, look), triangles=below.triangles), middle, axes, heights))
        reach = heights < standing(below.points, below.weights, look)[:, 2].max() + 0.004
        to = np.where(reach[:, None], np.maximum(to, spread(under, np.maximum, 1) + 0.0060), to)
    to = np.maximum(to, np.minimum(body, np.maximum(coat, line[None]) + 0.05))
    move = Rounds(middle, axes, heights, to - coat)
    much = lambda points: move.far(points[:, 2], move.angle(points)) * (points[:, 2] > heights[0]) * (points[:, 2] < heights[-1])
    out = lambda points: unit((points - middle) * (1, 1, 0))
    worn = np.unique(np.concatenate([cloth.pieces[name].grid.ravel() for name in ("belt", "buckle", "belt end", "belt end edge")]))
    worn = worn[worn >= 0]
    rest = np.setdiff1d(trunk, worn)
    # (What is worn under it goes in with it, but not out: there it is the coat that makes room.)
    under_it = np.isin(rest, [place for name in UNDER_IT if name in cloth.pieces for place in cloth.pieces[name].grid.ravel()])
    gone = much(stood[rest])
    stood[rest] += np.where(under_it, np.minimum(gone, 0), gone)[:, None] * out(stood[rest])
    flat = Rounds(middle, axes, heights, np.repeat(line[None], len(heights), axis=0))
    shell = Rounds(middle, axes, heights, coat)
    hung = stood[worn]
    # The belt itself is laid anew; its buckle and its end keep how far off the coat they were.
    share = np.exp(-0.5 * (np.maximum(low - hung[:, 2], 0) / 0.030) ** 2)
    stood[worn] += (share * (flat.far(hung[:, 2], flat.angle(hung)) - shell.far(hung[:, 2], shell.angle(hung))))[:, None] * out(hung)
    profile = (0.0010, 0.0082, 0.0090, 0.0082, 0.0010)
    for row, thick in enumerate(profile):
        at = stood[belt[row]]
        stood[belt[row]] = middle * (1, 1, 0) + (flat.far(at[:, 2], flat.angle(at)) + thick)[:, None] * out(at) + at * (0, 0, 1)
    every = np.unique(np.concatenate([trunk, worn]))
    cloth.at[every] = at_rest(stood[every], follow[every], look)


def spread(field, how, far, times=1):
    """Every cell of a table with those up to `far` beside it, put together by `how`: their greatest, their least or their sum."""
    for _ in range(times):
        for axis in (0, 1):
            wide = np.concatenate([np.take(field, [0] * far, axis), field, np.take(field, [-1] * far, axis)], axis)
            count = field.shape[axis]
            out = np.take(wide, range(count), axis)
            for number in range(1, 2 * far + 1):
                out = how(out, np.take(wide, range(number, number + count), axis))
            field = out
    return field


def between(field, row, column):
    """What a table has at places between its cells."""
    row, column = np.clip(row, 0, field.shape[0] - 1.001), np.clip(column, 0, field.shape[1] - 1.001)
    r, c = row.astype(int), column.astype(int)
    s, t = row - r, column - c
    return (1 - s) * ((1 - t) * field[r, c] + t * field[r, c + 1]) + s * ((1 - t) * field[r + 1, c] + t * field[r + 1, c + 1])


def beside_the_arms(cloth, m, look, follow, gap=0.0040, air=0.0100, under=0.0170):
    """The sides of a coat give way to the arms that hang on them, as far as the body leaves room: each sleeve lay half in the coat, and one saw neither where it ends nor the hand."""
    stood = standing(cloth.at, follow, look)
    trunk = np.unique(cloth.triangles(*[name for name in cloth.pieces if name.split(" ")[0] not in ("left", "right")]))
    skin = standing(look.skin.points, look.skin.weights, look)
    arms = look.skin.weights[:, [number for number, bone in enumerate(look.bones) if any(word in bone for word in ("Arm", "Hand", "Elbow", "Wrist"))]].sum(axis=1)
    step, count = 0.008, 44
    low = stood[trunk, 2].min() - 0.02
    levels = int((stood[trunk, 2].max() - low) / step) + 2
    pushed = np.zeros(len(trunk))
    for name, side, hole in (("left", 1.0, m.left), ("right", -1.0, m.right)):
        if name not in cloth.pieces:
            continue
        sleeve = stood[np.unique(cloth.pieces[name].grid[cloth.pieces[name].grid >= 0])] * (side, 1, 1)
        begins = float(np.median(sleeve[:, 1])) - step * count / 2
        cell = lambda points: (np.clip(((points[:, 2] - low) / step).astype(int), 0, levels - 1), np.clip(((points[:, 1] - begins) / step).astype(int), 0, count - 1))

        def seen(points, how, empty, wide):
            """The nearest or the farthest of some places in every cell, and in those beside it."""
            out = np.full((levels, count), empty)
            how.at(out, cell(points), points[:, 0])
            return spread(out, how, wide // 2)
        limb = np.concatenate([sleeve, skin[arms > 0.6] * (side, 1, 1)])
        arm = seen(limb, np.minimum, 9.0, 3)
        flesh = skin[(arms < 0.6) & (side * skin[:, 0] > 0)] * (side, 1, 1)
        mine = np.flatnonzero(side * stood[trunk, 0] > 0)
        places = stood[trunk[mine]] * (side, 1, 1)
        room = np.maximum(arm - gap, seen(flesh, np.maximum, 0.0, 5) + air)
        # (Not the front, which has the same height and depth nowhere: only what lies as far out as the arm.)
        over = np.where(arm < 8, np.maximum(seen(places, np.maximum, 0.0, 3) - room, 0), 0)
        over = spread(spread(over, np.maximum, 2), lambda a, b: a + b, 3, times=4) / 49.0 ** 4
        # What is pressed in there falls on from it, and only little by little comes out again.
        for row in range(levels - 2, -1, -1):
            over[row] = np.maximum(over[row], over[row + 1] - 0.0006)
        if "belt" in cloth.pieces:
            # Under a belt the coat stands out over the hips, and a hand beside it dented that like a can: from there down it keeps its fall.
            belt = stood[np.unique(cloth.pieces["belt"].grid), 2].min()
            over = over * eased((low + step * np.arange(levels) - belt) / 0.03)[:, None]
        off = np.linalg.norm(places[:, None] - (stood[hole] * (side, 1, 1))[None], axis=2).min(axis=1)
        aside = eased((places[:, 0] - 0.35 * look.joints["LeftArm"][0]) / (0.45 * look.joints["LeftArm"][0]))
        pushed[mine] = -side * between(over, (places[:, 2] - low) / step - 0.5, (places[:, 1] - begins) / step - 0.5) * eased((off - 0.015) / 0.09) * aside
    field = np.zeros((len(cloth.at), 3))
    field[trunk, 0] = pushed
    # Even over the cloth: the cells have corners.
    edges, faces = cloth.edges("front", "back"), cloth.triangles("front", "back")
    for _ in range(14):
        field = field + 0.6 * (cloth.mean(field, edges) - field)
    # (The middle of the front stays: pushed from both sides, its edges and what is sewn on them would draw together.)
    # And no place overtakes the next on its way in: the front was folded under itself in a step beside its middle.
    field = np.sign(field) * np.minimum(np.abs(field), 0.50 * np.maximum(np.abs(stood[:, :1]) - 0.030, 0))
    for _ in range(8):
        field = field + 0.5 * (cloth.mean(field, edges) - field)
    main = np.unique(faces)
    before = stood.copy()
    stood[main] += field[main]
    # Nowhere nearer to who wears it than what is worn under it, unless it was before.
    middle, heights = np.array([0.0, float(np.median(before[main, 1])), 0.0]), np.arange(low, stood[main, 2].max(), 0.01)
    over_it = lambda points, triangles, off: np.nan_to_num(rounds(SimpleNamespace(points=points, triangles=triangles), middle, axes_of(UP), heights) + off, nan=0.0)
    body = over_it(skin, look.skin.triangles[(arms < 0.6)[look.skin.triangles].all(axis=1)], under)
    below = getattr(look, "worn_below", None)
    if below:
        body = np.maximum(body, over_it(standing(below.points, below.weights, look), below.triangles, 0.0070))
    body = Rounds(middle, axes_of(UP), heights, spread(body, np.maximum, 1))
    far = lambda places: np.linalg.norm((places - middle)[:, :2], axis=1)
    for _ in range(3):
        # (Evened out between, or the cloth would show the edge of what lies under it.)
        need = np.minimum(body.far(before[main, 2], body.angle(stood[main])), far(before[main]))
        lifted = np.zeros((len(cloth.at), 1))
        lifted[main, 0] = np.maximum(need - far(stood[main]), 0)
        for _ in range(3):
            lifted = np.maximum(lifted, cloth.mean(lifted, edges))
        stood[main] += lifted[main] * unit((stood[main] - middle) * (1, 1, 0))
    # What is sewn or tied on goes along.
    went, rest = stood - before, np.setdiff1d(trunk, main)
    triangle, shares, _ = near(before[rest], SimpleNamespace(points=before, triangles=faces))
    stood[rest] += (shares[:, :, None] * went[faces[triangle]]).sum(axis=1)
    cloth.at[trunk] = at_rest(stood[trunk], follow[trunk], look)


# How far the outside of the belt of a jacket stands over it (metres).
BELT_OVER = 0.0062


def over_the_band(cloth, look, follow, below, below_follow, air=0.0105):
    """The skirt of a short jacket lies over the trousers under it, all round, once both hang as they will: drawn in by its belt, the band of the jeans of a stout man came out over it in a dark nick at the side."""
    names = [name for name in ("front", "back") if name in cloth.pieces]
    faces, edges = cloth.triangles(*names), cloth.edges(*names)
    trunk = np.unique(faces)
    trunk = trunk[np.isfinite(cloth.at[trunk]).all(axis=1)]
    stood, under = standing(cloth.at, follow, look), standing(below.at, below_follow, look)
    top = under[np.unique(below.triangles()), 2].max()
    middle, axes = np.array([0.0, float(np.median(stood[trunk, 1])), 0.0]), axes_of(UP)
    heights = np.arange(stood[trunk, 2].min() - 0.012, top + 0.012, 0.004)
    round_ = np.nan_to_num(rounds(SimpleNamespace(points=under, triangles=below.triangles()), middle, axes, heights), nan=0.0)
    held = Rounds(middle, axes, heights, spread(round_, np.maximum, 1) + air)
    some = trunk[(stood[trunk, 2] > heights[0]) & (stood[trunk, 2] < heights[-1] - 0.002)]
    lift = np.zeros((len(cloth.at), 1))
    lift[some, 0] = np.maximum(held.far(stood[some, 2], held.angle(stood[some])) - np.linalg.norm((stood[some] - middle)[:, :2], axis=1), 0)
    lift = np.minimum(lift, 0.020)
    for _ in range(4):
        # (Its neighbours go with it, or it was a bump.)
        lift = np.maximum(lift, 0.92 * cloth.mean(lift, edges))
    out = lift[trunk] * unit((stood[trunk] - middle) * (1, 1, 0))
    went = np.zeros_like(stood)
    went[trunk] = out
    # What is sewn or tied on goes along.
    rest = np.setdiff1d(np.unique(cloth.triangles(*[name for name in cloth.pieces if name.split(" ")[0] not in ("left", "right", "bib", "band", "under", "collar") and name not in names])), trunk)
    if len(rest):
        triangle, shares, _ = near(stood[rest], SimpleNamespace(points=stood, triangles=faces))
        went[rest] = (shares[:, :, None] * went[faces[triangle]]).sum(axis=1)
    stood[trunk], stood[rest] = stood[trunk] + went[trunk], stood[rest] + went[rest]
    every = [trunk, rest]
    belt = [name for name in ("belt", "belt end", "belt end edge", "buckle") if name in cloth.pieces]
    if belt:
        # And its own belt over it, all round: beside the hips it went in under the jacket. As far at every height of one side, so that it keeps its form.
        ring = np.unique(cloth.triangles("belt"))
        levels = np.arange(stood[ring, 2].min(), stood[ring, 2].max(), 0.004)
        jacket, line = (np.nan_to_num(rounds(SimpleNamespace(points=stood, triangles=cloth.triangles(*which)), middle, axes, levels), nan=0.0) for which in (names, ("belt",)))
        inner = np.where((jacket > 0) & (line > 0), jacket + BELT_OVER - line, 0)
        short = np.clip(inner.max(axis=0), 0, 0.03)
        for _ in range(3):
            short = np.maximum(short, (np.roll(short, 1) + np.roll(short, -1)) / 2)
        given = Rounds(middle, axes, np.array([levels[0] - 0.2, levels[-1] + 0.2]), np.stack([short, short]))
        some = np.unique(cloth.triangles(*belt))
        stood[some] += given.far(stood[some, 2], given.angle(stood[some]))[:, None] * unit((stood[some] - middle) * (1, 1, 0))
        every.append(some)
    if "bib" in cloth.pieces:
        # The shirt in its opening goes with the jacket and not with the belly, and that came out through it.
        some = np.unique(cloth.triangles("bib"))
        some = some[np.isfinite(stood[some]).all(axis=1)]
        skin = SimpleNamespace(points=standing(look.skin.points, look.skin.weights, look), triangles=look.skin.triangles)
        met, jacket_low = met_from_the_front(skin, stood[some, 0], stood[some, 2]), stood[trunk, 2].min()
        before = stood[some, 1].copy()
        belly = eased((stood[some, 2] - top - 0.005) / 0.030) * eased((jacket_low + 0.28 - stood[some, 2]) / 0.06)
        leather = SimpleNamespace(points=stood, triangles=faces)
        room = np.maximum(met[:, 1] - met_from_the_front(leather, stood[some, 0], stood[some, 2])[:, 1], 0)
        # (Is there room between a belly and the leather? On a slim one the shirt lay on his jacket as a white spot: there it goes half-way at the most.)
        roomy = np.median(room[belly > 0.5]) > 0.0185 if (belly > 0.5).any() else False
        # (More of it down there: between two rows of it the belly is round.)
        ahead = np.where(before < 0, np.minimum(before, met[:, 1] - 0.0045 - 0.0090 * eased((jacket_low + 0.24 - stood[some, 2]) / 0.06)), before)
        if not roomy:
            ahead = np.where(before < 0, np.minimum(before, met[:, 1] - np.clip(0.45 * room, 0.0015, 0.0100)), before)
        # (But under where the two sides meet it stays behind them, or a white thread of it lay on the leather.)
        met_it = lambda x, z: (lambda place: (place, (np.abs(place[:, 0] - x) < 1e-4) & (np.abs(place[:, 2] - z) < 1e-4) & (place[:, 1] < 0)))(met_from_the_front(leather, x, z))
        x, z = (axis.ravel() for axis in np.meshgrid(np.linspace(-0.05, 0.05, 41), np.arange(top, top + 0.35, 0.006)))
        bare = ~met_it(x, z)[1]
        foot = z[bare].min() if bare.any() else top
        shell, over = met_it(stood[some, 0], stood[some, 2])
        ahead = np.where(over, np.maximum(ahead, shell[:, 1] + 0.0030), ahead)
        behind_it = np.where(over, np.maximum(ahead, shell[:, 1] + 0.0065), ahead)
        ahead = ahead + eased((foot - 0.020 - stood[some, 2]) / 0.025) * (behind_it - ahead)
        # (At the belly alone: on the shoulders, that lean back, it came out over the collar.)
        stood[some, 1] += belly * (ahead - before)
        every.append(some)
    every = np.unique(np.concatenate(every))
    cloth.at[every] = at_rest(stood[every], follow[every], look)


def belted(cloth, m, how, outside):
    """The belt of a trench coat: once round the waist over the coat, which it draws in, with its buckle before the middle and one end that hangs."""
    if how.get("belt"):
        share, wide = how["belt"]
        height, drawn = m.low + share * (m.hole[0][2] - m.low), 1.0
    else:
        # (The one along the hem of a jacket of leather: so far over it, and hardly drawn in.)
        up, wide = how["hem_belt"]
        height, drawn = m.low + up, 0.50
    trunk = np.unique(cloth.triangles(*[name for name in cloth.pieces if name.split(" ")[0] not in ("left", "right", "bib", "band", "under")]))
    origin = m.body.origin
    # Drawn in where it lies, fuller above and below.
    up = cloth.at[trunk, 2] - height
    much = drawn * (-0.0170 * np.exp(-0.5 * (up / 0.026) ** 2) + 0.0060 * (np.exp(-0.5 * ((up - 0.055) / 0.024) ** 2) + np.exp(-0.5 * ((up + 0.060) / 0.028) ** 2)))
    cloth.at[trunk] += much[:, None] * unit((cloth.at[trunk] - origin) * (1, 1, 0))
    surface = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("front", "back"))
    heights = np.arange(height - 0.05, height + 0.05, 0.005)
    around = Rounds(origin, axes_of(UP), heights, softened(spanned(filled(rounds(surface, origin, axes_of(UP), heights))), 12.0, 1.0))
    profile, count = ((0.0, 0.0010), (0.05, 0.0082), (0.5, 0.0090), (0.95, 0.0082), (1.0, 0.0010)) if how.get("belt") else ((0.0, 0.0002), (0.04, 0.0036), (0.5, 0.0040), (0.96, 0.0036), (1.0, 0.0002)), 60
    turn = np.linspace(-np.pi, np.pi, count + 1)[:-1]
    grid = np.full((len(profile), count + 1), -1)
    grid[:, :-1] = cloth.piece("belt", grid[:, :-1])
    grid[:, -1] = grid[:, 0]
    cloth.piece("belt", grid)
    for row, (at, off) in enumerate(profile):
        cloth.at[grid[row, :-1]] = around.at(np.full(count, height + (at - 0.5) * wide), turn, off + 0.0010)
    rolled(cloth, "belt")
    goes_with(cloth, grid[:, :-1].ravel(), surface)
    # The buckle, four bars, and the end that hangs from it.
    half, tall = 0.026, 0.62 * wide
    corners = np.array([(-half, -tall), (half, -tall), (half, tall), (-half, tall), (-half, -tall)])
    line = np.concatenate([np.linspace(one, two, 5)[:-1] for one, two in zip(corners[:-1], corners[1:])] + [corners[:1]])
    places = around.at(height + line[:, 1], line[:, 0] / float(around.far(height, 0.0)), 0.0125 if how.get("belt") else 0.0066)
    toon_legs.tube(cloth, "buckle", places, np.tile([0.0, -1.0, 0.0], (len(line), 1)), 0.0046 if how.get("belt") else 0.0030)
    # Its prong, from the one bar over the belt and onto the other.
    reach = np.array([1.0, 0.45, -0.20, -0.80, -1.06]) * half
    off = (0.0125 if how.get("belt") else 0.0066) + np.array([0.0010, 0.0014, 0.0006, 0.0022, 0.0038])
    prong = np.concatenate([around.at(np.full(1, height), np.array([x]) / float(around.far(height, 0.0)), far) for x, far in zip(reach, off)])
    toon_legs.tube(cloth, "buckle prong", prong, np.tile([0.0, -1.0, 0.0], (len(prong), 1)), 0.0026 if how.get("belt") else 0.0021, sides=4)
    cloth.at[~np.isfinite(cloth.at).all(axis=1)] = places[0]
    goes_with(cloth, np.unique(cloth.pieces["buckle prong"].grid), surface)
    cloth.plain["buckle"] = cloth.plain["buckle prong"] = "buckle"
    # (Each end of a tube is one place: the numbers left over there would have none.)
    cloth.at[~np.isfinite(cloth.at).all(axis=1)] = places[0]
    goes_with(cloth, np.unique(cloth.pieces["buckle"].grid), surface)
    cloth.plain["belt"] = "cloth"
    if not how.get("belt"):
        return
    rows, across = np.linspace(0, 1, 9), np.linspace(-1, 1, 5)
    x = 0.040 + 0.052 * rows[:, None] ** 0.7 + 0.017 * across[None]
    z = height + 0.010 - 0.165 * rows[:, None] - 0.006 * across[None]
    at = met_from_the_front(surface, x.ravel(), z.ravel()).reshape(9, 5, 3)
    # It hangs, but no farther off the coat than a finger is thick.
    at[..., 1] = np.minimum(at[..., 1], np.maximum(np.minimum.accumulate(at[..., 1], axis=0), at[..., 1] - 0.010)) - 0.0110 - 0.0020 * (1 - across[None] ** 2)
    strip = cloth.piece("belt end", np.full((9, 5), -1))
    cloth.at[strip] = at[::-1]
    ring = np.concatenate([strip[-1:0:-1, 0], strip[0], strip[1:, -1]])
    inner = np.concatenate([strip[-1:0:-1, 1], [strip[1, 1]], strip[1, 1:-1], [strip[1, -2]], strip[1:, -2]])
    turned_in(cloth, "belt end edge", ring, inner, 0.0028, 0.006)
    rolled(cloth, "belt end")
    goes_with(cloth, np.concatenate([strip.ravel(), cloth.pieces["belt end edge"].grid[:3].ravel()]), surface)
    for name in ("belt end", "belt end edge"):
        cloth.plain[name] = "cloth"


# ---- paint

def rows_of(cloth, name, row):
    """A row of a grid as a line of the map."""
    line = cloth.pieces[name].uv[row]
    return line[np.isfinite(line).all(axis=1) & (cloth.pieces[name].grid[row] >= 0)]


# The little creases at the seams of a quilted jacket: how far apart (metres), how far they run out at the most, how high they are, how much darker beside them.
PUCKERS = SimpleNamespace(apart=0.0150, long=0.034, high=0.0019, shade=0.30, wide=(0.0024, 0.0046), lean=0.35)
# And the gathers that come out from under the belt of a coat: farther apart, broader and three times as long.
GATHERED = SimpleNamespace(apart=0.0260, long=0.105, high=0.0052, shade=0.26, wide=(0.0044, 0.0085), lean=0.16)
# Of those, few go on down into the skirt as long soft folds, none as long as the next: with the short ones alone the belt was an elastic, and the front under it a board.
LET_DOWN = SimpleNamespace(apart=0.0640, long=0.250, high=0.0072, shade=0.24, wide=(0.0075, 0.0135), lean=0.10, sides=(-1,))


def puckered(sheet, part, lines, seed, like=PUCKERS):
    """The thread of a seam draws thin cloth together: from every seam short creases run out up and down, none as long as the next, and are gone before the middle of the quilt."""
    form = np.zeros(part.u.shape, np.float32)
    dice = np.random.default_rng(seed)
    for line in lines:
        order = np.argsort(line[:, 0])
        u, v = line[order].T
        off = part.v - np.interp(part.u, u, v)
        for side in getattr(like, "sides", (1, -1)):
            there = (off * side > 0) & (off * side < 1.6 * like.long)
            if not there.any():
                continue
            many = max(int((u[-1] - u[0]) / like.apart), 2)
            at = np.linspace(u[0], u[-1], many) + dice.uniform(-0.36, 0.36, many) * like.apart
            wide, long, lean, high = (dice.uniform(low, top, many) for low, top in (like.wide, (0.35, 1.0), (-like.lean, like.lean), (0.35, 1.0)))
            far, where = off[there] * side, part.u[there]
            after = np.clip(np.searchsorted(at, where), 1, many - 1)
            out = np.zeros(len(far))
            for near_ in (after - 1, after):
                run = far / (long[near_] * like.long)
                away = (where - at[near_] - lean[near_] * far) / (wide[near_] * (1 + 0.5 * run))
                out = np.maximum(out, high[near_] * np.exp(-0.5 * away ** 2) * (1 - eased((run - 0.35) / 0.65)))
            form[there] = np.maximum(form[there], out * eased(far / 0.0080))
    sheet.bump[part.box] += like.high * form
    hollow = form - blurred(form, max(int(round(2.5 * like.wide[0] / part.px)), 2))
    sheet.colour[part.box] *= (1 + np.clip(like.shade * 1.6 * hollow, -like.shade, 0.0))[..., None].astype(np.float32)


def beside_the_belt(cloth, name):
    """Where the two edges of the belt lie on the map of the front or the back: two lines."""
    grid, uv = cloth.pieces[name].grid, cloth.pieces[name].uv
    lines = []
    for edge in (0, -1):
        rows = cloth.at[cloth.pieces["belt"].grid[edge]]
        line = []
        for column in range(grid.shape[1]):
            some = grid[:, column] >= 0
            at, flat = cloth.at[grid[some, column]], uv[some, column]
            if some.sum() < 2:
                continue
            # (The belt is not quite level: its height on this side of who wears it.)
            height = rows[np.linalg.norm(rows[:, None, :2] - at[None, :, :2], axis=2).min(axis=1).argmin(), 2]
            order = np.argsort(at[:, 2])
            if at[order[0], 2] < height < at[order[-1], 2]:
                line.append([np.interp(height, at[order, 2], flat[order, axis]) for axis in (0, 1)])
        if len(line) > 1:
            lines.append(np.array(line))
    return lines


def paint_short(sheet, cloth, m, how, colours):
    """The cloth of a short jacket and all that is sewn on it."""
    ground, trim, sleeves = said(colours, "cloth", "trim", "sleeves")
    thread, = said(colours, "thread")
    paint = {**how, "side": None}
    toon_layers.paint_layer(sheet, cloth, m, {**paint, "closes": how["closes"] if how["closes"] == "zip" else None}, {word: value for word, value in colours.items() if word != "side"})
    front, uv = sheet.part("front"), cloth.pieces["front"].uv
    middle = uv.shape[1] // 2
    line = np.stack([uv[:, middle, 0], uv[:, middle, 1]], axis=1)
    if how.get("quilts"):
        every = how["quilts"][0]
        for name in ("front", "back", "left", "right"):
            part = sheet.part(name)
            for row in range(every, len(cloth.pieces[name].grid) - 1, every):
                seam_on(sheet, part, rows_of(cloth, name, row), 0.0030, 0.0062, colour_deep=0.34)
            puckered(sheet, part, [rows_of(cloth, name, row) for row in range(every, len(cloth.pieces[name].grid) - 1, every)], len(name))
            sheet.bump[part.box] += (0.00040 * mottled(part.u.shape, 11 + len(name), (max(0.026 / part.px, 2), max(0.0160 / part.px, 2)))).astype(np.float32)
    if how["closes"] in ("buttons", "studs"):
        for at in (-0.0185, 0.0185):
            seam_on(sheet, front, line + (at, 0), 0.0014, 0.0026, thread if thread is not None else 0.75 * ground, 0.0034, 0.26)
    if how.get("welts"):
        for side, base, end in welt_lines(cloth, how):
            way = (end - base) / np.linalg.norm(end - base)
            out = np.array([way[1], -way[0]]) * side
            seam_on(sheet, front, np.array([base, end]) - 0.0012 * out, 0.0022, 0.0030, colour_deep=0.30)
            seam_on(sheet, front, np.array([base, end]) + 0.0145 * out, 0.0010, 0.0022, 0.75 * ground, 0.0030, 0.20)
    if how.get("chest"):
        denim(sheet, cloth, m, how, ground, thread)
    stripe, = said(colours, "rib_stripe")
    if how.get("ribbed") and stripe is not None:
        # Two stripes in the ribs of collar, cuffs and hem, as on the jackets of the teams.
        for name in ("front", "back", "left", "right", "band"):
            part = sheet.part(name)
            flat = cloth.pieces[name].uv
            low, high = (np.nanmin(flat[..., 1]), np.nanmax(flat[..., 1])) if name == "band" else (0.0, how["ribbed"])
            for share in (0.34, 0.66):
                much = cover(np.abs(part.v - low - share * (high - low)) - (0.0022 if name == "band" else 0.0036), part.px)
                sheet.colour[part.box] = mixed(sheet.colour[part.box], stripe, much)
    if how.get("patch"):
        letter_on(sheet, cloth, m, how["patch"])
    if "leaf" in cloth.pieces:
        part, flat = sheet.part("leaf"), cloth.pieces["leaf"].uv
        sheet.colour[part.box] = ground * (0.97 + 0.05 * mottled(part.u.shape, 5, (9, 9)))[..., None].astype(np.float32)
        ring = np.concatenate([flat[-1:0:-1, 0], flat[0], flat[1:, -1]])
        seam_on(sheet, part, ring, 0.0, 0.0022, thread if thread is not None else 0.75 * ground, 0.0060, 0.0)
        m.over.append(cloth.at[cloth.pieces["leaf"].grid[0]])


# The letter on a jacket of a team: how broad the felt is that looks out round it (metres), its colour, how high the loops of the letter stand and the felt under them, and how large a loop is.
FELT = SimpleNamespace(wide=0.0036, colour=(0.80, 0.55, 0.16), loops=0.0026, high=0.0010, loop=0.0021)


def letter_on(sheet, cloth, m, name):
    """The letter on the breast of such a jacket, of thick loops of wool on a piece of felt that looks out all round it: printed flat it was a sticker."""
    part = sheet.part("front")
    ground = sheet.colour[part.box].copy()
    on_the_breast(sheet, cloth, m, name)
    ink = sheet.colour[part.box].copy()
    way = np.abs(ink - ground).sum(axis=2)
    letter = np.clip(way / max(way.max(), 1e-6), 0, 1).astype(np.float32)
    if letter.max() < 0.5 or way.max() < 0.05:
        return
    soft = lambda field, metres: blurred(field, max(int(round(metres / part.px)), 1))
    under = letter.copy()
    reach = max(int(round(FELT.wide / part.px)), 1)
    for down, along in ((down, along) for down in range(-reach, reach + 1) for along in range(-reach, reach + 1) if down * down + along * along <= reach * reach + 1):
        under = np.maximum(under, np.roll(letter, (down, along), (0, 1)))
    chance = np.random.default_rng(5)
    loops = 0.5 + 0.5 * np.cos(2 * np.pi * (part.u + 0.0004 * np.sin(part.v / 0.0011)) / FELT.loop) * np.cos(2 * np.pi * part.v / FELT.loop)
    loops = 0.75 * loops + 0.25 * soft(chance.random(part.u.shape, dtype=np.float32), 0.0006)
    felt = np.asarray(FELT.colour, np.float32) * (0.94 + 0.10 * chance.random(part.u.shape, dtype=np.float32))[..., None]
    shade = 1 - 0.45 * np.clip(soft(under, 0.0020) - under, 0, 1)
    out = mixed(ground * shade[..., None], felt * (1 - 0.40 * np.clip(soft(letter, 0.0014) - letter, 0, 1))[..., None], under)
    full = ink[np.unravel_index(way.argmax(), way.shape)]
    sheet.colour[part.box] = mixed(out, full * (0.84 + 0.18 * loops)[..., None], letter).astype(np.float32)
    round_ = np.clip(soft(letter, 0.0012) * 2 - 1, 0, 1) ** 0.5
    sheet.bump[part.box] += (FELT.high * under + FELT.loops * round_ * letter * (0.75 + 0.25 * loops)).astype(np.float32)


def denim(sheet, cloth, m, how, ground, thread):
    """A jacket of denim: washed paler where it is worn, twill, the yoke, the two seams that run down from the pockets to the band, and all of it sewn twice with a yellow thread."""
    thread = np.array([0.78, 0.60, 0.36], np.float32) if thread is None else thread
    for number, name in enumerate(("front", "back", "left", "right")):
        part = sheet.part(name)
        pale = 1.0 + 0.10 * mottled(part.u.shape, 21 + number, (46, 34)) + 0.035 * mottled(part.u.shape, 51 + number, (7, 3))
        twill = 1 + 0.035 * np.cos(2 * np.pi * (part.u + part.v) / 0.0052)
        sheet.colour[part.box] *= (pale * twill)[..., None].astype(np.float32)
        grid = cloth.pieces[name].uv
        if name in ("front", "back"):
            middle, low = grid.shape[1] // 2, how["low"]
            seam_at = np.stack([np.linspace(np.nanmin(grid[0, :, 0]), np.nanmax(grid[0, :, 0]), 9), np.full(9, how["waisted"])], axis=1)
            seam_on(sheet, part, seam_at, 0.0016, 0.0028, thread, 0.0036, 0.30)
            yoke = grid[low, middle, 1] * (how["chest"][1] + 0.25) if name == "front" else grid[low, middle, 1] * 1.10
            wide = np.nanmax(np.abs(grid[min(low + 3, len(grid) - 1), how["under"]:-how["under"], 0]))
            seam_on(sheet, part, np.array([(-wide, yoke), (wide, yoke)]), 0.0014, 0.0026, thread, 0.0034, 0.26)
            for side in (1, -1):
                for top, bottom in ((0.62, 0.30), (0.30, 0.16)) if name == "front" else ((0.62, 0.34),):
                    # (From under the pocket on: drawn over it as well, one line crossed the other.)
                    begins = yoke - (how["chest"][3] + 0.006 if name == "front" else 0.0)
                    share = (yoke - begins) / max(yoke - how["waisted"], 1e-6)
                    seam_on(sheet, part, np.array([(side * (top + share * (bottom - top)) * wide, begins), (side * bottom * wide, how["waisted"])]), 0.0014, 0.0026, thread, 0.0034, 0.24)
        else:
            cuff = np.array([(np.nanmin(grid[..., 0]), how["cuff"]), (np.nanmax(grid[..., 0]), how["cuff"])])
            seam_on(sheet, part, cuff, 0.0016, 0.0028, thread, 0.0036, 0.30)
    part = sheet.part("front")
    for bag, lid in m.chest:
        # (The bag from under the flap on: sewn up to its top the two rows of thread met on the corners of the flap in a clot.)
        sides = [np.array([(bag[2, k, 0], lid[1, 0, 1] + 0.001), bag[1, k]]) for k in (0, -1)]
        bag = np.concatenate([sides[0], bag[0], sides[1][::-1]])
        lid = np.concatenate([lid[1:-2, 0][::-1], lid[0], lid[1:-2, -1]])
        for ring, much, rubbed in ((bag, 0.26, 0.14), (lid, 0.40, 0.24)):
            far = np.abs(far_from(ring, part, 0.02)[0])
            # Where it stands up the blue is rubbed off.
            sheet.colour[part.box] = np.minimum(sheet.colour[part.box] * (1 + rubbed * ridge(np.abs(np.where(np.isfinite(far), far, 1.0) - 0.0022), 0.0034) * (1 + 0.6 * mottled(part.u.shape, 7, (5, 5))))[..., None], 1).astype(np.float32)
            seam_on(sheet, part, ring, 0.0014, 0.0028, thread, 0.0040, much)


# The folds of the body of a coat: on each side of the front, from the button that closes it and from the armpit, and on each side of the back from the armpit. As (where it begins, places as
# shares of the way from the middle to the side seam and metres above that beginning, how high (metres), how broad).
STRAINED = {
    "front": (("button", ((0.12, 0.004), (0.40, 0.030), (0.72, 0.082)), 0.0042, 0.0085), ("button", ((0.10, -0.006), (0.42, -0.002), (0.80, 0.014)), 0.0046, 0.0090), ("button", ((0.14, -0.020), (0.40, -0.046), (0.66, -0.092)), 0.0036, 0.0085),
              ("pit", ((0.97, -0.004), (0.78, -0.034), (0.58, -0.046)), 0.0048, 0.0090), ("pit", ((0.98, -0.032), (0.84, -0.074), (0.66, -0.100)), 0.0038, 0.0085)),
    "back": (("pit", ((0.97, 0.004), (0.62, -0.044), (0.22, -0.060)), 0.0048, 0.0100), ("pit", ((0.98, -0.046), (0.66, -0.098), (0.30, -0.118)), 0.0042, 0.0100)),
}


def strained(sheet, cloth, m, how, sharp=1.0):
    """The body of a coat is pulled by its button and by the arms: folds run out from both, a soft back and a crease under it. Without them it was a smooth shell. `sharp`: leather creases narrow and hard."""
    uv, low = cloth.pieces["front"].uv, how["low"]
    middle = uv.shape[1] // 2
    place = {number: spot for number, spot in zip(cloth.pieces["front"].grid.ravel(), uv.reshape(-1, 2))}
    # (Without a button that is told, as where a belt closes it: at the height of the waist.)
    closed = place.get(m.left_edge[m.first], uv[low // 2, middle])[1]
    chance = np.random.default_rng(int(abs(closed) * 1e4) % 97)
    # (Those from the button lie mostly on one side, and wool shows little of them: alike on both sides they were a star that somebody had drawn.)
    more, much = chance.choice((1, -1)), 1.25 if sharp > 1 else 0.42
    for name, folds in STRAINED.items():
        part, line = sheet.part(name), rows_of(cloth, name, low)
        # (The two sides of the front part in the middle, where there is no place of the map.)
        half = cloth.pieces[name].uv.shape[1] // 2
        x0 = np.nanmean(cloth.pieces[name].uv[low, half - 1:half + 2, 0])
        high, deep = np.zeros((2, *part.u.shape), np.float32)
        for side in (1, -1):
            wide = np.abs(line[:, 0] - x0).max()
            for begins, places, tall, broad in folds:
                if begins == "button" and (how.get("belt") or sharp > 1 and places[-1][1] < -0.05):
                    continue
                up, size = (closed if begins == "button" else line[:, 1].mean()) + chance.uniform(-0.007, 0.007), chance.uniform(0.55, 1.0) / sharp ** 0.5
                size *= 1.0 if begins == "pit" else much * (1.0 if side == more else 0.45)
                broad = broad * chance.uniform(0.9, 1.35) / sharp
                reach = chance.uniform(0.80, 1.05) if begins == "button" else 1.0
                bend = chance.uniform(0.55, 1.35)
                far, along = toon_slack.beside([(x0 + side * share * reach * wide, up + h * bend) for share, h in places], part.u, part.v)
                near_ = np.abs(far) < 4 * broad
                fades = eased((1 - along) / 0.5) * (0.4 + 0.6 * eased(along / 0.3))
                high += np.where(near_, tall * size * toon_slack.ridge(far, broad, True) * fades, 0).astype(np.float32)
                deep = np.maximum(deep, np.where(near_, size * toon_slack.crease(far, broad, along) * eased(along / 0.35), 0)).astype(np.float32)
        light = np.clip(sheet.colour[part.box].mean(axis=2), 0, 1)
        soft = high - blurred(high, max(int(round(0.020 / part.px)), 2))
        sheet.colour[part.box] *= ((1 + np.clip(45 * soft * (1 - 0.5 * light), -0.22, 0.10)) * (1 - 0.30 * np.minimum(deep, 1) * (1 - 0.35 * light)))[..., None].astype(np.float32)
        sheet.bump[part.box] += (high - 0.0022 * deep).astype(np.float32)


def top_stitched(sheet, part, line, away, thread):
    """A row of stitches one sees, beside an edge or a seam of thick cloth or of leather."""
    far, along = far_from(line, part, away + 0.006)
    stitched(sheet, part, np.where(np.isfinite(far), far, 1.0), along, away, thread, 0.0050, 0.0022, 0.0013)


def finished(sheet, cloth, m, how, ground):
    """What a tailor does last, and what says leather: two rows of stitches along the belt, a row beside the edges of lapel, cuffs and the seams of the shoulders; and the holes of the belt."""
    thread = 0.70 * ground + 0.24
    if "belt" in cloth.pieces:
        part, uv = sheet.part("belt"), cloth.pieces["belt"].uv
        (left, low), (right, high) = np.nanmin(uv, axis=(0, 1)), np.nanmax(uv, axis=(0, 1))
        if not how.get("belt"):
            for edge in (low, high):
                top_stitched(sheet, part, np.array([(left, edge), (right, edge)]), 0.17 * (high - low), thread)
        for number in range(3):
            far = np.hypot(part.u - 0.5 * (left + right) - 0.046 - 0.019 * number, part.v - 0.5 * (low + high))
            sheet.colour[part.box] *= (1 - 0.80 * cover(far - 0.0021, part.px))[..., None].astype(np.float32)
            sheet.bump[part.box] -= (0.0008 * cover(far - 0.0024, part.px)).astype(np.float32)
    part, flat = sheet.part("lapel"), cloth.pieces["lapel"].uv
    if not how.get("zips"):
        # (On wool a seam in its own colour, soft: with a light and a dark line beside it the lapel had a border of another cloth.)
        seam_on(sheet, part, flat[0] + (0, 0.0070), 0.0006, 0.0016, colour_deep=0.16)
        return
    top_stitched(sheet, part, flat[0], 0.0060, thread)
    for name in ("left", "right"):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        top_stitched(sheet, part, uv[0], 0.0070, thread)
    for name in ("front", "back"):
        edges = toon_jackets.edges_of(cloth, name, how["low"], how["under"])
        for word, line in edges.items():
            if word.startswith("hole"):
                top_stitched(sheet, sheet.part(name), line, 0.0055, thread)


def paint_long(sheet, cloth, m, how, colours):
    """A coat, by the painter of the jackets, in heavy wool or in gabardine; or in leather, that shines on its folds."""
    toon_jackets.paint_jacket(sheet, cloth, m, how, colours)
    ground, metal = said(colours, "cloth", "zip")
    metal = np.array([0.74, 0.75, 0.78], np.float32) if metal is None else metal
    names = [name for name in ("front", "back", "left", "right", "lapel", "belt", "belt end") if name in cloth.pieces]
    for number, name in enumerate(names):
        part = sheet.part(name)
        if how.get("zips"):
            # The grain of the skin, and creases where it bends.
            grain = mottled(part.u.shape, 71 + number, (3, 3))
            crumpled = mottled(part.u.shape, 91 + number, (max(0.030 / part.px, 2), max(0.036 / part.px, 2)))
            sheet.bump[part.box] += (0.00012 * grain + 0.00045 * crumpled).astype(np.float32)
            sheet.colour[part.box] *= (1 + 0.03 * grain + 0.07 * crumpled)[..., None].astype(np.float32)
        elif how.get("belt"):
            if not how.get("tabs"):
                # (A belt of the coat's own cloth.)
                pass
            elif name.startswith("belt"):
                sheet.colour[part.box] = 0.66 * ground
                low, high = np.nanmin(cloth.pieces[name].uv[..., 1]), np.nanmax(cloth.pieces[name].uv[..., 1])
                left, right = np.nanmin(cloth.pieces[name].uv[..., 0]), np.nanmax(cloth.pieces[name].uv[..., 0])
                for along in np.linspace(0.18, 0.82, 4):
                    line = np.array([(left, low + along * (high - low)), (right, low + along * (high - low))]) if name == "belt" else np.array([(left + along * (right - left), low), (left + along * (right - left), high)])
                    seam_on(sheet, part, line, 0.0, 0.0016, 0.80 * ground, 0.0, 0.0)
        if not how.get("zips"):
            # A nap in which no two threads are quite of one colour; the weave comes from `toon_weave`.
            nap = mottled(part.u.shape, 31 + number, (max(0.0022 / part.px, 1), max(0.0014 / part.px, 1)))
            sheet.colour[part.box] *= (1 + (0.045 if not how.get("tabs") else 0.02) * nap)[..., None].astype(np.float32)
    front, back = sheet.part("front"), sheet.part("back")
    uv = cloth.pieces["front"].uv
    middle, low = uv.shape[1] // 2, how["low"]
    strained(sheet, cloth, m, how, 1.5 if how.get("zips") else 1.0)
    if how.get("belt"):
        for number, (name, part) in enumerate((("front", front), ("back", back))):
            lines = beside_the_belt(cloth, name)
            puckered(sheet, part, lines, 40 + number, GATHERED)
            puckered(sheet, part, sorted(lines, key=lambda line: line[:, 1].mean())[:1], 50 + number, LET_DOWN)
    if how.get("tabs"):
        # The flap for the rain over the shoulders, sewn on behind and before the right one.
        flat = cloth.pieces["back"].uv
        line = rows_of(cloth, "back", low + 1)
        dip = 0.020 * np.sin(np.pi * np.linspace(0, 1, len(line)))
        seam_on(sheet, back, line - np.stack([0 * dip, dip], axis=1), 0.0024, 0.0040, 0.74 * ground, 0.0050, 0.40)
        line = rows_of(cloth, "front", low + 2)
        line = line[line[:, 0] < -0.030]
        seam_on(sheet, front, line, 0.0022, 0.0038, 0.74 * ground, 0.0050, 0.36)
        for name in ("left", "right"):
            part, grid = sheet.part(name), cloth.pieces[name].uv
            strap = np.nanmin(grid[..., 1]) + 0.048
            for up in (-0.011, 0.011):
                seam_on(sheet, part, np.array([(np.nanmin(grid[..., 0]), strap + up), (np.nanmax(grid[..., 0]), strap + up)]), 0.0020, 0.0034, 0.74 * ground, 0.0030, 0.32)
    if not how.get("zips"):
        # The edge that lies over the other all the way down to the hem: a thread of shade at it and a seam a finger's breadth beside it. The two sides lie so close that it was lost here and there.
        place = {number: spot for number, spot in zip(cloth.pieces["front"].grid.ravel(), uv.reshape(-1, 2))}
        line = np.array([place[number] for number in m.left_edge[:m.first + 1] if number in place])
        if len(line) > 1:
            far, _ = far_from(line, front, 0.02)
            far = np.where(np.isfinite(far), far, 1.0)
            sheet.colour[front.box] *= (1 - 0.52 * np.exp(-(far / 0.0022) ** 2) - 0.26 * np.exp(-((far - 0.0085) / 0.0013) ** 2))[..., None].astype(np.float32)
            sheet.bump[front.box] -= (0.0006 * np.exp(-((far - 0.0085) / 0.0014) ** 2)).astype(np.float32)
    finished(sheet, cloth, m, how, ground)
    if how.get("zips"):
        def toothed(part, line):
            far, along = far_from(line, part, 0.02)
            far = np.where(np.isfinite(far), far, 1.0)
            tape, teeth = cover(far - 0.0046, part.px), cover(far - 0.0019, part.px)
            sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.45 * ground, tape)
            sheet.colour[part.box] = mixed(sheet.colour[part.box], metal, teeth * (0.60 + 0.32 * np.cos(2 * np.pi * along / 0.0042)))
            sheet.bump[part.box] += (0.0008 * teeth).astype(np.float32)
        # One slit for the hand on each side, one on the breast of the left, one up each sleeve.
        for line in zip_lines(cloth, m, how):
            toothed(front, line)
        for name in ("left", "right"):
            toothed(sheet.part(name), cuff_zip(cloth, name))
        # The zip it is closed with, along the edge that lies over the other and on up beside the fold of the lapel.
        line = closing_zip(cloth, m)
        if len(line) > 1:
            toothed(front, line)


# ---- the words

MAY = ("trim", "rib_stripe", "sleeves", "zip", "button", "lining", "thread", "buckle", "apron")
# A long coat of wool for her: two rows of buttons, closed far over, and a belt of its own cloth.
BELTED = dict(aslant=((0.80, 0.066), (0.0, 0.068)), closes=0.80, gap=((0.80, -0.004), (0.24, -0.005), (0.0, -0.008)), buttons=((0.795, 0.042), (0.795, -0.042), (0.50, 0.046), (0.50, -0.046)), belt=(0.655, 0.034), flaps=None, welt=None, lapel=(0.074, 0.038, 0.048))
# (How rough each is, and how much light it throws back.)
LOOKS_LIKE = {"puffer": (0.52, 0.20), "bomber": (0.82, 0.03), "denim_jacket": (0.86, 0.0), "overcoat": (0.96, 0.0), "trench": (0.78, 0.05), "leather": (0.36, 0.45)}


def kind_of(word):
    long = word in LONG
    rough, shine = LOOKS_LIKE[word]
    how = LONG[word] if long else {sex: of_a_tee(word, sex) for sex in ("female", "male")}
    return SimpleNamespace(how=how, cut=tailored if long else shut, laid=True, sewn=True, shine=shine, colours=("cloth", "trim") if word == "bomber" else ("cloth", "buckle") if word == "trench" else ("cloth",), patterns={
        name: SimpleNamespace(paint=paint_long if long else paint_short, colours=names, may=MAY, rough=rough, hollow=0.22 if word == "leather" else 0.18, back=0.5) for name, names in ALL_OVER.items()})


KINDS = {word: kind_of(word) for word in (*SHORT, *LONG)}
# (The open coat of `toon_jackets` is long enough to hang as these do.)
toon_jackets.KINDS["coat"].cut, toon_jackets.KINDS["coat"].goes = tailored, hangs_open
KINDS["overcoat"].goes = KINDS["trench"].goes = hangs_long
for word in (*SHORT, "leather"):
    KINDS[word].settles = beside_the_arms
