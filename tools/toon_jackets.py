"""
    License information: data/licenses/makehuman_license.txt

    Jackets, for the clothes step (`toon_clothes`), on the trunk of `toon_tops` and the library `toon_tailor`: the suit of a man, closed over a shirt, and the open blazer
    and the white coat of a woman, over a blouse with a high neck, or with an open one (`vee`), as `toon_words` gives it to the blazer. Numpy alone.

    A jacket is first cut like any other top, a closed trunk with long sleeves. Then it goes off the body, by what is worn under it (`set_off`), and its front is cut
    open (`opened`): up each side of the middle, from a round corner at the hem to the neck. One strip is sewn to that edge (`lapels_on`): a lapel turned back over each side of
    the chest, with its notch, and the collar that joins the two behind the neck. Of what is worn under it there is only what one sees, its front, its collar and its cuffs.

    What the others need of the cut has the names it has in `toon_tops`. But `hem` is as low as what is worn on the legs is in sight: under an open jacket that is higher
    than its own, `low`.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_legs  # noqa: E402
import toon_prints  # noqa: E402
from toon_prints import sewn_on  # noqa: E402
from toon_tailor import (  # noqa: E402
    ANGLES, EDGE_PX, FLIP, UP, Rounds, axes_of, bands, bent, coons, cover, creased, curve, dot, eased, even_steps, far_from, filled, flattened, fold_lines, folds, laid_on, larger, met_from_the_front, met_near, mixed,
    near, no_less, normals_of, off_skin, on, over_skin, ridge, rolled, rounds, seam_on, stands_at, turned_in, unit)
from toon_tops import (  # noqa: E402
    ALL_OVER, BACK, DOWN, OVER, button_at, collar_on, cut_apart, cut_top, edges_of, into_the_armholes, lay_top, long_sleeves, measured, pressed, said, settled, sunk,
    taken_in, under_shirt, weave_on, without_arms)

# The measures, as in `toon_tops.TOPS`, and those only a jacket has: `over` how far it goes off the body for what is under it, `wider` how much wider its neckline is than that of a
# shirt. `closes` is how high the lapels end, as a share of the way from the hem to under the arm; `gap` how far from the middle the edge of each side is from there down (share of
# that way, metres: less than 0 is over the middle), `turn` how round the corner at the hem is. `lapel` is how broad the lapel is at its tip, in the notch and at the corner of the
# collar, `collar_wide` how far the collar lies over the back and `rise` how high it stands behind. `buttons` are (share of the same way, metres from the middle). `sleeve_ends` is how
# far the cuffs of the shirt come out of the sleeves. `flaps` are those of the pockets: (from the middle, as a share of half the jacket; share of the way up; half as wide as they are; how deep).
# `sign_at` is where a print on the breast lies: how far from the middle, how much higher than right under the arm.
# `blouse` is where the blouse ends under an open jacket, as a share of who wears it, None for a shirt that goes on down.
JACKETS = {
    "suit": {
        "male": dict(across=30, under=3, seam=5, low=14, high=8, sleeve=7, arm_out=0.007, arm_lean=6.0, close=0.0060, hem_at=0.475, neck="high", band=0.020, band_up=-0.006,
                     hang=(0.60, 0.0, 0.15), waist=0.060, fall=0.70, box=(0.98, 0.98, 0.97), drape=0.0, waves=6.0, thick=0.0040, folded=0.020, long=0.96, cuff=0.030, fuller=0.0,
                     over=0.0080, wider=0.013, open_from=53.0, closes=0.79, gap=((0.79, -0.008), (0.37, -0.008), (0.20, 0.004), (0.10, 0.018), (0.0, 0.036)), turn=0.056, bow=0.88,
                     lapel=(0.052, 0.025, 0.040), collar_wide=0.034, rise=0.019, buttons=((0.735, 0.001), (0.40, 0.001)), button=0.0088, sleeve_ends=0.015,
                     flaps=(0.68, 0.335, 0.046, 0.034), blouse=None, sign_at=(-0.088, 0.012),
                     collar_from=9.0, collar_columns=26, stand=(0.018, 0.033), leaf=(0.034, 0.003), leaf_side=(0.015, 74.0, 106.0), leaf_folded=0.005, to_the_points=1.35,
                     leaf_rows=6, point_to=42.0, clear=0.0035, shirt_button=0.0046),
    },
    "blazer": {
        "female": dict(across=30, under=3, seam=5, low=14, high=8, sleeve=7, arm_out=0.007, arm_lean=6.0, close=0.0050, under_hips=0.060, neck="high", band=0.021, band_up=-0.004,
                       hang=(0.60, 0.25, 0.35), waist=0.075, fall=0.92, drape=0.002, waves=6.0, thick=0.0038, folded=0.018, long=0.93, cuff=0.034, fuller=0.0,
                       over=0.0070, wider=0.010, open_from=36.0, closes=0.52, gap=((0.52, 0.0225), (0.40, 0.0240), (0.28, 0.0320), (0.14, 0.0500), (0.0, 0.0780)), turn=0.068, bow=1.05,
                       lapel=(0.050, 0.030, 0.038), collar_wide=0.034, rise=0.016, buttons=((0.50, 0.036), (0.34, 0.038)), button=0.0085, sleeve_ends=None,
                       flaps=(0.60, 0.290, 0.044, 0.030), blouse=0.615, sign_at=(0.080, 0.015), square=0.0160, over_shoulders=0.25, fitted=dict(swing=((0.012, 0.010, 0.008), 0.075, -0.020, 0.012), taken=0.85, cone=0.35, shaped=(0.0100, 0.0))),
    },
}
# A coat for the few cold days: a blazer that goes down over the hips, with long sleeves and pockets with flaps, over a polo neck, on men and women alike.
A_COAT = {sex: {**JACKETS["blazer"]["female"], "under_hips": 0.120, "long": 0.95, "cuff": 0.036, "thick": 0.0046, "over": 0.0085, "fitted": None, "gap": ((0.60, 0.027), (0.40, 0.027), (0.0, 0.040)), "closes": 0.60, "turn": 0.040, "bow": 1.5, "buttons": ((0.56, 0.040), (0.39, 0.042), (0.21, 0.049)), "flaps": (0.62, 0.300, 0.050, 0.036)} for sex in ("female", "male")}
# The coat itself, bolder than those of `toon_outer` that are cut from the same measures: heavy wool shows its thickness. `edge`: how thick it is all along its front and its hem; `proud`: how far the edge of its lapels stands off,
# `bold`: how much deeper than on a suit the shade beside edges, flaps and buttons is and how much brighter their light; `flap_proud`: how far its flaps stand off; `stitched`: how far inside of its edges a seam runs along them.
JACKETS["coat"] = {sex: {**A_COAT[sex], "edge": 0.0095, "proud": 0.0085, "bold": 2.2, "flap_proud": 0.0062, "stitched": 0.0110, "lapel": (0.068, 0.038, 0.050), "collar_wide": 0.040, "closes": 0.56, "button": 0.0120,
                         "buttons": ((0.52, 0.045), (0.36, 0.047), (0.20, 0.052)), "flaps": (0.65, 0.300, 0.051, 0.044)} for sex in A_COAT}
# What makes it tailored, the same for every jacket and the word of `how` it is told otherwise by. `square`: how much the shoulders are built up at their ends (metres), so that their line does not fall away with
# the body; `head`: how far the top of the sleeve stands out beyond the seam it is set in by; `shaped`: how far it is taken in at the waist and how far it goes out again to the hem, at the sides and half of that
# before and behind; `sleeve_even`: how much of the forms of the arm its sleeves leave out (0..1); `welt`: the breast pocket, how far beside the lapel, how high (share of the way from the hem to under the arm),
# half as wide as it is and how deep; `collar_out`: whether the two points of a shirt's collar lie out over the lapels of a closed jacket, or in the opening and under them; `vent`: how high the slit in the back goes, a share of the same way, and `opens` how far it stands open at the hem; `sleeve_buttons`: how many, how far apart, how large.
TAILORED = dict(collar_out=True, square=0.0350, head=0.0036, sleeve_slim=0.10, shaped=(0.0140, 0.0050), sleeve_even=0.75, welt=(0.012, 1.010, 0.036, 0.016), vent=0.40, opens=0.013, sleeve_buttons=(3, 0.0150, 0.0056))
# How the collar of a closed jacket and that of the shirt in it lie about the neck, whatever the cuts of `toon_words` say of the two: they were found when the leaf of the shirt lay out over the whole collar of the jacket,
# and that stood as a shelf round a wide white funnel. Now each hugs what is in it: the shirt the neck, its two points down on its own front, and round behind a leaf no longer than down to where the jacket covers it; and the
# collar of the jacket stands up close round that, a finger lower, and falls again as far as to hide the seam it is sewn on by.
HUGGED = dict(rise=0.023, leans=0.10, stands_from=(30.0, 38.0), collar_wide=0.022, over_shoulders=0.47, lapel=(0.054, 0.025, 0.040), wider=0.013)
SHIRT_COLLAR = dict(stand=(0.013, 0.029), leaf=(0.038, 0.012), leaf_side=(0.013, 60.0, 112.0), off=(0.0040, 0.0025), point_to=14.0, thick=0.0026, leaf_folded=0.004, slant=0.0, even=True, clear=0.0022)
# The leaf of that collar as it falls: how long it is from its fold to its edge at so many degrees from the middle in front, how many degrees its front edges go apart, and how far its fold and its edge lie over the skin.
FALLS = dict(long=((8, 0.070), (24, 0.060), (45, 0.034), (75, 0.028), (180, 0.026)), apart=34.0, over=(0.0125, 0.0112, 0.0092))
# The same leaf where its two points lie out over the lapels (`collar_out`), as in the pictures of the owner of the cast: longer by a little, and its front edges no farther apart than those of a shirt that is buttoned (longer than that they were two white wings). `crosses`: between which degrees its edge runs along
# the fold of the jacket's collar, neither over it nor under; in front of them it lies on the jacket, behind them it is in it. `off` is how far it stands over what it lies on, `behind` how far off the skin it is round behind.
OUT_OVER = dict(long=((8, 0.070), (24, 0.056), (45, 0.038), (62, 0.028)), apart=27.0, begins=10.0, crosses=(60.0, 72.0), off=0.0018, behind=0.0075)
# And without a tie the first button is open (`vee`: how far to each side the opening goes at the neck, in degrees, and how deep, in metres): each leaf begins beside the opening (`collar_from`) and falls open from there, its point out and down on the lapel.
# (Buttoned up to the neck with no tie the two leaves were level and met at one button: a white bow tie.)
UNBUTTONED = dict(vee=(34.0, 0.052), collar_from=30.0)
OPEN_OVER = {**OUT_OVER, "long": ((28, 0.074), (40, 0.060), (52, 0.040), (62, 0.028)), "apart": 4.0, "begins": 30.0}
# The two or three folds a sleeve of wool shows where the arm bends, on the grid of the sleeve (columns round it from under the arm, rows from the cuff up).
SLEEVE_FOLDS = [
    ("left", [(0.10, 0.96), (0.16, 0.87), (0.20, 0.78)], 0.0050, 0.0080, "pulled"), ("left", [(0.90, 0.96), (0.84, 0.87), (0.80, 0.78)], 0.0050, 0.0080, "pulled"),
    ("left", [(0.03, 0.545), (0.18, 0.510), (0.40, 0.522)], 0.0070, 0.0085, "pulled", "alone"), ("right", [(0.98, 0.470), (0.84, 0.462), (0.64, 0.436)], 0.0066, 0.0085, "pulled", "alone"),
]
# And those of a bent arm, that all come out of its crook and go apart from there round the elbow, two or three on the one arm and others on the other. On the map alone: they are narrower than a face of the mesh, and in it
# they came out as bumps. (Three short ones by themselves on the outside, on both arms alike, were nicks in it.)
ELBOW_FOLDS = [
    ("left", [(0.13, 0.505), (0.30, 0.535), (0.47, 0.590)], 0.0032, 0.0070, DOWN), ("left", [(0.14, 0.478), (0.34, 0.480), (0.55, 0.500)], 0.0034, 0.0072, DOWN),
    ("left", [(0.84, 0.535), (0.70, 0.505), (0.57, 0.495)], 0.0020, 0.0062, DOWN),
    ("right", [(0.86, 0.462), (0.68, 0.436), (0.50, 0.384)], 0.0036, 0.0074, DOWN), ("right", [(0.85, 0.385), (0.73, 0.345), (0.60, 0.325)], 0.0022, 0.0064, DOWN),
    ("left", [(0.12, 0.520), (0.24, 0.620), (0.34, 0.750), (0.42, 0.880)], 0.0062, 0.0110, "pulled"), ("right", [(0.87, 0.480), (0.76, 0.590), (0.67, 0.720), (0.62, 0.830)], 0.0058, 0.0110, "pulled"),
]
# Where the places of the edge stand along a lapel, from its lower end to the neck (shares), the last of them: its tip, the notch, the corner of the collar, and on to the neck.
NOTCH = (0.760, 0.776, 0.845, 0.895, 0.948, 1.0)
# The rows of the leaf of lapel and collar, from the fold to the edge.
LEAF = (0.0, 0.07, 0.30, 0.55, 0.80, 1.0)
# How high lapel and collar lie over the jacket, and how thick their edge is, pressed flat (metres); and how thick the two layers are at the fold behind the neck.
PRESSED, FOLD_THICK = (0.0032, 0.0022), 0.0024
# For a man with a belly: how much farther out his shoulders are built, and how much lower, or they were pads (metres); and how much farther than on others the skirt goes in from row to row, before and at the sides.
PAUNCH = dict(shoulders=0.016, lower=0.007, under=0.0035, aside=0.0070)
# How much of the bow in the outer edge of a collar is taken out between its corner and the top of the shoulder (0..1).
STRAIGHT = 0.75
# A blouse goes this far down into the trousers (metres).
TUCKED = 0.028
# How much of the shade under a jacket stays on what is worn under it: deep in the opening, and yet a white shirt is white there.
IN_THE_OPENING = 0.35

# Behind, on the map alone too: the cloth that hangs from the shoulder blades comes to lie on the small of the back and breaks there, in two or three soft folds from either side seam, higher on the one side than on the other, that
# die out well before the seam in the middle (one that went on to that was cut off by it); and from the shoulder blades it hangs in long soft flutes. (In the mesh, alike on both sides, each was a dent by itself, as of a thumb.)
JACKET_FOLDS = [
    ("back", [(0.010, 0.545), (0.110, 0.500), (0.240, 0.478), (0.370, 0.482)], 0.0030, 0.0092, DOWN), ("back", [(0.010, 0.475), (0.090, 0.440), (0.200, 0.428)], 0.0026, 0.0080, DOWN),
    ("back", [(0.990, 0.505), (0.890, 0.462), (0.770, 0.436), (0.660, 0.440)], 0.0032, 0.0092, DOWN), ("back", [(0.990, 0.430), (0.920, 0.405), (0.840, 0.398)], 0.0022, 0.0076, DOWN),
    ("back", [(0.780, 0.860), (0.762, 0.720), (0.780, 0.590)], 0.0022, 0.0120, OVER), ("back", [(0.200, 0.840), (0.225, 0.730), (0.215, 0.640)], 0.0016, 0.0110, BACK),
    ("back", [(0.985, 0.840), (0.900, 0.770), (0.840, 0.660)], 0.0028, 0.0090, DOWN),
]
# What the button does that closes a jacket: the cloth is drawn to it, and not alike from its two sides. The side that lies on top, where it is sewn through, is pulled in one long fold all the way from the shoulder, one level from the waist and a short one from the
# skirt; the other from the chest, long too, and level from the belly. (Short ones close about the button alone were a small star on a smooth shell.) Each is (share of the way to the side, metres over the button) from the button on; a short one is tight at the button ("pulled"), a long one deepest on the chest. (Four alike were a bow tie.)
FROM_THE_BUTTON = [(1, ((0.07, 0.006), (0.36, 0.062), (0.62, 0.140), (0.76, 0.215)), 0.0105, 0.0120), (1, ((0.07, 0.002), (0.38, 0.004), (0.78, 0.022)), 0.0050, 0.0074, "pulled"), (1, ((0.07, -0.008), (0.20, -0.034), (0.32, -0.078)), 0.0038, 0.0066, "pulled"),
                   (-1, ((0.07, 0.008), (0.30, 0.056), (0.54, 0.130), (0.68, 0.190)), 0.0090, 0.0110), (-1, ((0.08, -0.002), (0.38, -0.012), (0.80, 0.004)), 0.0050, 0.0074, "pulled")]


# ---- the shell

def set_off(cloth, m, look, how):
    """The trunk and the sleeves off the body, by what is worn under them, and at the hips outside of what is on the legs."""
    names = ("front", "back", "left", "right")
    place = np.unique(cloth.triangles(*names))
    cloth.at[place] += how["over"] * cloth.normals(*names)[place]
    trunk = np.unique(cloth.triangles("front", "back"))
    height, angle = m.body.height(cloth.at[trunk]), m.body.angle(cloth.at[trunk])
    heights = np.arange(m.hem - 0.01, m.hem + 0.62 * (look.pit - m.hem), 0.01)
    met = np.fmax.reduce([rounds(some, m.body.origin, m.body.axes, heights) for some in (without_arms(look), look.bottom) if some])
    if not (np.isfinite(met).mean(axis=1) > 0.3).any():
        # There is no skin under what they wore before: the hips are as the old top had them.
        return
    # A ray that met the stump of an arm close to the trunk goes much farther than those over and under it: the jacket got a spike there.
    met = np.where(met > np.nanmedian(met, axis=0) + 0.035, np.nan, met)
    hips = Rounds(m.body.origin, m.body.axes, heights, filled(met))
    far = np.linalg.norm((cloth.at[trunk] - m.body.origin)[:, :2], axis=1)
    more = np.maximum(hips.far(height, angle) + (0.013 if how["blouse"] is None else 0.0165) - far, 0) * eased((heights[-1] - height) / 0.06)
    cloth.at[trunk, :2] += (more / far)[:, None] * (cloth.at[trunk] - m.body.origin)[:, :2]


def hung_behind(cloth, m, how, much=0.45, aside=0.16):
    """An open jacket hangs from the shoulder blades to the seat and little more than a third of it goes in with the back between the two: drawn in all the way, it stood out over the seat as a ball. At the sides, from the armhole to the hip,
    even less of the waist is told (`aside`): it is cut in one calm line, and one that followed the waist of a figure with wide hips was a pot under a neck."""
    for grid in (m.front[:how["low"] + 4], m.back[:how["low"] + 4]):
        off = (cloth.at[grid] - m.body.origin) * (1, 1, 0)
        far = np.linalg.norm(off, axis=2)
        behind = eased((off[..., 1] / far - 0.45) / 0.40)
        # (Before, round to the edge, it lies on the belly as it did.)
        hangs = np.maximum(much * behind, aside * eased((np.abs(off[..., 0]) / far - 0.45) / 0.40))
        more = hangs * (taut(far, cloth.at[grid][..., 2]) - far) * eased((how["low"] + 3 - np.arange(len(grid))) / 4)[:, None]
        cloth.at[grid] += (off / far[..., None]) * more[..., None]
    cloth.mirrored()


def falls_close(cloth, m, look, how, reach=0.62):
    """The skirt of a jacket falls in one line from the waist close over the hip, and at the hem it turns in by a hair, as pressed cloth does: laid over the hips row by row it went out in steps, and its last row stood
    off as a board with a pointed corner at each side."""
    # (An open one hangs free, over trousers that are wider at the hip than those of a suit.)
    rows, room = int(np.ceil(reach * how["low"])) + 1, 0.0150 if how["blouse"] is None else 0.0165
    legs = [some for some in (without_arms(look), look.bottom) if some]
    heights = np.arange(m.hem - 0.02, m.hole[0][2], 0.01)
    met = np.fmax.reduce([rounds(some, m.body.origin, m.body.axes, heights) for some in legs])
    if not (np.isfinite(met).mean(axis=1) > 0.3).any():
        return
    met = np.where(met > np.nanmedian(met, axis=0) + 0.035, np.nan, met)
    hips = Rounds(m.body.origin, m.body.axes, heights, filled(met))
    for grid in (m.front, m.back):
        at = cloth.at[grid[:rows]]
        off = (at - m.body.origin) * (1, 1, 0)
        far = np.linalg.norm(off, axis=2)
        least = hips.far(m.body.height(at), m.body.angle(at)) + room
        soft = far.copy()
        gone = np.arange(rows) / (rows - 1)
        # Its line: from the waist down to the hem without a belly of its own between the two, but never into who wears it.
        for _ in range(60):
            soft[1:-1] += 0.5 * ((soft[:-2] + soft[2:]) / 2 - soft[1:-1])
            soft[0] = np.minimum(soft[0], soft[1] + 0.0006)
            soft = np.maximum(soft, np.minimum(least, far + 0.020))
        if how["blouse"] is None:
            paunch, under = how["paunch"], PAUNCH["under"]
            if paunch:
                # Under the belly it goes in again, over the hips and no farther out than they ask for. (Not behind: drawn in over the seat there, that stood out under it as a ball.)
                side = eased((np.abs(off[..., 0]) / far - 0.35) / 0.45)
                for row in range(rows - 2, -1, -1):
                    in_ = np.maximum(least[row], soft[row + 1] - (0.0016 + 0.0044 * side[row]))
                    soft[row] += paunch * (1 - eased((off[row, :, 1] / far[row] - 0.15) / 0.45)) * np.minimum(in_ - soft[row], 0)
            # A closed one hangs from where the belly is widest: drawn in again under that it was a barrel.
            for row in range(rows - 2, -1, -1):
                # (At the sides it may go in again to the hips: straight down from there it was a box.)
                soft[row] = np.maximum(soft[row], soft[row + 1] - 0.0012 - under * paunch - (0.0030 + (PAUNCH["aside"] - under) * paunch) * eased((np.abs(off[row, :, 0]) / far[row] - 0.55) / 0.35))
        else:
            # Behind, an open jacket hangs from where the seat is widest nearly straight down: drawn in again under that it was a balloon.
            behind = eased((off[..., 1] / far - 0.30) / 0.45)
            for row in range(rows - 2, -1, -1):
                soft[row] = np.maximum(soft[row], soft[row + 1] - 0.0035 - 0.05 * (1 - behind[row]))
        soft = far + (soft - far) * eased((1 - gone) / 0.40)[:, None]
        soft -= 0.0022 * eased(1 - gone * (rows - 1) / 0.9)[:, None]
        cloth.at[grid[:rows]] += off / far[..., None] * (soft - far)[..., None]
    cloth.mirrored()


def over_the_chest(cloth, m, look, how, room=0.0060):
    """The front and the back off the chest, wherever that comes nearer than a jacket and what is under it are thick: over a bust the skin stood out through the cloth beside the pocket."""
    chest, place = without_arms(look), np.unique(np.concatenate([grid[grid >= 0] for grid in (m.front, m.back)]))
    place = np.setdiff1d(place, np.concatenate([m.neck, m.left, m.right]))
    ends = cloth.at[np.concatenate([m.neck, m.left, m.right])]
    far = np.sqrt(((cloth.at[place][:, None] - ends[None]) ** 2).sum(axis=-1)).min(axis=1)
    before = cloth.at.copy()
    for _ in range(3):
        cloth.at[place] = off_skin(chest, cloth.at[place], room * eased(far / 0.03))
    # It rises to there and falls again gently.
    edges = cloth.edges("front", "back")
    step = cloth.at - before
    for _ in range(4):
        soft = cloth.mean(step, edges)
        step[place] = np.where((np.linalg.norm(soft, axis=1) > np.linalg.norm(step, axis=1))[place, None], soft[place], step[place])
    cloth.at = before + step
    cloth.mirrored()


def round_the_shoulder(cloth, m, look, rows=9, times=5):
    """The top of a sleeve in one soft line from the seam down the arm: where the rows that bend out of the armhole met the rings about the arm it broke in a corner, and under that lay a dent."""
    for name in ("left", "right"):
        some = cloth.pieces[name].grid[-rows - 1:, :-1]
        at, seam = cloth.at[some], cloth.at[some[-1]]
        # Under the arm it stays: there is no room between the sleeve and the trunk.
        high = eased((seam[:, 2] - seam[:, 2].min()) / np.ptp(seam[:, 2]) * 1.5 - 0.25)[None, :, None]
        soft = at.copy()
        for _ in range(times):
            soft[1:-1] += 0.5 * ((soft[:-2] + soft[2:]) / 2 - soft[1:-1])
        cloth.at[some[1:-1]] = off_skin(look.skin, (at + high * (soft - at))[1:-1].reshape(-1, 3), 0.0050).reshape(at[1:-1].shape)


def closed_to_the_neck(cloth, m, look, how):
    """The trunk and the sleeves as they are, and what the wider neckline leaves free round the neck: the surface that a shirt under the jacket is laid on."""
    neck = m.collar.at(how["band_up"], np.linspace(-np.pi, np.pi, 90), 0.0012)
    middles = look.top.points[look.top.triangles].mean(axis=1)
    strip = look.top.triangles[np.linalg.norm(middles[:, None] - neck[None], axis=2).min(axis=1) < how["wider"] + 0.004]
    points, triangles = np.concatenate([cloth.at, look.top.points]), np.concatenate([cloth.triangles("front", "back", "left", "right"), strip + len(cloth.at)])
    return SimpleNamespace(points=points, triangles=triangles, normals=normals_of(points, triangles))


def tailored_sleeves(cloth, m, look, how):
    """The sleeves as a tailor cuts them and not as the arm has it: from the upper arm to the cuff they grow evenly narrower, nearly round, about a line that bends softly at the elbow. Following the arm they had its
    calf and its wrist, and with the few rounds they are made of the outline was a row of corners."""
    much, grid = how["sleeve_even"], cloth.pieces["left"].grid[:m.set_rows, :-1]
    rings = cloth.at[grid]
    middle = rings.mean(axis=1)
    gone = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1)))
    # The line through them: each place by those within three fingers of it, the two ends as they are.
    share = np.exp(-0.5 * ((gone[:, None] - gone[None]) / 0.035) ** 2) * np.gradient(gone)[None]
    soft = share @ middle / share.sum(axis=1, keepdims=True)
    held = eased(np.minimum(gone, gone[-1] - gone) / 0.06)[:, None]
    line = middle + held * (soft - middle)
    off = rings - middle[:, None]
    far = np.linalg.norm(off, axis=2)
    mean = far.mean(axis=1)
    # No narrower anywhere than straight from the widest round to the cuff: the hull of how wide they are.
    straight = np.array([max(np.interp(at, (gone[a], gone[b]), (mean[a], mean[b])) if b > a else mean[a] for a in range(number + 1) for b in range(number, len(gone))) for number, at in enumerate(gone)])
    wide = (1 - 0.6 * much) * far + 0.6 * much * mean[:, None] + much * (straight - mean)[:, None]
    # And a little slimmer between its two ends: grown even it was as wide at the elbow as at the armhole, and stood out beyond the shoulder.
    wide *= 1 - (how["sleeve_slim"] * eased(gone / 0.05) * eased((gone[-1] - gone) / 0.10))[:, None]
    places = line[:, None] + off / far[..., None] * wide[..., None]
    # (The first round above the armhole's rows is where they lead: it stays.)
    still = eased((gone[-1] - gone) / 0.05)[:, None, None]
    cloth.at[grid] = off_skin(look.skin, (rings + still * (places - rings)).reshape(-1, 3), 0.0040).reshape(rings.shape)
    cloth.mirrored()


def from_the_button(cloth, m, look, how):
    """The folds that run to the button of a closed jacket, as lines on the front. The more the belly stands out before the chest, the harder it pulls and the deeper they are."""
    way = m.hole[0][2] - m.low
    height = m.low + how["buttons"][0][0] * way
    front = np.unique(cloth.triangles("front"))
    surface = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front"))
    aside = np.abs(cloth.at[front][np.abs(cloth.at[front][:, 2] - height) < 0.03][:, 0]).max()
    middle = met_from_the_front(surface, np.zeros(2), np.array([height - 0.03, m.low + 0.98 * way]))
    much = 1.0 + 0.6 * float(np.clip((middle[1, 1] - middle[0, 1]) / 0.050, 0, 1))
    out = []
    for side, line, high, wide, *words in FROM_THE_BUTTON:
        x, z = (np.array(some) for some in zip(*line))
        out.append((bent(met_from_the_front(surface, side * x * aside, height + z), 6), high * much, wide * much ** 0.5, *words))
    return out


def shaped(cloth, m, how):
    """The trunk taken in at the waist and let out to the hem: seen from anywhere a jacket has a waist and a skirt, though who wears it may have none."""
    less, more = how["shaped"]
    place = np.unique(np.concatenate([grid[grid >= 0] for grid in (m.front, m.back)]))
    share = (cloth.at[place, 2] - m.hem) / (m.hole[0][2] - m.hem)
    off = (cloth.at[place] - m.body.origin) * (1, 1, 0)
    way = unit(off)
    step = more * eased((0.36 - share) / 0.36) - less * eased((share - 0.16) / 0.28) * eased((0.92 - share) / 0.40)
    # At the side seams all of it, before and behind half.
    cloth.at[place] += (step * (0.5 + 0.5 * way[:, 0] ** 2))[:, None] * way


def set_in(cloth, m, look, how):
    """The shoulders of a tailored jacket: built up at their ends (`square`)."""
    for side, seam in ((1, m.left), (-1, m.right)):
        end = cloth.at[seam][cloth.at[seam][:, 2].argmax()]
        # Broad along the shoulder towards the neck, short down the sleeve.
        off = (cloth.at - end) * (side, 1, 1)
        far = np.sqrt((off[:, 0] / np.where(off[:, 0] < 0, 0.095, 0.030)) ** 2 + (off[:, 1] / 0.085) ** 2 + (off[:, 2] / 0.075) ** 2)
        cloth.at[:, 2] += how["square"] * np.exp(-far ** 2) * (cloth.at[:, 0] * side > 0.03)


def headed(cloth, m, how):
    """The head of the sleeve: right beyond the seam it is set in by it stands up in a small clean roll, and falls from there straight down the arm. It is what tells the shoulder of a jacket from that of a shirt."""
    normals = cloth.normals("front", "back", "left", "right")
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        high = cloth.at[grid[-1]][:, 2]
        share = eased((high - high.min()) / np.ptp(high) * 2.0 - 0.9)[:, None]
        for row, out in ((-2, 0.55), (-3, 1.0), (-4, 0.70), (-5, 0.30)):
            cloth.at[grid[row, :-1]] += (how["head"] * out * share * normals[grid[row]])[:-1]


def close_to_the_neck(cloth, m, how, skin, room=0.0120):
    """The neckline of a jacket laid on the collar of the shirt or the band of the blouse in it, at the sides and behind, and the cloth beside it with it: cut for all that is under it alike it stood a finger off the neck there, and one looked
    down into a black gap on both sides of the shirt."""
    triangle, shares, place = near(cloth.at[m.nape], skin)
    normal = unit((shares[:, :, None] * skin.normals[skin.triangles[triangle]]).sum(axis=1))
    front = np.degrees(np.abs(m.collar.angle(cloth.at[m.nape])))
    much = np.maximum(dot(cloth.at[m.nape] - place, normal) - room, 0) * eased((front - 26) / 26)
    for _ in range(3):
        much[1:-1] = (much[:-2] + 2 * much[1:-1] + much[2:]) / 4
    some = np.unique(np.concatenate([grid[grid >= 0] for grid in (m.front, m.back)]))
    far = np.linalg.norm(cloth.at[some][:, None] - cloth.at[m.nape][None], axis=2)
    share = np.exp(-(far / 0.012) ** 2) + 1e-12
    step = (share @ (-much[:, None] * normal)) / share.sum(axis=1, keepdims=True) * np.exp(-(far.min(axis=1) / 0.042) ** 2)[:, None]
    cloth.at[some] = np.where(np.linalg.norm(step, axis=1)[:, None] > 1e-5, off_skin(skin, cloth.at[some] + step, 0.0060), cloth.at[some])


def aslant(how, m, heights):
    """How far to the wearer's right a front that closes aslant does so, at these heights (metres; `aslant`: pairs of a share of the way up and how far). Of any other jacket nought."""
    if not how.get("aslant"):
        return np.zeros_like(heights)
    shares, aside = (np.array(some)[::-1] for some in zip(*how["aslant"]))
    # (`legs_apart`: how far aside a thigh goes for each metre down, at rest, and from what height on. An edge cut straight went to the middle with it as the legs come together.)
    lean, hip = how.get("legs_apart", (0.0, 0.0))
    return np.interp((heights - m.low) / (m.hole[0][2] - m.low), shares, aside) + lean * np.maximum(hip - heights, 0)


def edge_line(how, m, top, rows, side=1):
    """The edge of the wearer's left side as one sees it from in front, (x, z) from the corner at the hem up to the neck at `top`; the hem beside the corner; how many of its rows are
    under the lapel; and where the others stand along it (shares)."""
    way = m.hole[0][2] - m.low
    height = lambda share: m.low + share * way
    shares, aside = (np.array(some)[::-1] for some in zip(*how["gap"]))
    at = lambda z: np.interp((z - m.low) / way, shares, aside) - side * aslant(how, m, z)
    turn, first = how["turn"], int(round(how["closes"] * how["low"]))
    start, middle = height(how["closes"]), np.array([at(m.low + how["turn"]) + how["turn"], m.low + how["turn"]])
    # The corner is a quarter of a round, half of it on the edge and half on the hem.
    quarter = lambda angles: middle - turn * np.stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))], axis=1)
    count = max(int(round(turn / (way / how["low"]))), 1) + 1
    upright = np.linspace(m.low + turn, start, first - count + 2)[1:]
    along_ = np.concatenate([np.linspace(0, NOTCH[0], rows - first - len(NOTCH) + 2)[1:-1], NOTCH])
    lapel = np.stack([at(start) + (top[0] - at(start)) * along_ ** how["bow"], start + (top[2] - start) * along_], axis=1)
    edge = np.concatenate([quarter(np.linspace(45, 0, count)), np.stack([at(upright), upright], axis=1), lapel])
    return edge, quarter(np.linspace(45, 90, 4)), first, np.append(0.0, along_)


def half(cloth, m, how, side):
    """One side of the front between its edge and the side seam: the numbers of its places (rows from the hem up, columns from the edge on) and where they lie on the map of the closed
    front. The threads beside the seams stay as they are; the others go evenly from there to the edge, on the map and so on the cloth that was there."""
    front, under, seam, across = cloth.pieces["front"], how["under"], how["seam"], how["across"]
    middle, rows = across // 2, len(front.grid) - 1
    old = front.grid[:, middle:] if side > 0 else front.grid[:, middle::-1]
    arm, neck, flip = middle - under, middle - under - seam, np.array([side, 1.0, 1.0])
    surface = SimpleNamespace(points=cloth.at * flip, triangles=cloth.triangles("front"))
    # Each place with its place on the map: (x, y, z, u, v).
    at = np.concatenate([surface.points, np.zeros((len(cloth.at), 2))], axis=1)
    at[front.grid[front.grid >= 0], 3:] = front.uv[front.grid >= 0]
    # Beside the neck a small face may lie folded over on the map: where the others are is enough.
    a, b, c = (at[surface.triangles[:, end], 3:] for end in range(3))
    size = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    map_ = SimpleNamespace(points=np.pad(at[:, 3:], ((0, 0), (0, 1))), triangles=surface.triangles[size * np.sign(size.sum()) > 0])
    among = lambda where, triangle, shares: (shares[:, :, None] * at[where.triangles[triangle]]).sum(axis=1)

    def seen_at(line):
        """Places of the front as one sees them from in front, with those on the map."""
        return among(surface, *near(met_from_the_front(surface, *line.T), surface)[:2])
    # The neckline from where the lapel ends to the shoulder.
    line = at[old[rows, :neck + 1]]
    turned = np.abs(m.collar.angle(line[:, :3] * flip))
    gone = np.linspace(np.radians(how["open_from"]), turned[-1], 60)
    fine = np.stack([np.interp(gone, turned, line[:, axis]) for axis in range(5)], axis=1)
    top = np.concatenate([even_steps(fine, neck - 1), at[old[rows, neck + 1:arm + 1]]])
    edge, turn, first, m.shares = edge_line(how, m, top[0], rows, side)
    edge = np.concatenate([seen_at(edge[:-1]), top[:1]])
    hem = at[old[0, :arm + 1]]
    beside = np.linspace(turn[-1][0], hem[-1][0], len(top) - len(turn) + 1)[1:]
    low = np.concatenate([seen_at(turn[:-1]), np.stack([np.interp(np.append(turn[-1][0], beside), hem[:, 0], hem[:, axis]) for axis in range(5)], axis=1)])
    low[-1] = hem[-1]
    flat = coons(low[:, 3:], top[:, 3:], edge[:, 3:], at[old[:, arm], 3:])
    # Evened out: the narrow steps round the neck went on down the chest.
    for _ in range(80):
        flat[1:-1, 1:-1] = (flat[:-2, 1:-1] + flat[2:, 1:-1] + flat[1:-1, :-2] + flat[1:-1, 2:]) / 4
    there = among(map_, *near(np.pad(flat.reshape(-1, 2), ((0, 0), (0, 1))), map_)[:2]).reshape(flat.shape[:2] + (5,))
    there[0], there[:, 0] = low, edge
    uv, there = there[..., 3:], there[..., :3]
    grid = np.full((rows + 1, len(top) + under), -1)
    grid[:, len(top) - 1:] = old[:, arm:]
    grid[rows, neck - 2:len(top)] = old[rows, neck:arm + 1]
    fresh = grid < 0
    fresh[:, len(top):] = False
    grid[fresh] = cloth.more(int(fresh.sum()))
    cloth.at[grid[:, :len(top)][fresh[:, :len(top)]]] = there[fresh[:, :len(top)]] * flip
    uv = np.concatenate([uv, np.where((old[:, arm + 1:] >= 0)[..., None], at[old[:, arm + 1:], 3:], np.nan)], axis=1)
    return grid, uv, first


def opened(cloth, m, how):
    """The closed front cut open: the piece `front` is both sides beside each other, with a column of no cloth between them. A man's left side lies over the right one."""
    (left, left_uv, first), (right, right_uv, _) = (half(cloth, m, how, side) for side in (1, -1))
    cloth.pair(left, right)
    none = np.full((len(left), 1), -1)
    # On the map there is a gap between them, too: where one lies over the other each has a place of its own.
    left_uv = left_uv + (0.030, 0.0)
    cloth.piece("front", np.concatenate([right[:, ::-1], none, left], axis=1), there=False)
    cloth.pieces["front"].uv = np.concatenate([right_uv[:, ::-1], np.full((len(left), 1, 2), np.nan), left_uv], axis=1)
    m.front, m.left_edge, m.right_edge, m.first = np.concatenate([right[:, ::-1], left], axis=1), left[:, 0], right[:, 0], first
    # The neckline from the end of the one lapel round behind to that of the other.
    back = m.back[-1][m.back[-1] >= 0]
    back = back[np.isin(back, m.neck)]
    shoulder = how["across"] // 2 - how["under"] - how["seam"] - 2
    m.nape = np.concatenate([left[-1, :shoulder + 1], back[1:-1], right[-1, shoulder::-1]])
    if min(aside for _, aside in how["gap"]) < 0:
        normals = cloth.normals("front", "back")
        for grid, out in ((left, 0.0012), (right, -0.0085 if how.get("aslant") else -0.0056)):
            some = np.unique(grid[grid >= 0])
            aside = (cloth.at[some][:, 0] + aslant(how, m, cloth.at[some][:, 2])) * (1 if out > 0 else -1)
            cloth.at[some] += (out * eased((0.034 - np.maximum(aside, 0)) / 0.024)
                               * (cloth.at[some][:, 2] < cloth.at[left[first + 3, 0]][2]))[:, None] * normals[some]


# ---- what is sewn to it

def marched(outside, start, way, wide, steps=14):
    """Lines that go from places on a surface along it, each its own way and `wide` metres far: (steps x k x 3)."""
    at, path = start, []
    for _ in range(steps):
        triangle, shares, _ = near(at, outside)
        normal = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
        at = laid_on(outside, at + unit(way - dot(way, normal)[:, None] * normal) * (wide / steps)[:, None], 0.0)
        path.append(at)
    return np.stack(path)


def lapels_on(cloth, m, how, outside, skin, rows=5):
    """The lapels and the collar, one strip along the edge: from the lower end of the left lapel up to its tip, the notch, and on as the collar round behind the neck, where it stands
    before it falls, and down the right side."""
    left, right = m.left_edge[m.first:], m.right_edge[m.first:]
    line, long = np.concatenate([left, m.nape[1:-1], right[::-1]]), len(left)
    at, normal = cloth.at[line], outside.normals[line]
    front = np.abs(m.collar.angle(at))
    front[:long], front[-long:] = 0, 0
    # (`stands_from`: over a high collar of a shirt it lies flat until behind the shoulders, and only there it stands: from which angle on, and over how many degrees it comes up.)
    begins, within = how.get("stands_from", (how["open_from"], 75))
    behind = eased((front - np.radians(begins)) / np.radians(within))
    tip, notch, corner = how["lapel"]
    shape = lambda share: np.interp(share, (0, 0.10, 0.30, 0.55, *NOTCH[:3], 1.0), (0.002, 0.13 * tip, 0.38 * tip, 0.70 * tip, tip, notch, corner, how["collar_wide"]))
    wide = np.concatenate([shape(m.shares), np.full(len(line) - 2 * long, how["collar_wide"]), shape(m.shares)[::-1]])
    # Over the shoulders it is narrower than behind the neck: as wide there it lay out on them like a cape.
    wide *= 1 - how.get("over_shoulders", 0.30) * eased((front - np.radians(45)) / np.radians(35)) * (1 - eased((front - np.radians(105)) / np.radians(50)))
    way = np.gradient(at, axis=0)
    for _ in range(2):
        way[1:-1] = (way[:-2] + 2 * way[1:-1] + way[2:]) / 4
    off = unit(np.cross(unit(way), normal))
    # Tip, notch and corner of the collar lie as on a pattern cut flat: all of them go off the edge the way the lapel does right under its tip. Each by its own way they turned with the neckline, and the corner of the
    # collar hung down over the notch in a tongue.
    under, kept = len(m.shares) - len(NOTCH) - 1, eased((1.0 - m.shares) / (1.0 - NOTCH[3]))[:, None] * (m.shares[:, None] > NOTCH[0] - 1e-9)
    for part, own in ((slice(0, long), slice(None)), (slice(len(line) - long, None), slice(None, None, -1))):
        steady = off[part][own][under]
        off[part] = unit(off[part] + kept[own] * (steady - off[part]))
    up = m.collar.axes[2]
    out = at - m.collar.origin
    out = unit(out - dot(out, up)[:, None] * up)
    stand = (how["rise"] * behind)[:, None]
    if how["blouse"] is not None:
        # The seam climbs from the nape to the shoulders; the fold over it does not. It stands its whole height behind and little at the sides, so it goes round level and no point of it stands up beside the neck.
        stand *= (0.15 + 0.85 * eased((np.degrees(front) - 80) / 80))[:, None]
    path = marched(outside, at, off, wide)
    # From its corner the collar goes round to the back of the neck in one clean line: where the edge it is sewn to turns from up the chest to round the neck its own had a step.
    corner, beyond = long - 4, long + 5
    for number in (-3, -2, -1):
        for part in (path[number], path[number][::-1]):
            one, two = part[corner].copy(), part[beyond].copy()
            t = np.linspace(0, 1, beyond - corner + 1)[:, None]
            way_ = unit(part[beyond + 1] - part[beyond - 0]) * 0.45 * np.linalg.norm(two - one)
            drawn = (1 - t) ** 2 * one + 2 * t * (1 - t) * (two - way_) + t ** 2 * two
            part[corner:beyond + 1] = drawn if len(line) > 2 * beyond + 2 else part[corner:beyond + 1]
    # And its edge goes round in one line, over whatever the shoulder under it does.
    past = np.arange(len(line))
    past = eased((np.minimum(past, past[::-1]) - corner) / 3)[1:-1, None]
    for _ in range(10):
        path[-1][1:-1] += past * ((path[-1][:-2] + 2 * path[-1][1:-1] + path[-1][2:]) / 4 - path[-1][1:-1])
    # In front it goes straight from the corner to the top of the shoulder, as it is cut: bowed, it was a round bib.
    turned_ = np.degrees(front)
    top = int(np.argmax(turned_ > 84)) if (turned_ > 84).any() else 0
    if top > corner + 3:
        share_ = np.linspace(0, 1, top - corner + 1)[:, None]
        for part in (path[-1], path[-1][::-1]):
            chord = part[corner] + share_ * (part[top] - part[corner])
            much_ = STRAIGHT * np.sin(np.pi * share_) ** 0.5
            part[corner:top + 1] += much_ * (chord - part[corner:top + 1])
    path[-1] = laid_on(outside, path[-1], 0.0)
    # At its lower end a lapel comes out of the edge it is folded from.
    start = eased(np.concatenate([m.shares, np.ones(len(line) - 2 * long), m.shares[::-1]]) / 0.10)
    high = start * how.get("proud", PRESSED[0]) + (1 - start) * 0.0004
    # Over the top of the shoulder it lies closest: one sees it from its end there, from before and from behind, and as thick as elsewhere it was a step in the line of the shoulder.
    crest = np.exp(-((np.degrees(front) - 88) / 26) ** 2)
    high = high * (1 - 0.55 * crest)
    edge = laid_on(outside, path[-1], high[:, None])
    b = behind[:, None]
    roll = at + stand * unit(up - how.get("leans", 0.18) * out) + (1 - b) * start[:, None] * (0.0052 * normal - 0.0014 * off) + b * 0.0030 * out
    # The fold it falls over behind the neck is one soft line, though the seam under it is not.
    for _ in range(12):
        soft = (roll[:-2] + 2 * roll[1:-1] + roll[2:]) / 4
        roll[1:-1] += b[1:-1] * (soft - roll[1:-1])
    inner = at + 0.45 * stand * unit(up - how.get("leans", 0.18) * out) + (1 - b) * (0.0012 * normal - 0.0016 * off) - b * 0.0012 * out
    if how["blouse"] is None:
        # The fold lies on the collar of the shirt.
        for _ in range(4):
            gap = np.linalg.norm(roll - laid_on(skin, roll, 0.0), axis=1)
            roll -= (behind * (gap - 0.0118))[:, None] * out
        for _ in range(6):
            roll[1:-1] += b[1:-1] * ((roll[:-2] + 2 * roll[1:-1] + roll[2:]) / 4 - roll[1:-1])
        inner += b * (at + 0.5 * (roll - at) - 0.0008 * out - inner)
    else:
        # Over a blouse too the fold lies by the neck, in one line round: standing straight up from a seam that lies out on the shoulder it left a dark pocket at both corners of the neck, and two horns seen from behind.
        close, front_ = how.get("fold_room", 0.0095), np.degrees(front)
        held = b * eased((front_ - 30) / 30)[:, None]
        for _ in range(4):
            gap = np.linalg.norm(roll - laid_on(skin, roll, 0.0), axis=1)
            roll -= held * np.clip(gap - close, 0, None)[:, None] * out
            for _ in range(8):
                roll[1:-1] += held[1:-1] * ((roll[:-2] + 2 * roll[1:-1] + roll[2:]) / 4 - roll[1:-1])
        roll = np.where(held > 1e-6, off_skin(skin, roll, close - 0.0010), roll)
        for _ in range(3):
            for _ in range(6):
                roll[1:-1] += held[1:-1] * ((roll[:-2] + 2 * roll[1:-1] + roll[2:]) / 4 - roll[1:-1])
            # (Never nearer to the neck than the band of the blouse is thick.)
            roll = np.where(held > 1e-6, off_skin(skin, roll, close - 0.0010), roll)
        # Behind it stands no higher than it is told, however far in it leans.
        roll -= (eased((front_ - 110) / 40) * np.clip(dot(roll - at, up) - 1.1 * stand[:, 0] - 0.0015, 0, None))[:, None] * up
        inner += held * (at + 0.5 * (roll - at) - 0.0008 * out - inner)
    # A sharp fold and a flat leaf: its second row lies right under the fold, and the rest is half as round as cloth that is only turned over. (In even steps it was a thick roll.)
    fine = curve(roll, edge, unit((1 - b) * (off + 0.25 * normal) + b * (0.35 * out - up)), unit(path[-1] - path[-3]), 61)
    straight = roll + np.linspace(0, 1, 61)[:, None, None] * (edge - roll)
    leaf = (0.5 * (fine + straight))[np.round(np.array(LEAF) * 60).astype(int)]
    if how["blouse"] is not None:
        # Over the hollow between the neck and the end of the shoulder the leaf goes straight across, as pressed cloth does: sunk into it, its fold stood up beside it in a point and its edge like a wing.
        chord = straight[np.round(np.array(LEAF) * 60).astype(int)]
        leaf += (held * np.clip(dot(chord - leaf, up), 0, None)[..., None]) * up
    grid = np.full((rows + 3, len(line)), -1)
    grid[-1] = line
    grid = cloth.piece("lapel", grid)
    cloth.at[grid[:-1]] = np.concatenate([leaf[::-1], inner[None]])
    some = grid[1:rows]
    # Over the stand it lies on that, thin at the fold; below the seam on the jacket. (Lifted off the jacket alike all the way up, it stood a finger off its own stand, and the fold was a thick roll with a flat top.)
    rises = roll - at
    tall = np.linalg.norm(rises, axis=1)
    on_it = b[:, 0] > 0.05
    # (A little higher where it bends over the seam: between two of its rows that came through.)
    high = high + (0.0016 if how["blouse"] is not None else 0.0004) * b[:, 0]
    for _ in range(2):
        triangle, shares, place = near(cloth.at[some.ravel()], outside)
        normal_ = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
        over = dot(cloth.at[some.ravel()] - place, normal_)
        along = dot(cloth.at[some] - at, rises) / np.maximum(tall, 1e-6) ** 2
        above = np.clip(along, 0, 1) * on_it
        lift = np.clip(np.broadcast_to(high, some.shape).ravel() - over, 0, 0.012) * (above.ravel() < 1e-6)
        cloth.at[some.ravel()] += lift[:, None] * normal_
        square_ = out - dot(out, unit(rises))[:, None] * unit(rises)
        square_ = unit(square_)
        short = FOLD_THICK + (high - FOLD_THICK) * (1 - above) - dot(cloth.at[some] - (at + above[..., None] * rises), square_)
        cloth.at[some] += (np.clip(short, 0, 0.012) * (above > 1e-6))[..., None] * square_
    if how["blouse"] is not None:
        # Nothing of it lies higher than its fold or its edge: beside the neck the row next to the fold, lifted off the seam, stood up in a point.
        ends = np.maximum(dot(roll, up), dot(cloth.at[grid[0]], up)) + 0.0006
        cloth.at[some] -= (held * np.clip(dot(cloth.at[some], up) - ends, 0, None)[..., None]) * up
    # Folded in no deeper than it is wide: at the lower end that came out beyond the edge of the jacket.
    turned_in(cloth, "lapel edge", grid[0], grid[1], (how.get("lapel_edge", PRESSED[1]) * (1 - 0.50 * crest))[:, None], np.minimum(0.010, 0.5 * wide)[:, None])
    # The whole of it goes as the cloth it is sewn to and lies on: between the two, as far as each place is from them.
    share = np.broadcast_to((np.arange(1, rows + 2) / (rows + 1))[:, None], (rows + 1, len(line)))
    cloth.like.append((grid[1:-1].ravel(), np.stack([np.broadcast_to(grid[0], share.shape), np.broadcast_to(line, share.shape)], axis=-1).reshape(-1, 2),
                       np.stack([1 - share, share], axis=-1).reshape(-1, 2)))
    folded = cloth.pieces["lapel edge"].grid[:3]
    cloth.like.append((folded.ravel(), np.broadcast_to(grid[0], folded.shape).reshape(-1, 1), np.ones((folded.size, 1))))
    m.rims = getattr(m, "rims", []) + [(grid[0], grid[1])]
    # The edge of a lapel is pressed flat: only a soft shade lies beside it, not a line.
    m.over, m.shade_over = [cloth.at[grid[0]]], (0.24, 0.020) if "bold" not in how else (0.46, 0.016)
    rolled(cloth, "lapel")
    m.lapel = grid


def first_met(surface, at, way, start=0.06):
    """How far out along its `way` each place lies under the outermost layer of a surface (metres, less than 0 where it is over it), NaN where there is none."""
    a, b, c = (surface.points[surface.triangles[:, corner]] for corner in range(3))
    far = np.full(len(at), np.nan)
    for k, (place, out) in enumerate(zip(at, way)):
        side = np.cross(-out, c - a)
        size = dot(b - a, side)
        size = np.where(np.abs(size) < 1e-14, np.inf, size)
        off = place + start * out - a
        one, cross = dot(off, side) / size, np.cross(off, b - a)
        two, gone = cross @ -out / size, dot(c - a, cross) / size
        met = gone[(one >= -1e-9) & (two >= -1e-9) & (one + two <= 1 + 1e-9) & (gone >= 0) & (size != np.inf)]
        if len(met):
            far[k] = start - met.min()
    return far


def held_by_the_neck(cloth, m, fold):
    """The fold of the jacket's collar goes with the head and the neck as the fold of the shirt's does that it lies on (`fold`, places of that), and less and less so to its edge, which goes as the shoulders. Where all of
    it went as these the two came apart as soon as the arms hung: a dark gap at both corners of the neck."""
    angle = lambda places: m.collar.angle(cloth.at[places])
    around, order = angle(m.lapel[5]), np.argsort(angle(fold))
    turn = angle(fold)[order]
    after = np.clip(np.searchsorted(turn, around), 1, len(turn) - 1)
    share = np.clip((around - turn[after - 1]) / (turn[after] - turn[after - 1]), 0, 1)
    held = eased((np.degrees(np.abs(around)) - 28) / 24)
    for row, much in ((1, 0.08), (2, 0.24), (3, 0.50), (4, 0.84), (5, 0.95), (6, 0.95), (7, 0.70)):
        places, own = m.lapel[row], much * held
        cloth.like.append((places, np.stack([places, fold[order[after - 1]], fold[order[after]]], axis=1), np.stack([1 - own, own * (1 - share), own * share], axis=1)))


def down_the_neck(skin):
    """Lays the leaf of the shirt's collar as one that is buttoned lies: it falls from its fold close down the neck, its two points on the front of the shirt, and at the sides and behind it goes in under the collar of the
    jacket, that stands close round it. (It once lay out over the lapels; from there round to the back it was a white funnel, wider than the neck by a hand, with a torn edge where it went in.)"""
    def lift(cloth, m, how, grid):
        count, up = how["leaf_rows"], m.collar.axes[2]
        fold = cloth.at[grid[count]]
        held_by_the_neck(cloth, m, grid[count])
        angle = m.collar.angle(fold)
        front = np.degrees(np.abs(angle))
        out = fold - m.collar.origin
        out = unit(out - dot(out, up)[:, None] * up)
        aside = unit(np.cross(up, out)) * np.sign(angle)[:, None]
        aside *= np.sign(dot(aside[:1], fold[:1] - fold[-1:]))
        long = np.interp(front, *np.array(FALLS["long"]).T)
        way = unit(-up + (np.tan(np.radians(FALLS["apart"])) * (1 - eased((front - 10) / 38)))[:, None] * aside)
        steps, high, low, least = 3, *FALLS["over"]
        # (Round behind, where it goes in under the other collar, it lies closer.)
        low = (low + (least - low) * eased((front - 58) / 30))[:, None]
        at, rows = laid_on(skin, fold, 0.0), []
        for step in range(1, count * steps + 1):
            triangle, shares, _ = near(at, skin)
            normal = unit((shares[:, :, None] * skin.normals[skin.triangles[triangle]]).sum(axis=1))
            at = laid_on(skin, at + unit(way - dot(way, normal)[:, None] * normal) * (long / (count * steps))[:, None], 0.0)
            if step % steps == 0:
                rows.append(laid_on(skin, at, high + (low - high) * eased(step / (count * steps) / 0.8)))
        rows = np.stack(rows)[::-1]
        # In one line round, over the sinews of the neck.
        for _ in range(8):
            rows[:, 1:-1] = (rows[:, :-2] + 2 * rows[:, 1:-1] + rows[:, 2:]) / 4
        rows = off_skin(skin, rows.reshape(-1, 3), np.broadcast_to(low[None] - 0.0006, rows.shape[:2] + (1,)).ravel()).reshape(rows.shape)
        m.leaf_short = np.ones(len(fold))
        return rows - cloth.at[grid[:count]]
    return lift


def taut(high, along):
    """The lowest line over all of `high` (rows x k, at the lengths `along`) that sinks nowhere between two of its places: how cloth hangs that is held at its upper end and lies on what stands highest under it."""
    out = np.empty_like(high)
    for column in range(high.shape[1]):
        hull = []
        for place in zip(along[:, column], high[:, column]):
            while len(hull) > 1 and (hull[-1][1] - hull[-2][1]) * (place[0] - hull[-2][0]) <= (place[1] - hull[-2][1]) * (hull[-1][0] - hull[-2][0]):
                hull.pop()
            hull.append(place)
        out[:, column] = np.interp(along[:, column], *zip(*hull))
    return out


def cut_straight(rows, meets, under, off, bow=0.0010, sinks=0.0045, crest=None):
    """The leaf of a collar (`rows`, from its edge up to its fold) with its edge in one line, from the point to where it goes in at the fold of the jacket's (column `meets`): in one plane, bowed once and no more than it takes
    to lie `off` over the jacket, its end `sinks` into the fold (resting on the crest of that it ended in a knob there) or, with a `crest` (the fold, a place for every column), running into that more and more. Laid on the lapel place by place that edge went up and down with all that lies under it: from three quarters it was scalloped."""
    rows = rows.copy()
    count = len(rows)
    share = np.linspace(1, 0, count + 1)[:count, None, None]
    sides, high = (np.arange(meets + 1), -1 - np.arange(meets + 1)), bow
    lines = []
    for columns in sides:
        edge = rows[0, columns]
        long = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1)))
        t = long / long[-1]
        triangle, shares, on_it = near(edge[-1:], under)
        end = on_it[0] - sinks * unit((shares[:, :, None] * under.normals[under.triangles[triangle]]).sum(axis=1))[0]
        line = edge[0] + t[:, None] * (end - edge[0])
        if crest is not None:
            much = eased((t - 0.25) / 0.50)[:, None]
            line = line + much * (crest[columns] - 2.2 * sinks * t[:, None] * (edge[-1] - end) / max(np.linalg.norm(edge[-1] - end), 1e-9) - line)
        along = unit(edge[-1] - edge[0])
        triangle, shares, _ = near(line, under)
        normal = unit((shares[:, :, None] * under.normals[under.triangles[triangle]]).sum(axis=1))
        # One way out for the whole of it, square to the line.
        out = normal[1:-1].mean(axis=0)
        out = unit(out - (out @ along) * along)
        need = first_met(under, line, np.broadcast_to(out, line.shape), 0.05)
        need, round_ = np.where(np.isfinite(need), need + off, 0), 4 * t * (1 - t)
        inner = (t > 0.12) & (t < 0.88)
        # (Both alike, the one that lies over the thicker lapel says how much.)
        high = min(max(high, (need[inner] / round_[inner]).max(initial=0.0)), 0.012)
        lines.append((line, round_[:, None] * out))
    for columns, (line, bowed) in zip(sides, lines):
        rows[:, columns] += share * (line + high * bowed - rows[0, columns])[None]
    return rows


def out_over_the_lapels(skin):
    """Lays the leaf of the shirt's collar with its two points out on the lapels. Round behind and at the sides it is as close to the neck as the other (`down_the_neck`); in front it hangs taut from its fold over the edge
    of the jacket and lies flat on that. Between the two its edge comes up to the very fold of the jacket's collar and goes in behind it there: a leaf that sank through the jacket little by little showed a torn edge."""
    def lift(cloth, m, how, grid):
        count, up, fine = how["leaf_rows"], m.collar.axes[2], 40
        cut_ = OPEN_OVER if how.get("unbuttoned") else OUT_OVER
        fold = cloth.at[grid[count]]
        held_by_the_neck(cloth, m, grid[count])
        angle = m.collar.angle(fold)
        front = np.degrees(np.abs(angle))
        out = fold - m.collar.origin
        out = unit(out - dot(out, up)[:, None] * up)
        aside = unit(np.cross(up, out)) * np.sign(angle)[:, None]
        aside *= np.sign(dot(aside[:1], fold[:1] - fold[-1:]))
        way = unit(-up + (np.tan(np.radians(cut_["apart"])) * (1 - eased((front - cut_["begins"]) / 38)))[:, None] * aside)
        jacket_ = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("front", "back", "lapel"))
        jacket_.normals = normals_of(jacket_.points, jacket_.triangles)

        def on_the_skin(places):
            triangle, shares, at = near(places.reshape(-1, 3), skin)
            return at.reshape(places.shape), unit((shares[:, :, None] * skin.normals[skin.triangles[triangle]]).sum(axis=1)).reshape(places.shape)

        def standing(places, normals):
            """How high the jacket stands over these places of the skin, alike on both sides, 0 where there is none."""
            high = np.nan_to_num(first_met(jacket_, places.reshape(-1, 3), normals.reshape(-1, 3), 0.05), nan=0.0).reshape(places.shape[:2])
            high = np.maximum(high, high[:, ::-1])
            return high * (high > 0.004)

        def walked(long):
            """Down the skin from under the fold, each column as far as its leaf is long."""
            (at, normal), out_ = on_the_skin(fold), []
            for _ in range(fine + 1):
                out_.append((at, normal))
                at, normal = on_the_skin(at + unit(way - dot(way, normal)[:, None] * normal) * (long / fine)[:, None])
            return tuple(np.stack(some) for some in zip(*out_))
        told = np.interp(front, *np.array(cut_["long"]).T)
        begin, end = cut_["crosses"]
        # How far down the fold of the jacket's collar lies, column by column.
        far = walked(np.full(len(fold), 0.060))
        high = standing(*far)
        first = np.where((high > 0).any(axis=0), (high > 0).argmax(axis=0), fine) * 0.060 / fine
        first = np.minimum(first, first[::-1])
        for _ in range(2):
            first[1:-1] = np.minimum(first[1:-1], (first[:-2] + 2 * first[1:-1] + first[2:]) / 4)
        inside = np.minimum(np.interp(front, *np.array(FALLS["long"]).T), first + 0.012)
        long = told + (np.minimum(told, first - 0.0040) - told) * eased((front - begin + 12) / 12)
        long = np.where(front < end, long, long + (inside - long) * eased((front - end) / 12))
        long[1:-1] = (long[:-2] + 2 * long[1:-1] + long[2:]) / 4
        long = np.maximum((long + long[::-1]) / 2, 0.010)
        ends = walked(long)[0][-1]
        # Cut in one line, bowed by a hair, from the point to where it meets the fold of the jacket.
        meets = int(np.argmin(np.abs(front[:len(front) // 2] - (begin + end) / 2)))
        for column in (meets, len(front) - 1 - meets):
            ends[column] = far[0][(high[:, column] > 0).argmax(), column]
        gone = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(fold[:meets + 1], axis=0), axis=1)))
        gone = (gone / gone[-1])[:, None]
        for part in (slice(0, meets + 1), slice(-1, -meets - 2, -1)):
            line = ends[part][0] + gone * (ends[part][-1] - ends[part][0])
            ends[part] = line - 0.0012 * 4 * gone * (1 - gone) * unit(line - fold[part])
        gone = np.linspace(0, 1, fine + 1)[:, None]
        start = on_the_skin(fold)[0]
        places, normals = on_the_skin(start + gone[..., None] * (ends - start))
        for _ in range(8):
            normals[:, 1:-1] = (normals[:, :-2] + 2 * normals[:, 1:-1] + normals[:, 2:]) / 4
        normals, long = unit(normals), np.linalg.norm(ends - start, axis=1)
        high = standing(places, normals)
        # (Round behind it lies closer, well inside of the jacket's.)
        (top, low, _), close = FALLS["over"], eased((front - 56) / 22)
        own = top + (low - top) * eased(gone / 0.8)
        own = own + (cut_["behind"] - own) * close
        # Nor nearer than the stand it falls over: that stands off a thick neck, and came through the leaf right under the fold.
        stand = SimpleNamespace(points=cloth.at.copy(), triangles=np.concatenate([np.stack([a, b, c], axis=-1).reshape(-1, 3) for a, b, c in
                                ((grid[count:-1, :-1], grid[count:-1, 1:], grid[count + 1:, 1:]), (grid[count:-1, :-1], grid[count + 1:, 1:], grid[count + 1:, :-1]))]))
        stand.normals = normals_of(stand.points, stand.triangles)
        within = np.nan_to_num(first_met(stand, places.reshape(-1, 3), normals.reshape(-1, 3), 0.03), nan=-np.inf).reshape(places.shape[:2])
        ahead = np.minimum(np.arange(len(front)), np.arange(len(front))[::-1])
        own = np.where(ahead <= meets, np.maximum(own, np.maximum(within, within[:, ::-1]) + 0.0024), own)
        # (Where it meets the fold its corner rests on the very crest of that, and the next column is inside.)
        rests = (how["thick"] + cut_["off"]) * np.where(ahead == meets, 0.5, 1.0)
        under = np.where((high > 0) & (ahead <= meets), high + rests, 0)
        # The columns beside each other as one, and no column lower than what lies between them.
        under[:, 1:-1] = np.maximum(under[:, 1:-1], np.minimum(under[:, :-2], under[:, 2:]))
        hangs = taut(np.maximum(own, under), gone * long)
        for _ in range(3):
            hangs[:, 1:-1] = np.maximum((hangs[:, :-2] + 2 * hangs[:, 1:-1] + hangs[:, 2:]) / 4, np.maximum(own, under)[:, 1:-1])
        row = np.linspace(fine, 0, count + 1).round().astype(int)[:count]
        rows = places[row] + hangs[row][..., None] * normals[row]
        # Both points alike, though one lapel lies over the other.
        rows = (rows + rows[:, ::-1] * FLIP) / 2
        at = np.minimum((standing(*far) > 0).argmax(axis=0), fine)
        fold_at = far[0][at, np.arange(len(front))] + standing(*far)[at, np.arange(len(front)), None] * far[1][at, np.arange(len(front))]
        fold_at = (fold_at + fold_at[::-1] * FLIP) / 2
        rows = cut_straight(rows, meets, jacket_, how["thick"] + cut_["off"], crest=fold_at if how.get("unbuttoned") else None)
        rows = (rows + rows[:, ::-1] * FLIP) / 2
        # It falls from its fold from the first: where a thick neck goes out flat into the shoulders its first row stood higher than that, and a slit ran along between the two.
        down = np.arange(count, 0, -1)[:, None] * 0.0012
        rows -= np.maximum(rows @ up - (fold @ up - down), 0)[..., None] * up
        # It goes as the jacket where it lies on it, and towards the fold as that.
        triangle, shares, _ = near(rows.reshape(-1, 3), jacket_)
        # (All of a leaf alike, or its straight edge went up and down again as soon as the arms hung.)
        lies = np.clip((meets + 1 - ahead) / 2, 0, 1) * (high > 0)[:, ahead <= meets].any()
        much = (lies * np.linspace(1, 0, count + 1)[:count, None] ** 0.5).reshape(-1, 1)
        cloth.like.append((grid[:count].ravel(), np.concatenate([jacket_.triangles[triangle], np.broadcast_to(grid[count], (count, len(fold))).reshape(-1, 1)], axis=1), np.concatenate([much * shares, 1 - much], axis=1)))
        m.leaf_short = np.ones(len(fold))
        return rows - cloth.at[grid[:count]]
    return lift


def shirt_collar(cloth, m, how, base, skin):
    """The collar of the shirt, cut when the lapels are there that it lies on."""
    rims = m.rims
    how.update({word: SHIRT_COLLAR[word] for word in ("leaf_side", "leaf")})
    collar_on(cloth, m, {**how, **SHIRT_COLLAR, "open_from": how["collar_from"]}, base, (out_over_the_lapels if how["collar_out"] else down_the_neck)(skin))
    m.rims = m.rims + rims
    rolled(cloth, "collar")
    # In front one sees only as much of the stand under the two points as the button holds.
    grid = m.collar_grid
    front = np.degrees(np.abs(m.collar.angle(cloth.at[grid[how["leaf_rows"]]])))
    if how.get("unbuttoned"):
        # (Of one that is open its corners looked out from under the two leaves, as a second small collar.)
        much = (1 - eased((front - 42) / 24))[:, None]
        for row, share in ((-1, 0.97), (-2, 0.80)):
            # (A little nearer to the neck than that: between two places of a thick one it looked out of the leaf.)
            inward = unit(m.collar.origin - cloth.at[grid[-3]] - dot(m.collar.origin - cloth.at[grid[-3]], m.collar.axes[2])[:, None] * m.collar.axes[2])
            cloth.at[grid[row]] += share * much * (cloth.at[grid[-3]] + 0.0024 * inward - 0.0040 * m.collar.axes[2] - cloth.at[grid[row]])
        # And the band under it ends well below its fold, as soon as that is over it: as high as the fold it came through it in bits of another shade, and where a leaf begins stood out at its corner.
        up, fold = m.collar.axes[2], cloth.at[grid[how["leaf_rows"]]]
        some = np.unique(cloth.pieces["band"].grid[cloth.pieces["band"].grid >= 0])
        angle, folds = np.degrees(m.collar.angle(cloth.at[some])), np.degrees(m.collar.angle(fold))
        order = np.argsort(folds)
        over = cloth.at[some] @ up - np.interp(angle, folds[order], (fold @ up)[order], period=360) + 0.0055
        cloth.at[some] -= (np.maximum(over, 0) * eased((np.abs(angle) - np.abs(folds).min() + 1) / 5))[:, None] * up
        cloth.plain["collar edge"] = "under collar"
        return
    cloth.at[grid[-1]] += (0.75 * (1 - eased((front - 16) / 30)))[:, None] * (cloth.at[grid[-2]] - cloth.at[grid[-1]])
    cloth.plain["collar edge"] = "under collar"


def collar_of(shirt):
    """The colour of the collar of what is worn under a jacket."""
    of_cloth = [colour for name, colour in shirt["colours"].items() if name != "button" and np.shape(colour) == (3,)]
    return shirt["colours"].get("collar") or max(of_cloth, key=sum)


def blouse_end(look, how):
    """How high a blouse ends that is worn in the trousers: well under where they do, or on who has long legs a strip of skin would show between the two."""
    return min(stands_at(look, how["blouse"]), toon_legs.waist_of(look) - 0.015)


def blouse_in(cloth, below, room=0.0045):
    """What is worn under an open jacket goes in behind the front of the trousers or the skirt: where both lay on the skin, now one and now the other was in sight, and the blouse ended in teeth."""
    names = [name for name in ("front", "left", "right", "band", "waistband") if name in below.pieces]
    front = SimpleNamespace(points=below.at, triangles=below.triangles(*names))
    grid = cloth.pieces["bib"].grid
    some = np.unique(np.concatenate([grid[grid >= 0].ravel(), cloth.pieces["under hem"].grid.ravel()]))
    middle = np.abs(below.at[:, 0]) < 0.05
    edge = below.at[np.unique(front.triangles)]
    edge = edge[np.abs(edge[:, 0]) < 0.05][:, 2].max() if middle.any() else -np.inf
    some = some[cloth.at[some, 2] < edge + 0.060]
    if len(some):
        places = cloth.at[some]
        met = met_from_the_front(front, places[:, 0], np.minimum(places[:, 2], edge - 0.006))
        cloth.at[some, 1] = np.maximum(places[:, 1], met[:, 1] + room - 0.45 * np.maximum(places[:, 2] - edge - 0.004, 0))


def worn_under(cloth, m, look, how, base, outside):
    """What one sees of a shirt or of a blouse in the opening: a front that goes on under both edges, up to a band round the neck; the shirt closed, with its collar."""
    left = cloth.at[m.left_edge]
    left[:, 0] += aslant(how, m, left[:, 2])
    if how["blouse"] is None:
        # Down to under the button, that closes the jacket.
        # (Wider below: there the lapels of somebody broad stand off and one saw the skin beside a narrow front; and narrower than its lower edge, the front was folded over beside its buttons.)
        sides = left[m.first:].copy()
        sides[:, 0] += 0.036 + 0.012 * np.cos(np.linspace(0, np.pi / 2, len(sides)))
        sides[:, 0] = np.maximum(sides[:, 0], 0.040)
        low = np.stack([np.linspace(-0.030, 0.030, 5), np.zeros(5), np.full(5, left[m.first, 2] - 0.030)], axis=1)
    else:
        height = blouse_end(look, how)
        if how.get("zips"):
            # (Always down to under where the jacket closes: over a belly that point lies lower than a waist, and there his skin was seen in the opening.)
            height = min(height, left[m.first, 2] - 0.030)
        sides = left[left[:, 2] > height + 0.015] + (0.034 if not how.get("aslant") else 0.048, 0, 0)
        half_ = np.interp(height, left[:, 2], left[:, 0]) + 0.036
        low = np.stack([np.linspace(-half_, half_, 9), np.zeros(9), np.full(9, height)], axis=1)
    sides = even_steps(sides, 9)
    # The upper ends lie on the shoulders, beside the neck.
    place = met_near(base, sides)
    line = np.concatenate([place[::-1] * FLIP, met_from_the_front(base, low[:, 0], low[:, 2]), place])
    under_shirt(cloth, m, look, how, outside, None, rows=9 if how["blouse"] is None else 16, low=line, base=base, tucked=None if how["blouse"] is None else TUCKED)
    grid = cloth.pieces["bib"].grid
    if how["blouse"] is None:
        # At the foot of the opening the shirt lies right behind the two edges, as one drawn in by the button does: down on the skin it was the ground of a deep slot there, a few broken points of white in the dark.
        some = np.unique(grid[:-2])
        ahead = met_from_the_front(outside, cloth.at[some, 0], cloth.at[some, 2])
        edge = np.interp(cloth.at[some, 2], left[m.first - 2:, 2], left[m.first - 2:, 1])
        aside = np.interp(cloth.at[some, 2], left[m.first - 2:, 2], left[m.first - 2:, 0])
        to = np.where(np.abs(cloth.at[some, 0]) < aside, edge, np.maximum(ahead[:, 1], edge)) + 0.0085
        cloth.at[some, 1] += eased((left[m.first, 2] + 0.100 - cloth.at[some, 2]) / 0.080) * np.minimum(to - cloth.at[some, 1], 0)
    if how["blouse"] is not None:
        # In the trousers it lies on the skin, up to a little over their edge.
        some = grid[:2, len(place):len(place) + len(low)]
        cloth.at[some] = laid_on(look.skin, cloth.at[some].reshape(-1, 3), 0.0018).reshape(some.shape + (3,))
    flattened(cloth, ("bib",), {"bib": (0, 0.25, 1)}, grid[0, grid.shape[1] // 2], {"bib": grid.shape[1] // 2})
    if how["blouse"] is None:
        some = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("bib", "band"))
        some.normals = normals_of(some.points, some.triangles)
        top, end = cloth.at[m.throat[:-1]][:, 2].min(), left[m.first, 2]
        # The first holds the collar, the others follow as far apart as any two of them: one close under it looked like a button sewn on twice.
        for number, height in enumerate(np.arange(top + (-0.009 if how.get("vee") else 0.009), end + 0.060, -0.042)):
            place = met_from_the_front(some, np.zeros(1), np.array([height]))[0]
            button_at(cloth, f"button shirt {number}", place, some, how["shirt_button"], 0.0006, plain="under button")
    else:
        part = slice(len(place), len(place) + len(low))
        turned_in(cloth, "under hem", grid[0, part], grid[1, part], how["thick"], 0.012)
        cloth.plain["under hem"] = "under"
    rolled(cloth, "band")


def tie_on(cloth, m, look, how):
    """A tie on the front of the shirt: the knot between the two points of the collar, and the blade, that widens on its way down till it goes in under the button."""
    front = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("bib", "band"))
    front.normals = normals_of(front.points, front.triangles)
    top = cloth.at[m.throat[:-1]]
    top = top[top[:, 1].argmin(), 2] + 0.35 * how["band"] + 0.008
    end = cloth.at[m.left_edge][m.first, 2] - 0.026
    # Rows from below up: (height, half as wide, how far off the shirt).
    knot = 0.034
    rows = [(end, 0.0310, 0.0022), *((end + share * (top - knot - end), 0.0310 - 0.0175 * share, 0.0030 + 0.0012 * share) for share in np.linspace(0.12, 0.94, 8)),
            (top - knot + 0.0010, 0.0120, 0.0036), (top - knot - 0.0010, 0.0142, 0.0080), (top - 0.60 * knot, 0.0165, 0.0104), (top - 0.15 * knot, 0.0180, 0.0080), (top + 0.0020, 0.0170, 0.0030)]
    across = np.array([-1.0, -0.93, -0.45, 0.0, 0.45, 0.93, 1.0])
    proud = np.array([-0.0008, 0.80, 0.95, 1.0, 0.95, 0.80, -0.0008])
    grid = cloth.piece("tie", np.full((len(rows), 7), -1))
    for row, (height, half_, lift) in enumerate(rows):
        x = across * half_
        at = met_from_the_front(front, x, np.full(7, height))
        # Straight over what is hollow between its two sides.
        at[:, 1] = np.minimum(at[:, 1], np.interp(x, x[[0, 3, 6]], at[[0, 3, 6], 1]))
        # Right under the knot the blade is pinched: a dimple in the middle, between two soft folds.
        pinch = 0.0060 * {9: 1.0, 8: 1.0, 7: 0.55, 6: 0.2}.get(row, 0.0)
        cloth.at[grid[row]] = at + np.stack([0 * x, -(lift + 0.7 * pinch) * proud + pinch * (np.abs(across) < 0.1), 0 * x], axis=1)
    cloth.pair(grid, grid[:, ::-1])
    rolled(cloth, "tie")
    # It goes as the shirt under it.
    triangle, shares, _ = near(cloth.at[grid.ravel()], front)
    cloth.like.append((grid.ravel(), front.triangles[triangle], shares))
    for name in [name for name in cloth.pieces if name.startswith("button shirt")]:
        # (The buttons are under it.)
        cloth.at[cloth.pieces[name].grid] += np.array([0.0, 0.006, 0.0])


def cuffs_on(cloth, m, look, how):
    """The cuffs of the shirt, that come a little out of the sleeves."""
    m.cuffs = []
    for name in ("left", "right"):
        sleeve = cloth.pieces[name].grid
        ring = cloth.at[sleeve[0]]
        middle = ring[:-1].mean(axis=0)
        way = unit(middle - cloth.at[sleeve[3, :-1]].mean(axis=0))
        far = ring - middle
        far -= dot(far, way)[:, None] * way
        less = 1 - 0.0062 / np.linalg.norm(far, axis=1, keepdims=True)
        grid = np.full((4, sleeve.shape[1]), -1)
        grid[:, :-1] = cloth.piece(f"{name} cuff", grid[:, :-1])
        grid[:, -1] = grid[:, 0]
        cloth.piece(f"{name} cuff", grid)
        for row, gone in enumerate((how["sleeve_ends"], 0.4 * how["sleeve_ends"], -0.004, -0.022)):
            places = off_skin(look.skin, middle + gone * way + less * far, 0.0030)
            cloth.at[grid[row]] = places
        turned_in(cloth, f"{name} cuff hem", grid[0], grid[1], 0.0030, 0.010)
        cloth.hidden.add(f"{name} cuff")
        cloth.plain[f"{name} cuff"] = cloth.plain[f"{name} cuff hem"] = "under"
        m.cuffs.append(grid[0])


def edges_in(cloth, m, how):
    """The edge of the whole jacket folded in, as one: down the left side from its lapel, along the hem and up the right side; and those of the sleeves."""
    left, right = m.front[:, m.front.shape[1] // 2:], m.front[:, m.front.shape[1] // 2 - 1::-1]
    down = slice(m.first, 0, -1)
    ring = np.concatenate([left[down, 0], left[0], m.back[0, 1:-1], right[0, ::-1], right[1:m.first + 1, 0]])
    above = np.concatenate([left[down, 1], [left[1, 1]], left[1, 1:], m.back[1, 1:-1], right[1, :0:-1], [right[1, 1]], right[1:m.first + 1, 1]])
    thick = how["thick"]
    if how.get("edge"):
        # (It grows out of the end of each lapel, not at once: that was a step there.)
        beside = np.minimum(np.arange(len(ring)), np.arange(len(ring))[::-1])[:, None]
        thick = thick + (how["edge"] - thick) * eased(beside / 3.0)
    turned_in(cloth, "hem", ring, above, thick, how["folded"])
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        turned_in(cloth, f"{name} hem", grid[0], grid[1], how["thick"], how["folded"])


def on_the_map(cloth, m, x, z):
    """Where on the map of the front the places are that one sees from in front at (x, z)."""
    front = cloth.pieces["front"]
    surface = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front"))
    flat = np.zeros((len(cloth.at), 2))
    flat[front.grid[front.grid >= 0]] = front.uv[front.grid >= 0]
    triangle, shares, _ = near(met_from_the_front(surface, x, z), surface)
    return (shares[:, :, None] * flat[surface.triangles[triangle]]).sum(axis=1)


def flaps_on(cloth, m, how, normals):
    """The flaps of the two pockets, flat, with an edge as thick as their cloth that goes down into the front (one that ended on it now lay over a face of the mesh and now under it, and was torn): they are sewn on along their upper edge and lie on the front, lower at the sides than at the middle."""
    aside, share, half_, deep = how["flaps"]
    height = m.low + share * (m.hole[0][2] - m.low)
    front = cloth.at[m.front[m.front >= 0]]
    aside = aside * np.abs(front[np.abs(front[:, 2] - height) < 0.03][:, 0]).max()
    proud = how.get("flap_proud")
    across, down = np.array([-1.0, -0.985, -0.5, 0.0, 0.5, 0.985, 1.0]) * half_, np.array([-deep, -0.980 * deep, 0.0, 0.0012])
    if proud:
        # (Of thick cloth: it lies close under its seam, fills out over what is under it and stands off at its lower edge, that is round.)
        across, down = np.array([-1.0, -0.960, -0.80, -0.55, -0.28, 0.0, 0.28, 0.55, 0.80, 0.960, 1.0]) * half_, np.array([-deep - 0.0006, -deep, -0.925 * deep, -0.66 * deep, -0.30 * deep, 0.0, 0.0012])
    for name, side in (("flap left", 1.0), ("flap right", -1.0)):
        at = on_the_map(cloth, m, np.array([side * aside]), np.array([height]))[0]
        flat = np.stack(np.broadcast_arrays(across[None], down[:, None]), axis=-1).copy()
        high = np.full(flat.shape[:2], -0.0012)
        if proud:
            # Its two lower corners are round, and its sides stand off as its lower edge does.
            corner = 0.0085 * (1 - np.sqrt(np.clip(1 - np.clip((np.abs(across) - half_ + 0.0085) / 0.0085, 0, 1) ** 2, 0, 1)))
            flat[:3, :, 1] += corner
            high[1:6, 1:-1] = proud * np.array([0.62, 1.0, 0.95, 0.78, 0.42])[:, None]
            high[1:6, (1, -2)] *= 0.80
        else:
            flat[0, (0, -1), 1], flat[1, (0, -1), 1], flat[1, (1, -2), 1] = -0.93 * deep, -0.90 * deep, -0.955 * deep
            high[1:3, 1:-1] = 0.0030
        flat[..., 1] -= 0.07 * side * flat[..., 0]
        sewn_on(cloth, name, "front", flat + at, high, normals)


def square_on(cloth, m, how, normals):
    """A square of silk in the breast pocket: two folded corners of it, full and soft, the one behind taller and leaning the other way; each comes out of the pocket in pleats and is round along its edge."""
    flat = cloth.pieces["welt"].uv
    low, share = flat[-1, 1:-1], np.linspace(0, 1, len(flat[-1]) - 2)
    up, over = np.array([-0.0040, 0.10, 0.45, 0.70, 0.90, 1.0, 0.97]), np.array([0.55, 0.85, 1.0, 1.0, 0.80, 0.30, -0.35])
    for name, first, last, peak, tall, lean, out in (("square behind", 0.34, 0.93, 0.60, 0.0270, 0.0040, 0.0034), ("square", 0.08, 0.70, 0.42, 0.0215, -0.0040, 0.0072)):
        across = np.linspace(0, 1, 13)
        foot = np.stack([np.interp(first + (last - first) * across, share, low[:, axis]) for axis in (0, 1)], axis=1)
        # How high it is from one side to the other: a corner with round flanks, not a tooth.
        aside = np.where(across < peak, (peak - across) / peak, (across - peak) / (1 - peak))
        high = tall * (0.10 + 0.90 * (1 - aside ** 1.6) ** 0.90)
        rows = np.repeat(foot[None], len(up), axis=0)
        rows[0, :, 1] += up[0]
        rows[1:, :, 1] += up[1:, None] * high
        # Drawn together towards the point, that leans a little.
        middle = foot[:, 0].min() + peak * np.ptp(foot[:, 0]) if foot[-1, 0] > foot[0, 0] else foot[:, 0].max() - peak * np.ptp(foot[:, 0])
        rows[1:, :, 0] += up[1:, None] * (lean * high / tall - 0.10 * (foot[:, 0] - middle))
        # The pleats: broad above, close at the pocket, and lying flat at both sides.
        pleats = np.cos(2 * np.pi * (2.0 * across - peak * 2.0))
        full = out * over[:, None] * (1 - 0.75 * aside ** 4) + 0.0017 * pleats * np.clip(over, 0, 1)[:, None] * (1 - aside ** 2)
        # (Its foot behind the edge of the pocket: farther out it came through the strip.)
        full[0], full[-1] = 0.0010, -0.0010
        full[1] = np.minimum(full[1], 0.0030)
        sewn_on(cloth, name, "front", rows, full, normals)
        cloth.plain[name] = "square"
        cloth.hidden.add(name)


def vent_on(cloth, m, how, normals):
    """The slit in the back, made as it is: the one side goes on over the other by three fingers and lies flat on it, with an edge as thick as its cloth down the middle, up to where the two are sewn together. (Drawn on the
    map alone it was a dark line.)"""
    piece = cloth.pieces["back"]
    column = piece.uv.shape[1] // 2
    height, middle = cloth.at[piece.grid[:, column], 2], piece.uv[:, column]
    end = np.interp(m.low + how["vent"] * (m.hole[0][2] - m.low), height, middle[:, 1])
    m.vent = np.stack([np.interp(np.linspace(middle[0, 1], end, 9), middle[:, 1], middle[:, 0]), np.linspace(middle[0, 1], end, 9)], axis=1)
    rows = m.vent[[0, 0, 0, 3, 6, 7, 8]] + np.array([0.0002, 0.0012, 0.0070, 0, 0, 0, 0])[:, None] * (0, 1)
    flat = rows[:, None] + np.array([-0.046, -0.026, -0.0012, 0.0])[None, :, None] * (1, 0)
    # (Its lower rim is a narrow row by itself, or the whole corner took the shade of it. It opens towards the hem by a hair, and it rises out of the cloth little by little, on the far side and at its upper end.)
    high = np.array([-0.0016, 0.0010, 0.0030, -0.0014])[None] * np.array([0, 1.85, 1.8, 1.3, 0.9, 0.6, 0])[:, None]
    high[(0, -1), :] = -0.0014
    sewn_on(cloth, "vent", "back", flat, high, normals)
    # The side under it swings away: its corner is lifted, and beside the edge of the other the hem has a nick.
    corner = cloth.pieces["back"].grid[0, column]
    cloth.at[corner] += (cloth.at[cloth.pieces["back"].grid[1, column]] - cloth.at[corner]) * min(how["opens"] / np.linalg.norm(cloth.at[cloth.pieces["back"].grid[1, column]] - cloth.at[corner]), 0.7)


def welt_on(cloth, m, how, normals):
    """The breast pocket on the wearer's left: a slanting strip that stands on the chest, right beside the lapel."""
    beside_, share, half_, deep = how["welt"]
    height = m.low + share * (m.hole[0][2] - m.low)
    long = len(m.left_edge) - m.first
    edge = cloth.at[m.lapel[0, :long]]
    middle = edge[np.abs(edge[:, 2] - height) < 0.03][:, 0].max() + beside_ + half_
    # (On a narrow chest it ends before the sleeve begins.)
    middle = min(middle, cloth.at[m.left][:, 0].min() - half_ - 0.004)
    at = on_the_map(cloth, m, np.array([middle]), np.array([height]))[0]
    across, up = np.array([-1.0, -0.985, -0.5, 0.0, 0.5, 0.985, 1.0]) * half_, np.array([-0.0006, 0.03, 0.97, 1.0]) * deep
    flat = np.stack(np.broadcast_arrays(across[None], up[:, None]), axis=-1).copy()
    flat[..., 1] += 0.16 * flat[..., 0]
    high = np.full(flat.shape[:2], -0.0012)
    high[1:3, 1:-1] = 0.0046
    sewn_on(cloth, "welt", "front", flat + at, high, normals)


def buttoned(cloth, name, start, outside, wide, sides=18, rim=True):
    """A button of a jacket: a round plate with a rim that stands up round a hollow, or, as small as those of a sleeve, only domed."""
    button_at(cloth, name, start, outside, wide, 0.0004, sides=sides)
    if rim:
        grid = cloth.pieces[name].grid
        middle = cloth.at[grid[-1, 0]].copy()
        normal = unit(np.cross(cloth.at[grid[1, 0]] - middle, cloth.at[grid[1, sides // 4]] - middle))
        flat = cloth.at[grid[0, :-1]] - middle
        low = flat - dot(flat, normal)[:, None] * normal
        base = middle - 0.0022 * normal
        for row, (share, high) in enumerate(((1.0, 0.0002), (0.98, 0.0032), (0.70, 0.0036), (0.0, 0.0014))):
            cloth.at[grid[row, :-1]] = base + share * low + high * normal


def sleeve_buttons(cloth, m, look, how):
    """The small buttons in a row on each cuff, behind on the outer side."""
    count, apart, wide = how["sleeve_buttons"]
    m.sleeve_row = {}
    for name, side in (("left", "Left"), ("right", "Right")):
        grid = cloth.pieces[name].grid
        sleeve = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles(name))
        sleeve.normals = normals_of(sleeve.points, sleeve.triangles)
        ring = cloth.at[grid[0, :-1]]
        middle, up = ring.mean(axis=0), unit(look.joints[side + "ForeArm"] - look.joints[side + "Hand"])
        # Behind and a little to the outside, where the seam of a sleeve ends.
        out = np.array([0.75 if side == "Left" else -0.75, 1.0, 0.0])
        out = unit(out - (out @ up) * up)
        for number in range(count):
            start = middle + (0.014 + number * apart) * up + 0.055 * out
            buttoned(cloth, f"{name} button {number}", start, sleeve, wide, sides=7, rim=False)


# ---- the garment

def paunch_of(look, m):
    """How much of a belly he has whom a jacket is cut for (0..1): how wide he is between the hips and the arms, against how far apart his shoulders are."""
    at = without_arms(look)
    at = at.points[np.unique(at.triangles)]
    waist = at[np.abs(at[:, 2] - (m.hem + 0.62 * (look.pit - m.hem))) < 0.03]
    return float(eased((np.abs(waist[:, 0]).max() / abs(look.joints["LeftArm"][0]) - 0.80) / 0.30))


def padded(cloth, look, pads, reach=0.075):
    """The shoulders of a suit: over the end of each shoulder the cloth stands up and out by `pads` (metres), softly round it, so that its line goes on level and turns down in a corner."""
    up, out = pads
    for side, name in ((1, "LeftArm"), (-1, "RightArm")):
        top = look.joints[name] + np.array([side * 0.012, 0.0, 0.050])
        much = np.exp(-((np.linalg.norm((cloth.at - top) * (1.0, 0.75, 0.9), axis=1) / reach) ** 2))
        cloth.at += much[:, None] * np.array([side * out, 0.0, up])


def jacket(look, how):
    """A jacket, closed or open, and what one sees of what is worn under it."""
    how.update({word: value for word, value in TAILORED.items() if word not in how})
    if how["blouse"] is None:
        how.update(HUGGED)
    how.update(how.get("fitted") or {})
    how["unbuttoned"] = how["blouse"] is None and how["collar_out"] and "tie" not in how["colours"]
    if how["unbuttoned"]:
        how.update(UNBUTTONED)
    if how.get("polo"):
        # Whoever asks for a high neck gets it, whatever neck the blouse has otherwise.
        how["vee"] = None
    cloth, m = cut_top(look, how)
    long_sleeves(cloth, m, look, how, rows=21)
    settled(cloth, m, look, how)
    taken_in(cloth, m)
    names = ("front", "back", "left", "right")
    base = closed_to_the_neck(cloth, m, look, how)
    m.low = m.hem
    # On a man with a belly the tailor makes the shoulders and the chest broader, so that the belly is not what is widest, and under it the cloth goes in again to the hem: cut to his girth all the way down it was a box.
    how["paunch"] = paunch_of(look, m) if how.get("pads") else 0.0
    shaped(cloth, m, how)
    set_off(cloth, m, look, how)
    if how["blouse"] is not None:
        hung_behind(cloth, m, how)
    falls_close(cloth, m, look, how)
    tailored_sleeves(cloth, m, look, how)
    # Moved out along its normals the cloth of the armpit ran into itself.
    into_the_armholes(cloth, m)
    if how.get("pads"):
        padded(cloth, look, (how["pads"][0] - PAUNCH["lower"] * how["paunch"], how["pads"][1] + PAUNCH["shoulders"] * how["paunch"]), 0.075 + 0.015 * how["paunch"])
    set_in(cloth, m, look, how)
    round_the_shoulder(cloth, m, look)
    over_the_chest(cloth, m, look, how)
    lay_top(cloth, m)
    # `elbows`: how much deeper and broader than on everybody the folds of the sleeves are.
    much = max(how.get("elbows", 1.0), 0.8)
    folds_ = [(name, line, high * much, wide * much ** 0.5, *words) for name, line, high, wide, *words in SLEEVE_FOLDS]
    pulls = from_the_button(cloth, m, look, how) if how["blouse"] is None else []
    pressed(cloth, folds_, np.concatenate([m.neck, m.left, m.right]))
    if pulls:
        place = np.unique(cloth.triangles("front"))
        cloth.at[place] += np.maximum(folds(cloth.at[place][:, None], np.ones((len(place), 1), bool), pulls)[:, 0], -0.002)[:, None] * cloth.normals("front", "back", "left", "right")[place]
    sunk(cloth, m)
    headed(cloth, m, how)
    m.lines = fold_lines(cloth, folds_) + pulls
    m.inside = measured(cloth, m)
    opened(cloth, m, how)
    close_to_the_neck(cloth, m, how, look.skin, *(() if how["blouse"] is None else (0.0095 if how.get("vee") else 0.0130,)))
    outside = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles(*names))
    outside.normals = normals_of(outside.points, outside.triangles)
    if how["vent"]:
        vent_on(cloth, m, how, outside.normals)
    edges_in(cloth, m, how)
    if how["flaps"]:
        flaps_on(cloth, m, how, outside.normals)
    worn_under(cloth, m, look, how, base, outside)
    lapels_on(cloth, m, how, outside, look.skin)
    if how["welt"]:
        welt_on(cloth, m, how, outside.normals)
        if "square" in how["colours"]:
            square_on(cloth, m, how, outside.normals)
    if "tie" in how["colours"] and how["blouse"] is None:
        tie_on(cloth, m, look, how)
    if how["blouse"] is None:
        shirt_collar(cloth, m, how, base, look.skin)
    way = m.hole[0][2] - m.low
    for number, (share, aside) in enumerate(how["buttons"]):
        # A man's are on his left side, a woman's on her right.
        aside = aside if how["blouse"] is None else -aside
        height = m.low + share * way
        buttoned(cloth, f"button {number}", met_from_the_front(outside, np.array([aside]), np.array([height]))[0], outside, how["button"])
    if how["sleeve_buttons"]:
        sleeve_buttons(cloth, m, look, how)
    if how["sleeve_ends"]:
        cuffs_on(cloth, m, look, how)
    # What is worn on the legs goes up to where one sees it no more.
    m.hem = m.low + 0.30 * way if how["blouse"] is None else blouse_end(look, how)
    m.lit = {name: IN_THE_OPENING for name in ("bib", "band", "collar") if name in cloth.pieces}
    # And half of it on the lapels: between the two collars a dark cloth was black, a gap where there is none.
    m.lit["lapel"] = 0.5
    m.open = [cloth.pieces["band"].grid[-2], *(m.cuffs if how["sleeve_ends"] else [cloth.pieces[name].grid[0] for name in ("left", "right")])]
    return cloth, m


# ---- paint

PALE = np.float32((0.80, 0.83, 0.90))


# How much paler than it is told a button is painted, towards `PALE`.
HORN = 0.08


def lit_edge(sheet, part, line, wide=0.0042, much=0.20):
    """The light an edge of thick cloth catches: a soft pale line inside of it. A dark suit has no other way to show from some steps off where one piece of it ends and the next begins."""
    far, _ = far_from(line, part, 3 * wide)
    some = np.nonzero(np.isfinite(far))
    colour = sheet.colour[part.box]
    # (Towards one pale tone, by a share that no colour changes: the paint is a sum of its colours, `toon_clothes.taken_apart`.)
    colour[some] = mixed(colour[some], PALE, (0.42 * much * ridge(far[some], 2.2 * wide)).astype(np.float32))


def under_it(sheet, part, line, wide, much):
    """The shade a flat edge throws on the cloth under it, on that side of a level line alone, darkest right at the edge."""
    order = np.argsort(line[:, 0])
    line = line[order]
    down = np.interp(part.u, line[:, 0], line[:, 1]) - part.v
    aside = np.maximum(line[0, 0] - part.u, part.u - line[-1, 0])
    # (Cut off within one point of the map it was a saw along every edge that slants.)
    from_it = eased(0.5 + (down + 0.0006) / (2.5 * part.px))
    sheet.colour[part.box] *= (1 - much * from_it * np.exp(-np.maximum(down, 0) / (0.45 * wide)) * eased(0.5 - aside / 0.004))[..., None].astype(np.float32)


def sewn_line(sheet, part, line, much=1.0, side=0.0040):
    """A seam of a jacket, that reads from some steps off: pressed open, a groove with a shade in it and the cloth paler where it comes up beside it."""
    lit_edge(sheet, part, line, side, 0.06 * much)
    seam_on(sheet, part, line, 0.0013 * much, 0.0030, colour_deep=0.20 * much)


def paint_jacket(sheet, cloth, m, how, colours):
    """Plain smooth cloth with the seams of a jacket; under it the shirt or the ribbed blouse in the cloth of its own."""
    ground, = said(colours, "cloth")
    inner = how["inner"]
    own = (inner["pattern"], inner["colours"], inner.get("cut", {}))
    light, = said(inner["colours"], "cloth")
    lines = m.lines
    sheet.relief += larger(folds(sheet.places, sheet.there, lines))
    sheet.bump += larger(folds(sheet.places, sheet.there, [(line, high * 0.34, wide * 0.55, *words) for line, high, wide, *words in lines]))
    # What is on the map alone has its shade as well, or nobody sees it in even light.
    creased(sheet, cloth, JACKET_FOLDS + ELBOW_FOLDS, 0.42 if how["blouse"] is None else 0.22, 0.80)
    for name in ("front", "back", "left", "right", "lapel"):
        part = sheet.part(name)
        sheet.colour[part.box] = weave_on(sheet, cloth, m, part, (how["pattern"], colours, how)) if name != "lapel" else ground
    for name in ("front", "back"):
        part, edges = sheet.part(name), edges_of(cloth, name, how["low"], how["under"])
        for word, line in edges.items():
            if word != "top":
                sewn_line(sheet, part, line, 0.8)
    way, bold = m.hole[0][2] - m.low, how.get("bold", 1.0)
    part, piece = sheet.part("back"), cloth.pieces["back"]
    middle = piece.uv[:, piece.uv.shape[1] // 2]
    sewn_line(sheet, part, middle)
    if how["blouse"] is not None:
        # An open jacket has two seams more behind, each from the armhole in a bow to the waist and down to the hem, out again: they give it its waist, and a back without them was a box.
        half_, rows = piece.uv.shape[1] // 2, np.linspace(0, how["low"] + 4, 40)
        aside = np.interp(rows, (0, 0.45 * how["low"], 0.75 * how["low"], how["low"] + 1, how["low"] + 4), (6.6, 4.6, 5.2, 7.4, half_ - how["under"] - 0.2))
        for _ in range(12):
            aside[1:-1] = (aside[:-2] + 2 * aside[1:-1] + aside[2:]) / 4
        for side in (-1, 1):
            low_, there = rows.astype(int), half_ + side * aside
            first, more, over = np.floor(there).astype(int), (there - np.floor(there))[:, None], (rows - low_)[:, None]
            at_ = lambda up_: (1 - more) * piece.uv[up_, first] + more * piece.uv[up_, first + 1]
            sewn_line(sheet, part, (1 - over) * at_(low_) + over * at_(low_ + 1))
    if how["vent"]:
        # The slit: a shade beside the edge of the side that lies on top, and the light on that.
        aside = part.u - np.interp(part.v, m.vent[:, 1], m.vent[:, 0])
        there = eased((m.vent[-1, 1] - part.v) / 0.012)
        sheet.colour[part.box] *= (1 - 0.42 * there * (aside > -0.0006) * np.exp(-np.maximum(aside, 0) / 0.0036))[..., None].astype(np.float32)
        # Where it stands open one looks into the shade under it.
        wide = 0.0075 * np.clip(1 - (part.v - m.vent[0, 1]) / (0.75 * np.ptp(m.vent[:, 1])), 0, 1.2)
        sheet.colour[part.box] *= (1 - 0.72 * cover(np.abs(aside - wide / 2) - wide / 2, 2 * part.px) * (wide > 0.0006))[..., None].astype(np.float32)
        lit_edge(sheet, part, m.vent - (0.0022, 0), 0.0030, 0.24)
    for name in ("left", "right"):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        sewn_line(sheet, part, uv[-1], 0.9)
        for line in (uv[:, 0], uv[:, -1]):
            sewn_line(sheet, part, line, 0.5)
        lit_edge(sheet, part, uv[0], 0.0040, 0.08)
    part, uv = sheet.part("front"), {name: cloth.pieces[name].uv for name in ("flap left", "flap right", "welt") if name in cloth.pieces}
    for name, flat in uv.items():
        # Of a flat piece one sees the edge that ends on the cloth, by the shade it throws down on that and by the light on itself; and the thin mouth of the pocket at the other. (A line all round made of it a bar in a box.)
        ends, mouth = (flat[0], flat[-1]) if name != "welt" else (flat[0], flat[-2])
        under_it(sheet, part, ends, (0.0065 if name != "welt" else 0.0030) * bold ** 0.7, min((0.34 if name != "welt" else 0.18) * bold, 0.62))
        lit_edge(sheet, part, flat[1, 1:-1] + (0, 0.0010) if name != "welt" else mouth, 0.0026 * bold ** 0.5, 0.24 * bold ** 0.5)
        seam_on(sheet, part, flat[-1] + (0, 0.0006), 0.0008, 0.0020, colour_deep=0.42)
    # The dart that gives the front its waist: from under the chest to the pocket.
    if how["flaps"]:
        height, half_ = lambda share: np.array([m.low + share * way]), (0.60 if how["blouse"] is None else 0.92) * how["flaps"][0]
        front = cloth.at[m.front[m.front >= 0]]
        out = half_ * np.abs(front[np.abs(front[:, 2] - height(0.6)[0]) < 0.03][:, 0]).max()
        # (It goes into the mouth of the pocket: on over the flap it was a line drawn across that.)
        ends = max(0.375, how["flaps"][1] + 0.35 * np.sin(np.deg2rad(4.0)) * how["flaps"][2] / way) if how.get("flap_proud") else 0.375
        for side in (1, -1):
            line = np.stack([on_the_map(cloth, m, np.array([side * (out + more)]), height(share))[0] for share, more in ((0.80, 0.004), (0.60, 0.0), (ends, 0.002))])
            sewn_line(sheet, part, bent(line, 8), 0.55)
    if how["blouse"] is not None and not how.get("aslant"):
        # The buttonholes on the other side of an open jacket.
        for share, aside in how["buttons"]:
            hole = on_the_map(cloth, m, np.array([aside - 0.008, aside + 0.008]), np.array([m.low + share * way] * 2))
            # (Fine, and a hair bowed as a hole that is worked by hand: broad and with a light all round it was a dash stuck on.)
            lit_edge(sheet, part, hole + (0, 0.0016), 0.0018, 0.18)
            seam_on(sheet, part, hole, 0.0008, 0.0019, colour_deep=0.50)
    # A button is of horn, and shows on dark cloth: a breath paler than it, and with its own shade on what it lies on.
    if "square" in cloth.pieces and "square" in sheet.plain:
        # Its small square of the map lies over the whole of each corner, foot to edge and side to side: dark where it comes out of the pocket and down in the pleats, and a rolled hem along the edge.
        x, y = sheet.plain["square"]
        up, across = np.meshgrid((np.arange(-3, 16) + 0.5) / 12, (np.arange(-3, 16) + 0.5) / 12, indexing="ij")
        dark = 0.42 * np.exp(-(np.maximum(up, 0) / 0.26) ** 2) + 0.26 * (0.5 - 0.5 * np.cos(2 * np.pi * (2.0 * across - 0.84))) ** 2 * np.clip(1 - up / 0.80, 0, 1) ** 0.6 + 0.20 * np.exp(-((up - 0.62) / 0.050) ** 2)
        sheet.colour[y - 3:y + 16, x - 3:x + 16] *= (1 - np.clip(dark, 0, 0.6))[..., None].astype(np.float32)
    if "button" in sheet.plain:
        x, y = sheet.plain["button"]
        box = (slice(y - EDGE_PX, y + 20), slice(x - EDGE_PX, x + 20))
        sheet.colour[box] = mixed(sheet.colour[box], PALE, np.float32(HORN))
    for share, aside in how["buttons"]:
        u, v = on_the_map(cloth, m, np.array([aside if how["blouse"] is None else -aside]), np.array([m.low + share * way]))[0]
        far = np.hypot(part.u - u, part.v - v + 0.0012 * bold)
        sheet.colour[part.box] *= (1 - (0.40 if bold == 1.0 else 0.52) * np.exp(-(np.maximum(far - how["button"], 0) / 0.0028)))[..., None].astype(np.float32)
    # Down both open edges the cloth is turned and pressed.
    for name in ("left", "right"):
        grid, flat = cloth.pieces["front"].grid, cloth.pieces["front"].uv
        half_ = grid.shape[1] // 2
        column = half_ + 1 if name == "left" else half_ - 1
        lit_edge(sheet, part, flat[:m.first, column], 0.0040, 0.08 if bold == 1.0 else 0.24)
        if how.get("stitched"):
            line = flat[1:m.first + 1, column] + (how["stitched"] * (1 if name == "left" else -1), 0)
            seam_on(sheet, part, line, 0.0010, 0.0022, colour_deep=0.30)
    # Where the lapel is sewn to the collar: from the notch to the fold.
    part, count = sheet.part("lapel"), m.lapel.shape[1] - 1
    long = len(m.left_edge) - m.first
    flat = cloth.pieces["lapel"].uv
    lit_edge(sheet, part, flat[0], 0.0040, 0.10 if bold == 1.0 else 0.32)
    if how.get("stitched"):
        seam_on(sheet, part, flat[0] + (0, 0.8 * how["stitched"]), 0.0010, 0.0022, colour_deep=0.26)
    # The buttonhole in the left lapel, a little under its tip.
    column = int(np.argmin(np.abs(m.shares - 0.66)))
    if how["blouse"] is None:
        hole = np.array([(flat[0, column, 0], flat[0, 0, 1] + 0.009), (flat[0, column, 0] + 0.004, flat[0, 0, 1] + 0.024)])
        # (Sewn round, a raised edge with a fine line in it: deep and dark it was a tear in the cloth.)
        lit_edge(sheet, part, hole, 0.0050, 0.10)
        seam_on(sheet, part, hole, 0.0005, 0.0014, colour_deep=0.22)
    for column, more in ((long - 5, 1), (count - (long - 5), -1)):
        seam_on(sheet, part, np.array([flat[0, column], flat[-3, column + more]]), 0.0020, 0.0032, colour_deep=0.55)
        lit_edge(sheet, part, np.array([flat[0, column], flat[-3, column + more]]) + (0, 0.0030), 0.0030, 0.16)
    for name in ("bib", "band", "collar"):
        if name in cloth.pieces:
            part = sheet.part(name)
            sheet.colour[part.box] = weave_on(sheet, cloth, m, part, own)
    if "collar" in cloth.pieces and (own[0] != "plain" or "collar" in own[1]):
        # On a shirt with a pattern the collar is plain, of the colour it is told or of the lightest of the cloth, and what one sees inside of it, from the fold on, of the cloth's first.
        part, uv = sheet.part("collar"), cloth.pieces["collar"].uv[how["leaf_rows"] + 1]
        sheet.colour[part.box] = np.array(collar_of(inner), np.float32) / 255
        order = np.argsort(uv[:, 0])
        cut_apart(sheet, part, 0.0, np.interp(part.u, uv[order, 0], uv[order, 1]) - part.v, lambda flat, dark: np.broadcast_to(light, flat.u.shape + (3,)).astype(np.float32))
    part = sheet.part("bib")
    if how["blouse"] is None:
        thread = 0.86 * np.array(collar_of(inner), np.float32) / 255
        for aside in (-0.016, 0.016):
            seam_on(sheet, part, np.array([(aside, part.v.min()), (aside, part.v.max())]), 0.0010, 0.0022, colour_deep=0.14 if "tie" in cloth.pieces else 0.30)
        if "tie" not in cloth.pieces:
            # With no tie over them one sees the buttons of the shirt, each with its shade, and the soft folds between them. (Without these it was a white bib.)
            flat, grid, places = cloth.pieces["bib"].uv, cloth.pieces["bib"].grid, np.zeros((len(cloth.at), 2))
            places[grid[grid >= 0]] = flat[grid >= 0]
            shirt = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("bib"))
            for name in [name for name in cloth.pieces if name.startswith("button shirt")]:
                middle = cloth.at[np.unique(cloth.triangles(name))].mean(axis=0)
                corners, shares, _ = near(middle[None], shirt)
                # (They stand on the strip, whose middle is the middle of the map: the nearest place can be a fold beside it.)
                aside, up = 0.0, (shares[0][:, None] * places[shirt.triangles[corners[0]]]).sum(axis=0)[1]
                far = np.hypot(part.u - aside, part.v - up + 0.0012)
                sheet.colour[part.box] *= (1 - 0.42 * np.exp(-(np.maximum(far - how["shirt_button"], 0) / 0.0018)))[..., None].astype(np.float32)
                for side in (-1, 1):
                    fold = np.where(part.u * side > 0.016, np.abs(part.v - up - 0.024 + 0.35 * (part.u * side - 0.016)), 1.0)
                    dies = np.exp(-((np.abs(part.u) - 0.016) / 0.030) ** 2)
                    sheet.bump[part.box] += (0.0018 * dies * np.exp(-(fold / 0.0060) ** 2)).astype(np.float32)
                    sheet.colour[part.box] *= (1 - 0.10 * dies * np.exp(-(np.abs(fold - 0.0070) / 0.0045) ** 2))[..., None].astype(np.float32)
            if "under button" in sheet.plain:
                x, y = sheet.plain["under button"]
                sheet.colour[y - 5:y + 5, x - 5:x + 5] = np.float32((0.80, 0.76, 0.69))
        leaf, rows = cloth.pieces["collar"].uv, how["leaf_rows"]
        seam_on(sheet, sheet.part("collar"), np.concatenate([leaf[rows:0:-1, 0], leaf[0], leaf[1:rows + 1, -1]]), 0.0, 0.0022, thread, 0.0055, 0.0)
        m.over.append(cloth.at[m.collar_grid[0]])
    else:
        # Fine knitting: from a few steps away it is smooth. The band of the neck is folded over once, its edge lies a little above where it begins.
        for name, wide in (("bib", 0.0050), ("band", 0.0042)):
            part = sheet.part(name)
            wave = np.cos(2 * np.pi * part.u / wide)
            sheet.bump[part.box] += (0.00010 * wave).astype(np.float32)
            sheet.colour[part.box] *= (1 - 0.018 * np.maximum(-wave, 0))[..., None].astype(np.float32)
        if not how.get("vee"):
            seam_on(sheet, part, np.array([(part.u.min(), 0.007), (part.u.max(), 0.007)]), 0.0012, 0.0026, colour_deep=0.16)
    if "tie" in cloth.pieces:
        ink, second = said(colours, "tie", "tie_stripe")
        part = sheet.part("tie")
        sheet.colour[part.box] = ink
        if second is not None:
            slant = (part.v - 0.8 * part.u) % 0.030
            sheet.colour[part.box] = mixed(sheet.colour[part.box], second, cover(np.abs(slant - 0.015) - 0.0030, part.px))
        # Silk: fine ribs that slant across it, tone on tone, and along either half a soft light.
        rib = ridge(np.abs((part.v - 0.9 * part.u) % 0.0085 - 0.00425), 0.0030)
        half_ = np.abs(part.u - (part.u.min() + part.u.max()) / 2) / max(np.ptp(part.u) / 2, 1e-6)
        sheet.colour[part.box] = mixed(sheet.colour[part.box], PALE, (0.05 * rib + 0.18 * np.exp(-((half_ - 0.42) / 0.20) ** 2)).astype(np.float32))
        uv = cloth.pieces["tie"].uv
        for row in (9, 10):
            seam_on(sheet, part, uv[row], 0.0010, 0.0030, colour_deep=0.35)
    if "pocket" in how:
        points = toon_prints.picture(how["pocket"])
        aside, more = how["sign_at"]
        at = on_the_map(cloth, m, np.array([aside]), np.array([m.low + 0.93 * (m.hole[0][2] - m.low) + more]))[0]
        toon_prints.lay_small(sheet, cloth, m.stood, "front", points, at)
    for edge in (m.left_edge, m.right_edge):
        m.over.append(cloth.at[edge[m.first:]])


KINDS = {word: SimpleNamespace(how=JACKETS[word], cut=jacket, laid=True, sewn=True, colours=("cloth",), patterns={
    name: SimpleNamespace(paint=paint_jacket, colours=names, may=("button", "tie", "tie_stripe", "square"), rough=rough, hollow=0.14, back=0.6) for name, names in ALL_OVER.items()})
    for word, rough in (("suit", 0.97), ("blazer", 0.97), ("coat", 0.94))}
