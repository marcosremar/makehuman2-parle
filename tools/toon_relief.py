"""
    License information: data/licenses/makehuman_license.txt

    The form in the middle of a face: nose and mouth built of round bodies, and not pushed out of what a real face has there. A part of `toon_heads` (its last step) and of `toon_start`, which
    makes the net finer there.

    The ground is the face as if it had no nose and no lips: one smooth height drawn over the region from its rim (`Ground`). On it lie bodies told as distances, joined by a smooth union: the ball
    of the tip, the two wings, the ridge that tapers up to the brows, the small web between the nostrils, and a cushion for each lip, swept along the line where they meet. The nostrils are taken
    away. Every size and place stands in `RELIEF` (eye distances; aside, ahead, up), and a person tells what is other for them in `STYLE["relief"]` or their own `head["relief"]`.

    The two lips have a field each: above the line where they meet the upper one counts, below it the lower one. So the crease between them is as deep as the cushions are round, and no smoothing
    fills it. The rings of points MakeHuman has round the mouth are laid on their cushion first (`rings`), then all points of the region go on to the surface along its slope.

    All places here are `local`: eye distances from the middle between the eyes, x aside, y back (so -y is ahead), z up.
"""
import functools
from types import SimpleNamespace

import numpy as np

SKIN = 13380
# What each number is about. Radii are (aside, ahead, up).
RELIEF = {
    # The ball of the tip: how far ahead of the face its front lies is `tip` of the style; where it is, `nose`.
    "tip_size": (0.132, 0.125, 0.112),
    # The wings, their outer side at `wing` of the style: how far behind the front of the tip, and how much higher than it.
    "wing_size": (0.078, 0.105, 0.074), "wing_back": 0.205, "wing_up": -0.014, "wing_soft": 0.060, "wing_top": 0.045,
    # The flank that fills the corner between ridge, wing and cheek: how thick, and how far it stands off the ground.
    "flank": (0.050, -0.012),
    # The ridge: half its breadth at the root (eye distances) and at the ball (as a share of `wing`); how high the root is and how deep it begins in the skin, so that no edge shows; `hollow`: 1 a straight
    # line from the brow to the tip, more: a hollow one.
    # `ridge_flat`: how far aside a flat top of the ridge goes, at the root and at the ball: broad and yet no thicker than the rod it is made of, or a broad bridge ends in a potato.
    "ridge_flat": (0.0, 0.0), "ridge": (0.058, 0.62), "root": (-0.06, 0.015), "hollow": 1.08, "ridge_soft": 0.10, "nose_soft": 0.090, "root_soft": 0.05,
    # The underside: cut flat so far under the middle of the ball (1: its whole height, no cut), and how much it falls towards the lip. `under_soft`: how round its edge is.
    "underside": (0.96, 0.03), "under_soft": 0.045,
    # `underside_arch`: how much higher it is cut under the wings than in the middle, and from where to where aside it goes up; `ridge_end`: where the front of the ridge meets the ball: how high over its middle and
    # how far behind its front, as shares of its size (further behind: the ball stands out from the ridge, a nose that turns up).
    "underside_arch": (0.0, 0.05, 0.10), "ridge_end": (0.35, 0.063),
    # `bell`: the nose from its root to the wings as one body in place of a rod on the cheek (`ridge` and `flank` are not used then), narrow above and wider and wider down to the wings: rows of (how far down from the
    # root, 1: at the ball), half the breadth of its front, half the breadth of its foot on the cheek, how round it is there (0: a soft slope, 1: a round body with a clear edge); `bell_soft`: how softly it comes out of the skin at the root, and how soft the seam is where it meets the ball and
    # the wings. `notch`: the cut between the web and each wing, through which the lip is seen from the front: how far aside, half its breadth, how high.
    "bell": (), "bell_soft": (0.05, 0.06), "notch": None,
    # The web between the nostrils, and the nostrils: size, how far aside, how far behind the front of the tip, how far under its middle.
    # (`web_low`: how far under the middle of the tip it ends at the lip; without it, as deep as the ball. Lower than the wings it lets the nostrils be seen from the front.)
    # `nostril_rim`: the nostrils as openings of their own, laid with the closed loops of points the net has there (`nostrils_laid`) in place of a dent: how far aside the middle is, how far behind the
    # front of the tip, half the breadth and half the length of the opening, how far its front end turns to the middle (degrees), how deep the hole goes up.
    # (`web_hang`: how much lower than so the web hangs between the wings.)
    "web": 0.036, "web_low": None, "web_hang": 0.0, "nostril": (0.030, 0.045, 0.018), "nostril_at": (0.074, 0.158, 0.100), "nostril_rim": None,
    # The lips: how tall and how thick (from the middle to the front) each cushion is, how far its middle stands before the ground, how soft it goes over into the skin.
    "upper": (0.043, 0.062), "lower": (0.064, 0.080), "upper_ahead": -0.002, "upper_lean": 0.0, "lean_wide": (0.6, 1.0), "lower_ahead": -0.045, "lower_wide": 0.80, "lips_flat": 1.0, "lip_soft": 0.060,
    # The line where they meet: how much lower in the middle than beside it (a soft bow), how much the corners go up.
    # `bow_wide`: how broad the raised middle of the line is (without it a small peak); `lower_edge`: how tall the thin edge is that goes on from the cushion of the lower lip to the corner, as a share of it;
    # `upper_out`: how soon the upper lip stops standing out towards the corner (without it as soon as it gets lower); `corner_soft`: how soft lips and skin meet at the corner.
    # (`lower_edge` as a pair: how tall that edge is, and how far it stands out.) `pit`: the soft hollow at the corners: how deep, where (1: at the corner itself), how far it reaches aside and up, and how far under the line its middle lies (0 if not told).
    # `upper_lean`: how much further ahead the upper lip is at its upper edge than at the line, so that it looks down a little (`lean_wide`: how far to the corner it does so wholly, and at all); `lips_flat`: how thick the lips are for their height against those of a woman (the sizes that are told outright stay). `full`, `full_low`: how soon the upper and the lower cushion fade towards the corner (more: sooner); `bow_dip`, `bow_peak`: how much lower the upper lip is right in the middle and how much
    # higher at its two peaks, as shares of its height.
    "bow": -0.004, "corner_up": 0.022, "bow_wide": None, "full": 0.62, "full_low": 0.62, "lower_edge": 0.36, "upper_out": None, "corner_soft": 0.12, "bow_dip": 0.12, "bow_peak": 0.08, "dimple": 0.018, "pit": None, "line": 0.0048, "line_deep": 0.85, "philtrum": 0.004,
    # `under_nose`: the hollow right under the nose, from which the upper lip comes out as a roll: how deep, half its breadth, how far under the middle of the tip it lies and how far it reaches up and down.
    # `crease_up`: how far up from the line where the lips meet the ground gives way: with more of it the upper lip turns under in a round, with little it ends in a shelf.
    "under_nose": None, "crease_up": 0.055,
    # The ground told down the middle of the face, where no rim is near: how far ahead it lies (as a share of `tip` of the style) under the nose, at the mouth, in the hollow under the lip.
    # Cheeks, chin and jaw (`with_bodies`): 0 for what stands out leaves a body away.
    "cheek_ball": (0.66, 0.70, 0.050), "cheek_size": (0.36, 0.34, 0.34), "cheek_soft": 0.22, "jowl": 0.0,
    "chin_ball": (0.20, 0.050), "chin_size": (0.17, 0.16, 0.15), "chin_soft": 0.10,
    "jaw_line": (0.012, 0.10, 0.16), "jaw_under": 0.10, "jaw_hang": (0.10, 0.38),
    # How plain the skin round the eyes is, and the cheek down to the jaw (rounds of evening).
    # (`corner_plain`: the same over the inner corner of the eye.)
    # (`mouth_plain`: the same beside nose and mouth, where the points were laid one by one; `brow_plain`: over the bone of the brow, where the face goes over into the dome of the skull; `jaw_plain`: along
    # the edge of the jaw, where it goes over into the neck.)
    "eye_plain": 30, "corner_plain": 30, "cheek_plain": 0, "mouth_plain": 0, "brow_plain": 0, "jaw_plain": 0, "plain_spots": (), "round_spots": (), "round": (),
    # `calm`: places (aside, behind the eyes, up), how far each reaches, and how short a bend must be to go there (`calmed`); `calm_nose`, `calm_lips`: the same on the nose itself and right at the lips.
    # (`calm_lids`: how much of it the skin of the lids takes part in beyond their fold, more and more up to where they end.)
    # (`calm_beside`: spots like those of `calm`, told from the foot of the chin: beside it the coarse net leaves a corner in the outline that one sees in three quarters.)
    "calm": (), "calm_beside": (), "calm_lids": 0.0, "calm_nose": 0.0, "calm_lips": 0.0, "calm_from": (0.03, 0.07), "calm_jaw": (0.0, 0.0, 0.0),
    # `soft_from`: from how far over the tip on, and up to where, the soft seam of the root (`root_soft`) takes the place of the tight one of the ball.
    "soft_from": (0.02, 0.22),
    # The large planes of a face (`brows`, `pushed`). `brow`: the line of the bone over the eyes, as places (aside, up) from the nose out; `brow_ahead`: how far it comes ahead, how broad it is; `orbit`: how far
    # under that line the hollow over the lid lies, how deep it is and how broad; `strokes`: soft pushes, each (aside, up), (reach aside, reach up), (out, ahead, up);
    # `chin_strokes`: the same, their heights told from the foot of the chin; `cheek_strokes`: from the line of the mouth, and as much of them as the head's `low_cheeks` says: full cheeks beside and under the mouth;
    # `apple_strokes`: from there too, as much of them as its `apples` says: round cheeks beside the nose; `jowl_strokes`: the same by its
    # `beside_chin`: how far back the face lies between the chin and the cheek; `square_strokes`: from the foot of the chin, as much of them as its `chin_square` says: the corners of a square chin, or less than none for a pointed one;
    # `nose_strokes`: from the tip of the nose, as much of them as the head's `beside_nose` says: how far back the cheek lies beside the nose.
    # `side_strokes`: as `strokes`, as much of them as the head's `beside_eyes` says (1 if it says nothing): how full the side of the face is from the temple to the cheekbone. A little behind the eyes it is already as broad
    # as before the ear; when it went on widening up to there, every face looked narrow from the front and hollow beside the eyes.
    "brow": ((0.0, 0.25), (0.20, 0.26), (0.52, 0.32), (0.92, 0.26)), "brow_ahead": (0.0, 0.15), "orbit": (0.13, 0.0, 0.12), "strokes": (), "strokes_last": (), "side_strokes": (), "chin_strokes": (), "cheek_strokes": (), "apple_strokes": (), "jowl_strokes": (), "square_strokes": (((0.32, 0.08), (0.26, 0.24), (0.020, 0.020, -0.010)),), "nose_strokes": (((0.27, 0.02), (0.16, 0.24), (0, -0.060, 0)),), "egg": None,
    "ground": (0.64, 0.655, 0.68), "ground_back": 0.045, "ground_tip": None, "ground_goes": 0.25}


# What the sizes above are made for: a nose with wings this broad. Another one's are larger or smaller with it, less than its breadth.
BROAD, NARROWER = 0.235, 0.6
OF_NOSE = ("tip_size", "wing_size", "ridge", "wing_back", "web", "web_low", "nostril", "nostril_at", "flank", "notch")


def numbers(style, lips=None):
    """`RELIEF` for one head: sized by the breadth of its nose and by how tall its lips are (`lips`: over and under the line where they meet, as in `toon_heads.PAINT`), and then what the head tells itself."""
    told = dict(style.get("relief", {}))
    # (`nose`: the sizes of a nose as broad as its `wing` there, in place of those above.)
    nose = dict(told.pop("nose", {"wing": BROAD}))
    much = (style["wing"] / nose.pop("wing")) ** NARROWER
    out = {**RELIEF, **nose}
    for name in OF_NOSE:
        if out[name] is not None:
            out[name] = tuple(much * np.array(out[name])) if isinstance(out[name], tuple) else much * out[name]
    out["bell"] = bell_rows(out["bell"], much)
    if out["nostril_rim"]:
        # (Its fifth is an angle.)
        out["nostril_rim"] = tuple(value if number == 4 else much * value for number, value in enumerate(out["nostril_rim"]))
    if lips:
        flat = style.get("relief", {}).get("lips_flat", 1.0)
        for name, tall, thick in (("upper", 0.51 * lips[0], 1.44 * flat), ("lower", 0.45 * lips[1], 1.25 * flat)):
            tall = max(tall, 0.020)
            out[name] = (tall, max(thick * tall, 0.042 * flat))
    return {**out, **told}


def bell_rows(rows, much):
    """The rows of `bell` for a nose whose sizes are `much` those told: at the wings it is as much broader as they are, not less."""
    return tuple((down, much * front, much ** (1 + (1 / NARROWER - 1) * min(max(down, 0), 1)) * foot, *rest) for down, front, foot, *rest in rows)


def rise(value, low, high):
    share = np.clip((value - low) / (high - low), 0, 1)
    return share * share * (3 - 2 * share)


def bump(value):
    return np.where(np.abs(value) < 1, (1 - np.clip(value * value, 0, 1)) ** 2, 0.0)


def joined(one, two, soft):
    """The union of two bodies told as distances, its seam filled as softly as told."""
    much = np.clip(soft - np.abs(one - two), 0, None) / soft
    return np.minimum(one, two) - much * much * soft / 4


def egg(place, middle, size):
    """How far outside of an ellipsoid (near its surface)."""
    off, size = place - np.asarray(middle), np.asarray(size)
    one = np.linalg.norm(off / size, axis=-1)
    two = np.linalg.norm(off / size ** 2, axis=-1)
    return np.where(two > 1e-9, one * (one - 1) / np.maximum(two, 1e-9), -size.min())


def tube(place, line, thick):
    """How far outside of a round rod along some places, thicker and thinner as told."""
    best = np.full(len(place), np.inf)
    for a, b, one, two in zip(line[:-1], line[1:], thick[:-1], thick[1:]):
        way = b - a
        share = np.clip(((place - a) @ way) / (way @ way), 0, 1)
        best = np.minimum(best, np.linalg.norm(place - a - share[:, None] * way, axis=1) - one - share * (two - one))
    return best


# ---- the region

def region(local, nose=0.45, mouth=0.83):
    """How much a place belongs to the middle of the face (0 to 1): nose and mouth wholly, less and less towards the cheeks and the eyes. `nose`, `mouth`: how far under the eyes they are."""
    x, z = np.abs(local[:, 0]), local[:, 2]
    # Told for one face, and drawn out or together for another: the eyes, the tip of the nose and the mouth on their like, what is under the mouth as far under it.
    z = np.where(z < -mouth, z + mouth - 0.83, np.interp(z, (-mouth, -nose, 0.0, 1.0), (-0.83, -0.45, 0.0, 1.0)))
    # Half the breadth of the region at each height: narrow between the eyes, broad at the mouth.
    wide = np.interp(z, (-1.18, -1.04, -0.86, -0.70, -0.52, -0.38, -0.22, -0.05, 0.22), (0.30, 0.42, 0.52, 0.54, 0.46, 0.40, 0.31, 0.19, 0.15))
    return rise(x / wide, 1.0, 0.60) * rise(z, 0.26, 0.04) * rise(z, -1.20, -0.98) * rise(local[:, 1], 0.05, -0.05)


class Ground:
    """The face without nose and lips: how far back it lies at a place seen from the front, drawn over the region from the points round it (a thin plate)."""

    def __init__(self, local, front, share, told=()):
        x, z = local[:, 0], local[:, 2]
        # As far down as the chin looks ahead, or as far under the region.
        lowest = min(-1.22, local[share > 0.02, 2].min() - 0.03)
        some = np.flatnonzero(front & (share < 0.02) & (np.abs(x) < 0.72) & (z < 0.45) & (z > lowest) & (local[:, 1] < 0.0) & (np.hypot((np.abs(x) - 0.50) / 0.42, (z - 0.01) / 0.26) > 1))
        # Each place once: where the net is dense it must not count for more.
        some = some[np.unique(np.round(local[some][:, [0, 2]] / 0.035), axis=0, return_index=True)[1]]
        self.at, high = local[some][:, [0, 2]], local[some, 1]
        if len(told):
            self.at, high = np.concatenate([self.at, np.array(told)[:, :2]]), np.concatenate([high, np.array(told)[:, 2]])
        far = self.kernel(self.at)
        n = len(high)
        flat = np.column_stack([np.ones(n), self.at])
        whole = np.block([[far + 0.006 * np.eye(n), flat], [flat.T, np.zeros((3, 3))]])
        found = np.linalg.solve(whole, np.concatenate([high, np.zeros(3)]))
        self.much, self.flat = found[:n], found[n:]

    def kernel(self, places):
        far = ((places[:, None] - self.at[None]) ** 2).sum(axis=2)
        return 0.5 * far * np.log(np.maximum(far, 1e-12))

    def back(self, x, z):
        places = np.column_stack([x, z])
        return np.concatenate([self.kernel(some) @ self.much + self.flat[0] + some @ self.flat[1:] for some in np.array_split(places, len(places) // 4000 + 1)])


class Field:
    """The surface of nose and mouth of one head. `style`: the numbers of `toon_heads.STYLE` with `relief` among them."""

    def __init__(self, local, front, style):
        self.told = told = style["relief"]
        self.half, self.level, self.nose_level = style["corner"], -style["mouth"], style["nose"]
        levels = (0.5 * (self.level - style["nose"]) - 0.02, self.level, self.level - 0.20)
        # (`ground_tip`: the tip those shares are told for; a longer nose or a shorter one takes the lips along by `ground_goes` of it.)
        of_tip = style["tip"] if told["ground_tip"] is None else told["ground_tip"] + told["ground_goes"] * (style["tip"] - told["ground_tip"])
        self.ground = Ground(local, front, self.region(local), [(x, z, back_ + told["ground_back"] * (x / 0.18) ** 2) for z, share in zip(levels, told["ground"]) for x in (-0.18, -0.09, 0.0, 0.09, 0.18)
                                            for back_ in (-share * of_tip,)]
                             # The root of the nose (`root_at`: how high, how far ahead of the eyes): told, or the ground runs straight from the brow to the cheeks and the nose begins without a notch.
                             + ([(x, told["root_at"][0], -told["root_at"][1] + 0.9 * x * x) for x in (-0.14, -0.07, 0.0, 0.07, 0.14)] if told.get("root_at") else []))
        self.laid_nose(style)
        # The line where the lips meet, along the mouth.
        self.long = np.linspace(0, 1.25, 26)
        self.meet_y = self.back(self.half * self.long, self.meet(self.half * self.long))

    def laid_nose(self, style):
        """The bodies a nose is made of, laid on the ground: ball, wings, ridge, web and the flank between them."""
        told = self.told
        back = lambda x, z: float(self.ground.back(np.array([x]), np.array([z]))[0])
        tip_y, tip_z = -style["tip"], -style["nose"]
        size = np.array(told["tip_size"])
        self.tip = np.array([0, tip_y + size[1], tip_z])
        wing = np.array(told["wing_size"])
        self.wing = np.array([style["wing"] - wing[0], tip_y + told["wing_back"], tip_z + told["wing_up"]])
        # On a long nose it reaches back to the cheek all the same: where it ended before, the wing of the old net showed behind it.
        front_, behind_ = self.wing[1] - wing[1], max(self.wing[1] + wing[1], back(self.wing[0], self.wing[2]) + 0.02)
        self.wing[1], self.wing_size = (front_ + behind_) / 2, np.array([wing[0], (behind_ - front_) / 2, wing[2]])
        # The ridge, from between the brows into the ball, in a gentle hollow.
        high, deep = told["root"]
        thin, thick = told["ridge"][0], told["ridge"][1] * style["wing"]
        way = np.linspace(0, 1, 13)
        # Told by its front: from under the skin at the root to the ball, whose front it meets a third of its height over the middle.
        rise_ = tip_z + told["ridge_end"][0] * size[2]
        # (`bridge` of the head: how much further ahead than that somebody's nose stands between the eyes; less: a more hollow one.)
        first, last = back(0, high) + deep - style.get("bridge", 0.0), tip_y + told["ridge_end"][1] * size[1]
        front_ = first + (last - first) * way ** told["hollow"]
        # (`bell`: how far ahead of the cheek its front stands, from under the ball up to over the root.)
        heights = np.linspace(tip_z - 0.30, high + 0.30, 80)
        ahead = np.interp(heights, (high + (rise_ - high) * way)[::-1], front_[::-1]) + np.maximum(heights - high, 0) * (last - first) / (rise_ - high)
        ahead = self.ground.back(0 * heights, heights) - ahead
        self.bell_at = heights, (ahead + np.hypot(ahead, told["bell_soft"][0])) / 2, (high - heights) / (high - tip_z)
        self.ridge_thick = thin + (thick - thin) * way
        self.ridge = np.column_stack([0 * way, front_ + self.ridge_thick, high + (rise_ - high) * way])
        self.web = np.array([(0, tip_y + 0.115, tip_z - size[2] + 0.052 - told["web_hang"]), (0, back(0, tip_z - 0.17) + 0.150, tip_z - (0.85 * size[2] if told["web_low"] is None else told["web_low"]) - told["web_hang"])])
        thick, off = told["flank"]
        places = np.array([(0.035, tip_z + 0.24), (0.55 * style["wing"], tip_z + 0.10), (0.62 * style["wing"], tip_z + 0.05)])
        self.flank = np.column_stack([places[:, 0], self.ground.back(places[:, 0], places[:, 1]) + thick * np.array((0.7, 0.45, 0.6)) - off, places[:, 1]])

    def region(self, local):
        return region(local, self.nose_level, -self.level)

    def back(self, x, z):
        """How far back the ground of the mouth lies: with the soft hollows at its corners."""
        height, pit = self.ground.back(x, z), self.told["pit"]
        if pit:
            deep, where, wide, tall, *low_by = pit
            height = height + deep * bump(np.hypot((np.abs(x) - where * self.half) / wide, (z - self.level + sum(low_by)) / tall))
        return height

    def meet(self, x):
        """How high the line where the lips meet lies."""
        s = np.abs(x) / self.half
        wide = self.told["bow_wide"]
        return self.level + self.told["corner_up"] * np.clip(s, 0, 1.3) ** 2.4 - self.told["bow"] * (bump(s / 0.42) if wide is None else rise(s, wide, 0.25 * wide))

    def lip(self, x, low):
        """The section of a cushion at a place along the mouth: (half its height, how thick it is, how far back its middle lies)."""
        s = np.abs(x) / self.half
        tall, thick = self.told["lower" if low else "upper"]
        # The lower one is a cushion of its own, over `lower_wide` of the mouth; past that it is as thin as the corner.
        full = np.clip(1 - np.clip(s / (self.told["lower_wide"] if low else 1), 0, 1) ** 2, 0, 1) ** self.told["full_low" if low else "full"]
        stands = full if low or self.told["upper_out"] is None else np.clip(1 - np.clip(s, 0, 1) ** 2, 0, 1) ** self.told["upper_out"]
        if low:
            # Past its own breadth a thin edge of it goes on to the corner: with nothing there the rings of the net lay on each other and the skin beside it crumpled.
            edges = self.told["lower_edge"] if isinstance(self.told["lower_edge"], tuple) else (self.told["lower_edge"],) * 2
            full, stands = (np.minimum(np.hypot(full, much * np.clip(1 - np.clip(s, 0, 1) ** 2, 0, 1) ** 0.62), 1) for much in edges)
        else:
            # The bow: a little lower right in the middle than at its two peaks.
            tall = tall * (1 - self.told["bow_dip"] * bump(s / 0.20) + self.told["bow_peak"] * bump((s - 0.30) / 0.25))
        ahead = (self.told["lower_ahead"] * rise(s, 1.0, 0.70) if low else self.told["upper_ahead"] * stands) - self.told["dimple"] * rise(s, 0.70, 1.0) * rise(s, 1.25, 1.02)
        return 0.006 + (tall - 0.006) * full, 0.010 + (thick - 0.010) * stands, np.interp(s, self.long, self.meet_y) - ahead

    def leans(self, x, high):
        """How much further ahead the upper lip is at a height of its own (-1 at the line, 1 at its upper edge)."""
        return self.told["upper_lean"] * high * rise(np.abs(x) / self.half, self.told["lean_wide"][1], self.told["lean_wide"][0])

    def cushion(self, place, low):
        x = place[:, 0]
        tall, thick, middle = self.lip(x, low)
        if not low:
            middle = middle - self.leans(x, np.clip((place[:, 2] - self.meet(x)) / tall - 1, -1, 1))
        off = np.stack([(place[:, 1] - middle) / thick, (place[:, 2] - self.meet(x) + (tall if low else -tall)) / tall, np.clip(np.abs(x) / self.half - 1, 0, None) * self.half / 0.012], axis=1)
        one = np.linalg.norm(off, axis=1)
        two = np.linalg.norm(off / np.stack([thick, tall, np.full(len(x), 0.012)], axis=1), axis=1)
        return np.where(two > 1e-9, one * (one - 1) / np.maximum(two, 1e-9), -tall)

    def bell(self, place):
        """How far outside of the nose as one body from its root to the wings: narrow in front, and its foot goes under the cheek."""
        rows, (heights, ahead, down), x, z = np.array(self.told["bell"]), self.bell_at, np.abs(place[:, 0]), place[:, 2]
        down = np.interp(z, heights, down)
        front, foot, round_ = (np.interp(down, rows[:, 0], rows[:, column]) for column in (1, 2, 3))
        aside = np.clip((x - front) / np.maximum(foot - front, 1e-3), 0, 1)
        much = 1 - (1 - round_) * (1 - rise(aside, 0, 1)) - round_ * np.sqrt(1 - aside * aside)
        # (Beside its foot it is further and further away, and not as far everywhere as the cheek is from there.)
        return 0.93 * (self.ground.back(place[:, 0], z) - np.interp(z, heights, ahead) * (1 - much) + 0.04 * much - place[:, 1]) + 0.8 * np.maximum(x - foot, 0)

    def nose(self, place):
        told, aside = self.told, place * 1.0
        aside[:, 0] = np.abs(aside[:, 0])
        out = egg(place, self.tip, told["tip_size"])
        if told["bell"]:
            out = joined(out, self.bell(place), told["bell_soft"][1])
        else:
            flat = np.interp(place[:, 2], (self.ridge[-1, 2], self.ridge[0, 2]), told["ridge_flat"][::-1])
            out = joined(out, tube(np.column_stack([np.maximum(aside[:, 0] - flat, 0), place[:, 1:]]), self.ridge, self.ridge_thick), told["ridge_soft"])
        out = joined(out, tube(place, self.web, (told["web"], told["web"] * 0.9)), 0.04)
        # The wing lies on the ball like a bean: over it the seam is filled more and more, behind and under it it stays a groove.
        high = aside[:, 2] - self.wing[2]
        if not told["bell"]:
            out = joined(out, tube(aside, self.flank, np.full(3, told["flank"][0])), 0.07)
        out = joined(out, egg(aside, self.wing, self.wing_size), told["wing_soft"] + told["wing_top"] * rise(high, -0.01, 0.07))
        # The underside cut nearly flat, going back to the lip.
        cut, falls = told["underside"]
        arch, one, two = told["underside_arch"]
        under = self.tip[2] - cut * told["tip_size"][2] - falls * (place[:, 1] - self.tip[1]) + arch * rise(aside[:, 0], one, two) - place[:, 2]
        if told["notch"]:
            aside_, wide, high_, *behind = told["notch"]
            # (`behind`: from where to where behind the front of the tip it is cut in: the front of the nose goes from the ball to the wing without a dent.)
            under = under + high_ * bump((aside[:, 0] - aside_) / wide) * (rise(place[:, 1] - self.tip[1] + told["tip_size"][1], *behind) if behind else 1)
        return -joined(-out, -under, told["under_soft"]) if cut < 1 else out

    def __call__(self, place, low):
        """How far outside of the face each place is. `low`: which of them belong to the lower lip and what is under it."""
        told, x, z = self.told, place[:, 0], place[:, 2]
        height = self.back(x, z)
        s = np.abs(x) / self.half
        # Behind the line of the lips the ground gives way, or it would fill the crease; and the shallow groove from the nose to the bow.
        near = z - self.meet(x)
        # (No broader than the lips are there: beside a small lower one it showed as strokes in the skin.)
        room_ = 0.010 + 0.85 * np.where(near < 0, self.lip(x, True)[0], self.lip(x, False)[0])
        height = height + 0.10 * bump(near / np.minimum(room_, np.where(near < 0, 0.055, told["crease_up"]))) * rise(s, 1.0, 0.75) + told["philtrum"] * bump(x / 0.055) * rise(near, 0.05, 0.10) * rise(z, self.tip[2] - 0.10, self.tip[2] - 0.16)
        if told["under_nose"]:
            # (Less of it where the lip is near.)
            room = np.clip((self.tip[2] - self.level) / 0.36, 0.5, 1.2)
            deep, wide, low_by, tall = np.array(told["under_nose"]) * (room, 1, room, room)
            height = height + deep * bump(np.hypot(x / wide, (z - self.tip[2] + low_by) / tall))
        out = 0.93 * (height - place[:, 1])
        out = joined(out, np.where(low, self.cushion(place, True), self.cushion(place, False)), told["lip_soft"] * (told["corner_soft"] + (1 - told["corner_soft"]) * rise(s, 1.0, 0.62)))
        face, nose = out, self.nose(place)
        # Tight at the ball and the wings, soft at the root, where there is no groove beside the ridge.
        out = joined(out, nose, max(told["nose_soft"], 0.05) + max(told["root_soft"], SEAM) * rise(z, *(self.tip[2] + up for up in told["soft_from"])))
        if told["nostril_rim"]:
            return out
        # (They lie on the underside, however it falls.)
        hole = np.array([told["nostril_at"][0], self.tip[1] - told["tip_size"][1] + told["nostril_at"][1], self.tip[2] - told["nostril_at"][2] - told["underside"][1] * (told["nostril_at"][1] - told["tip_size"][1])])
        aside = place * 1.0
        aside[:, 0] = np.abs(aside[:, 0])
        # (Out of the nose only, not out of the lip behind them: large ones go through under the wing, and from the front the skin of the lip is seen there.)
        return np.minimum(face, -joined(-out, egg(aside, hole, told["nostril"]), 0.020))

    def outermost(self, place, low, most=1.05, many=71):
        """Places of the nose laid on the outermost skin there is straight out from the middle behind them: the ball of a long nose stands clear of the face, and led out from within they stayed behind it."""
        # (Always behind the place itself: under a long nose the lip stands ahead of it, and out was in.)
        middle = np.stack([0 * place[:, 0], np.maximum(self.ground.back(0 * place[:, 0], place[:, 2]), place[:, 1]) + 0.10, place[:, 2]], axis=1)
        way = place - middle
        way /= np.linalg.norm(way, axis=1)[:, None]
        far = np.linspace(0, most, many)
        off = self((middle[:, None] + far[None, :, None] * way[:, None]).reshape(-1, 3), np.repeat(low, many)).reshape(-1, many)
        last = np.minimum(many - 1 - np.argmax((off < 0)[:, ::-1], axis=1), many - 2)
        rows = np.arange(len(place))
        one, two = off[rows, last], off[rows, last + 1]
        found = far[last] + (far[1] - far[0]) * np.clip(-one / np.maximum(two - one, 1e-9), 0, 1)
        return np.where((off < 0).any(axis=1)[:, None], middle + found[:, None] * way, place)

    def slope(self, place, low, step=0.002):
        return np.stack([(self(place + step * way, low) - self(place - step * way, low)) / (2 * step) for way in np.eye(3)], axis=1)

    def laid(self, place, low, share, rounds=6, between=None, off=0.0):
        """Places led on to the surface along its slope, or to so far `off` it, each by its share."""
        for number in range(rounds):
            slope = self.slope(place, low)
            step = (self(place, low) - off)[:, None] * slope / np.maximum((slope ** 2).sum(axis=1), 0.25)[:, None]
            step *= np.minimum(1, 0.06 / np.maximum(np.linalg.norm(step, axis=1), 1e-9))[:, None]
            place = place - share[:, None] * step
            if between is not None and number < rounds - 2:
                place = between(place, self.slope(place, low))
        return place


# The egg a face is begun with (`egg` of the relief, `egg_laid`): at which height it is broadest, half its breadth there and at the eyes, how far its front stands ahead of the eyes and its middle behind them (there and at the
# foot), how square its cuts are (there and at the foot; 2: an ellipse), how round it draws together downwards at the sides and in front, and how far aside "in front" goes; how the eyes lie in it (how far aside and down it goes in, how deep); how much lower than the chin its foot is (`lower`); where it ends above (in front, at the temple, before the ear: from where, from where on wholly), behind and at the throat.
EGG = {"level": -0.30, "wide": 1.02, "temple": 1.05, "ahead": (0.37, 0.37), "behind": (0.35, 0.35), "square": (2.4, 1.9), "bow": (1.70, 3.0, 0.70), "front": (0.30, -0.10), "jaw": (0.28, 0.05, 1.6), "eyes": (0.50, 0.50, 0.69),
       "upper": ((-0.08, -0.02, 0.06), (-0.20, -0.30, -0.30)), "last": (0.35, 0.85),
       "throat": (0.25, 0.60), "throat_wide": None, "bow_back": None, "hinge": None, "lower": 0.16, "even": 40, "as": None}

# ---- the rings of the net round the mouth

FIRST, CONTACT, LAST = 7, 15, 25                                   # of the rings counted down from the tip of the nose: the outermost told here, the one where the lips meet, the last inside


@functools.lru_cache(maxsize=1)
def rings():
    """The closed rings of points round the mouth, from the skin (`FIRST`) into the mouth (`LAST`): rows of 38 numbers of points, each from the middle of the upper lip over the left side of the
    character to the middle of the lower lip (19) and back."""
    import toon_start as start
    faces, raw = start.base().faces["body"][..., 0], start.base().points
    beside, of = {}, {}
    for number, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, -1)):
            beside.setdefault(a, set()).add(b)
            beside.setdefault(b, set()).add(a)
            of.setdefault(a, []).append(number)

    def walk(a, b, many):
        """Straight on through the net."""
        out = [a, b]
        while len(out) < many and len(beside[out[-1]]) == 4:
            near = {point for number in of[out[-1]] if out[-2] in faces[number] for point in faces[number]}
            ahead = [point for point in beside[out[-1]] if point not in near]
            if len(ahead) != 1:
                break
            out.append(ahead[0])
        return out

    middle = walk(297, 302, LAST + 1)                              # from the tip of the nose down its middle, over the upper lip into the mouth
    return np.array([walk(point, next(one for one in beside[point] if raw[one, 0] > 1e-5), 38) for point in middle[FIRST:]])


def ringed(step, most=3):
    """The move of an opening mouth, each ring round it in one even curve: MakeHuman's pulls the middle of the lower lip alone, and an "O" was a "V". `step`: n x 3, `most` waves on a ring."""
    out = step.copy()
    for number, ring in enumerate(rings()):
        waves = np.fft.rfft(step[ring], axis=0)
        waves[most + 1:] = 0
        much = float(rise(number, -1, 2) * rise(number, 16, 9))
        out[ring] += much * (np.fft.irfft(waves, 38, axis=0) - step[ring])
    return out


def at_corners(points, step, rounds=14):
    """The move of a jaw evened out in the skin beside the corners of the mouth (`points` as `toon_start` has them): the net is narrow there, one ring fell further than the next, and a dark slit opened beside the lower lip."""
    import toon_heads
    corner = points[rings()[CONTACT - FIRST][[11, 12]]].mean(axis=0)
    unit = np.linalg.norm(np.ptp(points[rings()[CONTACT - FIRST]], axis=0)[0]) / 2
    far = np.linalg.norm((points[:SKIN] * (1, 1, 1) - corner * np.where(points[:SKIN, :1] < 0, (-1, 1, 1), (1, 1, 1))) / unit, axis=1)
    much = rise(far, 0.85, 0.35) * ~inside()
    much[rings()[CONTACT - FIRST]] = 0
    return toon_heads.eased(step, much, rounds)


# Where on the round of a cushion each ring lies: degrees from the line where the lips meet over the front to the skin.
ROUND = (0, 24, 52, 82, 112, 142)
OVER = 0.005
# The seam between the flank of a ridge and the cheek is never sharper than this more than the one at the wing: a tighter one the net cannot carry, and it showed as ripples along a strong nose.
SEAM = 0.075


CORE = (7152, 7153, 7154, 7155, 7156, 7157, 7158)                 # the points in the middle of the left nostril of the net: round them lie closed loops of fourteen points each
# How far before the skin of the lip a nostril ends.
NOSTRIL_END = 0.026
# Each loop from the middle out: how broad it is against the opening, and how far up in the hole (1: its floor). The fourth is the opening itself, the fifth lies on the skin round it.
NOSTRIL = ((0.45, 1.0), (0.74, 0.90), (0.90, 0.42), (1.0, 0.0), (1.40, 0.0))


@functools.lru_cache(maxsize=1)
def nostril_loops():
    """For the left and the right nostril: the side (1, -1), and loop by loop the numbers of its points and where they lie, aside and to the back, in shares of the net's own opening."""
    import toon_start as start
    faces, raw = start.base().faces["body"][..., 0], start.base().points[:SKIN]
    loops, seen = [np.array(CORE)], set(CORE)
    for _ in NOSTRIL[1:]:
        near = np.setdiff1d(faces[np.isin(faces, loops[-1]).any(axis=1)].ravel(), list(seen))
        loops.append(near)
        seen |= set(near.tolist())
    plan = raw[:, [0, 2]] * (1, -1)
    rim = plan[loops[3]]
    middle, half = (rim.max(axis=0) + rim.min(axis=0)) / 2, np.ptp(rim, axis=0) / 2
    spots = [(plan[loop] - middle) / half for loop in loops]
    # Every loop round: a point keeps its direction from the middle, and all are as far from it. The innermost keep their own places.
    spots = [one / np.linalg.norm(one, axis=1).max() if number == 0 else one / np.linalg.norm(one, axis=1)[:, None] for number, one in enumerate(spots)]
    other = [np.array([np.argmin(np.abs(raw - raw[point] * (-1, 1, 1)).sum(axis=1)) for point in loop]) for loop in loops]
    return (1, loops, spots), (-1, other, spots)


def nostrils_laid(out, field):
    """The loops round each nostril laid as an opening in the underside of the nose (`nostril_rim`), changed in `out`. Gives the points that stay as they are laid here."""
    aside, behind, wide, long, turned, deep = field.told["nostril_rim"]
    turned, held = np.radians(turned), []
    middle = np.array([aside, field.tip[1] - field.told["tip_size"][1] + behind])
    for side, loops, spots in nostril_loops():
        ends = None
        for number, (points, spot) in enumerate(zip(loops, spots)):
            broad, up = NOSTRIL[number]
            u, v = (spot * broad * (wide, long)).T
            place = np.stack([middle[0] + u * np.cos(turned) + v * np.sin(turned), middle[1] - u * np.sin(turned) + v * np.cos(turned)], axis=1)
            # (No further back than the skin of the lip: an opening that went on into it left a shelf there, a light chip under the nose from the front.)
            if ends is None:
                front, last = place[:, 1].min(), place[:, 1].max()
                over = float(np.max(place[:, 1] - field.back(place[:, 0], under_the_nose(field, place)))) + NOSTRIL_END
                ends = front, 1 - np.clip(over / max(last - front, 1e-6), 0, 0.6)
            place[:, 1] = ends[0] + (place[:, 1] - ends[0]) * ends[1]
            # (The hole goes up from the underside of the nose.)
            out[points] = np.column_stack([side * np.maximum(place[:, 0], 0.004), place[:, 1], under_the_nose(field, place) + deep * up])
            if number < 4:
                held.append(points)
    return np.concatenate(held)


def outside(out, inner, ring, aside, side, middle, least=0.018):
    """A ring round the mouth at least so far outside of the one within it, round the corners (`middle`: a place just inside of the left one). They lie close there: one crossed the next where a mouth was made
    narrower, and the line between the lips ended in a small dark hook. Changes `out`."""
    much = rise(aside, 8, 10.5) * rise(aside, 15.5, 13)
    for left in (1, -1):
        mine = np.flatnonzero((aside >= 7) & (aside <= 16) & (side == left))
        off = lambda ring: np.stack([left * out[ring[mine], 0] - middle[0], out[ring[mine], 2] - middle[1]], axis=1)
        within, here = off(inner), off(ring)
        turn, order = np.arctan2(here[:, 1], here[:, 0]), np.argsort(np.arctan2(within[:, 1], within[:, 0]))
        wanted = np.interp(turn, np.arctan2(within[:, 1], within[:, 0])[order], np.linalg.norm(within, axis=1)[order]) + least
        far = np.maximum(np.linalg.norm(here, axis=1), 1e-6)
        here = here * (1 + much[mine] * np.maximum(wanted / far - 1, 0))[:, None]
        out[ring[mine], 0], out[ring[mine], 2] = left * (here[:, 0] + middle[0]), here[:, 1] + middle[1]


def led(local, field):
    """The points of the lips on their cushions, those inside the mouth behind them as they were, and which points belong to the lower lip or to what is under it."""
    out, net = local.copy(), rings()
    column = np.arange(38)
    aside = np.where(column <= 19, column, 38 - column)
    low = aside >= 12
    line = local[net[CONTACT - FIRST]]
    side = np.sign(line[:, 0]) * (aside % 19 > 0)
    s = np.abs(line[:, 0]) / np.abs(line[:, 0]).max()
    s = np.where((aside == 11) | (aside == 12), 1.0, np.where(aside == 10, np.maximum(s, 0.955), np.where(aside == 13, np.maximum(s, 0.96), s)))
    for ring, turn in enumerate(ROUND):
        points = net[CONTACT - FIRST - ring]
        x = s * field.half * (1 + 0.016 * ring * rise(s, 0.6, 1.0))
        turn = np.radians(turn)
        place = np.empty((38, 3))
        for under in (False, True):
            tall, thick, middle = field.lip(np.minimum(x, field.half), under)
            mine, way = low == under, -1 if under else 1
            # The edge of the lower lip goes up behind the upper one by a hair: so no gap is seen between two rows of straight pieces.
            over = under * (1 - np.sin(turn)) * OVER * rise(s, 1.0, 0.85)
            if not under:
                middle = middle - field.leans(x, -np.cos(turn))
            place[mine] = np.stack([side * x, middle - thick * np.sin(turn) + over, field.meet(x) + way * tall * (1 - np.cos(turn)) + over], axis=1)[mine]
        if ring == 0:
            line_, step = place, place - out[points]
        edge_step = place - out[points]
        out[points] = place
    # The rings outside of the red go with its edge, less and less: left where they were they came to lie over it.
    for ring, much in zip(range(len(ROUND), CONTACT - FIRST + 1), (0.80, 0.55, 0.30)):
        out[net[CONTACT - FIRST - ring]] += much * edge_step
        outside(out, net[CONTACT - FIRST - ring + 1], net[CONTACT - FIRST - ring], aside, side, (field.half - 0.02, float(field.meet(np.array([field.half]))[0])))
    # What lies inside goes with the line, less and less.
    for ring in range(CONTACT + 1, LAST + 1):
        points = net[ring - FIRST]
        out[points] += step * float(rise(ring, CONTACT + 8, CONTACT + 1))
        # At the corners never past the line, or the lining comes out beside the mouth.
        deep = ring - CONTACT
        if deep == 1:
            # The upper lip has a floor that reaches back over the lower one, however far behind it that stands: no gap between them from any side.
            behind = field.lip(np.abs(line_[:, 0]), True)[2]
            out[points[~low], 1] = np.maximum(out[points, 1], behind + 0.030)[~low]
            out[points[~low], 2] = (field.meet(line_[:, 0]) - 0.002)[~low]
            out[points[low], 2] = np.minimum(out[points, 2], field.meet(line_[:, 0]) - 0.004)[low]
        if deep <= 4:
            out[points, 1] = np.maximum(out[points, 1], line_[:, 1] + 0.022 * deep)
            out[points, 0] = side * np.minimum(np.abs(out[points, 0]), np.maximum(np.abs(line_[:, 0]) - 0.012 * deep * rise(s, 0.6, 1.0), 0))
    # The lining behind the lips stays behind the skin, or its folds come out of it over and under the mouth.
    lining = np.flatnonzero(inside() & (out[:, 1] < 0.0) & (np.abs(out[:, 0]) < 1.5 * field.half) & (out[:, 2] > field.level - 0.40))
    lining = np.setdiff1d(lining, net[CONTACT - FIRST + 1])
    out[lining, 1] = np.maximum(out[lining, 1], field.ground.back(out[lining, 0], out[lining, 2]) + 0.055)
    under = local[:, 2] < field.meet(local[:, 0])
    # (The first rows inside too: they are the back of the lips, and are painted as such.)
    for ring in net[:CONTACT - FIRST + 4]:
        under[ring] = low
    return out, under


@functools.lru_cache(maxsize=1)
def inside():
    """The points in the mouth, behind the line where the lips meet."""
    import toon_start as start
    faces = start.base().faces["body"][..., 0]
    edge, found = np.zeros(SKIN, bool), np.zeros(SKIN, bool)
    edge[rings()[CONTACT - FIRST]] = True
    found[rings()[CONTACT - FIRST + 1]] = True
    while True:
        some = found[faces].any(axis=1)
        new = np.zeros(SKIN, bool)
        new[faces[some].ravel()] = True
        new &= ~edge
        if (new == found).all():
            return found
        found = new


def hang(told, back):
    """How far the underside of the jaw hangs under a straight line, so far behind the foot of the chin."""
    much, behind = told["jaw_hang"]
    off = back - behind
    return much * np.where(off < 0, bump(off / (behind + 0.16)), bump(off / 0.80))


def foot_of(local, told, foot):
    """How low the egg of the face reaches at each place: at the chin its foot, behind it higher and higher along the jaw."""
    first, middle, side = told["jaw"]
    gone = np.clip(local[:, 1] - first, 0, None)
    return foot + (middle + (side - middle) * rise(np.abs(local[:, 0]), 0.10, 0.60)) * gone * gone / (gone + 0.15)


def face_egg(local, told, foot):
    """How far each place is from the middle of the egg of the face, as a share of the way to its surface; and the middle. Over its `level` the cuts go straight up, `wide` going over to `temple` at the eyes; under
    it they draw together down to the `foot` of the chin, rounder at the sides than in front (`bow`), and the foot itself rises behind the chin, as the line of the jaw does towards the ear (`jaw`: from where on,
    how steeply in the middle, over the throat, and at the side). Behind its middle, `behind` the eyes, the sides run straight back."""
    x, y, z, level = np.abs(local[:, 0]), local[:, 1], local[:, 2], told["level"]
    up = np.clip((z - level) / -level, 0, 1)
    low = np.clip((level - z) / (level - foot), 0, 1)
    ahead, behind, square = (told[name][0] + (told[name][1] - told[name][0]) * low * low * (3 - 2 * low) for name in ("ahead", "behind", "square"))
    wide = told["wide"] + (told["temple"] - told["wide"]) * up * up * (3 - 2 * up)
    ring = ((x / wide) ** square + (np.maximum(behind - y, 0) / (ahead + behind)) ** square) ** (1 / square)
    down = np.clip((level - z) / np.maximum(level - foot_of(local, told, foot), 0.12), 0, None)
    # (It begins to draw in softly: with less than a square of the way a line showed round the cheeks at that height.)
    down = down * down * 1.25 / (down + 0.25)
    # (`front`: from where on, seen from the eyes, it is front: the chin goes straight down there and its underside is round.)
    bow = told["bow"][0] + (told["bow"][1] - told["bow"][0]) * rise(x / wide, told["bow"][2], 0.0) * rise(y, *told["front"])
    # (`bow_back`: how square the cut is behind, and from where to where it gets so: there the cheek goes straight down to the line of the jaw and turns under it with an edge.)
    if told["bow_back"]:
        bow = bow + (told["bow_back"][0] - bow) * rise(y, *told["bow_back"][1:])
    return (ring ** bow + down ** bow) ** (1 / bow), np.stack([0 * x, np.maximum(y, behind), np.maximum(z, level)], axis=1)


def egg_laid(local, style, foot):
    """The face from under the eyes to the chin and back to the jaw laid on one egg (`egg`), as a head is begun in clay: cheeks, chin, nose and mouth are built on it. `as`: the outline it stands for; one that is
    told other makes it broader or narrower there."""
    import toon_heads
    told = {**EGG, **style["relief"]["egg"]}
    # (`chin_ahead`: how much further out this one's chin stands than that of the form.)
    told["ahead"] = (told["ahead"][0], told["ahead"][1] + style.get("chin_ahead", 0.0))
    y = local[:, 1]
    # Up to under the eyes in front, to the temple at the side, back to before the ear, underneath to where the throat begins.
    high, low = toon_heads.line(y, (-0.25, 0.10, 0.62), told["upper"][0]), toon_heads.line(y, (-0.25, 0.10, 0.62), told["upper"][1])
    foot = foot - told["lower"]
    under = foot_of(local, told, foot)
    share = rise(local[:, 2], high, low) * rise(y, told["last"][1], told["last"][0]) * rise(local[:, 2], under - 0.16, under - 0.02)
    # (`throat_wide`: how far aside the throat goes, from where to where it ends; past that the egg holds down to the line of the jaw.)
    share *= 1 - rise(local[:, 2], under + 0.30, under + 0.06) * rise(y, *told["throat"]) * (rise(np.abs(local[:, 0]), *told["throat_wide"]) if told["throat_wide"] else 1)
    grow = np.array(style["outline"], float) / told["as"] if told["as"] else np.ones(len(toon_heads.LEVELS))
    broad = toon_heads.line((local[:, 2] - foot) / -foot, (-0.4, *toon_heads.LEVELS, 1.6), (1, *grow, 1))
    for _ in range(3):
        slim = local / np.column_stack([broad, np.ones((len(y), 2))])
        far, middle = face_egg(slim, told, foot)
        slim = slim + (share * (1 / np.maximum(far, 0.3) - 1))[:, None] * (slim - middle)
        local = slim * np.column_stack([broad, np.ones((len(y), 2))])
    # Under each eye and beside it the egg goes in to where the lids lie.
    wide, tall, deep = told["eyes"]
    local = local + np.outer(share * deep * np.clip(1 - np.hypot((np.abs(local[:, 0]) - 0.5) / wide, local[:, 2] / tall), 0, 1) ** 2, (0, 1, 0))
    # Where it goes over into the temple as it was, and behind into the jaw, the throat and the neck, that is evened out.
    # (Not where the egg itself lies: evened there, forty rounds took a fifth of its breadth off the jaw.)
    behind = (1 - share) * rise(y, 0.25, 0.50) * rise(y, 1.25, 0.95) * rise(local[:, 2], -0.35, -0.55) * rise(local[:, 2], foot - 0.40, foot - 0.10)
    local = toon_heads.eased(local, np.maximum(np.clip(5 * share * (1 - share), 0, 1), behind), int(told["even"]))
    # (`hinge`: under the lobe of the ear, where the line of the jaw ends between throat, neck and cheek: how far behind the eyes, how high, how far it reaches back and up, rounds. Rows of the net that went with the egg lay there beside others that did
    # not, in folds like whiskers.)
    if told["hinge"]:
        back, high, deep, tall, rounds = told["hinge"]
        knot = bump(np.hypot((local[:, 1] - back) / deep, (local[:, 2] - high) / tall)) ** 0.5 * (1 - rise(toon_heads.ear_points()[:len(local)], 0.02, 0.20))
        local = toon_heads.eased(local, np.minimum(1.3 * knot, 1), int(rounds))
    return local


def with_bodies(local, looks, known, told):
    """Cheeks, chin and jaw as round bodies laid on the face as it is, before nose and mouth are built on it: where a ball stands out of the skin the skin goes out to it, softly round its rim.

    `cheek_ball`: how far aside its middle is, how high (0 at the tip of the nose, 1 at the mouth), how far it stands out; `cheek_size`, `cheek_soft`. `chin_ball`: how high (0 at the foot of the
    chin, 1 at the mouth) and how far it stands out; `chin_size`, `chin_soft`. `jaw_line`: how far the line from the chin to the lobe of the ear stands out, how far it sags in its middle, how
    thick it is; `jaw_under`: how much higher the skin goes behind the chin, so that it turns in quickly to the neck; `jaw_hang`: how far the underside hangs in
    a full soft curve, and how far behind the chin it is lowest; `jowl`: how far the face goes in between cheek and chin, beside the mouth."""
    out, aside = local.copy(), np.abs(local[:, 0])
    front = looks[:, 1] < 0.35
    mirrored = np.column_stack([aside, local[:, 1:]])
    facing = np.column_stack([looks[:, 0] * np.where(local[:, 0] < 0, -1, 1), looks[:, 1:]])
    sign = np.where(local[:, 0] < 0, -1.0, 1.0)

    def lay(body, soft, share=1.0, most=0.25):
        """The skin out to a body told as a distance (as a function of places)."""
        nonlocal mirrored
        far = body(mirrored)
        much = np.clip(soft - np.abs(far), 0, None) / soft
        way = np.stack([(body(mirrored + 0.004 * one) - body(mirrored - 0.004 * one)) / 0.008 for one in np.eye(3)], axis=1)
        way = 0.5 * way / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None] + 0.5 * facing
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
        step = np.minimum(np.maximum(-far, 0) + much * much * soft / 4, most) * share * front
        mirrored = mirrored + step[:, None] * way

    def ball(x, z, size, stands):
        """A ball that stands out of the skin at a place seen from the front."""
        near = np.flatnonzero(front & (local[:, 1] < 0.6))
        near = near[np.argsort(np.hypot(aside[near] - x, local[near, 2] - z))[:6]]
        at, way = mirrored[near].mean(axis=0) * (x > 0, 1, 1), facing[near].mean(axis=0) * (x > 0, 1, 1)
        way /= np.linalg.norm(way)
        size = np.array(size)
        middle = at + way * (stands - np.linalg.norm(size * way))
        return lambda place: egg(place, middle, size)

    eyes_off = rise(local[:, 2], -0.17, -0.34)
    if told["jowl"]:
        x, z = 0.60, 0.45 * known.mouth + 0.55 * known.foot[2]
        mirrored = mirrored - (told["jowl"] * bump(np.hypot((aside - x) / 0.42, (local[:, 2] - z) / 0.32)) * front)[:, None] * facing
    if told["cheek_ball"][2]:
        x, high, stands = told["cheek_ball"]
        lay(ball(x, known.tip[2] + high * (known.mouth - known.tip[2]), told["cheek_size"], stands), told["cheek_soft"], eyes_off)
    if told["jaw_line"][0]:
        stands, sag, thick = told["jaw_line"]
        first, last = np.array([0.10, known.foot[1] + 0.10, known.foot[2] + 0.05]), np.array([known.side - 0.02, known.ear[1] - 0.10, known.ear[2] - 1.05 * known.ear_half[1]])
        t = np.linspace(0, 1, 9)
        line = first + t[:, None] * (last - first) + np.outer(np.sin(np.pi * t), (0.55 * sag, 0.0, -sag))
        # The line lies as deep in the skin as it is thick, but for what it stands out.
        for number, place in enumerate(line):
            near = np.argsort(np.linalg.norm(local * (0, 1, 1) + np.column_stack([aside, 0 * aside, 0 * aside]) - place, axis=1))[:5]
            line[number] = mirrored[near].mean(axis=0) + facing[near].mean(axis=0) * (stands - thick)
        lay(lambda place: tube(place, line, np.full(9, thick)), 0.18, eyes_off)
    if told["chin_ball"][1]:
        high, stands = told["chin_ball"]
        lay(ball(0.0, known.foot[2] + high * (known.mouth - known.foot[2]), told["chin_size"], stands), told["chin_soft"], rise(local[:, 2], known.mouth - 0.10, known.mouth - 0.24))
    if told["jaw_under"]:
        behind = rise(mirrored[:, 1], known.foot[1] + 0.12, known.foot[1] + 0.62) * rise(mirrored[:, 1], known.foot[1] + 2.0, known.foot[1] + 1.25)
        level = known.foot[2] + 0.10
        mirrored[:, 2] += told["jaw_under"] * behind * rise(mirrored[:, 2], level + 0.30, level) * rise(mirrored[:, 2], level - 1.1, level - 0.25) * rise(aside, 1.0, 0.45)
    if told["jaw_hang"][0]:
        mirrored[:, 2] -= hang(told, mirrored[:, 1] - known.foot[1]) * rise(facing[:, 2], 0.05, -0.55) * rise(aside, 0.80, 0.10) * rise(mirrored[:, 2], known.foot[2] + 0.34, known.foot[2] + 0.12) * rise(mirrored[:, 2], known.foot[2] - 0.6, known.foot[2] - 0.25)
    out[:] = mirrored * np.column_stack([sign, np.ones(len(sign)), np.ones(len(sign))])
    # The way they went, not the skin, is evened out: so no step of the net shows and no feature is lost.
    import toon_heads
    return local + toon_heads.eased(out - local, np.ones(SKIN), 16)


def shaped(local, style, known, lips=None):
    """The points of the skin (n x 3, both sides) with nose and mouth built anew, the field they lie on, and which points belong to the lower lip and under it."""
    import toon_heads
    import toon_start as start
    style = {**style, "relief": numbers(style, lips)}
    hidden = inside()
    faces = start.base().faces["body"][..., 0]
    if style["relief"]["egg"]:
        local = np.where(hidden[:, None], local, egg_laid(local, style, known.foot[2]))
    across = np.cross(local[faces[:, 2]] - local[faces[:, 0]], local[faces[:, 3]] - local[faces[:, 1]])
    looks = np.stack([np.bincount(faces.ravel(), np.repeat(across[:, axis], 4), SKIN) for axis in range(3)], axis=1)
    # (Unevenness of the net must not show in what stands out along it.)
    looks = looks / np.maximum(np.linalg.norm(looks, axis=1), 1e-9)[:, None]
    local = np.where(hidden[:, None], local, with_bodies(local, looks, known, style["relief"]))
    local = local + pushed(local, (*style["relief"]["strokes"], *(((aside, up + known.foot[2]), *rest) for (aside, up), *rest in style["relief"]["chin_strokes"]),
                                    *(((aside, up + known.mouth), reach, tuple(style.get("low_cheeks", 0.0) * part for part in goes), *rest) for (aside, up), reach, goes, *rest in style["relief"]["cheek_strokes"]),
                                    *(((aside, up + known.mouth), reach, tuple(style.get("apples", 0.0) * part for part in goes), *rest) for (aside, up), reach, goes, *rest in style["relief"]["apple_strokes"]),
                                    *(((aside, up + known.mouth), reach, tuple(style.get("beside_chin", 0.0) * part for part in goes), *rest) for (aside, up), reach, goes, *rest in style["relief"]["jowl_strokes"]),
                                    *(((aside, up + known.foot[2]), reach, tuple(style.get("chin_square", 0.0) * part for part in goes), *rest) for (aside, up), reach, goes, *rest in style["relief"]["square_strokes"]),
                                    *(((aside, up - style["nose"]), reach, tuple(style.get("beside_nose", 0.0) * part for part in goes), *rest) for (aside, up), reach, goes, *rest in style["relief"]["nose_strokes"]),
                                    *((at, reach, tuple(style.get("beside_eyes", 1.0) * part for part in goes), *rest) for at, reach, goes, *rest in style["relief"]["side_strokes"])))
    field = Field(local, ~hidden & (looks[:, 1] < -0.45 * np.linalg.norm(looks, axis=1)), style)
    out, low = led(local, field)
    share = field.region(local) * ~hidden
    line = rings()[CONTACT - FIRST]
    share[line] = 0
    # At the corner the cushions are as thin as nothing: there the rings stay as they were laid.
    # (Their outer edge does go on to the surface, or it stood off the skin beside it as a stroke.)
    red = rings()[CONTACT - FIRST - len(ROUND) + 2:CONTACT - FIRST]
    share[red] *= rise(np.abs(out[red, 0]) / field.half, 1.0, 0.80)
    pairs = toon_heads.neighbours()
    fixed = np.zeros(SKIN, bool)
    fixed[rings()[CONTACT - FIRST - len(ROUND) + 1:CONTACT - FIRST + 1]] = True
    if style["relief"]["nostril_rim"]:
        held = nostrils_laid(out, field)
        share[held], fixed[held] = 0, True
    # (The rings next to the red round the corners stay as far out as they were laid: the crowd of points there drew them in.)
    loose, aside = np.ones(SKIN), np.minimum(np.arange(38), 38 - np.arange(38))
    for ring, much in zip((9, 8), (1.0, 0.6)):
        loose[rings()[ring - FIRST]] = 1 - much * rise(aside, 8, 10.5) * rise(aside, 15.5, 13)
    some = np.flatnonzero(share > 0)
    pairs = pairs[~hidden[pairs].any(axis=1)]
    many = np.bincount(pairs.ravel(), minlength=SKIN)[:, None]

    def between(place, slope):
        """Each point a little nearer to the middle of those beside it, along the surface only."""
        whole = out.copy()
        whole[some] = place
        middle = np.stack([np.bincount(pairs[:, 0], whole[pairs[:, 1], axis], SKIN) + np.bincount(pairs[:, 1], whole[pairs[:, 0], axis], SKIN) for axis in range(3)], axis=1) / np.maximum(many, 1)
        way = 0.60 * (share * ~fixed * loose)[some, None] * (middle[some] - place)
        slope = slope / np.maximum(np.linalg.norm(slope, axis=1), 1e-9)[:, None]
        return place + way - (way * slope).sum(axis=1)[:, None] * slope

    # The nose first straight out from its own middle: points deep in a body do not know which way is out, and the net tore over the ball.
    of_nose = np.flatnonzero((share > 0.3) & (np.abs(out[:, 0]) < 1.15 * style["wing"]) & (out[:, 2] > field.tip[2] - 0.09) & (out[:, 2] < 0))
    out[of_nose] = field.outermost(out[of_nose], low[of_nose])
    out[some] = field.laid(out[some], low[some], share[some], 24, between)
    # Where the region ends the ground and the cheek flow into each other: a rim there showed as a groove beside nose and mouth.
    whole = field.region(local) * ~hidden
    rim = np.clip(4 * whole * (1 - whole), 0, 1) * (out[:, 2] < -0.12) * (corner_free(field, out) == 1) * ~fixed
    rim *= 1 - rise(np.abs(out[:, 0]), style["wing"] + 0.14, style["wing"] + 0.05) * rise(out[:, 2], field.level + 0.12, field.level + 0.20) * rise(out[:, 2], field.tip[2] + 0.30, field.tip[2] + 0.12)
    out = toon_heads.eased(out, rim[:SKIN], 14)
    x, z = np.abs(out[:, 0]), out[:, 2]
    # Round the eye the skin is plain: MakeHuman's has a fold over the lid and a bag under it, and the new lids lay in them.
    # (Over it and under it; at its corners the skin turns away, and evened there it sank to a pocket.)
    plain = np.maximum(bump(np.hypot((x - 0.52) / 0.40, (z + 0.31) / 0.20)), bump(np.hypot((x - 0.52) / 0.40, (z - 0.31) / 0.15))) ** 0.5 * rise(out[:, 1], 0.55, 0.30) * ~hidden
    # And beside the bridge, under the inner corner, where an old skin is puckered.
    plain = np.maximum(plain, bump(np.hypot((x - 0.20) / 0.13, (z + 0.09) / 0.14)) ** 0.5 * rise(x, 0.09, 0.16) * ~hidden)
    # And over that corner, where the old lid stood out over its ball: a knob between the nose and the new one.
    out = toon_heads.eased(out, (bump(np.hypot((x - 0.19) / 0.15, (z - 0.12) / 0.17)) ** 0.5 * rise(out[:, 1], 0.55, 0.30) * ~hidden)[:SKIN], int(style["relief"]["corner_plain"]))
    out = toon_heads.eased(out, plain[:SKIN], int(style["relief"]["eye_plain"]))
    # From the cheekbone down to the jaw one plane (`cheek_plain`, rounds).
    if style["relief"]["cheek_plain"]:
        plane = rise(x, 0.40, 0.56) * rise(z, -0.14, -0.50) * rise(z, known.foot[2] - 0.02, known.foot[2] + 0.12) * rise(out[:, 1], known.ear[1] - 0.10, known.ear[1] - 0.35) * ~hidden
        out = toon_heads.eased(out, plane[:SKIN], int(style["relief"]["cheek_plain"]), 0.25)
    out = out + brows(out, style["relief"]) * ~hidden[:, None]
    out = unfolded(out, faces, hidden | fixed, field)
    out[:, 0] = within_the_cheeks(out, hidden, field.half, known.foot[2], field.level)
    out = pocket_behind(out)
    return out, SimpleNamespace(field=field, low=low, share=share, line=line, foot=known.foot[2], chin=known.foot, lobe=known.lobe)


def pocket_behind(local, least=0.045):
    """The pocket of skin inside of the mouth, at least so far behind the skin before it: on a face with flat cheeks its lowest fold lay a quarter of a millimetre under them, and any move of the mouth brought it out."""
    import toon_eyes
    import toon_start as start
    faces, hidden, own = start.triangles_of("body")[0], inside(), rings()[CONTACT - FIRST:CONTACT - FIRST + 4]
    seen = lambda place: place[:, [0, 2, 1]] * (1, 1, -1)
    some = np.setdiff1d(np.flatnonzero(hidden & (local[:, 1] < 0.6)), own)
    before = -toon_eyes.Front(seen(local), faces[~hidden[faces].any(axis=1)]).look(seen(local[some])[:, :2])[2]
    out = local.copy()
    # (What lies far behind is the back of the head, seen through the mouth.)
    out[some, 1] = np.where(before < local[some, 1] + 0.3, np.maximum(local[some, 1], before + least), local[some, 1])
    return out


def within_the_cheeks(local, hidden, half, foot, level, room=0.08):
    """How far aside each point is, those inside the mouth no farther than `room` under the skin beside them: in a narrow lower face the lining came through it, two dark spots on the jaw.
    (Not the first rows inside of the lips: drawn to the middle by themselves they hung as two flaps of skin across the corners of an open mouth.)"""
    aside = np.abs(local[:, 0])
    lining = np.setdiff1d(np.flatnonzero(hidden & (aside > 0.7 * half)), rings()[CONTACT - FIRST:CONTACT - FIRST + 4])
    skin = np.flatnonzero(~hidden & (aside > 0.25) & (local[:, 1] > -0.30) & (local[:, 1] < 1.1) & (local[:, 2] > foot - 0.05) & (local[:, 2] < level + 0.55))
    far = np.hypot(local[lining, 1][:, None] - local[skin, 1], local[lining, 2][:, None] - local[skin, 2])
    most = aside[skin][np.argsort(far, axis=1)[:, :5]].min(axis=1) - room
    out = local[:, 0].copy()
    out[lining] = np.sign(out[lining]) * np.minimum(aside[lining], np.maximum(most, 0.5 * half))
    return out


def curve(x, places):
    """A soft line through some places (aside, up)."""
    fine = np.linspace(places[0][0], places[-1][0], 61)
    high = np.interp(fine, *np.transpose(places))
    for _ in range(40):
        high[1:-1] = (high[:-2] + 2 * high[1:-1] + high[2:]) / 4
    return np.interp(x, fine, high)


def pushed(local, strokes):
    """The soft pushes of `strokes` (before nose and mouth are built, so that they lie on the face as it is then: cheekbone, cheek, jaw) and of `strokes_last` (when all is done: round the eye)."""
    x, z, step = np.abs(local[:, 0]), local[:, 2], np.zeros(local.shape)
    # (A fourth pair, if there is one: how far behind the eyes a stroke lies and how far it reaches before and behind that.)
    for (aside, up), (one, two), (out, forth, lift), *deep in strokes:
        much = bump(np.hypot((x - aside) / one, (z - up) / two))
        for back, reach in deep:
            much = much * bump((local[:, 1] - back) / reach)
        step += much[:, None] * np.array([out, -forth, lift])
    step *= rise(local[:, 1], 1.0, 0.55)[:, None]
    step[:, 0] *= np.where(local[:, 0] < 0, -1.0, 1.0)
    return step


def brows(local, told):
    """The bone of the brows and the hollow between it and the lid, laid when all else is done and evened out."""
    x, z = np.abs(local[:, 0]), local[:, 2]
    front, step = rise(local[:, 1], 1.0, 0.55), np.zeros(local.shape)
    line, (ahead, broad) = curve(x, told["brow"]), told["brow_ahead"]
    step[:, 1] -= ahead * bump((z - line) / np.where(z > line, 2.0 * broad, broad)) * rise(x, 1.15, 0.75)
    under, deep, wide = told["orbit"]
    step[:, 1] += deep * bump((z - line + under) / wide) * rise(x, 0.10, 0.24) * rise(x, 1.05, 0.80)
    return step * front[:, None] + pushed(local, told["strokes_last"])


def turned_back(local, faces, but, field):
    """Which faces on the front of the face look backwards: a fold. `but`: points that may (the inside of the mouth, the lips at their crease). The underside of the nose is left out too."""
    corners = local[faces]
    across = np.cross(corners[:, 2] - corners[:, 0], corners[:, -1] - corners[:, 1]) if faces.shape[1] == 4 else np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size, middle = np.linalg.norm(across, axis=1), corners.mean(axis=1)
    x, z = np.abs(middle[:, 0]), middle[:, 2]
    here = (x < 0.80) & (z < 0.70) & (z > field.level - 0.22) & (middle[:, 1] < 0.10) & (np.hypot((x - 0.50) / 0.46, z / 0.26) > 1) & ~but[faces].any(axis=1)
    nose = (x < 1.25 * (field.wing[0] + field.told["wing_size"][0])) & (z < field.wing[2] + 0.02) & (z > field.level + 0.10)
    # A full lower lip is round underneath too.
    lip = (corner_free(field, middle) < 1) | (x < field.half) & (z < field.level) & (z > field.level - 2 * field.told["lower"][0] - 0.05)
    out = here & ~nose & ~lip & (across[:, 1] > 0.05 * size) & (size > 1e-7)
    # Under the nose the skin may look down and back, but never against the surface it lies on.
    under = np.flatnonzero(here & nose & (size > 1e-7))
    if len(under):
        out[under] = (across[under] * field.slope(middle[under], np.zeros(len(under), bool))).sum(axis=1) < 0
    return out


def unfolded(local, faces, but, field, rounds=70):
    """Folds drawn flat: the points of every face that looks backwards, and those beside them, go to the middle of their neighbours until none is left."""
    import toon_heads
    for number in range(rounds):
        back = turned_back(local, faces, but, field)
        if not back.any():
            break
        much = np.zeros(len(local))
        much[faces[back].ravel()] = 1
        for _ in range(2):
            much[faces[(much[faces] > 0).any(axis=1)].ravel()] = np.maximum(much[faces[(much[faces] > 0).any(axis=1)].ravel()], 0.5)
        local = toon_heads.eased(local, much * ~but, 3)
        # The nose keeps its form: what was drawn flat goes back on to it, half way.
        near = np.flatnonzero((much > 0) & ~but & (np.abs(local[:, 0]) < field.wing[0] + 0.08) & (local[:, 2] > field.level + 0.12))
        if len(near) and number < rounds - 40:
            local[near] = field.laid(local[near], np.zeros(len(near), bool), np.full(len(near), 0.5), 1)
    return local


def normals(points, faces):
    across = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    out = np.stack([np.bincount(faces.ravel(), np.repeat(across[:, axis], 3), len(points)) for axis in range(3)], axis=1)
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]


# How far off the straight edge the middle of it must lie to get a point of its own, in the first round and in the second (eye distances).
ROUNDER = (0.0026, 0.0016)


def round_about(local):
    """Chin, cheeks, jaw and the skin right under it."""
    x, y, z = np.abs(local[:, 0]), local[:, 1], local[:, 2]
    return (z < -0.16) & (z > -1.75) & (y < 1.15) & (x < 1.28)


def brow_about(local):
    """The brow and the skin round the eyes: there the net is coarsest, and the bone over the eyes (`brows`) was a row of facets."""
    x, y, z = np.abs(local[:, 0]), local[:, 1], local[:, 2]
    return (z > -0.24) & (z < 0.80) & (y < 0.45) & (x < 1.15)


def corner_free(field, local):
    """0 at the corners of the mouth, 1 away from them."""
    x = np.abs(local[:, 0])
    return rise(np.hypot((x - field.half) / 0.055, (local[:, 2] - field.meet(np.full(len(x), field.half))) / 0.045), 0.6, 1.4)


# ---- the paint of the lips, and their room on the map

# A free place on MakeHuman's map (left, bottom, wide, tall): there the faces round the mouth lie as they are seen from the front, some five times finer than where they were; and how far the two lips
# are apart there (eye distances).
ROOM, ROOM_GAP = (0.628, 0.893, 0.358, 0.098), 0.055


def room(laid, local, faces, corners, flat):
    """The faces round the mouth on `ROOM`: (corners, flat). `local`: the points of the finer net."""
    field, fine = laid.field, laid.fine
    tall = {low: 2 * field.told["lower" if low else "upper"][0] for low in (False, True)}
    side, low, high = 1.20 * field.half, tall[True] + 0.045, tall[False] + 0.055
    x, near = local[:, 0], local[:, 2] - field.meet(local[:, 0])
    some = fine.whole & (np.abs(x) < side) & (near > -low) & (near < high) & (local[:, 1] < field.meet_y.max() + 0.03)
    chosen = some[faces].all(axis=1)
    upper = ~fine.low[faces[chosen]].all(axis=1)
    keys, number = np.unique(np.column_stack([faces[chosen].ravel(), np.repeat(upper, 3)]), axis=0, return_inverse=True)
    point = keys[:, 0]
    # (Nearly to the corners the two lips are held apart: with a gap that closed sooner their edges, which turn into the crease there, lay over each other.)
    up = near[point] + field.meet(x[point]) - field.level + ROOM_GAP * np.clip(1 - np.abs(x[point] / field.half) ** 12, 0, 1) * keys[:, 1]
    left, bottom, wide, high_ = ROOM
    # (From the lowest to the highest that is there: nothing past the room, for the island of an arm begins right under it.)
    under, whole = up.min(), np.ptp(up)
    spots = np.column_stack([left + (x[point] / side + 1) / 2 * wide, bottom + (up - under) / whole * high_])
    out = corners.copy()
    out[chosen] = len(flat) + number.reshape(-1, 3)
    return out, np.concatenate([flat, spots])


# How the lips are laid on the skin, the upper one first and then the lower: how soft the edge is (eye distances), from where to where along the mouth (1: its corner) the red goes over into the skin,
# how much of it there is; `fades`: how much the upper one goes back to the skin's own tone from the line up to its edge; `corner`: the shade round the end of the line.
# `tall`: how far up and down the red goes against how tall its cushion is, or, told by `form`, for each lip: how tall it is, where along the mouth it ends, how round it runs there, how deep the dip in its middle and, if told, how full it stays to its end (1: a bow, less: an oval); `line`: how much of the dark line between the lips there is and how far along the mouth it goes.
LIPS = {"soft": (0.040, 0.016), "ends": ((0.10, 0.92), (0.70, 0.98)), "much": (0.80, 1.0), "tall": (1.72, 1.72), "fades": 0.60, "corner": 0.15, "line": (1.0, 1.09)}


def red_tall(field, x, low, how):
    """How tall the red of a lip is at places along the mouth."""
    if "form" not in how:
        return how["tall"][low] * field.lip(np.minimum(x, field.half), low)[0]
    high, end, power, dip, *oval = how["form"][low]
    s = x / field.half
    return high * np.clip(1 - np.clip(s / end, 0, 1) ** power, 0, 1) ** (oval[0] if oval else 1.0) * (1 - dip * bump(s / 0.22))


def red(field, at, how=None):
    """The red of the lips at places `at`: how much of it the upper and the lower one have there (0 to 1 each). `how`: what is other than in `LIPS`."""
    how, x, out = {**LIPS, **(how or {})}, np.abs(at[:, 0]), []
    s, near = x / field.half, at[:, 2] - field.meet(at[:, 0])
    ahead = rise(at[:, 1], field.meet_y.max() + 0.06, field.meet_y.max() + 0.03)
    for low in (False, True):
        tall, off = red_tall(field, x, low, how), -near if low else near
        soft, ends = how["soft"][low], how["ends"][low] if "form" not in how else (how["form"][low][1] - 0.05, how["form"][low][1] + 0.01)
        out.append(rise(off, tall + soft, np.maximum(tall - soft, 0)) * (off > 0) * rise(s, ends[1], ends[0]) * ahead)
    return out


def under_the_nose(field, place):
    """How high the underside of the nose is over places (aside, back), n x 2: from the middle of its ball down to where the body ends."""
    high = np.linspace(field.tip[2] + 0.02, field.tip[2] - 0.30, 65)
    told = np.stack([field.nose(np.column_stack([place, np.full(len(place), z)])) for z in high], axis=1)
    last = np.array([np.flatnonzero(row < 0)[-1] if (row < 0).any() else -1 for row in told])
    return np.where(last >= 0, high[last], field.wing[2] - field.wing_size[2])


def on_the_nose(field, at):
    """How much the places `at` (n x 3) are nose and not cheek or lip (0 to 1), lost over the groove round it."""
    # (Only near it: told for a place far behind, at the ear, its body has no end, and no beard grew there.)
    return rise(field.nose(at), 0.050, 0.004) * rise(at[:, 1], field.wing[1] + 0.45, field.wing[1] + 0.30)


def over_the_lip(field, at):
    """Which of the places `at` (n x 3) are as high as the underside of the nose or higher (0 to 1), lost over two hundredths under it."""
    out, near = np.ones(len(at)), np.flatnonzero((np.abs(at[:, 0]) < 0.45) & (at[:, 1] < field.wing[1] + 0.45))
    under = under_the_nose(field, np.column_stack([np.abs(at[near, 0]), at[near, 1]]))
    out[near] = rise(at[near, 2], under - 0.024, under - 0.004)
    return out


def nostrils_painted(field, at):
    """What the holes of the nose take from the colour of the places `at` (n x 3), as factors: a hole is dark, however the light falls into it (none where the nostrils are dents, without a rim of their own)."""
    out = np.ones((len(at), 3))
    if not field.told["nostril_rim"]:
        return out
    aside, behind, wide, long, turned, _ = field.told["nostril_rim"]
    x, y, turned = np.abs(at[:, 0]) - aside, at[:, 1] - (field.tip[1] - field.told["tip_size"][1] + behind), np.radians(turned)
    far = np.hypot((x * np.cos(turned) - y * np.sin(turned)) / wide, (x * np.sin(turned) + y * np.cos(turned)) / long)
    some = np.flatnonzero((far < 1.35) & (at[:, 2] < field.tip[2] + 0.02) & (at[:, 2] > field.tip[2] - 0.30))
    if len(some):
        # (Only from the underside of the nose up: over the lip there is nothing of it.)
        under = under_the_nose(field, np.column_stack([np.abs(at[some, 0]), at[some, 1]]))
        much = rise(far[some], 1.35, 0.75) * rise(at[some, 2] - under, -0.010, 0.006)
        out[some] = 1 - much[:, None] * (0.62, 0.74, 0.78)
    return out


def lips_painted(field, at, colour, lip, lip_up=None, how=None, low=None):
    """Lays the lips on the `colour` (n x 3) of places `at`: the upper one in `lip_up` (without it a shade darker and redder than `lip`), the lower one in `lip`, and between them a thin dark line that
    runs a little past the red. `how`: what is other than in `LIPS`. They go over whatever is there: a beard ends where the red begins, with no bare skin between.
    `low`: which places are of the lower lip. What of it lies inside, behind where the lips meet, is as red as its front: told by its height alone it was the brown of the line and of the upper lip, a dark rim round every
    open mouth. (While they are closed nobody sees it.)"""
    how, x = {**LIPS, **(how or {})}, np.abs(at[:, 0])
    s, near = x / field.half, at[:, 2] - field.meet(at[:, 0])
    # (Not far behind: at the height of the mouth lies the back of the neck too.)
    behind = at[:, 1] - field.lip(np.minimum(x, field.half), True)[2]
    within = np.zeros(len(at)) if low is None else low * rise(behind, 0.002, 0.012) * (behind < 0.30)
    if low is not None:
        near = np.where(within > 0, np.minimum(near, -1e-6), near)
        at = np.column_stack([at[:, 0], np.where(within > 0, np.minimum(at[:, 1], field.meet_y.max()), at[:, 1]), near + field.meet(at[:, 0])])
    ahead = rise(at[:, 1], field.meet_y.max() + 0.06, field.meet_y.max() + 0.03)
    lip, out = np.array(lip, float), colour.copy()
    up = lip * (0.86, 0.66, 0.64) if lip_up is None else np.array(lip_up, float)
    for low, share, tone in zip((False, True), red(field, at, how), (up, lip)):
        share = share * how["much"][low]
        if not low:
            tall = red_tall(field, x, low, how)
            share = share * (1 - how["fades"] * rise(near, 0.12 * tall, tall))
        out += share[:, None] * (tone - out)
    # The line, and a soft shade round its end.
    thin = field.told["line"] * (0.35 + 0.65 * rise(s, 1.10, 0.75))
    much, long = how["line"]
    much = much * field.told["line_deep"] * rise(np.abs(near), 2.4 * thin, 0.4 * thin) * np.where(near > 0, rise(s, long, long - 0.09), rise(s, long - 0.11, long - 0.21)) * ahead * (1 - within)
    # (Red between the lips, a little brown only past them: brown all along it drew the mouth of a sulky face.)
    past = 0.4 * rise(s, 0.60, 0.95)[:, None]
    out += much[:, None] * ((1 - past) * lip * (0.80, 0.56, 0.48) + past * up * (0.56, 0.44, 0.42) - out)
    soft = how["corner"] * bump(np.hypot((x - 1.03 * field.half) / 0.075, near / 0.055)) * ahead
    return out * (1 - soft[:, None] * (0.30, 0.46, 0.50))


# ---- the finer net

def calmed(local, faces, long):
    """The points of a skin where it is at rest: every bend shorter than some six times `long` (one number a point, eye distances; 0 holds the point) is gone from it, and the large form stays. It is the sheet that bends
    least and yet stays nearest to what it was, by the angles and sizes of its triangles, so that a finer or a coarser net comes out alike."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    near = faces[(long[faces] > 0).any(axis=1)]
    near = faces[np.isin(faces, near).any(axis=1)]
    some, number = np.unique(near, return_inverse=True)
    number, place, many = number.reshape(-1, 3), local[some], len(some)
    pull, room = sparse.csr_matrix((many, many)), np.zeros(many)
    size = np.linalg.norm(np.cross(place[number[:, 1]] - place[number[:, 0]], place[number[:, 2]] - place[number[:, 0]]), axis=1)
    for corner in range(3):
        a, b, c = number[:, corner], number[:, (corner + 1) % 3], number[:, (corner + 2) % 3]
        share = np.clip(((place[b] - place[a]) * (place[c] - place[a])).sum(axis=1) / np.maximum(size, 1e-9), 0.05, 6.0) / 2
        pull = pull + sparse.csr_matrix((np.concatenate([share, share]), (np.concatenate([b, c]), np.concatenate([c, b]))), shape=(many, many))
        room += np.bincount(a, size / 6, many)
    pull = pull - sparse.diags(np.asarray(pull.sum(axis=1)).ravel())
    room = np.maximum(room, 1e-7)
    stiff = pull.T @ sparse.diags(long[some] ** 4 / room) @ pull
    out = local.copy()
    whole, free = (stiff + sparse.diags(room)).tocsr(), long[some] > 0
    # (What is held stands fast and is no part of what is looked for: the bend of its neighbours drew it along, up to 0.0025 on a rough skin, and they were laid to where it no longer was.)
    out[some[free]] = splu(whole[free][:, free].tocsc()).solve((room[:, None] * place)[free] - whole[free][:, ~free] @ place[~free])
    return out


def rounded(local, faces, long, much=1.0):
    """The points of a skin where its round is even: wherever it bends more or less than the skin beside it, over a stretch shorter than some six times `long` (one number a point, eye distances; 0 holds the point), it gives way
    out or in; how much it bends as a whole stays. (`calmed` takes the bend itself away: over a whole cheek that made a plate with an edge round it.) Nothing goes aside, and a ball comes out as it went in.
    `much`: which share of its way each point goes; it ends well before `long` does, or the last points beside what is held stood out as a row of dots."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    near = faces[(long[faces] > 0).any(axis=1)]
    for _ in range(2):
        near = faces[np.isin(faces, near).any(axis=1)]
    some, number = np.unique(near, return_inverse=True)
    number, place, many = number.reshape(-1, 3), local[some], len(some)
    pull, room = sparse.csr_matrix((many, many)), np.zeros(many)
    looks = np.cross(place[number[:, 1]] - place[number[:, 0]], place[number[:, 2]] - place[number[:, 0]])
    size = np.linalg.norm(looks, axis=1)
    out = np.zeros((many, 3))
    for corner in range(3):
        a, b, c = number[:, corner], number[:, (corner + 1) % 3], number[:, (corner + 2) % 3]
        share = np.clip(((place[b] - place[a]) * (place[c] - place[a])).sum(axis=1) / np.maximum(size, 1e-9), 0.05, 6.0) / 2
        pull = pull + sparse.csr_matrix((np.concatenate([share, share]), (np.concatenate([b, c]), np.concatenate([c, b]))), shape=(many, many))
        room += np.bincount(a, size / 6, many)
        out += np.stack([np.bincount(a, looks[:, axis], many) for axis in range(3)], axis=1)
    out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
    room = np.maximum(room, 1e-7)
    # How much each edge counts: the bend at its two ends is to be the same, the more the longer the stretch.
    pull = pull.tocoo()
    far = np.minimum(long[some][pull.row], long[some][pull.col]) ** 6
    alike = sparse.csr_matrix((pull.data * far, (pull.row, pull.col)), shape=(many, many))
    alike = sparse.diags(np.asarray(alike.sum(axis=1)).ravel()) - alike
    pull = pull.tocsr()
    bend = sparse.diags(1 / room) @ (pull - sparse.diags(np.asarray(pull.sum(axis=1)).ravel()))
    # (The rim of what is looked at has no whole ring of faces: its bend is not known and counts for nothing, `long` is 0 there.)
    was, free = ((bend @ place) * out).sum(axis=1), long[some] > 0
    way = (bend.T @ alike @ bend + sparse.diags(room)).tocsr()
    step = np.zeros(many)
    step[free] = splu(way[free][:, free].tocsc()).solve(-(bend.T @ (alike @ was))[free])
    new = local.copy()
    new[some] = place + (step * np.broadcast_to(much, len(local))[some])[:, None] * out
    return new


def finer(laid, middle, unit, points, faces, corners, flat, others, rounds=(0.02, 0.35)):
    """The triangles of the middle of the face cut in four, once for each of `rounds` (where `region` is more than that), the new points on the surface itself: MakeHuman's net has eight points along the lower lip, and a round
    body wants more. `points` in metres (the first of them those of the base mesh), `faces` and `corners` the triangles as numbers of points and of places on the map `flat`, `others` rows that
    go with the points (steps of shape keys, weights): each new one has the middle of its two. Gives the same five."""
    low = np.concatenate([laid.low, np.zeros(len(points) - SKIN, bool)])
    whole = np.concatenate([~inside(), np.zeros(len(points) - SKIN, bool)])
    line = np.zeros(len(points), bool)
    line[laid.line] = True
    others, lids = list(others), np.arange(SKIN, len(points))
    for number_, least in enumerate(rounds):
        local = (points - middle) / unit
        share = laid.field.region(local) * whole
        cut = ((share > least) & whole)[faces].all(axis=1)
        if number_ == 0:
            # Chin, cheeks and jaw once: their outline was a row of straight pieces.
            cut |= (round_about(local) & whole)[faces].all(axis=1)
        # The brow in both rounds. What `brows` laid is taken off for it and laid anew on the finer net, so its form does not depend on where the coarse points happened to be.
        # (The new lids too: they were laid on the skin as it was with it.)
        step = brows(local, laid.field.told) * (local[:, 2] > -0.30)[:, None]
        cut |= (brow_about(local) & whole)[faces].all(axis=1)
        sides = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]], axis=2)
        edges, number = np.unique(sides[cut].reshape(-1, 2), axis=0, return_inverse=True)
        first = len(points)
        a, b = edges.T
        # The corner of the mouth stays as it was laid: what is told of it is finer than any net.
        share = share * corner_free(laid.field, local)
        # Towards the rim the coarse points were evened into the cheek: a new point lies as far off the surface as its two ends do, in the middle, and so no ripple shows.
        off = np.clip(np.where(share > 0, laid.field(local, low), 0), -0.08, 0.08)
        share = rise(share, 0.0, 0.30)
        share_, low_ = (share[a] + share[b]) / 2, np.where(line[a] == line[b], low[a] & low[b], np.where(line[a], low[b], low[a]))
        on_line = line[a] & line[b] & (low[a] == low[b])
        place = (local[a] + local[b]) / 2
        # Outside of the region a new point does not lie on the straight edge but on the round of the skin: as far out as the two ends look away from it.
        ground = local - step
        looks, flat_ = normals(ground, faces), (ground[a] + ground[b]) / 2
        bent = sum(flat_ - ((flat_ - ground[end]) * looks[end]).sum(axis=1)[:, None] * looks[end] for end in (a, b)) / 2
        # (Half of that way is the round of a ball through both; chin and cheeks have a little more.)
        bent = flat_ + np.where(brow_about(flat_), 0.5, 0.7)[:, None] * (bent - flat_)
        bent = bent + np.where((bent[:, 2] > -0.30)[:, None], brows(bent, laid.field.told), (step[a] + step[b]) / 2)
        place = place + ((1 - share_) * ~(line[a] | line[b]))[:, None] * (bent - place)
        # On the line where the lips meet a new point lies on that line, all others go to the surface.
        x = place[on_line, 0]
        for under in (False, True):
            mine = np.flatnonzero(on_line)[low_[on_line] == under]
            if len(mine):
                x = place[mine, 0]
                over = under * OVER * rise(np.abs(x) / laid.field.half, 1.0, 0.85)
                place[mine] = np.stack([x, laid.field.lip(x, under)[2] + over, laid.field.meet(x) + over], axis=1)
        go = ~on_line & (share_ > 0)
        place[go] = laid.field.laid(place[go], low_[go], share_[go], 3, off=((off[a] + off[b]) / 2)[go])
        # Only where the skin is round: an edge that is as good as straight needs no point in its middle, and every point costs all 73 shape keys. (Along the line of the lips each one counts.)
        needed = (np.linalg.norm(place - (local[a] + local[b]) / 2, axis=1) > ROUNDER[number_]) | on_line
        edges, place, low_, on_line = edges[needed], place[needed], low_[needed], on_line[needed]
        a, b = edges.T
        points = np.concatenate([points, middle + unit * place])
        others = [np.concatenate([one, (one[a] + one[b]) / 2]) for one in others]
        low, line, whole = np.concatenate([low, low_]), np.concatenate([line, on_line]), np.concatenate([whole, np.ones(len(a), bool)])
        # The map: each edge of each triangle has its middle there, once for both sides of it that agree.
        known = {(int(p), int(q)): first + place_ for place_, (p, q) in enumerate(edges)}
        spots, more = {}, []

        def spot(one, two):
            key = (min(one, two), max(one, two))
            if key not in spots:
                spots[key] = len(flat) + len(more)
                more.append((flat[one] + flat[two]) / 2)
            return spots[key]

        new_faces, new_corners = [], []
        for face, corner, keys in zip(faces.tolist(), corners.tolist(), sides.tolist()):
            mids = [known.get((p, q)) for p, q in keys]
            if not any(mid is not None for mid in mids):
                new_faces.append(face)
                new_corners.append(corner)
                continue
            flats = [None if mid is None else spot(corner[i], corner[(i + 1) % 3]) for i, mid in enumerate(mids)]
            many = sum(mid is not None for mid in mids)
            turn = 0 if many == 3 else next(i for i in range(3) if (mids[i] is not None and mids[(i + 2) % 3] is None))
            f, c = [face[(i + turn) % 3] for i in range(3)], [corner[(i + turn) % 3] for i in range(3)]
            m, n = [mids[(i + turn) % 3] for i in range(3)], [flats[(i + turn) % 3] for i in range(3)]
            for own, mid, out in ((f, m, new_faces), (c, n, new_corners)):
                if many == 3:
                    out += [[own[0], mid[0], mid[2]], [mid[0], own[1], mid[1]], [mid[2], mid[1], own[2]], [mid[0], mid[1], mid[2]]]
                elif many == 2:
                    out += [[own[0], mid[0], own[2]], [mid[0], mid[1], own[2]], [mid[0], own[1], mid[1]]]
                else:
                    out += [[own[0], mid[0], own[2]], [mid[0], own[1], own[2]]]
        faces, corners = np.array(new_faces), np.array(new_corners)
        flat = np.concatenate([flat, np.array(more)])
    local = (points - middle) / unit
    x, z = np.abs(local[:, 0]), local[:, 2]
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)

    def evened(much, pairs, rounds, kept=False):
        """The points drawn to the middle of those beside them, `much` of the way (`kept`: and as much away from it again after each round, so that only what is uneven goes and nothing shrinks). Where
        a point slid over the side of its neighbour a face lay the wrong way round, a dark dot in the light: such a point goes out or in, but not aside."""
        some, pairs = np.flatnonzero(much > 0), pairs[(much[pairs] > 0).any(axis=1)]
        many = np.maximum(np.bincount(pairs.ravel(), minlength=len(points)), 1)[some, None]
        before, looks = local.copy(), normals(local, faces)
        for way in np.tile((1.0, -1.03), rounds) if kept else np.ones(rounds):
            total = np.stack([np.bincount(pairs[:, 0], local[pairs[:, 1], axis], len(points)) + np.bincount(pairs[:, 1], local[pairs[:, 0], axis], len(points)) for axis in range(3)], axis=1)
            local[some] += way * much[some, None] * (total[some] / many - local[some])
        mine = faces[(much[faces] > 0).any(axis=1)]
        turned = lambda place: (np.cross(place[mine[:, 1]] - place[mine[:, 0]], place[mine[:, 2]] - place[mine[:, 0]]) * looks[mine].sum(axis=1)).sum(axis=1) <= 0
        old = turned(before)
        for _ in range(4 if kept else 0):
            over = np.intersect1d(mine[turned(local) & ~old], some)
            if not len(over):
                break
            local[over] = before[over] + ((local[over] - before[over]) * looks[over]).sum(axis=1)[:, None] * looks[over]
        return some

    # The corners of the mouth evened out, the line where the lips meet held fast.
    moved = [evened(0.6 * bump(np.hypot((x - laid.field.half - 0.015) / 0.115, (z - laid.field.meet(np.full(len(x), laid.field.half))) / 0.085)) * whole * ~line, edges[whole[edges].all(axis=1)], 24)]
    # And the place between the root of the nose and the inner end of the new lid, where a few long triangles of the old net are left: the lids are held fast, the skin goes plainly over to them.
    moved.append(evened(0.7 * bump(np.hypot((x - 0.17) / 0.15, (z - 0.18) / 0.21)) ** 0.5 * rise(local[:, 1], 0.55, 0.30) * whole, edges, 30))
    told, field, skin = laid.field.told, laid.field, edges[whole[edges].all(axis=1)]
    if told["mouth_plain"]:
        # Beside nose and mouth: there the finer net goes over into the coarse one, and its points stood off it as strokes in the skin.
        s, near = x / field.half, z - field.meet(np.minimum(x, field.half))
        off_lips = np.maximum(rise(np.where(near > 0, near - 2 * field.lip(np.minimum(x, field.half), False)[0], -near - 2 * field.lip(np.minimum(x, field.half), True)[0]), 0.0, 0.05), rise(s, 1.02, 1.15))
        off_nose = np.maximum(rise(x, field.wing[0] + field.wing_size[0] + 0.015, field.wing[0] + field.wing_size[0] + 0.08), rise(z, field.tip[2] - 0.13, field.tip[2] - 0.19))
        much = bump(np.hypot((x - 0.50) / 0.60, (z - 0.5 * (field.tip[2] + field.level)) / 0.50)) ** 0.35 * off_lips * off_nose * corner_free(field, local) * rise(z, -0.18, -0.27) * whole * ~line
        moved.append(evened(0.55 * much, skin, told["mouth_plain"], True))
        # And beside a narrow lower lip, where the rings of the cushion go on to the corner with nothing under them.
        much = low * rise(s, told["lower_wide"] - 0.10, told["lower_wide"] + 0.12) * rise(s, 1.10, 0.97) * rise(-near, 0.010, 0.040) * rise(-near, 0.40, 0.28) * whole * ~line
        moved.append(evened(0.55 * much, skin, told["mouth_plain"]))
        # And where its underside ends: a row of points there lay deeper than the next, a small dent on each side of the chin.
        under = -near - 0.9 * field.lip(np.minimum(x, field.half), True)[0]
        moved.append(evened(0.55 * low * rise(s, 0.36, 0.56) * rise(s, 1.10, 0.97) * rise(under, 0.0, 0.03) * rise(under, 0.22, 0.12) * whole * ~line, skin, told["mouth_plain"]))
    if told["brow_plain"]:
        moved.append(evened(0.55 * rise(z, 0.14, 0.28) * rise(z, 0.85, 0.65) * rise(local[:, 1], 0.85, 0.50) * whole, skin, told["brow_plain"], True))
    if told["jaw_plain"]:
        way = (local[:, 1] - laid.chin[1]) / (laid.lobe[1] - laid.chin[1])
        band = bump((z - laid.chin[2] - way * (laid.lobe[2] - 0.30 - laid.chin[2])) / 0.26) ** 0.5 * rise(way, 0.02, 0.18) * rise(way, 1.05, 0.85) * rise(x, 1.08, 0.98)
        moved.append(evened(0.55 * band * whole, skin, told["jaw_plain"], True))
    # Single places where parts of a head meet (`plain_spots`: how far aside, behind the eyes and up each lies, how far it reaches, rounds): only what is uneven goes, nothing shrinks. The lids are held fast.
    for middle_, reach, turns in told["plain_spots"]:
        far = np.sqrt((((np.column_stack([x, local[:, 1:]]) - middle_) / reach) ** 2).sum(axis=1))
        moved.append(evened(0.55 * bump(far) ** 0.5 * corner_free(field, local) * whole * ~line, edges, turns, True))
    # And places that are to be round (`round_spots`, told alike): there an edge goes too, as the one where the forehead turned over the root of the nose.
    for middle_, reach, turns in told["round_spots"]:
        far = np.sqrt((((np.column_stack([x, local[:, 1:]]) - middle_) / reach) ** 2).sum(axis=1))
        moved.append(evened(0.55 * bump(far) ** 0.5 * corner_free(field, local) * whole * ~line, edges, turns))
    if told["calm"]:
        # Last of all the skin comes to rest as a sheet of spring steel does. What the lips, the holes of the nose and the lids were laid with is held, and they hold what is round them.
        long = np.zeros(len(local))
        for middle_, reach, much in (*told["calm"], *((np.add(spot, (0, 0, laid.chin[2])), reach, much) for spot, reach, much in told["calm_beside"])):
            far = np.sqrt((((np.column_stack([x, local[:, 1:]]) - middle_) / reach) ** 2).sum(axis=1))
            long = np.maximum(long, much * rise(far, 1.0, 0.6))
        near = z - field.meet(np.minimum(x, field.half))
        s = np.minimum(x, field.half)
        off_lips = np.maximum(rise(np.where(near > 0, near - 2 * field.lip(s, False)[0], -near - 2 * field.lip(s, True)[0]), -0.01, 0.07), rise(x, field.half + 0.02, field.half + 0.10))
        nose = rise(field.nose(local), 0.07, 0.01)
        long = long * (1 - nose) + told["calm_nose"] * nose
        long = np.where(z > field.tip[2] - 0.02, long, long * rise(field.nose(local), 0.0, 0.10))
        # The edge of the jaw, told from the chin on: from the skin over it to the throat it turns in one round, never over an edge (`calm_jaw`: how much, how far over and under the line from the foot of the chin to the lobe).
        much, over, under = told["calm_jaw"]
        if much:
            way = np.clip((local[:, 1] - laid.chin[1]) / (laid.lobe[1] - laid.chin[1]), -0.2, 1)
            off = z - laid.chin[2] - np.clip(way, 0, 1) ** 1.4 * (laid.lobe[2] - 0.30 - laid.chin[2])
            long = np.maximum(long, much * rise(off, over, 0.4 * over) * rise(off, -under, -0.4 * under) * rise(way, 1.0, 0.75) * rise(x, 0.05, 0.25))
        long = np.maximum(long * off_lips, told["calm_lips"] * rise(np.abs(near), *told["calm_from"])) * whole * ~line
        if len(lids):
            # (Less and less towards the new lids, or a fold stood where they begin. Beyond their own fold they are free too, by `calm_lids`: held up to their end, that end was an edge under the brow.)
            import toon_eyes
            from scipy.spatial import cKDTree
            rings = toon_eyes.HIDDEN_RINGS + len(toon_eyes.NEAR_FOLD), len(toon_eyes.TO_SKIN)
            ring, column = (np.arange(len(lids)) // sum(toon_eyes.COLUMNS)) % sum(rings), np.arange(len(lids)) % sum(toon_eyes.COLUMNS)
            # (At the outer corner a lid is hardly longer than its fold is high: there it is free from right behind its edge, or its folds met in a pucker of small light ridges.)
            outer = np.exp(-((column - toon_eyes.COLUMNS[0]) / 2.5) ** 2)
            first = rings[0] - 1 - outer * (rings[0] - toon_eyes.HIDDEN_RINGS - 2)
            free = told["calm_lids"] * np.clip((ring - first) / (sum(rings) - 1 - first), 0, 1)
            reach = np.zeros(len(local))
            for middle_, reach_, much in told["calm"]:
                far = np.sqrt((((np.column_stack([x, local[:, 1:]]) - middle_) / reach_) ** 2).sum(axis=1))
                reach = np.maximum(reach, much * rise(far, 1.0, 0.6))
            long = long * rise(cKDTree(local[lids[free < 0.3]]).query(local, distance_upper_bound=0.3)[0], 0.02, 0.18)
            long[lids] = reach[lids] * free
        moved.append(np.flatnonzero(long > 0.004))
        local[moved[-1]] = calmed(local, faces, long)[moved[-1]]
    if told["round"]:
        # Cheek and temple are one round each (`round`, told as `calm` is): laid stroke by stroke they had a ledge under the eye, a hollow under that and a swelling over the jaw. Lips, nose, corners and lids are held.
        long, goes, near, s = np.zeros(len(local)), np.zeros(len(local)), z - field.meet(np.minimum(x, field.half)), np.minimum(x, field.half)
        for middle_, reach, much in told["round"]:
            far = np.sqrt((((np.column_stack([x, local[:, 1:]]) - middle_) / reach) ** 2).sum(axis=1))
            long, goes = np.maximum(long, much * rise(far, 1.25, 1.05)), np.maximum(goes, rise(far, 1.0, 0.6))
        # (How far each point is from what is held: from the red of the lips, or from the corner of the mouth on; from the body of the nose; from the bone of the brow; from the lids.)
        lips = np.maximum(np.where(near > 0, near - 2 * field.lip(s, False)[0], -near - 2 * field.lip(s, True)[0]), x - field.half - 0.03)
        bone = np.abs(z - curve(x, told["brow"])) + 0.6 * rise(local[:, 1], 0.40, 0.75) + 0.6 * rise(x, 1.05, 1.25)
        held = [(lips, 0.0, 0.10, 0.10, 0.32), (field.nose(local), 0.0, 0.08, 0.08, 0.24), (bone, 0.5 * told["brow_ahead"][1], 0.8 * told["brow_ahead"][1], 0.9 * told["brow_ahead"][1], 1.7 * told["brow_ahead"][1])]
        if len(lids):
            from scipy.spatial import cKDTree
            long[lids] = goes[lids] = 0
            held.append((cKDTree(local[lids]).query(local, distance_upper_bound=0.5)[0], 0.0, 0.06, 0.04, 0.24))
        for far, one, two, three, four in held:
            long, goes = long * rise(far, one, two), goes * rise(far, three, four)
        long[(long < 0.01) | ~whole | line] = 0
        goes[long == 0] = 0
        moved.append(np.flatnonzero(goes > 0))
        local[moved[-1]] = rounded(local, faces, long, goes)[moved[-1]]
    some = np.unique(np.concatenate(moved))
    points = points.copy()
    points[some] = middle + unit * local[some]
    laid.fine = SimpleNamespace(low=low, whole=whole)
    return points, faces, corners, flat, others
