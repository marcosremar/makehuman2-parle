"""
    License information: data/licenses/makehuman_license.txt

    The smile step of the pilot (`toon_pilot`): the mouth. Its shape keys written anew on the face as the steps before it left it, and what
    the open mouth shows: the teeth, the tongue and the lining.
    The kit's smile rolled the corners of the mouth up to beside the nose (the skin there went 19 mm on the woman, 14 on the man), parted the
    lips and folded the skin into a cut from the nose to the mouth. The smile this pilot looks up to is a wide and closed one: the corners go
    out, up and back round the teeth, the lips stay one curve, the cheeks come up as one soft form, and beside the corners lies a shadow,
    not a cut. The squint of a cheek, which dragged the mouth with it, is the cheek and the lower lid now, and adds up with the smile.
    The kit's shapes of speech had a share of that old smile in them, and the rounded ones hung the lower lip like a square flap. Here a shape
    is what the two edges of the lips do (ROUND, PULLED), as numbers, and the face follows as a soft sheet would (`sheet`); off the lips the
    skin slides over the cheek as it stands (`slid`), and does not carry its hollows along as shade.
    The teeth are one light band, the upper row, behind the lips and under them by as much on every face; the lower row stays down behind the
    lower lip. Teeth, gum and tongue get clean colours of their own. The lining, which the kit cut from the lips and left open over the throat,
    is sewn to them and closed, or one sees out of the head through an open mouth.

    A key is a rule of space, not a list of points: how far a place goes depends on where it is, smoothly, so the halves of a point the map
    splits go together, the lining behind a lip goes with it and nothing crosses. The places are counted in eye distances from the mouth,
    which is found on the face itself (`Mouth`): where the open jaw takes apart points that lie together at rest. The keys that are mostly the
    jaw (JAWED) stay the kit's, but the mouth they open ends in two corners now and not in two upright sides (`almond`). The lengths below
    were set by eye on the pilot's two faces, with no study behind them.

    The first part has no bpy: `tests/test_toon_smile.py` tries it on a made-up face, `tests/test_toon_smile_scene.py` the step in Blender.
"""
from types import SimpleNamespace

import numpy as np

import parle_mouth
import parle_teeth

# How far one side of a smile takes its corner at full weight: out, back and up.
PULL = {"female": (0.090, 0.055, 0.115), "male": (0.090, 0.055, 0.130)}
# How much of that each place takes by how far it is from the middle of the mouth, its corner being 1: (where, how much). The lip is drawn out evenly and up
# along one bow, a little of it over the middle, so that one side alone does not end in a corner of its own.
OUT_ALONG = ((-0.6, 0.0), (0.0, 0.08), (0.5, 0.52), (1.0, 1.0), (1.3, 0.97))
BACK_ALONG = ((-0.6, 0.0), (0.0, 0.08), (0.5, 0.36), (1.0, 1.0), (1.25, 0.80), (1.9, 0.0))
UP_ALONG = ((-0.6, 0.0), (0.0, 0.06), (0.5, 0.27), (1.0, 1.0), (1.3, 1.28))
# Past the corner the pull dies out over BEYOND; over the mouth, over this many times the room there is up to the eyes, and under it over this share of the way to
# the chin. What goes back round the teeth is the corner alone, not the cheek over it: BACK_OVER of that height.
BEYOND, OVER, UNDER, BACK_OVER = 0.62, 1.10, 0.85, 0.55
# Off the lips (over and under them, and past the corner as a share of the way to it: from, whole) the skin slides over the face as it stands, by this much in a smile and in a
# round mouth; the face is taken as smooth over FELT and without the nose (aside, share of the way up to its tip). Drawn straight, the skin brought its own depth along: the
# hollow of the cheek became a band of shade beside the nose in a smile, and a round mouth had a star of creases at each corner, which the whole slide only turned upwards.
SLIDES, SLIDES_ROUND, OFF_LIP, PAST_CORNER, FELT, NO_NOSE = 1.0, 0.5, (0.04, 0.20), (0.80, 1.10), 0.10, (0.22, 0.60)
# The net on which the slopes of the face are laid down for that: how wide its meshes are and how far it goes from the middle of the mouth.
NET = (0.05, 1.3)
# How a pull dies out from the line of the mouth: (share of the way, how much is left).
DYING = ((0.0, 1.0), (0.35, 0.73), (1.0, 0.0))
# The cheek: its middle (aside, and up), its reach (the same), which way it comes and how far. Up and how far are counted in the room between the mouth and the
# eyes: in eye distances, like the rest, the cheek that suited a long face stood out under the eyes of a short one as a shelf.
CHEEK = {"at": (0.55, 0.42), "reach": (0.50, 0.85), "push": (0.50, -0.80, 0.12), "much": 0.085}
# The soft shadow beside the corner: the skin goes in there: the middle from the corner, the reach, how far.
DENT = {"at": (0.12, 0.06), "reach": (0.17, 0.22), "push": (-0.45, 0.90, 0.0), "much": 0.012}
# The lips of a smile are this much thinner, over this far from the line they meet on, and lie this much nearer to the teeth.
THIN, LIP_TALL, LIP_BACK = 0.16, 0.17, 0.012
# How far the lower lid comes up at its edge; and in towards the globe, of that: with the eye shut it lies behind the upper lid, which it reaches.
LID, LID_IN = 0.016, 0.12
# The cheek does not push the lids, which are nearer to the middle of the globe than this (in radii: from, whole).
OFF_LIDS = (1.06, 1.90)
# The cheek of a squint comes up under the eye, and the lower lid with it; the mouth stays.
SQUINT = {"cheek": {"at": (0.58, 0.70), "reach": (0.45, 0.80), "push": (0.15, -0.60, 0.80), "much": 0.16}, "lid": 0.060}

# The shapes that round the mouth, at full weight: how wide it is left (share of the mouth at rest), how far the middle of the upper lip goes up and of the lower one
# down, how far each of the two comes forward, how much of the open jaw is in it, which the teeth and the tongue follow, over how much of its width the mouth opens (all of
# it, if nothing is said) and how much thinner the lips get, so that they lie as one ring round the hole. A game plays them at half weight or so. The last two it adds to
# the ones above, at a quarter of their weight: they need not close the mouth alone, and narrower than this a point of the lips goes more than 1.5 mm another way than those
# beside it, which the game's own test of its cast refuses.
ROUND = {
    "viseme_O": {"wide": 0.40, "up": 0.055, "down": 0.090, "forward": (0.045, 0.030), "jaw": 0.28, "thin": 0.55},
    "viseme_U": {"wide": 0.33, "hole": 0.80, "up": 0.046, "down": 0.066, "forward": (0.060, 0.045), "jaw": 0.0, "thin": 0.55},
    "viseme_CH": {"wide": 0.56, "up": 0.045, "down": 0.055, "forward": (0.055, 0.035), "jaw": 0.06, "thin": 0.40},
    "viseme_aa": {"wide": 0.85, "up": 0.024, "down": 0.048, "forward": (0.030, 0.020), "jaw": 0.77},
    "viseme_RR": {"wide": 0.88, "up": 0.035, "down": 0.070, "forward": (0.035, 0.025), "jaw": 0.60},
    "mouthPucker": {"wide": 0.71, "up": 0.0, "down": 0.0, "forward": (0.060, 0.050), "jaw": 0.0},
    "mouthFunnel": {"wide": 0.71, "up": 0.045, "down": 0.045, "forward": (0.050, 0.035), "jaw": 0.0}}
# Of `forward` the corner takes this much, for the arch it slides on brings it forward too; and the lips go from the middle to the corner this much as a circle
# does, the rest evenly: on a whole circle the skin beside the corner would be pressed to nothing.
FORWARD_AT_CORNER, CIRCLE = 0.35, 0.75
# The hole is as tall as (1 - x * x) to this power, x being 1 at its ends: a half is the ellipse, whose ends press the skin beside them to nothing.
OVAL = 0.6
# A mouth pressed together from its sides has lips as tall as before on a narrow hole: they read as a square flap. Beside their middle (from, whole, whole, to: shares of the
# way to the corner) they get this much thinner, over this far from the line, the narrower the mouth the more; what a shape itself says ("thin") is for the middle.
SIDES, SIDES_AT, SIDES_TALL = 0.75, (0.15, 0.70, 0.95, 1.35), 0.36
# The shapes that pull the mouth: where the corner goes (out, back, up), where the middle of each lip goes (back, up), how much thinner the lips get. Those with a left
# and a right half are written one side at a time. A face that smiles a little at rest only came to look earnest with the kit's way down of a sad corner (0.07).
PULLED = {
    "mouthFrown": {"corner": (0.018, 0.012, -0.130), "upper": (0.0, 0.012), "lower": (0.0, 0.022)},
    "mouthPress": {"corner": (0.035, 0.022, 0.010), "upper": (0.008, 0.0), "lower": (0.008, 0.006), "thin": 0.22},
    "mouthStretch": {"corner": (0.062, 0.035, -0.034), "lower": (0.004, -0.008), "thin": 0.08},
    "mouthRollUpper": {"upper": (0.055, -0.020), "lower": (0.020, 0.0), "thin": 0.10},
    "viseme_PP": {"corner": (0.0, 0.006, 0.0), "upper": (0.018, -0.004), "lower": (0.016, 0.010), "thin": 0.26},
    "viseme_FF": {"corner": (0.006, 0.012, 0.0), "upper": (0.004, 0.050), "lower": (0.055, -0.036)},
    "viseme_SS": {"corner": (0.030, 0.038, 0.012), "upper": (0.012, 0.006), "lower": (0.008, -0.006), "jaw": 0.24},
    "viseme_I": {"corner": (0.034, 0.036, 0.014), "upper": (0.012, 0.004), "lower": (0.008, -0.004), "jaw": 0.38}}
# How far from the middle such a shape parts the lips (share of the way to the corner; and the power of its curve): by the corners a lip is thin and hides no gap, and an F
# that parted them out there too had a slit at each end of the mouth.
PARTS = (0.88, 1.5)
# How the lip takes the pull of its corner, from the other side of the middle to the corner: out evenly, back and up mostly beside it.
OUT_LIP, BACK_LIP, UP_LIP = ((-0.6, 0.0), (0.0, 0.08), (0.5, 0.52), (1.0, 1.0)), ((-0.6, 0.0), (0.0, 0.08), (0.5, 0.36), (1.0, 1.0)), ((-0.6, 0.0), (0.0, 0.05), (0.5, 0.30), (1.0, 1.0))
# The red of the lips, over and under the line they meet on, for what makes it thinner in a shape that pulls and in a round one.
RED, RED_ROUND = (0.14, 0.20), (0.14, 0.36)
# Where the edges of the lips are written down (aside), and at which heights from them the sheet is worked out: what an edge does reaches a place softened by
# SOFTER of how far off that is.
ACROSS, HEIGHTS, SOFTER = np.linspace(-1.8, 1.8, 241), np.array([0, 0.02, 0.05, 0.09, 0.14, 0.22, 0.34, 0.50, 0.80]), 0.55
# Over the middle of the mouth the skin stops moving at this share of the way to the tip of the nose, for the wings of the nose stay; beside it (from, to: aside)
# it goes on up the cheek.
UNDER_NOSE, BESIDE_NOSE = 0.80, (0.10, 0.90)
# The ear and the neck stay: nothing moves from here back (from, whole).
BACK_STAYS = (0.35, 0.95)

# The kit's jaw parts the lips beside the corners by a third of what it does in the middle, so an open mouth ended in two upright sides, as a letter box does. It closes
# towards the ends of the hole as (1 - x * x) to this power, x being 1 there; past the corners that dies out over AFTER. What has the jaw in it gets the same, by as much as
# it has: these are the kit's own shapes that do, and mouthClose, which takes the jaw's opening back.
ALMOND, AFTER, FROM_IT = 0.8, 0.35, 0.65
JAWED = ("jawOpen", "mouthClose", "viseme_TH", "viseme_DD", "viseme_kk", "viseme_nn", "viseme_E")

# The lining goes with the skin up to the first of these from it and stays from the second on.
LINING = (0.10, 0.50)
# Two points of the skin nearer than MEET that the jaw takes apart by more than PARTED of its whole drop are the two lips.
MEET, PARTED = 0.045, 0.3
# A face lower than this is what a cut through the mesh left, no skin.
SLIVER = 0.0025
# Where the border of the lining is looked for: over and under the line of the lips, behind the corners, and how far from the border of the lips it may lie. Sewn, the two are
# still a HAIR apart, so that they stay two places for the steps after this one.
SEAM, HAIR = (0.25, 0.35, 0.10), 0.0006
# The mesh of the lining is coarse, and in a round mouth what lies behind a corner goes from all of its way to none within two faces: a point that stands out from
# those beside it folds the corner there. So many times each place of it comes half way to the mean of those beside it.
EVENED = 10
# At the back the lining is open, over the throat. The soft palate hangs before that, but the women's has the middle of its border up in the roof, and there one saw out of the
# back of the head: a point of the border that stands over its two neighbours by more than this comes down between them.
PALATE = 0.05
# Where the line of the lips stands higher in the middle than BESIDE_MIDDLE of the way to the corners, it shows as a light wedge, the lips look parted: from this rise on the
# whole cure (from, whole): the middle of the upper lip comes down and forward and the lower one in under it (back, up).
BESIDE_MIDDLE, RISE, DOWN_OVER, IN_UNDER = 0.30, (0.0, 0.012), (-0.016, -0.016), (0.010, -0.004)
# In a shape that lifts the upper lip by the first of these, the second of what came down of it is up again, or it hangs into the open mouth as a tooth of skin.
UP_AGAIN = (0.030, 0.55)

# How far under the line of the lips the upper row bites and the lower one begins; the man's lips are thin and his mouth opens less upwards.
UPPER_ROW, LOWER_ROW = {"female": -0.060, "male": -0.078}, -0.085
# Each tooth is drawn out up to its neighbours and this much over, over this share of its shape; its edge is brought to one line by EVEN; the necks and the edge of
# the gum go up by NECK, so that what shows under the lip is tooth and no gum.
OVERLAP, FILLED, EVEN, NECK = 1.10, 0.8, 0.85, 0.035
# The arch stays inside the corners of the mouth: it is at most this share of the mouth wide where they are, and narrows over this stretch from the front teeth back.
ARCH, NARROWS = 0.88, (-0.32, -0.02)
# The back teeth of the lower row go down by as much more (how far, from where back, to where): near the hinge the jaw hardly takes them, and at the sides of an open mouth
# they stood up like steps.
MOLARS = (0.060, -0.20, 0.12)
# In the shapes with a small hole the rows go out of it, the upper one up and the lower one down: they had teeth across a hole that wants to be dark.
TEETH_AWAY = {"viseme_O": (0.095, -0.035), "viseme_U": (0.115, 0.0)}
# Colours as they are to come out (sRGB): the teeth, a gum, the tongue, and how light the furthest back of each is left; the fall goes from the first to the second of
# DEEP behind the front teeth. Warm: a white with as much blue as red read as silver in the shade of a lip (`parle_teeth.IVORY`).
TOOTH, GUM, TONGUE = (0.965, 0.935, 0.870), (0.85, 0.53, 0.50), (0.83, 0.45, 0.45)
FAR_TOOTH, FAR_GUM, FAR_TONGUE, DEEP = 0.50, 0.45, 0.45, (0.10, 0.75)
# How much the maps of the teeth and of the tongue light them by themselves: no lamp of a game reaches in there. More, and the mouth looks lit.
GLOW = 0.10


def smooth(low, high, value):
    t = np.clip((np.asarray(value, float) - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def bump(away):
    """1 in the middle, 0 from 1 on, with no edge."""
    return np.clip(1 - np.asarray(away, float) ** 2, 0, None) ** 2


def through(stops, value):
    """A smooth line through `stops` ((where, how much), ...) that never swings past them, flat at both ends and beyond."""
    x, y = np.asarray(stops, float).T
    step, slope = np.diff(x), np.diff(y) / np.diff(x)
    a, b = slope[:-1], slope[1:]
    same = a * b > 0
    a, b = np.where(same, a, 1.0), np.where(same, b, 1.0)
    before, after = step[:-1], step[1:]
    tangent = np.r_[0.0, np.where(same, 3 * (before + after) / ((2 * after + before) / a + (after + 2 * before) / b), 0.0), 0.0]
    value = np.clip(value, x[0], x[-1])
    n = np.clip(np.searchsorted(x, value, side="right") - 1, 0, len(x) - 2)
    t = (value - x[n]) / step[n]
    first, last = (1 + 2 * t) * (1 - t) ** 2, t * t * (3 - 2 * t)
    return first * y[n] + last * y[n + 1] + t * (1 - t) * step[n] * ((1 - t) * tangent[n] - t * tangent[n + 1])


class Mouth:
    """Where the mouth of a face is. `at` counts places in eye distances from the middle between the eyes: aside, back and up."""

    def __init__(self, points, jaw, lining, balls, middle, unit, nose, chin):
        """`points` and what the open jaw does to them (n x 3 each), which of them line the mouth, the globes and the marks of the face."""
        self.middle, self.unit = np.asarray(middle, float), float(unit)
        at, nose, chin = self.at(points), self.at(nose), self.at(chin)
        drop = -np.asarray(jaw, float)[:, 2]
        near = np.flatnonzero((np.abs(at[:, 0]) < 0.6) & (at[:, 2] < nose[2]) & (at[:, 2] > chin[2]) & (at[:, 1] < nose[1] + 0.45) & ~np.asarray(lining, bool))
        spots, fall = at[near], drop[near]
        gap = np.linalg.norm(spots[:, None] - spots[None], axis=2)
        upper, lower = np.nonzero((gap < MEET) & (fall[None] - fall[:, None] > PARTED * drop.max()))
        if len(upper) < 4:
            raise ValueError("no two lips that the jaw takes apart")
        meet = (spots[upper] + spots[lower]) / 2
        # The corners, and the ends of the hole between them, which lie further in: that one is told from outside (`renewed`).
        self.half = self.end = (meet[:, 0].max() - meet[:, 0].min()) / 2
        self.line = np.polyfit(meet[:, 0] ** 2, meet[:, 2], 1)
        self.arch = np.polyfit(meet[:, 0] ** 2, meet[:, 1], 1)
        # How far the jaw takes each lip, from the middle (0) to the corner (1).
        along = np.abs(meet[:, 0]) / self.half
        self.falls, self.most = (np.polyfit(along, fall[upper], 2), np.polyfit(along, fall[lower], 2)), drop.max()
        back = np.asarray(jaw, float)[near, 1]
        self.backs = np.polyfit(along, back[upper], 2), np.polyfit(along, back[lower], 2)
        # From the mouth up to under the globes, up to the tip of the nose, and down to the chin.
        self.room = min(self.at(centre)[2] - radius / self.unit for centre, radius in balls) - self.height(0.0)
        self.nose = nose[2] - self.height(0.0)
        self.low = self.height(0.0) - chin[2]
        # The skin of the face, and what is the same for every shape and worked out once: its slopes (`climb`) and how much each place takes (`share`).
        self.skin, self.net, self.shares = at[~np.asarray(lining, bool)], None, None

    def at(self, points):
        return (np.asarray(points, float) - self.middle) / self.unit

    def height(self, across):
        """How high the lips meet, `across` from the middle; past the corners as high as there."""
        return np.polyval(self.line, np.minimum(np.abs(across), self.half) ** 2)

    def depth(self, across):
        """How far back the lips meet there."""
        return np.polyval(self.arch, np.minimum(np.abs(across), self.half) ** 2)

    def share(self, at, lining):
        """`lining_share`, which every shape asks for again for the same places."""
        if self.shares is None or not (np.array_equal(self.shares[0], at) and np.array_equal(self.shares[1], lining)):
            self.shares = at, lining, lining_share(at, lining)
        return self.shares[2]

    def lower(self, at, jaw):
        """How much each place is of the lower lip (1) and how much of the upper (0), by what the open jaw does to it: at rest they lie one over the other."""
        along = np.minimum(np.abs(at[:, 0]) / self.half, 1)
        upper, under = (np.polyval(fall, along) for fall in self.falls)
        under = np.maximum(under, upper + 0.15 * self.most)
        return smooth(0.3, 0.7, (-np.asarray(jaw, float)[:, 2] - upper) / (under - upper))


def lining_share(at, lining):
    """How much of a move of the skin each place takes: the skin all of it, the lining less and less from the lips to the throat."""
    share = np.ones(len(at))
    skin = at[~lining & (np.abs(at[:, 0]) < 1.1) & (at[:, 2] < 0.2) & (at[:, 2] > -2.2)]
    inside = np.flatnonzero(lining)
    if len(inside) and len(skin):
        for part in np.array_split(inside, len(inside) // 400 + 1):
            far = np.linalg.norm(at[part][:, None] - skin[None], axis=2).min(axis=1)
            share[part] = 1 - smooth(*LINING, far)
    return share


def pushed(aside, up, middle, reach, push, much, side):
    """What a thumb does on clay: `much` along `push` in the `middle`, nothing from `reach` on."""
    push = np.array(push, float) * (side, 1, 1)
    return much * bump(np.hypot((aside - middle[0]) / reach[0], (up - middle[1]) / reach[1]))[:, None] * push / np.linalg.norm(push)


def off_lids(points, balls):
    """0 on the lids and 1 away from them: what pushes the cheek leaves a lid on its globe."""
    share = np.ones(len(points))
    for centre, radius in balls:
        share = np.minimum(share, smooth(*OFF_LIDS, np.linalg.norm(np.asarray(points, float) - centre, axis=1) / radius))
    return share[:, None]


def lid_up(mouth, points, balls, side, much):
    """The lower lid of one side `much` up at its edge, along the globe: round the axis across the eye, so it does not go into it."""
    at = mouth.at(points)
    step = np.zeros_like(at)
    for centre, radius in balls:
        centre, radius = mouth.at(centre), radius / mouth.unit
        if centre[0] * side > 0:
            aside, behind, up = ((at - centre) / radius).T
            far = np.sqrt(aside ** 2 + behind ** 2 + up ** 2)
            share = smooth(-0.05, -0.45, up) * (1 - smooth(1.15, 2.1, far)) * (1 - smooth(0.7, 1.4, np.abs(aside))) * (behind < 0.3)
            step[:, 1] += much * share * up
            step[:, 2] -= much * share * behind
            step -= (LID_IN * much * share / np.maximum(far, 1e-9))[:, None] * np.stack([aside, behind, up], axis=1)
    return step


def slopes(skin, places):
    """How the face climbs at some places (aside, up): how much further back it is per step aside and per step up. A plane is laid on the skin about each, by how near it is."""
    out = []
    for part in np.array_split(places, max(len(places) // 400, 1)):
        low, high = part.min(axis=0) - 4 * FELT, part.max(axis=0) + 4 * FELT
        near = skin[((skin[:, [0, 2]] > low) & (skin[:, [0, 2]] < high)).all(axis=1)]
        apart = near[None][:, :, [0, 2]] - part[:, None]
        base = np.concatenate([np.ones(apart.shape[:2] + (1,)), apart], axis=2)
        felt = base * np.exp(-0.5 * (apart ** 2).sum(axis=2) / FELT ** 2)[:, :, None]
        out.append(np.linalg.solve(np.swapaxes(felt, 1, 2) @ base + 1e-6 * np.eye(3), np.swapaxes(felt, 1, 2) @ near[:, 1:2])[:, 1:, 0])
    return np.concatenate(out)


def climb(mouth, places):
    """The slopes of the face at some places (aside, up), read off a net that is laid over it once, for all the shapes."""
    low = np.array((-NET[1], mouth.height(0.0) - NET[1]))
    if mouth.net is None:
        skin = mouth.skin
        nose = (np.abs(skin[:, 0]) < NO_NOSE[0]) & (skin[:, 2] - mouth.height(skin[:, 0]) > NO_NOSE[1] * mouth.nose)
        along = np.arange(0, 2 * NET[1] + NET[0], NET[0])
        knots = low + np.stack(np.meshgrid(along, along, indexing="ij"), axis=2)
        mouth.net = slopes(skin[~nose & (skin[:, 1] < BACK_STAYS[1])], knots.reshape(-1, 2)).reshape(knots.shape)
    spot = np.clip((places - low) / NET[0], 0, len(mouth.net) - 1.001)
    n, part = spot.astype(int), spot % 1
    x, z = part[:, :1], part[:, 1:]
    return sum(share * mouth.net[n[:, 0] + i, n[:, 1] + k] for i, k, share in ((0, 0, (1 - x) * (1 - z)), (1, 0, x * (1 - z)), (0, 1, (1 - x) * z), (1, 1, x * z)))


def slid(mouth, at, step, much):
    """How far back or forward each place comes that goes aside and up as `step` says and stays on the face as it is, for those with some of `much`."""
    going, back = (np.abs(step[:, [0, 2]]).max(axis=1) > 1e-4) & (much > 0), np.zeros(len(at))
    if going.any():
        here, way = at[going][:, [0, 2]], step[going][:, [0, 2]]
        back[going] = ((climb(mouth, here) + climb(mouth, here + way)) / 2 * way).sum(axis=1)
    return back


def smile(mouth, points, lining, balls, side, sex="female", look=None):
    """One side of the smile at full weight: how far each point goes (n x 3, metres). `side` is 1 for the left (+x), -1 for the right."""
    look = {"pull": PULL[sex], "cheek": CHEEK, "dent": DENT, "thin": THIN, "lip_back": LIP_BACK, "lid": LID, "back_over": BACK_OVER, **(look or {})}
    at = mouth.at(points)
    aside, up = side * at[:, 0], at[:, 2] - mouth.height(at[:, 0])
    along, end = aside / mouth.half, (1 + BEYOND / mouth.half, 0.0)
    over, under = OVER * mouth.room, UNDER * mouth.low
    below = through(DYING, -up / under)
    tall, back_tall = np.where(up > 0, through(DYING, up / over), below), np.where(up > 0, through(DYING, up / (look["back_over"] * over)), below)
    front = 1 - smooth(*BACK_STAYS, at[:, 1])
    out, back, high = look["pull"]
    step = np.stack([side * out * through(OUT_ALONG + (end,), along) * tall, back * through(BACK_ALONG, along) * back_tall, high * through(UP_ALONG + (end,), along) * tall], axis=1)
    slides = SLIDES * smooth(*OFF_LIP, up)
    step[:, 1] += slides * (slid(mouth, at, step, slides) - step[:, 1])
    lip = bump(up / LIP_TALL) * (1 - smooth(0.9, 1.4, along)) * smooth(-0.5, 0.5, along)
    step[:, 2] -= look["thin"] * up * lip
    step[:, 1] += look["lip_back"] * lip
    cheek, dent = {**CHEEK, **look["cheek"]}, {**DENT, **look["dent"]}
    step += pushed(aside, up / mouth.room, cheek["at"], cheek["reach"], cheek["push"], cheek["much"] * mouth.room, side)
    step *= off_lids(points, balls)
    step += pushed(aside - mouth.half, up, dent["at"], dent["reach"], dent["push"], dent["much"], side)
    step *= (front * mouth.share(at, lining))[:, None]
    return (step + lid_up(mouth, points, balls, side, look["lid"])) * mouth.unit


def squint(mouth, points, lining, balls, side, look=None):
    """One side of the squint of a cheek: the cheek up under the eye as one soft form, and the lower lid."""
    look = {**SQUINT, **(look or {})}
    at, cheek = mouth.at(points), {**SQUINT["cheek"], **look["cheek"]}
    step = pushed(side * at[:, 0], (at[:, 2] - mouth.height(at[:, 0])) / mouth.room, cheek["at"], cheek["reach"], cheek["push"], cheek["much"] * mouth.room, side)
    step *= off_lids(points, balls) * ((1 - smooth(*BACK_STAYS, at[:, 1])) * mouth.share(at, lining))[:, None]
    return (step + lid_up(mouth, points, balls, side, look["lid"])) * mouth.unit


# ---- the shapes that are what the edges of the lips do

def rounded_edges(mouth, wide, up, down, forward, hole=1.0):
    """What the edge of the upper lip and that of the lower one do in a rounded shape, along ACROSS (each n x 4, eye distances; the last is how much of the way back is the
    arch's): the mouth gets `wide` as wide, sliding on the arch of the teeth and forward from it, and opens as a round hole over `hole` of that; beside it the lips stay
    together. Past the corners the cheek follows, less and less."""
    q = np.minimum(np.abs(ACROSS) / mouth.half, 1)
    to = mouth.half * wide * ((1 - CIRCLE) * q + CIRCLE * np.sin(q * np.pi / 2))
    out = np.sign(ACROSS) * (to - mouth.half * q)
    back, ahead = mouth.depth(to) - mouth.depth(mouth.half * q), 1 - (1 - FORWARD_AT_CORNER) * q ** 2
    level, parted = mouth.height(0) - mouth.height(ACROSS), (1 - np.minimum(to / (hole * np.interp(mouth.end, ACROSS, to)), 1) ** 2) ** OVAL
    left = through(DYING, np.maximum(np.abs(ACROSS) - mouth.half, 0) / BEYOND)
    return tuple(np.stack([out, back - much * ahead, level + high * parted, back], axis=1) * left[:, None] for high, much in zip((up, -down), forward))


def pulled_edges(mouth, side, corner=(0.0, 0.0, 0.0), upper=(0.0, 0.0), lower=(0.0, 0.0)):
    """The same for one side of a shape that pulls: the corner goes `corner` (out, back, up), the middle of each lip its two (back, up); both sides together
    take the middle there whole."""
    along = side * ACROSS / mouth.half
    left, lip = through(DYING, np.maximum(side * ACROSS - mouth.half, 0) / BEYOND), np.minimum(along, 1)
    pull = np.stack([side * corner[0] * through(OUT_LIP, lip), corner[1] * through(BACK_LIP, lip), corner[2] * through(UP_LIP, lip)], axis=1) * left[:, None]
    mine = smooth(-0.6, 0.6, along) * np.cos(np.clip(np.abs(along), 0, 1) * np.pi / 2)
    parts = smooth(-0.6, 0.6, along) * np.clip(1 - (along / PARTS[0]) ** 2, 0, 1) ** PARTS[1]
    return tuple(pull + np.stack([0 * mine, back * mine, up * parts], axis=1) for back, up in (upper, lower))


def dying(mouth, at):
    """How much of what is done to the lips is left at each place: all of it at their line, nothing at the nose, at the chin, at the eyes and behind the cheeks."""
    up = at[:, 2] - mouth.height(at[:, 0])
    over = UNDER_NOSE * mouth.nose
    over = over + (max(OVER * mouth.room, over) - over) * smooth(*BESIDE_NOSE, np.abs(at[:, 0]))
    return np.where(up > 0, through(DYING, up / over), through(DYING, -up / (UNDER * mouth.low))) * (1 - smooth(*BACK_STAYS, at[:, 1]))


def sheet(mouth, at, lower, top, foot):
    """How far each place of the face goes when the edges of the lips go `top` and `foot`: as a soft sheet hung from them would, evener and evener with the distance."""
    far, cell = np.abs(at[:, 2] - mouth.height(at[:, 0])), ACROSS[1] - ACROSS[0]
    n = np.clip(np.searchsorted(HEIGHTS, far, side="right") - 1, 0, len(HEIGHTS) - 2)
    between = np.clip((far - HEIGHTS[n]) / (HEIGHTS[n + 1] - HEIGHTS[n]), 0, 1)[:, None]
    place = np.clip((at[:, 0] - ACROSS[0]) / cell, 0, len(ACROSS) - 1.001)
    left, right = place.astype(int), (place % 1)[:, None]
    step = np.zeros((len(at), top.shape[1]))
    for edge, share in ((top, 1 - lower), (foot, lower)):
        levels = []
        for height in HEIGHTS:
            reach = np.exp(-0.5 * ((ACROSS[:, None] - ACROSS[None]) / max(SOFTER * height, 0.1 * cell)) ** 2)
            levels.append(reach @ edge / reach.sum(axis=1, keepdims=True))
        levels = np.stack(levels)
        read = lambda level: levels[level, left] * (1 - right) + levels[level, left + 1] * right
        step += share[:, None] * (read(n) * (1 - between) + read(n + 1) * between)
    return step * dying(mouth, at)[:, None]


def almond(mouth, at, jaw):
    """What makes the open jaw's mouth close towards the ends of its hole (metres): there all that lies at the line of the lips goes one way, half way between what the two
    lips do, so they stay together as they are at rest and nothing folds."""
    across = np.abs(at[:, 0])
    along = np.minimum(across / mouth.half, 1)
    drops, backs = ([np.polyval(line, along) for line in lines] for lines in (mouth.falls, mouth.backs))
    parted = np.maximum(drops[1] - drops[0], 1e-3 * mouth.most)
    much = np.clip(1 - np.polyval(mouth.falls[1] - mouth.falls[0], 0) * (1 - np.minimum(across / mouth.end, 1) ** 2) ** ALMOND / parted, 0, 1)
    much = much * through(DYING, np.maximum(across - mouth.half, 0) / AFTER) * dying(mouth, at)
    step = np.stack([np.zeros(len(at)), sum(backs) / 2 - jaw[:, 1], -sum(drops) / 2 - jaw[:, 2]], axis=1)
    return much[:, None] * np.clip(step, -FROM_IT * parted[:, None], FROM_IT * parted[:, None])


def shaped(mouth, points, lining, jaw, look, side=0, lower=None):
    """A shape of ROUND or PULLED on a face: how far each point goes (n x 3, metres). `jaw` is what the open jaw does; `side` 0 for a shape with no halves;
    `lower` how much of the lower lip each point is, where the jaw no longer tells."""
    at = mouth.at(points)
    lower = mouth.lower(at, jaw) if lower is None else lower
    if "wide" in look:
        top, foot = rounded_edges(mouth, **{part: look[part] for part in ("wide", "up", "down", "forward", "hole") if part in look})
    else:
        pull = {part: look[part] for part in ("corner", "upper", "lower") if part in look}
        top, foot = (sum(lips) for lips in zip(*(pulled_edges(mouth, one, **pull) for one in ((side,) if side else (-1, 1)))))
    step = sheet(mouth, at, lower, top, foot)
    step, arch = step[:, :3], step[:, 3:]
    up, along, beside = at[:, 2] - mouth.height(at[:, 0]), at[:, 0] / mouth.half, 0.0
    # The nape is as high as the mouth: what makes the lips thinner ends before the ears too.
    thinner = up * (1 - smooth(*BACK_STAYS, at[:, 1]))
    if "wide" in look:
        beside = smooth(*SIDES_AT[:2], np.abs(along)) * (1 - smooth(*SIDES_AT[2:], np.abs(along)))
        step[:, 2] -= SIDES * (1 - look["wide"]) * thinner * bump(up / SIDES_TALL) * beside
    if look.get("thin"):
        red = bump(up / np.where(up > 0, *(RED_ROUND if "wide" in look else RED))) * (1 - smooth(0.8, 1.15, np.abs(along))) * (smooth(-0.6, 0.6, side * along) if side else 1)
        step[:, 2] -= look["thin"] * thinner * red * (1 - beside)
    if "wide" in look:
        slides = SLIDES_ROUND * np.maximum(smooth(*OFF_LIP, np.abs(up)), smooth(*PAST_CORNER, np.abs(along)))
        step[:, 1] += slides * (slid(mouth, at, step, slides) - arch[:, 0])
    return step * mouth.share(at, lining)[:, None] * mouth.unit + look.get("jaw", 0.0) * np.asarray(jaw, float)


# ---- points that go along with others

def slivers(points, triangles, unit):
    """The faces with next to no height: (the point in the middle, the ends of the long side, how far between them it is)."""
    corners = points[triangles]
    sides = np.linalg.norm(np.roll(corners, -1, axis=1) - np.roll(corners, 1, axis=1), axis=2)
    longest = sides.max(axis=1)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    thin = np.flatnonzero((area < SLIVER * unit * longest) & (longest > 1e-9))
    middle, one, other = (triangles[thin, (sides[thin].argmax(axis=1) + k) % 3] for k in range(3))
    way = points[other] - points[one]
    share = np.clip(((points[middle] - points[one]) * way).sum(axis=1) / np.maximum((way ** 2).sum(axis=1), 1e-18), 0, 1)
    return middle, one, other, share[:, None]


def held(step, thin, rounds=4):
    """A move with the middle point of each sliver going along with its long side: on its own it crosses the side, and the face, turned over, is a dark spot."""
    middle, one, other, share = thin
    step = np.array(step, float)
    for _ in range(rounds):
        step[middle] = step[one] * (1 - share) + step[other] * share
    return step


def chains(edges):
    """The lines that edges (m x 2 points) make end to end: (the points in their order, whether the line closes on itself), ..."""
    beside, out = {}, []
    for one, other in edges:
        beside.setdefault(int(one), []).append(int(other))
        beside.setdefault(int(other), []).append(int(one))
    left = dict.fromkeys(sorted(beside, key=lambda point: (len(beside[point]) != 1, point)))
    while left:
        line = [next(iter(left))]
        while line[-1] in left:
            del left[line[-1]]
            line += [point for point in beside[line[-1]] if point in left][:1]
        out.append((np.array(line), len(line) > 2 and line[0] in beside[line[-1]]))
    return out


def cuts(triangles, lining):
    """The open edges of a mesh (m x 2 points), and which of them are of the lining."""
    pairs = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, first, count = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    return edges[count == 1], lining[triangles[first[count == 1] % len(triangles)]].all(axis=1)


def palate(mouth, points, triangles, lining):
    """How far the border of the soft palate comes down where one point of it stands over the two beside it (n x 3, metres)."""
    at, step, (edges, inner) = mouth.at(points), np.zeros((len(points), 3)), cuts(triangles, lining)
    edges = edges[inner & (at[edges, 1] > mouth.depth(mouth.half) + SEAM[1]).all(axis=1)]
    for place in np.unique(edges):
        beside = edges[(edges == place).any(axis=1)]
        beside = beside[beside != place]
        if len(beside) > 1 and at[place, 2] - at[beside, 2].max() > PALATE:
            step[place] = points[beside].mean(axis=0) - points[place]
    return step


def borders(mouth, points, triangles, lining):
    """The open edges (m x 2 points) of the lips and of the lining that lie at the mouth."""
    at, (edges, inner) = mouth.at(points), cuts(triangles, lining)
    near = (np.abs(at[:, 0]) < 1.4 * mouth.half) & (np.abs(at[:, 2] - mouth.height(at[:, 0])) < SEAM[0]) & (at[:, 1] < mouth.depth(mouth.half) + SEAM[1])
    kept = near[edges].all(axis=1)
    return edges[kept & ~inner], edges[kept & inner]


def seam(mouth, points, triangles, lining):
    """Where the lining is cut from the lips: (each place of its border, the place of the border of the lips it was one with), found by going along both borders together.
    At the corners of the kit's mouth the two lay up to 7 mm apart, and through an open mouth looked at from the side one saw out of the back of the head."""
    at, (lips, inner), mine, theirs = mouth.at(points), map(chains, borders(mouth, points, triangles, lining)), [], []
    for line, ring in inner:
        ways = [np.roll(way, turn) for lip, closed in lips if len(lip) == len(line) and closed == ring for way in (lip, lip[::-1]) for turn in range(len(lip) if ring else 1)]
        far = [np.linalg.norm(at[line] - at[way], axis=1).mean() for way in ways]
        if ways and min(far) < SEAM[2]:
            mine.append(line)
            theirs.append(ways[int(np.argmin(far))])
    mine, theirs = (np.concatenate(found).astype(int) if found else np.zeros(0, int) for found in (mine, theirs))
    return mine[mine != theirs], theirs[mine != theirs]


def sewn(points, thread, unit):
    """How far the border of the lining goes to lie on that of the lips, a hair behind it, so that the two stay two places."""
    mine, theirs = thread
    step = np.zeros_like(points)
    step[mine] = points[theirs] - points[mine] + (0, HAIR * unit, 0)
    return step


def net(triangles, lining):
    """The edges of the lining (m x 2 points), and which points of the mesh lie in it with no border beside them."""
    mine = triangles[lining[triangles].all(axis=1)]
    pairs = np.sort(np.concatenate([mine[:, [0, 1]], mine[:, [1, 2]], mine[:, [2, 0]]]), axis=1).reshape(-1, 2)
    edges, count = np.unique(pairs, axis=0, return_counts=True)
    free = np.zeros(len(lining), bool)
    free[edges] = True
    free[edges[count == 1]] = False
    return edges, free


def evened(step, edges, free, rounds=EVENED):
    """What a shape does, with the lining going along evenly between its borders: the lips and the rim over the throat go as they went."""
    step, count = np.array(step, float), np.maximum(np.bincount(edges.ravel(), minlength=len(step)), 1)[:, None]
    for _ in range(rounds):
        beside = np.zeros_like(step)
        np.add.at(beside, edges[:, 0], step[edges[:, 1]])
        np.add.at(beside, edges[:, 1], step[edges[:, 0]])
        step[free] = (step[free] + (beside / count)[free]) / 2
    return step


# ---- the lips at rest

def line_at(at, triangles, lower, lining, across, mouth):
    """How high the lower lip begins to show under the upper one, looked at from the front, at each place `across`: the faces cut there, the nearest of each lip at
    each height."""
    heights, out = mouth.height(0) + np.linspace(-0.10, 0.10, 161), []
    faces = triangles[~lining[triangles].any(axis=1) & (at[triangles][:, :, 1].min(axis=1) < mouth.depth(mouth.half))]
    kind = (lower[faces].mean(axis=1) > 0.5).astype(int)
    for x in across:
        aside, front = at[faces][:, :, 0] - x, np.full((2, len(heights)), np.inf)
        cut = (aside.max(axis=1) > 0) & (aside.min(axis=1) < 0)
        for corners, off, lip in zip(at[faces[cut]], aside[cut], kind[cut]):
            ends = [corners[k] + (corners[k - 2] - corners[k]) * off[k] / (off[k] - off[k - 2]) for k in range(3) if off[k] * off[k - 2] < 0]
            if len(ends) == 2:
                (_, one, foot), (_, other, top) = sorted(ends, key=lambda end: end[2])
                on = (heights >= foot) & (heights <= top)
                front[lip, on] = np.minimum(front[lip, on], one + (other - one) * (heights[on] - foot) / max(top - foot, 1e-9))
        shown = front[1] < front[0]
        out.append(heights[shown].max() if shown.any() else np.nan)
    return np.array(out)


def closed_middle(mouth, at, triangles, lower, lining):
    """How far the skin goes at rest where the line of the lips stands higher in the middle than beside it (eye distances), and by how much it does."""
    middle, *beside = line_at(at, triangles, lower, lining, (0.001, -BESIDE_MIDDLE * mouth.half, BESIDE_MIDDLE * mouth.half), mouth)
    rise = middle - np.mean(beside)
    much = 0.0 if np.isnan(rise) else np.clip((rise - RISE[0]) / (RISE[1] - RISE[0]), 0, 1)
    up, near = at[:, 2] - mouth.height(at[:, 0]), much * bump(at[:, 0] / (1.2 * BESIDE_MIDDLE * mouth.half)) * ~lining
    over, under = near * (1 - lower) * bump(up / 0.095), near * lower * bump((up - 0.012) / 0.050)
    return over[:, None] * (0, *DOWN_OVER) + under[:, None] * (0, *IN_UNDER), rise


def renewed(face, names, sex="female", look=None):
    """The keys of a face written anew, of those it has (`names`): (where its mouth is, {name: how far each place goes}). `face` has points,
    moves (what the open jaw and the others of JAWED do now), lining, triangles, balls and the marks, and `hung`, what the rest let down of the
    upper lip. A face with no lips to find raises ValueError."""
    if "jawOpen" not in face.moves:
        raise ValueError("no jaw that opens")
    mouth = Mouth(face.points, face.moves["jawOpen"], face.lining, face.balls, face.middle, face.unit, face.nose, face.chin)
    thin, look, out = slivers(face.points, face.triangles, face.unit), look or {}, {}
    at = mouth.at(face.points)
    lower, jaw = mouth.lower(at, face.moves["jawOpen"]), face.moves["jawOpen"]
    skin, inner = borders(mouth, face.points, face.triangles, face.lining)
    if len(skin) and len(inner):
        mouth.end = min(np.abs(at[skin, 0]).max(), mouth.half)
    corners = almond(mouth, at, jaw) * mouth.share(at, face.lining)[:, None]
    chin = -jaw[:, 2] > 0.8 * mouth.most
    for name in JAWED:
        if name in names and name in face.moves:
            # How much of the jaw is in it: what it does to the chin. mouthClose takes the opening back at the lips and leaves the chin, so there each place has its own.
            both, whole = (face.moves[name] * jaw).sum(axis=1), (jaw ** 2).sum(axis=1)
            share = np.clip(both / np.maximum(whole, (0.01 * mouth.most) ** 2), -1, 0)[:, None] if name == "mouthClose" else both[chin].sum() / whole[chin].sum()
            out[name] = face.moves[name] + share * corners
    jaw = jaw + corners
    for side, word in ((-1, "Right"), (1, "Left")):
        if "mouthSmile" + word in names:
            out["mouthSmile" + word] = smile(mouth, face.points, face.lining, face.balls, side, sex, look)
        if "cheekSquint" + word in names:
            out["cheekSquint" + word] = squint(mouth, face.points, face.lining, face.balls, side, look.get("squint"))
    for name, shape in {**ROUND, **PULLED}.items():
        for side, word in ((-1, "Right"), (1, "Left"), (0, "")):
            if name + word in names:
                shape = {**shape, **look.get(name, {})}
                up = shape["up"] if "wide" in shape else shape.get("upper", (0, 0))[1]
                out[name + word] = shaped(mouth, face.points, face.lining, jaw, shape, side, lower) - UP_AGAIN[1] * np.clip(up / UP_AGAIN[0], 0, 1) * getattr(face, "hung", 0)
    return mouth, {name: held(step, thin) for name, step in out.items()}


# ---- the teeth and the tongue

def tooth_rows(points, triangles, jaw):
    """The teeth of each row, from one end of the arch to the other, and its gum: ((which points each tooth has, ...), which points the gum has) for the upper row and
    for the lower one, the one the jaw takes."""
    part, drop = parle_teeth.parts(points, triangles), np.linalg.norm(jaw, axis=1)
    spots = np.unique(np.round(points, 6), axis=0, return_index=True)[1]
    names, count = np.unique(part[spots], return_counts=True)
    taken = {name: np.mean(drop[part == name] > parle_teeth.JAW_SHARE * max(drop.max(), 1e-9)) > 0.5 for name in names}
    rows = []
    for low in (False, True):
        teeth = [part == name for name, much in zip(names, count) if much < parle_teeth.GUM_LEAST and taken[name] == low]
        back = max((points[tooth, 1].max() for tooth in teeth), default=0.0) + parle_teeth.BEHIND_ARCH_M
        teeth.sort(key=lambda tooth: np.arctan2(points[tooth, 0].mean() - points[:, 0].mean(), back - points[tooth, 1].mean()))
        rows.append((teeth, np.isin(part, [name for name, much in zip(names, count) if much >= parle_teeth.GUM_LEAST and taken[name] == low])))
    return rows


def filled_row(at, teeth, down, half):
    """The places of the teeth of a row, each drawn out along the arch up to its neighbours, the edges brought to one line: (the places, how high that line is in
    the middle). `down` is -1 for the row that bites downwards. From the front the kit's teeth stood apart towards the edge and towards the gum, with the dark
    of the mouth between them."""
    new, middle = at.copy(), np.array((0.0, max(at[tooth, 1].max() for tooth in teeth) + 0.33))
    centres = np.array([at[tooth].mean(axis=0) for tooth in teeth])
    edge = np.array([(centre[0], down * (down * at[tooth, 2]).max()) for centre, tooth in zip(centres, teeth)])
    front = np.abs(edge[:, 0]) < 0.8 * half
    line = np.polyfit(edge[front, 0] ** 2, edge[front, 1], 1)
    apart = np.linalg.norm(np.diff(centres[:, :2], axis=0), axis=1) / 2
    for number, (tooth, centre) in enumerate(zip(teeth, centres)):
        out = (centre[:2] - middle) / np.linalg.norm(centre[:2] - middle)
        along = np.array((-out[1], out[0]))
        aside, forward, high = (at[tooth, :2] - centre[:2]) @ along, (at[tooth, :2] - centre[:2]) @ out, at[tooth, 2]
        ends = apart[max(number - 1, 0)], apart[min(number, len(apart) - 1)]
        drawn = aside.copy()
        for way, end in zip((-1, 1), ends):
            # How wide the tooth is at the height of each point, by its points thereabouts.
            wide = (np.maximum(way * aside, 0)[None] * np.clip(1 - np.abs(high[:, None] - high[None]) / 0.055, 0, 1)).max(axis=1)
            mine = way * aside > 0
            drawn[mine] = way * OVERLAP * end * np.clip(way * aside[mine] / np.maximum(wide[mine], 1e-9), 0, 1)
        drawn = aside + FILLED * (drawn - aside)
        tip = down * np.where(np.abs(aside[:, None] - aside[None]) < 0.035, down * high[None], -np.inf).max(axis=1)
        beside = np.minimum(np.abs(centre[0] + drawn * along[0]), 0.8 * half)
        high = high + EVEN * smooth(0.75, 0.15, down * (tip - high) / np.ptp(high)) * (np.polyval(line, beside ** 2) - tip)
        new[tooth] = np.column_stack([centre[:2] + drawn[:, None] * along + forward[:, None] * out, high])
    return new, line[1]


def teeth_set(mouth, points, triangles, jaw, sex="female"):
    """How far each point of the teeth goes at rest (n x 3, metres), so that the open mouth shows one band: `filled_row`, the gum up out of sight, the upper row UPPER_ROW under
    the line of the lips and the lower one LOWER_ROW (it is made shorter from its edge down, for under its gum there is the chin), the arch inside the corners."""
    at = mouth.at(points)
    new, line = at.copy(), mouth.height(0)
    for (teeth, gum), bite in zip(tooth_rows(points, triangles, jaw), (-1, 1)):
        if len(teeth) < 4:
            continue
        row = np.any(teeth, axis=0)
        whole = row | gum
        filled, edge = filled_row(at, teeth, bite, mouth.half)
        new[row] = filled[row]
        if bite < 0:
            new[row, 2] += NECK * smooth(0.45, 1.0, (new[row, 2] - edge) / np.ptp(new[row, 2]))
            if gum.any():
                new[gum, 2] += NECK * (1 - smooth(0, 0.13, new[gum, 2] - new[gum, 2].min()))
            new[whole, 2] += line + UPPER_ROW[sex] - edge
        else:
            foot = new[whole, 2].min()
            down = min(line + LOWER_ROW - edge, 0) - MOLARS[0] * smooth(*MOLARS[1:], new[whole, 1])
            new[whole, 2] += down * np.clip((new[whole, 2] - foot) / (edge - foot), 0, 1)
        wide = np.abs(at[row & (at[:, 1] < 0.10), 0]).max(initial=1e-9)
        new[whole, 0] *= 1 - max(1 - ARCH * mouth.half / wide, 0) * smooth(*NARROWS, new[whole, 1])
    return (new - at) * mouth.unit


def teeth_moves(points, triangles, jaw, names, unit):
    """What the teeth do in the shapes written anew: {name: how far each point goes}. Those with something of the jaw in them take that much of it, and out of a small
    hole the two rows go away."""
    upper, lower = (np.any(teeth, axis=0) | gum for teeth, gum in tooth_rows(points, triangles, jaw))
    out = {name: look.get("jaw", 0.0) * jaw for name, look in {**ROUND, **PULLED}.items() if name in names}
    for name, (up, down) in TEETH_AWAY.items():
        out[name] = out.get(name, 0.0) + (up * upper + down * lower)[:, None] * (0, 0, unit)
    return out


def fallen(colour, least, back):
    """A colour (sRGB) darker the further `back` a place is, the blue of it first: what little light gets there is warm."""
    left = 1 - (1 - least) * smooth(*DEEP, back)
    return np.asarray(colour) * left[:, None] ** (1.0, 1.12, 1.25)


def teeth_colours(at, rows):
    """The colour (n x 3, sRGB) of each point of the teeth: one light tone on every tooth, a little warmer at its neck, and the gum soft."""
    front, out = at[:, 1].min(), np.zeros((len(at), 3))
    for teeth, gum in rows:
        for tooth in teeth:
            out[tooth] = fallen(TOOTH, FAR_TOOTH, at[tooth, 1] - front)
        out[gum] = fallen(GUM, FAR_GUM, at[gum, 1] - front)
    return out


def tongue_colours(at):
    """The colour of each point of the tongue: one soft tone, a little deeper along its middle."""
    half = np.abs(at[:, 0]).max()
    return fallen(TONGUE, FAR_TONGUE, at[:, 1] - at[:, 1].min()) * (1 - 0.10 * bump(at[:, 0] / (0.35 * half)))[:, None]


# ---- in Blender

def gathered(scene):
    """The place of each point of the body, for the points the map splits are one, and its face by places."""
    body, marks = scene.body, scene.marks()
    place = scene.places(body)
    first = np.unique(place, return_index=True)[1]
    lining = np.zeros(len(first), bool)
    lining[place[scene.lining()]] = True
    moves = {name: scene.shape(body, name)[first] for name in JAWED if name in scene.keys(body)}
    return place, first, SimpleNamespace(points=scene.points(body)[first], moves=moves, lining=lining, triangles=place[scene.triangles(body)[0]],
                                         balls=scene.balls(), middle=marks.middle, unit=marks.unit, nose=marks.nose, chin=marks.chin)


def painted(scene, obj, colours):
    """The map of a mesh painted from the colour of each of its points, nothing left that tints it, and a little light of its own from the same map."""
    old = scene.image(obj)
    size = old.size[0] if old else 256
    new = scene.write_map(obj, np.stack([parle_mouth.grow(scene.canvas(obj, colours[:, part], size)) for part in range(3)], axis=2))
    tree, shader = obj.material_slots[0].material.node_tree, scene.shader(obj)
    for node in tree.nodes:
        if node.type in ("MIX", "MIX_RGB") and node.blend_type == "MULTIPLY":
            for socket in node.inputs:
                if socket.type == "RGBA" and not socket.is_linked:
                    socket.default_value = (1.0, 1.0, 1.0, 1.0)
    tree.links.new(next(node for node in tree.nodes if node.type == "TEX_IMAGE" and node.image == new).outputs["Color"], shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = GLOW


def apply(scene):
    body, teeth, tongue = scene.body, scene.teeth, scene.tongue
    place, first, face = gathered(scene)
    names = scene.keys(body)
    try:
        mouth, _ = renewed(face, (), scene.sex)
    except ValueError as why:
        scene.say(f"smile: {why}: the keys stay as they are")
        return
    # The rest first, for the keys are written on it: the lips closed in the middle, the lining sewn to them and closed at its back.
    lower = mouth.lower(mouth.at(face.points), face.moves["jawOpen"])
    thread = seam(mouth, face.points, face.triangles, face.lining)
    step, rise = closed_middle(mouth, mouth.at(face.points), face.triangles, lower, face.lining)
    step = held(step * mouth.unit, slivers(face.points, face.triangles, face.unit))
    face.hung = step * (1 - lower)[:, None]
    step += sewn(face.points + step, thread, mouth.unit) + palate(mouth, face.points, face.triangles, face.lining)
    if np.abs(step).max() > 0:
        scene.move(body, step[place])
        face.points = face.points + step
    mouth, moves = renewed(face, names, scene.sex)
    inside = net(face.triangles, face.lining)
    for name in names:
        step = moves[name] if name in moves else scene.shape(body, name)[first]
        loose = np.abs(step[thread[0]] - step[thread[1]]).max(initial=0) > 1e-7
        step[thread[0]] = step[thread[1]]
        if name in moves and name not in JAWED:
            step = evened(step, *inside)
        if name in moves or loose:
            scene.reshape(body, name, step[place])
    scene.say(f"smile: {', '.join(moves)} written anew; the mouth {2 * mouth.half * mouth.unit * 1000:.0f} mm wide, {mouth.room:.2f} eye distances under the eyes, its line {1000 * mouth.unit * rise:.1f} mm "
              f"higher in the middle than beside it; {len(thread[0])} places of the lining sewn to the lips")
    for obj in (teeth, tongue):
        if obj is None or "jawOpen" not in scene.keys(obj):
            continue
        points, triangles, jaw = scene.points(obj), scene.triangles(obj)[0], scene.shape(obj, "jawOpen")
        if obj is teeth:
            rows = tooth_rows(points, triangles, jaw)
            if len(rows[0][0]) < 4:
                continue
            painted(scene, obj, teeth_colours(mouth.at(points), rows))
            scene.move(obj, teeth_set(mouth, points, triangles, jaw, scene.sex))
            moves = teeth_moves(points, triangles, jaw, scene.keys(obj), mouth.unit)
        else:
            painted(scene, obj, tongue_colours(mouth.at(points)))
            moves = {name: look.get("jaw", 0.0) * jaw for name, look in {**ROUND, **PULLED}.items() if name in scene.keys(obj)}
        for name, step in moves.items():
            if name not in scene.keys(obj):
                obj.shape_key_add(name=name, from_mix=False)
            scene.reshape(obj, name, step)
    if teeth is not None:
        scene.say(f"smile: the teeth behind the lips and one colour, the upper row {-1000 * mouth.unit * UPPER_ROW[scene.sex]:.1f} mm under their line")
