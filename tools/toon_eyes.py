"""
    License information: data/licenses/makehuman_license.txt

    The eyes step of the pilot (`toon_pilot`): big clear eyes under clean lids, a line of lashes and drawn eyebrows.

    The lids of the cast cannot be stretched to that: the kit gives the upper one some eight points from corner to corner, and the
    strips of skin behind them came out through the globe as a jagged shard on the lower lid. So the skin round each eye is cut out
    and laid again as a grid of its own (`Lids`): an edge drawn as a curve, a lid that lies on the globe with a thickness and a fold,
    and from there a smooth way to the skin that stays. The rest of the face, its map and its shape keys are not touched: what is new
    takes its place in the map and its moves from the skin that was there. Only what the lids do by themselves is worked out anew: the
    blink, the squint and the wide eye follow the globe, so they shut whatever the size of the eye.

    The globe is new too, a ball with the iris at its pole, for the map of the kit had the gaze a little up and an iris that filled
    the eye. The eyebrows are bodies of their own and no longer cards of hair, and the lashes one dark tapered line on the edge of
    the upper lid; both are in the object of the eyebrows, which costs the phone nothing more to draw.

    Every number of the look (LOOK) is a share of the distance between the eyes, so a head made bigger before this step keeps it.
    Which way is which, everywhere below: `aside` away from the nose, `up`, `ahead` out of the face, from the middle of the globe.
"""
import numpy as np

# The look of the eyes by kind (`parle_style`). The proportions were read off the two casts side by side, seen from the front
# (docs/comparacao-cc of the comparison): how wide and how tall the eye is, how much white shows, how far the lid stands off the globe.
#   ball      the radius of the globe, and ahead, how far it comes out of the face
#   inner, outer   the corners of the opening (aside, up)
#   top, foot how far the opening goes up and down, and how it leaves the inner and the outer corner: 0.5 as round as a ball, 1 a point
#   thick     how far the upper and the lower lid stand off the globe at their middle; at the corners LID_CORNER of the upper one
#   fold      how far over the edge the fold of the upper lid is, and how deep; the same for the faint one under the lower lid
#   fold_wide how softly the lid goes over into the face there (`FOLD_WIDE`; more: no line is seen)
#   iris      its radius; gaze, how high its middle is: so that the upper lid covers a seventh of it (an eighth on a man) and next to
#             no white shows under it, for with the whole of it in sight the eyes stare; pupil, as a share of the iris
#   lash      how tall the line of the lashes is at the inner corner, where it is tallest, and how far it goes on past the outer one
#   brow      the middle line of the eyebrow (aside from the middle of the face, up from the eyes), and brow_tall its height at five
#             places from the inner to the outer end: a woman's is thinner all the way out, a man's stays full past its middle
LOOK = {
    "female": {"ball": 0.325, "ahead": 0.012, "inner": (-0.240, -0.046), "outer": (0.290, 0.006), "top": (0.146, 0.66, 0.78), "foot": (-0.151, 0.74, 0.70), "thick": (0.032, 0.015),
               "fold": (0.046, 0.007, 0.044, 0.0012), "iris": 0.155, "gaze": 0.012, "pupil": 0.52, "lash": (0.007, 0.021, 0.042),
               "brow": ((0.215, 0.324), (0.34, 0.376), (0.50, 0.409), (0.66, 0.400), (0.81, 0.338)), "brow_tall": (0.056, 0.066, 0.053, 0.033, 0.003)},
    "male": {"ball": 0.325, "ahead": 0.0, "inner": (-0.230, -0.028), "outer": (0.278, -0.004), "top": (0.116, 0.66, 0.74), "foot": (-0.128, 0.72, 0.68), "thick": (0.034, 0.015),
             "fold": (0.040, 0.008, 0.044, 0.002), "iris": 0.138, "gaze": 0.011, "pupil": 0.55, "lash": (0.005, 0.012, 0.0),
             "brow": ((0.172, 0.250), (0.31, 0.304), (0.50, 0.350), (0.68, 0.361), (0.86, 0.299)), "brow_tall": (0.070, 0.098, 0.102, 0.084, 0.006)}}
# The old open their eyes less: the shares of the opening of their sex.
OLD_OPEN = 0.86
LID_CORNER = 0.45
# The upper lid comes down to a line this share of the opening over the lower one, which comes up to it.
MEET = 0.22
# Shut, the lid stands this much further off the globe: a shape key goes straight from open to shut, over the chord of the ball, and
# half way the lid would be in it.
SHUT_OFF = 0.013
# The least a lid stands off the globe anywhere, and how softly it is kept there.
OFF_LEAST = 0.010
OFF_SOFT = 0.012
# How far round the opening the skin is laid anew: over it, under it, towards the nose and towards the temple.
REACH = {"up": 0.120, "down": 0.110, "in": 0.082, "out": 0.066}
# How steep the skin may fall away where a lid ends on it.
STEEP = 1.6
# The grid: columns along the upper and the lower edge, and where the rings run, first in shares of the way to the fold, then of
# what is left to the skin that stays.
COLUMNS = (24, 20)
NEAR_FOLD = (0.0, 0.3, 0.62, 0.85, 1.0, 1.18, 1.5)
TO_SKIN = (0.2, 0.42, 0.66, 0.85, 1.0)
# Before them come these: one hidden in the globe, so that no gap is seen behind the edge, and two on the wall of the edge.
HIDDEN_RINGS = 3
# What the squint and the wide eye do to each lid, as shares of its way to the line where they meet (upper, lower).
LID_KEYS = {"eyeBlink": (1.0, 1.0), "eyeSquint": (0.13, 0.85), "eyeWide": (-0.13, -0.22)}
LID_CARRY = 1.35
# How soon past the fold a lid is the face again, in ways from the edge to the fold.
FOLD_WIDE = 1.35
# How far round the outer corner a shut lid is laid as one sheet with the skin beside it (`Lids.corner_sheet`): from here on less and less, and nothing at the second; the sheet is drawn over what lies from there to the third (eye distances).
CORNER_SHUT = (0.05, 0.14, 0.23)
LID_FULL = 0.62
# How freely the sheet under the lids passes beside the skin it is drawn from, and how far round them that skin comes to it.
BASE_LOOSE = 2e-4
EASED = 0.09
# The map has a brown shade painted round the old lids: the new ones take their colour from this far on the way to the skin that stays.
PLAIN_SKIN = 0.55
# Hardly towards the nose: two irises that stand as far apart as the globes.
GAZE_IN = 0.5
# The keys of the gaze: which way each goes (aside, up), and how far. The game writes 1 for thirty degrees (EYE_LOOK_FULL_RAD); the keys
# of the kit, made on smaller globes, carried their middle six millimetres the other way, and a round eye that moves so comes through the lids.
# Up and down go less far: the lids do not go along, and the pupil would be gone behind them.
LOOKS = {"In": (-1, 0), "Out": (1, 0), "Up": (0, 0.72), "Down": (0, -0.72)}
LOOK_FULL = np.radians(30)
# The one at a right angle is there for who measures a globe by how far it reaches (`toon_glb.marks`).
GLOBE_RINGS = np.radians((4, 9, 14, 19, 24, 29, 34, 40, 48, 59, 73, 90, 112, 142))
GLOBE_TURNS = 36
MAP_PX = 1024
# On an eye whose material has one of these names the game draws the light of a window, as on the rest of its cast, and without it the
# eyes look dull there: it takes the iris to lie in the middle of the map with this radius, a share of the map (look/npc_look.gd and
# meshIrisUv in npc-eyes.json). By the side of the eye, -1 the character's right one.
EYE_NAMES = {-1: "Eye_R", 1: "Eye_L"}
IRIS_UV = 0.146
# How much of the light the upper lid takes from the eye right under it.
LID_SHADE = 0.36
WHITE, LIMBUS, PUPIL = np.array((0.955, 0.945, 0.935)), np.array((0.075, 0.055, 0.048)), np.array((0.018, 0.014, 0.014))
# Past the outer corner the line of the lashes goes this way (aside, up).
LASH_ALONG = 6
LASH_WAY = (0.90, 0.44)
# The fringe: places along a lash; and how it is turned, degrees from upright (from hanging) to the side of the temple, by its share of the lid from the inner corner: the upper lid, the lower one.
FRINGE_ALONG = 5
FRINGE_TURN = (((0, 0.25, 0.55, 0.80, 1), (-28, -6, 14, 42, 74)), ((0, 0.5, 0.8, 1), (-6, 14, 40, 78)))
# The same as one strip along the lid with the hairs in its picture (`cards`): its places along the lid and from the root to the tips; where on the map of the brows the rows of the upper and of the
# lower lid lie (shares of its height, from below); and how large that map is then.
CARD_ALONG, CARD_ACROSS = 15, 4
CARD_ROWS = ((0.148, 0.275), (0.008, 0.135))
CARD_PX = (512, 1024)
BROW_ALONG, BROW_ACROSS = 30, 5
BROW_HEAD = 0.10
BROW_PX = (128, 512)
NOTHING_M = 5e-5


def smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3 - 2 * value)


def look_of(kind):
    """The look of a kind ("female", "male-old"...)."""
    sex, _, old = kind.partition("-")
    look = dict(LOOK[sex])
    if old:
        look["top"], look["foot"] = ((look[edge][0] * OLD_OPEN,) + look[edge][1:] for edge in ("top", "foot"))
        look["iris"] *= OLD_OPEN
    return look


# ---- a surface seen from the front

class Front:
    """A surface seen from the front: `points` (n x 3: aside, up, ahead) and its triangles."""

    def __init__(self, points, triangles):
        corners = points[triangles]
        one, two = corners[:, 1, :2] - corners[:, 0, :2], corners[:, 2, :2] - corners[:, 0, :2]
        area = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
        self.which = np.flatnonzero(np.abs(area) > 1e-12)
        self.corners, self.one, self.two, self.area = corners[self.which], one[self.which], two[self.which], area[self.which]
        self.low, self.high = self.corners[:, :, :2].min(axis=1), self.corners[:, :, :2].max(axis=1)

    def look(self, at):
        """What a ray from the front meets first at each place (m x 2): the number of the triangle (-1 for none), the shares of its
        three corners, and how far ahead it is."""
        at = np.asarray(at, float)
        which, shares, ahead = np.full(len(at), -1), np.zeros((len(at), 3)), np.full(len(at), -np.inf)
        # Places that come together are near each other: a few dozen at a time need only the triangles about them.
        for start in range(0, len(at), 48):
            spots = at[start:start + 48]
            near = np.flatnonzero((self.low <= spots.max(axis=0) + 1e-9).all(axis=1) & (self.high >= spots.min(axis=0) - 1e-9).all(axis=1))
            if not len(near):
                continue
            way = spots[:, None] - self.corners[near, 0, :2]
            second = (way[..., 0] * self.two[near, 1] - way[..., 1] * self.two[near, 0]) / self.area[near]
            third = (self.one[near, 0] * way[..., 1] - self.one[near, 1] * way[..., 0]) / self.area[near]
            first = 1 - second - third
            deep = first * self.corners[near, 0, 2] + second * self.corners[near, 1, 2] + third * self.corners[near, 2, 2]
            deep = np.where((first >= -1e-6) & (second >= -1e-6) & (third >= -1e-6), deep, -np.inf)
            best, row = deep.argmax(axis=1), np.arange(len(spots))
            met = np.isfinite(deep[row, best])
            rows, best = row[met], best[met]
            which[start + rows], ahead[start + rows] = self.which[near[best]], deep[rows, best]
            shares[start + rows] = np.stack([first[rows, best], second[rows, best], third[rows, best]], axis=1)
        return which, shares, ahead


def spline(places, values, loose=1e-6):
    """The smoothest sheet through values at places in the plane (a thin plate; Duchon 1977): takes places, gives values. The more
    `loose`, the less it bends to meet each value."""
    size = float(np.ptp(places, axis=0).max())
    middle = places.mean(axis=0)
    bend = lambda far: np.where(far > 1e-12, far * far * np.log(np.maximum(far, 1e-12)), 0.0)
    norm = lambda spots: (np.asarray(spots, float) - middle) / size
    mine = norm(places)
    count = len(mine)
    flat = np.c_[np.ones(count), mine]
    left = np.zeros((count + 3, count + 3))
    left[:count, :count] = bend(np.linalg.norm(mine[:, None] - mine[None], axis=2)) + loose * np.eye(count)
    left[:count, count:], left[count:, :count] = flat, flat.T
    found = np.linalg.solve(left, np.r_[values, np.zeros(3)])

    def sheet(spots):
        spots = norm(spots)
        return bend(np.linalg.norm(spots[:, None] - mine[None], axis=2)) @ found[:count] + np.c_[np.ones(len(spots)), spots] @ found[count:]

    return sheet


# ---- the lids

def edge(look, unit, share, upper):
    """The edge of the opening at `share` of the way from the inner to the outer corner (0..1): (aside, up), n x 2."""
    inner, outer = np.array(look["inner"]) * unit, np.array(look["outer"]) * unit
    far, first, last = look["top" if upper else "foot"]
    share = np.clip(share, 0.0, 1.0)
    peak = first / (first + last)
    swell = (share / peak) ** first * ((1 - share) / (1 - peak)) ** last
    line = inner + (outer - inner) * share[:, None]
    line[:, 1] += (far * unit - (inner + (outer - inner) * peak)[1]) * swell
    return line


class Lids:
    """The lids of one eye on its globe, as a grid of columns round the opening and rings from its edge to the skin that stays.

    `radius` of the globe; `skin` the face as it was (`Front`, from the middle of the globe). A place on a lid is a column (a number,
    in between too) and a `way`, how far it is from the edge in the plane of the face, 0 to 1 at the skin that stays."""

    def __init__(self, look, unit, radius, skin):
        self.look, self.unit, self.radius = look, unit, radius
        up, down = COLUMNS
        turn = lambda count: (1 - np.cos(np.pi * np.arange(count) / count)) / 2
        self.share = np.r_[turn(up), 1 - turn(down)]
        self.upper = np.arange(up + down) <= up
        self.count = up + down
        over = np.where(np.r_[np.ones(up, bool), np.zeros(down, bool)][:, None], edge(look, unit, self.share, True), edge(look, unit, self.share, False))
        self.over = over
        # How much of the middle of the eye a column is at: nothing at the corners.
        self.belly = np.sin(np.pi * self.share) ** 0.7
        thick = np.where(self.upper, look["thick"][0], look["thick"][1])
        # (`corner_off`: how far the lids stand off the globe at the inner and the outer corner. Without it as thin as they are there; further off at the inner one a small wedge of skin fills it, where a
        # lid that lay on the ball was a dark pit beside the nose. The edge itself stays where the opening ends: moved out with its thickness, the wall behind it was that pit.)
        plain = LID_CORNER * look["thick"][0]
        corner = np.where(self.share < 0.5, *look.get("corner_off", (plain,) * 2))
        self.thick = unit * (corner + (thick - corner) * self.belly)
        # (`thick_out`: how much further the upper lid stands off over the outer half of the eye. As near to the ball there as over its middle it fell away behind the brow, and a dark ring lay over the eye.)
        self.thick = self.thick + unit * look.get("thick_out", 0.0) * self.upper * np.exp(-((self.share - 0.74) / 0.21) ** 2) * smooth((1 - self.share) / 0.12)
        # (`corner_moved`: how far aside the edge goes with its thickness at the two corners. The wall between it and the ball is as broad as that, and seen from the other side it was a brown wedge in the inner corner.)
        # (`thick_in`: how much further the upper lid stands off right above the inner corner, which itself lies deep.)
        self.thick = self.thick + unit * look.get("thick_in", 0.0) * self.upper * np.exp(-((self.share - 0.13) / 0.09) ** 2) * smooth(self.share / 0.06)
        aside_ = np.minimum(np.minimum(corner, plain), np.where(self.share < 0.5, *look.get("corner_moved", (9.0, 9.0))))
        # (`low_moved`: which share of its thickness the lower edge goes down with. All of it, and a light line ran along under the white.)
        moved = unit * (aside_ + (thick - aside_) * self.belly) * (1 - (1 - look.get("low_moved", 1.0)) * ~self.upper * self.belly)
        # `end_flat`: how far a lid goes on from its edge at the depth of that edge round the outer corner (or at that of the face, where this lies deeper). The ball ends there: a lid that lay on it fell into a groove right behind its edge.
        self.end_flat = look.get("end_flat", 0.0) * smooth((self.share - 0.72) / 0.18)
        # (`fold_in`: how far from the edge the fold still is at the inner corner, as a share of its middle.)
        least = np.where(self.share < 0.5, look.get("fold_in", 0.35), 0.35)
        self.fold = unit * np.where(self.upper, look["fold"][0], look["fold"][2]) * (least + (1 - least) * self.belly)
        # `plate`: how flat the upper lid goes on from its edge to the fold over the inner third of the eye, at the depth of that edge, where the ball under it turns away (0: it is the face again at once).
        # (`plate_wide`: how far along the eye it does so.)
        self.plate = look.get("plate", 0.0) * smooth((look.get("plate_wide", 0.45) - self.share) / 0.30) * smooth((self.share - 0.01) / 0.12) * smooth((0.99 - self.share) / 0.15) * self.upper
        # `low_flat`: how far the lower lid is nothing but the face going on up to its edge (0: it lies on the ball first, and a thin line runs along under it).
        self.low_flat = look.get("low_flat", 0.0) * smooth(np.minimum(self.share, 1 - self.share) / 0.12) * ~self.upper
        self.deep = unit * np.where(self.upper, look["fold"][1], look["fold"][3]) * self.belly
        self.start = over * (1 + moved / radius)[:, None]
        along = np.roll(self.start, -1, axis=0) - np.roll(self.start, 1, axis=0)
        out = np.stack([-along[:, 1], along[:, 0]], axis=1)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        out[(out * (self.start - self.start.mean(axis=0))).sum(axis=1) < 0] *= -1
        for _ in range(6):
            out = out + 0.5 * (np.roll(out, 1, axis=0) + np.roll(out, -1, axis=0))
            out /= np.linalg.norm(out, axis=1, keepdims=True)
        far = unit * (np.maximum(out[:, 1], 0) ** 2 * look.get("reach", REACH["up"]) + np.maximum(-out[:, 1], 0) ** 2 * look.get("reach_low", REACH["down"])
                      + np.maximum(out[:, 0], 0) ** 2 * REACH["out"] + np.maximum(-out[:, 0], 0) ** 2 * look.get("reach_in", REACH["in"]))
        # Never round the side of the head: where the skin turns away steeply (its fall for each step out) the lid ends sooner, and its neighbours with it, or its end stood as an edge at the temple.
        for _ in range(16):
            here, there = (skin.look(self.start + out * (far + more * unit)[:, None])[2] for more in (0.0, 0.03))
            fall = np.where(np.isfinite(here) & np.isfinite(there) & (here > -radius), (here - there) / (0.03 * unit), 9.0)
            steep = self.upper & (fall > STEEP) & (far > REACH["out"] * unit)
            if not steep.any():
                break
            far = np.where(steep, np.maximum(0.90 * far, REACH["out"] * unit), far)
            for _ in range(3):
                far = np.where(self.upper & (self.share > 0.45), np.minimum(far, (np.roll(far, 1) + 2 * far + np.roll(far, -1)) / 4), far)
        self.end = self.start + out * far[:, None]
        self.long = far
        self.out = out
        self.base = self.under(skin)
        self.miss, self.sheet, self.end_ahead = np.zeros(self.count), None, self.base(self.end)
        self.line = lash_plan(self)

    def under(self, skin):
        """The face as it would be with no eye: the smoothest sheet by the skin round the opening."""
        spots = np.concatenate([self.end + self.out * self.unit * further for further in (0.0, 0.03, 0.065, 0.1)])
        _, _, ahead = skin.look(spots)
        # Past the side of the face there is nothing, or the ear: far behind what the globe's own depth allows.
        good = ahead > -0.6 * self.radius
        return spline(spots[good], ahead[good], BASE_LOOSE)

    def meet(self, skin):
        """Makes the lids end on the skin as it is: how far the sheet misses it at the end of each column is made good along the way."""
        there = skin.look(self.end)[2]
        self.miss, self.sheet = np.where(np.isfinite(there), there - self.base(self.end), 0.0), None

    def corner_sheet(self):
        """The face round the outer corner of the shut eye, as the smoothest sheet by what lies about it. Open, the skin stands out there round the end of the opening; shut there is no opening, and what stood out
        was a light scar beside the lid, or a tab with a groove before it."""
        if self.sheet is None:
            self.sheet = lambda spots: None                        # (`place` asks for it while it is made.)
            rows = self.rings()
            spots = np.concatenate([self.place(np.arange(self.count), way, (1.0, 1.0)) for way in rows.T])
            beyond = np.concatenate([self.end + self.out * self.unit * further for further in (0.04, 0.09)])
            spots = np.concatenate([spots, np.c_[beyond, self.base(beyond)]])
            far = np.linalg.norm(spots[:, :2] - self.start[COLUMNS[0]], axis=1) / self.unit
            # (And by the end of the lids, however near: there it meets skin that stays.)
            ends = np.arange(len(spots)) >= len(spots) - 3 * self.count
            spots = spots[((far > CORNER_SHUT[1]) | ends) & (far < CORNER_SHUT[2])]
            self.sheet = spline(spots[:, :2], spots[:, 2], 1e-3)
        return self.sheet

    def eased(self, points):
        """How far ahead each point of the old skin (n x 3) goes, to lie on that sheet round the lids: wholly at their end, not at all a
        little further out. The kit has creases there, and a new lid that ends on one shows the seam."""
        away = points[:, :2] - self.over.mean(axis=0)
        ends = self.end - self.over.mean(axis=0)
        turn = np.arctan2(ends[:, 1], ends[:, 0])
        order = np.argsort(turn)
        far = np.linalg.norm(away, axis=1) - np.interp(np.arctan2(away[:, 1], away[:, 0]), turn[order], np.linalg.norm(ends, axis=1)[order], period=2 * np.pi)
        much = 1 - smooth(far / (EASED * self.unit))
        step = np.zeros(len(points))
        near = (much > 0) & (points[:, 2] > -0.6 * self.radius)
        step[near] = much[near] * (self.base(points[near, :2]) - points[near, 2])
        # A place far off the sheet is something else: the side of the nose, a strip behind the lid. (Less and less, not all or nothing: of two points side by side one went and one stayed, a pit at the temple.)
        far, most = np.abs(step), 0.03 * self.unit
        return np.where(far < most, step, np.sign(step) * most * np.clip((3 * most - far) / (2 * most), 0, 1))

    def at(self, values, column):
        """A value of the columns (count x ...) at a place between two of them."""
        low = np.floor(column).astype(int)
        part = np.asarray(column - low, float)
        part = part.reshape(part.shape + (1,) * (values.ndim - 1))
        return values[low % self.count] * (1 - part) + values[(low + 1) % self.count] * part

    def meeting(self, aside):
        """How high the two lids meet, at a place across the eye."""
        share = np.linspace(0, 1, 201)
        upper, lower = edge(self.look, self.unit, share, True), edge(self.look, self.unit, share, False)
        return np.interp(aside, upper[:, 0], lower[:, 1] + MEET * (upper[:, 1] - lower[:, 1]))

    def place(self, column, way, shut=(0.0, 0.0), off=0.0):
        """Where a place of the lids stands (m x 3), with the upper and the lower lid `shut` by those shares of their way to the line
        where they meet; `off` further off the skin."""
        column, way = np.asarray(column, float), np.asarray(way, float)
        at = lambda values: self.at(values, column)
        upper = at(self.upper.astype(float))
        closed = np.where(upper > 0.5, shut[0], shut[1])
        start, end, thick, long = at(self.start), at(self.end), at(self.thick), at(self.long)
        flat = start + (end - start) * way[:, None]
        carry = np.clip(1 - way, 0, 1) ** LID_CARRY
        # The upper edge goes a little past the lower one, so that no slit is left between two rows of straight pieces.
        past = np.where(upper > 0.5, 0.006, 0.0) * self.unit * at(self.belly) * np.clip(closed, 0, 1)
        flat[:, 1] += (closed * (self.meeting(start[:, 0]) * (1 + thick / self.radius) - start[:, 1]) - past) * carry
        # Wide open it needs more of that still, for the blink of a wide eye.
        thick = thick + SHUT_OFF * self.unit * (np.clip(closed, 0, 1) + 4 * np.clip(-closed, 0, 0.25)) * at(self.belly) * carry
        aside = (flat ** 2).sum(axis=1)
        shell = lambda more: np.sqrt(np.maximum((self.radius + more) ** 2 - aside, 0.0))
        gone = way * long
        fold, belly = at(self.fold), at(self.belly)
        # From the globe to the face: over the fold in the middle of the lid (wide, it was a trench round the eye, like goggles), at
        # once at the corners, where the ball turns away.
        first, broad = self.look.get("fold_from", 0.55), self.look.get("fold_wide", FOLD_WIDE)
        # (The lower one is always as soft as that: a sharp fold there is a bag under the eye.)
        far = smooth((gone - np.where(upper > 0.5, first, 0.55) * fold) / (np.where(upper > 0.5, broad, FOLD_WIDE) * fold))
        far = far + at(self.low_flat) * (1 - far)
        plate = at(self.plate)
        far = far + (1 - belly) * (1 - plate) * (1 - (1 - np.clip(way, 0, 1)) ** 2 - far)
        far = far + plate * (np.maximum(far, smooth((way - 0.7) / 0.3)) - far)
        # A lid is fuller than the ball it lies on: between its edge and the fold it comes up to the face by a part of what is missing.
        # Shut it has no need of that: it lies over the middle of the ball.
        face = self.base(flat) + at(self.miss) * far
        lying = shell(thick)
        lying = lying + plate * (np.maximum(lying, np.sqrt(np.maximum((self.radius + thick) ** 2 - (start ** 2).sum(axis=1), 0))) - lying)
        end_flat = at(self.end_flat)
        lying = lying + end_flat * np.maximum(np.minimum(np.sqrt(np.maximum((self.radius + thick) ** 2 - (start ** 2).sum(axis=1), 0)), face) - lying, 0)
        # (At its two ends it does not: there the ball turns away under it, and a lid that let go of the face when it shut stood round a pit there, with a light rim like a scar.)
        full = LID_FULL * np.maximum(face - lying, 0) * smooth(gone / fold) * np.clip(1 - closed * smooth(belly / 0.6), 0, 1) * (1 - plate)
        ahead = (1 - far) * (lying + full) + far * face
        # (Where the cheek comes forward again below it, the lower lid does not go back behind its own edge first: a dark pit lay under the middle of the eye.)
        front = np.sqrt(np.maximum((self.radius + thick) ** 2 - (start ** 2).sum(axis=1), 0))
        ahead = ahead + at(self.low_flat) * smooth((at(self.end_ahead) - front) / (0.03 * self.unit)) * np.maximum(front - ahead, 0)
        ahead = ahead - at(self.deep) * np.exp(-((gone - fold) / (0.32 * fold)) ** 2) * (1 - 0.8 * np.clip(closed, 0, 1))
        # The lids as bodies (`roll`: how far the upper and the lower one stand out as a round roll between edge and fold; `socket`: how deep the skin over the fold goes in before it comes up
        # to the bone of the brow).
        roll, socket = self.look.get("roll", (0.0, 0.0)), self.look.get("socket", 0.0)
        open_ = 1 - 0.75 * np.clip(closed, 0, 1)
        along = np.clip(gone / np.maximum(fold, 1e-9), 0, 1)
        ahead = ahead + self.unit * np.where(upper > 0.5, *roll) * belly * open_ * np.sqrt(np.clip(4 * along * (1 - along), 0, 1))
        ahead = ahead - self.unit * np.where(upper > 0.5, socket, 0.0) * belly * open_ * np.sin(np.pi * np.clip((gone - fold) / np.maximum(long - fold, 1e-9), 0, 1)) ** 1.2
        down = np.clip(shut[0], 0, 1)
        beside = np.linalg.norm(flat - self.start[COLUMNS[0]], axis=1) / self.unit
        some = np.flatnonzero(beside < CORNER_SHUT[1]) if down > 0 else ()
        if len(some):
            told = self.corner_sheet()(flat[some])
            if told is not None:
                much = down * smooth((CORNER_SHUT[1] - beside[some]) / (CORNER_SHUT[1] - CORNER_SHUT[0])) * smooth((1 - way[some]) / 0.25)
                ahead[some] += much * (told - ahead[some])
        # Never in the globe; near it by less and less, so no crease is drawn where that rule begins.
        # (Beside the globe there is nothing to keep out of: held at the depth of its middle, the skin at the outer corner of a narrow face stood out as a shelf over the temple.)
        least, soft = shell(OFF_LEAST * self.unit), OFF_SOFT * self.unit
        least = least - 20 * np.maximum(np.sqrt(aside) - self.radius - OFF_LEAST * self.unit, 0)
        ahead = np.maximum(ahead, least) + np.maximum(soft - np.abs(ahead - least), 0) ** 2 / (4 * soft) * (1 - far)
        return np.c_[flat, ahead + off]

    def rim(self, column, off, shut=(0.0, 0.0), out=0.0):
        """A place on the wall of the edge, between the globe and the front of the lid: `off` the globe, and `out` under the lid."""
        column = np.asarray(column, float)
        front = self.place(column, np.zeros(len(column)), shut)
        away = front / np.linalg.norm(front, axis=1, keepdims=True)
        spot = away * np.reshape(self.radius + np.asarray(off, float), (-1, 1))
        # (`wall_in`: at the inner corner the wall goes straight back to the ball and not towards its middle: the white reaches the corner, as seen from the front.)
        back = self.look.get("wall_in", 0.0) * smooth((0.30 - self.at(self.share, column)) / 0.26)
        flat = spot[:, :2] + back[:, None] * (front[:, :2] - spot[:, :2])
        room = (self.radius + np.asarray(off, float)) ** 2 - (flat ** 2).sum(axis=1)
        spot = np.where((back > 0)[:, None], np.c_[flat, np.sqrt(np.maximum(room, 0.0))], spot)
        spot[:, :2] += self.at(self.out, column) * out
        return spot

    def rings(self):
        """Where the rings run on each column: `way`, count x rings, from the edge to the skin that stays."""
        first = np.outer(self.fold, NEAR_FOLD) / self.long[:, None]
        # At a corner the lid is hardly longer than its fold is high: the rings of the fold reached past its end, the others lay back over them, and those folded faces were a dark dash in the light.
        first = first * np.minimum(1, 0.72 / np.maximum(first[:, -1:], 1e-9))
        return np.c_[first, first[:, -1:] + (1 - first[:, -1:]) * np.array(TO_SKIN)]

    def grid(self, shut=(0.0, 0.0)):
        """Every point of the grid (rings x count x 3), from the one hidden under the lid, over the edge, to the skin that stays."""
        column = np.arange(self.count, dtype=float)
        rows = [self.rim(column, -0.045 * self.unit, shut, 0.020 * self.unit), self.rim(column, 0.001 * self.unit, shut)]
        rows += [self.rim(column, 0.55 * self.thick, shut)]
        return np.stack(rows + [self.place(column, way, shut) for way in self.rings().T])


def opening_before(skin, globe, middle, end):
    """How far from `middle` the skin began round the old opening, in each direction of the places `end` (n x 2): the furthest place
    on the way there where the globe still showed. Looked for from outside, so a strip of skin inside the opening is not taken for it."""
    share = np.linspace(1, 0.05, 90)
    spots = middle + (end - middle)[:, None] * share[None, :, None]
    flat = spots.reshape(-1, 2)
    shows = (globe.look(flat)[2] > skin.look(flat)[2] + 1e-5).reshape(len(end), -1)
    first = np.where(shows.any(axis=1), share[shows.argmax(axis=1)], 0.3)
    wide = np.stack([np.roll(first, step) for step in range(-2, 3)])
    first = np.median(wide, axis=0)
    for _ in range(3):
        first = (np.roll(first, 1) + 2 * first + np.roll(first, -1)) / 4
    return first


def taken_from(lids, skin, globe, past=0.06):
    """Where on the old skin each point of the grid takes its moves from, or its place in the map: the numbers of the triangles and the
    shares of their corners (rings x count). The skin from `past` the old edge to the skin that stays is spread over the new one."""
    ways = lids.rings()
    middle = lids.over.mean(axis=0)
    before = opening_before(skin, globe, middle, lids.end)
    which, shares = [], []
    for ring in range(HIDDEN_RINGS + ways.shape[1]):
        way = ways[:, max(0, ring - HIDDEN_RINGS)]
        # The skin next to the old edge is its wall already: a little past it.
        first = np.minimum(before + past * (1 - before if past > 0.1 else 1), 0.9)
        spots = middle + (lids.end - middle) * (first + (1 - first) * way)[:, None]
        found, share, _ = skin.look(spots)
        which.append(found)
        shares.append(share)
    which, shares = np.stack(which), np.stack(shares)
    # A place that met nothing takes what its neighbour further out has.
    for ring in range(len(which) - 2, -1, -1):
        lost = which[ring] < 0
        which[ring][lost], shares[ring][lost] = which[ring + 1][lost], shares[ring + 1][lost]
    return which, shares


# ---- cutting out and sewing in

def inside(polygon, places):
    """Which places (n x 2) lie in a closed polygon."""
    first, second = polygon, np.roll(polygon, -1, axis=0)
    over = (first[None, :, 1] > places[:, None, 1]) != (second[None, :, 1] > places[:, None, 1])
    rise = np.where(np.abs(second[:, 1] - first[:, 1]) < 1e-12, 1e-12, second[:, 1] - first[:, 1])
    cross = first[None, :, 0] + (places[:, None, 1] - first[None, :, 1]) / rise * (second - first)[None, :, 0]
    return ((over & (places[:, None, 0] < cross)).sum(axis=1) % 2).astype(bool)


def reaches(polygon, corners):
    """Which triangles (n x 3 x 2) have any part in a closed polygon: a corner of theirs, a side that crosses its line, or all of it. One
    that is missed stays under the new skin, and the seam is folded over it."""
    first, second = polygon, np.roll(polygon, -1, axis=0)
    out = inside(polygon, corners.reshape(-1, 2)).reshape(-1, 3).any(axis=1)
    turn = lambda a, b, c: (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    ways = []
    for corner in range(3):
        a, b = corners[:, None, corner], corners[:, None, (corner + 1) % 3]
        out |= ((turn(a, b, first) * turn(a, b, second) < 0) & (turn(first, second, a) * turn(first, second, b) < 0)).any(axis=1)
        ways.append(turn(a, b, first[:1])[:, 0] > 0)
    return out | np.equal(*ways[:2]) & np.equal(*ways[1:])


def cut_out(points, triangles, place, end, deep, clear=0.0):
    """Which triangles go: all that reach into the closed line `end` from the front, no further back than `deep`, and what hangs on
    nothing but them (the strips behind the lids). `points` from the middle of the globe, `place` which points are one. `clear`: how far
    outside that line a point must lie to stay: one right beside it left a seam of splinters, and evened later on they folded over."""
    middle = end.mean(axis=0)
    line = middle + (end - middle) * (1.02 + clear / np.linalg.norm(end - middle, axis=1, keepdims=True))
    corners = points[triangles]
    near = (corners[:, :, 2].max(axis=1) > -deep) & (np.abs(corners[:, :, :2] - middle).min(axis=1) < np.ptp(end, axis=0)).all(axis=1)
    gone = np.zeros(len(triangles), bool)
    gone[near] = reaches(line, corners[near][:, :, :2])
    # What is left near the eye with no tie to the rest of the skin: pieces, by the places their triangles share.
    left = np.flatnonzero(~gone)
    label = np.arange(int(place.max()) + 1)
    ends = place[triangles[left]]
    while True:
        low = label[ends].min(axis=1)
        new = label.copy()
        for corner in range(3):
            np.minimum.at(new, ends[:, corner], low)
        new = new[new]
        if (new == label).all():
            break
        label = new
    piece = label[ends[:, 0]]
    size = np.bincount(piece, minlength=len(label))
    around = (np.linalg.norm(corners[left].mean(axis=1), axis=1) < 1.7 * deep)
    # Such a piece goes whole if any of it is near: a scrap of the old socket that reached a little further back stayed, and the new lid was sewn to its edge and not to that of the face.
    near_one = np.bincount(piece, around, minlength=len(label)) > 0
    gone[left[(size[piece] < 600) & near_one[piece]]] = True
    return gone


def border_of(triangles, gone, place):
    """The closed line of points of the skin that stays round what goes, in order. One line for each hole; the longest is given."""
    ways = lambda which: np.concatenate([triangles[which][:, [0, 1]], triangles[which][:, [1, 2]], triangles[which][:, [2, 0]]])
    kept, there = {}, np.zeros(int(place.max()) + 1, bool)
    there[place[triangles[gone]]] = True
    for first, second in ways(~gone & (there[place[triangles]].sum(axis=1) >= 2)):
        kept[place[first], place[second]] = (first, second)
    after = {}
    for first, second in ways(gone):
        # The neighbour that stays runs along the same edge the other way.
        found = kept.get((place[second], place[first]))
        if found:
            after[place[first]] = (place[second], found[1])
    lines = []
    while after:
        start = next(iter(after))
        line, here = [], start
        while here in after:
            here_next, point = after.pop(here)
            line.append(point)
            here = here_next
        if here == start:
            lines.append(line)
    return np.array(max(lines, key=len))


def sewn(ring, line, spots):
    """The triangles between two closed lines round the same middle, `ring` the inner one, each a list of points in order the same way
    round (numbers into `spots`, n x 3), and how many of them are folded back, seen from the front. Of all the ways to lace the two it is
    the one with the fewest of those, none but round a line with a spike, and then the shortest (Fuchs, Kedem and Uselton 1977). Taking
    the nearer point each time left one folded under an eye, and the light showed it as a scratch on the cheek."""
    far = lambda ring, line: np.linalg.norm(spots[ring][:, None] - spots[line][None], axis=2)
    ring, line = np.asarray(ring), np.asarray(line)
    # From the two that are nearest, whose tie crosses nothing, round to them again.
    starts = np.unravel_index(far(ring, line).argmin(), (len(ring), len(line)))
    ring, line = (np.r_[np.roll(part, -start), part[start]] for part, start in zip((ring, line), starts))
    away, a, b = far(ring, line), spots[ring][:, None, :2], spots[line][None, :, :2]
    turn = lambda p, q, r: (q - p)[..., 0] * (r - p)[..., 1] - (q - p)[..., 1] * (r - p)[..., 0]
    way = np.sign(turn(np.zeros(2), a[:-1, 0], a[1:, 0]).sum())
    # What each next face costs, one more point of the ring or one more of the line: its new side, and a metre when it is folded.
    more = away[1:] + (way * turn(a[:-1], a[1:], b) >= 0), away[:, 1:] + (way * turn(a, b[:, 1:], b[:, :-1]) >= 0)
    best, by_ring = np.full(away.shape, np.inf), np.zeros(away.shape, bool)
    best[0, 0] = 0
    for one, two in np.ndindex(*away.shape):
        if one and best[one - 1, two] + more[0][one - 1, two] < best[one, two]:
            best[one, two], by_ring[one, two] = best[one - 1, two] + more[0][one - 1, two], True
        if two and best[one, two - 1] + more[1][one, two - 1] < best[one, two]:
            best[one, two], by_ring[one, two] = best[one, two - 1] + more[1][one, two - 1], False
    faces, one, two = [], len(ring) - 1, len(line) - 1
    while one or two:
        if by_ring[one, two]:
            faces.append((ring[one - 1], ring[one], line[two]))
            one -= 1
        else:
            faces.append((ring[one], line[two], line[two - 1]))
            two -= 1
    faces = np.array(faces[::-1])
    return faces, int((way * turn(*(spots[faces[:, corner], :2] for corner in range(3))) >= 0).sum())


# ---- the globe and its map

def map_rings(look, unit, radius):
    """Where a ring of the globe lies in the map of its eye: angles away from the gaze, and how far from the middle each is (1 the edge)."""
    return np.array((0, np.arcsin(look["iris"] * unit / radius), np.radians(70), np.pi)), np.array((0, 2 * IRIS_UV, 0.74, 0.98))


def globe(radius, side, high=0.0, rings=(np.radians((0, 29, 70, 180)), np.array((0, 2 * IRIS_UV, 0.74, 0.98))), inward=GAZE_IN):
    """A ball of `radius` round the origin with the gaze at its pole, `high` over its middle and `inward` (degrees) towards the nose, `side` -1 for the character's right eye:
    points in the world's axes, faces, and the place of each corner in the map of that eye (0..1; `rings` as `map_rings` gives them)."""
    inward = np.radians(inward)
    to = np.array([-side * np.sin(inward), -np.cos(inward), high / radius])
    to /= np.linalg.norm(to)
    right = np.cross((0.0, 0.0, 1.0), to)
    right /= np.linalg.norm(right)
    up = np.cross(to, right)
    up = up if up[2] > 0 else -up
    turn = 2 * np.pi * np.arange(GLOBE_TURNS) / GLOBE_TURNS
    points, spots = [to], [(0.0, 0.0)]
    # One ring runs where the iris ends, so that its edge is where the map has it.
    angles = np.array(GLOBE_RINGS)
    angles[np.abs(angles - rings[0][1]).argmin()] = rings[0][1]
    for angle in angles:
        points += list(np.cos(angle) * to + np.sin(angle) * (np.cos(turn)[:, None] * right + np.sin(turn)[:, None] * up))
        far = np.interp(angle, *rings)
        spots += list(np.stack([far * np.cos(turn), far * np.sin(turn)], axis=1))
    points.append(-to)
    points = radius * np.array(points)
    faces, corners = [], []
    for step in range(GLOBE_TURNS):
        on = (step + 1) % GLOBE_TURNS
        rows = [(0, 1 + step, 1 + on)]
        for ring in range(len(GLOBE_RINGS) - 1):
            low, high = 1 + ring * GLOBE_TURNS, 1 + (ring + 1) * GLOBE_TURNS
            rows.append((low + step, high + step, high + on, low + on))
        last = 1 + (len(GLOBE_RINGS) - 1) * GLOBE_TURNS
        rows.append((last + step, len(points) - 1, last + on))
        for face in rows:
            faces.append(face)
            edge_of_disc = (np.array(spots[last + step]) + spots[last + on]) / 2 * 1.01
            corners += [spots[point] if point < len(points) - 1 else tuple(edge_of_disc) for point in face]
    corners = 0.5 + 0.5 * np.array(corners)
    normal = np.cross(points[faces[1][1]] - points[faces[1][0]], points[faces[1][2]] - points[faces[1][0]])
    if normal @ points[faces[1][0]] < 0:
        order, start = [], 0
        for number, face in enumerate(faces):
            order += list(range(start + len(face) - 1, start - 1, -1))
            start += len(face)
            faces[number] = face[::-1]
        corners = corners[order]
    return points, faces, corners


def eye_map(look, unit, radius, colour, side):
    """The map of one globe (MAP_PX rows from the bottom x as many columns x 3, sRGB 0..1), `side` -1 for the character's right eye: the
    white, a little darker away from the light and under the upper lid; the iris with a dark rim, lighter at its foot; the pupil; and
    two small lights, on the same sides in both eyes as a window and the ground make them."""
    axis = (np.arange(MAP_PX) + 0.5) / MAP_PX * 2 - 1
    across, up = np.meshgrid(axis, axis)
    far, turn = np.hypot(across, up), np.arctan2(up, across)
    turns, places = map_rings(look, unit, radius)
    angle = np.interp(far, places, turns)
    iris = np.arcsin(look["iris"] * unit / radius)
    share = angle / iris
    pixel = np.gradient(angle, axis=1).__abs__().max() / iris * 0.8
    step = lambda edge_at, value, wide=1.0: smooth((value - edge_at) / (2 * pixel * wide) + 0.5)
    x, y = share * np.cos(turn), share * np.sin(turn)
    # `glow`: how much lighter the iris is at its foot; `pupil_soft`: how far its dark reaches beyond the pupil. Both small: a plain brown ring with clear edges.
    glow, soft_pupil = look.get("glow", 0.62), look.get("pupil_soft", 0.12)
    tone = np.array(colour) * (1.0 + glow * smooth((0.25 - y) / 1.1) - 0.29 * glow * smooth((y - 0.1) / 0.9))[..., None]
    waves = sum(np.sin(turn * count + phase) for count, phase in ((29, 0.4), (47, 2.1), (71, 4.0))) / 3
    tone = tone * (1 + look.get("fibres", 0.05) * waves * smooth((share - look["pupil"]) * 4))[..., None]
    # `ring`: how dark the rim of the iris is, from where on (shares of the iris), and where it is all of that.
    ring, begins, *ends = look.get("ring", (1.0, 0.84))
    rim = ring * smooth((share - begins) / ((ends[0] if ends else max(0.93, begins + 0.06)) - begins))[..., None]
    tone = tone * (1 - rim) + LIMBUS * rim
    near = smooth((look["pupil"] + soft_pupil - share) / soft_pupil)[..., None]
    tone = tone * (1 - 0.45 * near)
    pupil = (1 - step(look["pupil"], share, 0.7))[..., None]
    tone = tone * (1 - pupil) + PUPIL * pupil
    white = WHITE * (1 - look.get("white_round", 0.16) * smooth((angle - 1.15 * iris) / np.radians(34)))[..., None]
    edge_of_iris = (1 - step(1.0, share, 0.7))[..., None]
    eye = white * (1 - edge_of_iris) + tone * edge_of_iris
    # Where a spot of the map is when the eye looks ahead: away from the nose and up, in metres.
    aside = side * radius * np.sin(angle) * np.cos(turn) - radius * np.sin(np.radians(look.get("gaze_in", GAZE_IN)))
    high = radius * np.sin(angle) * np.sin(turn) + look["gaze"] * unit
    line = edge(look, unit, np.linspace(0, 1, 200), True)
    under = np.interp(aside, line[:, 0], line[:, 1]) - high
    # Strong at the lid and gone a little under it. What the lid hides is seen when the eye turns, and is then a lighter, even shade:
    # a dark stripe on the white would go about with the iris.
    beside = np.maximum(np.maximum(line[0, 0] - aside, aside - line[-1, 0]), 0)
    dark = look.get("lid_shade", LID_SHADE)
    shade = np.where(under > 0, dark * np.exp(-(under + beside) / (0.040 * unit)), 0.5 * dark * (1 + np.exp(np.minimum(under, 0) / (0.030 * unit))) * np.exp(-beside / (0.040 * unit)))
    # A shadow on skin and eye is a little warm: it takes more of the blue than of the red.
    mine = eye * (1 - shade[..., None] * np.array((0.92, 1.0, 1.04)))
    # Under the lid's edge as it is drawn, or the lid would cut the light in two.
    for wide, across, over, much in ((0.125, -0.36, 0.30, 1.0), (0.060, 0.36, -0.42, 0.55))[:look.get("lights", 2)]:
        light = much * (1 - step(wide, np.hypot(x - across, y - over), 1.5))[..., None]
        mine = mine * (1 - light) + 0.985 * light
    return np.clip(mine, 0, 1)


# ---- eyebrows and lashes

def through(stops, share):
    """A smooth line through places (k x n) at `share` (0..1) of the way: Catmull and Rom's, its ends held."""
    stops = np.asarray(stops, float)
    stops = stops.reshape(len(stops), -1)
    held = np.concatenate([2 * stops[:1] - stops[1:2], stops, 2 * stops[-1:] - stops[-2:-1]])
    at = np.clip(share, 0, 1) * (len(stops) - 1)
    low = np.minimum(at.astype(int), len(stops) - 2)
    part = (at - low)[:, None]
    a, b, c, d = (held[low + step] for step in range(4))
    return 0.5 * (2 * b + (c - a) * part + (2 * a - 5 * b + 4 * c - d) * part ** 2 + (3 * b - a - 3 * c + d) * part ** 3)


def brow_plan(look, unit):
    """The eyebrow seen from the front, from the globe of its eye: BROW_ALONG x BROW_ACROSS places (aside, up), how far each stands off the
    skin, and its place in the map (0..1)."""
    share = np.linspace(0, 1, BROW_ALONG) ** 1.35
    line = through(look["brow"], share) * unit
    tall = through(np.array(look["brow_tall"])[:, None], share)[:, 0] * unit
    # The inner end is round, the outer one a point.
    head = np.clip(share / look.get("brow_head", BROW_HEAD), 0, 1)
    tall = tall * np.sqrt(head * (2 - head))
    tall = np.maximum(tall, 0.0015 * unit)
    along = np.gradient(line, share, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    across = np.stack([-along[:, 1], along[:, 0]], axis=1)
    spread = np.linspace(-0.5, 0.5, BROW_ACROSS)
    spots = line[:, None] + across[:, None] * (spread[None, :] * tall[:, None])[..., None]
    spots[..., 0] -= 0.5 * unit
    off = look.get("brow_off", 0.0025) * unit + (1 - (2 * spread[None, :]) ** 2) * look.get("brow_round", 0.16) * tall[:, None]
    uv = np.stack(np.broadcast_arrays(0.03 + 0.94 * share[:, None], 0.36 + 0.60 * (spread[None, :] + 0.5)), axis=-1)
    return spots, off, uv


def brow_map(colour, lash, skin=None, soft=0.0, card=False):
    """The map of the eyebrows (rows from the bottom x columns x 3): fine hairs along the upper part, the plain dark of the lashes
    along the foot. With the tone of the `skin` they lie on they end in it hair by hair, over the share `soft` of their height, and not in a cut edge.
    With a `card` the map has a fourth number, how much of a place is seen: so the brows end in any skin, and along the foot lie the two rows of lashes (`lash_picture`)."""
    tall, wide = CARD_PX if card else BROW_PX
    x, y = np.meshgrid((np.arange(wide) + 0.5) / wide, (np.arange(tall) + 0.5) / tall)
    lean = x * 46 + (y - 0.66) * 9
    chance = np.random.default_rng(5)
    hairs = sum(np.sin((lean * step + y * turn) * 2 * np.pi + phase) for step, turn, phase in zip((0.7, 1.3, 2.1), (5, 9, 14), chance.uniform(0, 6.28, 3))) / 3
    # Lighter where it begins, by the nose: an eyebrow has fewer hairs there.
    # (A white one is as light as it can be already.)
    fair = np.clip((np.mean(colour) - 0.35) / 0.35, 0, 1)
    out = np.array(colour) * (1 + 0.13 * (1 - 0.6 * fair) * hairs + 0.30 * (1 - fair) * (1 - smooth((x - 0.02) / 0.26)))[..., None]
    much = np.ones(x.shape)
    if soft and (skin is not None or card):
        across, fine = (y - 0.36) / 0.60, sum(np.sin((lean * step + y * 3) * 2 * np.pi + phase) for step, phase in ((2.3, 0.4), (3.7, 2.0), (5.9, 4.4))) / 3
        rim = np.minimum(across, 1 - across) / soft
        much = smooth(np.clip(rim + 0.45 * fine * np.clip(1.6 - rim, 0, 1), 0, 1)) * smooth((x - 0.015 + 0.010 * fine) / 0.045) * (1 - 0.7 * smooth((x - 0.72) / 0.25))
        out = out if card else np.asarray(skin) + much[..., None] * (out - np.asarray(skin))
    foot = y < (0.31 if card else 0.28)
    out[foot] = lash
    if not card:
        return np.clip(out, 0, 1)
    much[foot] = 0
    for low, rows in enumerate(CARD_ROWS):
        first, last = (int(round(row * tall)) for row in rows)
        much[first:last] = lash_picture(last - first, wide, low)
    return np.clip(np.concatenate([out, much[..., None]], axis=2), 0, 1)


def found_on(lids, spots, columns=(14.0, 27.0), ways=(0.0, 0.9)):
    """Which place of the open lids (column, way) stands at each of those places seen from the front (n x 2): the nearest of a fine net."""
    column, way = (part.ravel() for part in np.meshgrid(np.arange(*columns, 0.06), np.arange(*ways, 0.004)))
    net = lids.at(lids.start, column) + (lids.at(lids.end, column) - lids.at(lids.start, column)) * way[:, None]
    near = np.linalg.norm(net[None] - np.asarray(spots)[:, None], axis=2).argmin(axis=1)
    return column[near], way[near]


def lash_tall(lids, share):
    """How tall the line of the lashes is at `share` of its way from the inner corner: it grows from a hair."""
    first, most = (value * lids.unit for value in lids.look["lash"][:2])
    return (first + (most - first) * smooth(share / 0.8)) * np.sqrt(np.clip(share / 0.12, 0.05, 1))


def lash_plan(lids):
    """The line of the lashes, in the places of the lids: column and way of its lower and of its upper side, and which of its places are
    on the edge of the lid (the rest are past the corner). From the inner corner it grows, and ends in a point: at the outer corner,
    or past it, a little up."""
    past = lids.look["lash"][2] * lids.unit
    share = np.linspace(0, 1, 28)
    column = np.linspace(0.7, COLUMNS[0], 28)
    tall = lash_tall(lids, share)
    long = lids.at(lids.long, column)
    if not past:
        return (column, 0 * column), (column, tall * np.clip((1 - share) / 0.22, 0.03, 1) ** 0.7 / long), np.ones(len(column), bool)
    corner, on = lids.start[COLUMNS[0]], lids.at(lids.share, column) < 0.88
    tip = corner + past * np.array(LASH_WAY)
    # The upper side leaves the lid before its corner and runs to the tip in a hollow curve, the lower one straight from the corner.
    before, leave = (lids.at(lids.start, column[on]) + lids.at(lids.out, column[on]) * tall[on][:, None])[-2:]
    turn = 0.75 * (leave + (leave - before) / np.linalg.norm(leave - before) * 0.5 * np.linalg.norm(tip - leave)) + 0.25 * (corner + 0.3 * (tip - corner))
    curve = lambda part: ((1 - part) ** 2)[:, None] * leave + (2 * part * (1 - part))[:, None] * turn + (part ** 2)[:, None] * tip
    rest, more = int((~on).sum()), 9
    part = np.linspace(0, 1, rest + more + 1)[1:]
    high_column, high_way = found_on(lids, curve(part))
    low_column, low_way = found_on(lids, corner + (tip - corner) * np.linspace(0, 1, more + 1)[1:, None])
    return ((np.r_[column, low_column], np.r_[0 * column, low_way]), (np.r_[column[on], high_column], np.r_[(tall / long)[on], high_way]),
            np.r_[np.ones(len(column), bool), np.zeros(more, bool)])


def lash_down(lids, lower, shut):
    """The upper side of the line of the lashes over its `lower` one (n x 3) on a lid that is down. There the edge runs level into the
    corner, and what was drawn beside it on the open eye would fold over itself: it is drawn anew, square to the edge, down to a point."""
    flat = lower[:, :2]
    long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(flat, axis=0), axis=1))]
    on = lambda far: np.stack([np.interp(far, long, flat[:, axis]) for axis in (0, 1)], axis=1)
    along = on(long + 0.04 * long[-1]) - on(long - 0.04 * long[-1])
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    share = long / long[-1]
    tall = lash_tall(lids, share) * (1 - 0.92 * np.clip((share - 0.6) / 0.4, 0, 1) ** 2.5)
    spots = flat + np.stack([-along[:, 1], along[:, 0]], axis=1) * tall[:, None]
    column, way = (part.ravel() for part in np.meshgrid(np.arange(0, COLUMNS[0] + 3, 0.15), np.arange(0, 0.8, 0.01)))
    net = lids.place(column, way, shut)
    near = np.linalg.norm(net[None, :, :2] - spots[:, None], axis=2).argmin(axis=1)
    # Past the corner it lies a little higher: on the way there a lid that turns would come over it.
    return np.c_[spots, net[near, 2] + 0.008 * lids.unit * smooth((share - 0.5) / 0.3)]


def lash(lids, shut=(0.0, 0.0)):
    """The points of the line of the lashes (places along x 4 x 3) with the lids shut so far: from the wall of the edge, over it, to
    where it ends on the lid."""
    low, high, on = lids.line
    # The skin next to the edge is drawn out as the lid comes down; the line on it is not.
    edge_at = lambda state: lids.place(high[0], 0 * high[0], state)
    tight = np.where(on, 1 / (1 + LID_CARRY * np.linalg.norm(edge_at(shut) - edge_at((0.0, 0.0)), axis=1) / lids.at(lids.long, high[0])), 1.0)
    upper = high[0], high[1] * tight
    lower, top = (lids.place(*side, shut) for side in (low, upper))
    middle = lids.place((low[0] + high[0]) / 2, (low[1] + upper[1]) / 2, shut)
    if shut[0] > 0:
        down = lash_down(lids, lower, shut)
        top, middle = top + (down - top) * min(shut[0], 1), middle + ((lower + down) / 2 - middle) * min(shut[0], 1)
    look_wall = lids.look.get("wall", 0.80)                    # how much of that wall is dark
    # Down the wall of the edge too it begins as a hair: seen from the side a whole wall is a black bar.
    deep = 0.9 - look_wall * smooth(lids.at(lids.share, low[0]) / 0.20)
    wall = np.where(on[:, None], lids.rim(low[0], deep * lids.at(lids.thick, low[0]), shut, -0.003 * lids.unit), lower - (0, 0, 0.002 * lids.unit))
    # (A line of no height does not stand off the lid either: it was seen as a hard black thread along the eye.)
    stands = min(1.0, max(lids.look["lash"]) / 0.005)
    raised = lambda spots, off: spots + spots / np.linalg.norm(spots, axis=1, keepdims=True) * off * stands * lids.unit
    return np.stack([wall, raised(lower, 0.005), raised(middle, 0.007), raised(top, -0.001)], axis=1)


def grown(lids, shut, low, share, size, turned, t, bent):
    """The way of lashes from their roots to their tips (how many x len(t) x 3), and where each leans (n x 2): on the upper lid, or the lower one, at `share` of it from the inner corner, `size` long,
    `turned` aside (radians); `t` are places on the way (0 to 1), `bent` how much the tips turn up (down, below)."""
    unit, down = lids.unit, np.clip(shut[0], 0, 1)
    column = COLUMNS[0] + COLUMNS[1] * np.arccos(1 - 2 * (1 - share)) / np.pi if low else COLUMNS[0] * np.arccos(1 - 2 * share) / np.pi
    root = lids.rim(column, 0.96 * lids.at(lids.thick, column), shut, -0.001 * unit)
    way = np.stack([np.sin(turned), -np.cos(turned) if low else np.cos(turned) * (1 - 1.5 * down)], axis=1)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    # It leaves the lid ahead and is bent up (down, below) on its way.
    side = (0.75 * t + 0.25 * t * t)[None, :, None] * way[:, None]
    ahead = np.broadcast_to((0.62 * t - 0.34 * t * t)[None, :, None], side.shape[:2] + (1,))
    line = root[:, None] + size[:, None, None] * np.concatenate([side, ahead], axis=2)
    line[..., 1] += (-bent if low else bent * (1 - 1.6 * down)) * size[:, None] * t * t * np.abs(np.sin(turned))[:, None]
    # Beside the eye it lies on the skin, never under it.
    flat = line.reshape(-1, 3)
    line[..., 2] = np.maximum(line[..., 2], lids.base(flat[:, :2]).reshape(line.shape[:2]) + 0.006 * unit * t)
    return line, way


def cards(lids, shut=(0.0, 0.0)):
    """The lashes as one strip for each lid that has some (strips x CARD_ALONG x CARD_ACROSS x 3): from the edge of the lid to the tips. The hairs themselves are in the picture (`lash_picture`). In the
    look, `card`: for the upper lid and for the lower one how long at the inner corner, in the middle and at the outer corner (eye distances), and over which part of the lid; nothing for no lashes."""
    out, t = [], np.linspace(0, 1, CARD_ACROSS)
    for low, told in enumerate(lids.look["card"]):
        if told:
            share = np.clip(np.linspace(*told[3:5], CARD_ALONG), 0.004, 0.996)
            out.append(grown(lids, shut, low, share, np.interp(share, (0, 0.5, 1), told[:3]) * lids.unit, np.radians(np.interp(share, *FRINGE_TURN[low])), t, 0.34 if not low else 0.16)[0])
    return np.stack(out)


def lash_picture(tall, wide, low):
    """How much of each place of a strip of lashes is hair (rows from the root to the tips x columns from the inner corner to the outer one, 0 to 1): fine hairs in small bunches, no two alike, dark and
    close at the root, thin and faint at the tips, and among the long ones as many short ones."""
    chance, out = np.random.default_rng(23 + low), np.zeros((tall, wide))
    many, bunches = (230, 46) if not low else (104, 30)
    middles = (np.arange(bunches) + 0.5 + 0.30 * chance.uniform(-1, 1, bunches)) / bunches
    reach = 1 + 0.22 * chance.uniform(-1, 0.3, bunches)
    roots = np.sort((np.arange(many) + 0.5 + 0.45 * chance.uniform(-1, 1, many)) / many)
    mine = np.abs(roots[:, None] - middles).argmin(axis=1)
    short = np.arange(many) % 5 < 3
    long = np.where(short, chance.uniform(0.28, 0.55, many), chance.uniform(0.74, 0.98, many) * reach[mine])
    # To the middle of its bunch by the tip, and a little back from it: a bent hair and not a stroke.
    drawn = (middles[mine] - roots) * np.where(short, 0.20, 0.85) + chance.normal(0.006, 0.0040, many)
    bent = chance.normal(0.005, 0.0030, many)
    rows, columns = (np.arange(tall) + 0.5) / tall, np.arange(wide) + 0.5
    for root, size, way, bend, faint in zip(roots, long, drawn, bent, np.where(short, 0.75, 1.0)):
        t = rows / size
        here = np.flatnonzero(t < 1)
        t = t[here]
        at = (root + way * t ** 1.4 + bend * np.sin(np.pi * t)) * wide
        half = (1.6 if low else 1.4) * (1 - t) ** 0.8 + 0.32
        cover = np.clip(half[:, None] + 0.5 - np.abs(columns[None] - at[:, None]), 0, 1) * (faint * (0.95 - 0.50 * t ** 1.3))[:, None]
        out[here] = 1 - (1 - out[here]) * (1 - cover)
    # At the two ends of the lid the row thins out.
    ends = smooth(columns / wide / 0.05) * smooth((1 - columns / wide) / 0.02)
    return out * ends[None]


def fringe(lids, shut=(0.0, 0.0)):
    """Fine lashes, many and uneven (how many x FRINGE_ALONG x 2 x 3), each a narrow leaf that stands off the edge, bends and ends in a point: the upper ones lean to the nose at the inner corner,
    stand up over the middle of the eye and lie aside at the outer corner, the lower ones hang and turn aside the same way. In the look, `fringe`: for the upper lid and for the lower one how many,
    how long at the inner corner, in the middle and at the outer corner, how broad at the root (eye distances), and over which part of the lid (shares from the inner corner)."""
    unit, out = lids.unit, []
    t = np.linspace(0, 1, FRINGE_ALONG)
    for low, (many, *long, broad, first, last) in enumerate(lids.look["fringe"]):
        many = int(many)
        if not many:
            continue
        # Chance, the same for everybody and every key.
        chance = np.random.default_rng(11 + low)
        share = np.clip(first + (last - first) * (np.arange(many) + 0.5 + 0.30 * chance.uniform(-1, 1, many)) / many, 0.004, 0.996)
        size = np.interp(share, (0, 0.5, 1), long) * (1 + 0.24 * chance.uniform(-1, 1, many)) * unit
        turned = np.radians(np.interp(share, *FRINGE_TURN[low]) + chance.normal(0, 7, many))
        line, way = grown(lids, shut, low, share, size, turned, t, 0.16 if not low else 0.08)
        across = np.stack([-way[:, 1], way[:, 0], 0 * way[:, 0]], axis=1)[:, None]
        wide = 0.5 * broad * unit * (1 - t) ** 0.7 + 0.0002 * unit
        out.append(line[:, :, None] + across[:, None] * (wide[:, None] * np.array((-1.0, 1.0)))[None, ..., None])
    return np.concatenate(out) if out else np.zeros((0, FRINGE_ALONG, 2, 3))


def lashes(lids, shut=(0.0, 0.0)):
    """Single lashes (how many x LASH_ALONG x 3 x 3; as `cards` or `fringe` where the look tells one): a few short ones at the outer end of the upper lid and finer ones at its inner corner, each a leaf that leaves the edge, bends up and ends in a
    point. In the look: `lashes`, how many outside, how long, how broad at the root, and the same three for those inside (eye distances); if there are three more, for those all along between them, and
    three for the lower lid."""
    if lids.look.get("card"):
        return cards(lids, shut)
    if lids.look.get("fringe"):
        return fringe(lids, shut)
    told, out, unit = lids.look.get("lashes"), [], lids.unit
    if not told:
        return np.zeros((0, LASH_ALONG, 3, 3))
    down = np.clip(shut[0], 0, 1)
    for number in range(int(told[9]) if len(told) > 9 else 0):
        # The lower ones: from the outer third of the lid on they stand down and out, ever longer.
        part = (number + 0.5) / told[9]
        column = np.array([COLUMNS[0] + COLUMNS[1] * np.arccos(1 - 2 * (0.03 + 0.72 * (1 - part))) / np.pi])
        root = lids.rim(column, 0.92 * lids.at(lids.thick, column), shut, -0.002 * unit)[0]
        way = lids.at(lids.out, column)[0] * (1, 0.8) + np.array((0.75 * part - 0.1, -0.25))
        way = way / np.linalg.norm(way)
        t = np.linspace(0, 1, LASH_ALONG)
        line = root + told[10] * (0.55 + 0.45 * part) * unit * (np.outer(t, (*way, 0.45)) + np.outer(t * t, (0.10, 0.10, -0.25)))
        across = np.array((-way[1], way[0], 0))
        wide = 0.5 * told[11] * unit * (1 - t) ** 0.75 + 0.0004 * unit
        out.append(line[:, None] + across * (wide[:, None] * np.linspace(-1, 1, 3))[..., None])
    # (Not right at the corner: the last one came out of the skin beside it as a dash of its own.)
    groups = [(told[:3], 0.76, 0.945 if len(told) > 6 else 0.992, False), (told[3:6], 0.035, 0.15, True)] + ([(told[6:9], 0.17, 0.75, None)] if len(told) > 6 else [])
    for (many, long, broad), first, last, inside in groups:
        for number in range(int(many)):
            part = number / max(many - 1, 1)
            share = first + (last - first) * part
            column = np.array([COLUMNS[0] * np.arccos(1 - 2 * share) / np.pi])
            root = lids.rim(column, 0.92 * lids.at(lids.thick, column), shut, -0.002 * unit)[0]
            way = lids.at(lids.out, column)[0]
            way = 0.55 * way + (np.array(LASH_WAY) * (0.9 + 0.5 * part) if inside is False else np.array((-0.45, 0.2)) if inside else np.array((-0.25 + 0.95 * part, 0.45)))
            way = way / np.linalg.norm(way) * (1, 1 - 1.55 * down)
            mine = long * (0.55 + 0.45 * part ** 0.7 if inside is False else 0.8 if inside else 0.80 + 0.20 * (number % 2) - 0.12 * (number % 3 == 1)) * unit
            t = np.linspace(0, 1, LASH_ALONG)
            line = root + mine * (np.outer(t, (*way, 0.55)) + np.outer(t * t, (0.02, 0.34 * (1 - 0.5 * down), -0.30)))
            # Beside the eye it lies on the skin, never under it: its end came out of the temple as a dash of its own.
            line[:, 2] = np.maximum(line[:, 2], lids.base(line[:, :2]) + 0.006 * unit * t) if inside is not True else line[:, 2]
            across = np.array((-way[1], way[0], 0)) / max(np.hypot(*way), 1e-9)
            wide = 0.5 * broad * unit * (1 - t) ** 0.75 + 0.0004 * unit
            out.append(line[:, None] + across * (wide[:, None] * np.linspace(-1, 1, 3))[..., None] + np.array((0, 0, 0.25 * broad * unit)) * (np.array((0, 1, 0)) * (1 - t)[:, None])[..., None])
    return np.array(out).reshape(-1, LASH_ALONG, 3, 3)


def lashes_step(eye, name):
    """What a shape key does to the single lashes, as `Eye.lash_step`."""
    rest, own = lashes(eye.lids), eye.moved_by(name)
    if not len(rest):
        return rest
    if own is not None:
        return eye.outward(lashes(eye.lids, own) - rest, step=True)
    # They go with the place of the edge they stand on.
    edge_ = eye.outward(eye.grid[HIDDEN_RINGS])
    if eye.look.get("card"):
        near = np.linalg.norm(eye.outward(rest)[:, :, 0][:, :, None] - edge_, axis=3).argmin(axis=2)
        return np.broadcast_to(eye.steps[name][HIDDEN_RINGS][near][:, :, None], rest.shape)
    near = np.linalg.norm(eye.outward(rest)[:, 0].mean(axis=1)[:, None] - edge_[None], axis=2).argmin(axis=1)
    return np.broadcast_to(eye.steps[name][HIDDEN_RINGS][near][:, None, None], rest.shape)


# ---- on the character

def eye_colour(pixels):
    """The colour of the iris in a map of the cast (rows x columns x 3 or more): the middle one of what is neither the white nor the pupil.
    With no map, or no iris in it, the brown most of the cast has."""
    flat = np.zeros((0, 3)) if pixels is None else np.asarray(pixels, float).reshape(-1, np.shape(pixels)[2])[:, :3]
    high = flat.max(axis=1, initial=0.0)
    found = flat[(high > 0.14) & (high < 0.75)]
    return np.median(found, axis=0) if len(found) > 50 else np.array((0.316, 0.200, 0.160))


def hair_colour(pixels):
    """The colour of an eyebrow in a map of the cast (rows x columns x 4): the middle one of its solid parts; a brown with no map."""
    solid = np.zeros((0, 3)) if pixels is None else pixels[pixels[:, :, 3] > 0.75][:, :3]
    return np.median(solid, axis=0) if len(solid) else np.array((0.40, 0.31, 0.25))


def browner(colour, hue=22.0):
    """A brown no yellower than that hue: made darker, the brown of the old eyebrows is olive next to the pink of the skin. Grey stays grey."""
    red, green, blue = colour
    return np.array((red, min(green, blue + max(red - blue, 0) * hue / 60), blue)) if red >= green >= blue else np.asarray(colour)


def brow_tone(colour, old=False):
    """The colour an eyebrow is drawn in: a good deal darker than the old one. But the grey ones of an old face stay as light as they are:
    dark ones under grey hair would be another man's."""
    return browner(colour) * (1.0 if old and np.ptp(colour) < 0.24 * np.max(colour) else 0.55)


def map_of(scene, obj):
    """The map of a part, or None when its material is one plain colour."""
    return scene.read_map(obj) if scene.image(obj) else None


def looked(points, name, side, much=1.0):
    """What a key of the gaze (eyeLookInLeft...) does to the points of a globe round the origin, in the world's axes: a turn of LOOK_FULL about
    its own middle, `much` of it. None for a key that is no gaze of the eye of that `side`."""
    way = name.removeprefix("eyeLook").removesuffix("Left" if side > 0 else "Right")
    if way not in LOOKS or name != f"eyeLook{way}{'Left' if side > 0 else 'Right'}":
        return None
    aside, up = np.multiply(LOOKS[way], much * LOOK_FULL)
    if aside:
        turn = side * aside
        spin = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    else:
        spin = np.array([[1, 0, 0], [0, np.cos(up), np.sin(up)], [0, -np.sin(up), np.cos(up)]])
    return points @ spin.T - points


class Eye:
    """One eye of a character: what it was, and what is laid in its place. World in, world out."""

    def __init__(self, look, unit, side, ball, points, triangles, place, globe_points, globe_triangles):
        self.side, self.look, self.unit = side, look, unit
        centre, was = ball
        self.radius = look["ball"] * unit
        # A smaller globe comes forward by half of what it lost: its front stays near the lids and its corners go back with the face.
        self.centre = np.asarray(centre, float) - (0.0, 0.5 * (was - self.radius) + look["ahead"] * unit, 0.0)
        self.triangles, self.steps = triangles, {}
        mine = self.inward(points)
        near = (np.linalg.norm(mine[triangles].mean(axis=1), axis=1) < 3.4 * self.radius) & (mine[triangles][:, :, 2].max(axis=1) > -self.radius)
        self.number = np.flatnonzero(near)
        ball_before = Front(self.inward(globe_points), globe_triangles)
        self.lids = Lids(look, unit, self.radius, Front(mine, triangles[near]))
        touched = np.unique(triangles[near])
        self.ease = np.zeros(len(points))
        self.ease[touched] = self.lids.eased(mine[touched])
        mine[:, 2] += self.ease
        skin = Front(mine, triangles[near])
        self.lids.meet(skin)
        self.which, self.shares = taken_from(self.lids, skin, ball_before)
        self.painted, self.parts = taken_from(self.lids, skin, ball_before, PLAIN_SKIN)
        self.which, self.painted = self.number[self.which], self.number[self.painted]
        self.gone = cut_out(mine, triangles, place, self.lids.end, was, look.get("seam_clear", 0.0) * unit)
        self.line = border_of(triangles, self.gone, place)
        self.grid = self.lids.grid()
        self.mine = mine
        last, line = self.grid[-1], mine[self.line]
        turn = lambda spots: np.sum(spots[:, 0] * np.roll(spots[:, 1], -1) - np.roll(spots[:, 0], -1) * spots[:, 1])
        order = np.arange(len(line)) if turn(line) * turn(last) > 0 else np.arange(len(line))[::-1]
        self.seam, self.folded = sewn(range(len(last)), len(last) + order, np.concatenate([last, line]))

    def inward(self, points):
        """World points as (aside, up, ahead) from the middle of the globe."""
        away = np.asarray(points, float) - self.centre
        return np.stack([self.side * away[..., 0], away[..., 2], -away[..., 1]], axis=-1)

    def outward(self, places, step=False):
        """The other way round; `step` for moves, which have no place."""
        places = np.asarray(places, float)
        out = np.stack([self.side * places[..., 0], -places[..., 2], places[..., 1]], axis=-1)
        return out if step else out + self.centre

    def moved_by(self, name):
        """What a shape key that is the lids' own does to them, as shares (upper, lower) of their way; None for the others."""
        base = name.removesuffix("Left" if self.side > 0 else "Right")
        return LID_KEYS.get(base) if base != name else None

    def carried(self, moves):
        """What a move of the old skin (n x 3) does to each point of the grid (rings x count x 3)."""
        return (moves[self.triangles[self.which]] * self.shares[..., None]).sum(axis=2)

    def step(self, name, moves):
        """What a shape key does to the grid (rings x count x 3, in the world), `moves` being what it did to the old skin."""
        old, own = self.carried(moves), self.moved_by(name)
        if own is not None:
            way = np.concatenate([np.zeros((HIDDEN_RINGS, self.lids.count)), self.lids.rings().T])
            old = self.outward(self.lids.grid(own) - self.grid, step=True) + old * smooth(way)[..., None]
        self.steps[name] = old
        return old

    def lash_step(self, name):
        """What a shape key does to the line of the lashes, after `step`: the lids' own keys draw it anew, the others take it along with the edge."""
        own = self.moved_by(name)
        if own is not None:
            return self.outward(lash(self.lids, own) - lash(self.lids), step=True)
        return np.repeat(self.lids.at(self.steps[name][HIDDEN_RINGS], self.lids.line[0][0])[:, None], 4, axis=1)

    def followed(self, name, ball):
        """What a trait of the face (wider set eyes, a wider head) does to the globe (n x 3, from its middle), after `step`: it goes along
        with the edge of its lids, and grows as much as that does. What the lids do by themselves leaves it alone."""
        if name not in self.steps or self.moved_by(name) is not None:
            return np.zeros(np.shape(ball))
        rim, step = self.outward(self.grid[HIDDEN_RINGS]) - self.centre, self.steps[name][HIDDEN_RINGS]
        spread, change = rim - rim.mean(axis=0), step - step.mean(axis=0)
        return step.mean(axis=0) + (spread * change).sum() / (spread ** 2).sum() * (ball - rim.mean(axis=0))

    def faces(self, first):
        """The faces of the grid, its points called from `first` on, and the ones that sew it to the skin that stays."""
        rings, count = self.grid.shape[:2]
        number = first + np.arange(rings * count).reshape(rings, count)
        on = np.roll(number, -1, axis=1)
        quads = np.stack([number[:-1], on[:-1], on[1:], number[1:]], axis=-1).reshape(-1, 4)
        faces = quads.tolist() + np.r_[number[-1], self.line][self.seam].tolist()
        # Seen from the front the lid shows its outer side: the way round is the other one for the other eye.
        ring = HIDDEN_RINGS + 2
        a, b, c = self.outward(self.grid[[ring, ring, ring + 1], [5, 6, 6]])
        return faces if np.cross(b - a, c - a)[1] < 0 else [face[::-1] for face in faces]


def lay_skin(scene, eyes):
    """The lids of both eyes into the body: the old skin round them goes, the grids come, with their place in the map, whole on the head."""
    import bmesh
    import parle_polish

    body = scene.body
    triangles, loops = scene.triangles(body)
    uv = np.empty(2 * len(body.data.loops))
    body.data.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)[loops]
    faces_of = np.empty(len(triangles), np.int64)
    body.data.loop_triangles.foreach_get("polygon_index", faces_of)
    head = body.vertex_groups["Head"].index
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    old, count = list(bm.verts), len(bm.verts)
    shapes, weights, corners = bm.verts.layers.shape, bm.verts.layers.deform.verify(), bm.loops.layers.uv.active
    going = {bm.faces[int(index)] for eye in eyes for index in np.unique(faces_of[eye.gone])}
    fresh, first = [], count
    for eye in eyes:
        points = eye.outward(eye.grid).reshape(-1, 3)
        found = [bm.verts.new(point) for point in parle_polish.to_local(body, points).tolist()]
        for vertex in found:
            vertex[weights][head] = 1.0
        for layer in shapes.keys():
            step = eye.steps[layer].reshape(-1, 3) if layer in eye.steps else 0.0
            for vertex, place in zip(found, parle_polish.to_local(body, points + step).tolist()):
                vertex[shapes[layer]] = place
        fresh += found
        spots = (uv[eye.painted] * eye.parts[..., None]).sum(axis=2)
        # The wall of the edge has a map of its own size, however small: with none the bumps of the skin have no way to face.
        for ring in range(HIDDEN_RINGS - 1, -1, -1):
            spots[ring] = 2 * spots[ring + 1] - spots[ring + 2] if ring == HIDDEN_RINGS - 1 else spots[ring + 1] + 0.3 * (spots[ring + 1] - spots[ring + 2])
        at = {first + number: spot for number, spot in enumerate(spots.reshape(-1, 2))}
        kept = ~eye.gone
        for number in eye.line:
            triangle, corner = np.argwhere((triangles == number) & kept[:, None])[0]
            at[int(number)] = uv[triangle, corner]
        every = old + fresh
        for numbers in eye.faces(first):
            face = bm.faces.new([every[number] for number in numbers])
            face.smooth = True
            for loop, number in zip(face.loops, numbers):
                loop[corners].uv = at[number]
        first += len(found)
    bmesh.ops.delete(bm, geom=list(going), context="FACES")
    bmesh.ops.delete(bm, geom=[vertex for vertex in bm.verts if not vertex.link_faces], context="VERTS")
    bm.to_mesh(body.data)
    bm.free()
    body.data.update()


def skin_after(eyes, points, triangles, moves):
    """The skin with the new lids as one surface: points, triangles, and what each shape key does to them."""
    grids = [eye.outward(eye.grid).reshape(-1, 3) for eye in eyes]
    kept = triangles[~np.any([eye.gone for eye in eyes], axis=0)]
    fresh, first = [], len(points)
    for eye, grid in zip(eyes, grids):
        fresh += [(face[0], face[step], face[step + 1]) for face in eye.faces(first) for step in range(1, len(face) - 1)]
        first += len(grid)
    return (np.concatenate([points] + grids), np.concatenate([kept, np.array(fresh)]),
            {name: np.concatenate([move] + [eye.steps[name].reshape(-1, 3) for eye in eyes]) for name, move in moves.items()})


def lay_mesh(scene, obj, points, faces, corners, moves, materials=None, which=None):
    """Another shape for a part that stays the same object: its name, its material (or `materials`, and `which` of them each face has) and
    its shape keys in their order, the new ones after them; whole on the head. `moves` by the name of the key; a key that is not there
    moves nothing."""
    import bpy
    import parle_polish

    names = scene.keys(obj)
    names += [name for name in moves if name not in names]
    was, called = obj.data, obj.data.name
    obj.shape_key_clear()
    was.name = called + "-was"
    mesh = bpy.data.meshes.new(called)
    mesh.from_pydata(parle_polish.to_local(obj, points).tolist(), [], [list(map(int, face)) for face in faces])
    for material in materials or [was.materials[0]]:
        mesh.materials.append(material)
    if which is not None:
        mesh.polygons.foreach_set("material_index", np.asarray(which, np.int32))
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(corners, float).ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    obj.data = mesh
    bpy.data.meshes.remove(was)
    obj.vertex_groups.clear()
    obj.vertex_groups.new(name="Head").add(range(len(points)), 1.0, "REPLACE")
    obj.shape_key_add(name="Basis", from_mix=False)
    for name in names:
        place = points + moves[name] if name in moves else points
        obj.shape_key_add(name=name, from_mix=False).data.foreach_set("co", parle_polish.to_local(obj, place).ravel())
    mesh.update()


def dull(shader):
    """No reflection at all: the sky in a mirror of an eye greys the pupil and the dark of the lashes. The light in the eye is painted."""
    shader.inputs["Roughness"].default_value = 0.6
    shader.inputs["Specular IOR Level"].default_value = 0.0


def lay_globes(scene, eyes):
    """The two new globes, their keys, and for each a material of its own (EYE_NAMES) with its map."""
    import bpy

    obj = scene.eyes
    points, faces, corners, which, moves = [], [], [], [], {name: [] for name in scene.keys(obj)}
    for number, eye in enumerate(eyes):
        mine, sides, spots = globe(eye.radius, eye.side, eye.look["gaze"] * eye.unit, map_rings(eye.look, eye.unit, eye.radius), eye.look.get("gaze_in", GAZE_IN))
        start = sum(len(part) for part in points)
        which += [number] * len(sides)
        points.append(mine + eye.centre)
        faces += [[start + point for point in face] for face in sides]
        corners.append(spots)
        for name, parts in moves.items():
            step = looked(mine, name, eye.side)
            parts.append(eye.followed(name, mine) if step is None else step)
    colour = eye_colour(map_of(scene, obj))
    was = obj.data.materials[0]
    materials = [was.copy() for _ in eyes]
    lay_mesh(scene, obj, np.concatenate(points), faces, np.concatenate(corners), {name: np.concatenate(parts) for name, parts in moves.items()}, materials, which)
    for number, eye in enumerate(eyes):
        name = EYE_NAMES[eye.side]
        if name in bpy.data.materials:
            bpy.data.materials[name].name = name + "-was"
        materials[number].name = name
        scene.write_map(obj, eye_map(eye.look, eye.unit, eye.radius, colour, eye.side), slot=number, name=f"{name}-toon")
        dull(scene.shader(obj, number))
    if not was.users:
        bpy.data.materials.remove(was)


def strip_faces(first, along, across):
    number = first + np.arange(along * across).reshape(along, across)
    return np.stack([number[:-1, :-1], number[1:, :-1], number[1:, 1:], number[:-1, 1:]], axis=-1).reshape(-1, 4)


def drawn_brows(eyes, skin, triangles, moves):
    """The eyebrows on the skin as it is now (`skin_after`), and the lashes on the lids: points, faces, the place of each corner on the map (rows from below), and what each shape key does."""
    points, faces, corners, steps, count = [], [], [], {name: [] for name in moves}, 0
    for eye in eyes:
        places, off, uv = brow_plan(eye.look, eye.unit)
        mine = eye.inward(skin)[triangles]
        near = np.flatnonzero((np.linalg.norm(mine.mean(axis=1), axis=1) < 3.6 * eye.radius) & (mine[:, :, 2].max(axis=1) > -eye.radius))
        front = Front(eye.inward(skin), triangles[near])
        spots = places.reshape(-1, 2).copy()
        which, shares, ahead = front.look(spots)
        # Seen from the front a narrow head may end before its brow does: what is past the temple lies on the last place that has skin.
        lost = np.flatnonzero(which < 0)
        if len(lost):
            there = np.flatnonzero(which >= 0)
            spots[lost] = spots[there[np.linalg.norm(spots[lost][:, None] - spots[there][None], axis=2).argmin(axis=1)]]
            which, shares, ahead = front.look(spots)
        which = near[which]
        # Which way the skin faces there, from its rise over a stretch as wide as the eyebrow is tall: the triangles are small and uneven.
        wide = 0.03 * eye.unit
        rise = [(front.look(spots + way)[2] - front.look(spots - way)[2]) / (2 * wide) for way in np.eye(2) * wide]
        rise = [np.where(np.isfinite(one), one, 0.0) for one in rise]
        out = np.stack([-rise[0], -rise[1], np.ones(len(spots))], axis=1)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        points.append(eye.outward(np.c_[spots, ahead] + out * np.broadcast_to(off, places.shape[:2]).reshape(-1, 1)))
        rest, lined = lash(eye.lids), eye.look.get("lash_line", True)
        if lined:
            points.append(eye.outward(rest).reshape(-1, 3))
        for name, parts in steps.items():
            parts += [(moves[name][triangles[which]] * shares[..., None]).sum(axis=1)] + ([eye.lash_step(name).reshape(-1, 3)] if lined else [])
        # In the map the lashes lie along the foot, where it is plain dark.
        dark = np.stack(np.broadcast_arrays(np.linspace(0.05, 0.95, rest.shape[0])[:, None], np.linspace(0.05, 0.20, rest.shape[1])[None, :]), axis=-1)
        for (along, across), spots in (((BROW_ALONG, BROW_ACROSS), uv), (rest.shape[:2], dark))[:2 if lined else 1]:
            sheet = strip_faces(count, along, across)
            a, b, c = np.concatenate(points)[sheet[len(sheet) // 2][:3]]
            sheet = sheet if np.cross(b - a, c - a)[1] < 0 else sheet[:, ::-1]
            faces += sheet.tolist()
            corners.append(spots.reshape(-1, 2)[(sheet - count).ravel()])
            count += along * across
        single = eye.outward(lashes(eye.lids))
        if len(single):
            points.append(single.reshape(-1, 3))
            for name, parts in steps.items():
                parts.append(lashes_step(eye, name).reshape(-1, 3))
            along, across = single.shape[1:3]
            own = np.stack(np.broadcast_arrays(np.linspace(0.05, 0.95, along)[:, None], np.linspace(0.05, 0.20, across)[None]), axis=-1)
            rows = [row for row, told in zip(CARD_ROWS, eye.look.get("card") or ()) if told]
            for number in range(len(single)):
                if rows:
                    own = np.stack(np.broadcast_arrays(np.linspace(0, 1, along)[:, None], np.linspace(*rows[number], across)[None]), axis=-1)
                sheet = strip_faces(count, along, across)
                faces += sheet.tolist()
                corners.append(own.reshape(-1, 2)[(sheet - count).ravel()])
                count += along * across
    return np.concatenate(points), faces, np.concatenate(corners), {name: np.concatenate(parts) for name, parts in steps.items()}


def lay_brows(scene, eyes, skin, triangles, moves):
    """`drawn_brows` in the object of the eyebrows."""
    obj = scene.brows
    colour = hair_colour(map_of(scene, obj))
    points, faces, corners, steps = drawn_brows(eyes, skin, triangles, moves)
    kept = scene.keys(obj)
    steps = {name: step for name, step in steps.items() if name in kept or np.abs(step).max() > NOTHING_M}
    lay_mesh(scene, obj, points, faces, corners, steps)
    shader = scene.shader(obj)
    for link in list(shader.inputs["Alpha"].links):
        obj.material_slots[0].material.node_tree.links.remove(link)
    shader.inputs["Alpha"].default_value = 1.0
    dull(shader)
    dark = np.array((0.070, 0.050, 0.045)) if scene.sex == "female" else np.array((0.110, 0.082, 0.070))
    scene.write_map(obj, brow_map(brow_tone(colour, scene.old), dark))


def apply(scene):
    look, at = look_of(scene.kind), scene.marks()
    body, globes = scene.body, scene.eyes
    points, triangles, place = scene.points(body), scene.triangles(body)[0], scene.places(body)
    eyes = [Eye(look, at.unit, side, ball, points, triangles, place, scene.points(globes), scene.triangles(globes)[0]) for side, ball in zip((-1, 1), scene.balls())]
    moves = {name: scene.points(body, name) - points for name in scene.keys(body)}
    ease = sum(eye.outward(np.stack([0 * eye.ease, 0 * eye.ease, eye.ease], axis=1), step=True) for eye in eyes)
    scene.move(body, ease)
    for eye in eyes:
        for name, move in moves.items():
            eye.step(name, move)
    skin = skin_after(eyes, points + ease, triangles, moves)
    lay_skin(scene, eyes)
    lay_globes(scene, eyes)
    lay_brows(scene, eyes, *skin)
    wide, tall = (1000 * at.unit * (look[more][index] - look[less][index]) for more, less, index in (("outer", "inner", 0), ("top", "foot", 0)))
    scene.say(f"eyes: {wide:.1f} x {tall:.1f} mm, globes of {1000 * eyes[0].radius:.1f} mm; {int(sum(eye.gone.sum() for eye in eyes))} triangles of old skin gone,",
              f"{sum(eye.grid.shape[0] * eye.grid.shape[1] for eye in eyes)} points of new")
    if any(eye.folded for eye in eyes):
        scene.say("LOOK at the skin round the eyes:", " and ".join(str(eye.folded) for eye in eyes), "faces of the seam are folded back")
