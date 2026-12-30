"""The body under the old clothes, for all that is made to lie on it (numpy only).

The characters of the cast have no skin where their old clothes cover it: it ends torn at the neck and on the arms, and between those lies nothing but the old top. That top was
drawn over another body, and where the shoulders have been moved since it lies in folds, up to 50 mm off. `trusted` draws one smooth surface through all that can be believed, the
skin there is and those places of the old top that agree with it: ask it for the shoulder of anybody. `laid_down` sets the old top down on it; every new one is cut from that.
Where neither tells the round of a shoulder, that stands as far from the joint of the arm as on those who have bare ones (`CAP`).

What the functions here ask of a character (`look`, as `toon_clothes.prepared` gives it): `sex`, `joints` (places by the names of the bones), `skin` and `top`, each with its
`points` and `triangles` in metres in the world at rest, the top also with its `part` (0 the trunk, 1 and 2 its sleeves) and its `weights`.

License information: data/licenses/makehuman_license.txt
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_tailor import FLIP, UP, dot, near, normals_of, places_of, rounds, unit  # noqa: E402

# How far a top lies off the skin (metres): the middle of what the old ones did where a file has skin under them, 5 to 13 mm.
OFF = 0.008
# Of the skin and of the old top one point is taken every so many metres: enough for a body, and the time grows with the cube of their number.
FINE, COARSE = 0.020, 0.036
# How far from the joint of the arm the old trunk is believed unheard, as a share of the way from there to the joint of the neck; nearer it has to agree. And from how far down
# the upper arm (a share of it) an old sleeve is, where it hides all of the arm.
SHOULDER, SLEEVE = 0.85, 0.45
# In a crumple a place here and there lies right by chance: it counts if this share of those beside it lies right too.
BESIDE = 0.65
# How far the skin is from the joint of the arm, square to it, by the angle from the front over the top to the back (degrees), as shares of how thick the arm is half way down:
# measured on Surfista and Banhista, a slim and a strong man, who differ by 5 %, and on Mariana.
CAP = {"male": {0: 1.17, 45: 0.89, 90: 0.90, 135: 1.17}, "female": {0: 1.40, 45: 0.76, 90: 0.61, 135: 0.83}}


def thinned(points, normals, step):
    """One point, and the way out there, of each cube `step` metres wide: that nearest to the middle of all in it."""
    own = np.unique(np.floor(points / step).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    count = np.bincount(own)[:, None]
    mean, way = (np.stack([np.bincount(own, some[:, axis]) for axis in range(3)], axis=1) / count for some in (points, normals))
    order = np.lexsort((np.linalg.norm(points - mean[own], axis=1), own))
    first = order[np.diff(own[order], prepend=-1) > 0]
    return points[first], unit(way[own[first]])


class Smooth:
    """A closed surface through points that know their way out, as smooth as it can be between them: asked for places it says how far outside of it they are (metres,
    exact near it, negative inside). It bends the least of all that go through the points; `soft` lets it leave them a little, for old cloth has creases. It goes through the
    places `more` too, of which nobody knows the way out."""

    def __init__(self, points, normals, more=np.zeros((0, 3)), off=0.012, soft=3e-6):
        # Which side is out has to be said here and there only.
        beside = points[::2] + off * normals[::2]
        middles = np.concatenate([points, more, beside])
        self.middle, self.size = middles.mean(axis=0), np.ptp(middles, axis=0).max()
        self.at = at = (middles - self.middle) / self.size
        count = len(at)
        table = np.zeros((count + 4, count + 4))
        far = np.maximum((at ** 2).sum(axis=1)[:, None] + (at ** 2).sum(axis=1) - 2 * at @ at.T, 0)
        table[:count, :count] = far * np.sqrt(far) + soft * np.eye(count)
        table[:count, count], table[count, :count] = 1, 1
        table[:count, count + 1:], table[count + 1:, :count] = at, at.T
        self.weights = np.linalg.solve(table, np.concatenate([np.zeros(count - len(beside)), np.full(len(beside), off), np.zeros(4)]))

    def both(self, places):
        """How far outside places are, and the way out there."""
        over, ways, share = [], [], self.weights[:-4]
        for start in range(0, len(places), 2000):
            some = (places[start:start + 2000] - self.middle) / self.size
            square = (some ** 2).sum(axis=1)[:, None] + (self.at ** 2).sum(axis=1) - 2 * some @ self.at.T
            far = np.sqrt(np.maximum(square, 0))
            over.append((far * square) @ share + self.weights[-4] + some @ self.weights[-3:])
            pull = 3 * far * share
            ways.append(some * pull.sum(axis=1, keepdims=True) - pull @ self.at + self.weights[-3:])
        return (np.concatenate(over), unit(np.concatenate(ways))) if over else (np.zeros(0), np.zeros((0, 3)))

    def __call__(self, places):
        return self.both(places)[0]

    def out(self, places):
        return self.both(places)[1]

    def onto(self, places, times=6, enough=1e-4):
        """Places set down on the surface, and the way out where they are then."""
        places, out, left = np.array(places, float), np.zeros((len(places), 3)), np.arange(len(places))
        for _ in range(times):
            over, out[left] = self.both(places[left])
            left, over = left[np.abs(over) > enough], over[np.abs(over) > enough]
            if not len(left):
                break
            places[left] -= over[:, None] * out[left]
        return places, out


def sides_of(triangles):
    """The sides of some triangles, each once (n x 2, the lower number first), and in how many of them each is."""
    return np.unique(np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_counts=True)


def rim_of(surface):
    """Which points lie on an open edge of a surface (a bool each)."""
    place = places_of(surface.points)
    sides, seen = sides_of(place[surface.triangles])
    return np.isin(place, sides[seen == 1])


def capped(look):
    """Places on the round of both shoulders (n x 3), as far off the skin as the surface is."""
    out = []
    for side in ("Left", "Right"):
        joint, elbow = look.joints[side + "Arm"], look.joints[side + "ForeArm"]
        along = unit(elbow - joint)
        top = unit(UP - along[2] * along)
        ahead = np.cross(along, top)
        ahead = ahead * -np.sign(ahead[1])
        axes, half = np.stack([np.cross(top, along), top, along]), np.linspace(0.42, 0.58, 5) * np.linalg.norm(elbow - joint)
        skin, cloth = (rounds(surface, joint, axes, half, outer=False) for surface in (look.skin, look.top))
        # A long sleeve hides all of the arm: then it tells how thick that is.
        thick = np.nanmedian(skin) if np.isfinite(skin).mean() > 0.5 else np.nanmedian(cloth) - OFF
        out += [joint + (share * thick + OFF) * (np.cos(np.radians(angle)) * ahead + np.sin(np.radians(angle)) * top) for angle, share in CAP[look.sex].items()]
    return np.array(out)


def trusted(look):
    """The surface `OFF` metres off the skin, as a `Smooth`, and which points of the old top lie on it (a bool each). First through the skin of the neck and the arms and the old
    trunk away from the shoulders, then with all of the old top that lies where this one says, and looks the same way."""
    arm, elbow, neck, head = (look.joints[name] for name in ("LeftArm", "LeftForeArm", "Neck", "Head"))
    apart, along, long = np.linalg.norm(neck - arm), unit(elbow - arm), np.linalg.norm(elbow - arm)
    one_side = lambda points: np.where(points[:, :1] < 0, points * FLIP, points)
    skin, old = look.skin, look.top
    # The skin: the arms down to a little over the elbow, the neck up to the middle of it, and what is bare between.
    side = one_side(skin.points)
    gone = (side - arm) @ along
    aside = np.linalg.norm(side - arm - gone[:, None] * along, axis=1)
    on_arm = (gone > -0.1 * long) & (gone < 0.85 * long) & (aside < 0.33 * long) & (side[:, 0] > 0.9 * arm[0])
    on_neck = ~on_arm & (side[:, 0] < 0.95 * arm[0]) & (skin.points[:, 2] < neck[2] + 0.45 * (head[2] - neck[2])) & (skin.points[:, 2] > arm[2] - 0.6 * apart)
    # At its torn edge a face more or less turns the way out, and points that no face has know of none.
    normals = normals_of(skin.points, skin.triangles, places_of(skin.points))
    some = (on_arm | on_neck) & ~rim_of(skin) & (np.linalg.norm(normals, axis=1) > 0.5)
    held, ways = thinned(skin.points[some] + OFF * normals[some], normals[some], FINE)
    place = places_of(old.points)
    at, trunk = old.points[np.unique(place, return_index=True)[1]], np.zeros(place.max() + 1, bool)
    trunk[place[old.part == 0]] = True
    out = np.zeros(at.shape)
    out[place] = normals_of(old.points, old.triangles, place)
    # Where there is skin the old top, a collar above all, has nothing to say.
    around = SimpleNamespace(points=skin.points, triangles=skin.triangles[(on_arm | on_neck)[skin.triangles].any(axis=1)])
    bare = np.linalg.norm(at - near(at, around, 12)[2], axis=1) > 2.5 * OFF
    gap = np.linalg.norm(one_side(at) - arm, axis=1) / apart
    one, two = sides_of(place[old.triangles])[0].T
    sleeve = ~trunk & bare & ((one_side(at) - arm) @ along > SLEEVE * long)
    # Where an arm has skin of its own, a sleeve that hangs loose on it is not asked.
    asked = np.flatnonzero(bare & (trunk | sleeve.any()))
    start, count = np.flatnonzero(sleeve | (trunk & bare & (gap > SHOULDER) & (at[:, 2] < arm[2] + 0.1 * apart))), np.zeros(len(at))
    count[asked] = 1
    count = np.bincount(one, count[two], len(at)) + np.bincount(two, count[one], len(at))

    def grown(cap):
        """The surface, which of the places agree with it and which are believed, from those believed unheard outwards, through the places `cap` too."""
        good = start
        for _ in range(3):
            more, away = thinned(at[good], out[good], COARSE)
            field = Smooth(np.concatenate([held, more]), np.concatenate([ways, away]), cap)
            over, way = field.both(at[asked])
            agree = np.zeros(len(at))
            agree[asked] = (np.abs(over) < 1.2 * OFF) & (dot(way, out[asked]) > 0.8)
            good = np.flatnonzero((agree > 0) & (np.bincount(one, agree[two], len(at)) + np.bincount(two, agree[one], len(at)) >= BESIDE * count))
        return field, agree, good

    field, agree, good = grown(np.zeros((0, 3)))
    around = asked[trunk[asked] & (gap[asked] < 0.5)]
    if len(around) and agree[around].mean() < 0.9:
        # It lies in folds on the shoulders, and what of them agreed by chance would be believed on: once more from the beginning, with somebody else to say how round they are.
        field, agree, good = grown(capped(look))
    return field, np.isin(place, good)


def laid_down(look):
    """The old top as it would lie on the body as that is now, its faces cut in four. Each of its places goes to the nearest one of the surface `trusted` gives; those that lay in
    folds, or far off, are first drawn out between the others, so that no fold is pressed flat there. What belongs to a point, its weights and its part, stays with it."""
    old, field = look.top, trusted(look)[0]
    place = places_of(old.points)
    at, faces = old.points[np.unique(place, return_index=True)[1]], place[old.triangles]
    whole = faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)]
    sides, seen = sides_of(whole)
    astray = np.abs(field(at)) > 1.2 * OFF
    at, out = field.onto(at)
    # A face that lies upside down once it is set down, or stands on its side, was in a fold.
    corners = at[whole]
    lies = dot(unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])), unit(out[whole].sum(axis=1)))
    astray[whole[lies < 0.3]] = True
    # What lies beside a fold was drawn along with it. The open edges only go down: drawn out they would close.
    astray[sides[astray[sides].any(axis=1)]] = True
    astray[sides[seen == 1]] = False
    loose, number = np.flatnonzero(astray), np.cumsum(astray) - 1
    if len(loose):
        ends = np.concatenate([sides, sides[:, ::-1]])
        ends = ends[astray[ends[:, 0]]]
        inside, count = astray[ends[:, 1]], np.bincount(number[ends[:, 0]], minlength=len(loose))
        table, fixed = np.diag(count + 1e-9), np.zeros((len(loose), 3))
        np.add.at(table, (number[ends[inside, 0]], number[ends[inside, 1]]), -1)
        np.add.at(fixed, number[ends[~inside, 0]], at[ends[~inside, 1]])
        at[loose] = field.onto(np.linalg.solve(table, fixed))[0]
        for _ in range(3):
            mean = np.zeros((len(loose), 3))
            np.add.at(mean, number[ends[:, 0]], at[ends[:, 1]])
            at[loose], out[loose] = field.onto((at[loose] + mean / count[:, None]) / 2)
    # In four, with the middle of each side of a face: one a place, so that what was one place on two pieces stays one.
    middles, ways = field.onto(at[sides].mean(axis=1))
    halves, own = np.unique(np.sort(old.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_inverse=True)
    own, (one, two) = own.reshape(-1, 3) + len(place), np.sort(place[halves], axis=1).T
    row = np.minimum(np.searchsorted(sides @ (len(at), 1), one * len(at) + two), len(sides) - 1)
    new, there = (np.where((one != two)[:, None], some[row], spots[one]) for some, spots in ((middles, at), (ways, out)))
    points, way = np.concatenate([at[place], new]), np.concatenate([out[place], there])
    (a, b, c), (ab, bc, ca) = old.triangles.T, own.T
    triangles = np.concatenate([np.stack(some, axis=1) for some in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    normal = np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]])
    turned = dot(normal, way[triangles].sum(axis=1)) < 0
    triangles[turned] = triangles[turned][:, ::-1]
    return SimpleNamespace(points=points, triangles=triangles, part=np.concatenate([old.part, old.part[halves[:, 0]]]),
                           weights=np.concatenate([old.weights, old.weights[halves].mean(axis=1)]))
