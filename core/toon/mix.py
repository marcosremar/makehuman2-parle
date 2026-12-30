"""
    License information: data/licenses/makehuman_license.txt

    Versions of somebody, mixing people, people nobody has seen yet, and relatives. Whatever is asked for here, the answer is values of the sliders (`core/toon/shape.py`) and words of the
    document: so the screen, the file for the game and the way back need to know nothing of it, one goes on with every row by hand from there, and nothing made here can do what a slider can
    not: lids still shut, clothes still fit.

        kin = Kin(known(person.get("base")))             # who one starts from, and what every slider does to them
        lot = Lot(kin, person)
        lot.versions(seed=7, much=0.4, what=("face", "worn"))      # six others of them (`Version`: `changes`, `says`); what is not named stays exactly as it is
        lot.versions(seed=7, much=1.0, new=True)         # six people nobody has seen yet, by the rules of `core/toon/kinds.py`
        lot.relatives(seed=3, kind="child")              # six children of theirs
        changes(kin, person, [{"who": "cast-lia", "share": 0.4, "nose": 1.0}])                   # mixed with others, by shares, up to six of them: {path: value}
        kin.toward(known("cast-lia"))                    # {slider: value}: as near as the sliders bring them to her

    What a version may be is told by rules of our own (`kinds.py`), never by who is in the library: nobody comes out as one of those. A version goes a part of the way from who somebody is to
    a stranger thrown by these rules, each part of a face and of a body by another share; `much` tells how far, from a sister to a stranger. Skin, hair, clothes and worn things are
    thrown by the files that make them (`by_lot` in `core/toon/parts`), for they know what goes together. `mix.locked` in the document names the places nothing here may touch.

    To mix: no two people here have the same points in the same order, for each was cut for the clothes they wear. But the skins of all of them lie on one map, that of MakeHuman, and a place
    of that map is the same place of the body on everybody: the corner of the mouth, the right elbow. `Likeness` is somebody seen that way: where some thousand places of the map lie on them,
    with their joints, their eyes and how wide and deep their trunk is. Two of these side by side say how far each place of the one has to go to be the other, and `Kin` finds the sliders
    that come nearest to that. How the other holds their arms and legs does not count. Each is measured once and kept (`known`).
"""
import json
import re
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from core.toon import kinds, places, shape

GRID = 112          # places of the map each way
MAKE = [GRID, shape.MEASURE]          # what was kept by another make of this is measured again
MEASURED = places.HOME / "medidas"
REGIONS = {"head": {"pt": "Rosto e cabeça", "en": "Face and head"}, "eyes": {"pt": "Olhos", "en": "Eyes"}, "nose": {"pt": "Nariz", "en": "Nose"}, "mouth": {"pt": "Boca", "en": "Mouth"},
           "ears": {"pt": "Orelhas", "en": "Ears"}, "body": {"pt": "Corpo", "en": "Body"}}
OF_GROUP = {"whole": "body", "neck": "body", "trunk": "body", "arms": "body", "legs": "body", "head": "head", "face": "head", "jaw": "head", "eyes": "eyes", "brows": "eyes", "nose": "nose",
            "mouth": "mouth", "ears": "ears"}
JOINTS = [side + name for side in ("Left", "Right") for name in ("Shoulder", "Arm", "ForeArm", "Hand", "HandMiddle1", "UpLeg", "Leg", "Foot", "ToeBase")] + ["Hips", "Spine2", "Neck", "Head"]
SPOTS = ("tip", "under", "front", "chin", "foot", "wing", "corner", "jaw", "ear")          # the first five on the middle line, the others on both sides
PLACE, JOINT, OUTLINE, GLOBE, SPOT = range(5)
# So many metres on average, and one sees at once that a face or a body is another one.
SEEN = {"face": 0.0025, "body": 0.012}
# And where one looks: at a mouth more than at a skull, by the groups of the sliders.
LOOKED_AT = {"head": 0.5, "face": 0.9, "jaw": 1.2, "eyes": 1.2, "brows": 1.4, "nose": 1.5, "mouth": 1.8, "ears": 1.5, "legs": 0.8, "arms": 0.8}
LEVELS = len(shape.TRUNK)
KINDS = np.repeat([PLACE, JOINT, OUTLINE, GLOBE, SPOT], [GRID * GRID, len(JOINTS), 4 * LEVELS, 12, 5 + 2 * 4])


def region_of(name):
    """The region a slider belongs to."""
    return "head" if name == "head_big" else OF_GROUP[shape.SLIDERS[name].group]


def on_map(points, triangles, uv, grid=GRID):
    """Where grid x grid places of the map lie on a skin (one row a place, nan where it has none), and how much skin there is for each of them (square metres)."""
    points, triangles = np.asarray(points, float), np.asarray(triangles)
    corners = np.asarray(uv, float)[triangles] * grid - 0.5
    low, high = np.maximum(np.ceil(corners.min(axis=1)), 0).astype(int), np.minimum(np.floor(corners.max(axis=1)), grid - 1).astype(int)
    size = np.maximum(high - low + 1, 0)
    count = size.prod(axis=1)
    of = np.repeat(np.arange(len(triangles)), count)
    number, wide = np.arange(len(of)) - np.repeat(np.cumsum(count) - count, count), np.maximum(size[of, 0], 1)
    cell = low[of] + np.stack([number % wide, number // wide], axis=1)
    a, b, c = (corners[of, corner] for corner in range(3))
    cross = lambda one, two: one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
    whole = cross(b - a, c - a)
    whole = np.where(np.abs(whole) > 1e-12, whole, np.inf)
    v, w = cross(cell - a, c - a) / whole, cross(b - a, cell - a) / whole
    inside = np.isfinite(whole) & (v >= -1e-6) & (w >= -1e-6) & (v + w <= 1 + 1e-6)
    of, cell, v, w = of[inside], cell[inside], v[inside, None], w[inside, None]
    out, area = np.full((grid * grid, 3), np.nan), np.zeros(grid * grid)
    a, b, c = (points[triangles[of, corner]] for corner in range(3))
    at = cell[:, 1] * grid + cell[:, 0]
    out[at] = (1 - v - w) * a + v * b + w * c
    area[at] = np.linalg.norm(np.cross(b - a, c - a), axis=1) / np.abs(whole[inside])
    return out, area


class Likeness:
    """Somebody, as far as others can be compared with them. `rows` (one x 3, metres, at rest, nan where nothing is known): the places of the map, the joints, the outline of the trunk, points
    on both globes and the spots of the face, in the order of KINDS; `area` how much skin each place of the map stands for; `marks` as the sliders ask for them; `sex` and `name`."""
    KEPT = ("right", "left", "middle", "unit", "nose", "chin", "crown", "floor", "head", "stature", "heads", "radius")

    def __init__(self, rows, area, marks, sex="female", name=""):
        self.rows, self.area, self.marks, self.sex, self.name = rows, area, marks, sex, name

    @classmethod
    def of(cls, figure, sex="female", name=""):
        """Of a `Figure`. ValueError where it has no face or its skin lies on another map."""
        skin, marks = (figure.own["skin"] or [None])[0], figure.marks
        if skin is None or skin.uv is None or not hasattr(marks, "told") or not getattr(marks, "joints", None):
            raise ValueError("no face to compare")
        found, area = on_map(skin.points, skin.triangles, skin.uv)
        return cls(np.concatenate([found, looked_at(marks)]), area, marks, sex, name)

    def shaped(self, values):
        """The same person with those sliders: somebody of one's own, whose document has a shape. (To compare with, not to start from: the marks are gone.)"""
        rows, there = self.rows.copy(), np.isfinite(self.rows[:, 0])
        for kind, word in ((GLOBE, "eye"), (None, "any")):
            mine = there & ((KINDS == GLOBE) == (kind == GLOBE))
            rows[mine] += shape.step(self.rows[mine], self.marks, values, word)
        return Likeness(rows, self.area, None, self.sex, self.name)

    def write(self, path, stamp=""):
        there = np.flatnonzero(np.isfinite(self.rows[:, 0]))
        plain = lambda value: np.asarray(value, float).tolist()
        marks = {**{word: plain(getattr(self.marks, word)) for word in self.KEPT if hasattr(self.marks, word)}, "told": self.marks.told,
                 "joints": {name: plain(place) for name, place in self.marks.joints.items()}}
        # Tenths of a millimetre are enough, and make a small file.
        np.savez_compressed(path, there=there.astype(np.int32), rows=np.round(1e4 * self.rows[there]).astype(np.int16), area=self.area.astype(np.float32),
                            told=np.array(json.dumps({"marks": marks, "sex": self.sex, "name": self.name, "stamp": stamp, "grid": MAKE})))

    @classmethod
    def read(cls, path, stamp=None):
        """None where the file is of another time than `stamp` says, or of another make."""
        with np.load(path) as kept:
            told = json.loads(str(kept["told"]))
            if stamp is not None and told["stamp"] != stamp or told["grid"] != MAKE:
                return None
            rows = np.full((len(KINDS), 3), np.nan)
            rows[kept["there"]] = kept["rows"] / 1e4
            marks = SimpleNamespace(**{word: value if np.isscalar(value) else np.array(value) for word, value in told["marks"].items() if word not in ("told", "joints")})
            marks.told, marks.joints = told["marks"]["told"], {name: np.array(place) for name, place in told["marks"]["joints"].items()}
            return cls(rows, kept["area"].astype(float), marks, told["sex"], told["name"])


def looked_at(marks):
    """What is compared besides the skin: joints, outline of the trunk, globes, spots of the face (metres)."""
    known, body = shape.known(marks), shape.Body(marks)
    joints = [marks.joints.get(name, (np.nan,) * 3) for name in JOINTS]
    outline = []
    for level, half, front, back in body.rows:
        high = body.hip[2] + level * (body.neck[2] - body.hip[2])
        outline += [(body.middle + half, (front + back) / 2, high), (body.middle - half, (front + back) / 2, high), (body.middle, front, high), (body.middle, back, high)]
    sides = lambda place: [np.asarray(place, float), np.asarray(place, float) * (-1, 1, 1)]
    globes = [middle + known.radius * np.array(way) for middle in sides(known.ball) for way in ((0, 0, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))]
    middle = [known.tip * (0, 1, 1), (0, known.tip[1] + 0.1, known.under), (0, known.front, known.mouth), known.chin * (0, 1, 1), known.foot * (0, 1, 1)]
    spots = [*middle, *sides(known.wing), *sides(known.corner), *sides(known.jaw), *sides((known.side, *known.ear[1:]))]
    face = np.array([*globes, *spots]) * marks.unit + marks.middle
    return np.concatenate([np.array(joints, float).reshape(-1, 3), np.array(outline), face])


def known(name, sex=None):
    """The likeness of somebody of the library. Measured when it is first asked for (a second), and kept in the folder `medidas` of the editor till their file is another one. None for who has no
    face, or a skin on another map."""
    path = places.glb(name)
    if path is None:
        return None
    stamp, kept = f"{path.stat().st_mtime_ns}-{path.stat().st_size}", MEASURED / f"{path.stem}.npz"
    try:
        found = Likeness.read(kept, stamp) if kept.is_file() else None
    except (OSError, ValueError, KeyError):
        found = None
    if found is None:
        from core.toon.figure import Figure
        from core.toon.person import Person
        try:
            found = Likeness.of(Figure.read(path, images=False), sex or Person.start(str(name)).get("sex"), path.stem)
        except ValueError:
            return None
        kept.parent.mkdir(parents=True, exist_ok=True)
        found.write(kept, stamp)
    return found


def of_document(person):
    """The likeness of who a document tells of: of whom they were started from, with the shape they got."""
    base = known(person.get("base"), person.get("sex"))
    return base if base is None or not person.shape() else base.shaped(person.shape())


# ---- how near sliders come

class Hang:
    """How an arm hangs beside what is broadest under it, as the window shows somebody who stands and as they stand in the game: from the skin and the clothes themselves, posed. By the joints alone
    it can not be told, for a hand is as thick as the room beside a hip. The left side, for shapes are the same on both."""
    # What is to be free between a hand and the hip beside it (metres), where there was as much before.
    FREE = 0.004
    POSES = ("stand", "idle")

    def __init__(self, figure, names):
        whole, marks, self.figure = figure.whole, figure.marks, figure
        self.points, self.names = whole.points, [*names, "arms_open"]
        share = lambda wanted: (whole.weights * np.array([wanted(name.split(":")[-1]) for name in figure.bones.names])[whole.bones]).sum(axis=1) > 0.6
        drawn = np.zeros(len(whole.points), bool)
        drawn[whole.triangles] = True          # skin under cloth is in nobody's way
        arm = np.flatnonzero(drawn & share(lambda name: name.startswith(("LeftForeArm", "LeftHand"))))
        under = np.flatnonzero(drawn & share(lambda name: name in ("Hips", "Spine", "LeftUpLeg")) & (whole.points[:, 0] > 0.02))
        arm, under = arm[::len(arm) // 800 + 1], under[::len(under) // 2500 + 1]
        some, self.arms = np.r_[arm, under], len(arm)
        self.at, self.bones, self.weights = whole.points[some].astype(np.float32), whole.bones[some], whole.weights[some]
        self.joints = np.asarray(figure.bones.at_rest, float)
        field = lambda points: np.stack([np.asarray(shape.SLIDERS[name].field(np.asarray(points, float), marks, "any"), np.float32) for name in self.names], axis=2)
        self.steps, self.joint_steps = field(self.at), field(self.joints)
        self.poses = [pose for pose in self.POSES if pose in figure.clips or pose == "stand" and "idle" in figure.clips]
        # Who holds their hands at their hips already goes on doing so.
        self.wanted = [min(self.FREE, gap) for gap in self.gaps({})]

    def gaps(self, values):
        """For each pose how much room is left at the narrowest place (metres; less than nothing: so deep is the hand in the hip)."""
        by = np.array([values.get(name, 0.0) for name in self.names], np.float32)
        points, joints, out = self.at + self.steps @ by, self.joints + self.joint_steps @ by, []
        for pose in self.poses:
            matrices, placed = self.figure.pose(pose, 0.0, joints), np.zeros_like(points)
            for corner in range(4):
                of = matrices[self.bones[:, corner]]
                placed += self.weights[:, corner, None] * (np.einsum("vab,vb->va", of[:, :3, :3], points) + of[:, :3, 3])
            arm, under = placed[:self.arms], placed[self.arms:]
            # Inside is what lies nearer to the middle of the hip than the cloth or skin beside it does.
            far, near = cKDTree(under).query(arm, distance_upper_bound=0.08)
            there, middle = np.isfinite(far), under[:, :2].mean(axis=0)
            from_it = lambda points: np.linalg.norm(points[:, :2] - middle, axis=1)
            deep = from_it(arm[there]) - from_it(under[near[there]])
            out.append(float(deep.min()) if len(deep) else 0.08)
        return out

    def missing(self, values):
        """How much room is missing (metres)."""
        return max([wanted - gap for wanted, gap in zip(self.wanted, self.gaps(values))], default=0.0)

    def opened(self, values, most):
        """The same with the arms so far out that the hands are free, at most `most`, and how much room is missing then (metres)."""
        values = {name: value for name, value in values.items() if name != "arms_open"}
        still = self.missing(values)
        if still <= 0:
            return values, 0.0
        at_most = self.missing({**values, "arms_open": most})
        if at_most > 0:
            return {**values, "arms_open": most}, at_most
        # The room grows nearly evenly with the arm: once by the rule of three, and a little on.
        much = min(most * (still / max(still - at_most, 1e-6) + 0.05), most)
        return {**values, "arms_open": round(much, 3)}, 0.0


class Kin:
    """Somebody one starts from, and what the sliders do to each place of theirs. Making it takes a second, each question after that some hundredths."""
    # What a value costs: a share of what it does, and besides so many square metres; of two ways to come as near the one with less of everything is taken, and what hardly shows stays at rest.
    LEASH, FLOOR = 0.02, 3e-8
    # What each kind counts together, against the skin: the joints tell the proportions even where clothes lie over all.
    COUNTS = {JOINT: 0.25, OUTLINE: 0.10, GLOBE: 0.05, SPOT: 0.05}

    def __init__(self, base):
        self.base, self.found = base, {}
        self.names = [name for name, one in shape.SLIDERS.items() if not one.side and name != "arms_open"]
        self.index = {name: number for number, name in enumerate(self.names)}
        rows, marks, known_ = base.rows, base.marks, shape.known(base.marks)
        local = (rows - marks.middle) / marks.unit
        with np.errstate(invalid="ignore"):
            self.of_head = np.nan_to_num(shape.rise(local[:, 2], known_.foot[2] - 0.25, known_.foot[2] + 0.1))
            weight = np.zeros(len(rows))
            face = np.exp(-((local[:, 0] / 0.85) ** 2 + ((local[:, 2] + 0.45) / 0.85) ** 2) ** 2) * (local[:, 1] < 0.5)
            # Of a face each square centimetre is looked at more than of a leg, and most where the features are.
            weight[KINDS == PLACE] = base.area * (1 + 25 * self.of_head * (1 + 4 * face))[KINDS == PLACE]
            # The lining of the mouth and what lies behind the lids is not seen.
            off = np.linalg.norm(np.abs(local) * (1, 0, 0) + local * (0, 1, 1) - known_.ball, axis=1) / known_.radius
            hidden = (np.abs(local[:, 0]) < 0.45) & (np.abs(local[:, 2] - known_.mouth) < 0.40) & (local[:, 1] > known_.front + 0.13) & (local[:, 1] < known_.front + 1.2)
            hidden |= (off < 1.35) & (local[:, 1] > known_.ball[1] - 0.45 * known_.radius)
        weight[hidden & (KINDS == PLACE)] = 0
        weight = np.nan_to_num(weight)
        total = weight.sum()
        for kind, share in self.COUNTS.items():
            weight[KINDS == kind] = share * total / (KINDS == kind).sum()
        weight[~np.isfinite(rows).all(axis=1)] = 0
        self.use = np.flatnonzero(weight > 0)
        self.weight, self.at, self.kinds = weight[self.use] / weight.sum(), rows[self.use], KINDS[self.use]
        self.steps = np.zeros((len(self.use), 3, len(self.names)), np.float32)
        for word, mine in (("eye", self.kinds == GLOBE), ("any", self.kinds != GLOBE)):
            for number, name in enumerate(self.names):
                self.steps[mine, :, number] = shape.SLIDERS[name].field(self.at[mine], marks, word)
        self.sees = self._sees()
        self.free = self._stance()
        self.low, self.high = np.array([shape.ends(name, marks) for name in self.names]).T
        self.net, self.hang = self._net(), None

    def stands_as(self, figure):
        """Who one starts from as they are on the screen, in their clothes: from then on versions keep their hands out of their hips."""
        if figure.bones is not None and (self.hang is None or self.hang.points is not figure.whole.points):
            self.hang = Hang(figure, self.names)

    def _stance(self):
        """How far things go that are no shape: the arms turned about shoulder and elbow, the legs about the hips, the head slid as a whole."""
        body, at = shape.Body(self.base.marks), self.at
        side = np.where(at[:, 0] < body.middle, -1.0, 1.0)
        over, arm = body.mirrored(at), body.arm_share(at)
        far, long_ = np.linalg.norm(over - body.shoulder, axis=1), body.upper_long
        out = []
        for centre, share in ((body.shoulder, arm), (body.elbow, arm * shape.rise(far, 0.92 * long_, 1.08 * long_)), (body.hip, shape.rise(at[:, 2], body.hip[2] + 0.02, body.hip[2] - 0.12) * (1 - arm))):
            for axis in np.eye(3):
                turn = np.cross(axis, over - centre) * share[:, None]
                out.append(turn * np.stack([side, np.ones(len(at)), np.ones(len(at))], axis=1))
        out += [self.of_head[self.use][:, None] * axis for axis in np.eye(3)]
        return np.stack(out, axis=2).astype(np.float32)

    def _net(self):
        """The places of the map that lie side by side on the skin as triangles (numbers in `at`): what a fold is looked for on."""
        number = np.full(GRID * GRID, -1)
        mine = self.kinds == PLACE
        number[self.use[mine]] = np.flatnonzero(mine)
        number = number.reshape(GRID, GRID)
        a, b, c, d = (part.ravel() for part in (number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]))
        net = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
        net = net[(net >= 0).all(axis=1)]
        sides = np.linalg.norm(self.at[net] - self.at[net[:, [1, 2, 0]]], axis=2)
        size = np.sqrt(self.base.area[self.use[net[:, 0]]])
        # Two islands of the map may lie side by side and be far apart on the body.
        return net[(sides.max(axis=1) < 4 * size + 0.002) & (sides.max(axis=1) < 0.05)]

    def toward(self, other):
        """{slider: value}: what brings who one starts from nearest to `other` (a Likeness)."""
        key = other.name or id(other)
        if key not in self.found:
            self.found[key] = self._nearest(other)
        return self._told(self.found[key][0])

    def left_over(self, other):
        """How far the face still is from the other's then, in millimetres on average: much for people drawn in another way."""
        self.toward(other)
        return self.found[other.name or id(other)][1]

    def _told(self, values):
        return {name: round(float(value), 3) for name, value in zip(self.names, values) if abs(value) >= 0.005}

    def _nearest(self, other):
        apart = other.rows[self.use] - self.at
        there = np.isfinite(apart).all(axis=1)
        root = np.sqrt(self.weight[there] / self.weight[there].sum())[:, None]
        parts = np.concatenate([self.steps[there], self.free[there]], axis=2) * root[:, None]
        parts, wanted = parts.reshape(-1, parts.shape[2]).astype(float), (apart[there] * root).ravel()
        square, told, count = parts.T @ parts, parts.T @ wanted, len(self.names)
        square[np.diag_indices(len(square))] *= 1 + np.r_[np.full(count, self.LEASH), np.full(len(square) - count, 1e-6)]
        square[np.diag_indices(len(square))] += np.r_[np.full(count, self.FLOOR), np.full(len(square) - count, 1e-12)]
        # The stance is free, so it can be taken out beforehand; the sliders have ends: each in turn is set to what is best with the others as they are.
        inner = np.linalg.solve(square[count:, count:], np.c_[square[count:, :count], told[count:]])
        square, told = square[:count, :count] - square[:count, count:] @ inner[:, :-1], told[:count] - square[:count, count:] @ inner[:, -1]
        values = np.zeros(count)
        for _ in range(400):
            most = 0.0
            for one in range(count):
                new = min(max(values[one] + (told[one] - square[one] @ values) / square[one, one], self.low[one]), self.high[one])
                most, values[one] = max(most, abs(new - values[one])), new
            if most < 1e-3:
                break
        still = apart[there] - self.steps[there] @ values
        still -= self.free[there] @ (inner[:, -1] - inner[:, :-1] @ values)
        face = (self.kinds[there] == PLACE) & (self.of_head[self.use][there] > 0.5)
        share = self.weight[there][face]
        return values, 1000 * float(np.sqrt((share * (still[face] ** 2).sum(axis=1)).sum() / max(share.sum(), 1e-12)))

    # ---- mixtures

    def mixed(self, of):
        """The sliders of a mixture: `of` is [(likeness, share, {region: share}), ...]; a region that has a share of its own does not go by the first. Shares are 0..1; together they may be less than
        1: what is left stays as it is with who one starts from. If they are more, each counts by its part."""
        out = {}
        values = [self.toward(one) for one, _, _ in of]
        for region in REGIONS:
            shares = np.array([max(float(own.get(region, share) if own else share), 0) for _, share, own in of])
            shares /= max(shares.sum(), 1.0)
            for told, share in zip(values, shares):
                for name, value in told.items():
                    if region_of(name) == region:
                        out[name] = out.get(name, 0.0) + share * value
        return self.with_room({name: round(value, 3) for name, value in out.items() if abs(value) >= 0.005})

    def with_room(self, values):
        """The same, with the arms as far from the body as broader hips ask for. (Weight and muscle open them by themselves.)"""
        if self.hang is not None:
            return self.hang.opened(values, self.base_ends("arms_open")[1])[0]
        values = {name: value for name, value in values.items() if name != "arms_open"}
        outline = np.flatnonzero(self.kinds == OUTLINE)
        arm, hand = (np.flatnonzero(self.use == np.flatnonzero(KINDS == JOINT)[JOINTS.index(name)]) for name in ("LeftArm", "LeftHand"))
        if len(outline) != 4 * LEVELS or not len(arm) or not len(hand):
            return values
        some = np.r_[outline[[0, 4, 8]], arm, hand]
        moved, by_itself = self.moved(values, some)[:, 0], self.moved({name: values[name] for name in ("weight", "muscle") if name in values}, some)[:, 0]
        opens = shape.SLIDERS["arms_open"].field(self.at[some], self.base.marks, "any")[:, 0]
        needed = (moved[:3].max() - moved[3] - (by_itself[4] - by_itself[3])) / max(opens[4] - opens[3], 1e-6)
        return {**values, "arms_open": round(float(min(needed, self.base_ends("arms_open")[1])), 3)} if needed > 0.05 else values

    def base_ends(self, name):
        """How far a slider goes on who one starts from."""
        return shape.ends(name, self.base.marks)

    def moved(self, values, some=slice(None)):
        """How far the places go with the sliders at those values."""
        by = np.zeros(len(self.names), np.float32)
        for name, value in values.items():
            if name in self.index:
                by[self.index[name]] = value
        return self.steps[some] @ by

    def _sees(self):
        """How much each slider changes what one sees, and how far two of them change the same: `unlike` is a sum over it. The face counts by itself, for it is looked at from nearer; how tall
        somebody is, and where their head is then, counts for nothing there."""
        out = np.zeros((len(self.names),) * 2)
        skin, of_head = self.kinds == PLACE, self.of_head[self.use] > 0.5
        for mine, size in ((skin & of_head, SEEN["face"]), (skin & ~of_head, SEEN["body"])):
            share, at = np.sqrt(self.weight[mine] / max(self.weight[mine].sum(), 1e-12))[:, None], self.at[mine] - [0, 0, self.base.marks.floor]
            steps = (self.steps[mine] * share[:, None]).reshape(-1, len(self.names))
            plain = [(np.ones((mine.sum(), 1)) * axis * share).ravel() for axis in np.eye(3)] + [(at * share).ravel()]
            plain = np.linalg.qr(np.stack(plain, axis=1))[0]
            steps = (steps - plain @ (plain.T @ steps)) / size
            out += steps.T @ steps
        looked = np.array([LOOKED_AT.get(shape.SLIDERS[name].group, 1.0) for name in self.names])
        return out * looked[:, None] * looked

    def unlike(self, one, other):
        """How unlike two shapes of who one starts from look ({slider: value} each): 1 is what one sees at once."""
        apart = np.zeros(len(self.names))
        for name in {**one, **other}:
            if name in self.index:
                apart[self.index[name]] = one.get(name, 0.0) - other.get(name, 0.0)
        return float(np.sqrt(max(apart @ self.sees @ apart, 0.0)))

    def unlike_by_part(self, one, other):
        """The same for each family of `kinds.FAMILIES` by itself: a nose is small beside a jaw, and yet it is by the nose that one knows two people apart."""
        apart = np.zeros(len(self.names))
        for name in {**one, **other}:
            if name in self.index:
                apart[self.index[name]] = one.get(name, 0.0) - other.get(name, 0.0)
        out = {}
        for word in kinds.FAMILIES:
            mine = np.array([number for number, name in enumerate(self.names) if kinds.OF.get(name) == word])
            out[word] = float(np.sqrt(max(apart[mine] @ self.sees[np.ix_(mine, mine)] @ apart[mine], 0.0)))
        out["proportion"] = float(np.hypot(out["proportion"], 0.5 * apart[self.index["tall"]]))
        return out

    # ---- what no face may be

    def faults(self, values):
        """What is broken in who one starts from with the sliders at those values, as words; nothing if all is well: skin that folds over or is pressed to nothing, an eye that comes through its
        lid, and parts of a face that lie to one another as in no face (LIMITS)."""
        wrong, step = [], self.moved(values)
        now = self.at + step
        facing = lambda points: np.cross(points[self.net[:, 1]] - points[self.net[:, 0]], points[self.net[:, 2]] - points[self.net[:, 0]])
        was, new = facing(self.at), facing(now)
        size = np.linalg.norm(was, axis=1)
        over = ((was * new).sum(axis=1) < 0) & (size > 1e-7)
        if size[over].sum() / 2 > 4e-6:
            wrong.append(f"skin folded over: {5e5 * size[over].sum():.0f} mm2")
        thin = np.linalg.norm(new, axis=1) / np.maximum(size, 1e-12)
        if np.percentile(thin[size > 1e-7], 0.2) < 0.10:
            wrong.append("skin pressed to nothing")
        globes = np.flatnonzero(self.kinds == GLOBE)
        for number in (0, 6):
            middle, front = globes[number], globes[number + 1]
            far = np.linalg.norm(self.at - self.at[middle], axis=1)
            radius, wide = np.linalg.norm(self.at[front] - self.at[middle]), np.linalg.norm(now[front] - now[middle])
            before = (self.kinds == PLACE) & (far > radius) & (far < 1.5 * radius) & (self.at[:, 1] < self.at[middle, 1])
            sunk = wide - np.linalg.norm(now[before] - now[middle], axis=1)
            if (sunk > 0.0008).sum() > 1:
                wrong.append(f"an eye comes through its lid: {1000 * sunk.max():.1f} mm")
        told = ratios(self.whole(now))
        wrong += [f"{name} is {told[name]:.2f}, not {low:.2f} to {high:.2f}" for name, (low, high) in LIMITS.items() if name in told and not low <= told[name] <= high]
        return wrong

    def whole(self, points):
        """Those places as the rows of a Likeness."""
        rows = np.full((len(KINDS), 3), np.nan)
        rows[self.use] = points
        return rows


def ratios(rows):
    """How the parts of a face and of a body lie to one another, as numbers that are the same for a small person and a tall one."""
    part = lambda kind: rows[KINDS == kind]
    globes, spots, joints, outline = part(GLOBE), part(SPOT), dict(zip(JOINTS, part(JOINT))), part(OUTLINE)
    left, right, radius = globes[0], globes[6], np.linalg.norm(globes[1] - globes[0])
    unit, middle = np.linalg.norm(left - right), (left + right) / 2
    tip, under, front, chin, foot, wing, _, corner, _, jaw, _, ear, _ = spots
    half = lambda place: abs(place[0] - middle[0]) / unit
    drop = lambda one, two: (one[2] - two[2]) / unit
    out = {"size of an eye": 2 * radius / unit, "eyes to nose": drop(middle, tip), "nose to mouth": drop(under, front), "mouth to chin": drop(front, foot), "width of the nose": half(wing),
           "width of the mouth": half(corner), "width of the jaw": half(jaw), "width at the ears": half(ear), "mouth in the jaw": half(corner) / max(half(jaw), 1e-6),
           "nose stands out": (front[1] - tip[1]) / unit, "chin stands out": (front[1] - chin[1]) / unit}
    if np.isfinite(joints["Hips"][2]) and np.isfinite(joints["LeftFoot"][2]):
        leg, trunk = joints["LeftUpLeg"][2] - joints["LeftFoot"][2], joints["Neck"][2] - joints["LeftUpLeg"][2]
        out |= {"legs to trunk": leg / trunk, "head to trunk": unit / trunk, "shoulders to trunk": abs(joints["LeftArm"][0] - joints["RightArm"][0]) / trunk,
                "waist to trunk": 2 * abs(outline[4 * 4][0] - joints["Hips"][0]) / trunk, "arms to trunk": np.linalg.norm(joints["LeftHand"] - joints["LeftArm"]) / trunk}
    return {name: float(value) for name, value in out.items() if np.isfinite(value)}


# How the parts of a face and of a body may lie to one another (`ratios`), from least to most: beyond that it is no cartoon any more but a mistake. Set after the ranges of the people of
# the library had been seen, so to be set anew by eye on standard bodies of our own.
LIMITS = {"size of an eye": (0.45, 0.92), "eyes to nose": (0.22, 0.90), "nose to mouth": (0.08, 0.60), "mouth to chin": (0.22, 1.15), "width of the nose": (0.11, 0.52), "width of the mouth": (0.15, 0.62),
          "width of the jaw": (0.42, 1.30), "width at the ears": (0.85, 1.40), "mouth in the jaw": (0.20, 0.72), "nose stands out": (-0.03, 0.48), "chin stands out": (-0.40, 0.45),
          "legs to trunk": (0.95, 2.60), "shoulders to trunk": (0.35, 1.05), "arms to trunk": (0.70, 1.60)}


# ---- versions, and people nobody has seen yet

FACE, BODY = "face", "body"
WHAT = (FACE, BODY, "skin", "hair", "clothes", "worn")          # what may be another, in the order it is thrown: hair suits a skin, and what is worn suits both and the clothes
MADE_WITH = {"skin": "skin", "hair": "hair", "clothes": "top", "worn": "worn"}          # which part of a figure the file makes that throws it
WORDS = {"skin": ("tone", "eyes", "freckles", "blush", "wrinkles", "old"), "hair": ("hair", "scalp", "brows", "beard"), "clothes": ("outfit",), "worn": ("worn",)}
GREY = (176, 172, 168)
# Relatives: how far each part of them goes from who one starts from to a stranger, what is laid on that, and which way in age.
RELATIVES = {"sibling": (0.35, {}, 0), "child": (0.40, kinds.CHILD, -1), "parent": (0.40, kinds.AGES["old"][1], 1), "older": (0.0, kinds.AGES["old"][1], 1)}


@dataclass
class Version:
    """Another one: `person`, their whole document; `changes` {path: value}, what is said otherwise there, for `Editor.change_all`; `says` what of that one sees first, in a few words, (Portuguese,
    English) each; `seed` by which it was thrown."""
    seed: tuple
    person: object
    changes: dict
    says: list


def may_change(makers=None):
    """{word of WHAT: who throws it}: what can be another here today. Face and body always (None: that is done here), the rest as soon as the file that makes those pieces has a
    `by_lot(dice, person, much)`, which gives {path: value}: up to a third of `much` other colours and sizes of what somebody has, more for each further step, at 1 all of it anew."""
    if makers is None:
        from core.toon import workshop
        makers = workshop.makers()
    return {FACE: None, BODY: None, **{word: makers[part].by_lot for word, part in MADE_WITH.items() if hasattr(makers.get(part), "by_lot")}}


def locked_in(person):
    """The places of a document nothing here may touch: "shape.nose_wide", "hair.colour", "worn.glasses"."""
    return tuple(person.said("mix.locked") or ())


class Lot:
    """Versions of somebody and people nobody has seen yet. `person` is the document as it is now, `makers` {part: file} who makes the pieces (None: whoever is there)."""

    def __init__(self, kin, person, makers=None, stopped=None):
        """`stopped`, if there is one, is asked between two throws: once it says yes nothing comes out any more."""
        self.kin, self.person, self.by_lot, self.stopped = kin, person.copy(), may_change(makers), stopped or (lambda: False)

    # ---- six at once

    def versions(self, seed, much=0.4, what=None, new=False, count=6, still=()):
        """`count` versions of who one starts from that are as different from them and from each other as `much` allows; `new`: strangers of any age. `what` are the words of WHAT that may be
        another (None: all there are), `still` the families of `kinds.FAMILIES` that stay all the same. The same seed gives the same ones; none, where nothing is left that may change."""
        what = list(self.by_lot if what is None else what)
        # Each of them has a part of its own in which it goes further than in the others. Strangers are others all over.
        themes = [name for name, one in kinds.FAMILIES.items() if one.tab in what and name not in still and name != "ears"]
        themes = [] if new or not much else [themes[number] for number in np.random.default_rng([seed, 2]).permutation(len(themes))]
        return self._apart(lambda number: self.version((seed, number), much, what, new, still, theme=themes[number % count % len(themes)] if themes else None), count * 3, count, bool(themes))

    def relatives(self, seed, kind, what=None, count=6, still=()):
        """`count` siblings, children, parents of theirs, or themselves when they are older."""
        return self._apart(lambda number: self.relative((seed, number), kind, what, still), count * 2, count)

    def told(self, seed, told, count=6):
        """`count` people who fit what was said of them (`core/toon/describe.py`: `kinds`, `values`, `words`, `years`); all that was not said is thrown."""
        return self._apart(lambda number: self.version((seed, number), 1.0, None, True, (), told), count * 5 // 2, count)

    def understood(self, told):
        """The words of a description that can be seen on the screen today, and those nobody makes here yet: ({path: value}, [word of WHAT, ...])."""
        of = {path: word for word, paths in WORDS.items() for path in paths}
        there = {path: value for path, value in told.words.items() if self.by_lot.get(of.get(path.split(".")[0]))}
        return there, list(dict.fromkeys(of.get(path.split(".")[0], path) for path in told.words if path not in there and path.split(".")[0] not in ("sex", "name", "years", "form")))

    def _apart(self, throw, tries, count, by_theme=False):
        """Of so many throws the ones that are most unlike each other, and unlike who one starts from; `by_theme`: one of each theme, which come round every `count` throws."""
        tried = []
        for number in range(tries):
            if self.stopped():
                return []
            tried.append((number % count, throw(number)))
        there, left, picked = [self.person.shape()], [(theme, one, one.person.shape()) for theme, one in tried if one.person != self.person], []
        while left and len(picked) < count:
            best = max(range(len(left)), key=lambda number: min(self._far(left[number][2], other) for other in there))
            theme, one, after = left.pop(best)
            there.append(after)
            picked.append(one)
            others = [one for one in left if one[0] != theme]
            left = others if by_theme and others else left
        for one, words in zip(picked, tell_apart(self.kin, self.person, [one.person for one in picked])):
            one.says = words
        return picked

    def _far(self, one, other):
        """How unlike two of them are, where no part counts for more than what one sees at once: two people are not told apart by the width of the jaw alone."""
        return float(np.sqrt(sum(min(part, 1.0) ** 2 for part in self.kin.unlike_by_part(one, other).values())))

    # ---- one of them

    def version(self, seed, much=0.4, what=None, new=False, still=(), told=None, theme=None):
        what, dice = self.by_lot if what is None else what, np.random.default_rng([*seed, 1])
        years = getattr(told, "years", None)
        if years is not None:
            from core.toon import describe
        values, age = self._shape(seed, much, what, still, "grown" if not new or years is not None else None, describe.aged(years) if years is not None else None, told, theme)
        words = {"old": age == "old" or None} if new and "skin" in what and self.by_lot.get("skin") else {}
        return self._told(seed, what, values, words, dice, much, self.understood(told)[0] if told else {})

    def relative(self, seed, kind, what=None, still=()):
        what, dice = self.by_lot if what is None else what, np.random.default_rng([*seed, 1])
        much, laid, way = RELATIVES[kind]
        values, _ = self._shape(seed, much, what, still, "grown", laid)
        words = {}
        if "skin" in what and self.by_lot.get("skin") and way:
            words |= {"old": True, "wrinkles": round(0.55 + 0.25 * dice.random(), 2)} if way > 0 else {"old": None, "wrinkles": None}
        if "hair" in what and self.by_lot.get("hair") and way:
            words |= self._grey(0.45 + 0.5 * dice.random()) if way > 0 else {"beard": None}
        return self._told(seed, what, values, words, dice, 0.0 if way else much)

    def _shape(self, seed, much, what, still, age, laid=None, told=None, theme=None):
        """{slider: value} without a fault, for the sliders of the tabs in `what`, and how old that is; of up to forty throws the first that has none, each a little nearer to who one starts from."""
        marks, now, locked = self.kin.base.marks, self.person.shape(), locked_in(self.person)
        own, family = kinds.of_their_own(marks), kinds.OF
        free = [name for name in self.kin.names if shape.SLIDERS[name].tab in what and family.get(name) not in still and f"shape.{name}" not in locked]
        opened = BODY in what and "shape.arms_open" not in locked
        for throw in range(40 if free else 0):
            dice, less = np.random.default_rng([*seed, 0, throw]), 0.95 ** throw
            other = kinds.stranger(dice, self.kin.base.sex == "female", age, told and told.kinds, told and told.values)
            # Each part by a share of its own: what makes a sister is that the nose is hers and the eyes are the same.
            said = {slider for name in told.kinds for slider in kinds.FAMILIES[name].moved} | set(told.values) if told else set()
            shares = {name: less * much ** float(np.exp(dice.normal(0, 0.7))) if much else 0.0 for name in kinds.FAMILIES}
            if theme:
                shares = {name: 0.85 * share for name, share in shares.items()} | {theme: less * much ** 0.5}
            out = dict(now)
            for name in free:
                share = 1.0 if name in said else shares.get(family.get(name), less * much)
                value = (1 - share) * now.get(name, 0.0) + share * (other.values.get(name, 0.0) - own.get(name, 0.0)) + less * (laid or {}).get(name, 0.0)
                out[name] = round(float(np.clip(value, *self.kin.base_ends(name))), 3)
            out = {name: value for name, value in out.items() if abs(value) >= 0.01}
            if theme and throw < 12 and self.kin.unlike_by_part(out, now)[theme] < 0.35 * much or self.kin.faults(out):
                continue
            missing = 0.0
            if opened and self.kin.hang is not None:
                out, missing = self.kin.hang.opened(out, self.kin.base_ends("arms_open")[1])
            elif opened:
                out = self.kin.with_room(out)
            if missing < 0.004:
                return {name: out.get(name) for name in [*free, *(["arms_open"] if opened else [])]}, other.age
        return {}, "grown"

    def _told(self, seed, what, values, words, dice, much, said=None):
        """The whole of it as changes: the shape, and then what the files throw that make the other parts, each knowing what came before it."""
        out = {**{f"shape.{name}": value for name, value in values.items()}, **words}
        after = self.person.copy()
        for path, value in out.items():
            after.set(path, value)
        for word in WHAT:
            if word in what and self.by_lot.get(word) and much:
                for path, value in self._unlocked(self.by_lot[word](dice, after.copy(), much)).items():
                    out[path] = value
                    after.set(path, value)
        for path, value in self._unlocked(said or {}).items():
            out[path] = value
            after.set(path, value)
        return Version(seed, after, out, [])

    def _unlocked(self, changes):
        """These changes without what is locked; what is locked inside of something that is another now is said again as it was."""
        out = dict(changes)
        for lock in locked_in(self.person):
            for path, value in list(out.items()):
                if path == lock or path.startswith(f"{lock}.") or lock.startswith(f"{path}.") and not isinstance(value, dict):
                    del out[path]
                elif lock.startswith(f"{path}."):
                    out[lock] = self.person.said(lock)
        return out

    def _grey(self, much):
        """Hair, brows and beard on the way to grey: brows go last."""
        out = {}
        for word, share in (("hair", much), ("beard", much), ("brows", 0.6 * much)):
            colour = self.person.get(f"{word}.colour")
            if colour:
                out[f"{word}.colour"] = [int(round((1 - share) * one + share * grey)) for one, grey in zip(colour, GREY)]
        return out


def whose(person, what):
    """The changes that give somebody the skin, the hair, the clothes or the worn things of `person` (a document)."""
    return {word: person.said(word) for word in WORDS[what]}


# ---- what is another now, in words

# What a slider is about, by the beginning of its name, the longest first: (Portuguese, English). The ends of the slider say how it is.
ABOUT = {"nose_tip": ("ponta do nariz", "nose tip"), "nose_wings": ("asas do nariz", "nostrils"), "nose": ("nariz", "nose"), "nostrils": ("narinas", "nostrils"), "eyes": ("olhos", "eyes"),
         "brow_bone": ("osso da sobrancelha", "brow bone"), "brows": ("sobrancelhas", "brows"), "mouth_corners": ("cantos da boca", "corners of the mouth"), "mouth_bow": ("arco do lábio", "lip bow"),
         "mouth": ("boca", "mouth"), "lip_upper": ("lábio de cima", "upper lip"), "lip_lower": ("lábio de baixo", "lower lip"), "ears": ("orelhas", "ears"), "face": ("rosto", "face"),
         "cheekbones": ("maçãs do rosto", "cheekbones"), "cheeks": ("bochechas", "cheeks"), "jaw_corner": ("canto do maxilar", "corner of the jaw"), "jaw": ("maxilar", "jaw"), "chin": ("queixo", "chin"),
         "under_chin": ("papada", "double chin"), "forehead": ("testa", "forehead"), "temples": ("têmporas", "temples"), "skull": ("crânio", "skull"), "head": ("cabeça", "head"),
         "neck": ("pescoço", "neck"), "shoulders": ("ombros", "shoulders"), "torso": ("tronco", "trunk"), "chest": ("peito", "chest"), "bust": ("busto", "bust"), "back": ("costas", "back"),
         "waist": ("cintura", "waist"), "belly": ("barriga", "belly"), "hips": ("quadril", "hips"), "buttocks": ("bumbum", "buttocks"), "upper_arms": ("braços", "arms"), "forearms": ("antebraços", "forearms"),
         "wrists": ("punhos", "wrists"), "arms": ("braços", "arms"), "hands": ("mãos", "hands"), "legs": ("pernas", "legs"), "thighs": ("coxas", "thighs"), "knees": ("joelhos", "knees"),
         "calves": ("panturrilhas", "calves"), "ankles": ("tornozelos", "ankles"), "feet": ("pés", "feet")}
LARGER = {"grande": "maior", "grandes": "maiores", "pequeno": "menor", "pequena": "menor", "pequenos": "menores", "pequenas": "menores"}
OF_ALL = {"tall": (("mais baixo", "shorter"), ("mais alto", "taller")), "weight": (("mais magro", "thinner"), ("mais gordo", "heavier")), "muscle": (("menos músculos", "less muscle"), ("mais músculos", "more muscle"))}


def _changed(kin, before, after):
    """{slider: how much more of it one sees (less than nothing: less of it)}; a slider of one side counts as half of both."""
    was, now, out = before.shape(), after.shape(), {}
    for name in {**was, **now}:
        base, change = re.sub("_(left|right)$", "", name), now.get(name, 0.0) - was.get(name, 0.0)
        if base in kin.index and change:
            # How tall somebody is counts for nothing in `sees`, for nobody else stands beside them there. Beside each other it is seen.
            size = 0.5 if base == "tall" else float(np.sqrt(kin.sees[kin.index[base], kin.index[base]]))
            out[base] = out.get(base, 0.0) + change * size * (0.5 if base != name else 1.0)
    return out


def _about(name):
    return next((words for start, words in sorted(ABOUT.items(), key=lambda pair: -len(pair[0])) if name.startswith(start)), None) or OF_ALL[name]


def _best(changed, scores, woman):
    """[(score, what it is about, words)], the greatest first, of each thing one word."""
    seen = {}
    for name, score in scores.items():
        about = _about(name)
        if score > seen.get(about, (0,))[0]:
            seen[about] = score, about, _said(shape.SLIDERS[name], about if name not in OF_ALL else None, changed[name] > 0, woman)
    return sorted(seen.values(), key=lambda one: -one[0])


def in_words(kin, before, after, most=4):
    """What somebody sees first when `before` becomes `after` (two documents): [(Portuguese, English)], what is seen most first, of each thing one word."""
    changed = _changed(kin, before, after)
    return _put_on(before, after) + [words for _, _, words in _best(changed, {name: abs(much) for name, much in changed.items() if abs(much) > 0.1}, after.get("sex") == "female")[:most]]


def tell_apart(kin, before, several, most=4):
    """The same for several that are looked at beside each other: of each first what the others have not. That all of them have a broader jaw than who one started from helps nobody to choose."""
    changed, found = [_changed(kin, before, one) for one in several], []
    for number, mine in enumerate(changed):
        others = [one for other, one in enumerate(changed) if other != number]
        scores = {}
        for name, much in mine.items():
            more = (much - np.mean([one.get(name, 0.0) for one in others]) if others else much) * np.sign(much)
            if abs(much) > 0.1 and more > 0.05:
                scores[name] = more
        best = _best(mine, scores, several[number].get("sex") == "female")
        found.append(best or _best(mine, {name: abs(much) for name, much in mine.items() if abs(much) > 0.05}, several[number].get("sex") == "female"))
    # Who has the strongest word takes it; what is said first of one is said first of no other, as long as there is something else to say.
    first, taken = {}, set()
    for score, number, about, words in sorted(((score, number, about, words) for number, best in enumerate(found) for score, about, words in best), key=lambda one: -one[0]):
        if number not in first and about not in taken:
            first[number] = words
            taken.add(about)
    out = []
    for number, best in enumerate(found):
        words = [words for _, _, words in best]
        words = [first[number], *(one for one in words if one != first[number])] if number in first else words
        out.append(_put_on(before, several[number]) + words[:most])
    return out


def _said(one, about, more, woman):
    if about is None:
        portuguese, english = OF_ALL[one.name][more]
        return (portuguese[:-1] + "a" if woman and portuguese[-1] == "o" else portuguese), english
    portuguese, english = one.ends["pt"][more], one.ends["en"][more]
    if not portuguese.startswith(("com ", "para ", "bem ", "de ")):
        portuguese = LARGER.get(portuguese, f"mais {portuguese}")
    return f"{about[0]} {portuguese}", f"{about[1]} {english}" if " " in english else f"{english} {about[1]}"


def _put_on(before, after):
    """The things somebody has on now that they had not before."""
    if before.get("worn") == after.get("worn"):
        return []
    try:
        from core.toon.parts.worn import THINGS, worn_by
    except ImportError:
        return []
    had = worn_by(before)
    new = [tuple(word.lower() for word in THINGS[name].label) for name in worn_by(after) if name not in had]
    gone = [(f"sem {THINGS[name].label[0].lower()}", f"no {THINGS[name].label[1].lower()}") for name in had if name not in worn_by(after)]
    return new or gone[:1]


# ---- for a document

def one_of_each(entries):
    """Of the people of a library those to start from, and of who is there in several looks the first: the face would count twice."""
    out = {}
    for entry in entries:
        if not entry.own:
            who = re.sub("^cast-", "", entry.name)
            out.setdefault(who.rsplit("-", 1)[0] if who.startswith("rio-") else who, entry)
    return list(out.values())


def parts_of(told):
    """What `Kin.mixed` asks for, from the word `mix.of` of a document: [{"who": a name of the library, "share": 0..1, a region: 0..1}, ...]. Who is not there any more counts for nothing."""
    out = [(known(one["who"]), float(one.get("share", 0)), {word: float(one[word]) for word in REGIONS if word in one}) for one in told or []]
    return [one for one in out if one[0] is not None]


def changes(kin, person, told):
    """What changes in the document of `person`, {path: value}, when their mixture becomes `told`. What was set by hand stays, on top of the mixture."""
    before, after, now = kin.mixed(parts_of(person.said("mix.of"))), kin.mixed(parts_of(told)), person.shape()
    out = {"mix.of": told or None}
    for name in sorted({*before, *after}):
        value = now.get(name, 0.0) + after.get(name, 0.0) - before.get(name, 0.0)
        out[f"shape.{name}"] = round(float(np.clip(value, *kin.base_ends(name))), 3) or None
    return out
