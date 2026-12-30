"""
    License information: data/licenses/makehuman_license.txt

    The same person with fewer triangles, and in fewer strokes, for a crowd or for a telephone. Made from the finished GLB, without Blender.

        beside("ana.glb", (0.5, 0.2))      # ana-balanced.glb with half of the triangles, ana-low.glb with a fifth; gives back what came out (`Light.told`)

    All bones, clips and expressions stay. A point is never moved and never made: one that is not needed is taken out, and its triangles are drawn to one of its neighbours
    (`Thinner`). So everything a point has (its bones and shares, its place on the map, what each expression does to it) is right as it is. Which one goes next is told by how
    far the surface would come away from where it was: not only at rest but in some moments of the clips and in some expressions too, and by how far the picture on it would
    slide, which counts where there is something to see: letters, stripes, the edge of a beard.

    What had a map each gets one for all (`Atlas`), and the game draws in one stroke what stands still in the face and in another what moves there. The points of the hair are
    marked with `_HAIR`, so that a game can give each of a crowd another colour of hair without another file.
"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.toon import build
from core.toon.figure import Figure, cross, length_one

# By their share of the triangles: how the game calls such files, the greatest side of the map, how fine a map is taken over, and whether eyes and mouth keep a stroke of their
# own. From near a game looks for the eyes, to give them a light, and hides teeth and tongue while the mouth is shut; in a crowd it is quicker to draw all in one.
KINDS = ((0.35, SimpleNamespace(name="balanced", side=2048, fine=1.0, apart=True)), (0.0, SimpleNamespace(name="low", side=1024, fine=0.5, apart=False)))
# How much a mistake counts, by where it is. It counts by the size of the surface as well, so what is small and yet seen has to say so: a brow four millimetres thick that loses two
# of them, a tooth beside a gap, the rim of a collar, which must stay as round as the neck in it or the neck comes through.
COUNTS = {"eyes": 6.0, "brows": 40.0, "lashes": 40.0, "mouth": 5.0}
FACE, HANDS, HEMS = 12.0, 3.0, 5.0
# Cloth ends where bare skin is nearer than this (metres).
HEM = 0.012
# What is torn when it gets too few of its own: so much of it stays (a share, and at the least so many triangles), as long as all of these take no more than a third of what is left.
STAYS = {"brows": (0.3, 240), "lashes": (0.3, 240), "mouth": (0.45, 180)}
# Expressions at their full weight in which it is measured as well: what has to close, and what goes furthest.
SHOWN = (("eyeBlinkLeft", "eyeBlinkRight"), ("jawOpen",), ("viseme_aa", "eyeSquintLeft", "eyeSquintRight"), ("mouthSmileLeft", "mouthSmileRight", "browInnerUp"), ("mouthPucker", "browDownLeft", "browDownRight"))
# A point that an expression moves by less than this stands still (metres).
MOVES = 1e-4


# ---- fewer triangles

def planes(corners, much):
    """For triangles (n x 3 x 3) the sum by which one knows how far a point is from their planes, ten numbers each, times `much` and their size."""
    normal = cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(normal, axis=1)
    return walls(normal / np.maximum(size, 1e-18)[:, None], corners[:, 0], much * size / 2)


def walls(normal, through, much):
    x, y, z = normal.T
    far = -(normal * through).sum(axis=1)
    return much[:, None] * np.stack([x * x, x * y, x * z, y * y, y * z, z * z, x * far, y * far, z * far, far * far], axis=1)


def powers(points):
    """What the ten numbers of `planes` are multiplied with."""
    x, y, z = points.T
    return np.stack([x * x, 2 * x * y, 2 * x * z, y * y, 2 * y * z, z * z, 2 * x, 2 * y, 2 * z, np.ones(len(points))], axis=1)


def slides(corners, map_, much):
    """The same for the picture on a surface: how far (in metres) it would slide at a point that has another place on the map than the surface has there. Nineteen numbers."""
    one, two, a = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], map_[:, 0]
    first, second = map_[:, 1] - a, map_[:, 2] - a
    long1, long2, both = (one * one).sum(axis=1), (two * two).sum(axis=1), (one * two).sum(axis=1)
    whole = long1 * long2 - both ** 2
    flat, good = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]), whole > 1e-20
    whole = np.where(good, whole, 1.0)
    up, across = (long2[:, None] * one - both[:, None] * two) / whole[:, None], (long1[:, None] * two - both[:, None] * one) / whole[:, None]
    # The way each of the two numbers of the map grows on the surface, and what it is at the origin.
    ways = [first[:, side, None] * up + second[:, side, None] * across for side in (0, 1)]
    at = [a[:, side] - (ways[side] * corners[:, 0]).sum(axis=1) for side in (0, 1)]
    metres = np.where(good & (flat > 1e-9), np.sqrt(np.where(good, whole, 0.0)) / np.maximum(flat, 1e-9), 0.0)
    much = much * np.sqrt(np.where(good, whole, 0.0)) / 2 * np.minimum(metres, 25.0)
    (x, y, z), (u, v, w) = ways[0].T, ways[1].T
    return much[:, None] * np.stack([x * x + u * u, x * y + u * v, x * z + u * w, y * y + v * v, y * z + v * w, z * z + w * w, x * at[0] + u * at[1], y * at[0] + v * at[1], z * at[0] + w * at[1],
                                     at[0] ** 2 + at[1] ** 2, x, y, z, at[0], u, v, w, at[1], np.ones(len(much))], axis=1)


def laid_on(points, map_):
    """What the nineteen numbers of `slides` are multiplied with."""
    u, v = map_.T
    return np.concatenate([powers(points), -2 * u[:, None] * points, -2 * u[:, None], -2 * v[:, None] * points, -2 * v[:, None], (u * u + v * v)[:, None]], axis=1)


def gathered(places, values, count):
    """The sum of the rows of `values` for each of `count` places."""
    return np.stack([np.bincount(places, column, minlength=count) for column in values.T], axis=1)


def spread(starts, counts):
    """All numbers of some stretches one after the other, and which stretch each is of."""
    owner = np.repeat(np.arange(len(counts)), counts)
    return np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(starts, counts), owner


def rim_of(points, triangles):
    """The points at the edges that only one triangle has."""
    from core.toon.figure import places_of
    place, ends = places_of(points), np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    at = place[ends].astype(np.int64)
    _, first, count = np.unique(at.min(axis=1) * (int(place.max()) + 1) + at.max(axis=1), return_index=True, return_counts=True)
    return np.unique(ends[first[count == 1]])


class Thinner:
    """Takes points out of a net of triangles, the least missed first. `poses` are the points in some poses (n x 3 each, metres; the first at rest), `map_` their places on the
    map; `kinds` says which piece each is of: no two grow together. `counts`: how much a mistake at a triangle counts; `seen`: how much its picture shows a slide (0 to 1)."""
    # A triangle may not turn by more than this (the cosine), a round touches this share of the points.
    TURN, ROUND = 0.35, 0.35

    def __init__(self, poses, map_, triangles, kinds, counts, seen):
        import toon_glb
        self.poses, self.map, self.triangles = [np.asarray(pose, float) for pose in poses], np.asarray(map_, float), np.asarray(triangles, np.int64)
        # Points that are one but for the map: a seam runs through them.
        self.place = toon_glb.places(*self.poses, np.repeat(np.asarray(kinds, float)[:, None], 3, axis=1))
        self.count = int(self.place.max()) + 1
        self.at = np.zeros((len(self.poses), self.count, 3))
        for number, pose in enumerate(self.poses):
            self.at[number, self.place] = pose
        corners, places = self.triangles, self.place[self.triangles]
        self.known = []
        rim = self._rim(places)
        for number, pose in enumerate(self.at):
            found = planes(pose[places], counts)
            found = gathered(places.ravel(), np.repeat(found, 3, axis=0), self.count)
            # An edge with nothing beyond it (a hem, a neck) is held by a wall that stands on it.
            one, two, of = rim
            along, (a, b, c) = pose[two] - pose[one], pose[places[of]].transpose(1, 0, 2)
            wall = walls(length_one(cross(along, cross(b - a, c - a))), pose[one], 2.0 * counts[of] * (along ** 2).sum(axis=1))
            self.known.append(found + gathered(np.concatenate([one, two]), np.concatenate([wall, wall]), self.count))
        found = slides(self.poses[0][corners], self.map[corners], counts * seen)
        self.slid = gathered(corners.ravel(), np.repeat(found, 3, axis=0), len(self.place))
        self.powers, self.laid = [powers(pose) for pose in self.at], laid_on(self.poses[0], self.map)
        self.refused, self.asked = np.zeros(0, np.int64), None
        self.kind = np.zeros(self.count, int)
        self.kind[self.place] = kinds
        self.stays = np.zeros(int(self.kind.max()) + 1, int)

    def _rim(self, places):
        """The edges that only one triangle has: their two ends, and that triangle."""
        ends = np.concatenate([places[:, [0, 1]], places[:, [1, 2]], places[:, [2, 0]]])
        _, first, count = np.unique(ends.min(axis=1) * self.count + ends.max(axis=1), return_index=True, return_counts=True)
        alone = first[count == 1]
        return ends[alone, 0], ends[alone, 1], alone % len(places)

    def to(self, wanted):
        """Goes on until no more than `wanted` triangles are left, or nothing can go any more. Gives back the triangles."""
        idle = 0
        while len(self.triangles) > wanted and idle < 3:
            idle = 0 if self._round(wanted, self.ROUND if not idle else 1.0) else idle + 1
        return self.triangles

    def _round(self, wanted, share):
        """Many points at once that have nothing to do with each other. Gives back how many went, or were tried."""
        corners, count = self.triangles, self.count
        begin, end = corners[:, [0, 1, 2, 1, 2, 0]].ravel(), corners[:, [1, 2, 0, 0, 1, 2]].ravel()
        code = self.place[begin] * count + self.place[end]
        order = np.argsort(code)
        code, begin, end = code[order], begin[order], end[order]
        first = np.flatnonzero(np.concatenate([[True], code[1:] != code[:-1]]))
        often = np.diff(np.append(first, len(code)))
        second = first + (often > 1)
        edge = code[first]
        from_, to = np.divmod(edge, count)
        a1, a2, b1, b2 = begin[first], begin[second], end[first], end[second]
        live = np.zeros(len(self.place), bool)
        live[corners] = True
        sides = np.bincount(self.place[live], minlength=count)
        rim, odd = np.zeros(count, bool), np.zeros(count, bool)
        rim[from_[often == 1]] = True
        odd[from_[often > 2]] = True
        # Every side of a seam at the one has to have its side at the other, and an edge with nothing beyond it is only shortened along itself.
        may = (often <= 2) & (1 + (a1 != a2) == sides[from_]) & ((a1 != a2) | (b1 == b2)) & (~rim[from_] | (often == 1)) & ~odd[from_]
        if len(self.refused):
            may &= self.refused[np.minimum(np.searchsorted(self.refused, edge), len(self.refused) - 1)] != edge
        # What has only what has to stay of it is left alone.
        spare = np.bincount(self.kind[self.place[corners[:, 0]]], minlength=len(self.stays)) - self.stays
        may = np.flatnonzero(may & (spare[self.kind[from_]] > 0))
        if not len(may):
            return 0
        cost = np.full(len(edge), np.nan)
        if self.asked is not None:
            # Where nothing went in the last round all costs what it did.
            old, known, went = self.asked
            place = np.minimum(np.searchsorted(old, edge), len(old) - 1)
            cost = np.where((old[place] == edge) & ~went[from_], known[place], np.nan)
        new = may[np.isnan(cost[may])]
        cost[new] = self._cost(a1[new], a2[new], b1[new], b2[new], from_[new], to[new])
        # The best way for each point, and of these the cheapest.
        order = may[np.argsort(cost[may])]
        _, best = np.unique(from_[order], return_index=True)
        best = order[np.sort(best)][:max(int(share * len(best)), 60)]
        # Of two neighbours only the better one goes, only one goes to a place, and no two that would lay the same triangle.
        starts, rank = np.searchsorted(from_, np.arange(count + 1)), np.arange(len(best))
        gone, kept, late = np.full(count, len(best)), np.full(count, len(best)), np.zeros(len(best), bool)
        gone[from_[best]] = rank
        np.minimum.at(kept, to[best], rank)
        numbers, owner = spread(starts[from_[best]], starts[from_[best] + 1] - starts[from_[best]])
        near = to[numbers]
        late[owner[gone[near] < owner]] = True
        late |= kept[to[best]] < rank
        there = np.where(late[np.minimum(kept[near], len(best) - 1)] | (kept[near] == len(best)), -1, kept[near])
        pairs = (there >= 0) & (there != owner)
        one, two = owner[pairs], there[pairs]
        late[np.maximum(one, two)[np.isin(one * len(best) + two, two * len(best) + one)]] = True
        some = best[~late]
        some = some[:int(np.searchsorted(np.cumsum(often[some]), 1.3 * (len(corners) - wanted))) + 1]
        fine = self._fits(from_[some], to[some], often[some], edge, from_, to, starts)
        bad, taken = edge[some[~fine]], some[fine]
        for kind in np.flatnonzero(self.stays):
            mine = self.kind[from_[taken]] == kind
            taken = taken[~mine | (np.cumsum(often[taken] * mine) <= spare[kind] + 1)]
        taken = taken[:max(int(np.searchsorted(np.cumsum(often[taken]), len(corners) - wanted)) + 1, 1)]
        went = np.zeros(count, bool)
        went[from_[taken]] = went[to[taken]] = True
        went[to[spread(starts[from_[taken]], starts[from_[taken] + 1] - starts[from_[taken]])[0]]] = True
        self.asked = edge, cost, went
        self.refused = np.union1d(self.refused, bad)
        self.refused = self.refused[~(went[self.refused // count] | went[self.refused % count])]
        for known in self.known:
            known[to[taken]] += known[from_[taken]]
        self.slid[b1[taken]] += self.slid[a1[taken]]
        two = taken[a1[taken] != a2[taken]]
        self.slid[b2[two]] += self.slid[a2[two]]
        now = np.arange(len(self.place))
        now[a1[taken]], now[a2[taken]] = b1[taken], b2[taken]
        corners = now[corners]
        places = self.place[corners]
        self.triangles = corners[(places[:, 0] != places[:, 1]) & (places[:, 1] != places[:, 2]) & (places[:, 2] != places[:, 0])]
        return len(some)

    def _cost(self, a1, a2, b1, b2, gone, kept):
        """What it costs that the points `gone` go to `kept`: `a1` and `a2` are the points of the file on the two sides of the edge, `b1` and `b2` those they become."""
        cost = sum(np.einsum("ij,ij->i", known[gone], power[kept]) for power, known in zip(self.powers, self.known))
        cost += np.einsum("ij,ij->i", self.slid[a1], self.laid[b1])
        two = np.flatnonzero(a1 != a2)
        cost[two] += np.einsum("ij,ij->i", self.slid[a2[two]], self.laid[b2[two]])
        return cost

    def _fits(self, gone, kept, often, edge, from_, to, starts):
        """Whether the net stays a net and no triangle turns over if `gone` go to `kept`."""
        many = starts[gone + 1] - starts[gone]
        numbers, owner = spread(starts[gone], many)
        # Neighbours of both: exactly those across the triangles that vanish.
        wanted = kept[owner] * self.count + to[numbers]
        both = np.bincount(owner, edge[np.minimum(np.searchsorted(edge, wanted), len(edge) - 1)] == wanted, minlength=len(gone))
        fine = (both == often) & (many + starts[kept + 1] - starts[kept] - 2 * often <= 14)
        places, whose = self.place[self.triangles], np.full(self.count, -1)
        whose[gone] = np.arange(len(gone))
        rows, corner = np.nonzero(whose[places] >= 0)
        of = whose[places[rows, corner]]
        stays = fine[of] & (places[rows] != kept[of][:, None]).all(axis=1)
        rows, corner, of = rows[stays], corner[stays], of[stays]
        old = places[rows]
        new = old.copy()
        new[np.arange(len(new)), corner] = kept[of]
        for number, pose in enumerate(self.at):
            before, after = pose[old], pose[new]
            one, two = (cross(three[:, 1] - three[:, 0], three[:, 2] - three[:, 0]) for three in (before, after))
            long1, long2 = np.linalg.norm(one, axis=1), np.linalg.norm(two, axis=1)
            bad = ((one * two).sum(axis=1) < self.TURN * long1 * long2) & (long1 > 1e-10)
            if number == 0:
                # No needles, but where there were some.
                thin = [size / np.maximum(sum(((three[:, side] - three[:, side - 1]) ** 2).sum(axis=1) for side in range(3)), 1e-18) for size, three in ((long1, before), (long2, after))]
                bad |= (thin[1] < 0.03) & (thin[1] < 0.7 * thin[0])
            fine[of[bad]] = False
        return fine


# ---- one map for all

def to_light(values):
    values = np.asarray(values, np.float32) / 255
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def to_eye(values):
    values = np.clip(values, 0, 1)
    return np.round(255 * np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055)).astype(np.uint8)


def laid_out(sizes, side):
    """Places for these (width, height) in a square of that side, the tallest first and row by row: [(x, y)], or None if they do not fit."""
    out, x, y, high = [None] * len(sizes), 0, 0, 0
    for number in sorted(range(len(sizes)), key=lambda number: (-sizes[number][1], -sizes[number][0])):
        width, height = sizes[number]
        if x + width > side:
            x, y, high = 0, y + high, 0
        if x + width > side or y + height > side:
            return None
        out[number], x, high = (x, y), x + width, max(high, height)
    return out


class Atlas:
    """The maps of many pieces in one. Of each only the part is taken that its triangles use; `edge` pixels around it say the same as its rim, so that nothing of a neighbour
    is seen from afar."""
    EDGE = 8

    def __init__(self, pieces, maps, side, fine):
        """`pieces` in their order, `maps` the places on the old map that each uses (n x 2)."""
        self.cells, wanted = [], []
        for piece, map_ in zip(pieces, maps):
            image = piece.image
            low, high = (np.clip(map_.min(axis=0), 0, 1), np.clip(map_.max(axis=0), 0, 1)) if image is not None else (np.zeros(2), np.ones(2))
            size = np.maximum(np.ceil((high - low) * image.shape[1::-1] * fine), 8) if image is not None else np.array([8, 8])
            wanted.append(size)
            self.cells.append(SimpleNamespace(piece=piece, low=low, high=high))
        edge = self.EDGE
        # The smallest square that holds all; if even the largest does not, what is largest gets smaller.
        while True:
            sizes = [tuple(int(4 * math.ceil((one + 2 * edge) / 4)) for one in size) for size in wanted]
            sides = [one for one in (256, 512, 1024, 2048, 4096) if one <= side]
            self.side, placed = next(((one, found) for one in sides for found in [laid_out(sizes, one)] if found), (None, None))
            if placed:
                break
            largest = max(range(len(wanted)), key=lambda number: wanted[number].prod())
            wanted[largest] = np.floor(wanted[largest] * 0.85)
        for cell, (width, height), (x, y) in zip(self.cells, sizes, placed):
            cell.x, cell.y, cell.width, cell.height = x, y, width, height

    def map(self, number, map_):
        """Where the places of a piece lie on the common map."""
        cell = self.cells[number]
        share = np.clip((map_ - cell.low) / np.maximum(cell.high - cell.low, 1e-9), 0, 1) if cell.piece.image is not None else np.full((len(map_), 2), 0.5)
        return (np.array([cell.x, cell.y]) + self.EDGE + share * (np.array([cell.width, cell.height]) - 2 * self.EDGE)) / self.side

    def _taken(self, cell, picture, out, scale=1):
        """That part of a picture, as large as its cell with the rim around it."""
        high, wide = picture.shape[:2]
        width, height, edge = cell.width // scale, cell.height // scale, self.EDGE / scale
        step = (cell.high - cell.low) * (wide, high) / (np.array([width, height]) - 2 * edge)
        small = picture
        if step.max() > 1.0:
            # Made smaller first, and smoothly: else letters lose their edges.
            shrink = np.maximum(step, 1.0)
            small = cv2.resize(picture, (max(int(round(wide / shrink[0])), 1), max(int(round(high / shrink[1])), 1)), interpolation=cv2.INTER_AREA)
        ratio = np.array([small.shape[1] / wide, small.shape[0] / high])
        x, y = ((cell.low[side] * (wide, high)[side] + (np.arange((width, height)[side]) + 0.5 - edge) * step[side]) * ratio[side] - 0.5 for side in (0, 1))
        x, y = (np.clip(one, (cell.low[side] * (wide, high)[side]) * ratio[side], (cell.high[side] * (wide, high)[side]) * ratio[side] - 1) for side, one in enumerate((x, y)))
        found = cv2.remap(small, *(one.astype(np.float32) for one in np.meshgrid(x, y)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[cell.y // scale:cell.y // scale + height, cell.x // scale:cell.x // scale + width] = found.reshape(height, width, -1)

    def colour(self):
        out = np.zeros((self.side, self.side, 3), np.uint8)
        for cell in self.cells:
            piece, tint = cell.piece, np.array(cell.piece.tint[:3], np.float32) * (1 + piece_glow(cell.piece))
            if piece.image is None:
                out[cell.y:cell.y + cell.height, cell.x:cell.x + cell.width] = to_eye(tint)
                continue
            self._taken(cell, piece.image[:, :, :3], out)
            if np.abs(tint - 1).max() > 1e-3:
                here = out[cell.y:cell.y + cell.height, cell.x:cell.x + cell.width]
                here[:] = to_eye(to_light(here) * tint)
        return out

    def relief(self, scale):
        """The normal map, `scale` times smaller; None if no piece has one."""
        if all(cell.piece.relief is None for cell in self.cells):
            return None
        out = np.full((self.side // scale, self.side // scale, 3), (128, 128, 255), np.uint8)
        for cell in self.cells:
            if cell.piece.relief is not None and cell.piece.image is not None:
                self._taken(cell, cell.piece.relief[:, :, :3], out, scale)
        return out

    def roughness(self, scale):
        """How dull each is, where the format wants it (green); None if all are the same."""
        rough = lambda piece: piece.relief[:, :, 3] if piece.relief is not None and piece.relief.shape[2] == 4 else np.full((8, 8), 255, np.uint8)
        found = [np.round(rough(cell.piece) * min(float(cell.piece.rough), 1.0)).astype(np.uint8) for cell in self.cells]
        if all((one == found[0].flat[0]).all() for one in found):
            return None
        out = np.zeros((self.side // scale, self.side // scale, 3), np.uint8)
        for cell, one in zip(self.cells, found):
            self._taken(cell, np.dstack([np.zeros_like(one), one, np.zeros_like(one)]), out, scale)
        return out


def piece_glow(piece):
    return float(piece.glow or 0.0)


def contrast(image):
    """How much a picture shows if it slides, at each place (128 x 128, 0 to 1): letters and stripes do, plain cloth does not."""
    small = cv2.resize(image[:, :, :3], (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    steps = sum(cv2.Sobel(small, cv2.CV_32F, *way, ksize=3).max(axis=2) ** 2 + cv2.Sobel(-small, cv2.CV_32F, *way, ksize=3).max(axis=2) ** 2 for way in ((1, 0), (0, 1))) ** 0.5
    return np.clip(cv2.dilate(steps, np.ones((5, 5), np.uint8))[::2, ::2] / 250, 0.02, 1.0)


# ---- the whole of it

def shown(figure, keys):
    """The points at rest with these expressions at their full weight, None if the figure has none of them."""
    points, found = figure.whole.points.astype(float), False
    for piece, span, _ in figure.whole.spans:
        for key in keys:
            if key in piece.keys:
                there, ways, _ = piece.keys[key]
                points[span.start + there] += ways
                found = found or len(there) > 0
    return points if found else None


class Light:
    """One person who gets lighter: `to(share)`, the greater share first, then `write`."""
    AGAIN = 0.0015

    def __init__(self, path):
        import toon_glb
        self.path, self.source, self.figure = Path(path), toon_glb.read(str(path)), Figure.read(path)
        figure, whole = self.figure, self.figure.whole
        self.first, kinds = len(whole.triangles), np.zeros(len(whole.points), int)
        for number, (_, span, _) in enumerate(whole.spans):
            kinds[span] = number
        self.kinds = kinds
        self.expressions = [points for points in (shown(figure, keys) for keys in SHOWN) if points is not None]
        moments = build.moments(figure, 4)[1:] if figure.bones else []
        self.poses = [whole.points.astype(float), *self.expressions, *(figure.posed(figure.pose(clip, at)).astype(float) for clip, at in moments)]
        self.thinner = Thinner(self.poses, whole.uv, whole.triangles, kinds, self._counts(), self._seen())
        self.triangles, self.before = whole.triangles, None

    def _counts(self):
        """How much a mistake counts at each triangle."""
        whole, figure = self.figure.whole, self.figure
        of = np.concatenate([np.full(span.stop - span.start, COUNTS.get(piece.part, 1.0)) for piece, span, _ in whole.spans])
        if figure.bones:
            hand = np.array(["Hand" in name for name in figure.bones.names])
            of = np.maximum(of, np.where((whole.weights * hand[whole.bones]).sum(axis=1) > 0.5, HANDS, 0))
        skin = [span for piece, span, _ in whole.spans if piece.part == "skin"]
        cloth = np.concatenate([np.zeros((0, 3), int), *(whole.triangles[triangles] for piece, _, triangles in whole.spans if piece.part in ("top", "bottom"))])
        ends = whole.points[rim_of(whole.points, cloth)] if len(cloth) else np.zeros((0, 3))
        if len(ends):
            # Where a garment ends, and on the skin there: a corner less at a collar is a tooth in it.
            near = np.isfinite(cKDTree(ends).query(whole.points, distance_upper_bound=HEM)[0])
            here = np.concatenate([np.full(span.stop - span.start, piece.part in ("skin", "top", "bottom")) for piece, span, _ in whole.spans])
            of = np.where(near & here, np.maximum(of, HEMS), of)
        for piece, span, _ in whole.spans:
            if piece.part == "skin" and self.expressions:
                far = np.max([np.linalg.norm(points[span] - whole.points[span], axis=1) for points in self.expressions], axis=0)
                of[span] = np.where(far > 5 * MOVES, FACE, of[span])
            elif piece.part in ("top", "bottom", "shoes") and skin:
                near = cKDTree(np.concatenate([whole.points[one] for one in skin])).query(whole.points[span], distance_upper_bound=HEM)[0]
                of[span] = np.where(np.isfinite(near), np.maximum(of[span], HEMS), of[span])
        return of[whole.triangles].max(axis=1)

    def _seen(self):
        whole, out = self.figure.whole, np.zeros(len(self.figure.whole.triangles))
        for piece, _, triangles in whole.spans:
            if piece.image is not None and piece.uv is not None:
                much = contrast(piece.image)
                places = np.clip((whole.uv[whole.triangles[triangles]] * 128).astype(int), 0, 127)
                out[triangles] = much[places[:, :, 1], places[:, :, 0]].max(axis=1)
        return out

    def to(self, share):
        wanted, parts = int(round(share * self.first)), [piece.part for piece, _, _ in self.figure.whole.spans]
        own = np.bincount(self.kinds[self.figure.whole.triangles[:, 0]], minlength=len(parts))
        stays = np.array([min(own[number], max(STAYS[part][0] * own[number], STAYS[part][1])) if part in STAYS else 0 for number, part in enumerate(parts)], float)
        self.thinner.stays = (stays * min(1.0, wanted / 3 / max(stays.sum(), 1))).astype(int)
        self.triangles = self.thinner.to(wanted)
        return self

    def write(self, path, kind):
        """The file, with one map for all that is not seen through."""
        figure, whole, triangles, of = self.figure, self.figure.whole, self.triangles, self.kinds[self.triangles[:, 0]]
        pieces = [piece for piece, _, _ in whole.spans]
        live = [number for number in range(len(pieces)) if (of == number).any()]
        own = {number for number in live if pieces[number].seen_through or kind.apart and pieces[number].part == "eyes"}
        common = [number for number in live if number not in own]
        map_ = whole.uv.astype(float).copy()
        atlas = Atlas([pieces[number] for number in common], [whole.uv[np.unique(triangles[of == number])] for number in common], kind.side, kind.fine)
        for place, number in enumerate(common):
            map_[whole.spans[number][1]] = atlas.map(place, whole.uv[whole.spans[number][1]].astype(float))
        frame = build.Frame(self.source, figure, build.laid(figure, {}))
        material, hair = self._material(frame.sheet, atlas, [pieces[number] for number in common]), np.isin(self.kinds, [number for number in live if pieces[number].part == "hair"])
        far = np.zeros(len(whole.points))
        for piece, span, _ in whole.spans:
            for there, ways, _ in piece.keys.values():
                np.maximum.at(far, span.start + np.asarray(there), np.linalg.norm(ways, axis=1))
        moving = (far > MOVES)[triangles].any(axis=1)
        mouth = np.isin(of, [number for number in common if pieces[number].part == "mouth"]) & kind.apart
        together = np.isin(of, common) & ~mouth
        before = {piece.name: piece for piece in pieces}
        origins = build.origins(self.source, figure)
        named = lambda number: pieces[number].name.split("+")[0]
        meshes = [("Crowd_Morph", triangles[together & moving], True), ("Crowd_Opaque", triangles[together & ~moving], False)]
        meshes += [(name, triangles[mouth & np.isin(of, [number for number in common if named(number) == name])], True) for name in dict.fromkeys(named(number) for number in common if pieces[number].part == "mouth" and kind.apart)]
        for name, some, keyed in meshes:
            if len(some):
                self._mesh(frame, name, [(some, material, map_)], keyed, hair)
        for name in dict.fromkeys(named(number) for number in sorted(own)):
            some = []
            for number in sorted(own):
                if named(number) == name:
                    node, part = origins[id(pieces[number])]
                    old = self.source[0]
                    told = old["materials"][old["meshes"][old["nodes"][node]["mesh"]]["primitives"][part]["material"]]
                    some.append((triangles[of == number], frame.sheet.material(smaller(pieces[number], kind.fine / 2), before[pieces[number].name], told), whole.uv))
            self._mesh(frame, name, some, True, hair)
        frame.write(path)
        self.calls = sum(len(mesh["primitives"]) for mesh in frame.sheet.doc["meshes"])
        self.side = atlas.side
        return self

    def _mesh(self, frame, name, strokes, keyed, hair):
        """`strokes`: [(triangles, the number of their material, the places on the map)]; `keyed`: whether it takes the expressions along."""
        whole, spans = self.figure.whole, [span for _, span, _ in self.figure.whole.spans]
        taken = [np.unique(some) for some, _, _ in strokes]
        here = [(piece, spans[number]) for number, (piece, _, _) in enumerate(whole.spans) if any(np.isin(self.kinds[some], number).any() for some in taken)]
        keys = list(dict.fromkeys(key for piece, _ in here for key in piece.keys)) if keyed else []
        primitives = []
        for (some, material, map_), used in zip(strokes, taken):
            place, moves = np.full(len(whole.points), -1), {}
            place[used] = np.arange(len(used))
            for key in keys:
                parts = [(span.start + np.asarray(piece.keys[key].there if hasattr(piece.keys[key], "there") else tuple(piece.keys[key])[0]), *tuple(piece.keys[key])[1:]) for piece, span in here if key in piece.keys]
                there, ways, turns = (np.concatenate([part[side] for part in parts]) for side in range(3))
                stays = place[there] >= 0
                moves[key] = place[there[stays]], ways[stays], turns[stays]
            out = frame.primitive(used, place[some], material, moves, map_[used])
            if hair[used].any():
                out["attributes"]["_HAIR"] = frame.sheet.numbers(hair[used].astype(np.float32), "SCALAR", np.float32)
            primitives.append(out)
        frame.mesh(name, primitives, keys)

    @staticmethod
    def _material(sheet, atlas, pieces):
        out = {"name": "Crowd_Atlas", "pbrMetallicRoughness": {"baseColorTexture": {"index": sheet.painted(atlas.colour(), "mapa-cor")}, "metallicFactor": 0}}
        relief, rough = atlas.relief(2), atlas.roughness(4)
        if relief is not None:
            out["normalTexture"] = {"index": sheet.painted(relief, "mapa-relevo")}
        if rough is None:
            out["pbrMetallicRoughness"]["roughnessFactor"] = float(min(pieces[0].rough, 1.0))
        else:
            out["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": sheet.painted(rough, "mapa-brilho")}
        if any(piece.two_sided for piece in pieces):
            out["doubleSided"] = True
        if all(piece.gloss == 0 for piece in pieces if piece.part in ("skin", "top", "bottom")):
            out["extensions"] = {"KHR_materials_specular": {"specularFactor": 0}}
        sheet.doc["materials"].append(out)
        return len(sheet.doc["materials"]) - 1

    # ---- what came out

    def told(self, path):
        """In numbers: what the file is, how far it is from the finished one, whether eyes and mouth still close, and whether more skin comes through the clothes."""
        import toon_glb
        doc = toon_glb.read(str(path))[0]
        before = self.source[0]
        names = lambda one: sorted({key for keys in toon_glb.shape_names(one).values() for key in keys})
        clips = lambda one: sorted(clip["name"] for clip in one.get("animations", ()))
        joints = lambda one: [one["nodes"][joint]["name"] for joint in one["skins"][0]["joints"]]
        wrong = [what for what, of in (("expressions", names), ("clips", clips), ("bones", joints)) if of(doc) != of(before)]
        far = self.far()
        out = {"mb": round(Path(path).stat().st_size / 1e6, 1), "triangles": len(self.triangles), "of": self.first, "calls": self.calls, "map": self.side, "clips": len(clips(doc)), "expressions": len(names(doc)),
               "bones": len(joints(doc)), "wrong": wrong, "mean_mm": round(1000 * float(np.mean([one.mean() for one in far])), 2), "most_mm": round(1000 * float(max(one.max() for one in far)), 1)}
        if self.before is None:
            self.before = self.face(self.figure.whole.triangles), self.through(self.figure.whole.triangles)
        (first, skin), now = self.before, self.face(self.triangles)
        if first and now:
            out["blink_pct"], out["mouth_mm"] = zip(first, now)
        out["through"] = [skin, self.through(self.triangles)]
        return out

    def far(self):
        """In each pose how far each point of the finished one is from the light one, and the middle of each light triangle from the finished one, in metres."""
        whole, out = self.figure.whole.triangles, []
        # The points that are still there have not moved.
        used = np.unique(whole)
        gone = np.setdiff1d(used, self.triangles)
        ways = [(lambda pose: pose[gone], self.kinds[gone], self.triangles), (lambda pose: pose[self.triangles].mean(axis=1), self.kinds[self.triangles[:, 0]], whole)]
        rest = [nearest(points(self.poses[0]), kinds, self.poses[0], on, self.kinds) for points, kinds, on in ways]
        for pose in self.poses:
            found = [np.zeros(len(used) - len(gone))]
            for (points, kinds, on), near in zip(ways, rest):
                these = points(pose)
                far = to_triangle(these, *pose[on[near]].transpose(1, 0, 2))
                # What lay nearest at rest mostly does so in a pose too. Where that would be far it is looked up again.
                again = np.flatnonzero(far > self.AGAIN)
                if len(again) and pose is not self.poses[0]:
                    far[again] = np.minimum(far[again], to_triangle(these[again], *pose[on[nearest(these[again], kinds[again], pose, on, self.kinds)]].transpose(1, 0, 2)))
                found.append(far)
            out.append(np.concatenate(found))
        return out

    def face(self, triangles):
        """(how much of the eyes is still seen with both shut, in hundredths; how tall the mouth opens on an "ah", in millimetres), None for who has no such expressions."""
        import toon_glb
        whole, of = self.figure.whole, self.kinds[triangles[:, 0]]
        shut, spoken = shown(self.figure, ("eyeBlinkLeft", "eyeBlinkRight")), shown(self.figure, ("viseme_aa",))
        meshes = lambda points: [SimpleNamespace(points=points, triangles=triangles[of == number], part={"skin": "skin", "eyes": "eye"}.get(piece.part, "")) for number, (piece, _, _) in enumerate(whole.spans)]
        skin, eyes = (np.concatenate([whole.points[span] for piece, span, _ in whole.spans if piece.part == part] or [np.zeros((0, 3))]) for part in ("skin", "eyes"))
        if shut is None or spoken is None or not len(eyes):
            return None
        at, px = toon_glb.marks(skin, eyes), toon_glb.FACE_PX_M
        (near, what, low), (_, closed, _), (now, _, _) = (toon_glb.face_raster(meshes(points), at.middle) for points in (whole.points.astype(float), shut, spoken))
        first, last = (int((z - low) / px) for z in (at.chin[2], at.nose[2]))
        middle = toon_glb.FACE_WIDE_PX // 2
        before, after = (found[first:last, middle - 4:middle + 4].max(axis=1) for found in (near, now))
        return round(100 * float((closed == 2).sum()) / max(float((what == 2).sum()), 1.0), 2), round(1000 * px * float((after < before - 0.008).sum()), 1)

    def through(self, triangles):
        """Skin over the cloth (square centimetres) at the worst of the poses that are looked at."""
        from core.toon.figure import Surface
        whole, of, spans, start = self.figure.whole, self.kinds[triangles[:, 0]], [], 0
        order = np.argsort(of, kind="stable")
        for number, (piece, span, _) in enumerate(whole.spans):
            many = int((of == number).sum())
            spans.append((piece, span, slice(start, start + many)))
            start += many
        triangles = triangles[order].astype(np.int32)
        like = SimpleNamespace(bones=self.figure.bones, whole=SimpleNamespace(triangles=triangles, spans=spans, bones=whole.bones, surface=Surface(triangles, whole.place)))
        moments = [self.poses[0], *self.poses[1 + len(self.expressions):]]
        return max((round(max(build.comes_through(like, pose.astype(np.float32)).values(), default=0.0), 1) for pose in moments), default=0.0)


def smaller(piece, much):
    """The same piece with its picture made smaller."""
    from dataclasses import replace
    if piece.image is None or much >= 1:
        return piece
    high, wide = piece.image.shape[:2]
    return replace(piece, image=cv2.resize(piece.image, (max(int(wide * much), 8), max(int(high * much), 8)), interpolation=cv2.INTER_AREA))


def nearest(points, kinds, pose, triangles, of):
    """The triangle of their own piece that lies nearest to each of these points."""
    used = np.unique(triangles)
    # Pieces are kept apart by a way that no point is long.
    apart = lambda where, kind: np.column_stack([where, 100.0 * kind])
    near = cKDTree(apart(pose[used], of[used])).query(apart(points, kinds), k=min(4, len(used)))[1].reshape(len(points), -1)
    order = np.argsort(triangles.ravel())
    first, out = np.searchsorted(triangles.ravel()[order], np.arange(len(pose) + 1)), [np.zeros(0, int)]
    for some in range(0, len(points), 4000):
        corners = used[near[some:some + 4000]]
        numbers, owner = spread(first[corners.ravel()], (first[corners + 1] - first[corners]).ravel())
        rows, owner = order[numbers] // 3, owner // near.shape[1]
        far = to_triangle(points[some + owner], *pose[triangles[rows]].transpose(1, 0, 2))
        order_ = np.lexsort((far, owner))
        out.append(rows[order_[np.searchsorted(owner[order_], np.arange(len(corners)))]])
    return np.concatenate(out)


def to_triangle(points, a, b, c):
    """How far each point is from its triangle."""
    normal = cross(b - a, c - a)
    size = np.maximum((normal * normal).sum(axis=1), 1e-24)
    inside, edges = np.ones(len(points), bool), []
    for one, two in ((a, b), (b, c), (c, a)):
        along, way = two - one, points - one
        inside &= (cross(along, way) * normal).sum(axis=1) >= 0
        share = np.clip((way * along).sum(axis=1) / np.maximum((along * along).sum(axis=1), 1e-24), 0, 1)
        edges.append(np.linalg.norm(way - share[:, None] * along, axis=1))
    return np.where(inside, np.abs(((points - a) * normal).sum(axis=1)) / np.sqrt(size), np.min(edges, axis=0))


def beside(path, shares=(0.5, 0.2)):
    """A light version for each share of the triangles, beside the finished one. Gives back what came out: {name of the file: what `Light.told` says}. One in which something is
    missing is not left lying there."""
    build.readily()
    path, light, out = Path(path), Light(path), {}
    for share in sorted(shares, reverse=True):
        kind = next(kind for least, kind in KINDS if share >= least)
        there = path.with_name(f"{path.stem}-{kind.name}.glb")
        out[there.name] = light.to(share).write(there, kind).told(there)
        if out[there.name]["wrong"]:
            there.unlink()
    return out


if __name__ == "__main__":
    for name, told in beside(sys.argv[1], [float(share) for share in sys.argv[2:]] or (0.5, 0.2)).items():
        print(name, json.dumps(told))
