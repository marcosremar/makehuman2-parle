"""
No hand, finger or forearm in the clothes, in the own body or in what stands around: measured on every frame against the worn person, and put right in any movement (own, captured or of the game).

    from toon_clear import Worn, measure, clear
    worn = Worn.read("somebody.glb")
    measure(worn, clip)            # {side: {what: [worst mm, second, on how many frames]}}, only what is deeper than `TOLERANCE`
    body_in(worn, clip)            # the same for head, trunk, legs and feet in a door or its frame: {what: [...]}
    clip, told = clear(worn, clip) # the same movement, elbow and hand led out along the skin or cloth they were in, smoothly in time

or  python tools/toon_clear.py BODY.glb CLIPS.json OUT.json [--measure] [--part K/N] [names]

A clip is {"times", "turns": {bone: [[x, y, z, w]]}, "hips"} in the axes of the GLB; it is looked at 30 times a second whatever its own rate, and comes out at 30 a second when something was put right.
How deep a point is: the way to the nearest place of the surface it is behind. Cloth counts by its outer side. Not looked at: hair (a hand may go through it) and the upper arm of the same side.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from toon_moves import Body, unit  # noqa: E402
from toon_things import fine  # noqa: E402

RATE, TOLERANCE = 30, .002
SIDES = ("Left", "Right")
HELPERS = (("Shoulder", "Arm", "ShoulderHelper"), ("Arm", "ForeArm", "ElbowHelper"), ("ForeArm", "Hand", "WristHelper"))  # upper bone, lower bone, helper: that turns half as far as the lower one (`parle_limbs`)
SOLID = ("counter", "door", "wall", "seat", "machine", "table", "shelf", "scale")  # the things of a movement that a hand must not go into
UPRIGHT = ("door", "wall")  # those that a leg must not go into either


def nearest(p, a, b, c):
    """The place of each triangle nearest to each point (rows), and whether it lies on its side ab, bc, ca (else -1)."""
    ab, ac, ap = b - a, c - a, p - a; dot = lambda x, y: np.einsum("ij,ij->i", x, y); d1, d2 = dot(ab, ap), dot(ac, ap); bp = p - b; d3, d4 = dot(ab, bp), dot(ac, bp); cp = p - c; d5, d6 = dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2; tiny = 1e-20; low = np.maximum(va + vb + vc, tiny); v, w = vb / low, vc / low; edge = np.full(len(p), -1)
    for on, vv, ww, e in (((vc <= 0) & (d1 >= 0) & (d3 <= 0), d1 / np.where(abs(d1 - d3) < tiny, 1, d1 - d3), 0 * v, 0), ((vb <= 0) & (d2 >= 0) & (d6 <= 0), 0 * v, d2 / np.where(abs(d2 - d6) < tiny, 1, d2 - d6), 2),
                          ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), None, (d4 - d3) / np.where(abs(d4 - d3 + d5 - d6) < tiny, 1, d4 - d3 + d5 - d6), 1), ((d1 <= 0) & (d2 <= 0), 0 * v, 0 * v, 0), ((d3 >= 0) & (d4 <= d3), 0 * v + 1, 0 * v, 1), ((d6 >= 0) & (d5 <= d6), 0 * v, 0 * v + 1, 2)):
        w = np.where(on, ww, w); v = np.where(on, 1 - ww if vv is None else vv, v); edge = np.where(on, e, edge)
    return a + ab * v[:, None] + ac * w[:, None], edge


def lids(triangles, points, first):
    """Lids for the openings of a surface (neck, hem, where an arm was taken off), so that it has an inside: triangles, and the new points as shares of the old ones [(rows, shares)], numbered from `first`."""
    key = np.unique(np.round(points[triangles].reshape(-1, 3) / 2e-5).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1, 3); one = {}
    for k, v in zip(key.ravel().tolist(), triangles.ravel().tolist()):
        one.setdefault(k, v)
    e = np.concatenate([key[:, [0, 1]], key[:, [1, 2]], key[:, [2, 0]]]); e = e[e[:, 0] != e[:, 1]]; there = {}
    for u, v in e.tolist():
        there[u, v] = there.get((u, v), 0) + 1
    go = {}
    for (u, v), n in there.items():
        for _ in range(n - there.get((v, u), 0)):
            go.setdefault(u, []).append(v)
    faces, new = [], []
    while go:
        u = next(iter(go)); loop, seen = [u], {u: 0}
        while loop:
            u = loop[-1]
            if u not in go:
                loop.pop(); seen.pop(u, None); continue
            v = go[u].pop()
            if not go[u]:
                del go[u]
            if v not in seen:
                seen[v] = len(loop); loop.append(v); continue
            ring = [one[x] for x in loop[seen[v]:]]  # round: a lid of rings that grow narrower
            for x in loop[seen[v] + 1:]:
                del seen[x]
            loop = loop[:seen[v] + 1]; n = len(ring)
            if n < 3:
                continue
            wide = np.linalg.norm(points[ring] - points[ring].mean(0), axis=1).max(); many = int(np.clip(wide / .02, 1, 9)); last = ring
            for q in range(1, many):
                now = [first + len(new) + a for a in range(n)]; new += [(np.array([ring[a]] + ring), np.array([1 - q / many] + [q / many / n] * n)) for a in range(n)]
                faces += [t for a in range(n) for t in ((last[(a + 1) % n], last[a], now[a]), (last[(a + 1) % n], now[a], now[(a + 1) % n]))]; last = now
            mid = first + len(new); new.append((np.array(ring), np.full(n, 1 / n))); faces += [(last[(a + 1) % n], last[a], mid) for a in range(n)]
    return np.array(faces, int).reshape(-1, 3), new


def wound(q, tri):
    """How often the closed surface `tri` goes round each point (1 or more: inside)."""
    out = np.zeros(len(q)); tri = tri.astype(np.float32); q = q.astype(np.float32)
    for i in range(0, len(q), 32):
        a, b, c = (tri[None, :, k] - q[i:i + 32, None] for k in range(3)); x, y, z = (np.sqrt(np.einsum("ijk,ijk->ij", v, v)) for v in (a, b, c)); dot = lambda u, v: np.einsum("ijk,ijk->ij", u, v); top = a[..., 0] * (b[..., 1] * c[..., 2] - b[..., 2] * c[..., 1]) + a[..., 1] * (b[..., 2] * c[..., 0] - b[..., 0] * c[..., 2]) + a[..., 2] * (b[..., 0] * c[..., 1] - b[..., 1] * c[..., 0])
        out[i:i + 32] = np.arctan2(top, x * y * z + dot(a, b) * z + dot(b, c) * x + dot(c, a) * y).sum(1) / (2 * np.pi)
    return out


def pieces(triangles, points):
    """What hangs together, the largest first; buttons and seams left out."""
    if not len(triangles):
        return []
    key = np.unique(np.round(points / 2e-5).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)[triangles]; n = key.max() + 1; e = np.concatenate([key[:, [0, 1]], key[:, [1, 2]]]); lab = connected_components(sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1][key[:, 0]]; many = np.bincount(lab); out = [triangles[lab == k] for k in np.argsort(-many, kind="stable") if many[k]]
    return [t for t in out if np.ptp(points[t].reshape(-1, 3), axis=0).max() > .08]


def front(faces):
    """Which triangles of a lid close the open front of a shirt or jacket: they face forwards and are there to be touched like cloth."""
    if not len(faces):
        return np.zeros(0, bool)
    n = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]); return n[:, 2] > .8 * np.maximum(np.linalg.norm(n, axis=1), 1e-15)


class Shell:
    """A surface with an outside: triangles of points that move."""

    def __init__(self, triangles, points, lid=None):
        n = np.linalg.norm(np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]]), axis=1); ok = n > 1e-12; self.triangles = triangles[ok]; self.lid = (np.zeros(len(triangles), bool) if lid is None else lid)[ok]
        mid = points[self.triangles].mean(1); order, todo = [], [np.arange(len(mid))]  # in blocks of neighbours, so that far ones cost nothing
        while todo:
            r = todo.pop()
            if len(r) <= 60:
                order.append(r)
            else:
                r = r[np.argsort(mid[r][:, np.ptp(mid[r], axis=0).argmax()], kind="stable")]; todo += [r[:len(r) // 2], r[len(r) // 2:]]
        self.blocks = [(r, self.triangles[r, 0][[0, len(r) // 3, 2 * len(r) // 3]], 1.5 * max(np.linalg.norm(mid[r][:, None] - points[self.triangles[r, 0][[0, len(r) // 3, 2 * len(r) // 3]]], axis=2).min(1).max(), .02)) for r in order]; self.used = np.unique(self.triangles)
        self.marks = np.array([c for _, c, _ in self.blocks]); self.wide = np.array([w * w for _, _, w in self.blocks])
        small = [x for r in order for x in np.array_split(r, max(1, len(r) // 50))] if len(order) else []; self.row = np.concatenate(small); self.start = np.concatenate([[0], np.cumsum([len(x) for x in small])[:-1]]).astype(int)

    def round(self, points, q):
        """`wound` for the whole surface: blocks of triangles far from a point count as one flat piece each."""
        tri = points[self.triangles[self.row]].astype(np.float64); u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]; area = np.stack([u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2], u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]], 1) / 2; mid = (tri[:, 0] + tri[:, 1] + tri[:, 2]) / 3; many = np.diff(np.append(self.start, len(tri))); dot = lambda a, b: np.einsum("ij,ij->i", a, b)
        A = np.add.reduceat(area, self.start); C = np.add.reduceat(mid, self.start) / many[:, None]; x = mid - np.repeat(C, many, 0); R = np.sqrt(np.maximum.reduceat(dot(x, x), self.start)) + .008; q = np.asarray(q, float); l = np.sqrt(np.maximum(dot(q, q)[:, None] + dot(C, C)[None] - 2 * q @ C.T, 1e-12)); far = l > 2 * R; out = np.where(far, (dot(A, C)[None] - q @ A.T) / l ** 3, 0).sum(1) / (4 * np.pi)
        at, b = np.nonzero(~far); n = many[b]; row = np.repeat(self.start[b] - np.append(0, np.cumsum(n)[:-1]), n) + np.arange(n.sum()); who = np.repeat(at, n); Q = q[who]; a, b, c = (np.take(tri[:, k], row, 0) - Q for k in range(3)); x, y, z = (np.sqrt(dot(v, v)) for v in (a, b, c)); top = 2 * dot(area[row], a)
        return out + np.bincount(who, np.arctan2(top, x * y * z + dot(a, b) * z + dot(b, c) * x + dot(c, a) * y), len(q)) / (2 * np.pi)

    def deep(self, points, q, near=.05, k=12, signed=False, sets=None, free=None):
        """How deep each point is under the surface whose corners are now `points` (nought: outside; `signed`: below nought when it is outside, as far as 2 cm), and the way out.
        `sets` (`Worn.sets`): the points in groups of neighbours. `free`: a list that is told, when nothing was found, how far they may all move before anything can be."""
        out = np.zeros(len(q)); way = np.zeros((len(q), 3)); of_ = (np.arange(len(q)), np.zeros(1, int)) if sets is None else sets; Q = q[of_[0]]; lo, hi = np.minimum.reduceat(Q, of_[1]) - .10, np.maximum.reduceat(Q, of_[1]) + .10; P3 = points[self.marks]; off = np.maximum(np.maximum(lo - P3[:, :, None], P3[:, :, None] - hi), 0); gap = np.einsum('ijgk,ijgk->ijg', off, off).min((1, 2)); near_ = [self.blocks[k][0] for k in np.flatnonzero(gap < self.wide)]
        if free is not None:
            free[:] = [.025]
        if not near_:
            if free is not None:
                free[:] = [float((np.sqrt(gap) - np.sqrt(self.wide)).min()) if len(gap) else 9.0]
            return out, way
        at = np.concatenate(near_); tri = points[self.triangles[at]]; mid = (tri[:, 0] + tri[:, 1] + tri[:, 2]) / 3; some = np.flatnonzero(((q > mid.min(0) - near) & (q < mid.max(0) + near)).all(1))
        if not len(some):
            return out, way
        ok = ((mid > q[some].min(0) - .10) & (mid < q[some].max(0) + .10)).all(1); at, mid, tri = at[ok], mid[ok], tri[ok]
        if len(at) < 2:
            return out, way
        lid = self.lid[at]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.maximum(np.sqrt(np.einsum('ij,ij->i', n, n)), 1e-15)[:, None]; k = min(k, len(mid)); tree = cKDTree(mid, balanced_tree=False, compact_nodes=False); far, i = tree.query(q[some])
        maybe = (far < .025) | (np.einsum("ij,ij->i", q[some] - mid[i], n[i]) < 0) & (far < .16); some = some[maybe]  # the rest is plainly outside
        if not len(some):
            if free is not None:
                free[:] = [min(.025, float(far.min()) - .025)]
            return out, way
        if free is not None:
            free[:] = [0.0]
        i = tree.query(q[some], k=k)[1]; f = i.ravel(); p = np.repeat(q[some], k, 0); c, edge = nearest(p, tri[f, 0], tri[f, 1], tri[f, 2]); d = p - c; size = np.sqrt(np.einsum('ij,ij->i', d, d)).reshape(-1, k); least = size.min(1, keepdims=True); same = size < least + 1e-6
        s = np.einsum("ij,ij->i", d, n[f]).reshape(-1, k); s = np.where(same, s, 0); j = abs(s).argmax(1); row = np.arange(len(some)); inside = s[row, j] < 0
        real = np.where(lid[f].reshape(-1, k), 9, size); real = np.where((real.min(1) > 8)[:, None], size, real); j = real.argmin(1); least = real[row, j][:, None]  # nobody leaves through a lid
        sure = np.flatnonzero(inside & (least[:, 0] > .003))
        if len(sure):  # deep places: asked of the whole surface, a fold nearby can point the wrong way
            few = sure[::max(1, len(sure) // 24)]; told = self.round(points, q[some[few]]) > .5; inside[sure] = told[0] if (told == told[0]).all() else self.round(points, q[some[sure]]) > .5
        g = c.reshape(-1, k, 3)[row, j] - q[some]; g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9); at = some[inside]; out[at] = least[inside, 0]; way[at] = g[inside]
        if signed:
            f = ~inside & (least[:, 0] < NEAR) & (real[row, j] < 1); out[some[f]] = -np.maximum(least[f, 0], 1e-7); way[some[f]] = -g[f]
        return out, way


class Worn:
    """A person with what they wear: the bones, the skin that hangs on them, the arms that are looked at and the surfaces they must stay out of."""

    def __init__(self, body, points, normals, triangles, part, bones, weights, names):
        self.body = body; self.points = points; self.normals, self.triangles, self.part = normals, triangles, part; self.order = np.array([body.of.get(n, 0) for n in names])[bones]; self.weights = weights / np.maximum(weights.sum(1, keepdims=True), 1e-9); strong = np.array(names, object)[bones[np.arange(len(points)), weights.argmax(1)]]
        self.chain = {s: [n for n in body.names if n.startswith(s) and any(w in n for w in ("Shoulder", "Arm", "Hand", "Elbow", "Wrist"))] for s in SIDES}; self.low = {s: [n for n in self.chain[s] if any(w in n for w in ("ForeArm", "Hand", "Wrist", "Elbow"))] for s in SIDES}
        solid = np.isin(part, ("skin", "top", "bottom", "shoes", "worn")); cloth = np.isin(part, ("top", "bottom", "worn")); skin = np.flatnonzero(part == "skin"); face = np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]]); face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-15)
        face *= np.where(np.einsum("ij,ij->i", face, normals[triangles].mean(1)) < 0, -1, 1)[:, None] if (np.einsum("ij,ij->i", face, normals[triangles].mean(1)) < 0).mean() > .5 else 1
        keep = solid[triangles].all(1)
        self.arm, self.shells, self.more = {}, {}, []
        for s, other in zip(SIDES, SIDES[::-1]):
            mine, theirs = np.isin(strong, self.chain[s]), np.isin(strong, self.chain[other]); low = np.isin(strong, self.low[s]) & solid; at = np.flatnonzero(low); _, one = np.unique(np.round(points[at] / 1e-4).astype(np.int64), axis=0, return_index=True); self.arm[s] = at[one]
            rest = keep & ~mine[triangles].any(1); self.shells[s] = {}
            for name, ps in (("skin", ("skin",)), ("top", ("top",)), ("bottom", ("bottom",)), ("worn", ("worn", "shoes"))):
                f = rest & np.isin(part, ps)[triangles].all(1) & ~theirs[triangles].any(1)
                for n, one in enumerate(pieces(triangles[f], points)):  # each piece of cloth on its own (a shirt over a shirt)
                    self.shells[s][name + "+" * n] = self.lidded(one)
            f = keep & theirs[triangles].all(1)
            if f.any():
                self.shells[s]["other arm"] = self.lidded(triangles[f])
        self.palm = {s: np.array(["Hand" in n for n in strong[self.arm[s]]]) for s in SIDES}; self.strong = strong; self.need = np.unique(np.concatenate([self.arm[s] for s in SIDES] + [x.used[x.used < len(points)] for s in SIDES for x in self.shells[s].values()] + [r for r, _ in self.more]))
        self.few = {}
        for s in SIDES:  # places spread evenly over the arm, the farthest from all before each time
            q = points[self.arm[s]]; at = [int(q[:, 1].argmin())]; far = np.linalg.norm(q - q[at[0]], axis=1)
            while len(at) < min(130, len(q)):
                at.append(int(far.argmax())); far = np.minimum(far, np.linalg.norm(q - q[at[-1]], axis=1))
            self.few[s] = self.arm[s][at]

        def mix(rows):
            n = len(rows); w, o = self.weights[rows], self.order[rows]; h = np.concatenate([points[rows], np.ones((n, 1))], 1); k = w.shape[1]; return sparse.csr_matrix(((w[:, :, None] * h[:, None, :]).ravel(), (np.repeat(np.arange(n), 4 * k), (o[:, :, None] * 4 + np.arange(4)).ravel())), shape=(n, 4 * len(body.names)))
        n = len(points); all_ = sparse.csr_matrix((np.concatenate([w for _, w in self.more]), (np.repeat(np.arange(len(self.more)), [len(r) for r, _ in self.more]), np.concatenate([r for r, _ in self.more]))), shape=(len(self.more), n)); own = sparse.csr_matrix((np.ones(len(self.need)), (self.need, np.arange(len(self.need)))), shape=(n, len(self.need)))
        self.mix = mix(self.need); self.mix = sparse.vstack([self.mix, all_ @ own @ self.mix]).tocsr(); self.need = np.concatenate([self.need, n + np.arange(len(self.more))]); self.few_mix = {s: mix(self.few[s]) for s in SIDES}

    def sets(self, side, thin=1):
        """The points of an arm that are looked at in groups of neighbours: their order, and where each group begins."""
        made = self.__dict__.setdefault("_sets", {})
        if (side, thin) not in made:
            q = self.points[self.arm[side][::thin]]; todo, out = [np.arange(len(q))], []
            while todo:
                r = todo.pop()
                if np.ptp(q[r], axis=0).max() < .09 or len(r) < 8:
                    out.append(r)
                else:
                    r = r[np.argsort(q[r][:, np.ptp(q[r], axis=0).argmax()], kind="stable")]; todo += [r[:len(r) // 2], r[len(r) // 2:]]
            made[side, thin] = np.concatenate(out), np.concatenate([[0], np.cumsum([len(r) for r in out])[:-1]]).astype(int)
        return made[side, thin]

    def lidded(self, triangles):
        faces, new = lids(triangles, self.points, len(self.points) + len(self.more)); self.more += new; points = np.concatenate([self.points] + [(w @ self.points[r])[None] for r, w in self.more]); return Shell(np.concatenate([triangles, faces]), points, np.concatenate([np.zeros(len(triangles), bool), ~front(points[faces])]))

    @classmethod
    def read(cls, path):
        from core.toon.figure import Figure
        w = Figure.read(path, images=False).whole; body = Body.read(path); part = np.empty(len(w.points), object)
        for piece, at, _ in w.spans:
            part[at] = piece.part
        return cls(body, w.points[:, [0, 2, 1]] * [1, 1, -1], w.normals[:, [0, 2, 1]] * [1, 1, -1], np.asarray(w.triangles), part, np.asarray(w.bones), np.asarray(w.weights, float), body.sharers)

    def posed(self, P, W, i, rows=slice(None)):
        """The points where frame `i` has them."""
        b = self.body; T = np.einsum("bij,bkj->bik", W[i], b.world); go = P[i] - np.einsum("bij,bj->bi", T, b.place); o, w, p = self.order[rows], self.weights[rows], self.points[rows]
        return np.einsum("vk,vki->vi", w, np.einsum("vkij,vj->vki", T[o], p) + go[o])

    def some_posed(self, p, w, side):
        """A few places of an arm, spread over it, for bones that lie so."""
        T = np.einsum("bij,bkj->bik", w, self.body.world); go = p - np.einsum("bij,bj->bi", T, self.body.place); return self.few_mix[side] @ np.concatenate([np.swapaxes(T, 1, 2), go[:, None]], 1).reshape(-1, 3)

    def all_posed(self, P, W, i, kept):
        """The same for all that is looked at, worked out once a frame (`kept`)."""
        if i not in kept:
            kept[i] = np.full((len(self.points) + len(self.more), 3), 1e3, np.float32); T = np.einsum("bij,bkj->bik", W[i], self.body.world); go = P[i] - np.einsum("bij,bj->bi", T, self.body.place); kept[i][self.need] = self.mix @ np.concatenate([np.swapaxes(T, 1, 2), go[:, None]], 1).reshape(-1, 3)
        return kept[i]


# ---- a movement as places and turns
def laid_out(body, clip, rate=RATE):
    """Every bone's own turn at `rate` frames a second."""
    t = np.array(clip["times"], float); new = np.arange(int(round(t[-1] * rate)) + 1) / rate; new = np.minimum(new, t[-1]); same = len(new) == len(t) and np.allclose(new, t, atol=2e-3); own = np.repeat(body.turn[None], len(new), 0)
    for n, q in clip["turns"].items():
        if n in body.of:
            r = Rotation.from_quat(np.array(q, float)); own[:, body.of[n]] = (r if same else Slerp(t, r)(new)).as_matrix() if len(t) > 1 else r.as_matrix()
    h = np.array(clip["hips"], float); return new, own, np.stack([np.interp(new, t, h[:, k]) for k in range(3)], 1)


def walk(body, own, hips):
    """Places and turns of all bones: (frames, bones, 3), (frames, bones, 3, 3)."""
    n = len(body.names); P, W = np.empty((len(own), n, 3)), np.empty((len(own), n, 3, 3))
    for i, j in enumerate(body.parent):
        W[:, i] = own[:, i] if j < 0 else W[:, j] @ own[:, i]; P[:, i] = hips if j < 0 else P[:, j] + W[:, j] @ body.local[i]
    return P, W


def helped(body, own):
    """Each bone's own turns with the helpers of shoulder, elbow and wrist where the bones beside them want them."""
    own = own.copy(); of = body.of
    for a, b, h in ((s + a, s + b, s + h) for s in SIDES for a, b, h in HELPERS):
        if b in of and h in of and all(body.parent[of[n]] == of.get(a) for n in (b, h)):
            w = body.world; own[:, of[h]] = w[of[a]].T @ Rotation.from_rotvec(Rotation.from_matrix(w[of[a]] @ own[:, of[b]] @ w[of[b]].T).as_rotvec() / 2).as_matrix() @ w[of[h]]
    return own


def least(a, b):
    """The smallest turn from the ways `a` to the ways `b`."""
    ax = np.cross(a, b); s = np.linalg.norm(ax, axis=1); return Rotation.from_rotvec(ax / np.maximum(s, 1e-12)[:, None] * np.arctan2(s, (a * b).sum(1))[:, None]).as_matrix()


def around(clip, m, frames):
    """The solid things of a movement as (name, points a frame, Shell), in small triangles (`fine`): of a door leaf in twelve a hand right through it was told as 4 mm deep."""
    out = []
    for k, v in fine(clip, SOLID).get("props", {}).items():
        if k in SOLID and "pieces" in v:
            for q in v["pieces"]:
                p, f = np.array(q["points"], float), np.array(q["faces"]); tr = np.array(v["track"], float); at = np.linspace(0, len(tr) - 1, m).round().astype(int) if len(tr) > 1 else np.zeros(m, int); R = Rotation.from_quat(tr[at, 3:]).as_matrix(); n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
                f = f if ((p[f].mean(1) - p.mean(0)) * n).sum() > 0 else f[:, ::-1]; out.append((k, np.einsum("tij,vj->tvi", R, p) + tr[at, None, :3], Shell(f, p)))
    return out


def beside(other, clip, at, turn, m):
    """The person the movement is done with, as things to stay out of: trunk, head and clothes where they stand (their arms are left out: hands may meet). `clip` is their own movement."""
    t, own, hips = laid_out(other.body, clip); P, W = walk(other.body, own, hips); R = Rotation.from_rotvec([0, turn, 0]).as_matrix(); n = len(other.points) + len(other.more); pts = np.empty((m, n, 3), np.float32)
    for i in range(m):
        pts[i] = other.all_posed(P, W, min(i, len(t) - 1), {}) @ R.T + [at[0], 0, at[1]]
    both = [k for k in other.shells["Left"] if k.rstrip("+") in ("skin", "top", "bottom")]; return [("the other " + k, pts, other.shells["Left"][k]) for k in both]


def looked(worn, P, W, side, frames, things=(), kept=None, near=0, thin=1, room=None):
    """For each frame what of an arm is inside of what: [(what, rows, depth, way out)]. `near`: also what is less than that outside, its depth below nought.
    `room` (a dict, kept while only the arms change): what is far off is not looked at again before the arm has gone that far."""
    out = {}; arm = worn.arm[side][::thin]; kept = {} if kept is None else kept; sets = worn.sets(side, thin)
    for i in frames:
        p = worn.all_posed(P, W, i, kept); q = p[arm].astype(float); rows = []
        for name, shell in worn.shells[side].items():
            known = room.get((side, thin, name, i)) if room is not None and name != "other arm" else None
            if known is not None and known[0] > 0 and np.sqrt(np.einsum("ij,ij->i", q - known[1], q - known[1]).max()) < known[0]:
                continue
            free = [0.0]; d, way = shell.deep(p, q, signed=near > 0, sets=sets, free=free)
            if room is not None:
                room[side, thin, name, i] = free[0], q
            r = np.flatnonzero((d != 0) & (d > -near) if near else d > 1e-5); rows += [(name, r, d[r], way[r])] if len(r) else []
        for name, pts, shell in things:
            d, way = shell.deep(pts[i], q, signed=near > 0, sets=sets); r = np.flatnonzero((d != 0) & (d > -near) if near else d > 1e-5); rows += [(name, r, d[r], way[r])] if len(r) else []
        if rows:
            out[i] = rows
    return out if thin == 1 else {i: [(n, r * thin, d, way) for n, r, d, way in rows] for i, rows in out.items()}


def summed(found, t, over=TOLERANCE):
    """{what: [worst mm, at which second, on how many frames deeper than the tolerance]}"""
    out = {}
    for i, rows in found.items():
        for name in {r[0] for r in rows}:
            d = max(float(r[2].max()) for r in rows if r[0] == name); w = out.setdefault(name, [0.0, 0.0, 0]); w[2] += d > over
            if d * 1000 > w[0]:
                w[0], w[1] = round(d * 1000, 1), round(float(t[i]), 2)
    return {k: v for k, v in out.items() if v[2]}


def measure(worn, clip, others=()):
    t, own, hips = laid_out(worn.body, clip); P, W = walk(worn.body, own, hips); things = around(clip, len(t), t) + list(others); kept = {}; return {s: summed(looked(worn, P, W, s, range(len(t)), things, kept), t) for s in SIDES}


def body_in(worn, clip):
    """What all but the arms - head and hair, trunk, legs, feet - goes into of a door and its frame, as `summed` tells it. Nothing here leads them out: a step that is wrong is made anew."""
    t, own, hips = laid_out(worn.body, clip); P, W = walk(worn.body, own, hips); props = {k: v for k, v in clip.get("props", {}).items() if k in UPRIGHT}; things = around({"props": props}, len(t), t); found = {}
    if not things:
        return {}
    rows = np.flatnonzero([not any(w in n for w in ("Shoulder", "Arm", "Hand")) for n in worn.strong]); _, one = np.unique(np.round(worn.points[rows] / 4e-3).astype(np.int64), axis=0, return_index=True); rows = rows[one]
    for i in range(len(t)):
        q = worn.posed(P, W, i, rows); told = [(name, None, d) for name, pts, shell in things for d in [shell.deep(pts[i], q)[0]] if (d > 1e-5).any()]
        if told:
            found[i] = told
    return summed(found, t)


def self_out(p, of, side, q):
    """Out of the trunk for places deep in it, where the nearest surface may be the wrong one: away from the line of the spine (below the hips from the thigh), and to the arm's own side."""
    low, high = p[of["Hips"]], p[of["Neck"]]; up = unit(high - low); lateral = p[of[side + "Arm"]] - p[of[("Right" if side == "Left" else "Left") + "Arm"]]; lateral = unit(lateral - (lateral @ up) * up); r = q - low; along = (r @ up)[:, None]; r = r - along * up
    hip, knee = p[of[side + "UpLeg"]], p[of[side + "Leg"]]; leg = unit(knee - hip); z = q - hip; z = z - (z @ leg)[:, None] * leg; return unit(unit(np.where(along > 0, r, z)) + .6 * lateral)


def clear(worn, clip, loop=None, others=(), rounds=24):
    """Leads the arms out of whatever they are in. Gives the movement (the very same one when nothing was wrong) and what was and what is left:
    {"before", "after", "moved": mm a hand went at most, "jerk_added": m/s2, "wrist": degrees more bent than it was at the worst picture, "wrist_most": [was, is], "gap": mm hands that touched are farther apart, "apart": the same from skin to skin where they touched, "slid": mm a hand on the other arm has left its place there, "off": mm a resting hand lies off what it rests on}.

    The hand goes as a whole: its place, its turn and the swing of the elbow are curves over the whole movement (`curves`), found together. Shoulder and elbow take up the change; the collar bone is not touched, and the wrist cannot bend more than `WRIST` past what it did (`moved` holds it)."""
    body, of = worn.body, worn.body.of; t, own, hips = laid_out(body, clip); m = len(t); things = around(clip, m, t) + list(others); P0, W0 = walk(body, own, hips); every_ = np.arange(m); room = {}
    loop = bool(m > 9 and np.linalg.norm((P0[0] - P0[0, 0]) - (P0[-1] - P0[-1, 0]), axis=1).max() < .02) if loop is None else loop; first = {s: looked(worn, P0, W0, s, every_, things, near=NEAR, room=room) for s in SIDES}; before = {s: summed(first[s], t) for s in SIDES}
    if not any(before.values()):
        return clip, {"before": before, "after": before, "moved": 0.0}
    cap = {s: allowed(bend(P0, of, s)) for s in SIDES}; tie = tied(P0, of, loop); met = np.array([tie[i] > .3 and min(between(first[s].get(i)) for s in SIDES) < .003 for i in range(m)]); rest = {s: resting(worn, P0, W0, s, first[s], loop) for s in SIDES}; face = {s: facing(worn, P0, W0, s, first[s], rest[s]) for s in SIDES}; grasp = {s: grasped(worn, P0, s, first[s], tie, loop) for s in SIDES}; ease = eased_apart(worn, P0, W0, tie, loop); B, B2 = curves(m, loop); K = B.shape[1]; x = np.zeros((K, 14)); pose = lambda q: moved(body, P0, W0, {s: q[:, 7 * k:7 * k + 3] for k, s in enumerate(SIDES)}, {s: q[:, 7 * k + 3] for k, s in enumerate(SIDES)}, {s: q[:, 7 * k + 4:7 * k + 7] for k, s in enumerate(SIDES)}, cap)
    best = None

    def round_():
        """A way round what the arms are in, looked for coarsely."""
        start = np.zeros((m, 14))
        for k, s in enumerate(SIDES):
            wrong = [i for i, rows in first[s].items() if max(float(r[2].max()) for r in rows) > .012]
            if wrong:
                start[:, 7 * k:7 * k + 3], start[:, 7 * k + 3] = led(worn, P0, W0, s, wrong, things, loop, cap=cap)
        both = (start[:, :3] + start[:, 7:10]) / 2
        for k in (0, 7):  # hands that belong together start out on the same way
            start[:, k:k + 3] += tie[:, None] * (both - start[:, k:k + 3])
        return np.linalg.lstsq(np.concatenate([B, .03 * np.eye(K)]), np.concatenate([start, np.zeros((K, 14))]), rcond=None)[0]
    careful, free = (lambda r: .02 if r < 4 else .08 if r < 14 else .3), (lambda r: .005 if r < 6 else .02 if r < 21 else .1)
    for begin, hold in ((lambda: np.zeros((K, 14)), careful), (lambda: best[1], free), (round_, free)):  # from where it was the nearest way out, in small steps; only if that leaves something on in large ones, and then a way round
        x = begin()
        full = False; good = 0; seen = None
        for r in range(rounds + 1):
            q = B @ x; P, W = pose(q); sure = r >= rounds - 5 or full; some = every_ if sure or m < 12 else every_[r % 3::3]; kept = {}
            if sure:  # what is nowhere near anything, or has not moved, is not looked at again; at the end everything is
                if seen is None:
                    seen = [{s: {} for s in SIDES}, np.full((m, 14), 9.0)]
                change = abs(q - seen[1]) / np.tile([1, 1, 1, 6, 8, 8, 8], 2); free = np.array([not any(i in seen[0][s] for s in SIDES) for i in range(m)]); again = np.flatnonzero(change.max(1) > np.where(free, .006, .0002)); fresh = {s: looked(worn, P, W, s, again, things, kept, near=NEAR, room=room) for s in SIDES}; seen[1][again] = q[again]
                for s in SIDES:
                    for i in again:
                        seen[0][s].pop(i, None)
                    seen[0][s].update(fresh[s])
                found = {s: dict(seen[0][s]) for s in SIDES}
            else:
                found = {s: looked(worn, P, W, s, some, things, kept, near=NEAR, thin=3, room=room) for s in SIDES}
            bad = sum(max(0.0, max((float(v[2].max()) for v in rows), default=0.0) - .7 * TOLERANCE) for s in SIDES for rows in found[s].values()) * m / len(some); loose = float(np.clip(aloof(worn, found, rest, tie, some) - .003, 0, .02).sum() + (max(0.0, untouched(found, met) - .003) * m * .3 if sure else 0.0)) * m / len(some); score = bad + .3 * loose
            if sure and (best is None or score < best[0]):
                best = (score, x.copy())
            done = bad < 1e-9 and loose < 5e-4 * m; good = good + 1 if done else 0
            if r == rounds or sure and done:
                break
            full = full or r > 4 and good > 1  # first a few points of every third picture, then everything
            x = bettered(worn, x, B, B2, pose, P0, W0, P, W, q, found, tie, rest, met, some, r, face, ease, hold(r), grasp)
        if best[0] < 1e-3:
            break
    q = B @ best[1]; P, W = pose(q); found = {s: looked(worn, P, W, s, every_, things, near=NEAR, room=room) for s in SIDES}; new = {**clip, "times": np.round(t, 4).tolist(), "hips": np.round(hips, 5).tolist(), "turns": {}}
    for n in set(clip["turns"]) | {s + b for s in SIDES for b in ("Arm", "ForeArm", "Hand") + tuple(h for *_, h in HELPERS)}:
        if n in of:
            i, j = of[n], body.parent[of[n]]; o = W[:, i] if j < 0 else np.swapaxes(W[:, j], 1, 2) @ W[:, i]; v = Rotation.from_matrix(o).as_quat(); f = np.where((v[1:] * v[:-1]).sum(1) < 0, -1.0, 1.0); new["turns"][n] = np.round(v * np.concatenate([[1.0], np.cumprod(f)])[:, None], 5).tolist()
    going = {s: P[:, of[s + "Hand"]] - P0[:, of[s + "Hand"]] for s in SIDES}; new = carried(new, going, m, (P0, W0, P, W, of)); told = {"before": before, "after": {s: summed(found[s], t) for s in SIDES}, "moved": round(1000 * max(float(np.linalg.norm(v, axis=1).max()) for v in going.values()), 1)}
    told["jerk_added"] = round(max(float(np.linalg.norm(np.diff(v, 2, axis=0), axis=1).max()) * RATE ** 2 for v in going.values()), 1) if m > 2 else 0.0; a, b = ({s: np.degrees(bend(p, of, s)) for s in SIDES} for p in (P0, P)); told["wrist"] = round(max(float((b[s] - maximum_filter1d(a[s], RATE + 1, mode="nearest")).max()) for s in SIDES), 1); told["wrist_most"] = [round(max(float(v[s].max()) for s in SIDES), 1) for v in (a, b)]
    g = tie > .9; told["gap"] = round(1000 * float((apart(P, of) - apart(P0, of))[g & (apart(P0, of) < .09)].max(initial=0)), 1); told["slid"] = round(1000 * max([float(np.linalg.norm((lambda f: f(P) - f(P0))(lambda p: p[:, of[s + "HandMiddle1"]] - np.einsum("tk,tkc->tc", grasp[s][1], p[:, [of[SIDES[1 - k] + b] for b in ("Arm", "ForeArm", "Hand")]])), axis=1)[grasp[s][0] > .9].max(initial=0)) for k, s in enumerate(SIDES)]), 1); told["off"] = round(1000 * float((aloof(worn, found, rest, tie, every_, .9)).max(initial=0)), 1); told["apart"] = round(1000 * untouched(found, met), 1); return new, told


NEAR, WRIST, ROOM = .02, np.radians(5), .0009  # how far off a surface still counts, how much more a wrist may bend, how far off it is aimed for


def bend(P, of, side):
    """How far the hand is bent out of the line of the forearm."""
    f, g = unit(P[:, of[side + "Hand"]] - P[:, of[side + "ForeArm"]]), unit(P[:, of[side + "HandMiddle1"]] - P[:, of[side + "Hand"]]); return np.arccos(np.clip((f * g).sum(1), -1, 1))


def allowed(was):
    """5 degrees more than it was within half a second, never over 45 unless it was."""
    was = maximum_filter1d(was, RATE + 1, mode="nearest"); return np.maximum(was, np.minimum(was + WRIST, np.pi / 4))


def curves(m, loop, space=.25):
    """Even curves with a knot every quarter of a second: (frames, knots), and their second differences as m/s2. Those of a loop close."""
    if m < 4:
        return np.ones((m, 1)), np.zeros((m, 1))
    n = max(1, int(np.floor((m - 1) / RATE / space))); u = np.arange(m) / (m - 1) * n; K = n if loop else n + 3; B = np.zeros((m, K)); i = np.minimum(u.astype(int), n - 1); f = u - i
    for k, w in enumerate(((1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f ** 2 + 4) / 6, (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6, f ** 3 / 6)):
        np.add.at(B, (np.arange(m), (i + k) % K if loop else i + k), w)
    D = np.zeros((m, K)); D[1:-1] = np.diff(B, 2, axis=0) * RATE ** 2
    if loop:
        D[0] = D[-1] = (B[1] - 2 * B[0] + B[-2]) * RATE ** 2
    return B, D


def off(worn, rows, side):
    """How far the nearest place of a hand is from the trunk or the leg (0: it touches)."""
    d = [float(r[2][worn.palm[side][r[1]]].max(initial=-NEAR)) for r in rows or () if r[0] != "other arm"]; return max(0.0, -max(d, default=-NEAR))


def between(rows):
    """How far the two hands are from each other, skin to skin (2 cm: that or more)."""
    return max(0.0, -max((float(r[2].max()) for r in rows or () if r[0] == "other arm"), default=-NEAR))


def eased_apart(worn, P, W, tie, loop):
    """For hands that belong together: how far the right one stands off the left one so that they touch and are not in each other (metres, frame by frame), the shortest of many ways, the same way seen from the left hand all the time."""
    of, m = worn.body.of, len(P); at = np.flatnonzero(tie > .3); shells = [worn.shells[s].get("other arm") for s in SIDES]
    if not len(at) or None in shells:
        return np.zeros((m, 3))
    L = W[:, of["LeftHand"]]; hands = [worn.arm[s][worn.palm[s]] for s in SIDES]; kept = {}; seen = lambda v: unit(np.einsum("tji,tj->ti", L[at], v[at]).mean(0)); a, b = (flat(worn.body, W, s) for s in SIDES)

    def deep(i, go, thin):  # each hand in the other
        p = worn.all_posed(P, W, i, kept); return max(shells[0].deep(p, p[hands[0][::thin]].astype(float) - go)[0].max(), shells[1].deep(p, p[hands[1][::thin]].astype(float) + go)[0].max())
    few = at[np.linspace(0, len(at) - 1, min(len(at), 5)).astype(int)]; ways = [seen(a - b), seen(P[:, of["RightHandMiddle1"]] - P[:, of["LeftHandMiddle1"]])] + [unit(np.array([x, y, z], float)) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z]; best = (.081, ways[0])
    for n in ways:
        x = 0.0
        for i in few:
            while x < best[0] and deep(i, L[i] @ n * x, 5) > .0015:
                x += .006
            if x >= best[0]:
                break
        if x < best[0]:
            best = (x, n)
        if n is ways[0] and x < .045:  # out of each other the way the palms look, so that they do not slide along each other
            break
    n = best[1]; need = np.zeros(m)
    for i in at:  # from what the picture before needed, up or down
        x = need[i - 1] if i else 0.0
        while x > 0 and deep(i, L[i] @ n * (x - .003), 2) < .0012:
            x = max(0.0, x - .003)
        while x < .08 and deep(i, L[i] @ n * x, 2) >= .0012:
            x += .003
        need[i] = x
    e = "wrap" if loop else "nearest"; peak = np.flatnonzero((need > 0) & (need >= maximum_filter1d(need, 9, mode=e) - 1e-9))  # a slow line through the moments they touch, not a beat with every clap
    if not len(peak):
        return np.zeros((m, 3))
    line = np.interp(np.arange(m), peak, need[peak], period=m - 1 if loop else None) if len(peak) > 1 else np.full(m, need[peak[0]]); even = gaussian_filter1d(line, 3, mode=e) if m > 3 else line; even = even + gaussian_filter1d(maximum_filter1d(np.maximum(0, need - even), 13, mode=e), 3, mode=e) if m > 3 else even; return (L @ n) * even[:, None]


def grasped(worn, P, side, found, tie, loop):
    """Where a hand lies on the other arm for a while (it holds the elbow, the arms are folded): how much (0 to 1), and the place of that arm, as shares of its shoulder, elbow and wrist."""
    of, m = worn.body.of, len(P); o = SIDES[1 - SIDES.index(side)]; on = np.array([tie[i] < .5 and any(r[0] == "other arm" and r[2][worn.palm[side][r[1]]].max(initial=-1) > -.003 for r in found.get(i, ())) for i in range(m)]); long = np.zeros(m); i = 0
    while i < m:
        j = i
        while j < m and on[j]:
            j += 1
        if j - i >= min(m, 8):
            long[i:j] = 1
        i = j + 1
    q = P[:, of[side + "HandMiddle1"]]; best = None
    for a, b, k in (("Arm", "ForeArm", 0), ("ForeArm", "Hand", 1)):
        A, B = P[:, of[o + a]], P[:, of[o + b]]; u = np.clip(((q - A) * (B - A)).sum(1) / ((B - A) ** 2).sum(1), 0, 1); d = np.linalg.norm(q - A - u[:, None] * (B - A), axis=1); w = np.zeros((m, 3)); w[:, k] = 1 - u; w[:, k + 1] = u; best = (d, w) if best is None else (np.minimum(d, best[0]), np.where((d < best[0])[:, None], w, best[1]))
    e = "wrap" if loop else "nearest"; return gaussian_filter1d(long, 2, mode=e) if m > 3 else long, gaussian_filter1d(best[1], 2, axis=0, mode=e) if m > 3 else best[1]


def untouched(found, met):
    """Of all the times the hands touched (`met`): how far they stay apart now at the nearest picture of each, the worst one."""
    out, i = 0.0, 0
    while i < len(met):
        j = i
        while j < len(met) and met[j]:
            j += 1
        if j > i:
            out = max(out, min(between(found[s].get(k)) for s in SIDES for k in range(max(0, i - 2), min(len(met), j + 2))))
        i = j + 1
    return out


def aloof(worn, found, rest, tie, frames, over=.05):
    """How far resting hands lie off, frame by frame; of two that belong together the nearer one counts: the other lies on it."""
    out = []
    for i in frames:
        d = {s: off(worn, found[s].get(i), s) for s in SIDES if rest[s][i] > over}; d = {None: min(d.values())} if len(d) == 2 and tie[i] > .5 else d; out.append(max((v * (rest[s][i] if s else 1) for s, v in d.items()), default=0.0))
    return np.array(out)


def resting(worn, P, W, side, found, loop):
    """Where a hand lies on the own body: it touches it (or is in it) and stays there for a while. 0 to 1, taken up and let go evenly."""
    of, m = worn.body.of, len(P); to = np.einsum("tji,tj->ti", W[:, of["Spine2"]], P[:, of[side + "Hand"]] - P[:, of["Spine2"]]); v = np.linalg.norm(np.gradient(to, axis=0), axis=1) * RATE if m > 2 else np.zeros(m); on = np.array([v[i] < .12 and off(worn, found.get(i), side) < .002 for i in range(m)]); i = 0; long = np.zeros(m)
    while i < m:
        j = i
        while j < m and on[j]:
            j += 1
        if j - i >= min(m, 9):
            long[i:j] = 1
        i = j + 1
    return long if m < 4 else np.clip(gaussian_filter1d(long, 2, mode="wrap" if loop else "nearest"), 0, 1)


def longest(P, of, side):
    """How far from its shoulder a hand may go: a little less than the whole arm, or as far as it did."""
    S, E, H = (P[:, of[side + b]] for b in ("Arm", "ForeArm", "Hand")); return np.maximum(.9985 * (np.linalg.norm(E - S, axis=1) + np.linalg.norm(H - E, axis=1)), np.linalg.norm(H - S, axis=1))


def flat(body, W, side):
    """Which way the palm looks, frame by frame."""
    i = body.of[side + "Hand"]; return W[:, i] @ (body.world[i].T @ body.hand[side][:, 1])


def facing(worn, P, W, side, found, rest):
    """Where a hand rests: with its palm (-1), with its back (1) or neither (0), over each rest as a whole."""
    of = worn.body.of; palm = flat(worn.body, W, side); a = np.zeros(len(P))
    for i in np.flatnonzero(rest > .05):
        a[i] = palm[i] @ unit(self_out(P[i], of, side, P[i, of[side + "HandMiddle1"]][None])[0])
    out = np.zeros(len(P)); on = rest > .05; i = 0
    while i < len(P):
        j = i
        while j < len(P) and on[j]:
            j += 1
        if j > i:
            v = (a[i:j] * rest[i:j]).sum() / rest[i:j].sum(); out[i:j] = np.sign(v) if abs(v) > .12 else 0
        i = j + 1
    return out


def local(P, W, of, side):
    f = np.swapaxes(W[:, of[side + "ForeArm"]], 1, 2) @ W[:, of[side + "Hand"]]; return f


def bettered(worn, x, B, B2, pose, P0, W0, P, W, q, found, tie, rest, met, some, turn, face, ease, hold=.02, grasp=None):
    """One step nearer: what every place that is in something, or close to it, asks of the 14 numbers of its picture (hand 3, elbow, turn 3, each side), and what keeps the movement as it was."""
    body, of, m = worn.body, worn.body.of, len(P0); K = B.shape[1]; step = np.array([.004] * 3 + [.03] + [.03] * 3); less = [[], [], [], []]; T = lambda p, w: (np.einsum("tbij,bkj->tbik", w, body.world), p); near_ = {}
    for s in SIDES:
        for i in some:
            rows = found[s].get(i)
            if not rows:
                continue
            for r in rows:
                pick = np.argsort(-r[2]); taken = []; pts = worn.points[worn.arm[s][r[1]]]
                for j in pick[:120]:
                    if len(taken) > 9 or r[2][j] < -.012 and len(taken) > 3:
                        break
                    if all(((pts[j] - pts[k]) ** 2).sum() > .012 ** 2 for k in taken):
                        taken.append(j)
                near_.setdefault((s, r[0] == "other arm"), []).append((np.full(len(taken), i), r[1][taken], r[2][taken], r[3][taken]))
    shifted = {}
    for c in range(7):
        d = np.zeros(14); d[c] = d[c + 7] = step[c]; shifted[c] = pose(q + d)
    def places(p, w, fr, rows):
        o, wt, pt = worn.order[rows], worn.weights[rows], worn.points[rows]; w_ = w[fr[:, None], o] @ np.swapaxes(body.world[o], 2, 3); return np.einsum("nk,nki->ni", wt, np.einsum("nkij,nkj->nki", w_, pt[:, None] - body.place[o]) + p[fr[:, None], o])
    lies_ = lambda k: rest[SIDES[k]] * np.array([tie[i] < .5 or off(worn, found[SIDES[k]].get(i), SIDES[k]) <= off(worn, found[SIDES[1 - k]].get(i), SIDES[1 - k]) for i in range(m)])
    A = np.zeros((m, 14, 14)); g = np.zeros((m, 14)); one = []  # one: rows that count only when they are broken
    for (s, arm), parts in near_.items():
        fr, rr, dd, way = (np.concatenate([p[k] for p in parts]) for k in range(4))
        if arm:  # two hands that belong together are kept by their places to each other instead
            z = ~((tie[fr] > .5) & worn.palm[s][rr]) | (turn > 12) & (dd > .002); fr, rr, dd, way = fr[z], rr[z], dd[z], way[z]
            if not len(fr):
                continue
        rows = worn.arm[s][rr]; q0 = places(P, W, fr, rows); k = SIDES.index(s); n = way; J = np.zeros((len(fr), 14)); deep = dd > .015
        if deep.any() and not arm:
            for i in np.unique(fr[deep]):
                z = (fr == i) & deep; n[z] = unit(n[z] + np.clip((dd[z] - .015) / .02, 0, 3)[:, None] * self_out(P[i], of, s, q0[z]))
        if arm:  # fingers among fingers: all of one picture go one way
            n = unit(.5 * n + np.stack([np.bincount(fr, n[:, c] * np.maximum(dd, 1e-4), m) for c in range(3)], 1)[fr] / np.maximum(np.bincount(fr, np.maximum(dd, 1e-4), m)[fr], 1e-9)[:, None])
        for c in range(7):
            J[:, 7 * k + c] = (n * (places(*shifted[c], fr, rows) - q0)).sum(1) / step[c]
        if not arm and face[s].any():  # and lies flat on it
            h = worn.palm[s][rr] & (dd > -.018); N = np.stack([np.bincount(fr[h], n[h, c], m) for c in range(3)], 1); size = np.linalg.norm(N, axis=1); w = np.where(size > 1e-6, lies_(k) * abs(face[s]), 0) / .30; N = N / np.maximum(size, 1e-6)[:, None] * face[s][:, None]; a0 = flat(body, W, s); a = np.zeros((m, 3, 14))
            for c in range(7):
                a[:, :, 7 * k + c] = (flat(body, shifted[c][1], s) - a0) / step[c]
            a *= w[:, None, None]; A += np.einsum("tac,tad->tcd", a, a); g += np.einsum("tac,ta->tc", a, (N - a0) * w[:, None])
        if arm:  # what it touches is the other arm: that goes too
            o = SIDES[1 - k]; bones = np.array([i for b, i in of.items() if b.startswith(o) and ("ForeArm" in b or "Hand" in b)]); on = q0 + n * dd[:, None]; b = bones[np.linalg.norm(P[fr][:, bones] - on[:, None], axis=2).argmin(1)]
            for c in range(7):
                Ps, Ws = shifted[c]; R = Ws[fr, b] @ np.swapaxes(W[fr, b], 1, 2); J[:, 7 * (1 - k) + c] = -(n * (Ps[fr, b] + np.einsum("nij,nj->ni", R, on - P[fr, b]) - on)).sum(1) / step[c]
        hard = .0005 if turn < 13 else .00015; one.append((fr, J / hard, np.clip(dd + ROOM, None, .03) / hard))  # in the end this counts more than any wish
        lies = np.zeros(m) if arm else lies_(k)
        if lies.any():  # a hand that rests lies on what it rests on, hands that touched touch
            h = worn.palm[s][rr] & (lies[fr] > .05); top = np.full(m, -9.0); np.maximum.at(top, fr[h], dd[h]); h &= dd == top[fr]; w = .5 * lies[fr[h]] / .001; a = J[h] * w[:, None]; np.add.at(A, fr[h], a[:, :, None] * a[:, None]); np.add.at(g, fr[h], a * ((dd[h] + .0008) * w)[:, None])
    for k, s in enumerate(SIDES):  # nowhere the arm does not reach: there it would stop with a jerk
        v = P0[:, of[s + "Hand"]] + q[:, 7 * k:7 * k + 3] - P0[:, of[s + "Arm"]]; size = np.linalg.norm(v, axis=1); J = np.zeros((m, 14)); J[:, 7 * k:7 * k + 3] = -v / size[:, None]; one.append((np.arange(m), J / .0002, (size - longest(P0, of, s) + .0002) / .0002))
    keep = np.tile([.6 / .05] * 3 + [.3 / .45] + [.5 / .30] * 3, 2)[None].repeat(m, 0)
    for k, s in enumerate(SIDES):
        keep[:, 7 * k + 4:7 * k + 7] *= 1 + 2 * rest[s][:, None]; L0 = local(P0, W0, of, s); R = lambda w: Rotation.from_matrix(local(None, w, of, s) @ np.swapaxes(L0, 1, 2)).as_rotvec(); r0 = R(W); J = np.stack([(R(shifted[c][1]) - r0) / step[c] for c in range(7)], 2) * .16 / .35; A[:, 7 * k:7 * k + 7, 7 * k:7 * k + 7] += np.einsum("tac,tad->tcd", J, J); g[:, 7 * k:7 * k + 7] -= np.einsum("tac,ta->tc", J, r0 * .16 / .35)
    A[:, range(14), range(14)] += keep ** 2; g -= keep ** 2 * q
    half, lone = {}, {}
    if tie.any():  # hands that belong together keep their places to each other
        hl, hr = of["LeftHand"], of["RightHand"]; gone = (P[:, hr] - P[:, hl]) - np.einsum("tij,tj->ti", W[:, hl] @ np.swapaxes(W0[:, hl], 1, 2), P0[:, hr] - P0[:, hl] + ease); J = np.zeros((m, 6, 14))
        for c in range(7):
            Ps = shifted[c][0]; J[:, :3, c] = -(Ps[:, hl] - P[:, hl]) / step[c]; J[:, :3, c + 7] = (Ps[:, hr] - P[:, hr]) / step[c]
        spun = lambda w: Rotation.from_matrix(np.swapaxes(w[:, hl] @ np.swapaxes(W0[:, hl], 1, 2), 1, 2) @ w[:, hr] @ np.swapaxes(W0[:, hr], 1, 2)).as_rotvec(); r0 = spun(W)
        for c in range(7):  # as they really are turned, the wrists held
            for k in (0, 7):
                if (c, k) not in half:
                    d = np.zeros(14); d[c + k] = step[c]; half[c, k] = pose(q + d)[1]
                J[:, 3:, c + k] = (spun(half[c, k]) - r0) / step[c]
                if not k:
                    J[:, :3, c] -= (np.einsum("tij,tj->ti", (half[c, k][:, hl] - W[:, hl]) @ np.swapaxes(W0[:, hl], 1, 2), P0[:, hr] - P0[:, hl] + ease)) / step[c]
        w = tie[:, None] * np.array([1 / .0015] * 3 + [1 / .03] * 3); r = np.concatenate([gone, r0], 1) * w; J = J * w[:, :, None]; A += np.einsum("tac,tad->tcd", J, J); g -= np.einsum("tac,ta->tc", J, r)
    for k, s in enumerate(SIDES if grasp else ()):  # a hand on the other arm stays at its place there
        on, share = grasp[s]
        if on.any():
            bones = [of[SIDES[1 - k] + b] for b in ("Arm", "ForeArm", "Hand")]; away = lambda p: p[:, of[s + "HandMiddle1"]] - np.einsum("tk,tkc->tc", share, p[:, bones]); base = away(P); J = np.zeros((m, 3, 14))
            for c in range(7):
                for j in (0, 7):
                    if (c, j) not in lone:
                        d = np.zeros(14); d[c + j] = step[c]; lone[c, j] = pose(q + d)[0]
                    J[:, :, c + j] = (away(lone[c, j]) - base) / step[c]
            w = on[:, None] / .004; J = J * w[:, :, None]; A += np.einsum("tac,tad->tcd", J, J); g -= np.einsum("tac,ta->tc", J, (base - away(P0)) * w)
    acc = B2 @ x; soft = np.tile([.12 / 2] * 3 + [.12 / 20] + [.12 / 25] * 3, 2); C = np.zeros((m, 14, 14)); C[:, range(14), range(14)] = soft ** 2; gc = -soft ** 2 * acc
    band = [(i, j, np.flatnonzero((B[:, i] != 0) & (B[:, j] != 0) | (B2[:, i] != 0) & (B2[:, j] != 0))) for i in range(K) for j in range(i, K)]; band = [b for b in band if len(b[2])]; dx = np.zeros((K, 14))
    for _ in range(5):
        A_, g_, C_, gc_ = A.copy(), g.copy(), C.copy(), gc.copy(); dq = B @ dx; da = B2 @ dx
        for fr, J, need in one:
            on = need > (J * dq[fr]).sum(1); np.add.at(A_, fr[on], J[on][:, :, None] * J[on][:, None]); np.add.at(g_, fr[on], J[on] * need[on][:, None])
        for k in (0, 7):  # no harder than this, whatever it is for
            v = (acc + da)[:, k:k + 3]; size = np.linalg.norm(v, axis=1); i = np.flatnonzero(size > 1.3); u = v[i] / size[i][:, None] / .02; C_[np.ix_(i, range(k, k + 3), range(k, k + 3))] += u[:, :, None] * u[:, None]; gc_[np.ix_(i, range(k, k + 3))] += u * ((1.25 / .02 - (u * acc[i, k:k + 3]).sum(1)))[:, None]
        H = np.zeros((K, 14, K, 14))
        for i, j, f in band:
            h = np.tensordot(B[f, i] * B[f, j], A_[f], 1) + np.tensordot(B2[f, i] * B2[f, j], C_[f], 1); H[i, :, j] = h; H[j, :, i] = h.T
        H = H.reshape(14 * K, 14 * K); H[range(14 * K), range(14 * K)] += 1e-3 + hold * np.diag(H); dx = np.linalg.solve(H, (B.T @ g_ + B2.T @ gc_).ravel()).reshape(K, 14)
    go = np.abs(B @ dx); return x + dx * min(1.0, .05 / max(go[:, [0, 1, 2, 7, 8, 9]].max(), 1e-9), .5 / max(go[:, [3, 4, 5, 6, 10, 11, 12, 13]].max(), 1e-9))


def left(told):
    return sum(v[0] * v[2] for side in told.values() for v in side.values())


def deepest(told):
    return max((v[0] for side in told.values() for v in side.values()), default=0.0)


def apart(P, of):
    """How far the hands are from each other over time: the nearest two of their wrists, knuckles and finger ends (metres)."""
    a, b = (np.stack([P[:, of[s + n]] for n in ("Hand", "HandMiddle1", "HandMiddle3", "HandThumb3") if s + n in of], 1) for s in SIDES); return np.linalg.norm(a[:, :, None] - b[:, None], axis=-1).min((1, 2))


def tied(P, of, loop=False):
    """How much the two hands belong together, frame by frame: 1 where they touch (a clap, folded hands, a thing held by both), nought where each goes its own way."""
    near = np.clip((.125 - apart(P, of)) / .05, 0, 1); n = int(.2 * RATE); mode = "wrap" if loop else "nearest"; return np.clip(gaussian_filter1d(maximum_filter1d(near, 2 * n + 1, mode=mode), n / 2.5, mode=mode), 0, 1)


# where a hand may be led to (centimetres) and how far the elbow turns about the line from shoulder to hand (degrees)
FAR, WAYS, ROLLS = (3, 7, 13, 21), ((1, 0, 0), (.7, 0, .7), (.7, 0, -.7), (0, 0, 1), (0, 0, -1), (.7, .7, 0), (.5, .7, .5)), (-25, 0, 30, 65)
CHOICES = np.array([(0, 0, 0, r) for r in ROLLS] + [(f * w[0], f * w[1], f * w[2], r) for f in FAR for w in WAYS for r in ROLLS], float) * [.01, .01, .01, np.pi / 180]


def led(worn, P0, W0, side, wrong, things, loop, step=6, cap=None):
    """The way an arm goes round what it was in: at every fifth of a second all of `CHOICES` are looked at, and the way through them that is clean, short and even is taken. Gives the push of the hand and the roll of the elbow."""
    body, of, m = worn.body, worn.body.of, len(P0); keys = np.unique(np.concatenate([np.arange(0, m, step), [m - 1]])); near = np.zeros(m, bool)
    for i in wrong:
        near[max(0, i - 10):i + 11] = True
    look = [j for j, i in enumerate(keys) if near[i]]; K = len(CHOICES); cost = np.full((len(keys), K), 1e4); cost[:, ROLLS.index(0)] = 0; still = .5 * ((np.linalg.norm(CHOICES[:, :3], axis=1) / .04) ** 1.5 * .5 + abs(CHOICES[:, 3] / .7) ** 2); turn = np.zeros((len(keys), 3, 3)); arm = worn.few[side]
    for j, i in enumerate(keys):  # the ways are told in the axes of the chest
        up = unit(P0[i, of["Neck"]] - P0[i, of["Hips"]]); x = P0[i, of[side + "Arm"]] - P0[i, of[("Right" if side == "Left" else "Left") + "Arm"]]; x = unit(x - (x @ up) * up); z = np.cross(x, up) * (1 if side == "Left" else -1); turn[j] = np.stack([x, up, z], 1)
    for j in look:
        i = keys[j]; push = {s: np.zeros((K, 3)) for s in SIDES}; roll = {s: np.zeros(K) for s in SIDES}; push[side] = CHOICES[:, :3] @ turn[j].T; roll[side] = CHOICES[:, 3] * (1 if side == "Left" else -1); P, W = moved(body, np.repeat(P0[i][None], K, 0), np.repeat(W0[i][None], K, 0), push, roll, cap=cap and {s: np.full(K, cap[s][i]) for s in SIDES})
        p = worn.all_posed(P0, W0, i, {}); q = np.concatenate([worn.some_posed(P[k], W[k], side)[:56] for k in range(K)]); deep = np.zeros(len(q))
        for name, shell in worn.shells[side].items():
            deep = np.maximum(deep, shell.deep(p, q, k=6)[0])
        for name, pts, shell in things:
            deep = np.maximum(deep, shell.deep(pts[i], q, k=6)[0])
        deep = deep.reshape(K, -1).max(1); cost[j] = np.minimum(np.maximum(deep - .0015, 0) / .0025, 60) + (deep > .003) * 3 + still
    gap = (((CHOICES[:, None, :3] - CHOICES[None, :, :3]) / .035) ** 2).sum(-1) + ((CHOICES[:, None, 3] - CHOICES[None, :, 3]) / .5) ** 2; best = cost[0].copy(); back = np.zeros((len(keys), K), int)
    for j in range(1, len(keys)):
        a = best[None] + gap; back[j] = a.argmin(1); best = a[np.arange(K), back[j]] + cost[j]
    k = int(best.argmin()); way = np.zeros(len(keys), int)
    for j in range(len(keys) - 1, -1, -1):
        way[j] = k; k = back[j, k]
    x = np.concatenate([np.einsum("jab,jb->ja", turn, CHOICES[way, :3]), (CHOICES[way, 3] * (1 if side == "Left" else -1))[:, None]], 1); x = np.stack([np.interp(np.arange(m), keys, x[:, c]) for c in range(4)], 1); x = gaussian_filter1d(x, 3.0, axis=0, mode="wrap" if loop else "nearest"); return x[:, :3], x[:, 3]


def moved(body, P0, W0, push, roll, spin=None, cap=None):
    """The arms led by `push` (the hand, metres), `roll` (the elbow about the line from shoulder to hand) and `spin` (the turn of the hand, a rotation vector); else the hand keeps its turn, but its wrist never bends more than `cap`: then the hand gives way."""
    P, W = P0.copy(), W0.copy(); of = body.of
    for s in SIDES:
        a, e, h = of[s + "Arm"], of[s + "ForeArm"], of[s + "Hand"]
        if not abs(push[s]).any() and not abs(roll[s]).any() and (spin is None or not abs(spin[s]).any()):
            continue
        S, E, H = P0[:, a], P0[:, e], P0[:, h]; up, fore = np.linalg.norm(E - S, axis=1), np.linalg.norm(H - E, axis=1); G = H + push[s]; d = unit(G - S); far = np.clip(np.linalg.norm(G - S, axis=1), np.minimum(abs(up - fore) + .01, np.linalg.norm(H - S, axis=1)), longest(P0, of, s)); G = S + d * far[:, None]
        pole = (E - S); pole = np.einsum("tij,tj->ti", least(unit(H - S), d), pole); pole = pole - (pole * d).sum(1, keepdims=True) * d; pole = unit(pole); pole = np.einsum("tij,tj->ti", Rotation.from_rotvec(d * roll[s][:, None]).as_matrix(), pole); c = np.clip((up ** 2 + far ** 2 - fore ** 2) / (2 * up * far), -1, 1)
        N = S + d * (up * c)[:, None] + pole * (up * np.sqrt(1 - c ** 2))[:, None]; turn = {a: least(unit(E - S), unit(N - S)), e: least(unit(H - E), unit(G - N))}; go = {a: (S, S), e: (E, N), h: (H, G)}
        if spin is not None or cap is not None:
            hand = np.eye(3)[None].repeat(len(P0), 0) if spin is None else Rotation.from_rotvec(spin[s]).as_matrix()
            if cap is not None:
                f, v = unit(G - N), np.einsum("tij,tj->ti", hand, unit(P0[:, of[s + "HandMiddle1"]] - H)); ax = np.cross(v, f); size = np.linalg.norm(ax, axis=1); hand = Rotation.from_rotvec(ax / np.maximum(size, 1e-9)[:, None] * np.maximum(0, np.arctan2(size, (v * f).sum(1)) - cap[s])[:, None]).as_matrix() @ hand
            turn[h] = hand
        for i, n in enumerate(body.names):  # everything that hangs on the arm goes with its bone
            k = i
            while k >= 0 and k not in go:
                k = body.parent[k]
            if k < 0:
                continue
            R = turn.get(k); old, new = go[k]; W[:, i] = W0[:, i] if R is None else R @ W0[:, i]; P[:, i] = new + ((P0[:, i] - old) if R is None else np.einsum("tij,tj->ti", R, P0[:, i] - old))
        for x, y, z in ((s + x, s + y, s + z) for x, y, z in HELPERS):
            if x in of and z in of:
                A, L, w = W[:, of[x]] @ body.world[of[x]].T, W[:, of[y]] @ body.world[of[y]].T, body.world[of[z]]; W[:, of[z]] = A @ Rotation.from_rotvec(Rotation.from_matrix(np.swapaxes(A, 1, 2) @ L).as_rotvec() / 2).as_matrix() @ w
    return P, W


def carried(clip, going, m, bones=None):
    """What a hand holds goes with it, and what is worn on the (left) forearm with that."""
    if "props" not in clip or not any(abs(v).max() > 1e-6 for v in going.values()) and bones is None:
        return clip
    props = {}
    for k, v in clip["props"].items():
        if "track" in v and len(v["track"]) == m and k not in SOLID:
            tr = np.array(v["track"], float)
            for a, z, who in v.get("held", []):
                i = slice(int(round(a * RATE)), int(round(z * RATE)) + 1)
                if who in ("left", "right") and bones:
                    P0, W0, P, W, of = bones; e = of[who.capitalize() + "Hand"]; R = W[i, e] @ np.swapaxes(W0[i, e], 1, 2); tr[i, :3] = P[i, e] + np.einsum("tij,tj->ti", R, tr[i, :3] - P0[i, e]); tr[i, 3:] = Rotation.from_matrix(R @ Rotation.from_quat(tr[i, 3:]).as_matrix()).as_quat()
                elif who in ("left", "right"):
                    tr[i, :3] += going[who.capitalize()][i]
                elif who == "both":
                    tr[i, :3] += (going["Left"][i] + going["Right"][i]) / 2
                elif who == "forearm" and bones:
                    P0, W0, P, W, of = bones; e = of["LeftForeArm"]; R = W[i, e] @ np.swapaxes(W0[i, e], 1, 2); tr[i, :3] = P[i, e] + np.einsum("tij,tj->ti", R, tr[i, :3] - P0[i, e]); tr[i, 3:] = Rotation.from_matrix(R @ Rotation.from_quat(tr[i, 3:]).as_matrix()).as_quat()
            v = {**v, "track": np.round(tr, 5).tolist()}
        props[k] = v
    return {**clip, "props": props}


def main(argv):
    glb, clips, out, *more = argv; worn = Worn.read(glb); data = json.loads(Path(clips).read_text()); names = sorted(data["clips"]); only = "--measure" in more
    if "--part" in more:
        i = more.index("--part"); k, n = map(int, more[i + 1].split("/")); names = names[k::n]; del more[i:i + 2]
    names = [n for n in more if not n.startswith("--")] or names; told, kept = {}, {}
    for n in names:
        if only:
            told[n] = {"before": measure(worn, data["clips"][n]), "body in": body_in(worn, data["clips"][n])}
        else:
            kept[n], told[n] = clear(worn, data["clips"][n])
        print(Path(glb).stem, n, json.dumps(told[n]), flush=True)
    Path(out).write_text(json.dumps({"told": told, "clips": kept}, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1:])
