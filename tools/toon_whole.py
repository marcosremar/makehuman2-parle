"""
    License information: data/licenses/makehuman_license.txt

    A whole body, the first step of the chain (`toon_pilot`): a finished character has skin only where its old clothes let one see it. What they hid is put back here, so that the steps
    after this one find a body without holes, to form and to dress anew. It is for people who take all of their old clothes off (`scene.who`); a body that is whole stays as it is.

    The body of a file is a part of the base mesh (`base.obj`): by its place on the map each point is one of that mesh, and that tells which faces are missing (`holes`). Where they go
    comes from a whole man or woman (`whole.npz`), carried over by the bones and their weights (`carried`) and drawn to the rim of the skin that is there by one smooth field (`field`). The new
    points hang on the bones as those of that body do, and lie on the map where the base mesh has them; the shape keys are all of the face and leave them where they are.

    Numpy alone, but for `apply`, which runs inside Blender.
"""
import functools
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
BASE, WHOLE = DATA / "base" / "hm08" / "base.obj", DATA / "parle_toon" / "whole.npz"
# Where a bone points: to the joint of the next one. The others go along as they are.
NEXT = {"Hips": "Spine", "Spine": "Spine1", "Spine1": "Spine2", "Spine2": "Neck", "Neck": "Head", "Head": "HeadTop_End"}
for side in ("Left", "Right"):
    NEXT |= {side + one: side + two for one, two in (("UpLeg", "Leg"), ("Leg", "Foot"), ("Foot", "ToeBase"), ("ToeBase", "Toe_End"), ("Shoulder", "Arm"), ("Arm", "ForeArm"), ("ForeArm", "Hand"),
                                                     ("Hand", "HandMiddle1"))}
# Joints the field leaves in their place: where a whole leg is missing, nothing else would hold it.
HELD = ("Hips", "Spine", "Spine1", "Spine2", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot")
# What is higher than this share of the way from the joint of the head to the end of its bone is the scalp.
SCALP = 0.6
# Two places of the map are the same within this; the nearest two of the base mesh lie further apart.
SAME = 1e-5


# The next two are those of `toon_tailor`. Nothing is taken from there: the chain keeps finished bodies as long as the modules they were made with, and all these import, stay as they are.

def unit(way):
    return way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-12)


def places_of(points):
    """The number of the place of each point: the file splits a point at every seam of the map."""
    return np.unique(np.round(points / 1e-4).astype(np.int64), axis=0, return_inverse=True)[1].ravel()


# ---- the base mesh, and what of it a file has

@functools.lru_cache(maxsize=1)
def base_mesh():
    """The skin of the base mesh: its faces as triangles, two for each (2 q x 3 numbers of points, first the halves (0, 1, 2) of all, then (0, 2, 3)), the same as places on the map (`spots`),
    where those lie (`flat`) and of which point each is (`of`)."""
    flat, faces, body = [], [], False
    for line in BASE.read_text(encoding="utf-8").splitlines():
        if line.startswith("vt "):
            flat.append(line[3:])
        elif line.startswith("g "):
            body = line.split()[1] == "body"
        elif body and line.startswith("f "):
            faces.append(line[2:])
    flat = np.array(" ".join(flat).split(), float).reshape(len(flat), -1)[:, :2]
    corners = np.array(" ".join(faces).replace("/", " ").split(), np.int64).reshape(len(faces), 4, -1) - 1
    halves = lambda some: np.concatenate([some[:, [0, 1, 2]], some[:, [0, 2, 3]]])
    of = np.full(len(flat), -1)
    of[corners[..., 1]] = corners[..., 0]
    return SimpleNamespace(faces=corners[..., 0], spots=corners[..., 1], triangles=halves(corners[..., 0]), corners=halves(corners[..., 1]), flat=flat, of=of)


def spots_of(uv, flat):
    """Which place of the map of the base mesh (its number) each of `uv` (n x 2) is, -1 for none."""
    cell = lambda at: at[:, 0].astype(np.int64) * (1 << 24) + at[:, 1].astype(np.int64)
    known = cell(np.round(flat / SAME))
    order = np.argsort(known)
    known, best, found = known[order], np.full(len(uv), 2 * SAME), np.full(len(uv), -1)
    # A place right at the edge of a cell may have been rounded into the next one.
    for aside in (-1, 0, 1):
        for up in (-1, 0, 1):
            wanted = cell(np.round(uv / SAME) + (aside, up))
            at = np.minimum(np.searchsorted(known, wanted), len(known) - 1)
            far = np.where(known[at] == wanted, np.abs(flat[order[at]] - uv).max(axis=1), np.inf)
            nearer = far < best
            best[nearer], found[nearer] = far[nearer], order[at[nearer]]
    return found


def edges_of(triangles):
    """The three sides of each triangle (3 t x 2, the lower number first)."""
    return np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)


def in_groups(triangles):
    """The number of the group each triangle belongs to: those that hang together by their sides."""
    sides, number = np.unique(edges_of(triangles), axis=0, return_inverse=True)
    number, group = number.ravel().reshape(3, -1), np.arange(len(triangles))
    while True:
        least = np.full(len(sides), len(triangles))
        np.minimum.at(least, number, np.broadcast_to(group, number.shape))
        now = np.minimum(group, least[number].min(axis=0))
        if (now == group).all():
            return group
        group = now


def holes(base, own, triangles, place):
    """The triangles of the base mesh (their numbers in `base.triangles`) that a body lacks. `own` is the point of the base mesh each of its points is (-1: none), `triangles` its faces and
    `place` the number of the place of each point: the file splits points at the seams of the map. A face the fork made anew, as it does about the lips of women, is not missing: there the
    skin goes on, while a hole has an open rim."""
    count = base.triangles.max() + 1
    word = lambda some: np.sort(some, axis=1) @ np.array([count * count, count, 1])
    there = own[triangles]
    there = np.unique(word(there[(there >= 0).all(axis=1)]))
    # A file may have split a face along its other diagonal, and may have one half of it.
    has = np.stack([np.isin(word(base.faces[:, corners]), there) for corners in ([0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3])])
    lost = np.flatnonzero(np.concatenate([~has[0], ~has[1]]) & ~np.tile(has[2] | has[3], 2))
    if not len(lost):
        return lost
    group = in_groups(base.triangles[lost])
    sides, number, seen = np.unique(edges_of(base.triangles[lost]), axis=0, return_inverse=True, return_counts=True)
    rim = np.flatnonzero(seen == 1)
    at = np.full(count, -1)
    at[own[own >= 0]] = place[own >= 0]
    wide = place.max() + 2
    mine, times = np.unique(edges_of(place[triangles]) @ np.array([wide, 1]), return_counts=True)
    side = np.sort(at[sides[rim]], axis=1)
    key = side @ np.array([wide, 1])
    found = np.minimum(np.searchsorted(mine, key), len(mine) - 1)
    is_open = (side >= 0).all(axis=1) & (mine[found] == key) & (times[found] == 1)
    of_side = np.zeros(len(sides), np.int64)
    of_side[number.ravel()] = np.tile(group, 3)
    total, opened = (np.bincount(of_side[rim], some, len(lost)) for some in (None, is_open.astype(float)))
    return lost[(opened >= 0.5 * total)[group]]


# ---- where it goes

@functools.lru_cache(maxsize=2)
def whole_one(sex):
    """The whole man or woman of the cast: `points` in the order of the base mesh, `joints` and the `weights` (n x bones) in that of `bones`."""
    with np.load(WHOLE) as kept:
        share = np.zeros((len(kept["bone"]), len(kept["bones"])))
        np.put_along_axis(share, kept["bone"].astype(np.int64), kept["share"] / 255.0, axis=1)
        return SimpleNamespace(points=kept[sex] / 16000.0, joints=kept[f"{sex}_joints"].astype(float), bones=kept["bones"].tolist(), weights=share / share.sum(axis=1, keepdims=True))


def turned(way, to):
    """The turn (3 x 3) that takes one way to another by the shortest path."""
    way, to = unit(way), unit(to)
    x, y, z = np.cross(way, to)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + cross + cross @ cross / (1 + way @ to)


def carried(one, joints):
    """The points of the whole body `one` on another skeleton (`joints` by the name of the bone): each bone takes its part along, turned as it lies there, as long as it is there and as thick
    as goes with the size of the person."""
    was, now = dict(zip(one.bones, one.joints)), joints
    tall = lambda at: np.linalg.norm(at["Head"] - (at["LeftFoot"] + at["RightFoot"]) / 2)
    size, out = tall(now) / tall(was), np.zeros_like(one.points)
    for number, bone in enumerate(one.bones):
        some, turn = one.weights[:, number] > 0, size * np.eye(3)
        if bone in NEXT:
            old, new = was[NEXT[bone]] - was[bone], now[NEXT[bone]] - now[bone]
            along = unit(old)
            turn = turned(old, new) @ (turn + (np.linalg.norm(new) / np.linalg.norm(old) - size) * np.outer(along, along))
        out[some] += one.weights[some, number:number + 1] * (now[bone] + (one.points[some] - was[bone]) @ turn.T)
    return out


def field(at, off, to):
    """A smooth field through the steps `off` (m x 3) known at the places `at`, read at the places `to`: of all that pass through them the one that bends least."""
    middle, count = at.mean(axis=0), len(at)
    flat = lambda places: np.concatenate([np.ones((len(places), 1)), places - middle], axis=1)
    apart = lambda places: np.linalg.norm(places[:, None] - at[None], axis=2)
    whole = np.zeros((count + 4, count + 4))
    whole[:count, :count], whole[:count, count:], whole[count:, :count] = apart(at), flat(at), flat(at).T
    share = np.linalg.solve(whole, np.concatenate([off, np.zeros((4, 3))]))
    return np.concatenate([apart(some) @ share[:count] + flat(some) @ share[count:] for some in np.array_split(to, len(to) // 4000 + 1)])


def slit_closed(points, own, triangles, one):
    """How far each point goes (n x 3) so that the scalp is closed: the seam of the map runs over it from front to back, and in the files of the cast its two sides stand up to 8 mm apart
    there, which the hair hides. `own` is the point of the base mesh each one is. The two that are one point of it meet half way; those of the lids and the lips lie apart by right."""
    head, end = (one.joints[one.bones.index(bone)][2] for bone in ("Head", "HeadTop_End"))
    high = np.zeros(len(points), bool)
    high[triangles] = True
    high &= (own >= 0) & (one.points[own, 2] > head + SCALP * (end - head))
    count = np.maximum(np.bincount(own[high], minlength=len(one.points)), 1)
    middle = np.stack([np.bincount(own[high], points[high, axis], len(one.points)) / count for axis in range(3)], axis=1)
    step = np.zeros(points.shape)
    step[high] = middle[own[high]] - points[high]
    return step if np.abs(step).max(initial=0) > 1e-5 else np.zeros(points.shape)


def whole(body, sex):
    """What a body lacks, or None if it is whole. `body` has `points` (n x 3, at rest), `uv` (n x 2, where each lies on the map), `triangles` and `joints` (the place of each by the name of
    its bone). Gives the new `points` (m x 3), their `uv` and `weights` (m x bones, in the order of `bones`), `like`, the point of the body each of them is the double of at a seam of the
    map (-1: none), `triangles`, in the numbers of the old points and of the new ones after them, and `step`, how far the old ones go (n x 3, `slit_closed`)."""
    base, one = base_mesh(), whole_one(sex)
    spot = spots_of(body.uv, base.flat)
    own = np.where(spot >= 0, base.of[spot], -1)
    step = slit_closed(body.points, own, body.triangles, one)
    points = body.points + step
    lost = holes(base, own, body.triangles, places_of(points))
    if not len(lost) and not step.any():
        return None
    used = np.unique(body.triangles)
    used = used[own[used] >= 0]
    first, at_spot = np.full(len(one.points), -1), np.full(len(base.flat), -1)
    first[own[used]], at_spot[spot[used]] = used, used
    at, there = carried(one, body.joints), first >= 0
    asked = np.unique(base.triangles[lost])
    fresh, rim = asked[~there[asked]], asked[there[asked]]
    if len(fresh):
        held = np.array([body.joints[bone] for bone in HELD])
        held = held[np.linalg.norm(held[:, None] - at[rim][None], axis=2).min(axis=1) > 0.06]
        at[fresh] += field(np.concatenate([at[rim], held]), np.concatenate([points[first[rim]] - at[rim], 0 * held]), at[fresh])
    wanted = np.unique(base.corners[lost])
    new = wanted[at_spot[wanted] < 0]
    like = first[base.of[new]]
    at_spot[new] = len(body.points) + np.arange(len(new))
    return SimpleNamespace(points=np.where(like[:, None] >= 0, points[like], at[base.of[new]]), uv=base.flat[new], weights=one.weights[base.of[new]], bones=one.bones, like=like,
                           triangles=at_spot[base.corners[lost]], step=step)


# ---- into the scene

def grown(obj, more, uv):
    """Adds the new skin (`whole`) to the mesh of the body; `uv` is where its points lie on the map. A point that is the double of one at a seam of the map takes its weights and its shape keys, so nothing opens there; the others
    hang on the bones by their own weights, and every shape key leaves them where they are."""
    import bmesh
    mesh, back = obj.data, np.array(obj.matrix_world.inverted())
    material = np.empty(len(mesh.polygons), np.int64)
    mesh.polygons.foreach_get("material_index", material)
    groups = {group.name: group.index for group in obj.vertex_groups}
    for number, bone in enumerate(more.bones):
        if bone not in groups and more.weights[:, number].any():
            groups[bone] = obj.vertex_groups.new(name=bone).index
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    keys, hangs, flat, verts = bm.verts.layers.shape.values(), bm.verts.layers.deform.verify(), bm.loops.layers.uv.active, list(bm.verts)
    for at, like, weights in zip((more.points @ back[:3, :3].T + back[:3, 3]).tolist(), more.like.tolist(), more.weights):
        if like >= 0:
            verts.append(bm.verts.new(verts[like].co, verts[like]))
            continue
        verts.append(bm.verts.new(at))
        for key in keys:
            verts[-1][key] = at
        for number in np.flatnonzero(weights).tolist():
            verts[-1][hangs][groups[more.bones[number]]] = float(weights[number])
    usual, spots = int(np.bincount(material).argmax()), np.concatenate([uv, more.uv]).tolist()
    for corners in more.triangles.tolist():
        face = bm.faces.new([verts[number] for number in corners])
        face.smooth, face.material_index = True, usual
        for loop, number in zip(face.loops, corners):
            loop[flat].uv = spots[number]
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def apply(scene):
    """Puts the skin back that the old clothes hid. Only for people who are dressed anew from head to foot: under an old garment that stays there is no use for it, and it could come out."""
    if getattr(scene, "who", None) is None:
        scene.say("the old clothes stay, and with them the skin as it is")
        return
    import parle_polish
    body = scene.body
    triangles, loops = scene.triangles(body)
    spots, uv = np.empty(2 * len(body.data.loops)), np.zeros((len(body.data.vertices), 2))
    body.data.uv_layers.active.data.foreach_get("uv", spots)
    uv[triangles] = spots.reshape(-1, 2)[loops]
    more = whole(SimpleNamespace(points=scene.points(body), uv=uv, triangles=triangles, joints=scene.joints()), scene.sex)
    if more is None:
        scene.say("the skin is whole as it came")
        return
    if more.step.any():
        scene.move(body, more.step)
        scene.say(f"the seam over the scalp closed: its two sides stood {2000 * np.linalg.norm(more.step, axis=1).max():.1f} mm apart")
    grown(body, more, uv)
    # The normals the file brought are written against the faces round a point: with new faces there they would point elsewhere.
    parle_polish.drop_custom_normals(body)
    parle_polish.seamless_normals(body)
    scene.say(f"skin put back under the old clothes: {len(more.triangles)} triangles, {len(more.points)} points")
