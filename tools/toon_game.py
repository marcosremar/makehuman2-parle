"""The file for the game: without the skin that nobody can see, or that a clip pushes out through the cloth (numpy and scipy).

      python tools/toon_game.py <finished.glb> <for the game.glb>

A finished person keeps all of their skin under what they wear, drawn in a little, for the editor dresses them in something else on it. In a clip that skin turns with the bones and
the cloth over it a little otherwise: with an arm raised a piece of the breast came out through the T-shirt beside the armpit (drawing it in deeper does not help:
in an armpit there is nowhere to go). What lies under cloth and farther than KEEP from any place where skin shows is therefore left out of the file for the game: its triangles, its
points and what the expressions do to them. Nearer than that, up a short sleeve, only what does come out in one of the clips of the file or with the
arms held in one of the ways of `HELD`, which no clip of the file need show (`comes_out`). The finished file stays as it is.
Then what the light of the game does not do is written into the file (`toon_lit.py`): shade, relief and colours that hold.

License information: data/licenses/makehuman_license.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_glb  # noqa: E402

# How far in from where it shows skin stays (metres, along the skin): what one sees through a neck hole, up a sleeve and up the leg of shorts.
KEEP = 0.055
# How far out over the skin cloth may lie and still cover it, and how far in through it skin may stand.
OVER, THROUGH = 0.16, 0.004
CLOTH = ("Outfit_", "Footwear")
# What lies inside a skirt stays farther in than that (metres): its mouth is wide, and of who sits with the knees apart one sees a hand's length of the thighs. And a point lies inside one that meets it on so
# large a share of the level ways round it.
MOUTH, ROUND = 0.15, 0.95
# So far in from the end of a sleeve (metres) skin goes that comes out through it.
BRIM = 0.004
# So near to skin that shows nothing is left out (metres), or one looks into a hole at the hem; and so near under the cloth (metres) in one of so many moments of each clip counts as out of it.
EDGE, UNDER, MOMENTS = 0.014, 0.0015, 7
# A patch of bare skin no larger than this (metres) that has garments on so large a share of all its sides is a fold, not a place where skin shows.
FOLD, ENCLOSED = 0.10, 0.70
# A finished file has the clips of its person, and the game plays others on it: how both arms are held besides, over the first moment of the first clip (degrees: the shoulder up, the arm out to the side, ahead,
# across the breast). The armpits came out of a T-shirt as the arms went up in a clip that was in no file. And how the arms
# and the neck (turned to the left, leant to the left) are together: a fleck of the shoulder stood in the front of a T-shirt as its owner wiped a table and looked along the arm.
HELD = ((22, 60, 0, 0), (22, 100, 0, 0), (0, 125, 0, 0), (0, 0, 72, 0), (0, 0, 72, 38), (12, 0, 85, 0))
WIPES, HEADS = (0, 60, 0, 45), ((-26, -20), (26, 20))


def meshes_of(doc):
    """{name of the node: its mesh}."""
    return {node.get("name", ""): doc["meshes"][node["mesh"]] for node in doc["nodes"] if "mesh" in node}


def covered(points, normals, corners, some=300, over=OVER, faced=False):
    """Which points lie under cloth: straight out from them the first triangle (`corners`, n x 3 x 3) one meets is seen from its inner side. What meets an outer side first, as the inside of
    an arm does that hangs beside a shirt, is bare. `faced`: and which meet any cloth at all, from either side."""
    a, one, two = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    out, meets, face = np.zeros(len(points), bool), np.zeros(len(points), bool), np.cross(one, two)
    middle, far = corners.mean(axis=1), np.linalg.norm(corners - corners.mean(axis=1, keepdims=True), axis=2).max(axis=1)
    order = np.lexsort(np.floor(points / 0.12).T)
    for start in range(0, len(points), some):
        mine = order[start:start + some]
        place, way = points[mine], normals[mine]
        centre = place.mean(axis=0)
        near = np.linalg.norm(middle - centre, axis=1) < far + over + np.linalg.norm(place - centre, axis=1).max()
        if not near.any():
            continue
        e1, e2, first, n = one[near][None], two[near][None], a[near][None], face[near]
        ray = way[:, None]
        h = np.cross(ray, e2)
        det = (e1 * h).sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = place[:, None] - first
            u = (s * h).sum(axis=2) / det
            q = np.cross(s, e1)
            v = (ray * q).sum(axis=2) / det
            t = (e2 * q).sum(axis=2) / det
            hit = (np.abs(det) > 1e-14) & (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0002) & (t > -THROUGH) & (t < over)
        t = np.where(hit, t, np.inf)
        best = t.argmin(axis=1)
        there = np.isfinite(t[np.arange(len(mine)), best])
        out[mine], meets[mine] = there & ((way * n[best]).sum(axis=1) > 0), there
    return (out, meets) if faced else out


def folds(where, under, edges, garments):
    """The points of small patches without cloth straight over them that yet lie inside a garment: from an armpit one looks out along the sleeve, from between the legs out of the leg of the shorts."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    bare, out = ~under, np.zeros(len(where), bool)
    if not len(garments):
        return out
    turn = np.arange(32) + 0.5
    high = 1 - turn / 16
    round_it = np.sqrt(1 - high ** 2)[:, None] * np.stack([np.cos(2.399963 * turn), np.sin(2.399963 * turn)], axis=1)
    ways = np.stack([round_it[:, 0], high, round_it[:, 1]], axis=1).astype(np.float32)
    inside = edges[bare[edges].all(axis=1)]
    piece = connected_components(coo_matrix((np.ones(len(inside)), (inside[:, 0], inside[:, 1])), (len(where), len(where))), directed=False)[1]
    for one in np.unique(piece[bare]):
        mine = np.flatnonzero(bare & (piece == one))
        if np.ptp(where[mine], axis=0).max() < FOLD:
            few = where[mine[:: max(1, len(mine) // 9)]].astype(np.float32)
            out[mine] = covered(np.repeat(few, len(ways), axis=0), np.tile(ways, (len(few), 1)), garments, over=0.6, faced=True)[1].mean() > ENCLOSED
    return out


def in_the_skirt(points, bottoms, ways=16, over=0.45):
    """The points that have a garment of the legs (`bottoms`, its corners) round about them at their own height. A skirt has a lining that looks at the skin: straight out from a thigh one meets that first, and by the side it
    shows the thighs passed for bare right up to the waist. All of their skin stayed in the file, and of who sat a spot of it came out through the cloth in the fold over the hip. `points` with the height second."""
    out, turn = np.zeros(len(points), bool), np.arange(ways) * 2 * np.pi / ways
    some = np.flatnonzero((points[:, 1] > bottoms[..., 1].min()) & (points[:, 1] < bottoms[..., 1].max()))
    if len(some):
        level = np.stack([np.cos(turn), 0 * turn, np.sin(turn)], axis=1).astype(np.float32)
        met = covered(np.repeat(points[some], ways, axis=0), np.tile(level, (len(some), 1)), bottoms, over=over, faced=True)[1]
        out[some] = met.reshape(-1, ways).mean(axis=1) >= ROUND
    return out


def in_sight(points, corners, cell=0.005, behind=0.003):
    """Which of the places `points` (Blender's axes) are seen past all the triangles `corners` (n x 3 x 3), their own among them, from anywhere round about: from level, from above, and from below up a sleeve."""
    many, sheet = np.ceil(1.5 * np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1) / cell).astype(int).clip(1), []
    for parts in np.unique(many):
        shares = np.array([(a, b, parts - a - b) for a in range(parts + 1) for b in range(parts + 1 - a)]) / parts
        sheet.append(np.einsum("sk,tkx->tsx", shares, corners[many == parts]).reshape(-1, 3))
    sheet, seen = np.concatenate(sheet), np.zeros(len(points), bool)
    for rise in np.radians((-88, -60, -30, 0, 30, 60)):
        for turn in np.arange(12) * np.pi / 6:
            way = np.array([np.cos(turn) * np.cos(rise), np.sin(turn) * np.cos(rise), np.sin(rise)])
            right = np.array([-np.sin(turn), np.cos(turn), 0])
            axes = np.stack([right, np.cross(way, right)], axis=1)
            here, there = (np.floor(some @ axes / cell).astype(np.int64) for some in (points, sheet))
            low = here.min(axis=0)
            wide = here.max(axis=0) + 1 - low
            some = ((there >= low) & (there < low + wide)).all(axis=1)
            first = np.full(wide.prod(), -np.inf)
            np.maximum.at(first, (there[some] - low) @ (wide[1], 1), sheet[some] @ way)
            seen |= points @ way > first[(here - low) @ (wide[1], 1)] - behind
    return seen


def way_in(points, normals, triangles, corners, garments=(), hidden=None, inside=None):
    """How far each point of the skin is, along the skin, from all that is bare: nothing for what is not under cloth (metres, as far as 40 cm). `garments`: the triangles of all but the shoes. `hidden`: points
    known to lie out of sight (`in_the_sleeves`), whatever way they look. `inside`: points known to lie in a skirt (`in_the_skirt`)."""
    place = np.unique(np.round(points, 5), axis=0, return_inverse=True)[1].ravel()
    many = place.max() + 1
    where, out = np.zeros((many, 3)), np.zeros((many, 3))
    where[place] = points
    np.add.at(out, place, normals)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    under = covered(where.astype(np.float32), out.astype(np.float32), corners.astype(np.float32))
    edges = place[np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])]
    edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
    long = np.linalg.norm(where[edges[:, 0]] - where[edges[:, 1]], axis=1)
    # (A point by itself that looks out through a gap between two garments is no place where skin shows.)
    beside = np.bincount(edges.ravel(), minlength=many)
    for _ in range(3):
        fellows = np.bincount(edges[:, 0], under[edges[:, 1]], many) + np.bincount(edges[:, 1], under[edges[:, 0]], many)
        under = under | (fellows > 0.70 * np.maximum(beside, 1))
    under |= folds(where, under, edges, np.asarray(garments, np.float32))
    if hidden is not None:
        under[np.setdiff1d(place[hidden], place[~hidden])] = True
    if inside is not None:
        under[place[inside]] = True
    far = np.where(under, np.inf, 0.0)
    for _ in range(400):
        before = far.copy()
        np.minimum.at(far, edges[:, 0], before[edges[:, 1]] + long)
        np.minimum.at(far, edges[:, 1], before[edges[:, 0]] + long)
        if np.array_equal(np.minimum(far, 0.4), np.minimum(before, 0.4)):
            break
    return far[place]


def with_the_arms(names, places, bones, held):
    """The matrices `bones` (joints x 4 x 4, in Blender's axes) of a pose with both arms `held` in one of the ways of `HELD` as well. `places`: where the joints lie at rest, by name."""
    from scipy.spatial.transform import Rotation

    out, (up, out_to, ahead, across) = np.array(bones, float), held
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        if side + "Arm" not in names or side + "Shoulder" not in names:
            continue
        shoulder = Rotation.from_euler("y", -sign * up, degrees=True)
        arm = Rotation.from_euler("z", -sign * across, degrees=True) * Rotation.from_euler("x", -ahead, degrees=True) * Rotation.from_euler("y", -sign * out_to, degrees=True)
        joint = lambda word, by: by[names.index(side + word)] @ np.append(places[side + word], 1.0)

        def about(turn, at):
            whole = np.eye(4)
            whole[:3, :3] = turn.as_matrix()
            whole[:3, 3] = at[:3] - whole[:3, :3] @ at[:3]
            return whole

        first = about(shoulder, joint("Shoulder", bones))
        middle = first @ joint("Arm", bones)
        # (The helper at the shoulder turns by half.)
        ways = {"Shoulder": first, "ShoulderHelper": about(Rotation.from_rotvec(arm.as_rotvec() / 2), middle) @ first}
        for number, name in enumerate(names):
            if name.startswith(side) and (name[len(side):] in ways or any(word in name for word in ("Arm", "Hand", "Elbow", "Wrist"))):
                out[number] = ways.get(name[len(side):], about(arm, middle) @ first) @ bones[number]
    return out


def with_the_head(names, places, bones, held):
    """The matrices `bones` of a pose (as in `with_the_arms`) with the neck held in one of the ways of `HEADS` as well, and the head on it."""
    from scipy.spatial.transform import Rotation

    out, (left, leant) = np.array(bones, float), held
    turn, at = np.eye(4), (out[names.index("Neck")] @ np.append(places["Neck"], 1.0))[:3]
    turn[:3, :3] = (Rotation.from_euler("z", left, degrees=True) * Rotation.from_euler("y", leant, degrees=True)).as_matrix()
    turn[:3, 3] = at - turn[:3, :3] @ at
    for number, name in enumerate(names):
        if name.startswith(("Neck", "Head")):
            out[number] = turn @ out[number]
    return out


def reader(figure, doc, binary):
    """Two functions: one that reads rows of a part of the file as places and normals (metres, Blender's axes), joints and weights, and one that puts such rows where the matrices of a pose take them."""
    # From the numbers of the file to metres in Blender's axes, where the poses are.
    bind = toon_glb.accessor(doc, binary, doc["skins"][0]["inverseBindMatrices"])[0].reshape(4, 4).T
    to_rest = figure.bones.lying[0] @ bind
    out_of = lambda values, one: toon_glb.to_blender(values @ to_rest[:3, :3].T + one * to_rest[:3, 3])

    def read(piece, rows=None):
        row = lambda word: toon_glb.accessor(doc, binary, piece["attributes"][word])[slice(None) if rows is None else rows]
        ways = out_of(row("NORMAL").astype(float), 0)
        return out_of(row("POSITION").astype(float), 1), ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9), row("JOINTS_0").astype(int), row("WEIGHTS_0").astype(float)

    def posed(what, bones):
        at, turn = np.zeros_like(what[0]), np.zeros_like(what[1])
        for corner in range(what[2].shape[1]):
            of, share = bones[what[2][:, corner]].astype(float), what[3][:, corner:corner + 1]
            at += share * (np.einsum("vab,vb->va", of[:, :3, :3], what[0]) + of[:, :3, 3])
            turn += share * np.einsum("vab,vb->va", of[:, :3, :3], what[1])
        return at, turn / np.maximum(np.linalg.norm(turn, axis=1, keepdims=True), 1e-9)

    return read, posed


def in_the_sleeves(figure, doc, binary, part, tops, cloths, near=0.16):
    """The points of the skin round the armpits, in a top (`tops`) with sleeves, that nobody sees as its owner stands (the first moment of the first clip). The way straight out of an armpit leads
    down between arm and shirt, or out of a short sleeve, and it passed for bare skin right up to the seam. Round an armhole without a sleeve there is none."""
    names, places = getattr(figure.bones, "names", []), getattr(figure.bones, "places", {})
    read, posed = reader(figure, doc, binary)
    skin = read(part)
    out, close = np.zeros(len(skin[0]), bool), np.zeros(len(skin[0]), bool)
    if not tops or not figure.clips:
        return out
    top = [np.concatenate(row) for row in zip(*(read(piece) for piece in tops))]
    for side in ("Left", "Right"):
        if side + "Arm" not in places or side + "ForeArm" not in places:
            continue
        joint, elbow = places[side + "Arm"], places[side + "ForeArm"]
        along = (elbow - joint) / np.linalg.norm(elbow - joint)
        mine = (top[3] * np.isin(top[2], [number for number, name in enumerate(names) if name.startswith(side) and any(word in name for word in ("Arm", "Elbow"))])).sum(axis=1) > 0.6
        way = top[0][mine] - joint
        way = way[way @ along > 0.03]
        # (A sleeve has cloth all round the arm: a strap or the edge of an armhole has it on one side.)
        across = np.cross(along, (0.0, 1.0, 0.0))
        part_of = lambda ways: np.floor(np.arctan2(ways @ np.cross(along, across), ways @ across) / (np.pi / 4)).astype(int) % 8
        if len(np.unique(part_of(way))) == 8:
            # (Not what lies past its end: the bare arm beside the breast is out of sight as well, until it goes up.)
            end = np.array([(way @ along)[part_of(way) == one].max() for one in range(8)])
            end = np.min([end, np.roll(end, 1), np.roll(end, -1)], axis=0)
            aside = skin[0] - joint
            close |= (np.linalg.norm(aside, axis=1) < near) & (aside @ along < end[part_of(aside)])
    if not close.any():
        return out
    bones, corners = figure.pose(figure.clips[0], 0.0), []
    for piece in [part, *cloths]:
        corners.append(posed(read(piece), bones)[0][toon_glb.accessor(doc, binary, piece["indices"]).reshape(-1, 3).astype(int)])
    out[close] = ~in_sight(posed([row[close] for row in skin], bones)[0], np.concatenate(corners))
    return out


def up_the_sleeves(figure, doc, binary, part, tops):
    """The points of the upper arms that lie in a sleeve of the `tops`, farther in than `BRIM`. Under the arm a short sleeve is but two fingers long: all the skin in it is so near to its end that it stayed whatever
    it did, and as the arm went up two bits of it came out through the cloth beside the trim."""
    names, places = getattr(figure.bones, "names", []), getattr(figure.bones, "places", {})
    read = reader(figure, doc, binary)[0]
    skin = read(part)
    out, parts = np.zeros(len(skin[0]), bool), 24
    if not tops:
        return out
    top = [np.concatenate(row) for row in zip(*(read(piece) for piece in tops))]
    for side in ("Left", "Right"):
        if side + "Arm" not in places or side + "ForeArm" not in places:
            continue
        joint, elbow = places[side + "Arm"], places[side + "ForeArm"]
        along = (elbow - joint) / np.linalg.norm(elbow - joint)
        own = np.array([name.startswith(side) and any(word in name for word in ("Arm", "Elbow")) for name in names])
        across = np.cross(along, (0.0, 1.0, 0.0))
        across /= np.linalg.norm(across)
        part_of = lambda ways: np.floor(np.arctan2(ways @ np.cross(along, across), ways @ across) / (2 * np.pi / parts)).astype(int) % parts
        sleeve, arm = (row[0][(row[3] * own[row[2]]).sum(axis=1) > 0.6] - joint for row in (top, skin))
        sleeve = sleeve[sleeve @ along > 0.03]
        end = np.full(parts, -np.inf)
        np.maximum.at(end, part_of(sleeve), sleeve @ along)
        # (A part without a thread of the cloth in it, as there are in a coarse one, goes by those beside it.)
        beside = np.array([end, np.roll(end, 1), np.roll(end, -1)])
        end = np.where(np.isfinite(beside).any(axis=0), np.where(np.isfinite(beside), beside, np.inf).min(axis=0), -np.inf)
        out[(skin[3] * own[skin[2]]).sum(axis=1) > 0.6] |= (arm @ along > 0.03) & (arm @ along < end[part_of(arm)] - BRIM)
    return out


def comes_out(figure, doc, binary, part, cloths, some, faces=()):
    """Which of the points `some` of the skin come out through the cloth in a clip of the file, with the arms `HELD` or as somebody wipes a table (`WIPES`, `HEADS`), and those beside them, and which of the triangles `faces` between such points do, at their
    corners or between: one face lies right across a fold with all its corners under the cloth. `figure`: the file as `core.toon.figure` reads it."""
    from scipy.spatial import cKDTree

    first, (read, posed) = figure.bones, reader(figure, doc, binary)
    skin = read(part, some)
    cloth = [np.concatenate(row) for row in zip(*(read(piece) for piece in cloths))]
    # The outer side of the cloth alone: its lining looks at the skin.
    outer = (cloth[1] * skin[1][cKDTree(skin[0]).query(cloth[0])[1]]).sum(axis=1) > 0
    cloth = [row[outer] for row in cloth]

    faces = np.asarray(faces, int).reshape(-1, 3)
    out, crossed = np.zeros(len(some), bool), np.zeros(len(faces), bool)
    number = np.zeros(int(some.max()) + 1, int)
    number[some] = np.arange(len(some))
    corners, within = number[faces], np.array([(1, 1, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1), (4, 1, 1), (1, 4, 1), (1, 1, 4)], float)
    within /= within.sum(axis=1, keepdims=True)
    poses = [figure.pose(clip, share * figure.clip(clip).length) for clip in figure.clips for share in np.linspace(0, 1, MOMENTS)]
    names = getattr(first, "names", [])
    poses += [with_the_arms(names, first.places, poses[0], held) for held in HELD if poses and "LeftArm" in names]
    poses += [with_the_head(names, first.places, with_the_arms(names, first.places, poses[0], WIPES), held) for held in HEADS if poses and {"Neck", "LeftArm"} <= set(names)]
    for bones in poses:
        (at, _), (over, ways) = posed(skin, bones), posed(cloth, bones)
        at = np.concatenate([at, np.einsum("sk,tkx->tsx", within, at[corners]).reshape(-1, 3)])
        far, near = cKDTree(over).query(at, distance_upper_bound=0.045)
        found, past = np.flatnonzero(np.isfinite(far)), np.zeros(len(at), bool)
        past[found] = ((at[found] - over[near[found]]) * ways[near[found]]).sum(axis=1) > -UNDER
        out |= past[:len(some)]
        crossed |= past[len(some):].reshape(-1, len(within)).any(axis=1)
    if out.any():
        # What lies beside it comes out in some clip that is not in the file.
        out |= cKDTree(skin[0][out]).query(skin[0], distance_upper_bound=0.012)[0] < 0.012
    return out, crossed | out[corners].any(axis=1)


def raw(doc, binary, index):
    """The values of an accessor as they stand in the file."""
    entry = doc["accessors"][index]
    if "sparse" in entry or "bufferView" not in entry:
        return toon_glb.accessor(doc, binary, index).astype(np.float32)
    return toon_glb.view(doc, binary, entry["bufferView"], entry.get("byteOffset", 0), np.dtype(toon_glb.TYPES[entry["componentType"]]), toon_glb.WIDTH[entry["type"]], entry["count"])


def put(doc, binary, index, values):
    """Other values, and as many as there are, for an accessor of the file."""
    entry = doc["accessors"][index]
    binary.extend(b"\0" * (-len(binary) % 4))
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": values.nbytes})
    binary.extend(values.tobytes())
    entry.pop("sparse", None)
    entry.update(bufferView=len(doc["bufferViews"]) - 1, byteOffset=0, count=len(values))
    if "min" in entry:
        entry.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())


def for_the_game(doc, binary, figure=None, keep=KEEP):
    """Takes the skin nobody sees out of the file: (its bytes, how many triangles it had, how many went). `figure`: the same file as `core.toon.figure` reads it, for its clips."""
    binary, named = bytearray(binary), meshes_of(doc)
    corners_of = lambda part: toon_glb.accessor(doc, binary, part["attributes"]["POSITION"])[toon_glb.accessor(doc, binary, part["indices"]).reshape(-1, 3).astype(int)]
    cloths = [part for name, mesh in named.items() if name.startswith(CLOTH) for part in mesh["primitives"]]
    corners, garments = map(corners_of, cloths), [corners_of(part) for name, mesh in named.items() if name.startswith(CLOTH[0]) for part in mesh["primitives"]]
    corners, garments = list(corners), np.concatenate(garments) if garments else ()
    tops = [part for name, mesh in named.items() if name.startswith("Outfit_Top") for part in mesh["primitives"]]
    bottoms = [corners_of(part) for name, mesh in named.items() if name.startswith("Outfit_Bottom") for part in mesh["primitives"]]
    bottoms = np.concatenate(bottoms).astype(np.float32) if bottoms else ()
    had = went = 0
    if not corners:
        return binary, had, went
    corners = np.concatenate(corners)
    for part in named["Body"]["primitives"]:
        points, normals = (toon_glb.accessor(doc, binary, part["attributes"][word]).astype(float) for word in ("POSITION", "NORMAL"))
        triangles = toon_glb.accessor(doc, binary, part["indices"]).reshape(-1, 3).astype(int)
        hidden = in_the_sleeves(figure, doc, binary, part, tops, cloths) if figure is not None and tops else None
        far = way_in(points, normals, triangles, corners, garments, hidden)
        inside = far == 0
        if len(bottoms) and inside.any():
            inside[inside] = in_the_skirt(points[inside].astype(np.float32), bottoms)
            if inside.any():
                far = way_in(points, normals, triangles, corners, garments, hidden, inside)
        gone = (far > np.where(inside, max(keep, MOUTH), keep))[triangles].all(axis=1)
        # (Not in a skirt: of who sits the skin nearest to its hem lies out before that, and there it is right.)
        loose = (far > EDGE) & ~inside
        if figure is not None:
            loose |= up_the_sleeves(figure, doc, binary, part, tops)
        some = np.flatnonzero(loose & (far <= keep + 0.03))
        if figure is not None and figure.clips and len(some):
            between = np.flatnonzero(np.isin(triangles, some).all(axis=1))
            out = np.zeros(len(points), bool)
            out[some], crossed = comes_out(figure, doc, binary, part, cloths, some, triangles[between])
            gone[between[crossed]] = True
            gone |= out[triangles].any(axis=1) & loose[triangles].all(axis=1)
        had, went = had + len(triangles), went + int(gone.sum())
        if not gone.any() or gone.all():
            continue
        left = triangles[~gone]
        used = np.unique(left)
        number = np.zeros(len(points), int)
        number[used] = np.arange(len(used))
        done = set()
        for index in [*part["attributes"].values(), *(index for target in part.get("targets", ()) for index in target.values())]:
            if index in done:
                continue
            done.add(index)
            entry = doc["accessors"][index]
            if "bufferView" not in entry and "sparse" not in entry:
                entry["count"] = len(used)  # all zeros
            else:
                put(doc, binary, index, raw(doc, binary, index)[used])
        kind = np.dtype(toon_glb.TYPES[doc["accessors"][part["indices"]]["componentType"]])
        put(doc, binary, part["indices"], number[left].reshape(-1, 1).astype(kind))
    return toon_glb.slimmer(doc, binary), had, went


def main(words):
    if len(words) != 2:
        raise SystemExit("wanted: <finished.glb> <for the game.glb>")
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import toon_lit
    from core.toon.figure import Figure

    doc, binary = toon_glb.read(words[0])
    binary, had, went = for_the_game(doc, binary, Figure.read(words[0], images=False))
    binary, lit = toon_lit.for_its_light(doc, binary)
    # (Pictures painted anew leave the old ones behind.)
    binary = toon_glb.slimmer(doc, binary)
    toon_glb.write(words[1], doc, binary)
    size = [Path(path).stat().st_size / 1e6 for path in words]
    print(f"{Path(words[1]).name}: {went} of {had} triangles of the skin lie where nobody sees them; {size[0]:.1f} -> {size[1]:.1f} MB")
    print("\n".join(f"  {name}: {what}" for name, what in lit.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
