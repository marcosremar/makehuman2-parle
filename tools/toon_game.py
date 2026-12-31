"""The file for the game: without the skin that nobody can see, or that a clip pushes out through the cloth (numpy and scipy).

      python tools/toon_game.py <finished.glb> <for the game.glb>

A finished person keeps all of their skin under what they wear, drawn in a little, for the editor dresses them in something else on it. In a clip that skin turns with the bones and
the cloth over it a little otherwise: with an arm raised a piece of the breast came out through the T-shirt beside the armpit (drawing it in deeper does not help:
in an armpit there is nowhere to go). What lies under cloth and farther than KEEP from any place where skin shows is therefore left out of the file for the game: its triangles, its
points and what the expressions do to them. Nearer than that, up a short sleeve, only what does come out in one of the clips of the file (`comes_out`). The finished file stays as it is.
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
# So near to skin that shows nothing is left out (metres), or one looks into a hole at the hem; and so near under the cloth (metres) in one of so many moments of each clip counts as out of it.
EDGE, UNDER, MOMENTS = 0.014, 0.0015, 7
# A patch of bare skin no larger than this (metres) that has garments on so large a share of all its sides is a fold, not a place where skin shows.
FOLD, ENCLOSED = 0.10, 0.70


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


def way_in(points, normals, triangles, corners, garments=()):
    """How far each point of the skin is, along the skin, from all that is bare: nothing for what is not under cloth (metres, as far as 40 cm). `garments`: the triangles of all but the shoes."""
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
    far = np.where(under, np.inf, 0.0)
    for _ in range(400):
        before = far.copy()
        np.minimum.at(far, edges[:, 0], before[edges[:, 1]] + long)
        np.minimum.at(far, edges[:, 1], before[edges[:, 0]] + long)
        if np.array_equal(np.minimum(far, 0.4), np.minimum(before, 0.4)):
            break
    return far[place]


def comes_out(figure, doc, binary, part, cloths, some):
    """Which of the points `some` of the skin come out through the cloth in a clip of the file, and those beside them. `figure`: the file as `core.toon.figure` reads it."""
    from scipy.spatial import cKDTree

    # From the numbers of the file to metres in Blender's axes, where the poses are.
    first = figure.bones
    bind = toon_glb.accessor(doc, binary, doc["skins"][0]["inverseBindMatrices"])[0].reshape(4, 4).T
    to_rest = first.lying[0] @ bind
    out_of = lambda values, one: toon_glb.to_blender(values @ to_rest[:3, :3].T + one * to_rest[:3, 3])

    def read(piece, rows=None):
        row = lambda word: toon_glb.accessor(doc, binary, piece["attributes"][word])[slice(None) if rows is None else rows]
        ways = out_of(row("NORMAL").astype(float), 0)
        return out_of(row("POSITION").astype(float), 1), ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9), row("JOINTS_0").astype(int), row("WEIGHTS_0").astype(float)

    skin = read(part, some)
    cloth = [np.concatenate(row) for row in zip(*(read(piece) for piece in cloths))]
    # The outer side of the cloth alone: its lining looks at the skin.
    outer = (cloth[1] * skin[1][cKDTree(skin[0]).query(cloth[0])[1]]).sum(axis=1) > 0
    cloth = [row[outer] for row in cloth]

    def posed(what, bones):
        at, turn = np.zeros_like(what[0]), np.zeros_like(what[1])
        for corner in range(what[2].shape[1]):
            of, share = bones[what[2][:, corner]].astype(float), what[3][:, corner:corner + 1]
            at += share * (np.einsum("vab,vb->va", of[:, :3, :3], what[0]) + of[:, :3, 3])
            turn += share * np.einsum("vab,vb->va", of[:, :3, :3], what[1])
        return at, turn / np.maximum(np.linalg.norm(turn, axis=1, keepdims=True), 1e-9)

    out = np.zeros(len(some), bool)
    for clip in figure.clips:
        for share in np.linspace(0, 1, MOMENTS):
            bones = figure.pose(clip, share * figure.clip(clip).length)
            (at, _), (over, ways) = posed(skin, bones), posed(cloth, bones)
            far, near = cKDTree(over).query(at, distance_upper_bound=0.045)
            found = np.flatnonzero(np.isfinite(far))
            out[found] |= ((at[found] - over[near[found]]) * ways[near[found]]).sum(axis=1) > -UNDER
    if out.any():
        # What lies beside it comes out in some clip that is not in the file.
        out |= cKDTree(skin[0][out]).query(skin[0], distance_upper_bound=0.012)[0] < 0.012
    return out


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
    had = went = 0
    if not corners:
        return binary, had, went
    corners = np.concatenate(corners)
    for part in named["Body"]["primitives"]:
        points, normals = (toon_glb.accessor(doc, binary, part["attributes"][word]).astype(float) for word in ("POSITION", "NORMAL"))
        triangles = toon_glb.accessor(doc, binary, part["indices"]).reshape(-1, 3).astype(int)
        far = way_in(points, normals, triangles, corners, garments)
        gone = (far > keep)[triangles].all(axis=1)
        some = np.flatnonzero((far > EDGE) & (far <= keep + 0.03))
        if figure is not None and figure.clips and len(some):
            out = np.zeros(len(points), bool)
            out[some] = comes_out(figure, doc, binary, part, cloths, some)
            gone |= out[triangles].any(axis=1) & (far > EDGE)[triangles].all(axis=1)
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
