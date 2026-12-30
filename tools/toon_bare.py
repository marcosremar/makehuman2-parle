"""
    License information: data/licenses/makehuman_license.txt

    The skin of a finished person as it is without clothes. In the file for the game it has gone in under what they wear, and out of such a skin nothing else can be cut; so the
    pilot keeps it beside the file (`<name>.bare.npz`), and who wants to dress that person in something else, as the editor does, reads it there. Numpy alone.

        keep_bare(scene, "somebody.glb")          at the end of the pilot, once the file is written
        bare = bare_beside("somebody.glb")        the skin, the joints, the shoes they came in; None if there is nothing for this file
"""
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_glb  # noqa: E402

# How far a point of a finished file may lie from the one of the mesh it was written from (metres).
WRITTEN = 5e-5


def written_from(finished, places):
    """Which of the `places` of the mesh a finished file was written from (m x 3) each point of the skin in that file is (`finished`, n x 3): the order is another, and along the seams of the
    map the file has a point twice."""
    finished, places = np.asarray(finished, float), np.asarray(places, float)
    order = np.argsort(places[:, 0])
    first, last = (np.searchsorted(places[order, 0], finished[:, 0] + way) for way in (-WRITTEN, WRITTEN))
    found, best = np.zeros(len(finished), int), np.full(len(finished), np.inf)
    for number in range((last - first).max(initial=0)):
        some = np.flatnonzero(first + number < last)
        other = order[first[some] + number]
        far = np.linalg.norm(finished[some] - places[other], axis=1)
        nearer = far < best[some]
        found[some[nearer]], best[some[nearer]] = other[nearer], far[nearer]
    if best.max(initial=0) > WRITTEN:
        raise ValueError(f"{int((best > WRITTEN).sum())} points of the file lie where the mesh it was written from has none")
    return found


def skin_in(doc, binary):
    """The skin of a finished file, one mesh and primitive after the other: `points` (n x 3, metres), `triangles`, `uv`, `bones` and `weights` (n x 4) as the file has them, the `joints`
    by name, and `sum`, a number that is another one as soon as a point is."""
    body = toon_glb.character((doc, binary))
    skin = [mesh for mesh in body.meshes if mesh.part == "skin"]
    told = lambda word: [toon_glb.accessor(doc, binary, mesh.primitive["attributes"][word]) for mesh in skin]
    starts, sum_ = np.cumsum([0, *(len(mesh.points) for mesh in skin)]), 0
    for points in told("POSITION"):
        sum_ = zlib.crc32(np.ascontiguousarray(points, np.float32).tobytes(), sum_)
    return SimpleNamespace(points=np.concatenate([mesh.points for mesh in skin]), triangles=np.concatenate([mesh.triangles + start for mesh, start in zip(skin, starts)]).astype(np.int32),
                           uv=np.concatenate([np.zeros((len(mesh.points), 2)) if mesh.uv is None else mesh.uv for mesh in skin]).astype(np.float32),
                           bones=np.concatenate(told("JOINTS_0")).astype(np.uint8), weights=np.concatenate(told("WEIGHTS_0")).astype(np.float32), joints=body.joints, sum=sum_)


def keep_bare(scene, path):
    """Writes `<name>.bare.npz` beside the finished file `path`: in the file the skin has gone in under what the person wears, and from that no other garment can be
    cut. It holds
      `points`  n x 3, where each point of the skin is without clothes and with flat feet: number and order of the file's own points, metres, Blender's axes, at rest
      `triangles`, `uv`, `bones` (n x 4 numbers of joints), `weights` (n x 4)   those of the file, for who puts this skin in the place of its own (`core/toon/figure.py`)
      `names`   the bones in the order of the file, and `joints` (k x 3) where they begin before high heels lifted them
      `whole`   whether the skin goes on under the clothes all round; if not, nothing can be cut from it
      `shoes`   m x 3, the shoes the person came in, which are in no file any more: new ones are cut and hung by them. With `shoes_triangles`, `shoes_bones` (m x 4
                numbers in `names`) and `shoes_weights`; none of the four for who came barefoot
      `sum`     which file it belongs to (see `skin_in`), and `version`, 2.
    The shape keys are those of the file. To be called once the file is written; steps after the clothes may have moved the skin, with clothes or without."""
    skin, hung = skin_in(*toon_glb.read(path)), getattr(scene, "hung", None)
    places, names, lifted, came_in, more = scene.points(scene.body), list(skin.joints), getattr(scene, "lifted", {}), getattr(scene, "came_in", None), {}
    if came_in is not None:
        four, number = np.argsort(came_in.weights, axis=1)[:, ::-1][:, :4], np.array([names.index(name) for name in came_in.bones], np.int16)
        more = dict(shoes=came_in.points.astype(np.float32), shoes_triangles=came_in.triangles.astype(np.int32), shoes_bones=number[four],
                    shoes_weights=np.take_along_axis(came_in.weights, four, axis=1).astype(np.float32))
    found = written_from(skin.points, places)
    bones, weights = skin.bones, skin.weights
    if hung is not None:
        # Under the clothes the skin goes as the cloth does: here as it did before.
        old, number = hung.weights[found], np.array([names.index(name) for name in hung.bones], np.uint8)
        four = np.argsort(old, axis=1)[:, ::-1][:, :4]
        shares = np.take_along_axis(old, four, axis=1)
        shares, other = shares / np.maximum(shares.sum(axis=1, keepdims=True), 1e-9), hung.changed[found][:, None]
        bones, weights = np.where(other, number[four], bones), np.where(other, shares, weights).astype(np.float32)
    kept = Path(path).with_suffix(".bare.npz")
    np.savez_compressed(kept, version=2, sum=np.uint32(skin.sum), whole=bool(getattr(scene, "skin_whole", False)), names=np.array(names),
                        joints=np.array([place - lifted.get(name, 0.0) for name, place in skin.joints.items()], np.float32), triangles=skin.triangles, uv=skin.uv, bones=bones, weights=weights,
                        points=(skin.points - getattr(scene, "tucked", np.zeros(places.shape))[found]).astype(np.float32), **more)
    return kept


def by_bone(numbers, shares, count):
    """The weights of points (n x `count`, one column a bone) from the four bones each goes with."""
    out = np.zeros((len(numbers), count))
    # (A bone that is told twice, as an empty place mostly is number 0, counts with all it says.)
    np.add.at(out, (np.arange(len(numbers))[:, None], np.asarray(numbers, int)), np.asarray(shares, float))
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-9)


def bare_beside(path, pair=None):
    """What `keep_bare` wrote beside a finished file, the joints by name; None if there is nothing or it belongs to another state of the file. `pair`: the file, already read."""
    kept = Path(path).with_suffix(".bare.npz")
    if not kept.exists():
        return None
    with np.load(kept) as found:
        if int(found["version"]) != 2 or int(found["sum"]) != skin_in(*(pair or toon_glb.read(path))).sum:
            return None
        names, shoes = found["names"].tolist(), None
        if "shoes" in found:
            shoes = SimpleNamespace(points=found["shoes"].astype(float), triangles=found["shoes_triangles"].astype(int), weights=by_bone(found["shoes_bones"], found["shoes_weights"], len(names)))
        return SimpleNamespace(points=found["points"].astype(float), triangles=found["triangles"].astype(int), uv=found["uv"], weights=by_bone(found["bones"], found["weights"], len(names)),
                               bones=names, joints=dict(zip(names, found["joints"].astype(float))), whole=bool(found["whole"]), shoes=shoes)
