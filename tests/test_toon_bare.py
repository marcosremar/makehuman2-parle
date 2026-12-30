"""The skin without clothes beside a finished file (`tools/toon_bare.py`), on the made-up character of `toon_small.py`: run with `python tests/test_toon_bare.py` (numpy only)."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_bare  # noqa: E402
import toon_glb  # noqa: E402
import toon_small  # noqa: E402
from toon_dressed import run_all  # noqa: E402


def test_the_skin_without_clothes_is_found_again():
    """The file has the points in another order than the mesh in Blender, some of them twice, and each a little rounded."""
    chance = np.random.default_rng(4)
    places = np.round(chance.uniform(-1, 1, (600, 3)), 2)
    # (Many lie at one height or on the middle, as on a body.)
    places[:200, 0] = 0.0
    places = np.unique(places, axis=0)
    order = np.concatenate([chance.permutation(len(places)), chance.integers(0, len(places), 90)])
    finished = places[order].astype(np.float32)
    assert (toon_bare.written_from(finished, places) == order).all()
    finished[7] += 0.001
    try:
        toon_bare.written_from(finished, places)
    except ValueError as told:
        assert str(told).startswith("1 points"), told
    else:
        assert False, "a file that is not of this body"


def test_the_skin_without_clothes_is_kept_beside_the_file():
    folder = Path(tempfile.mkdtemp(prefix="toon-bare-"))
    path = toon_small.write(folder / "somebody.glb")
    body = toon_glb.character(path)
    skin = np.concatenate([mesh.points for mesh in body.meshes if mesh.part == "skin"])
    places = np.unique(np.round(skin, 6), axis=0)
    tucked = np.where(places[:, 2:] < 1.4, places * (0.01, 0.01, 0), 0.0)
    # (The shoes they came in go with two bones, which another program may have in another order.)
    names, weights = list(body.joints)[::-1], np.zeros((5, len(body.joints)))
    weights[:, names.index("Hips")], weights[:, names.index("Head")] = 0.75, 0.25
    came_in = SimpleNamespace(points=places[:5], triangles=np.array([[0, 1, 2], [2, 3, 4]]), weights=weights, bones=names)
    scene = SimpleNamespace(body="body", points=lambda _: places, tucked=tucked, lifted={"Hips": np.array([0, 0, 0.05])}, skin_whole=True, came_in=came_in)
    kept = toon_bare.keep_bare(scene, path)
    assert kept == folder / "somebody.bare.npz" and sorted(item.name for item in folder.iterdir()) == ["somebody.bare.npz", "somebody.glb"]
    found = toon_bare.bare_beside(path)
    assert found.whole and found.points.shape == skin.shape, "as many as the file has"
    assert np.allclose(found.points, np.where(skin[:, 2:] < 1.4, skin * (0.99, 0.99, 1), skin), atol=1e-5), "point for point as the file has them"
    own = next(mesh for mesh in body.meshes if mesh.part == "skin")
    assert (found.triangles[:len(own.triangles)] == own.triangles).all() and len(found.uv) == len(found.weights) == len(skin) and np.allclose(found.weights.sum(axis=1), 1)
    # The screen of the editor reads the same file: these words, as numbers.
    with np.load(kept) as told:
        assert told["bones"].shape == told["weights"].shape == (len(skin), 4) and told["bones"].dtype.kind == "u" and told["triangles"].max() < len(told["points"]) == len(skin)
    assert list(found.joints) == list(body.joints) and np.allclose(found.joints["Head"], body.joints["Head"], atol=1e-6)
    assert np.allclose(found.joints["Hips"], body.joints["Hips"] - (0, 0, 0.05), atol=1e-6), "before the heels lifted them"
    assert np.allclose(found.shoes.points, places[:5], atol=1e-6) and (found.shoes.triangles == came_in.triangles).all()
    assert np.allclose(found.shoes.weights[:, found.bones.index("Hips")], 0.75) and np.allclose(found.shoes.weights[:, found.bones.index("Head")], 0.25)
    # Under the clothes the skin goes as the cloth does: beside the file it goes as it did before.
    before, changed = np.zeros((len(places), len(names))), places[:, 2] < 1.4
    before[:, names.index("Head")], before[:, names.index("Hips")] = 0.4, 0.6
    scene.hung = SimpleNamespace(bones=names, weights=before, changed=changed)
    toon_bare.keep_bare(scene, path)
    now, own = toon_bare.bare_beside(path), skin[:, 2] < 1.4
    assert np.allclose(now.weights[own][:, now.bones.index("Hips")], 0.6, atol=1e-6) and np.allclose(now.weights[own][:, now.bones.index("Head")], 0.4, atol=1e-6)
    assert np.allclose(now.weights[~own], found.weights[~own]) and np.allclose(now.points, found.points)
    # Of who kept the old clothes nothing was moved, and nothing can be cut.
    toon_bare.keep_bare(SimpleNamespace(body="body", points=scene.points), path)
    found = toon_bare.bare_beside(path)
    assert not found.whole and found.shoes is None and np.allclose(found.points, skin, atol=1e-5)
    # Another file under the same name is not what it was written for.
    doc, binary = toon_glb.read(path)
    mesh = next(mesh for mesh in body.meshes if mesh.part == "skin")
    entry = doc["accessors"][mesh.primitive["attributes"]["POSITION"]]
    start = doc["bufferViews"][entry["bufferView"]].get("byteOffset", 0) + entry.get("byteOffset", 0)
    binary = bytearray(binary)
    binary[start:start + 4] = np.float32(np.frombuffer(bytes(binary[start:start + 4]), np.float32)[0] + 0.001).tobytes()
    toon_glb.write(path, doc, binary)
    assert toon_bare.bare_beside(path) is None
    kept.unlink()
    assert toon_bare.bare_beside(path) is None


if __name__ == "__main__":
    run_all(globals(), "toon_bare")
