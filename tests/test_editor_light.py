"""Light versions of a finished person (`core/toon/light.py`): fewer triangles and fewer strokes, and all else as it was: bones, clips, expressions, the look, eyes that shut."""
from pathlib import Path

import editor_small
import numpy as np
from scipy.spatial import cKDTree

from core.toon import light, places
from core.toon.figure import Figure

places.tools()
import toon_glb  # noqa: E402

OUT = Path(editor_small.FOLDER)
MADE = {}


def made():
    """The small person and their light versions, made once: (their path, what came out)."""
    if not MADE:
        path = OUT / "leve.glb"
        path.write_bytes(editor_small.GLB.read_bytes())
        MADE["path"], MADE["told"] = path, light.beside(path, (0.5, 0.2))
    return MADE["path"], MADE["told"]


def strokes(path):
    """Every stroke of a file: (the name of its node, its material, {attribute: numbers}, its triangles, the names of its expressions)."""
    doc, binary = toon_glb.read(str(path))
    for node in doc["nodes"]:
        if "mesh" in node:
            mesh = doc["meshes"][node["mesh"]]
            for part in mesh["primitives"]:
                numbers = {name: np.array(toon_glb.accessor(doc, binary, accessor)) for name, accessor in part["attributes"].items()}
                yield node["name"], doc["materials"][part["material"]], numbers, np.array(toon_glb.accessor(doc, binary, part["indices"])).reshape(-1, 3).astype(int), (mesh.get("extras") or {}).get("targetNames", [])


def grid(wide, high, bend=None):
    """A sheet of `wide` x `high` squares in the plane y = 0, a metre each way: (points, map, triangles)."""
    x, z = np.meshgrid(np.linspace(0, 1, wide + 1), np.linspace(0, 1, high + 1))
    points, map_ = np.stack([x.ravel(), 0 * x.ravel(), z.ravel()], axis=1), np.stack([x.ravel(), z.ravel()], axis=1)
    if bend is not None:
        map_ = bend(map_)
    a = (np.arange(high)[:, None] * (wide + 1) + np.arange(wide)).ravel()
    return points, map_, np.concatenate([np.stack([a, a + 1, a + wide + 2], axis=1), np.stack([a, a + wide + 2, a + wide + 1], axis=1)])


def thinner(points, map_, triangles, seen=0.0):
    count = len(triangles)
    return light.Thinner([points], map_, triangles, np.zeros(len(points), int), np.ones(count), np.full(count, seen))


def area(points, triangles):
    corners = points[triangles]
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) / 2


def test_what_is_flat_needs_no_points():
    points, map_, triangles = grid(24, 24)
    left = thinner(points, map_, triangles).to(40)
    assert len(left) <= 60, len(left)
    # It covers the same sheet, once, and nothing has turned over.
    sizes = area(points, left)
    assert (sizes[:, 1] < 0).all() or (sizes[:, 1] > 0).all()
    assert abs(np.abs(sizes[:, 1]).sum() - 1) < 1e-9


def test_a_picture_does_not_slide():
    # The map goes over the sheet in a wave: whoever takes out points sees it slide, though the sheet is flat.
    wave = lambda map_: np.stack([map_[:, 0] + 0.04 * np.sin(9 * map_[:, 1]), map_[:, 1]], axis=1)
    points, map_, triangles = grid(24, 24, wave)
    slid = {}
    for seen in (0.0, 1.0):
        left = thinner(points, map_, triangles, seen).to(300)
        middle, share = points[left].mean(axis=1), map_[left].mean(axis=1)
        slid[seen] = np.abs(share - wave(middle[:, [0, 2]])).max()
    assert slid[1.0] < 0.5 * slid[0.0], slid


def test_a_seam_stays_shut():
    # Two sheets side by side that meet at x = 1, with another place on the map: the points of the seam are there twice.
    points, map_, triangles = grid(12, 12)
    both, maps = np.concatenate([points, points + (1, 0, 0)]), np.concatenate([0.4 * map_, 0.4 * map_ + (0.5, 0.5)])
    net = np.concatenate([triangles, triangles + len(points)])
    left = thinner(both, maps, net).to(80)
    assert len(left) <= 110, len(left)
    place = np.unique(np.round(both, 6), axis=0, return_inverse=True)[1].ravel()
    edges = np.sort(np.concatenate([place[left][:, pair] for pair in ([0, 1], [1, 2], [2, 0])]), axis=1)
    kinds, often = np.unique(edges, axis=0, return_counts=True)
    where = np.array([both[place == number][0] for number in range(place.max() + 1)])
    ends = where[kinds[often == 1]]
    # What has only one side is the rim of the whole, nothing at the seam.
    rim = lambda at: (np.abs(at[:, 0]) < 1e-9) | (np.abs(at[:, 0] - 2) < 1e-9) | (np.abs(at[:, 2]) < 1e-9) | (np.abs(at[:, 2] - 1) < 1e-9)
    assert often.max() == 2 and (rim(ends[:, 0]) & rim(ends[:, 1])).all()
    # And no triangle takes one corner from the one sheet and one from the other.
    assert ((left < len(points)).sum(axis=1) % 3 == 0).all()


def test_how_far_from_a_triangle():
    a, b, c = (np.array([corner], float) for corner in ((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    for point, wanted in (((0.2, 0.2, 0.5), 0.5), ((-1, 0.5, 0), 1.0), ((2, 0, 0), 1.0), ((1, 1, 0), np.sqrt(0.5)), ((0.2, 0.2, 0), 0.0)):
        assert abs(light.to_triangle(np.array([point], float), a, b, c)[0] - wanted) < 1e-9, point


def test_half_and_a_fifth():
    path, told = made()
    assert list(told) == ["leve-balanced.glb", "leve-low.glb"]
    for (name, one), share in zip(told.items(), (0.5, 0.2)):
        assert (OUT / name).is_file() and not one["wrong"], one
        assert one["triangles"] <= 1.02 * share * one["of"], one
        assert one["triangles"] == sum(toon_glb.triangles_of(toon_glb.read(str(OUT / name))[0]).values())
        before, after = toon_glb.read(str(path))[0], toon_glb.read(str(OUT / name))[0]
        assert toon_glb.skeleton(before) == toon_glb.skeleton(after) and len(after["skins"]) == 1
        # It moves as it did, in every clip.
        first, second = Figure.read(path), Figure.read(OUT / name)
        assert first.clips == second.clips
        for clip in first.clips:
            assert np.abs(first.pose(clip, 0.2) - second.pose(clip, 0.2)).max() < 1e-6, clip
    assert told["leve-balanced.glb"]["mean_mm"] < told["leve-low.glb"]["mean_mm"]


def test_no_point_was_moved():
    path, told = made()
    whole = Figure.read(path).whole
    tree, shares_of = cKDTree(whole.points), lambda whole, number: {(int(bone), round(float(share), 3)) for bone, share in zip(whole.bones[number], whole.weights[number]) if share > 0}
    for name in told:
        back = Figure.read(OUT / name).whole
        for number, twins in enumerate(tree.query_ball_point(back.points[::7], 2e-6)):
            # A point stood there, and its bones and shares are those of that one.
            assert any(shares_of(back, 7 * number) == shares_of(whole, twin) for twin in twins), (name, number, twins)


def test_eyes_still_shut():
    _, told = made()
    for name, one in told.items():
        if "blink_pct" in one:
            assert one["blink_pct"][1] <= one["blink_pct"][0] + 2, (name, one)
            assert abs(one["mouth_mm"][1] - one["mouth_mm"][0]) < 4, (name, one)


def test_in_few_strokes():
    path, told = made()
    before = len(list(strokes(path)))
    for name, one in told.items():
        found = list(strokes(OUT / name))
        assert len(found) == one["calls"] < before, (name, len(found), before)
        moves = {node: keys for node, _, _, _, keys in found}
        assert moves.get("Crowd_Morph") and not moves.get("Crowd_Opaque"), "what stands still carries no expressions"
        common = [(material, numbers) for node, material, numbers, _, _ in found if node.startswith("Crowd_")]
        assert len({material["name"] for material, _ in common}) == 1
        marked = np.concatenate([numbers["_HAIR"].ravel() for _, numbers in common if "_HAIR" in numbers] or [np.zeros(0)])
        assert set(np.unique(marked)) == {0.0, 1.0}, "the hair is marked, and nothing else"
    assert told["leve-low.glb"]["calls"] <= told["leve-balanced.glb"]["calls"]


def test_the_colours_are_those_there_were():
    path, told = made()

    def colours(figure):
        """The points of a figure and the light each throws back: what its map says there, times the tint."""
        points, found = [], []
        for piece in figure.pieces:
            seen = np.ones((len(piece.points), 3))
            if piece.image is not None:
                high, wide = piece.image.shape[:2]
                seen = piece.image[np.clip((piece.uv[:, 1] * high).astype(int), 0, high - 1), np.clip((piece.uv[:, 0] * wide).astype(int), 0, wide - 1), :3] / 255
            points.append(piece.points)
            found.append(np.where(seen <= 0.04045, seen / 12.92, ((seen + 0.055) / 1.055) ** 2.4) * np.asarray(piece.tint[:3]))
        return np.concatenate(points), np.concatenate(found)

    points, first = colours(Figure.read(path))
    tree = cKDTree(points)
    for name in told:
        there, now = colours(Figure.read(OUT / name))
        far = np.array([np.abs(first[twins] - one).max(axis=1).min() for twins, one in zip(tree.query_ball_point(there, 2e-6), now)])
        assert far.mean() < 0.03 and np.percentile(far, 95) < 0.12, (name, far.mean(), np.percentile(far, 95))


if __name__ == "__main__":
    editor_small.run(globals())
