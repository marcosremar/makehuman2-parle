"""What of a face by measures (`tools/toon_face.py`, `tools/toon_body.py`) needs Blender: run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_face_scene.py`.

A coarse skull made finer is rounder than it was: the points it had stay, the new ones lie on the round of the skin, and its map, what the points follow and its shape keys go along;
nothing of an ear, of the mouth or of the face is cut. And what the points of a mesh follow, read once for many questions, is what the step of the fork reads."""
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import parle_polish  # noqa: E402
import parle_style  # noqa: E402
import toon_body  # noqa: E402
import toon_face  # noqa: E402

# A ball for a head (metres): its middle and its radius; the eyes stand this far apart, in its front.
MIDDLE, RADIUS, APART = np.array([0.0, 0.0, 1.5]), 0.10, 0.08


def a_head():
    """A coarse ball with a map, a shape key that lifts its upper half and one that opens the mouth, and two bones: as much of a scene as the step asks for."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=RADIUS, calc_uvs=True)
    body = bpy.context.object
    body.name = "Body"
    body.location = MIDDLE
    # The map of the made-up head lies where no ear is.
    layer = body.data.uv_layers.active.data
    uv = np.empty(2 * len(layer))
    layer.foreach_get("uv", uv)
    layer.foreach_set("uv", 0.4 * uv)
    bpy.context.view_layer.update()
    points = parle_polish.rest_points(body)
    top = np.clip((points[:, 2] - MIDDLE[2]) / RADIUS, 0, 1)
    for name, share in (("Head", top), ("Neck", 1 - top)):
        group = body.vertex_groups.new(name=name)
        for index, weight in enumerate(share):
            if weight > 0:
                group.add([index], float(weight), "REPLACE")
    body.shape_key_add(name="Basis")
    for name, step in (("lift", np.outer(top, (0, 0, 0.01))), ("open", np.outer(points[:, 2] < MIDDLE[2] - 0.05, (0, 0, -0.02)))):
        body.shape_key_add(name=name, from_mix=False).data.foreach_set("co", (parle_polish.to_local(body, points + step)).astype(np.float32).ravel())

    def triangles(obj):
        obj.data.calc_loop_triangles()
        corners = np.empty(3 * len(obj.data.loop_triangles), np.int64)
        obj.data.loop_triangles.foreach_get("vertices", corners)
        return corners.reshape(-1, 3), None
    inside = np.abs(points - MIDDLE - (0, 0.09, 0.03)).max(axis=1) < 0.03
    said, half = [], np.array([APART / 2, 0, 0])
    eyes = MIDDLE + (0, -0.08, 0)
    at = SimpleNamespace(left=eyes + half, right=eyes - half, middle=eyes, unit=APART, radius=0.02)

    def edges(obj):
        pairs = np.empty(2 * len(obj.data.edges), np.int64)
        obj.data.edges.foreach_get("vertices", pairs)
        return pairs.reshape(-1, 2)

    def move(obj, step):
        for key in obj.data.shape_keys.key_blocks:
            place = np.empty(3 * len(step), np.float32)
            key.data.foreach_get("co", place)
            key.data.foreach_set("co", (place.reshape(-1, 3) + step).astype(np.float32).ravel())
        place = np.empty(3 * len(step), np.float32)
        obj.data.vertices.foreach_get("co", place)
        obj.data.vertices.foreach_set("co", (place.reshape(-1, 3) + step).astype(np.float32).ravel())
        obj.data.update()
    scene = SimpleNamespace(body=body, marks=lambda: at, move=move, smoothed=lambda obj, points, weight, rounds: parle_style.smoothed(points, edges(obj), weight, rounds), points=lambda obj, key=None: parle_polish.to_world(obj, parle_polish.read(obj.data.shape_keys.key_blocks[key])) if key else parle_polish.rest_points(obj),
                            places=lambda obj: np.arange(len(obj.data.vertices)), triangles=triangles, lining=lambda: inside, say=lambda *words: said.append(" ".join(map(str, words))))
    return scene, points, inside, said


# A ball has no corner of a mouth and no jaw: what of a jaw is made finer `test_toon_face.py` asks.
NO_JAW = dict(head_of=lambda scene: (SimpleNamespace(named={}),), jaw_share=lambda named, points: np.zeros(len(points)))


def test_a_skull_is_made_finer():
    scene, before, inside, said = a_head()
    body, edges = scene.body, np.empty(2 * len(scene.body.data.edges), np.int64)
    body.data.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    was = toon_face.skull_share(scene)
    with toon_body.lent(toon_face, ROUND_SOFT=0, **NO_JAW):
        toon_face.rounder(scene)
    now, count = scene.points(body), len(before)
    assert len(now) > count + 40 and np.abs(now[:count] - before).max() < 1e-6, f"{count} points became {len(now)}, those there were moved {1000 * np.abs(now[:count] - before).max():.3f} mm"
    off = lambda points: RADIUS - np.linalg.norm(points - MIDDLE, axis=1)
    # Which edge each new point halves, and what it takes from its ends.
    middles, share = before[edges].mean(axis=1), toon_face.skull_share(scene)[count:]
    born = np.array([np.linalg.norm(middles - point, axis=1).argmin() for point in now[count:]])
    assert len(set(born.tolist())) == len(born)
    well = was[edges[born]].min(axis=1) > 0.99
    assert well.sum() > 20 and off(middles).max() > 0.001
    assert np.abs(off(now[count:][well])).max() < 0.25 * off(middles).max(), f"{1000 * np.abs(off(now[count:][well])).max():.2f} mm off the ball, the middles of its edges {1000 * off(middles).max():.2f}"
    assert (share < 0.5).any() and (off(now[count:]) > -1e-4).all(), "where the skull begins they stay between the old ones"
    up, behind = (now[count:, 2] - 1.5) / APART, (now[count:, 1] + 0.08) / APART
    over, back, down = toon_face.ROUND_FROM
    assert ((up > over) | ((behind > back) & (up > down))).all(), "the face stays as it is"
    assert not inside[edges[born]].any(), "and so does the inside of the mouth"
    for key in ("lift", "open"):
        step = scene.points(body, key) - now
        assert np.abs(step[count:] - step[edges[born]].mean(axis=1)).max() < 1e-6, f"in {key} a new point goes with its ends"
    follows = toon_body.pulls(body, ["Head", "Neck"])
    assert np.abs(follows.sum(axis=1) - 1).max() < 1e-5 and np.abs(follows[count:] - follows[edges[born]].mean(axis=1)).max() < 1e-5
    uv = np.empty(2 * len(body.data.loops))
    body.data.uv_layers.active.data.foreach_get("uv", uv)
    assert uv.min() > -1e-6 and uv.max() < 0.41 and all(len(polygon.vertices) == 3 for polygon in body.data.polygons)
    kept = toon_body.mouth_inside(scene)
    assert len(kept) == len(now) and np.array_equal(kept[:count], inside) and not kept[count:].any()
    assert "skull and jaw made finer" in said[-1]


def test_a_dent_in_a_skull_goes():
    """The skull is evened out as well: a dent on it goes, and one on the cheek is none of its business."""
    scene, before, _, _ = a_head()
    top, cheek = (np.linalg.norm(before - MIDDLE - RADIUS * np.array(way) / np.linalg.norm(way), axis=1).argmin() for way in ((0.3, 0.2, 1), (-0.6, -1, -0.1)))
    step = np.zeros_like(before)
    for spot in (top, cheek):
        step[spot] = -0.004 * (before[spot] - MIDDLE) / RADIUS
    scene.move(scene.body, step)
    with toon_body.lent(toon_face, **NO_JAW):
        toon_face.rounder(scene)
    deep = RADIUS - np.linalg.norm(scene.points(scene.body)[[top, cheek]] - MIDDLE, axis=1)
    assert deep[0] < 0.0015 and abs(deep[1] - 0.004) < 1e-5, f"of 4 mm {1000 * deep[0]:.1f} are left on the skull and {1000 * deep[1]:.1f} on the cheek"


def test_what_is_followed_is_read_once():
    scene, *_ = a_head()
    body = scene.body
    for name in ("LeftShoulder", "LeftArm", "LeftForeArm", "RightArm"):
        group = body.vertex_groups.new(name=name)
        for index in range(0, len(body.data.vertices), 3):
            group.add([index], 0.07 * (1 + index % 4), "REPLACE")
    ask = lambda: [parle_polish.group_share(body, {"Head"}), parle_polish.group_share(body, {"Head", "Neck"}), parle_polish.group_share(body, set())] + [parle_polish.arm_share(body, side) for side in ("Left", "Right")]
    wanted, held = ask(), (parle_polish.group_share, parle_polish.arm_share)
    with toon_body.lent(parle_polish, **toon_body.followed_once()):
        got = ask()
        assert parle_polish.group_share is not held[0]
    assert (parle_polish.group_share, parle_polish.arm_share) == held, "afterwards the fork has its own again"
    assert all(np.abs(a - b).max() < 1e-12 for a, b in zip(wanted, got)) and wanted[3].max() > 0.2 and not wanted[2].any()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("ok", name, flush=True)
