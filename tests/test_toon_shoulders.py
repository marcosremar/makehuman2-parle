"""
    License information: data/licenses/makehuman_license.txt

    Tests of how the skin follows the bones round the shoulders (tools/toon_shoulders.py), on whole people of the table as `toon_start` makes them. No clip of the game is read: the arms are turned here.
    No Blender: python tests/test_toon_shoulders.py
"""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import toon_shoulders  # noqa: E402
import toon_start  # noqa: E402

# A slim man, a stout one and a woman.
PEOPLE = {"bruno": "male", "tiao": "male", "marta": "female"}
# How far the arms are turned from straight out, the palms down: (up, ahead), degrees.
HANGS, OUT, UP, AHEAD = (-76, 0), (0, 0), (50, 0), (0, 80)
NUMBER = toon_start.NUMBER


@functools.lru_cache(maxsize=None)
def person(name):
    """The skin with each place once: `points`, `faces`, `weights`, `joints` (metres, y up). The first of them out of the whole character, as it goes into the file; the others only hung."""
    if name == "bruno":
        made = toon_start.made(PEOPLE[name], name)
        skin = made.parts[0]
        first, of = np.unique(skin.place, return_index=True, return_inverse=True)[1:]
        return SimpleNamespace(points=skin.points[first], faces=of.ravel()[skin.faces], weights=skin.weights[first], joints=made.joints)
    points = toon_start.shaped(PEOPLE[name], variant=name)
    joints = toon_start.upright(toon_start.joints_of(points), PEOPLE[name])
    return SimpleNamespace(points=points[:toon_start.SKIN], faces=toon_start.triangles_of("body")[0], weights=toon_start.skin_hung(points, joints)[:toon_start.SKIN], joints=joints)


def posed(one, way, sides=("Left", "Right"), head=(0, 0)):
    """The points (n x 3) with the arms turned that way (one of `sides` alone: the other hangs), as a clip of the game does it, and where the joint of the left arm is then. `head`: how far it is
    turned aside and laid back, half of it by the neck."""
    clip = toon_start.still()
    for side, sign in (("Left", 1), ("Right", -1)):
        up, ahead = np.radians(way if side in sides else HANGS)
        turned = toon_shoulders.about((0, 1, 0), -sign * np.degrees(ahead)) @ toon_shoulders.about((0, 0, 1), sign * np.degrees(up))
        for bone in [bone for bone in clip.since if bone.startswith((side + "Arm", side + "ForeArm", side + "Hand"))]:
            clip.since[bone] = np.broadcast_to(turned, (len(clip.times), 3, 3))
    for bone in ("Spine", "Spine1", "Spine2"):
        clip.since[bone] = np.broadcast_to(np.eye(3), (len(clip.times), 3, 3))
    turned = lambda share: np.broadcast_to(toon_shoulders.about((0, 1, 0), share * head[0]) @ toon_shoulders.about((1, 0, 0), -share * head[1]), (len(clip.times), 3, 3))
    clip.since["Neck"], clip.since["Head"], clip.since["HeadTop_End"] = turned(0.5), turned(1.0), turned(1.0)
    rest, straight = toon_start.rest_of(one.joints)
    told = {(bone, path): values[0] for bone, path, _, values, _ in toon_start.on_skeleton(clip, one.joints, rest, straight, [("LeftFoot", one.joints["LeftFoot"])])}
    turns, places, out = {}, {}, np.zeros_like(one.points)
    for bone, above in toon_start.TREE:
        turn = toon_start.turn_of(told[bone, "rotation"])
        turns[bone] = turns[above] @ turn if above else turn
        places[bone] = places[above] + turns[above] @ told[bone, "translation"] if above else told[bone, "translation"]
        out += one.weights[:, NUMBER[bone], None] * ((one.points - one.joints[bone]) @ (turns[bone] @ rest[bone].T).T + places[bone])
    # (With the trunk where it is at rest.)
    back = rest["Spine2"] @ turns["Spine2"].T
    return (out - places["Spine2"]) @ back.T + one.joints["Spine2"], back @ (places["LeftArm"] - places["Spine2"]) + one.joints["Spine2"]


def near_the_shoulder(one, far):
    return one.faces[np.linalg.norm(one.points[one.faces].mean(axis=1) - one.joints["LeftArm"], axis=1) < far * one.joints["LeftArm"][0]]


def folds(one, now, more=25.0, faces=None):
    """How long the edges round the left shoulder (or of those `faces`) are, together, at which the skin is bent by over so many degrees more than at rest (metres)."""
    faces = near_the_shoulder(one, 1.0) if faces is None else faces
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    order = np.lexsort(edges.T)
    edges, of = edges[order], np.tile(np.arange(len(faces)), 3)[order]
    two = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))

    def bend(points):
        way = toon_start.unit(np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]))
        return np.degrees(np.arccos(np.clip((way[of[two]] * way[of[two + 1]]).sum(axis=1), -1, 1)))

    long = np.linalg.norm(one.points[edges[two, 0]] - one.points[edges[two, 1]], axis=1)
    return long[bend(now) - bend(one.points) > more].sum()


def room(one, points, joint):
    """How much there is between the skin round the left shoulder and its joint (cubic metres)."""
    corners = points[near_the_shoulder(one, 0.75)] - joint
    return np.einsum("ni,ni->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6


def test_an_arm_moves_without_folds_round_its_root():
    """With the arms ahead or up the skin was folded sharply all round the root of the arm, 56 to 106 cm of such edges on each of these three, and the shoulder was drawn together under them."""
    for name in PEOPLE:
        one = person(name)
        for way, most, least in ((HANGS, 0.15, 0.90), (OUT, 0.10, 0.97), (UP, 0.35, 0.85), (AHEAD, 0.35, 0.78)):
            now, joint = posed(one, way)
            fold, full = folds(one, now), room(one, now, joint) / room(one, one.points, one.joints["LeftArm"])
            print(f"    {name} {way}: folds {1000 * fold:.0f} mm, {full:.2f} of the room at rest")
            assert fold < most and full > least, (name, way, fold, full)


def test_the_chest_stays_on_the_trunk():
    """An arm that hangs draws no hollow into the middle of the chest, and one that goes up does not move the other half of it."""
    for name in PEOPLE:
        one = person(name)
        wide, arm = one.joints["LeftArm"][:2]
        chest = (one.points[:, 2] > one.joints["LeftArm"][2] + 0.03) & (np.abs(one.points[:, 1] - arm + 0.07 * wide / 0.14) < 0.08 * wide / 0.14)
        both, single = posed(one, HANGS)[0], posed(one, UP, ("Left",))[0]
        middle, other = chest & (np.abs(one.points[:, 0]) < 0.55 * wide), chest & (one.points[:, 0] < -0.25 * wide)
        sunk, drawn = np.linalg.norm(both - one.points, axis=1)[middle].max(), np.linalg.norm(single - both, axis=1)[other].max()
        print(f"    {name}: the middle goes {1000 * sunk:.1f} mm with the arms down, the other half {1000 * drawn:.1f} mm with one arm up")
        assert middle.sum() > 50 and other.sum() > 50 and sunk < 0.008 and drawn < 0.002, (name, sunk, drawn)


def test_no_shelf_in_the_nape():
    """Whoever lays the head back has a smooth nape, and still has one with it turned: the skin went over from the head to the neck on so short a stretch that it stood out there in a ledge."""
    one = person("bruno")
    neck, middle = one.joints["Neck"], one.points[one.faces].mean(axis=1)
    nape = one.faces[(middle[:, 2] < neck[2]) & (middle[:, 1] > neck[1] - 0.02) & (middle[:, 1] < one.joints["Head"][1] + 0.05) & (np.abs(middle[:, 0]) < 0.08)]
    for head in ((45, 0), (0, 40), (30, 25)):
        fold = folds(one, posed(one, HANGS, head=head)[0], 12.0, nape)
        print(f"    head {head}: {1000 * fold:.0f} mm of ledge")
        assert fold < 0.10, (head, fold)


def test_both_sides_hang_alike_and_on_four_bones():
    for name in PEOPLE:
        one = person(name)
        assert np.allclose(one.weights.sum(axis=1), 1) and one.weights.min() >= 0, name
        here = np.flatnonzero((one.points[:, 0] > 0) & (np.linalg.norm(one.points - one.joints["LeftArm"], axis=1) < one.joints["LeftArm"][0]))
        assert (one.weights[here] > 0).sum(axis=1).max() <= 4, name
        apart = np.linalg.norm(one.points[here][:, None] * (-1, 1, 1) - one.points[None], axis=2)
        other, met = apart.argmin(axis=1), apart.min(axis=1) < 5e-4
        across = [NUMBER[bone.replace("Left", "Rig#").replace("Right", "Left").replace("Rig#", "Right")] for bone in toon_start.NAMES]
        assert met.mean() > 0.5 and np.abs(one.weights[here][met] - one.weights[other[met]][:, across]).max() < 0.05, (name, met.mean())


def test_shares_that_come_nearest():
    """`nearest` against all shares of a fine grid, and `evened` keeps what is the same everywhere."""
    chance = np.random.default_rng(3)
    some = chance.normal(size=(20, 6, 4))
    gram, aim = np.einsum("nxa,nxb->nab", some, some), np.einsum("nxa,nx->na", some, chance.normal(size=(20, 6)))
    found = toon_shoulders.nearest(gram, aim)
    steps = np.arange(21) / 20
    grid = np.array([(a, b, c, 1 - a - b - c) for a in steps for b in steps for c in steps if a + b + c < 1 + 1e-9])
    cost = lambda rows: np.einsum("nka,nab,nkb->nk", rows, gram, rows) - 2 * np.einsum("nka,na->nk", rows, aim)
    assert (found > -1e-9).all() and np.allclose(found.sum(axis=1), 1)
    assert (cost(found[:, None])[:, 0] <= cost(np.broadcast_to(grid, (20, *grid.shape))).min(axis=1) + 1e-9).all()
    one = person("tiao")
    net = toon_shoulders.Net(one.points, one.faces, np.ones(len(one.points)))
    assert np.allclose(net.evened(np.full((len(one.points), 1), 0.3), 0.02), 0.3, atol=1e-4)


def test_a_bare_chest_goes_with_the_trunk():
    """The front between the arms leaves the shoulder and the arm; the arm itself, the back and the belly keep their weights, and every point still has a whole one."""
    across, up = np.meshgrid(np.linspace(-0.3, 0.3, 41), np.linspace(0.9, 1.4, 31))
    front = np.stack([across.ravel(), np.full(across.size, -0.12), up.ravel()], axis=1)
    points, number = np.concatenate([front, front + (0, 0.25, 0)]), np.arange(across.size).reshape(across.shape)
    quads = np.stack([number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]], axis=-1).reshape(-1, 4)
    triangles = np.concatenate([quads[:, :3], quads[:, [0, 2, 3]]])
    triangles = np.concatenate([triangles, triangles + across.size])
    bones = ["Spine1", "Spine2", "LeftShoulder", "LeftArm", "RightShoulder", "RightArm"]
    arms = np.clip((np.abs(points[:, 0]) - 0.03) / 0.15, 0, 1) * (points[:, 2] > 1.05)
    weights = np.zeros((len(points), 6))
    weights[:, 0] = weights[:, 1] = (1 - arms) / 2
    weights[points[:, 0] > 0, 3], weights[points[:, 0] <= 0, 5] = arms[points[:, 0] > 0], arms[points[:, 0] <= 0]
    out = toon_shoulders.calm_chest(points, triangles, weights, bones, {"LeftArm": (0.15, 0.03, 1.3), "RightArm": (-0.15, 0.03, 1.3)})
    limbs, chest = lambda told: told[:, 2:].sum(axis=1), (np.abs(np.abs(points[:, 0]) - 0.08) < 0.01) & (np.abs(points[:, 2] - 1.2) < 0.05) & (points[:, 1] < 0)
    assert np.allclose(out.sum(axis=1), 1) and (out > -1e-9).all()
    assert limbs(weights)[chest].mean() > 0.3 and limbs(out)[chest].mean() < 0.12, limbs(out)[chest].mean()
    same = (points[:, 1] > 0) | (np.abs(points[:, 0]) > 0.24) | (points[:, 2] < 0.95)
    assert np.allclose(out[same], weights[same], atol=0.02), np.abs(out[same] - weights[same]).max()
    # With every point there twice, as along a seam of the map, both of a pair go the same way.
    count = len(points)
    twice = toon_shoulders.calm_chest(np.concatenate([points, points]), np.concatenate([triangles[::2], triangles[1::2] + count]), np.concatenate([weights, weights]), bones,
                                    {"LeftArm": (0.15, 0.03, 1.3), "RightArm": (-0.15, 0.03, 1.3)})
    assert np.allclose(twice[:count], twice[count:]) and np.allclose(twice[:count], out)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name[5:], flush=True)
