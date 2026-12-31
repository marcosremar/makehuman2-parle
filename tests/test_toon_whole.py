"""
    License information: data/licenses/makehuman_license.txt

    Tests of the whole body (tools/toon_whole.py) on made-up people: the whole man and woman on other bones and in another shape, with the skin away that clothes would hide. They need no
    character of the cast and no Blender: python tests/test_toon_whole.py

    Where the finished cast is on the PC (TOON_CAST, see `toon_run`), each of its bodies is made whole as well.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import toon_glb  # noqa: E402
import toon_run  # noqa: E402
import toon_whole  # noqa: E402
from toon_tailor import places_of, unit  # noqa: E402

BASE = toon_whole.base_mesh()
SEXES = ("male", "female")
WOMEN = {"dona-rosa", "dona-marta", "lucia", "helena", "bia", "ivone", "juliana", "claudia", "lia", "mariana", "renata", "sandra"}
TRUNK = ("Hips", "Spine", "Spine1", "Spine2")
LEGS = ("LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg")
FEET = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")


def somebody(sex, long=1.06, wide=1.03):
    """The points (in the order of the base mesh) and the joints of a person who is not the whole one: legs `long` times as long over the same feet, all of it `wide` times as wide, and a
    shape that swells and shrinks by up to 8 mm along the body. Made by a rule of space, not by the module's own."""
    one = toon_whole.whole_one(sex)
    joints = dict(zip(one.bones, one.joints))
    hip, ankle = joints["LeftUpLeg"][2], joints["LeftFoot"][2]

    def there(at, hand=0.0):
        """`hand`: how much a place hangs on the arms, which reach down beside the legs."""
        lower = np.minimum(np.maximum(at[:, 2], ankle) - hip, 0) * (long - 1) * (1 - hand)
        return np.column_stack([at[:, 0] * wide, at[:, 1], at[:, 2] + lower])

    arms = [number for number, bone in enumerate(one.bones) if "Arm" in bone or "Hand" in bone]
    points = there(one.points, one.weights[:, arms].sum(axis=1))
    middle = np.array([0.0, points[:, 1].mean(), 0.0])
    points += 0.008 * np.sin(points[:, 2:] * 7) * unit((points - middle) * (1, 1, 0))
    moved = there(one.joints, np.isin(np.arange(len(one.bones)), arms))
    return points, dict(zip(one.bones, moved))


def filed(points, joints, faces):
    """A body as a file holds it: those faces of the base mesh, and a point for each place on the map."""
    used, number = np.unique(BASE.corners[faces], return_inverse=True)
    return SimpleNamespace(points=points[BASE.of[used]], uv=BASE.flat[used].copy(), triangles=number.reshape(-1, 3), joints=joints)


def hidden(sex, *bones):
    """The faces of the base mesh that hang on those bones for the most part: whole ones, as clothes hide them."""
    one = toon_whole.whole_one(sex)
    share = one.weights[:, [one.bones.index(bone) for bone in bones]].sum(axis=1)
    return np.tile((share[BASE.faces] > 0.5).all(axis=1), 2)


def open_sides(points, triangles):
    """The sides with a face on one side alone, as places."""
    sides, seen = np.unique(toon_whole.edges_of(places_of(points)[triangles]), axis=0, return_counts=True)
    return sides[seen == 1]


def bends(points, triangles, first):
    """How much the faces from `first` on bend against those before them, where they meet (degrees)."""
    sides, owner = toon_whole.edges_of(places_of(points)[triangles]), np.tile(np.arange(len(triangles)), 3)
    order = np.lexsort(sides.T)
    sides, owner = sides[order], owner[order]
    twin = np.flatnonzero((sides[1:] == sides[:-1]).all(axis=1))
    one, two = owner[twin], owner[twin + 1]
    meet = (one < first) != (two < first)
    corners = points[triangles]
    way = unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    return np.degrees(np.arccos(np.clip((way[one[meet]] * way[two[meet]]).sum(axis=1), -1, 1)))


def test_the_skin_of_the_base_mesh_is_read():
    assert len(BASE.faces) == 13378 and len(BASE.triangles) == 2 * 13378
    assert (BASE.of[BASE.corners] == BASE.triangles).all(), "a place on the map is not that of its point"
    _, seen = np.unique(toon_whole.edges_of(BASE.triangles), axis=0, return_counts=True)
    assert (seen == 2).all(), "the skin of the base mesh is not closed: something else was read, too"


def test_a_place_on_the_map_is_known_and_no_other():
    spots = np.unique(BASE.corners)
    rng = np.random.default_rng(3)
    # A file writes them with few digits.
    near = BASE.flat[spots] + rng.uniform(-0.9, 0.9, (len(spots), 2)) * toon_whole.SAME
    found = toon_whole.spots_of(near, BASE.flat)
    assert (found >= 0).all() and (np.abs(BASE.flat[found] - near).max(axis=1) <= 2 * toon_whole.SAME).all()
    assert (BASE.of[found] == BASE.of[spots]).mean() > 0.999, "taken for a point beside it"
    assert (toon_whole.spots_of(BASE.flat[spots] + (0, 2.0), BASE.flat) == -1).all(), "a place where the base mesh has none"


def test_what_is_missing_is_found():
    points, joints = somebody("male")
    everything = np.arange(len(BASE.triangles))

    def lost(body):
        spot = toon_whole.spots_of(body.uv, BASE.flat)
        return toon_whole.holes(BASE, np.where(spot >= 0, BASE.of[spot], -1), body.triangles, places_of(body.points))

    assert not len(lost(filed(points, joints, everything)))
    away = hidden("male", *TRUNK)
    assert set(lost(filed(points, joints, everything[~away]))) == set(np.flatnonzero(away)), "the skin of the trunk"
    # One half of a face, as a file has it at the edge of what its clothes hid.
    half = np.flatnonzero(away)[:1]
    assert lost(filed(points, joints, np.setdiff1d(everything, half))).tolist() == half.tolist(), "one half of a face"
    # Faces at the rim that the file cut along their other diagonal are there.
    body, half = filed(points, joints, everything[~away]), len(BASE.faces) - away.sum() // 2
    rim = np.isin(BASE.faces[~away[:len(BASE.faces)]], np.unique(BASE.faces[away[:len(BASE.faces)]])).any(axis=1)
    for number in np.flatnonzero(rim):
        one, two = body.triangles[number].copy(), body.triangles[number + half].copy()
        body.triangles[number], body.triangles[number + half] = (one[0], one[1], two[2]), (one[1], one[2], two[2])
    assert rim.sum() > 50 and set(lost(body)) == set(np.flatnonzero(away)), "a face cut the other way is taken for a missing one"


def test_skin_made_anew_is_no_hole():
    """The fork draws the lips of the women anew: faces of the base mesh are gone there, and others close the skin."""
    points, joints = somebody("female")
    belly = np.where(np.abs(points[:, 2] - joints["Spine1"][2]) < 0.02, points[:, 1], np.inf).argmin()
    away = np.tile((np.linalg.norm(points[BASE.faces] - points[belly], axis=2) < 0.05).all(axis=1), 2)
    body = filed(points, joints, np.flatnonzero(~away))
    place = places_of(body.points)
    sides, seen = np.unique(toon_whole.edges_of(place[body.triangles]), axis=0, return_counts=True)
    first = np.unique(place, return_index=True)[1]
    rim = first[sides[seen == 1]]
    assert len(rim) > 8
    spot = toon_whole.spots_of(body.uv, BASE.flat)
    before = toon_whole.holes(BASE, BASE.of[spot], body.triangles, place)
    assert set(before) == set(np.flatnonzero(away))
    # A fan from one new point in the middle, somewhere else on the map.
    body.points, body.uv = np.vstack([body.points, body.points[rim].mean(axis=(0, 1))]), np.vstack([body.uv, (3.0, 3.0)])
    body.triangles = np.vstack([body.triangles, np.column_stack([rim, np.full(len(rim), len(body.points) - 1)])])
    assert toon_whole.whole(body, "female") is None, "closed by other faces, and yet taken for a hole"


def test_the_skin_comes_back():
    """Trunk and legs hidden, as under a shirt and long trousers: the skin is closed again, goes on over the rim, and is near to what was there."""
    for sex in SEXES:
        points, joints = somebody(sex)
        away = hidden(sex, *TRUNK, *LEGS)
        body = filed(points, joints, np.flatnonzero(~away))
        began = time.time()
        more = toon_whole.whole(body, sex)
        took = time.time() - began
        at, faces = np.concatenate([body.points, more.points]), np.concatenate([body.triangles, more.triangles])
        assert len(open_sides(body.points, body.triangles)) > 100 and not len(open_sides(at, faces)), f"{sex}: not closed"
        assert len(more.triangles) == away.sum(), sex
        true = points[BASE.of[toon_whole.spots_of(more.uv, BASE.flat)]]
        bend, was = (np.percentile(bends(some, faces, len(body.triangles)), 95) for some in (at, np.concatenate([body.points, true])))
        assert bend < was + 6, f"{sex}: a step at the rim, {bend:.0f} degrees where it was {was:.0f}"
        off = np.linalg.norm(more.points - true, axis=1)
        assert off.mean() < 0.0065 and off.max() < 0.014, f"{sex}: {1000 * off.mean():.1f} mm from what was there, {1000 * off.max():.1f} at most"
        assert took < 20, f"{sex}: {took:.0f} s"


def test_the_legs_lie_round_their_bones():
    """With shoes on, too, nothing of the legs is in sight, and only the skeleton tells where they are: here they are 15 % longer than those of the whole one."""
    for sex in SEXES:
        points, joints = somebody(sex, long=1.15, wide=1.0)
        body = filed(points, joints, np.flatnonzero(~hidden(sex, *TRUNK, *LEGS, *FEET)))
        assert body.points[:, 2].min() > joints["LeftUpLeg"][2] - 0.25, "the hands are the lowest there is"
        more = toon_whole.whole(body, sex)
        off = np.linalg.norm(more.points - points[BASE.of[toon_whole.spots_of(more.uv, BASE.flat)]], axis=1)
        assert off.mean() < 0.0095 and off.max() < 0.018, f"{sex}: {1000 * off.mean():.1f} mm from where the legs are, {1000 * off.max():.0f} at most"


def test_nothing_opens_at_a_seam_of_the_map():
    """The points at one place hang alike: a new one beside an old one is its double, two new ones have the same weights."""
    for sex in SEXES:
        points, joints = somebody(sex)
        body = filed(points, joints, np.flatnonzero(~hidden(sex, *TRUNK, "LeftUpLeg", "RightUpLeg")))
        more = toon_whole.whole(body, sex)
        own, new = (BASE.of[toon_whole.spots_of(uv, BASE.flat)] for uv in (body.uv, more.uv))
        twice = np.isin(new, own)
        assert twice.any() and ((more.like >= 0) == twice).all(), f"{sex}: a point there already has no double, or one has that is new"
        assert (own[more.like[twice]] == new[twice]).all() and (more.points[twice] == body.points[more.like[twice]]).all(), sex
        order = np.argsort(new, kind="stable")
        same = new[order][1:] == new[order][:-1]
        assert same.any() and (np.diff(more.points[order], axis=0)[same] == 0).all() and (np.diff(more.weights[order], axis=0)[same] == 0).all(), sex
        # The new faces lie on the map where the base mesh has them.
        every = np.concatenate([body.uv, more.uv])[more.triangles]
        assert np.abs(every - BASE.flat[BASE.corners[hidden(sex, *TRUNK, "LeftUpLeg", "RightUpLeg")]]).max() < 1e-9, sex


def of_the_cast(path):
    """The body of a finished character as Blender has it (z up, the face to -y), and the middles of its eyes."""
    doc, binary = toon_glb.read(path)
    read = lambda number: np.asarray(toon_glb.accessor(doc, binary, number))
    turned = lambda at: np.stack([at[..., 0], -at[..., 2], at[..., 1]], axis=-1)
    mesh = {node["name"]: doc["meshes"][node["mesh"]]["primitives"] for node in doc["nodes"] if "mesh" in node}
    points, uv, triangles, start = [], [], [], 0
    for part in next(parts for name, parts in mesh.items() if "body" in name.lower()):
        points.append(turned(read(part["attributes"]["POSITION"]).astype(float)))
        uv.append(read(part["attributes"]["TEXCOORD_0"]).astype(float) * (1, -1) + (0, 1))
        triangles.append(read(part["indices"]).reshape(-1, 3).astype(np.int64) + start)
        start += len(points[-1])
    skin = max(doc["skins"], key=lambda some: len(some["joints"]))
    rest = np.linalg.inv(read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float))
    joints = {doc["nodes"][joint]["name"]: turned(at[:3, 3]) for joint, at in zip(skin["joints"], rest)}
    eyes = turned(read(next(parts for name, parts in mesh.items() if "low-poly" in name.lower())[0]["attributes"]["POSITION"]).astype(float))
    middles = [eyes[eyes[:, 0] * side > 0].mean(axis=0) for side in (-1, 1)]
    return SimpleNamespace(points=np.concatenate(points), uv=np.concatenate(uv), triangles=np.concatenate(triangles), joints=joints), middles


def test_every_body_of_the_cast():
    """Whatever its clothes and its cap hid: the skin that comes out has no open edge but round the eyes and in the mouth and the nose, where the file has them; the crown is closed as well."""
    paths = sorted(toon_run.CAST.glob("cast-*.glb"))
    if not paths:
        print(f"   NOT TRIED on the cast, only on made-up people: there is none in {toon_run.CAST}")
    for path in paths:
        name = path.stem.removeprefix("cast-")
        body, eyes = of_the_cast(path)
        more = toon_whole.whole(body, "female" if name in WOMEN else "male")
        assert more is not None, f"{name}: a body of the cast that is whole already"
        at, faces = np.concatenate([body.points + more.step, more.points]), np.concatenate([body.triangles, more.triangles])
        first = np.unique(places_of(at), return_index=True)[1]
        left = at[first[open_sides(at, faces)]].mean(axis=1)
        apart = np.linalg.norm(eyes[0] - eyes[1])
        middle = (eyes[0] + eyes[1]) / 2
        # The holes of the face: from the lids down to the lips, and in the head no further back than the throat.
        high, back = (left[:, 2] - middle[2]) / apart, (left[:, 1] - middle[1]) / apart
        assert high.max() < 0.45 and high.min() > -1.5 and back.max() < 2.6, f"{name}: open at {left[np.argmax(np.abs(high))].round(3)}"
        low, high = at[:, 2].min() - body.joints["LeftFoot"][2], at[:, 2].max() - body.joints["HeadTop_End"][2]
        assert np.isfinite(at).all() and -0.13 < low < -0.05 and high < 0.02 and np.abs(at[:, 0]).max() < 0.75, f"{name}: skin far off, {low:.3f} {high:.3f}"


def test_the_scalp_is_closed():
    """The two sides of the seam over the scalp stand apart in the files: they meet, and nothing else that lies apart does, as the lips."""
    for sex in SEXES:
        one = toon_whole.whole_one(sex)
        points, joints = somebody(sex)
        body = filed(points, joints, np.arange(len(BASE.triangles)))
        own = BASE.of[toon_whole.spots_of(body.uv, BASE.flat)]
        twice = np.bincount(own)[own] > 1
        crown = np.linalg.norm(body.points - points[np.argmax(one.points[:, 2])], axis=1) < 0.08
        # On the map the two sides of the seam lie one over the other.
        right = body.uv[:, 1] < np.median(body.uv[twice & crown, 1])
        body.points[twice & crown] += np.where(right[twice & crown, None], (-0.003, 0, 0), (0.003, 0, 0))
        mouth = twice & (np.abs(body.points[:, 2] - joints["Head"][2]) < 0.05) & (body.points[:, 1] < joints["Head"][1] - 0.05)
        body.points[np.flatnonzero(mouth)[::2]] += (0, 0, 0.004)
        assert (twice & crown).sum() >= 8 and mouth.sum() >= 8, sex
        more = toon_whole.whole(body, sex)
        after = body.points + more.step
        gap = lambda some: max(np.ptp(after[some & (own == number)], axis=0).max() for number in np.unique(own[some]))
        assert gap(twice & crown) < 1e-9 and np.linalg.norm(more.step, axis=1).max() < 0.0045, f"{sex}: the seam over the scalp is open"
        assert not more.step[mouth].any() and not len(more.triangles), f"{sex}: more than that was closed"


def test_a_whole_body_stays():
    for sex in SEXES:
        assert toon_whole.whole(filed(*somebody(sex), np.arange(len(BASE.triangles))), sex) is None, sex


def test_the_whole_ones():
    """The two bodies of the data file: even, hung on at most four bones a point, and plain, with no fold a garment could not lie over."""
    for sex in SEXES:
        one = toon_whole.whole_one(sex)
        assert len(one.points) == BASE.triangles.max() + 1 and len(one.bones) == len(one.joints)
        assert np.abs(one.weights.sum(axis=1) - 1).max() < 1e-9 and (one.weights > 0).sum(axis=1).max() <= 4, sex
        joints = dict(zip(one.bones, one.joints))
        for bone, at in joints.items():
            if bone.startswith("Left"):
                assert np.abs(joints["Right" + bone[4:]] - at * (-1, 1, 1)).max() < 1e-4, f"{sex}: {bone}"
        assert 1.5 < np.ptp(one.points[:, 2]) < 1.85 and joints["LeftUpLeg"][0] > 0, sex
        fork = hidden(sex, "Hips", "LeftUpLeg", "RightUpLeg")
        corners = one.points[BASE.triangles]
        way = unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
        sides, owner = toon_whole.edges_of(BASE.triangles), np.tile(np.arange(len(BASE.triangles)), 3)
        order = np.lexsort(sides.T)
        pair = owner[order].reshape(-1, 2)
        pair = pair[fork[pair].all(axis=1)]
        assert np.degrees(np.arccos(np.clip((way[pair[:, 0]] * way[pair[:, 1]]).sum(axis=1), -1, 1))).max() < 105, f"{sex}: a narrow fold in the fork of the legs"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    print("toon_whole: all passed")
