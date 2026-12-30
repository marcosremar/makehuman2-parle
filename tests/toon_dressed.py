"""A made-up person in clothes, for the tests of the clothes step: `test_toon_tops.py`, `test_toon_tops_kinds.py`, `test_toon_legs.py`, `test_toon_shoes.py`,
`test_toon_clothes.py` and `test_toon_clothes_scene.py`.

The person is made here, out of round rods run together, and wears what the characters of the cast come with: a top of a trunk and two
sleeves, a garment of two legs, shoes, and skin only where it shows, torn at its edges. `person(sex)` is what `toon_clothes.gathered` gives of a
character; `sewn(sex)` the person and their new clothes, cut once for all the tests of a file, and `dressed(sex)` the same with their maps painted, which
takes as long again; `reach`, `widths` and `standing_over` measure them."""
import copy
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import toon_clothes  # noqa: E402
import toon_tailor  # noqa: E402


RODS = [((0, 0, 1.00), (0, 0, 1.22), 0.105), ((0, 0.01, 1.30), (0, -0.02, 1.49), 0.046), ((0, -0.03, 1.57), (0, -0.03, 1.62), 0.09),
        ((-0.05, 0.01, 0.92), (0.05, 0.01, 0.92), 0.105)]
SIDES = [((0.0, 0, 1.315), (0.125, 0, 1.275), 0.058), ((0.13, 0, 1.29), (0.40, -0.01, 1.03), 0.040), ((0.085, 0, 0.84), (0.12, -0.01, 0.46), 0.066),
         ((0.12, -0.01, 0.46), (0.14, 0.0, 0.09), 0.042), ((0.14, 0.015, 0.045), (0.14, -0.13, 0.035), 0.034)]
JOINTS = {"Hips": (0, 0, 0.95), "Spine": (0, 0, 1.10), "Neck": (0, 0, 1.38), "Head": (0, -0.02, 1.48), "LeftShoulder": (0.045, 0, 1.33),
          "LeftArm": (0.15, 0, 1.27), "LeftForeArm": (0.31, -0.005, 1.12), "LeftHand": (0.41, -0.01, 1.02), "LeftUpLeg": (0.085, 0, 0.86), "LeftLeg": (0.12, -0.01, 0.46),
          "LeftFoot": (0.14, 0.0, 0.09), "LeftToeBase": (0.14, -0.10, 0.03)}
JOINTS = {name: np.array(place, float) for name, place in JOINTS.items()}
JOINTS.update({name.replace("Left", "Right"): place * (-1, 1, 1) for name, place in JOINTS.items() if name.startswith("Left")})


def far(points, stout=0.0):
    """How far each point is from the skin of the made-up person: negative inside. Who is `stout` has a trunk so many metres thicker all round, arms and thighs by half of that."""
    total = np.zeros(len(points))
    broad = [(a, b, wide + stout * (number not in (1, 2))) for number, (a, b, wide) in enumerate(RODS)], [(a, b, wide + 0.5 * stout * (number < 3)) for number, (a, b, wide) in enumerate(SIDES)]
    for one, two, wide in broad[0] + broad[1] + [((-a[0], *a[1:]), (-b[0], *b[1:]), wide) for a, b, wide in broad[1]]:
        one, two = np.array(one, float), np.array(two, float)
        t = np.clip((points - one) @ (two - one) / max((two - one) @ (two - one), 1e-9), 0, 1)
        total += np.exp(-(np.linalg.norm(points - one - t[:, None] * (two - one), axis=1) - wide) / 0.012)
    return -0.012 * np.log(np.maximum(total, 1e-300))


def surface(field, low, high, step=0.024):
    """The surface where a field is 0 (points, triangles seen from outside): a grid of cubes, each cut in six four-cornered pieces."""
    grid = np.stack(np.meshgrid(*[np.arange(a, b + step, step) + 0.0007 for a, b in zip(low, high)], indexing="ij"), axis=-1)
    shape, flat = grid.shape[:3], grid.reshape(-1, 3)
    value, number = field(flat), np.arange(len(flat)).reshape(shape)
    corner = [number[slice(i, shape[0] - 1 + i), slice(j, shape[1] - 1 + j), slice(k, shape[2] - 1 + k)].ravel()
              for i, j, k in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]
    pieces = np.concatenate([np.stack([corner[c] for c in four], axis=1) for four in ((0, 5, 1, 6), (0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6))])
    inside = value[pieces] < 0
    count, sides = inside.sum(axis=1), []
    order = np.argsort(~inside, axis=1, kind="stable")
    pieces = np.take_along_axis(pieces, order, axis=1)
    a, b, c, d = pieces.T
    for wanted, triangles in ((1, [((a, b), (a, c), (a, d))]), (3, [((d, a), (d, b), (d, c))]), (2, [((a, c), (a, d), (b, d)), ((a, c), (b, d), (b, c))])):
        for triangle in triangles:
            sides.append(np.stack([np.stack([one[count == wanted], two[count == wanted]], axis=1) for one, two in triangle], axis=1))
    sides = np.sort(np.concatenate(sides), axis=2)
    edges, triangles = np.unique(sides.reshape(-1, 2), axis=0, return_inverse=True)
    t = value[edges[:, 0]] / (value[edges[:, 0]] - value[edges[:, 1]])
    points, triangles = flat[edges[:, 0]] + t[:, None] * (flat[edges[:, 1]] - flat[edges[:, 0]]), triangles.reshape(-1, 3)
    at = points[triangles]
    normal, middle = np.cross(at[:, 1] - at[:, 0], at[:, 2] - at[:, 0]), at.mean(axis=1)
    big = np.linalg.norm(normal, axis=1) > 1e-9
    turned = field(middle + 0.002 * toon_tailor.unit(normal)) < field(middle - 0.002 * toon_tailor.unit(normal))
    triangles[turned] = triangles[turned][:, ::-1]
    return points, triangles[big]


def worn(points, triangles, keep, parts=None):
    """The part of a surface whose faces `keep` holds (by their middles), as separate pieces if `parts` numbers the faces, hung on the bones near it."""
    middle = points[triangles].mean(axis=1)
    out, faces, start = [], [], 0
    some = keep(middle)
    number = parts(middle) if parts else np.zeros(len(middle), int)
    for part in np.unique(number[some]):
        used, own = np.unique(triangles[some & (number == part)], return_inverse=True)
        out.append(points[used])
        faces.append(own.reshape(-1, 3) + start)
        start += len(used)
    points = np.concatenate(out)
    away = np.stack([np.linalg.norm(points - place, axis=1) for place in JOINTS.values()], axis=1)
    share = np.exp(-(away - away.min(axis=1, keepdims=True)) / 0.03)
    return SimpleNamespace(points=points, triangles=np.concatenate(faces), weights=share / share.sum(axis=1, keepdims=True))


def spun(angle):
    """A turn about the way one looks from, in degrees: the left arm goes down with a positive one."""
    c, s_ = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])


def crumpled(top, astray, reach=0.040):
    """An old top as it lies on a shoulder that was moved under it: in and out by about `astray` metres, less and less within some `reach` of the joints of the arms."""
    place = toon_tailor.places_of(top.points)
    out = toon_tailor.normals_of(top.points, top.triangles, place)
    away = np.minimum(*(np.linalg.norm(top.points - JOINTS[name], axis=1) for name in ("LeftArm", "RightArm")))
    high = np.random.default_rng(3).normal(0, astray, place.max() + 1)[place] * np.exp(-0.5 * (np.maximum(away - reach, 0) / (0.5 * reach)) ** 2)
    return SimpleNamespace(**{**vars(top), "points": top.points + high[:, None] * out})


def made_up(sex, bare=False, astray=0.0, whole=False, stout=0.0):
    """What `gathered` gives of a character: a woman in shorts and sandals, a man in trousers and shoes. If the arms are `bare` the top has no sleeves, and there is skin
    up to a little under the edges of its armholes. The old top may lie `astray` on the shoulders, by so many metres. Who is `whole` has a skin all over, as everybody of Rio. Who is
    `stout` is so many metres thicker (see `far`)."""
    global far
    if stout:
        slim = far
        far = lambda points: slim(points, stout)
        try:
            return made_up(sex, bare, astray, whole)
        finally:
            far = slim
    short = sex == "female"
    low, high = (-0.45, -0.25, -0.02), (0.45, 0.2, 1.75)
    skin = surface(far, low, high)
    top = surface(lambda points: far(points) - 0.008, (-0.45, -0.25, 0.8), (0.45, 0.2, 1.5))
    legs = surface(lambda points: far(points) - (0.016 if short else 0.012), (-0.3, -0.25, 0.0), (0.3, 0.2, 1.1))
    # A shoe goes over into a sock, that lies on the ankle.
    shoe = surface(lambda points: far(points) - 0.001 - 0.011 * toon_tailor.eased((0.11 - points[:, 2]) / 0.04), (-0.3, -0.25, -0.03), (0.3, 0.2, 0.2))
    arm = toon_tailor.unit(JOINTS["LeftForeArm"] - JOINTS["LeftArm"])
    down_arm = lambda p: (p * np.stack([np.sign(p[:, 0]), np.ones(len(p)), np.ones(len(p))], axis=1) - JOINTS["LeftArm"]) @ arm
    neck = lambda p: p[:, 2] - 1.385 + 0.35 * (p[:, 1] + 0.005)
    sleeve = lambda p: np.where(p[:, 0] > 0.155, 1, np.where(p[:, 0] < -0.155, 2, 0)) * (p[:, 2] > 1.0)
    look = SimpleNamespace(sex=sex, name="lucia" if short else "carlos", joints=JOINTS, bones=list(JOINTS),
                           turns={side + bone: spun(turn if side == "Left" else -turn) for side in ("Left", "Right") for bone, turn in (("Shoulder", 8), ("Arm", 25))})
    look.top = worn(*top, lambda p: (p[:, 2] > 0.88) & np.where(sleeve(p) > 0, down_arm(p) < 0.12, ((neck(p) < 0) | (np.abs(p[:, 0]) > 0.11)) & (np.abs(p[:, 0]) < 0.2)), sleeve)
    if bare:
        look.top = worn(*top, lambda p: (p[:, 2] > 0.88) & (neck(p) < 0) & (np.abs(p[:, 0]) < 0.133))
    if astray:
        look.top = crumpled(look.top, astray)
    look.bottom = worn(*legs, lambda p: (p[:, 2] < 0.93) & (p[:, 2] > (0.56 if short else 0.12)), lambda p: (p[:, 0] > 0).astype(int))
    look.shoes = worn(*shoe, lambda p: p[:, 2] < (0.10 if short else 0.16))
    look.skin = worn(*skin, lambda p: ((neck(p) > -0.03) & (np.abs(p[:, 0]) < 0.13)) | ((np.abs(p[:, 0]) > 0.112 if bare else down_arm(p) > 0.085) & (p[:, 2] > 0.98))
                     | ((p[:, 2] < (0.62 if short else 0.0)) & (np.abs(p[:, 0]) < 0.3)))
    if whole:
        look.skin, look.whole = worn(*skin, lambda p: np.ones(len(p), bool)), True
    return toon_clothes.prepared(look)


MADE = {}
PEOPLE = {}


def person(sex, bare=False, astray=0.0, whole=False, stout=0.0):
    """The person of `made_up`, a copy of them for each who asks: to make one takes seconds."""
    if (sex, bare, astray, whole, stout) not in PEOPLE:
        PEOPLE[sex, bare, astray, whole, stout] = made_up(sex, bare, astray, whole, stout)
    return copy.deepcopy(PEOPLE[sex, bare, astray, whole, stout])


def dressed(sex):
    """The person and their new clothes, cut once for all the tests, on maps half as wide as the real ones: they take the most of the time."""
    if sex not in MADE:
        look = person(sex)
        MADE[sex] = look, toon_clothes.cut_and_painted(look, 512)
    return MADE[sex]


def sewn(sex):
    """The person and their new clothes, cut but not painted: {"top", "bottom": `cloth`, its `cut`, `how` it was measured}."""
    if sex in MADE:
        return MADE[sex]
    if (sex, "sewn") not in MADE:
        look = person(sex)
        MADE[sex, "sewn"] = look, {word: SimpleNamespace(cloth=cloth, cut=cut, how=how) for word, (cloth, cut, how) in toon_clothes.cut_all(look).items()}
    return MADE[sex, "sewn"]


def reach(points, triangles, height):
    """How far a surface goes at a height to the right, to the left, ahead and back (metres from the middle of the body)."""
    sides = points[triangles][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3)
    one, two = sides[(sides[:, 0, 2] < height) != (sides[:, 1, 2] < height)].transpose(1, 0, 2)
    at = one + ((height - one[:, 2]) / (two[:, 2] - one[:, 2]))[:, None] * (two - one)
    return np.array([-at[:, 0].min(), at[:, 0].max(), -at[:, 1].min(), at[:, 1].max()])


def standing_over(places, points, triangles):
    """How far places stand over a surface (metres, negative under it), nan for those that are not straight over or under it but past its edge."""
    surface_ = SimpleNamespace(points=points, triangles=triangles)
    normals = toon_tailor.normals_of(points, triangles)
    triangle, shares, place = toon_tailor.near(places, surface_, 12)
    normal = toon_tailor.unit((shares[:, :, None] * normals[triangles[triangle]]).sum(axis=1))
    gap = places - place
    over = toon_tailor.dot(gap, normal)
    return np.where(np.linalg.norm(gap - over[:, None] * normal, axis=1) < 0.001, over, np.nan)


def struck(places, ways, corners, least, most):
    """Whether something (its triangles by their `corners`, n x 3 x 3) is met from each place on the way there between `least` and `most` metres on."""
    one, along, across = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    out = np.zeros(len(places), bool)
    for some in np.array_split(np.arange(len(places)), max(len(places) // 200, 1)):
        side = np.cross(ways[some][:, None], across[None])
        size = (side * along).sum(axis=-1)
        size = np.where(np.abs(size) < 1e-14, np.nan, size)
        to = places[some][:, None] - one
        u = (to * side).sum(axis=-1) / size
        turned = np.cross(to, along[None])
        v, away = (turned * ways[some][:, None]).sum(axis=-1) / size, (turned * across).sum(axis=-1) / size
        with np.errstate(invalid="ignore"):
            out[some] = ((u >= 0) & (v >= 0) & (u + v <= 1) & (away > least) & (away < most)).any(axis=1)
    return out


def come_through(skin, step, ways, cloths, at=lambda points, weights: points):
    """The points of the skin that went in under the clothes (by `step`) and stand out of them nevertheless, in the pose `at` puts points into: cloth lies close under them, and none over
    them. `ways`: what the skin goes with, `cloths`: (places, triangles, what they go with) of each garment."""
    points = at(skin.points + step, ways)
    corners = np.concatenate([at(places, weights)[triangles] for places, triangles, weights in cloths])
    # (Which way is out is told by the skin as it was: a face as small as a seed may turn over as it goes in.)
    out = toon_tailor.normals_of(at(skin.points, ways), skin.triangles, toon_tailor.places_of(skin.points))
    some = np.flatnonzero(np.linalg.norm(step, axis=1) > 0.006)
    some = some[struck(points[some], -out[some], corners, 0.0005, 0.030)]
    return some[~struck(points[some], out[some], corners, 0.0, 0.060)]


def widths(look, cloth, cut):
    """How wide a top is from the front, and the old one it was cut from, at heights from the hem to under the arms."""
    heights = np.arange(cut.hem + 0.006, look.pit - 0.02, 0.006)
    old = look.top.triangles[look.top.part[look.top.triangles].max(axis=1) == 0]
    both = (cloth.at, cloth.triangles("front", "back")), (look.top.points, old)
    return [np.array([reach(points, triangles, height)[:2].sum() for height in heights]) for points, triangles in both]


def run_all(tests, what):
    """Runs the tests of a file (`tests`: its `globals()`), or those whose names have the first word of the command line in them. It goes on to the end and says at last which ones failed."""
    bad = []
    for name, test in list(tests.items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or sys.argv[1] in name):
            start = time.time()
            try:
                test()
            except Exception:
                bad.append(name)
                traceback.print_exc()
            print(f"{'FAILED' if name in bad else 'ok'} {name} ({time.time() - start:.1f} s)", flush=True)
    print(f"{what}: failed: {', '.join(bad)}" if bad else f"{what}: all passed", flush=True)
    sys.exit(1 if bad else 0)
