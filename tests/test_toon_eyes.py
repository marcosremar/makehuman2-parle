"""The rules of the eyes, the lashes and the eyebrows (`tools/toon_eyes.py`), which are numpy alone: python tests/test_toon_eyes.py

On a made-up face, a cushion with a globe behind it: the opening has the size it was given, the lids stand off the globe wherever they
are on their way down, shut they leave no slit, the cut in the skin is closed again with every face to the front, the globes turn in
their place, and the eyebrows and the lashes end in points. The step on a whole character is in `test_toon_eyes_scene.py`."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import toon_eyes  # noqa: E402

UNIT = 0.08
KINDS = ("female", "male", "female-old", "male-old")
HIDDEN = toon_eyes.HIDDEN_RINGS


def cushion(count=61, hole=0.17):
    """A made-up face from the middle of the globe (aside, up, ahead): a cushion, even towards the nose and falling back fast at the
    temple as the faces of the cast do, with a small opening in it and behind its edge a strip that hangs into the socket, as the kit
    has. Points, triangles."""
    line = np.linspace(-0.62, 0.62, count) * UNIT
    aside, up = (part.ravel() for part in np.meshgrid(line, line))
    points = np.stack([aside, up, 0.34 * UNIT - 2.0 * np.maximum(aside, 0) ** 2 / UNIT - 0.25 * up ** 2 / UNIT], axis=1)
    number = np.arange(count * count).reshape(count, count)
    a, b, c, d = number[:-1, :-1].ravel(), number[:-1, 1:].ravel(), number[1:, 1:].ravel(), number[1:, :-1].ravel()
    triangles = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    middle = points[triangles].mean(axis=1)
    triangles = triangles[np.hypot(middle[:, 0] / 1.4, middle[:, 1]) > hole * UNIT]
    turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.stack([1.4 * np.cos(turn), np.sin(turn)], axis=1) * hole * UNIT
    strip = np.concatenate([np.c_[ring * 0.98, np.full(24, 0.30 * UNIT)], np.c_[ring * 0.9, np.full(24, 0.1 * UNIT)]])
    on = np.roll(np.arange(24), -1)
    loose = np.concatenate([np.stack([np.arange(24), on, on + 24], axis=1), np.stack([np.arange(24), on + 24, np.arange(24) + 24], axis=1)]) + len(points)
    return np.concatenate([points, strip]), np.concatenate([triangles, loose])


POINTS, TRIANGLES = cushion()


def eye(kind="female", side=1, points=POINTS):
    """The eye of that kind on the cushion, its middle in the origin of the world; the old globe a little smaller than the new one."""
    world = np.stack([side * points[:, 0], -points[:, 2], points[:, 1]], axis=1)
    turned = TRIANGLES if side > 0 else TRIANGLES[:, ::-1]
    look, radius = toon_eyes.look_of(kind), 0.31 * UNIT
    ball, faces, _ = toon_eyes.globe(radius, side)
    split = np.array([(face[0], face[step], face[step + 1]) for face in faces for step in range(1, len(face) - 1)])
    # In the world the aside of the left eye is +x, so the way round of the cushion's triangles is that of a face that looks to -y.
    return toon_eyes.Eye(look, UNIT, side, (np.zeros(3), radius), world, turned, np.arange(len(world)), ball, split), world, turned


EYES = {(kind, side): eye(kind, side) for kind in KINDS for side in ((-1, 1) if kind == "female" else (1,))}


def test_the_opening_is_what_the_look_says():
    for kind in KINDS:
        look = toon_eyes.look_of(kind)
        share = np.linspace(0, 1, 2001)
        upper, lower = (toon_eyes.edge(look, 1.0, share, above) for above in (True, False))
        assert np.allclose(upper[[0, -1]], [look["inner"], look["outer"]]) and np.allclose(lower[[0, -1]], [look["inner"], look["outer"]]), f"{kind}: the lids meet at the corners"
        assert (upper[1:-1, 1] > lower[1:-1, 1]).all() and (np.diff(upper[:, 0]) > 0).all()
        assert abs(upper[:, 1].max() - look["top"][0]) < 0.006 and abs(lower[:, 1].min() - look["foot"][0]) < 0.006, (kind, upper[:, 1].max(), lower[:, 1].min())
        # A cartoon eye, and the man's narrower than the woman's.
        shape = (upper[:, 1].max() - lower[:, 1].min()) / (look["outer"][0] - look["inner"][0])
        low, high = {"female": (0.52, 0.62), "male": (0.44, 0.52)}.get(kind, (0.36, 0.55))
        assert low < shape < high, f"{kind}: {shape:.2f} as tall as wide"
        peak = upper[upper[:, 1].argmax(), 0]
        assert look["inner"][0] < 0 < look["outer"][0] and 0 < (peak - look["inner"][0]) / (look["outer"][0] - look["inner"][0]) - 0.4 < 0.25, f"{kind}: the highest place is at {peak:.2f}"
        assert np.hypot(*look["outer"]) < 0.95 * look["ball"] and np.hypot(*look["inner"]) < 0.95 * look["ball"], "the corners lie on the globe"


def test_the_gaze_does_not_stare():
    for kind in KINDS:
        look = toon_eyes.look_of(kind)
        top, foot, iris, high = look["top"][0], look["foot"][0], look["iris"], look["gaze"]
        covered = (high + iris - top) / (2 * iris)
        assert 0.06 < covered < 0.22, f"{kind}: the upper lid covers {covered:.2f} of the iris"
        assert -0.012 < high - iris - foot < 0.012, f"{kind}: white under the iris, or a lid far over its foot"
        assert high + iris * look["pupil"] < top - 0.01, f"{kind}: the lid cuts the pupil"
        beside = [(abs(look[corner][0]) - iris) / (look["outer"][0] - look["inner"][0]) for corner in ("inner", "outer")]
        assert min(beside) > 0.12, f"{kind}: white of {beside} of the width beside the iris"


def test_a_lid_never_meets_the_globe():
    for (kind, side), (found, _, _) in EYES.items():
        lids, rest = found.lids, found.lids.grid()
        assert np.isfinite(rest).all() and rest.shape == (HIDDEN + len(toon_eyes.NEAR_FOLD) + len(toon_eyes.TO_SKIN), lids.count, 3)
        for name, whole in toon_eyes.LID_KEYS.items():
            step = lids.grid(whole) - rest
            for much in np.linspace(0, 1, 9):
                # A shape key goes straight, and the globe is round: half way is where they would meet.
                off = np.linalg.norm((rest + much * step)[HIDDEN:], axis=2) - found.radius
                assert off.min() > 0.004 * UNIT, f"{kind} {side}: {name} at {much:.2f} is {1000 * off.min():.2f} mm off the globe"
        assert (np.linalg.norm(rest[0], axis=1) < found.radius).all(), "the first ring is hidden in the globe: no gap is seen behind the edge"


def test_the_lids_shut():
    share = np.linspace(-0.2, 0.25, 40) * UNIT
    for (kind, side), (found, _, _) in EYES.items():
        up = toon_eyes.COLUMNS[0]
        line = lambda grid, part: np.interp(share, *(grid[HIDDEN][part][np.argsort(grid[HIDDEN][part][:, 0])][:, :2].T))
        upper, lower = np.arange(up + 1), np.r_[np.arange(up, found.lids.count), 0]
        rest, shut = found.lids.grid(), found.lids.grid(toon_eyes.LID_KEYS["eyeBlink"])
        slit = lambda much: line(rest + much * (shut - rest), upper) - line(rest + much * (shut - rest), lower)
        assert slit(1.0).max() < 0, f"{kind}: a slit of {1000 * slit(1.0).max():.2f} mm is left"
        assert slit(1.0).min() > -0.02 * UNIT, "and the upper lid does not run down over the lower one"
        assert 0.4 < slit(0.5).max() / slit(0.0).max() < 0.6, "half a blink is half a blink"
        low = line(shut, lower) - line(rest, lower)
        assert 0 < low.max() < 0.5 * (line(rest, upper) - line(shut, upper)).max(), "the lower lid comes up a little, the upper one does the way"


def test_the_cut_is_closed_again():
    for (kind, side), (found, world, triangles) in EYES.items():
        assert found.gone.any() and found.gone[-48:].all(), f"{kind}: the strip in the socket has to go"
        assert found.folded == 0, f"{kind} {side}: {found.folded} faces of the seam are folded back"
        grid = found.outward(found.grid)
        first = len(world)
        fresh = np.array([(face[0], face[step], face[step + 1]) for face in found.faces(first) for step in range(1, len(face) - 1)])
        points, every = np.concatenate([world, grid.reshape(-1, 3)]), np.concatenate([triangles[~found.gone], fresh])
        sides = np.concatenate([every[:, [0, 1]], every[:, [1, 2]], every[:, [2, 0]]])
        assert len(np.unique(sides, axis=0)) == len(sides), f"{kind} {side}: two faces go round the same way"
        both = {tuple(edge) for edge in sides.tolist()}
        lonely = np.array([edge for edge in both if edge[::-1] not in both])
        rim = set(range(first, first + found.lids.count))
        outside = [edge for edge in lonely.tolist() if not set(edge) <= rim and np.abs(points[edge][:, [0, 2]]).max() < 0.6 * UNIT]
        assert not outside, f"{kind} {side}: {len(outside)} open edges are left in the face"
        corners = points[fresh[(fresh >= first + (HIDDEN + 1) * found.lids.count).any(axis=1)]]
        facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1]
        # The fold may turn a face a little away; nothing more than that.
        assert (facing < 0).mean() > 0.97, f"{kind} {side}: {(facing >= 0).sum()} faces of the lids look into the head"
        # The last ring lies on the skin that was there.
        flat = found.grid[-1]
        deep = toon_eyes.Front(POINTS, TRIANGLES[:-48]).look(flat[:, :2])[2]
        assert np.abs(deep - flat[:, 2]).max() < 1e-6 * 1000, f"{kind}: the lids meet the skin {1000 * np.abs(deep - flat[:, 2]).max():.3f} mm off it"


def test_no_old_skin_is_left_under_the_new_one():
    line = toon_eyes.edge(toon_eyes.look_of("female"), 1.0, np.linspace(0, 1, 23), True)
    line = np.concatenate([line, toon_eyes.edge(toon_eyes.look_of("female"), 1.0, np.linspace(1, 0, 23)[1:-1], False)])
    chance = np.random.default_rng(3)
    corners = chance.uniform(-0.5, 0.5, (300, 1, 2)) + chance.uniform(-0.12, 0.12, (300, 3, 2))
    share = chance.dirichlet((1, 1, 1), 600)
    touches = toon_eyes.inside(line, np.einsum("sc,nck->nsk", share, corners).reshape(-1, 2)).reshape(300, -1).any(axis=1)
    found = toon_eyes.reaches(line, corners)
    assert found[touches].all() and 50 < touches.sum() < 250, "a triangle with a part in the opening goes"
    assert (found & ~touches).sum() < 12, "and one beside it stays, but for a few that only a corner or a hair of touches it"
    assert toon_eyes.reaches(line, np.array([[(-2.0, -2.0), (2.0, -2.0), (0.0, 3.0)]])).all(), "a triangle as large as the whole of it too"


def jagged_lines(count=34, wanted=12):
    """Closed lines of uneven points round a flattened circle, as the skin that stays leaves them: none runs through the circle, and no two
    points of one stand at the same angle, a spike nothing can be sewn to without a fold."""
    chance, out = np.random.default_rng(0), []
    while len(out) < wanted:
        angle = np.sort(chance.uniform(0, 2 * np.pi, count))
        line = np.stack([np.cos(angle), np.sin(angle)], axis=1) * chance.uniform(1.06, 1.35, count)[:, None]
        between = np.concatenate([line + (np.roll(line, -1, axis=0) - line) * share for share in np.linspace(0, 1, 9)])
        if np.linalg.norm(between, axis=1).min() > 1.03 and np.degrees(np.diff(angle).min()) > 1:
            out.append(line * (1, 0.8))
    return out


def test_the_seam_folds_no_face():
    turn = 2 * np.pi * np.arange(44) / 44
    ring = np.stack([np.cos(turn), 0.8 * np.sin(turn)], axis=1)
    for number, line in enumerate(jagged_lines()):
        spots = 0.025 * np.c_[np.concatenate([ring, line]), np.zeros(78)]
        faces, folded = toon_eyes.sewn(range(44), 44 + np.arange(34), spots)
        ways = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).tolist()
        assert len(faces) == 78 and len({tuple(way) for way in ways}) == len(ways), "a face for each point, and none twice"
        assert all([on, on + 1 if on < 43 else 0] in ways for on in range(44)), "all the way round"
        a, b, c = (spots[faces[:, corner], :2] for corner in range(3))
        area = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
        assert (area < 0).all() and folded == 0, f"line {number}: {(area >= 0).sum()} faces are folded back, {folded} by its own count"


def test_a_crease_beside_the_lids_is_evened_out():
    ridge = 0.012 * UNIT * np.exp(-((POINTS[:, 1] + 0.05 * UNIT) / (0.02 * UNIT)) ** 2) * (POINTS[:, 0] > 0.3 * UNIT) * (np.arange(len(POINTS)) < len(POINTS) - 48)
    found, world, triangles = eye("male", 1, POINTS + ridge[:, None] * (0, 0, 1))
    away = np.linalg.norm(POINTS[:, :2] - found.lids.over.mean(axis=0), axis=1) / UNIT
    left = np.abs(ridge + found.ease)
    beside = (ridge > 0.006 * UNIT) & (away < 0.34)
    assert beside.sum() > 3 and (left[beside] < 0.85 * ridge[beside]).all() and left[beside].mean() < 0.65 * ridge[beside].mean(), "a crease that comes in from the temple is lower where the lids end"
    assert np.allclose(found.ease[away > 0.62], 0), "and the rest of the face stays as it is"
    ends = found.grid[-1]
    skin = toon_eyes.Front(found.mine, triangles[:-48]).look(ends[:, :2])[2]
    assert np.abs(skin - ends[:, 2]).max() < 1e-6, "the lids end on the skin as it is now"


def test_a_key_of_the_face_takes_the_lids_along():
    found, world, _ = EYES["female", 1]
    lift = np.tile((0.0, 0.0, 0.004), (len(world), 1))
    assert np.allclose(found.step("browInnerUp", lift), lift[0]), "a move of the whole skin moves the lids by the same"
    rest = found.outward(found.grid)
    blink, other = found.step("eyeBlinkLeft", 0 * lift), found.step("eyeBlinkRight", 0 * lift)
    assert np.abs(blink[HIDDEN][:, 2]).max() > 0.1 * UNIT and np.allclose(other, 0), "each eye has its own blink"
    assert np.allclose(blink[-1], 0) and np.allclose(rest + blink, found.outward(found.lids.grid((1, 1))))
    line = toon_eyes.lash(found.lids)
    down = found.lash_step("eyeBlinkLeft")
    assert down.shape == line.shape and np.abs(down[:, :, 2]).max() > 0.1 * UNIT, "the lashes go down with the lid"
    assert np.linalg.norm(toon_eyes.lash(found.lids, (1, 1))[:, 1:], axis=2).min() > found.radius, "and stay out of the globe"
    assert np.allclose(found.lash_step("browInnerUp"), lift[0])
    ball = toon_eyes.globe(found.radius, 1)[0]
    assert np.allclose(found.followed("browInnerUp", ball), lift[0]) and np.allclose(found.followed("eyeBlinkLeft", ball), 0), "the globe goes with the face, not with a blink"
    found.step("faceHeadWidth", 0.1 * world)
    wider = np.ptp(ball + found.followed("faceHeadWidth", ball), axis=0) / np.ptp(ball, axis=0)
    assert np.allclose(wider, wider[0]) and 1.02 < wider[0] < 1.101, f"in a face that grows it grows along, and stays round: {wider}"


def test_the_globes_turn_in_their_place():
    for side in (-1, 1):
        points, faces, corners = toon_eyes.globe(0.026, side, 0.002)
        assert np.allclose(np.linalg.norm(points, axis=1), 0.026) and len(corners) == sum(len(face) for face in faces)
        split = np.array([(face[0], face[step], face[step + 1]) for face in faces for step in range(1, len(face) - 1)])
        ways = np.concatenate([split[:, [0, 1]], split[:, [1, 2]], split[:, [2, 0]]])
        assert len(np.unique(ways, axis=0)) == len(ways) and {tuple(edge) for edge in ways.tolist()} == {tuple(edge[::-1]) for edge in ways.tolist()}, "closed all round"
        middle = points[split].mean(axis=1)
        assert (np.einsum("ij,ij->i", np.cross(points[split[:, 1]] - points[split[:, 0]], points[split[:, 2]] - points[split[:, 0]]), middle) > 0).all(), "every face looks out"
        far = np.hypot(*(corners - 0.5).T)
        assert far.max() < 0.5 and np.isclose(far, toon_eyes.IRIS_UV).sum() >= toon_eyes.GLOBE_TURNS, "each eye fills a map of its own, the edge of the iris where the game looks for it"
        assert points[0][1] < -0.99 * 0.026 and points[0][0] * side < 0 < points[0][2], "the gaze goes ahead, a little to the nose and up"
        mine, other = ("Left", "Right") if side > 0 else ("Right", "Left")
        for way, (axis, sign) in {"In": (0, -side), "Out": (0, side), "Up": (2, 1), "Down": (2, -1)}.items():
            step = toon_eyes.looked(points, f"eyeLook{way}{mine}", side)
            assert np.allclose(np.linalg.norm(points + step, axis=1), 0.026), f"{way}: the globe leaves its place"
            assert sign * step[0][axis] > 0.3 * 0.026, f"{way}: the iris goes {step[0]}"
            assert np.linalg.norm(points + 0.5 * step, axis=1).min() > 0.95 * 0.026
            assert toon_eyes.looked(points, f"eyeLook{way}{other}", side) is None
        assert toon_eyes.looked(points, "faceEyeSpacing", side) is None


def test_the_map_of_the_eye():
    look, brown = toon_eyes.look_of("female"), np.array((0.32, 0.20, 0.16))
    radius = look["ball"] * UNIT
    size, turn = toon_eyes.MAP_PX, toon_eyes.IRIS_UV * toon_eyes.MAP_PX
    for side in (-1, 1):
        table = toon_eyes.eye_map(look, UNIT, radius, brown, side)
        assert table.shape == (size, size, 3) and table.min() >= 0 and table.max() <= 1
        at = lambda share, way: table[int(size / 2 + share * turn * np.sin(way)), int(size / 2 + share * turn * np.cos(way))]
        assert at(0, 0).max() < 0.05, "the pupil is black"
        iris, rim, white = (np.mean([at(share, way) for way in np.radians((-20, 200, 225, 270))], axis=0) for share in (0.75, 0.96, 1.25))
        assert iris[0] > 1.3 * iris[1] > 1.3 * iris[2] and 0.2 < iris[0] < 0.65, f"a brown iris: {iris}"
        assert rim.max() < 0.6 * iris.max() and white.min() > 0.7, f"a dark rim, then white: {rim} {white}"
        assert at(0.75, np.radians(270)).sum() > at(0.75, np.radians(20)).sum(), "lighter at its foot"
        light = table.min(axis=2) > 0.93
        light &= np.hypot(*(np.indices(light.shape) - size / 2)) < 0.9 * turn
        rows, columns = np.nonzero(light)
        assert 20 < len(rows) < 0.03 * np.pi * turn ** 2 and rows.mean() > size / 2 > columns.mean(), "one small light, up and on the same side in both eyes"
    old = np.full((64, 64, 4), 0.95)
    far = np.hypot(*(np.indices((64, 64)) - 31.5))
    old[far < 20, :3], old[far < 8, :3] = brown, 0.02
    assert np.allclose(toon_eyes.eye_colour(old), brown), "the colour of the iris is read off the map there was, not the white nor the pupil"
    assert np.allclose(toon_eyes.eye_colour(np.ones((8, 8, 4))), toon_eyes.eye_colour(None)), "a map with no iris gives the brown of the cast"
    card = np.zeros((16, 16, 4))
    card[4:9], card[4:9, :, 3] = (0.5, 0.4, 0.3, 1), 1
    assert np.allclose(toon_eyes.hair_colour(card), (0.5, 0.4, 0.3)) and toon_eyes.hair_colour(0 * card).max() < 0.5, "an eyebrow has the colour of its solid part"
    olive, grey = np.array((0.45, 0.38, 0.25)), np.full(3, 0.5)
    warm = toon_eyes.browner(olive)
    assert warm[0] == olive[0] and warm[2] == olive[2] and warm[1] < olive[1] and np.allclose(toon_eyes.browner(grey), grey), "olive turns to brown, grey stays grey"
    assert np.allclose(toon_eyes.brow_tone(grey, old=True), grey), "grey brows on an old face stay as light as they are"
    assert toon_eyes.brow_tone(grey).max() < 0.6 * max(grey) and toon_eyes.brow_tone(olive, old=True).max() < 0.6 * max(olive), "all others are drawn darker"


def test_the_lashes_stay_on_the_lid_through_a_blink():
    for kind in ("female", "male"):
        lids = EYES[kind, 1][0].lids
        states = [(toon_eyes.lash(lids, shut), lids.grid(shut)) for shut in ((0.0, 0.0), (1.0, 1.0))]
        rings, count = states[0][1].shape[:2]
        number = np.arange(rings * count).reshape(rings, count)
        on = np.roll(number, -1, axis=1)
        a, b, c, d = number[:-1].ravel(), on[:-1].ravel(), on[1:].ravel(), number[1:].ravel()
        faces = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
        for much in (0.0, 0.25, 0.5, 0.75, 1.0):
            line, grid = (first + much * (last - first) for first, last in zip(*states))
            spots = np.concatenate([(line[:, row] + line[:, row + 1]) / 2 for row in (1, 2)])
            skin = toon_eyes.Front(grid.reshape(-1, 3), faces).look(spots[:, :2])[2]
            under = (skin - spots[:, 2])[np.tile(np.arange(len(line)) > 4, 2)]
            assert under.max() < 0.003 * UNIT, f"{kind}, {much:.2f} shut: the skin of the lid covers the lashes by {1000 * under.max():.2f} mm"
        lower, top = states[1][0][:, 1, :2], states[1][0][:, 3, :2]
        along = np.gradient(lower, axis=0)
        over = (along[:, 0] * (top - lower)[:, 1] - along[:, 1] * (top - lower)[:, 0]) / np.linalg.norm(along, axis=1)
        assert over.min() > 0, f"{kind}: shut, the line folds over itself"
        assert over[2:].argmax() < 0.8 * len(over) and over[-1] < 0.4 * over.max(), "and it is thinnest at its end"


def test_the_eyebrows_and_the_lashes():
    for kind in KINDS:
        look = toon_eyes.look_of(kind)
        places, off, uv = toon_eyes.brow_plan(look, UNIT)
        tall = np.linalg.norm(places[:, -1] - places[:, 0], axis=1) / UNIT
        first, middle, last = tall[len(tall) // 4], tall[len(tall) // 2], tall[3 * len(tall) // 4]
        assert tall[-1] < 0.01 and last > 2 * tall[-1], f"{kind}: it ends in a point"
        assert first > middle > last if kind.startswith("female") else min(middle, last) > 0.8 * first, f"{kind}: hers goes thinner, his stays full, {np.round([first, middle, last], 3)}"
        assert (np.diff(places[:, 2, 0]) > 0).all() and (off > 0).all() and uv[..., 1].min() > 0.3 and uv.min() > 0 and uv.max() < 1, kind
        lid = toon_eyes.edge(look, UNIT, np.linspace(0, 1, 100), True)
        assert places[:, :, 1].min() > lid[:, 1].max() + 0.04 * UNIT, f"{kind}: the eyebrow is in the eye"
        # Nobody looks angry: the inner end is not the lowest place by much, and not far under the outer one.
        assert places[0, :, 1].mean() > places[-1, :, 1].mean() - 0.05 * UNIT, kind
    for kind, past in (("female", True), ("male", False)):
        found = EYES[kind, 1][0]
        line = toon_eyes.lash(found.lids)
        corner = found.lids.start[toon_eyes.COLUMNS[0]]
        assert (line[-1, :, 0].max() > corner[0] + 0.02 * UNIT) == past, f"{kind}: how far the line goes past the corner"
        thick = np.linalg.norm(line[:, 3] - line[:, 1], axis=1)
        assert thick[0] < 0.6 * thick.max() and thick[-1] < 0.35 * thick.max(), f"{kind}: drawn from a thin beginning to a point, {1000 * thick[[0, -1]]} of {1000 * thick.max():.2f} mm"
        assert np.linalg.norm(line[:, 1:], axis=2).min() > found.radius
    table = toon_eyes.brow_map((0.4, 0.3, 0.2), (0.07, 0.05, 0.04))
    assert np.allclose(table[2], (0.07, 0.05, 0.04)) and table[-5:].mean() > 0.2, "the lashes are painted along the foot of the map, the hairs over them"


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name, flush=True)
print("test_toon_eyes: ok")
