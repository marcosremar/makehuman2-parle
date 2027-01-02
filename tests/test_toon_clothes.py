"""The clothes of a person together (`tools/toon_clothes.py`), on the made-up person of `toon_dressed.py`: run with `python tests/test_toon_clothes.py` (numpy only).

The garments by themselves are tested in `test_toon_tops.py`, `test_toon_legs.py` and `test_toon_shoes.py`. Here is what must hold of all of them at once: a top goes in at
the waist and its hem rests on what is worn on the hips, no skin stands over the cloth and none in sight is moved, the map has no face turned over, what hangs on what is
sound, and who wears no top gets the rest."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_clothes  # noqa: E402
import toon_outfits  # noqa: E402
import toon_shoes  # noqa: E402
import toon_tailor  # noqa: E402
import toon_tops  # noqa: E402
from toon_dressed import dressed, made_up, person, reach, run_all, sewn, spun, struck, widths  # noqa: E402


def seen(cloth, name, but=()):
    """The faces of a piece on its map: twice their area, with a sign that tells which way round they lie. Those within 4 cm of a place in `but` are left out."""
    grid, uv = cloth.pieces[name].grid, cloth.pieces[name].uv
    a, b, c, d = uv[:-1, :-1], uv[:-1, 1:], uv[1:, 1:], uv[1:, :-1]
    area = lambda p, q, r: (q - p)[..., 0] * (r - p)[..., 1] - (q - p)[..., 1] * (r - p)[..., 0]
    there = np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]]).min(axis=0) >= 0
    for place in but:
        there &= np.linalg.norm(cloth.at[grid[:-1, :-1]] - place, axis=-1) > 0.04
    return np.concatenate([area(a, b, c)[there], area(a, c, d)[there]])


def test_the_two_sides_differ_only_by_their_folds():
    for sex in ("female", "male"):
        for part in dressed(sex)[1].values():
            cloth = part.cloth
            used = np.unique(np.concatenate([piece.grid[piece.grid >= 0] for piece in cloth.pieces.values()]))
            assert np.isfinite(cloth.at[used]).all()
            # (The deepest fold of a man's shirt sinks 12 mm, on the one side only; and the leaves of a collar worn open do not fall alike.)
            leaves = 0.022 if getattr(part, "how", {}).get("uneven") else 0.003
            for names, most in ((("front", "back", "left", "right"), 0.012 if sex == "female" else 0.016), (("band",), 0.003), (("collar",), leaves)):
                main = np.concatenate([cloth.pieces[name].grid[cloth.pieces[name].grid >= 0] for name in names if name in cloth.pieces] or [np.zeros(0, int)])
                if len(main):
                    assert np.abs(cloth.at[main] - cloth.at[cloth.twin[main]] * toon_tailor.FLIP).max() < most, (sex, names)


def test_the_map_has_no_face_turned_over():
    for sex in ("female", "male"):
        for part in dressed(sex)[1].values():
            # Deep under the arm the cloth is a crumple and a few faces may lie over each other; and one at either end of what is worn under a shirt, beside the neck.
            hole = getattr(part.cut, "hole", None)
            pit = [] if hole is None else [hole[hole[:, 2].argmin()] * (side, 1, 1) for side in (1, -1)]
            for name, piece in part.cloth.pieces.items():
                if name in part.cloth.hidden:
                    continue
                area = seen(part.cloth, name, pit)
                assert (area <= 0).sum() <= max(2, 0.003 * len(area)), (sex, name, int((area <= 0).sum()), len(area))
                at = part.sheet.uv(name)[piece.grid >= 0]
                assert at.min() >= 0 and at.max() <= 1
            assert part.sheet.colour.shape == (512, 512, 3) and np.isfinite(part.sheet.colour).all() and toon_tailor.SIZE == 1024
            bump = part.sheet.normal_map()
            assert np.isfinite(bump).all() and bump[..., 2].min() > 0.5


def test_what_an_apron_is_tied_over_stays_as_it_was_drawn_in():
    from types import SimpleNamespace
    import toon_clothes
    rows, columns = 24, 20
    height, across = np.meshgrid(np.linspace(0.70, 1.20, rows), np.linspace(-0.2, 0.2, columns), indexing="ij")
    # Drawn in at the third row, as a band does it.
    points = np.stack([across * np.where(np.arange(rows) == 6, 0.85, 1.0)[:, None], -0.1 + 0 * across, height], axis=-1).reshape(-1, 3)
    grid = np.arange(rows * columns).reshape(rows, columns)
    joints = {side + bone: np.array([0.3, 0.0, z]) for side in ("Left", "Right") for bone, z in (("Arm", 1.2), ("ForeArm", 0.9))}
    look = SimpleNamespace(bones=["Hips", "Spine", "LeftArm"], pit=1.25, joints=joints)

    def gone(**more):
        cloth = SimpleNamespace(at=points.copy(), pieces={"front": SimpleNamespace(grid=grid)}, **more)
        toon_clothes.off_the_arms(look, {"top": SimpleNamespace(cloth=cloth, follow=np.tile([1.0, 0.0, 0.0], (len(points), 1)), cut=None, how={})})
        return np.abs(cloth.at - points).max()

    assert gone() > 0.004, "the sides of a loose top are evened out"
    assert gone(apron=True) == 0, "but not of a shirt with an apron tied over it: the trousers came through"


def test_no_face_of_the_skin_beside_the_neckline_is_turned_over():
    """One point that went in far beyond those round it goes as they do; a dress on straps, without a neckline, is left as it is."""
    wide = np.arange(7) * 0.01
    points = np.array([(x, y, 0.0) for y in wide for x in wide])
    corner = np.array([(row * 7 + k) for row in range(6) for k in range(6)])
    faces = np.concatenate([np.stack([corner, corner + 1, corner + 8], axis=1), np.stack([corner, corner + 8, corner + 7], axis=1)])
    look = SimpleNamespace(skin=SimpleNamespace(points=points, triangles=faces))
    step = np.tile([0.0, 0.0, -0.01], (49, 1))
    step[24] = 0.035, 0.0, -0.01
    top = SimpleNamespace(cloth=SimpleNamespace(at=points), cut=SimpleNamespace(neck=np.arange(7)))
    assert np.allclose(toon_clothes.none_turned_over(look, top, step), [0.0, 0.0, -0.01])
    top.cut.neck = None
    assert (toon_clothes.none_turned_over(look, top, step) == step).all()


def test_a_mans_top_falls_straight_from_the_chest():
    look, made = dressed("male")
    top, cut, legs = made["top"].cloth, made["top"].cut, made["bottom"].cloth
    new, _ = widths(look, top, cut)
    chest = new[len(new) // 2:].max()
    # (Over hips that are wider than the chest, as those of the made-up man, the hem has to go out: how far is reckoned below.)
    assert min(new.min(), new[0]) > 0.93 * chest, (new.min() / chest, new[0] / chest, "not drawn in at the waist like a skin")
    assert np.abs(np.diff(new)).max() < 0.008, (np.abs(np.diff(new)).max(), "and no step on the way down")
    assert max(np.ptp(top.at[grid[0]][:, 2]) for grid in (cut.front, cut.back)) < 0.006
    step = reach(top.at, top.triangles("front", "back", "hem"), cut.hem + 0.004) - reach(legs.at, legs.triangles("left", "right"), cut.hem - 0.004)
    assert -0.003 < step.min() and step.max() < 0.045, (step, "the hem hangs free of the hips, and nothing comes out under it")


def test_a_womans_top_goes_in_at_the_waist_and_out_over_the_hips():
    for sex, most in (("female", 1.065),):
        look, made = dressed(sex)
        top, cut, legs = made["top"].cloth, made["top"].cut, made["bottom"].cloth
        new, old = widths(look, top, cut)
        waist = int(new.argmin())
        assert 0.94 < new.min() / old.min() < most, (sex, new.min() / old.min(), "as narrow as the body, and no corset")
        assert new[waist] < 0.95 * new[0] and new[waist] < new[-1], (sex, "a waist, not a box")
        back = [(line - np.minimum.accumulate(line)).max() for line in (new[:waist + 1], new[waist:][::-1])]
        assert max(back) < 0.006, (sex, back, "one line from under the arm in to the waist and out to the hem, but for the start of a fold")
        # The hem lies level on the hips: there is no step from it to what is worn there, and it does not stand off like a skirt.
        assert max(np.ptp(top.at[grid[0]][:, 2]) for grid in (cut.front, cut.back)) < 0.006
        step = reach(top.at, top.triangles("front", "back", "hem"), cut.hem + 0.004) - reach(legs.at, legs.triangles("left", "right"), cut.hem - 0.004)
        # (The two rounds lie 8 mm apart on hips that grow wider; at one height the step is 3 to 4 mm.)
        assert -0.003 < step.min() and step.max() < 0.007, (sex, step)


def test_no_skin_stands_over_the_cloth():
    for sex in ("female", "male"):
        look, made = dressed(sex)
        step = toon_tailor.tucked(toon_clothes.covering(made), look.skin, gives=toon_tops.under_the_neckline(look, made["top"].cut, made["top"].how))
        skin = look.skin.points + step
        for points, triangles, edge, *_ in toon_clothes.covering(made):
            surface_ = SimpleNamespace(points=points, triangles=triangles)
            normals = toon_tailor.normals_of(points, triangles)
            triangle, shares, place = toon_tailor.near(skin, surface_, 12)
            normal = toon_tailor.unit((shares[:, :, None] * normals[triangles[triangle]]).sum(axis=1))
            gap = skin - place
            over = toon_tailor.dot(gap, normal)
            beside = np.linalg.norm(gap - over[:, None] * normal, axis=1)
            inside = np.sqrt(((skin[:, None] - edge[None, ::3]) ** 2).sum(axis=2)).min(axis=1) > 0.025
            bad = (over > 0.0005) & (over < 0.02) & (beside < 0.001) & inside
            assert bad.sum() <= 0.01 * len(skin), (sex, int(bad.sum()))


def test_covered_skin_goes_in_and_the_rest_stays():
    look, made = dressed("female")
    step = toon_tailor.tucked(toon_clothes.covering(made), look.skin)
    moved = np.linalg.norm(step, axis=1) > 1e-6
    assert moved.any() and np.linalg.norm(step, axis=1).max() < 0.0145
    assert (toon_tailor.dot(step[moved], look.skin.normals[moved]) < 0).all()
    face = look.skin.points[:, 2] > 1.49
    knee = (look.skin.points[:, 2] < 0.5)
    assert not moved[face | knee].any()


def test_no_skin_in_sight_is_moved():
    for sex in ("female", "male"):
        look, made = dressed(sex)
        cut, how = made["top"].cut, made["top"].how
        step = toon_tailor.tucked(toon_clothes.covering(made), look.skin, gives=toon_tops.under_the_neckline(look, cut, how))
        neck = (np.abs(look.skin.points[:, 0]) < 0.12) & (cut.collar.height(look.skin.points) > how["band_up"] + how["band"] + 0.001)
        assert neck.sum() > 20 and np.linalg.norm(step[neck], axis=1).max() < 1e-4, sex


def test_what_hangs_on_what():
    for sex in ("female", "male"):
        look, made = dressed(sex)
        for kind, part in made.items():
            follow = toon_tailor.follows(part.cloth, look, kind)
            points, faces, uv, weights = toon_tailor.mesh_of(part.cloth, part.sheet, follow)
            assert np.allclose(weights.sum(axis=1), 1) and (weights >= 0).all() and ((weights > 0).sum(axis=1) <= 4).all()
            assert len(points) == len(uv) == len(weights) and max(map(max, faces)) == len(points) - 1 and {len(face) for face in faces} <= {3, 4}
            left, right = look.bones.index("LeftUpLeg"), look.bones.index("RightUpLeg")
            assert (weights[points[:, 0] > 0.06][:, right] < 0.2).all() and (weights[points[:, 0] < -0.06][:, left] < 0.2).all()
            count = len(toon_tailor.in_triangles(faces))
            assert count < (4300 if sex == "female" else 6200), (sex, kind, count)


def test_trousers_keep_inside_of_a_shirt_on_both_sides():
    look, made = sewn("male")
    (top, cut), low = (made["top"].cloth, made["top"].cut), made["bottom"].cloth
    shirt = SimpleNamespace(points=top.at, triangles=top.triangles("front", "back"), part=None)
    waist = np.unique(np.concatenate([low.pieces[name].grid.ravel() for name in ("left", "right")]))
    waist = low.at[waist[waist >= 0]]
    waist = waist[waist[:, 2] > cut.hem + 0.006]
    assert (waist[:, 0] < -0.02).sum() > 8 and (waist[:, 0] > 0.02).sum() > 8
    around = toon_tailor.rounds(shirt, cut.body.origin, cut.body.axes, np.unique(waist[:, 2].round(3)))
    far = np.linalg.norm((waist - cut.body.origin)[:, :2], axis=1)
    room = toon_tailor.Rounds(cut.body.origin, cut.body.axes, np.unique(waist[:, 2].round(3)), toon_tailor.filled(around)).far(waist[:, 2], cut.body.angle(waist)) - far
    assert room.min() > 0.0015, (room.min(), waist[room.argmin()], "the folds of a shirt are not the same on both sides, and the trousers came out through the deeper one")


def test_a_hem_goes_as_the_trousers_under_it():
    look, made = sewn("male")
    ways = toon_clothes.goings(look, {word: (part.cloth, part.cut, part.how) for word, part in made.items()})
    top, low = made["top"].cloth, made["bottom"].cloth
    on = np.unique(np.concatenate([made["top"].cut.front[0], made["top"].cut.back[0]]))
    triangles = low.triangles()
    triangle, shares, place = toon_tailor.near(top.at[on], SimpleNamespace(points=low.at, triangles=triangles), 12)
    close = np.linalg.norm(top.at[on] - place, axis=1) < 0.014
    assert close.sum() > 20, (int(close.sum()), "the hem of a man's shirt hangs right over his trousers")
    under = (shares[:, :, None] * ways["bottom"][triangles[triangle]]).sum(axis=1)
    apart = np.abs(ways["top"][on] - under)[close].max()
    assert apart < 0.06, (apart, "where the hips tip one of them comes through the other")
    high = top.at[:, 2] > look.pit
    assert np.allclose(ways["top"][high], toon_tailor.follows(top, look, "top")[high]), "the rest of the top keeps its own"


def test_the_middle_of_some_turns():
    # Whichever way round their quaternions are written.
    half = lambda angle: np.array([np.cos(np.radians(angle / 2)), 0, np.sin(np.radians(angle / 2)), 0])
    assert np.allclose(toon_clothes.mean_turn([half(10), -half(30)]), spun(20))


def test_the_ring_of_an_old_collar():
    around, neck = np.linspace(-np.pi, np.pi, 24, endpoint=False), np.array([0, -0.01, 1.35])
    points = np.array([[far * np.sin(turn), -0.02 - far * np.cos(turn), z] for z, far in ((1.35, 0.07), (1.30, 0.12), (1.20, 0.16), (1.05, 0.16), (0.90, 0.17)) for turn in around])
    number = np.arange(len(points)).reshape(5, 24)
    corners = np.stack([number[:-1], np.roll(number, -1, 1)[:-1], np.roll(number, -1, 1)[1:], number[1:]], axis=-1)
    top = lambda faces: SimpleNamespace(points=points, triangles=np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]))
    # A neck 11 cm wide, its middle 15 mm before its joint.
    tube = np.array([[0.055 * np.sin(turn), -0.025 - 0.055 * np.cos(turn), z] for z in (1.25, 1.32, 1.38, 1.45) for turn in around])
    skin = SimpleNamespace(points=tube, triangles=top(corners[:3].reshape(-1, 4)).triangles)
    look = lambda faces: SimpleNamespace(joints={"Neck": neck}, top=top(faces), skin=skin)
    whole = toon_clothes.collar_of(look(corners.reshape(-1, 4)))
    assert len(whole) == 24 and np.allclose(whole[:, 2], 1.35), "a pullover has it"
    # Open down the front it has one edge, that goes round the hem too; and here also a hole, nearer to the neck than the middle of that.
    some = np.ones((4, 24), bool)
    some[:, 12], some[1, 5] = False, False
    assert toon_clothes.collar_of(look(corners[some])) is None
    way = toon_clothes.neckline_of(look(corners[some])) - (0, -0.025, 1.35)
    turn = np.sort(np.arctan2(way[:, 0], -way[:, 1]))
    assert np.diff(turn).max() < 0.5 and np.abs(np.linalg.norm(way[:, :2], axis=1) - 0.063).max() < 0.002, "a ring on the skin of the neck, wherever its joint is"
    ahead, behind = way[way[:, 1].argmin(), 2], way[way[:, 1].argmax(), 2]
    assert -0.035 < ahead < -0.020 and 0 < behind < 0.012, "low in front, and behind no higher up the neck than a collar is sewn on"


def test_a_chin_before_a_short_neck_is_no_neck():
    around = np.linspace(-np.pi, np.pi, 24, endpoint=False)

    def tube(far, ahead, low, high):
        """An upright tube (n x 3, faces), `ahead` metres before the joint."""
        rows = np.linspace(low, high, 6)
        points = np.array([[far * np.sin(turn), -ahead - far * np.cos(turn), z] for z in rows for turn in around])
        number = np.arange(len(points)).reshape(6, 24)
        corners = np.stack([number[:-1], np.roll(number, -1, 1)[:-1], np.roll(number, -1, 1)[1:], number[1:]], axis=-1).reshape(-1, 4)
        return points, np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]])

    def look(chin):
        (one, faces), (two, more) = tube(0.055, 0.0, 1.20, 1.50), tube(0.035, 0.085, chin, 1.50)
        # Under the chin there is a neck all round; before it, where a ray goes into the chin, the skin is open as it is under a jaw.
        gone, front = (one[faces][:, :, 2].mean(axis=1) > chin) & (one[faces][:, :, 1].mean(axis=1) < -0.036), two[more][:, :, 1].mean(axis=1) < -0.085
        return SimpleNamespace(joints={"Neck": np.array([0, 0, 1.35])}, skin=SimpleNamespace(points=np.concatenate([one, two]), triangles=np.concatenate([faces[~gone], more[front] + len(one)])))

    long, short = look(1.42), look(1.29)
    rings = [toon_clothes.neckline_of(some) for some in (long, short)]
    assert not hasattr(long, "low_chin") and short.low_chin, "only who has one so low is told to"
    for ring in rings:
        step = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1)
        assert np.linalg.norm(ring[:, :2], axis=1).max() < 0.075 and step.max() < 1.8 * np.median(step), "and the ring goes round the neck all the same, in even steps"
    middle = toon_tops.neck_rounds(short, rings[1]).origin
    assert abs(middle[1]) < 0.012, "so does what stands on the neck"


def test_who_goes_without_a_garment():
    # A man on the beach, a woman in a dress would have no `bottom`: what the outfit does not name is not made, and nothing asks for it.
    look = person("male")
    look.top, look.name = None, "nobody"
    look = toon_clothes.prepared(look)
    toon_outfits.OUTFITS["nobody"] = {word: garment for word, garment in toon_outfits.OUTFITS["carlos"].items() if word != "top"}
    try:
        made = toon_clothes.cut_and_painted(look, 256)
        assert list(made) == ["bottom"] and np.isfinite(made["bottom"].cloth.at).all() and np.isfinite(made["bottom"].sheet.colour).all()
        assert len(toon_clothes.covering(made)) == 1 and toon_tailor.tucked(toon_clothes.covering(made), look.skin).shape == look.skin.points.shape
        toon_outfits.OUTFITS["nobody"] = {"shoes": toon_outfits.OUTFITS["carlos"]["shoes"]}
        look.bottom = None
        assert toon_clothes.cut_and_painted(toon_clothes.prepared(look), 256) == {}
        assert not toon_tailor.tucked(toon_clothes.covering({}), look.skin).any()
        shoe = toon_shoes.shod(look, toon_outfits.OUTFITS["nobody"]["shoes"])
        assert np.isfinite(shoe.cloth.at).all() and np.isfinite(shoe.sheet.colour).all()
    finally:
        del toon_outfits.OUTFITS["nobody"]


def test_the_torn_edge_is_closed_and_the_mouth_is_not():
    # The mouth is an open edge of the skin as well, and lies within reach of the joint of the neck: on the cast its corners were sewn up with the notches under the collar.
    keep, toon_clothes.prepared = toon_clothes.prepared, lambda look: look
    try:
        look, whole = made_up("female"), made_up("female")
    finally:
        toon_clothes.prepared = keep
    skin, lips = look.skin, np.array([0.0, -0.10, 1.53])
    middle = skin.points[skin.triangles].mean(axis=1)
    skin.triangles = skin.triangles[(np.abs(middle[:, 0]) > 0.030) | (np.abs(middle[:, 2] - lips[2]) > 0.014) | (middle[:, 1] > -0.03)]
    around = np.linalg.norm(skin.points - look.joints["Neck"], axis=1) < 1.2 * np.linalg.norm(look.joints["LeftArm"] - look.joints["Neck"])
    all_ = toon_tailor.notches_filled(skin, around)
    assert (skin.points[all_].mean(axis=1)[:, 2] > 1.49).any(), "with no more asked than how near it is the mouth would be closed"
    edge = lambda skin_: next(ring for ring in toon_tailor.open_rings(skin_) if np.linalg.norm(ring.mean(axis=0) - lips) < 0.04)
    was = len(edge(skin))
    look, whole = toon_clothes.prepared(look), toon_clothes.prepared(whole)
    assert len(edge(look.skin)) == was
    assert len(look.mend) and (np.sort(look.mend, axis=1) == np.sort(whole.mend, axis=1)).all(), "under the old top the same notches are closed as on who has no mouth"
    assert (look.skin.points[look.mend][:, :, 2] < look.joints["Neck"][2] + 0.03).all()


def test_an_old_top_without_sleeves():
    # Nothing is sewn to its trunk, so nothing says there where the armpit is: it comes from the body, and is where that of a top with sleeves is.
    look, sleeved = person("male", bare=True), person("male")
    assert not (look.top.part > 0).any() and (sleeved.top.part > 0).any()
    assert abs(look.pit - sleeved.pit) < 0.025, (look.pit, sleeved.pit)
    assert np.linalg.norm(look.collar.mean(axis=0) - look.joints["Neck"]) < 0.05
    # No skin there either, as under the old clothes, or no top beside it: the other says it, and if nothing does, the length of the arm.
    skin, top = look.skin, look.top
    for missing in ("skin", "top"):
        surface_ = getattr(look, missing)
        near_ = np.linalg.norm(surface_.points[surface_.triangles].mean(axis=1) * (1, 0, 1) - look.joints["LeftArm"] * (1, 0, 1), axis=1) < 0.13
        setattr(look, missing, SimpleNamespace(**{**vars(surface_), "triangles": surface_.triangles[~near_]}))
        assert look.joints["LeftArm"][2] - 0.13 < toon_clothes.armpit(look) < look.joints["LeftArm"][2] - 0.03, missing
        look.skin, look.top = skin, top
    # An outfit of shoes alone asks for nothing more.
    look.name = "nobody"
    toon_outfits.OUTFITS["nobody"] = {"shoes": toon_outfits.OUTFITS["carlos"]["shoes"]}
    try:
        assert toon_clothes.cut_and_painted(look, 256) == {}
    finally:
        del toon_outfits.OUTFITS["nobody"]


def test_a_hem_between_the_legs_goes_with_both():
    bones, across = ["Hips", "LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg"], np.linspace(-0.15, 0.15, 61)
    follow = np.zeros((61, 5))
    follow[:, 0], follow[across >= 0, 1], follow[across < 0, 3] = 0.4, 0.6, 0.6
    out = toon_clothes.on_both_legs(np.stack([across, 0 * across, 0 * across + 0.8], axis=1), follow, bones, 0.09)
    assert np.allclose(out.sum(axis=1), 1) and np.allclose(out[:, 0], 0.4)
    assert abs(out[30, 1] - 0.3) < 0.01 and np.abs(np.diff(out[:, 1])).max() < 0.06, "it broke in two there"
    assert np.allclose(out[np.abs(across) > 0.09], follow[np.abs(across) > 0.09])


def test_the_fork_lies_between_the_hips_and_the_knees():
    for sex in ("female", "male"):
        look = person(sex, whole=True)
        assert look.joints["LeftLeg"][2] + 0.05 < toon_clothes.fork_of(look) < look.joints["LeftUpLeg"][2] + 0.04, (sex, toon_clothes.fork_of(look))


def turned(axis, degrees):
    """The matrix of a turn about an axis."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def stout_in_a_tee():
    """A stout man in a plain tee, the skin of whose arms goes with them alone as on the people of Rio: the look and what is made for him."""
    look = person("male", whole=True, stout=0.045)
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    # The skin of an arm goes with the arm alone, as on the people of Rio.
    beyond = np.abs(look.skin.points[:, 0]) - 0.19
    for side, sign in (("Left", 1), ("Right", -1)):
        here = (beyond > 0) & (look.skin.points[:, 0] * sign > 0) & (look.skin.points[:, 2] > 1.05)
        much = toon_tailor.eased(beyond[here] / 0.010)[:, None]
        arm = look.skin.weights[here] * [bone in (side + "ForeArm", side + "Hand") for bone in look.bones]
        arm[:, look.bones.index(side + "Arm")] = 1 - arm.sum(axis=1)
        look.skin.weights[here] = (1 - much) * look.skin.weights[here] + much * arm
    toon_outfits.OUTFITS["nobody"] = {"top": dict(kind="tee", pattern="plain", colours=dict(cloth=(200, 60, 60), trim=(240, 240, 240)))}
    try:
        made = toon_clothes.hung_on(look)
    finally:
        del toon_outfits.OUTFITS["nobody"]
    return look, made


def test_no_skin_comes_through_a_tee_as_the_arms_go_up():
    """Whoever waved or cheered had flakes of skin on the front of the T-shirt, before the armpits. Asked all over the faces, not at their corners alone: they are larger than the folds."""
    look, made = stout_in_a_tee()
    skin, top, before = look.skin, made["top"], toon_clothes.drawn_in(look, made)
    ways = toon_clothes.as_the_cloth(look, made, before)
    step = toon_clothes.to_the_joints(look, made, before, ways)
    middle = skin.points[skin.triangles].mean(axis=1)
    beside = np.min([np.linalg.norm(middle - look.joints[side + "Arm"], axis=1) for side in ("Left", "Right")], axis=0) < 0.14
    faces = skin.triangles[beside & (middle[:, 2] < 1.26) & (np.linalg.norm(step, axis=1) > 0.004)[skin.triangles].all(axis=1)]
    assert len(faces) > 500
    within = np.array([(a, b, 3 - a - b) for a in range(4) for b in range(4 - a)]) / 3
    all_over = lambda values: np.einsum("sk,tkx->tsx", within, values[faces]).reshape(-1, 3)
    for aside, ahead, shoulder in ((0, 0, 0), (60, 0, 10), (100, 0, 20), (70, 60, 20)):
        look.turns = {}
        for side, sign in (("Left", 1), ("Right", -1)):
            look.turns[side + "Shoulder"] = turned((0, 1, 0), -sign * shoulder)
            look.turns[side + "Arm"] = turned((0, 0, 1), -sign * ahead) @ turned((0, 1, 0), -sign * aside)
        posed = lambda points, weights: toon_tailor.standing(points, weights, look)
        cloth = posed(top.cloth.at, top.follow)[top.cloth.triangles("front", "back", "left", "right")]
        points, out = all_over(posed(skin.points + step, ways)), toon_tailor.unit(all_over(toon_tailor.normals_of(posed(skin.points, ways), skin.triangles, toon_tailor.places_of(skin.points))))
        some = np.flatnonzero(struck(points, -out, cloth, 0.0005, 0.030))
        some = some[~struck(points[some], out[some], cloth, 0.0, 0.060)]
        assert not len(some), (aside, ahead, len(some), "places of the skin before the cloth", points[some[:3]].round(3))
    # What is over the joints, beside an open edge or an arm in sight stays, and what goes mostly with the trunk goes in by little, straight to the middle.
    gone = step - before
    moved, arm = np.linalg.norm(gone, axis=1) > 1e-6, ways[:, ["Arm" in bone or "Hand" in bone for bone in look.bones]].sum(axis=1)
    rims = top.cloth.at[np.concatenate([top.cut.neck, top.cut.front[0], top.cut.back[0], *(top.cloth.pieces[name].grid[0] for name in ("left", "right"))])]
    trunk = moved & (arm < 0.44)
    assert moved.sum() > 50 and arm[moved].max() < 1 - 1e-6 and (skin.points + before)[moved, 2].max() < look.joints["LeftArm"][2] + 0.031
    assert np.linalg.norm(skin.points[moved][:, None] - rims[None], axis=2).min() > 0.014
    assert trunk.any() and np.abs(gone[trunk, 1:]).max() < 1e-9 and (gone[trunk, 0] * skin.points[trunk, 0]).max() <= 0 and np.abs(gone[trunk, 0]).max() <= 0.0201
    # Nor does the step after it take what goes with the trunk farther: by 50 mm up into the armhole it lay in the fold, and came out of it as the arms went ahead.
    last = toon_clothes.folded_in(look, top, step, ways)
    assert np.abs(last - step)[arm < 0.44].max() == 0


def test_no_skin_comes_out_of_a_short_sleeve_however_the_arm_goes():
    """Under the arm a sleeve is hardly longer than its hem is wide, and the skin goes across that in one large face: as an arm hung back or went up, that face stood out over the trim or in the
    armpit of a tee. Asked all over the faces, by whether they are in the tee shut at its four openings."""
    look, made = stout_in_a_tee()
    skin, top, step = look.skin, made["top"], toon_clothes.drawn_in(look, made)
    ways = toon_clothes.as_the_cloth(look, made, step)
    before = toon_clothes.folded_in(look, top, toon_clothes.to_the_joints(look, made, step, ways), ways)
    after = toon_clothes.inside_in_every_pose(look, top, before, ways)
    faces = top.cloth.triangles("front", "back", "left", "right")
    openings = toon_clothes.closed_up(faces)
    assert len(openings) == 4
    hems = top.cloth.at[np.concatenate([top.cloth.pieces[name].grid[0] for name in ("left", "right")])]
    middle = skin.points[skin.triangles].mean(axis=1)
    beside = np.min([np.linalg.norm(middle - look.joints[side + "Arm"], axis=1) for side in ("Left", "Right")], axis=0) < 0.13
    some = skin.triangles[beside & (np.linalg.norm(middle[:, None] - hems[None], axis=2).min(axis=1) > 0.015)]
    some = some[toon_clothes.inside_the_sleeves(look, top, some[:, 0], room=0.010)]
    within = np.array([(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]) / 4

    def out(step):
        """How many places of the skin are out of the tee, over all the ways an arm goes."""
        found = 0
        for pose in toon_clothes.arms_gone(look):
            (turn, shift), (cloth_turn, cloth_shift) = pose(ways), pose(top.follow)
            here = np.einsum("nij,nj->ni", turn, skin.points + step) + shift
            sheet = SimpleNamespace(points=np.einsum("nij,nj->ni", cloth_turn, top.cloth.at) + cloth_shift, triangles=faces)
            found += toon_clothes.outside_of(np.einsum("sk,tkx->tsx", within, here[some]).reshape(-1, 3), sheet, openings).sum()
        return found
    was, now = out(before), out(after)
    assert was > 20 and now <= 0.1 * was, (was, now)
    # Nothing that is in sight has moved, nor the head, and nothing by more than four centimetres.
    moved = np.linalg.norm(after - before, axis=1)
    beyond = ~toon_clothes.inside_the_sleeves(look, top, np.arange(len(skin.points)), room=-0.010)
    assert moved.max() <= 0.0401 and moved[beyond].max() == 0 and moved[skin.weights[:, look.bones.index("Head")] > 0.05].max() == 0


def test_the_arms_of_who_walks_are_asked_too():
    """Behind the trunk an arm turns in by seventy degrees and more; asked with 45 alone, a hole with skin in it stood open before the armpit of a stout woman at every step. (Measured on her two walks: way, turn.)"""
    for way, twist in (((0.51, -0.36, -0.78), 70), ((0.40, -0.48, -0.78), 71), ((0.43, -0.42, -0.80), 67), ((0.44, -0.42, -0.79), 82)):
        close = [np.degrees(np.arccos(np.clip(toon_tailor.unit(np.array([go[:3]]))[0] @ toon_tailor.unit(np.array([way]))[0], -1, 1))) < 8 and abs(go[3] - twist) <= 8 for go in toon_clothes.ARMS_GO]
        assert any(close), (way, twist)


def test_an_arm_goes_where_it_is_told():
    """Ahead is ahead and up is up on both sides, the arm stays as long as it is, and the helper in the shoulder turns half as far."""
    look = person("female", whole=True)
    one = np.eye(len(look.bones))
    (turn, shift) = toon_clothes.arms_gone(look, ((0.42, 0.91, 0.0, 25, 0, 0),))[1](one)
    for side, sign in (("Left", 1), ("Right", -1)):
        arm, joint, elbow = look.bones.index(side + "Arm"), look.joints[side + "Arm"], look.joints[side + "ForeArm"]
        way = turn[arm] @ (elbow - joint)
        assert np.allclose(toon_tailor.unit(way[None])[0], toon_tailor.unit(np.array([[sign * 0.42, -0.91, 0.0]]))[0]) and np.allclose(turn[arm] @ joint + shift[arm], turn[look.bones.index(side + "Shoulder")] @ joint + shift[look.bones.index(side + "Shoulder")])
    half = toon_clothes.half_of(turned((0, 0, 1), 80))
    assert np.allclose(half, turned((0, 0, 1), 40)) and np.allclose(toon_clothes.about((0, 0, 1), 40), half)


def test_a_sleeve_beside_a_belt_goes_with_the_arm():
    """The elbow of short arms hangs as low as the belt a jersey is tucked in under: everything of the jersey as low as that went with the belt, and both sleeves stood out like wings from there down."""
    from toon_wardrobe import layer, skirt
    from toon_city import tucked
    look = person("female", whole=True)
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    top, below = tucked(layer("long_tee", (240, 240, 235)), skirt((30, 42, 78)))
    toon_outfits.OUTFITS["nobody"] = {"top": top, "bottom": below}
    try:
        made = toon_clothes.hung_on(look)
    finally:
        del toon_outfits.OUTFITS["nobody"]
    cloth, belt = made["top"].cloth, made["bottom"].cloth.pieces["band"].grid
    high = made["bottom"].cloth.at[np.unique(belt[belt >= 0])][:, 2].max()
    arm = made["top"].follow[:, ["Arm" in bone or "Hand" in bone or "Helper" in bone for bone in look.bones]].sum(axis=1)
    for name in ("left", "right"):
        rows = cloth.pieces[name].grid
        low = np.flatnonzero((cloth.at[rows][..., 2] < high + 0.03).all(axis=1))
        assert len(low) >= 2 and arm[rows[low]].min() > 0.95, (name, len(low), arm[rows[low]].min())
        # And its rings are as far from each other as elsewhere: none of it was drawn in under the belt.
        assert np.ptp(cloth.at[rows[low]].mean(axis=1), axis=0).max() > 0.6 * (high - cloth.at[rows[0]][:, 2].mean())


def test_the_rows_of_a_sleeve_keep_their_order_under_the_arm():
    turn, along = np.linspace(0, 2 * np.pi, 13)[:-1], np.array([0.0, 0.05, 0.08, 0.10, 0.11, 0.115, 0.108, 0.12])
    at = np.stack([np.stack([np.full(12, x), 0.05 * np.cos(turn), 0.05 * np.sin(turn)], axis=1) for x in along])
    grid = np.arange(96).reshape(8, 12)
    grid = np.concatenate([grid, grid[:, :1]], axis=1)
    cloth = SimpleNamespace(at=at.reshape(-1, 3).copy(), pieces={"left": SimpleNamespace(grid=grid)})
    toon_tops.straight_under_the_arm(cloth)
    assert (np.diff(cloth.at[grid][..., 0], axis=0) > 0.002).all() and np.allclose(cloth.at[grid[[0, 1, 2, 3, 7], :-1]], at[[0, 1, 2, 3, 7]])


def test_trousers_end_inside_a_rubber_boot_whatever_the_height():
    """The end of the leg is a share of the height: told in metres it was over the rim on who is taller than a metre, and the leg was bare between. In a heavy boot of the street the trousers hang over it."""
    plain = dict(pattern="plain", colours=dict(cloth=(80, 110, 160)))
    for tall in (1.0, 1.25):
        ends = {}
        for kind in ("wellingtons", "boots"):
            look = person("male", whole=True)
            look.skin.points = look.skin.points * tall
            look.joints = {name: np.asarray(at) * tall for name, at in look.joints.items()}
            look.name = "nobody"
            toon_outfits.OUTFITS["nobody"] = dict(bottom=dict(plain, kind="trousers"), shoes=dict(kind=kind, colours=dict(shoe=(60, 40, 30))))
            legs, boot = toon_clothes.cut_all(look)["bottom"][0], toon_shoes.shod(look, toon_outfits.OUTFITS["nobody"]["shoes"])
            ends[kind], rim = legs.at[np.unique(legs.triangles()), 2].min(), boot.cloth.at[np.unique(boot.cloth.pieces["sock"].grid), 2].max()
            foot = look.joints["LeftFoot"][2]
            if kind == "wellingtons":
                assert foot < ends[kind] < rim - 0.03 * tall, (tall, ends[kind], rim)
            else:
                assert ends[kind] < foot, (tall, ends[kind], foot)


def test_a_shirt_over_a_belly_bends_softly_as_the_back_tips():
    """From the lap up the front of a shirt got all its share of the back within three centimetres, a foot ahead of the joints: as a movement tipped them it was pushed together there, and a stripe had a ragged edge."""
    look = person("male", whole=True, stout=0.045)
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    toon_outfits.OUTFITS["nobody"] = {"top": dict(kind="tee", pattern="plain", colours=dict(cloth=(200, 60, 60), trim=(240, 240, 240))),
                                      "bottom": dict(kind="trousers", pattern="plain", colours=dict(cloth=(120, 120, 80)))}
    try:
        top = toon_clothes.hung_on(look)["top"]
    finally:
        del toon_outfits.OUTFITS["nobody"]
    grid = top.cut.front
    some = grid[:, np.abs(top.cloth.at[grid[0], 0]) < 0.10]
    some = some[top.cloth.at[some[:, 0], 2] < look.pit]
    back = top.follow[:, [bone in ("Spine", "Spine1", "Spine2") for bone in look.bones]].sum(axis=1)[some]
    steep = np.abs(np.diff(back, axis=0)) / np.linalg.norm(np.diff(top.cloth.at[some], axis=0), axis=2)
    assert back[0].max() < 0.02 and back[-1].min() > 0.5, "the hem goes with the hips, the chest with the back"
    assert steep.max() < 9.5, ("changes of the share in a metre", steep.max())


def test_the_hem_lies_on_the_lap_of_who_sits():
    """It went with the skin under it, at the sides with the thighs and in the middle with the hips: on who sat it sank between the legs in a point, and at a step it stood in an arch over the thigh ahead."""
    look = person("male", whole=True)
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    toon_outfits.OUTFITS["nobody"] = {"top": dict(kind="tee", pattern="plain", colours=dict(cloth=(200, 60, 60), trim=(240, 240, 240))),
                                      "bottom": dict(kind="trousers", pattern="plain", colours=dict(cloth=(120, 120, 80)))}
    hang, gone = toon_tops.on_the_lap, []

    def watched(cloth, m, how, follow, *others):
        before = toon_tops.at_ease(cloth.at, follow, look)
        own = hang(cloth, m, how, follow, *others)
        gone.append(np.nanmax(np.abs(toon_tops.at_ease(cloth.at, own, look) - before), axis=0))
        return own

    toon_tops.on_the_lap = watched
    try:
        made = toon_clothes.hung_on(look)
    finally:
        toon_tops.on_the_lap = hang
        del toon_outfits.OUTFITS["nobody"]
    # Who just stands looks as before: drawn in with the shins as the legs come together, the cloth let the shorts through at the side.
    # (Up and down by 3 mm: the hem is to be level with the legs turned as one as well.)
    assert len(gone) == 1 and gone[0][:2].max() < 0.0005 and gone[0][2] < 0.003, gone
    top, legs = made["top"], made["bottom"]
    hem, hip = top.cut.front[0], look.joints["LeftUpLeg"]
    hem = hem[np.abs(top.cloth.at[hem, 0]) < 1.1 * abs(hip[0])]

    def posed(part, left, right):
        """With the thighs turned up by so many degrees and the shins hanging from the knees."""
        out, rest = np.zeros_like(part.cloth.at), np.ones(len(part.cloth.at))
        for side, degrees in (("Left", left), ("Right", right)):
            c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
            about, pivot = np.array([(1, 0, 0), (0, c, s), (0, -s, c)]), look.joints[side + "UpLeg"]
            knee = look.joints[side + "Leg"]
            for number, bone in enumerate(look.bones):
                if bone.startswith(side) and any(word in bone for word in ("Leg", "Foot", "Toe")):
                    share = part.follow[:, number]
                    out += share[:, None] * (pivot + (part.cloth.at - pivot) @ about.T if bone == side + "UpLeg" else part.cloth.at + pivot + about @ (knee - pivot) - knee)
                    rest -= share
        return out + rest[:, None] * part.cloth.at

    for degrees in (60, 75, 82):
        at, under = posed(top, degrees, degrees)[hem], posed(legs, degrees, degrees)
        # One soft line over both thighs, that sags but little between them, out on the lap, and over the trousers, not behind them.
        middle, thighs = np.abs(at[:, 0]) < 0.25 * abs(hip[0]), np.abs(np.abs(at[:, 0]) - abs(hip[0])) < 0.015
        sag = at[thighs, 2].mean() - at[middle, 2].mean()
        assert abs(sag) < 0.010 and np.ptp(at[:, 2]) < 0.012, (degrees, "the hem sags by", sag, "and goes up and down by", np.ptp(at[:, 2]))
        assert at[:, 1].max() < hip[1] - 0.10, (degrees, "the hem stays back at the hips", at[:, 1].max() - hip[1])
# As this one sits, at 76 degrees, it lies on them; where they come up farther, as one bends forward on the way down, they may come over it a little: what clears them there floats over the lap afterwards, over the hands.
        up, corners = np.tile((0.0, 0, 1), (len(at), 1)), under[legs.cloth.triangles()]
        assert not struck(at, up, corners, 0.008 if degrees < 80 else 0.020, 0.3).any(), (degrees, "the trousers lie over the hem")
        if degrees == 75:
            over = ~struck(at[thighs], -up[thighs], corners, 0.0, 0.015) & ~struck(at[thighs], up[thighs], corners, 0.0, 0.015)
            assert abs(toon_tops.seated_at(look) - 76) < 1 and not over.any(), "the hem floats over the thighs"
    for left, right in ((30, -20), (-20, 30)):
        at = posed(top, left, right)[hem]
        assert np.ptp(at[:, 2]) < 0.025, (left, right, "the hem goes up and down at a step by", np.ptp(at[:, 2]))


if __name__ == "__main__":
    run_all(globals(), "toon_clothes")
