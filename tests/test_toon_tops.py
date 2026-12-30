"""What is worn on the trunk (`tools/toon_tops.py`), cut for the made-up person of `toon_dressed.py`: run with `python tests/test_toon_tops.py` (numpy only).

What must hold on any body: the shoulders go down in one line, a stripe is level all round the trunk, checks keep their measure over the chest and the shoulders, an
edge has a thickness, the collar lies on the neck, the folds are in the mesh, and who is older or heavier wears it straighter."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_prints  # noqa: E402
import toon_tailor  # noqa: E402
import toon_tops  # noqa: E402
from toon_dressed import dressed, far, run_all, sewn, standing_over, widths  # noqa: E402


def test_the_panels_share_their_seams():
    how = toon_tops.TOPS["jersey"]["female"]
    cloth, front, back, left, right, neck = toon_tops.panels(*(how[word] for word in ("across", "under", "seam", "low", "high")))
    low, last = how["low"], how["across"]
    assert (front[:low + 1, 0] == back[:low + 1, last]).all() and (front[:low + 1, last] == back[:low + 1, 0]).all()
    for ring in (left, right, neck):
        assert ring[0] == ring[-1] and len(set(ring[:-1].tolist())) == len(ring) - 1
    assert set(cloth.twin[left].tolist()) == set(right.tolist()) and (cloth.twin[cloth.twin] == np.arange(len(cloth.twin))).all()
    # Every open edge is one of the five a top has: hem, neck, two armholes. Inside, two faces meet at each thread.
    quads = cloth.quads()
    sides = np.sort(np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]]), axis=1)
    found, count = np.unique(sides, axis=0, return_counts=True)
    assert count.max() == 2
    rim = set(found[count == 1].ravel().tolist())
    assert rim == set(left.tolist()) | set(right.tolist()) | set(neck.tolist()) | set(front[0].tolist()) | set(back[0].tolist())


def test_cloth_that_hangs_falls_straight():
    heights = np.linspace(0, 1, 11)
    waist = np.repeat((0.2 - 0.1 * np.exp(-((heights - 0.5) / 0.15) ** 2))[:, None], 4, axis=1)
    straight = toon_tops.hanging(heights, waist, 1.0)
    assert np.abs(straight - 0.2).max() < 0.002 and np.allclose(toon_tops.hanging(heights, waist, 0.0), waist)
    assert (straight >= waist - 1e-12).all()
    # Below the hem nothing goes on.
    hem = toon_tops.hanging(heights, waist, 0.0, 0.3)
    assert np.allclose(hem[:4], waist[3]) and np.allclose(hem[3:], waist[3:])
    # It may fall straight on one side of the body and follow it on another.
    some = toon_tops.hanging(heights, waist, np.array([1.0, 1.0, 0.0, 0.0]))
    assert np.allclose(some[:, :2], straight[:, :2]) and np.allclose(some[:, 2:], waist[:, 2:])


def test_skin_at_the_neckline_does_not_lift_the_cloth_beside_it():
    # A flat piece of cloth, sewn along x = 0, and skin 1 mm under it: by the seam, half way and at the end of what holds the cloth up, and beyond.
    cloth = toon_tailor.Cloth()
    grid = cloth.piece("front", np.full((5, 5), -1))
    across, along = np.meshgrid(np.arange(5) * 0.01, np.arange(5) * 0.01)
    cloth.at[grid] = np.stack([across, along, np.zeros((5, 5))], axis=-1)
    free = (cloth.at[:, 0] > 0).astype(float)
    skin = np.array([(0.0005, 0.02, -0.001), (0.007, 0.02, -0.001), (0.0135, 0.02, -0.001), (0.03, 0.02, -0.001)])
    holds, air = toon_tops.holding(skin, cloth.at[grid[:, 0]])
    assert holds.tolist() == [True, True, True, False] and air[0] < 1e-4 and abs(air[1] - 0.0015) < 5e-5 and air[2] > 0.0029
    flat = cloth.at.copy()
    toon_tailor.over_skin(cloth, skin[:1], free, air[:1], "front")
    assert np.allclose(cloth.at, flat), "skin at the seam lifts nothing"
    toon_tailor.over_skin(cloth, skin[2:3], free, air[2:3], "front")
    high = cloth.at[grid][..., 2]
    assert high[:, 0].max() == 0 and 0.0015 < high.max() < 0.0021, "skin farther in does, up to its air"


def test_the_shoulders_go_down_from_the_neck_in_one_line():
    # The seam on the shoulder, tip to neck, on both sides; the neckline, wider behind than where the seam ends; three places of the back beside it.
    side = [(0.13, 0.0, 1.300), (0.09, 0.0, 1.318), (0.04, 0.0, 1.340)]
    behind = [(0.045, 0.03, 1.345), (0.0, 0.045, 1.350)]
    back = [(0.060, 0.045, 1.355), (0.075, 0.060, 1.3246), (0.110, 0.060, 1.300)]
    left = np.array(side + behind[:1] + back)
    at = np.concatenate([left, left * toon_tailor.FLIP, [(0.0, -0.05, 1.32), behind[1]]])
    m = SimpleNamespace(front=np.array([[7, 8, 9, 14, 2, 1, 0]]), back=np.array([[4, 5, 6, 13, 12, 11]]), neck=np.array([9, 14, 2, 3, 15, 10, 9]))
    cloth = SimpleNamespace(at=at.copy())
    toon_tops.sloping(cloth, m, np.ones(len(at)))
    line = lambda aside: np.interp(aside, [0.04, 0.09, 0.13], [1.340, 1.318, 1.300])
    assert np.allclose(cloth.at[[0, 1, 2, 3, 5, 6]], at[[0, 1, 2, 3, 5, 6]], atol=6e-4), "what lies on the line or under it stays"
    assert cloth.at[4, 2] < line(0.060) + 0.0036 and np.allclose(cloth.at[4, :2], at[4, :2]), "what stood over it, a horn beside the neck, comes down"
    assert np.allclose(cloth.at[7:14] * toon_tailor.FLIP, cloth.at[:7])


def test_checks_are_what_a_loom_makes():
    along = np.linspace(0, 0.2, 401)
    u, v = np.meshgrid(along, along)
    base, dark, light = np.array([0.2, 0.7, 0.3]), np.array([0.0, 0.2, 0.1]), np.array([0.8, 0.9, 0.7])
    cloth = toon_tops.plaid(u, v, 0.0005, (0.05, 0.016, 0.003), base, dark, light)
    where = lambda x, y: cloth[int(round(y / 0.0005)), int(round(x / 0.0005))]
    assert (np.allclose(where(0.05, 0.05), dark, atol=1e-6) and np.allclose(where(0.0125, 0.0125), base, atol=1e-6)
            and np.allclose(where(0.05, 0.0125), (base + dark) / 2, atol=1e-6))
    assert np.allclose(cloth[:, :300], cloth[:, 100:400], atol=1e-3), "the checks have one period"


def test_a_stripe_is_level_all_round_up_to_a_plain_yoke():
    made = dressed("female")[1]["top"]
    how, sheet, cut = made.how, made.sheet, made.cut
    first, last, _ = toon_tops.stripes_of(made.cloth, cut, how)
    period, wide = how["stripe"]
    assert last > cut.hole[0][2] and last < made.cloth.at[cut.neck][:, 2].min() - 0.02, "they end over the armpit and under the neck"
    for name in ("front", "back"):
        part = sheet.part(name)
        # Level when she stands with her arms down.
        z = toon_tailor.larger(sheet.stood[..., 2])[part.box]
        there = toon_tailor.larger(sheet.there.astype(np.float32))[part.box] > 0.99
        dark = sheet.colour[part.box][..., 0] < 0.42
        away = np.abs((z - first + period / 2) % period - period / 2)
        on = there & (z > first - 0.004) & (z < last + 0.004)
        assert dark[on & (away < wide / 2 - 0.002)].mean() > 0.98 and dark[on & (away > wide / 2 + 0.002)].mean() < 0.02, name
        assert dark[there & (z > last + wide / 2 + 0.002)].mean() < 0.01, "the yoke is plain"


def test_the_folds_are_in_the_mesh():
    for sex, table in (("female", toon_tops.JERSEY_FOLDS["female"]), ("male", toon_tops.SHIRT_FOLDS)):
        look, how = sewn(sex)[0], sewn(sex)[1]["top"].how
        cloth, cut = toon_tops.cut_top(look, how)
        toon_tops.set_sleeves(cloth, cut, look, how)
        toon_tops.settled(cloth, cut, look, how)
        flat = cloth.at.copy()
        toon_tops.pressed(cloth, table, cut.neck)
        gone = np.linalg.norm(cloth.at - flat, axis=1)
        trunk = np.unique(np.concatenate([cut.front[cut.front >= 0], cut.back[cut.back >= 0]]))
        assert 0.0035 < gone[trunk].max() < 0.012 and gone[cut.neck].max() < 1e-9, (sex, gone[trunk].max())
        # (Each begins tight at its seam and dies out: they take less room than ridges as wide all along.)
        assert (gone[trunk] > 0.0015).mean() > 0.05, (sex, (gone[trunk] > 0.0015).mean(), "large, not a wrinkle here and there")


def test_a_mans_folds_are_few_and_fall_otherwise_on_each_side():
    cloth = sewn("male")[1]["top"].cloth
    lines = toon_tailor.fold_lines(cloth, toon_tops.SHIRT_FOLDS)
    assert len(lines) == len(toon_tops.SHIRT_FOLDS) <= 8, "each is there once, not on the other side too"
    for name in ("front", "back"):
        there = [np.array(row[1])[::-1] for row in toon_tops.SHIRT_FOLDS if row[0] == name]
        assert any(shares[:, 0].mean() < 0.4 for shares in there) and any(shares[:, 0].mean() > 0.6 for shares in there), (name, "one on each side at the least")
        ways = [np.interp((0.1, 0.3, 0.5), shares[:, 1], shares[:, 0]) for shares in there]
        assert min(np.abs(one + other - 1).max() for one in ways for other in ways) > 0.02, (name, "none is the mirror of another")


def test_a_crease_grows_out_of_a_seam_and_runs_out_at_the_hem():
    x, z = np.meshgrid(np.linspace(0, 0.3, 151), np.linspace(0, 0.4, 201))
    places, there = np.stack([x, 0 * x, z], axis=-1), np.ones(x.shape, bool)
    line, way = toon_tailor.bent(np.array([(0.15, 0, 0.32), (0.15, 0, 0.2), (0.15, 0, 0.0)]), 6), np.array((-1.0, 0.0, -0.35))
    held, open_ = (toon_tailor.folds(places, there, [(line, 0.012, 0.030, way, *words)]) for words in ((), ("open",)))
    assert 0.0105 < held.max() < 0.0125 and -0.0060 < held.min() < -0.0030, (held.max(), held.min(), "one side comes up, the other sinks in a narrow hollow")
    rise, sink = np.unravel_index(held.argmax(), held.shape)[1], np.unravel_index(held.argmin(), held.shape)[1]
    assert sink < rise, "it sinks on the side it is told to"
    assert np.abs(np.diff(open_, axis=0)).max() < 0.0005 and np.abs(np.diff(open_, axis=1)).max() < 0.0015, "no hard edge where it begins in the middle of the cloth"


def test_what_is_sewn_on_stands_off_the_cloth():
    look, made = sewn("male")
    cloth = made["top"].cloth
    follow = toon_prints.riding(cloth, toon_tailor.follows(cloth, look, "top"))
    trunk = cloth.triangles("front", "back", "left", "right")
    assert {"placket", "pocket", "front hem roll", "left hem roll"} <= set(cloth.upon), cloth.upon
    for name in cloth.upon:
        grid = cloth.pieces[name].grid
        inside, rim = grid[1:-1, 1:-1] if name in ("placket", "pocket") else grid[1:-1, 2:-2], np.concatenate([grid[0], grid[-1]])
        over, low = (np.nan_to_num(standing_over(cloth.at[places.ravel()], cloth.at, trunk)) for places in (inside, rim))
        assert 0.0020 < np.median(over) < 0.0050 and over.min() > 0.0008, (name, over.min(), np.median(over), "it stands up from it by its own thickness")
        assert np.abs(low).max() < 0.0012, (name, np.abs(low).max(), "and its edges are sewn to it")
        # It goes as the cloth under it: a weight of its own would let that come through.
        triangle, shares, _ = toon_tailor.near(cloth.at[rim], SimpleNamespace(points=cloth.at, triangles=trunk), 12)
        assert np.abs(follow[rim] - (shares[:, :, None] * follow[trunk[triangle]]).sum(axis=1)).max() < 0.05, name
    assert len(cloth.triangles()) < 6400, len(cloth.triangles())


def test_no_top_goes_with_a_round_chin():
    # Over a short neck a round chin is nearer to the front of a top than the skin under it: it is no skin to ask.
    look, made = sewn("female")
    cloth = made["top"].cloth
    was = toon_tailor.follows(cloth, look, "top")
    head = list(look.bones).index("Head")
    ring = cloth.at[made["top"].cut.neck]
    x, y, z = ring[ring[:, 1].argmin()]
    chin = np.array([(x + a, y - 0.002, z + b) for a in (-0.04, 0.0, 0.04) for b in (-0.03, 0.01)])
    many = len(look.skin.points)
    goes = np.zeros((len(chin), look.skin.weights.shape[1]))
    goes[:, head] = 1
    skin = SimpleNamespace(**vars(look.skin))
    skin.points, skin.weights = np.concatenate([look.skin.points, chin]), np.concatenate([look.skin.weights, goes])
    skin.triangles = np.concatenate([look.skin.triangles, many + np.array([(0, 2, 1), (1, 2, 3), (2, 4, 3), (3, 4, 5)])])
    chinned = SimpleNamespace(**vars(look))
    chinned.skin = skin
    follow = toon_tailor.follows(cloth, chinned, "top")
    assert np.abs(follow - was).max() < 1e-6, (follow[:, head].max(), was[:, head].max(), "what is under the chin goes as it did without")


def test_what_is_sewn_on_is_cut_from_the_cloth_by_itself():
    sheet = SimpleNamespace(colour=np.zeros((200, 200, 3), np.float32))
    u, v = np.meshgrid(np.arange(200) * 0.001, np.arange(200) * 0.001)
    part = SimpleNamespace(box=(slice(0, 200), slice(0, 200)), u=u, v=v, px=0.001)
    weave = lambda part, up: np.repeat(toon_tops.bands(part.u, 0.052, 0.017, part.px)[..., None], 3, axis=2)
    sheet.colour[:] = weave(part, 0.0)
    was = sheet.colour.copy()
    off = np.maximum(np.abs(u - 0.1), np.abs(v - 0.1)) - 0.04
    toon_tops.cut_apart(sheet, part, 0.0, off, weave, turn=90.0)
    assert np.array_equal(sheet.colour[off > 0.002], was[off > 0.002]), "nothing changes outside of it"
    inside = sheet.colour[62:138, 62:138, 0]
    assert np.ptp(inside, axis=1).max() < 0.05 and np.ptp(inside, axis=0).min() > 0.9, "a pocket turned by a quarter has its stripes level"


def test_a_pattern_goes_along_with_the_folds():
    u = np.arange(500) * 0.001
    relief = np.tile(0.010 * toon_tailor.crease((u - 0.25) / 0.025), (300, 1)).astype(np.float32)
    part = SimpleNamespace(box=(slice(0, 300), slice(0, 500)), u=np.tile(u, (300, 1)), px=0.001)
    aside, up = toon_tops.drawn_along(SimpleNamespace(relief=relief), part)
    assert np.abs(aside[:, [0, -1]]).max() < 1e-4, "at the seams it meets the pattern of its neighbour"
    assert np.gradient(part.u + aside, axis=1).min() > 0.0008, "it never runs back on itself"
    assert np.gradient(aside[150])[235:245].mean() > 3e-5 > np.gradient(aside[150])[20:60].mean(), "narrower on the flanks of a fold"
    assert 0.006 < up.max() < 0.016 and abs(up[150, 50]) < 1e-4, "and it dips where the cloth comes forward"


def test_the_pattern_keeps_its_measure():
    for sex in ("female", "male"):
        cloth = sewn(sex)[1]["top"].cloth
        for name in ("front", "back"):
            grid, uv = cloth.pieces[name].grid, cloth.pieces[name].uv
            for axis in (0, 1):
                there = (np.take(grid, range(0, grid.shape[axis] - 1), axis) >= 0) & (np.take(grid, range(1, grid.shape[axis]), axis) >= 0)
                long = np.linalg.norm(np.diff(cloth.at[grid], axis=axis), axis=2)[there]
                flat = np.linalg.norm(np.diff(uv, axis=axis), axis=2)[there]
                ratio = flat / np.maximum(long, 1e-6)
                assert 0.85 < np.median(ratio) < 1.15 and np.percentile(ratio, 5) > 0.55 and np.percentile(ratio, 95) < 1.7, (sex, name, axis, np.percentile(ratio, [5, 50, 95]))


def test_the_collar_lies_on_the_neck():
    for sex in ("female", "male"):
        look, made = sewn(sex)
        cloth, cut = made["top"].cloth, made["top"].cut
        band = cloth.pieces["band"].grid
        rim = cloth.at[band[-1]]
        assert (far(rim) < 0.0005).all(), "the upper edge of the band ends in the skin: no gap to look into"
        assert 0.001 < far(cloth.at[band[2]]).min() and far(cloth.at[band[2]]).max() < 0.012, "and the band itself lies on it"


def test_edges_have_a_thickness():
    for sex in ("female", "male"):
        cloth, how = sewn(sex)[1]["top"].cloth, sewn(sex)[1]["top"].how
        for name in ("hem", "left hem", "right hem"):
            grid = cloth.pieces[name].grid
            wide = np.linalg.norm(cloth.at[grid[3]] - cloth.at[grid[1]], axis=1)
            assert (np.abs(wide - how["thick"]) < 0.3 * how["thick"]).all() and name in cloth.hidden


def test_the_open_shirt_has_a_collar_and_a_shirt_under_it():
    look, made = sewn("male")
    cloth, cut, how = made["top"].cloth, made["top"].cut, made["top"].how
    assert {"collar", "bib", "band", "edge"} <= set(cloth.pieces) and sum(name.startswith("button") for name in cloth.pieces) >= 3
    outside = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front", "back", "left", "right"))
    normals = toon_tailor.normals_of(outside.points, outside.triangles)

    def over(places):
        triangle, shares, place = toon_tailor.near(places, outside)
        normal = toon_tailor.unit((shares[:, :, None] * normals[outside.triangles[triangle]]).sum(axis=1))
        return toon_tailor.dot(places - place, normal)

    leaf = cloth.at[cloth.pieces["collar"].grid[0]]
    assert over(leaf).min() > 0.002 and over(leaf).max() < 0.012, "the leaf lies on the shirt"
    assert over(cloth.at[cloth.pieces["bib"].grid[0]]).max() < -0.004, "and the T-shirt under it"
    # It rises from the neck before it folds over, and what lies on the shirt goes with the shirt in every pose.
    roll = cut.collar.height(cloth.at[cloth.pieces["collar"].grid[how["leaf_rows"]]])
    assert roll.min() > how["band_up"] + 0.8 * how["stand"][0] - 0.004 and np.median(roll) > 0.018
    follow = toon_tailor.follows(cloth, look, "top")
    trunk = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front", "back"))
    edge = cloth.pieces["collar"].grid[0]
    triangle, shares, _ = toon_tailor.near(cloth.at[edge], trunk, 12)
    assert np.abs(follow[edge] - (shares[:, :, None] * follow[trunk.triangles[triangle]]).sum(axis=1)).max() < 0.12


def test_a_box_falls_from_the_widest_place_of_the_chest():
    heights = np.linspace(0.9, 1.3, 41)
    slim = np.repeat((0.10 + 0.05 * toon_tailor.eased((heights - 1.05) / 0.15))[:, None], 96, axis=1)
    share = toon_tops.all_round(0.95, 0.95, 0.90)
    done = toon_tops.boxed(heights, slim, 0.92, 1.28, share)
    hem = int(np.searchsorted(heights, 0.92 - 1e-9))
    assert np.allclose(done[hem], 0.15 * share, atol=1e-3) and share.max() <= 0.95 and share.min() >= 0.90
    assert np.abs(np.diff(done[hem:30], 2, axis=0)).max() < 2e-3 and (done >= slim - 1e-12).all() and np.allclose(done[-3:], slim[-3:])
    # A belly that stands farther out than that keeps its place.
    belly = slim + 0.10 * np.exp(-((heights - 1.0) / 0.05) ** 2)[:, None]
    assert np.allclose(toon_tops.boxed(heights, belly, 0.92, 1.28, share)[10], belly[10])


def test_who_is_older_or_heavier_wears_it_straighter():
    heights, all_round = np.linspace(0.9, 1.3, 41), lambda wide: np.repeat(wide[:, None], 96, axis=1)
    bump = np.exp(-((heights - 1.1) / 0.06) ** 2)
    slim, straight = all_round(0.14 - 0.03 * bump), all_round(0.14 + 0 * bump)
    half = lambda fall: toon_tops.waist_of(heights, slim, straight, 0.92, 1.28, 0.05, fall)[3]
    assert abs(half(0.0) - (0.11 - toon_tops.AIR) * 1.05) < 1e-4 and abs(half(1.0) - 0.14) < 1e-4 and half(0.0) < half(0.5) < half(1.0)
    # A body that is the widest at the belly has no waist to take in.
    belly = all_round(0.14 + 0.03 * bump)
    assert toon_tops.waist_of(heights, belly, belly, 0.92, 1.28, 0.05) is None
    # On a person: wider at the waist the straighter it falls, and never wider than at its two ends, like a barrel.
    look = sewn("female")[0]
    some, all_ = (widths(look, *toon_tops.tee(look, {**toon_tops.TOPS["jersey"]["female"], "fall": fall})) for fall in (0.5, 1.0))
    slim = widths(look, sewn("female")[1]["top"].cloth, sewn("female")[1]["top"].cut)[0]
    middle = len(slim) // 2
    assert slim[middle] + 0.01 < some[0][middle] < all_[0][middle] - 0.01, (slim[middle], some[0][middle], all_[0][middle])
    assert all(new.max() < max(new[0], new[-1]) + 0.006 for new, _ in (some, all_))


if __name__ == "__main__":
    run_all(globals(), "toon_tops")
