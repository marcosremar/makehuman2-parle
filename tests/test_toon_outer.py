"""What is worn over the rest when it is cold (`tools/toon_outer.py`) and the knitted cap (`tools/toon_beanie.py`), on the made-up person of `toon_dressed.py`: run with
`python tests/test_toon_outer.py` (numpy only; about a minute)."""
import copy
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_beanie  # noqa: E402
import toon_clothes  # noqa: E402
import toon_outer  # noqa: E402
import toon_outfits  # noqa: E402
import toon_tailor  # noqa: E402
import toon_tops  # noqa: E402
import toon_worn  # noqa: E402
from test_toon_worn import head  # noqa: E402
from toon_dressed import person, run_all  # noqa: E402

COLOURS = dict(cloth=(60, 120, 200), trim=(230, 60, 50), rib_stripe=(240, 240, 240), sleeves=(230, 230, 220), zip=(200, 200, 60), button=(20, 20, 20), lining=(250, 160, 40), thread=(230, 190, 90), buckle=(120, 90, 60))
LEGS = dict(kind="trousers", pattern="plain", colours=dict(cloth=(190, 170, 130)))
SEXES, LONG = ("female", "male"), ("overcoat", "trench")


@functools.lru_cache(maxsize=None)
def worn(kind, sex, stout=0.0, finer=False):
    """Somebody whole in one of these over trousers, hung as the clothes step hangs it: (the person, {"top", "bottom"})."""
    look = person(sex, whole=True, stout=stout)
    if stout:
        look = with_a_belly(look)
    look.collar, look.name = toon_clothes.collar_of(look) if getattr(toon_clothes.GARMENTS["top"][kind], "sewn", False) else toon_clothes.neckline_of(look), "nobody"
    toon_outfits.OUTFITS["nobody"] = {"top": {**told(kind), **({"cut": {"finer": 1.0}, "firm": {"finer": 1.0}} if finer else {})}, "bottom": LEGS}
    return look, toon_clothes.hung_on(look)


def with_a_belly(look, ahead=0.070):
    """The same person with a belly that goes ahead, farthest at the navel."""
    look = copy.deepcopy(look)
    at, navel = look.skin.points, look.joints["LeftUpLeg"][2] + 0.13
    trunk = 1 - look.skin.weights[:, [number for number, bone in enumerate(look.bones) if "Arm" in bone or "Hand" in bone]].sum(axis=1)
    middle = np.median(at[np.abs(at[:, 2] - navel) < 0.03, 1])
    at[:, 1] -= ahead * np.exp(-0.5 * ((at[:, 2] - navel) / 0.085) ** 2) * np.clip((middle - at[:, 1]) / 0.08, 0, 1) * trunk
    look.skin.normals = toon_tailor.normals_of(at, look.skin.triangles)
    return look


def told(kind):
    about = toon_outer.KINDS[kind]
    under = dict(under=dict(kind="blouse", pattern="plain", colours=dict(cloth=(90, 30, 40)))) if kind in toon_outer.LONG else {}
    return dict(kind=kind, pattern="plain", colours={word: COLOURS[word] for word in {*about.colours, *(word for word in toon_outer.MAY if word in COLOURS)}}, **under)


def test_each_of_them_can_be_cut_and_painted():
    for sex in SEXES:
        for kind in toon_outer.KINDS:
            look, hung = worn(kind, sex)
            part, cloth = hung["top"], hung["top"].cloth
            used = np.unique(cloth.triangles())
            assert np.isfinite(cloth.at[used]).all() and len(cloth.triangles()) < 11000, (kind, sex, len(cloth.triangles()))
            assert np.allclose(part.follow[used].sum(axis=1), 1, atol=1e-5) and ((part.follow[used] > 1e-6).sum(axis=1) <= 4).all(), (kind, sex, "four weights to a place")
            sheet = toon_clothes.laid_out(part, toon_clothes.inks(told(kind)), 256)
            toon_clothes.painted(hung, "top", told(kind), sheet, toon_clothes.inks(told(kind)))
            assert np.isfinite(sheet.colour).all() and np.isfinite(sheet.bump).all(), (kind, sex)


def test_long_coats_end_between_the_hips_and_the_shins_and_the_others_on_the_hips():
    for sex in SEXES:
        look, _ = worn("trench", sex)
        hip, knee = look.joints["LeftUpLeg"][2], look.joints["LeftLeg"][2]
        for kind in toon_outer.KINDS:
            cloth = worn(kind, sex)[1]["top"].cloth
            low = cloth.at[np.unique(cloth.triangles("front", "back")), 2].min()
            share = (hip - low) / (hip - knee)
            assert 0.55 < share < 1.6 if kind in LONG else share < 0.45, (kind, sex, share)


def test_a_long_coat_falls_level_and_does_not_come_in_at_the_hem():
    """Cut on legs that stand apart, its hem came in with them when they came together."""
    for sex in SEXES:
        for kind in LONG:
            look, hung = worn(kind, sex)
            part = hung["top"]
            stood = toon_tailor.standing(part.cloth.at, part.follow, look)
            back = part.cloth.pieces["back"].grid
            hem = stood[back[0], 2]
            assert np.ptp(hem) < 0.030, (kind, sex, np.ptp(hem))
            wide = lambda height: np.ptp(stood[np.unique(back)][np.abs(stood[np.unique(back), 2] - height) < 0.025, 0])
            assert wide(hem.mean() + 0.02) > 0.90 * wide(look.joints["LeftUpLeg"][2]), (kind, sex, "as wide at the hem as at the hips")


def test_the_sides_give_way_to_the_arms_and_the_front_stays():
    """`beside_the_arms` moves the cloth beside an arm that hangs, never the middle of the front, where the buttons are."""
    for sex in SEXES:
        for kind in ("puffer", "overcoat"):
            look, hung = worn(kind, sex)
            part = hung["top"]
            cloth = part.cloth
            before = cloth.at.copy()
            toon_outer.beside_the_arms(cloth, part.cut, look, part.follow)
            moved = np.linalg.norm(cloth.at - before, axis=1)
            cloth.at, front = before, cloth.pieces["front"].grid
            middle = np.unique(front[front >= 0])
            middle = middle[np.abs(before[middle, 0]) < 0.02]
            assert len(middle) and moved[middle].max() < 0.004, (kind, sex, moved[middle].max())
            assert np.nanmax(moved) < 0.10, (kind, sex, "no spikes", np.nanmax(moved))


def test_a_jacket_of_leather_closes_aslant_to_the_right():
    """Its left side goes over the right one, both edges beside the middle on the wearer's right, farther out above than at the hem; and no stud is off the leather."""
    for sex in SEXES:
        _, hung = worn("leather", sex)
        cloth, cut = hung["top"].cloth, hung["top"].cut
        left, right = (cloth.at[edge[2:cut.first - 1]] for edge in (cut.left_edge, cut.right_edge))
        over = right[:, 0] - left[:, 0]
        assert (left[:, 0] < -0.015).all() and left[-1, 0] < left[0, 0] - 0.005, (sex, left[:, 0])
        assert (over > 0.002).all() and (left[:, 1] < right[:, 1]).all(), (sex, over, "the left one lies over the right")
        leather = cloth.at[np.unique(cloth.triangles("lapel", "front"))]
        for name in [name for name in cloth.pieces if name.startswith("button") or "pull" in name]:
            some = np.unique(cloth.triangles(name))
            on = cloth.at[np.unique(cloth.triangles(name.split()[0]))] if name in ("left pull", "right pull") else leather
            assert np.linalg.norm(cloth.at[some].mean(axis=0) - on, axis=1).min() < 0.020, (sex, name)
        pulls = [name for name in cloth.pieces if "pull" in name]
        assert len(pulls) == 6 and all(name in cloth.hidden and cloth.plain[name] == "buckle" for name in pulls), (sex, pulls, "one on each zip, of metal")
        # The prong of the buckle lies on the belt and ends on the bar across from where it begins.
        prong, belt, bars = (cloth.at[np.unique(cloth.triangles(name))] for name in ("buckle prong", "belt", "buckle"))
        ahead = belt[np.abs(belt[:, 0]) < 0.03]
        assert prong[:, 1].max() < np.percentile(ahead[:, 1], 30) + 0.006 and np.ptp(prong[:, 0]) > 0.9 * np.ptp(bars[:, 0]) - 0.008, (sex, np.ptp(prong[:, 0]), np.ptp(bars[:, 0]))


def test_a_button_of_a_long_coat_stays_round():
    """Each goes as a whole: where the front closes over two thighs the lowest was drawn out to a point."""
    for sex in SEXES:
        for kind in LONG:
            look, hung = worn(kind, sex)
            part = hung["top"]
            stood = toon_tailor.standing(part.cloth.at, part.follow, look)
            for name in [name for name in part.cloth.pieces if name.startswith("button") and len(name.split(" ")) == 2]:
                rim = stood[part.cloth.pieces[name].grid[0, :-1]]
                wide = np.linalg.norm(rim - rim.mean(axis=0), axis=1)
                assert wide.max() < 1.15 * wide.min(), (kind, sex, name, wide)


def test_the_edge_of_a_double_breasted_coat_hangs_straight():
    """As the legs come together its edge went along, from beside the buttons to the middle at the hem."""
    for sex in SEXES:
        look, hung = worn("trench", sex)
        part = hung["top"]
        edge = toon_tailor.standing(part.cloth.at, part.follow, look)[part.cut.left_edge[2:part.cut.first]]
        assert np.ptp(edge[:, 0]) < 0.035, (sex, np.round(edge[:, 0], 3))


def test_the_upper_side_of_a_long_coat_lies_before_the_under_one_down_to_the_hem():
    """Near the hem the under side had come out before the upper one, and the lips folded in there hung out under it, each with weights of its own: a torn corner."""
    for sex in SEXES:
        for kind in ("overcoat", "trench"):
            look, hung = worn(kind, sex)
            part = hung["top"]
            stood, front = toon_tailor.standing(part.cloth.at, part.follow, look), part.cloth.pieces["front"].grid
            column = int(np.flatnonzero(front[0] == part.cut.left_edge[0])[0])
            for row in range(5):
                upper, under = (stood[some[some >= 0]] for some in (front[row, column:], front[row, :column]))
                over = upper[upper[:, 0] < under[:, 0].max()]
                under = under[np.argsort(under[:, 0])]
                before = np.interp(over[:, 0], under[:, 0], under[:, 1]) - over[:, 1]
                assert len(over) and before.min() > 0.003, (sex, kind, row, np.round(before, 4))
            lip = part.cloth.pieces["hem"].grid
            on_it = np.isin(lip[3], front[0])
            assert np.allclose(part.follow[lip[1, on_it]], part.follow[lip[3, on_it]], atol=1e-6), (sex, kind)


def test_the_hem_of_a_long_coat_has_no_spike_behind_and_no_lip_all_round():
    for sex in SEXES:
        for kind in LONG:
            look, hung = worn(kind, sex)
            part, cloth = hung["top"], hung["top"].cloth
            stood = toon_tailor.standing(cloth.at, part.follow, look)
            front, back = cloth.pieces["front"].grid, cloth.pieces["back"].grid
            level = np.median(stood[back[0], 2])
            if "vent" in cloth.pieces:
                flap = np.unique(cloth.triangles("vent"))
                assert stood[flap, 2].min() > level - 0.004, (kind, sex, "the flap over the slit hangs out under the hem", stood[flap, 2].min() - level)
            # Seen from the side, the lowest hand of it goes on as the hand above does.
            for name, grid, sign in (("front", front, -1), ("back", back, 1)):
                rows = [grid[row][grid[row] >= 0] for row in (0, 1, 2, 4)]
                far = np.array([(sign * stood[row, 1])[np.abs(stood[row, 0]) < 0.09].max() for row in rows])
                high = np.array([np.median(stood[row, 2]) for row in rows])
                slope = lambda one, two: (far[one] - far[two]) / (high[two] - high[one])
                assert slope(0, 1) < slope(1, 3) + 0.20, (kind, sex, name, "it goes out in a lip", slope(0, 1), slope(1, 3))


def test_the_pockets_on_the_breast_are_as_large_as_told_and_have_a_button():
    for sex in SEXES:
        cloth = worn("denim_jacket", sex)[1]["top"].cloth
        half = toon_outer.of_a_tee("denim_jacket", sex)["chest"][2]
        for name in ("chest left", "chest right"):
            grid = cloth.pieces[name].grid
            broad = np.linalg.norm(np.diff(cloth.at[grid[2, 1:-1]], axis=0), axis=1).sum()
            assert 0.75 < broad / (2 * half) < 1.25, (sex, name, broad)
            button, flap = (cloth.at[np.unique(cloth.triangles(word))] for word in ("button " + name.replace(" ", "-"), name + " flap"))
            assert np.linalg.norm(button.mean(axis=0) - flap, axis=1).min() < 0.016, (sex, name, "the button is on its flap")


def test_a_jacket_hangs_from_the_breast_and_does_not_follow_it_in():
    """On the made-up woman, who is given a bust: the front, seen from the side, keeps close to the line from there to the hem."""
    look, hung = worn("denim_jacket", "female")
    cloth, m = hung["top"].cloth, hung["top"].m if hasattr(hung["top"], "m") else hung["top"].cut
    at, front = cloth.at.copy(), cloth.pieces["front"].grid
    pit = m.hole[:, 2].min()
    bust = np.exp(-0.5 * ((cloth.at[:, 2] - pit + 0.02) / 0.030) ** 2) * np.exp(-0.5 * ((np.abs(cloth.at[:, 0]) - 0.07) / 0.035) ** 2) * (cloth.at[:, 1] < 0)
    trunk = np.unique(np.concatenate([grid[grid >= 0] for grid in (m.front, m.back)]))
    cloth.at[trunk, 1] -= 0.050 * bust[trunk]
    line = lambda: np.array([(-cloth.at[row[row >= 0], 1]).max() for row in front[1:]])
    high = np.array([np.median(cloth.at[row[row >= 0], 2]) for row in front[1:]])
    some = (high > m.hem + 0.02) & (high < pit)
    before = line()[some]
    toon_outer.off_the_bust(cloth, m, {})
    after, taut = line()[some], toon_outer.toon_jackets.taut(before[:, None], high[some][:, None])[:, 0]
    cloth.at[:] = at
    assert (taut - before).max() > 0.008, "there is a hollow to begin with"
    assert (taut - after).max() < 0.55 * (taut - before).max(), ((taut - before).max(), (taut - after).max())
    assert (after > before - 0.001).all()


def test_a_denim_jacket_has_shoulders_and_a_collar_with_points():
    for sex in SEXES:
        look, made = worn("denim_jacket", sex)
        cloth, m = made["top"].cloth, made["top"].cut
        plain, bare = toon_outer.shut(look, {**made["top"].how, "square": 0})
        ends = [at[ring][at[ring][:, 2].argmax()] for at, ring in ((cloth.at, m.left), (plain.at, bare.left))]
        assert 0.008 < ends[0][2] - ends[1][2] < 0.035, (sex, ends)
        leaf = cloth.at[cloth.pieces["leaf"].grid]
        # From the fold (the last round) the front edge goes down and aside, on both sides alike.
        for column, side in ((0, 1), (-1, -1)):
            edge = leaf[0, column] - leaf[-1, column]
            assert edge[2] < -0.025 and side * edge[0] > 0.012, (sex, edge)


def test_the_straps_of_a_trench_coat_lie_on_it():
    """On each shoulder one with a button of its own on it, round each sleeve one with a buckle. (Two buttons named alike went as one, and hung in the air beside the neck.)"""
    for sex in SEXES:
        look, hung = worn("trench", sex)
        part = hung["top"]
        cloth = part.cloth
        stood = toon_tailor.standing(cloth.at, part.follow, look)
        for side, word in ((1, "left"), (-1, "right")):
            strap, button = (stood[np.unique(cloth.pieces[name].grid)] for name in (f"tab {word}", f"button tab-{word}"))
            assert (side * strap[:, 0]).min() > 0.03, (sex, word)
            away = np.linalg.norm(button[:, None] - strap[None], axis=2).min(axis=1)
            assert away.max() < 0.018, (sex, word, away.max())
            buckle = stood[np.unique(cloth.pieces[f"{word} strap buckle"].grid)]
            sleeve = SimpleNamespace(points=stood, triangles=cloth.triangles(word))
            away = np.linalg.norm(toon_tailor.near(buckle, sleeve)[2] - buckle, axis=1)
            assert away.max() < 0.012, (sex, word, away.max())


def test_the_seams_of_a_quilted_jacket_are_puckered():
    look, hung = worn("puffer", "male")
    garment = told("puffer")
    sheet = toon_clothes.laid_out(hung["top"], toon_clothes.inks(garment), 512)
    part = sheet.part("front")
    line = np.array([(part.u.min(), part.v.mean()), (part.u.max(), part.v.mean())])
    before = sheet.bump.copy()
    toon_outer.puckered(sheet, part, [line], 5)
    form = (sheet.bump - before)[part.box]
    off = np.abs(part.v - part.v.mean())
    assert 0.5 * toon_outer.PUCKERS.high < form.max() <= toon_outer.PUCKERS.high + 1e-6, form.max()
    assert np.abs(form[off > 1.1 * toon_outer.PUCKERS.long]).max() == 0, "gone before the middle of the quilt"


def test_the_cloth_is_gathered_beside_the_belt():
    """Drawn in without a fold it was a box with a strap round it."""
    look, hung = worn("trench", "female")
    cloth = hung["top"].cloth
    belt = cloth.at[np.unique(cloth.pieces["belt"].grid)][:, 2]
    sheet = toon_clothes.laid_out(hung["top"], toon_clothes.inks(told("trench")), 512)
    for name in ("front", "back"):
        lines = toon_outer.beside_the_belt(cloth, name)
        assert len(lines) == 2 and lines[0][:, 1].mean() < lines[1][:, 1].mean(), name
        assert abs(np.diff([line[:, 1].mean() for line in lines])[0] - np.ptp(belt)) < 0.03, name
        part, before = sheet.part(name), sheet.bump.copy()
        toon_outer.puckered(sheet, part, lines, 3, toon_outer.GATHERED)
        form = (sheet.bump - before)[part.box]
        assert 0.5 * toon_outer.GATHERED.high < form.max() <= toon_outer.GATHERED.high + 1e-6
        off = np.abs(part.v[..., None] - [line[:, 1].mean() for line in lines]).min(axis=2)
        assert np.abs(form[off > 1.3 * toon_outer.GATHERED.long]).max(initial=0) == 0, "gone before the breast and the hem"


def test_nothing_from_under_it_comes_through_a_jacket_of_leather():
    """The band of the jeans came out beside the hip, the belt went in under the jacket there, and in the opening one saw the belly under the edge of the shirt."""
    for sex in ("female", "male"):
        look, hung = worn("leather", sex, finer=True)
        top, below = hung["top"], hung["bottom"]
        cloth = top.cloth
        stood, under = (toon_tailor.standing(part.cloth.at, part.follow, look) for part in (top, below))
        skin = toon_tailor.standing(look.skin.points, look.skin.weights, look)
        middle = np.array([0.0, float(np.median(stood[np.unique(cloth.triangles("front", "back")), 1])), 0.0])
        ring = stood[np.unique(cloth.triangles("belt")), 2]
        heights = np.linspace(ring.min() + 0.004, ring.max() - 0.004, 5)
        far = lambda points, faces, at: np.nan_to_num(toon_tailor.rounds(SimpleNamespace(points=points, triangles=faces), middle, toon_tailor.axes_of(toon_tailor.UP), at))
        jacket = far(stood, cloth.triangles("front", "back"), heights)
        belt, jeans = far(stood, cloth.triangles("belt"), heights), far(under, below.cloth.triangles(), heights)
        there = (jacket > 0) & (jeans > 0)
        assert (jacket - jeans)[there].min() > 0.002, (sex, "over the jeans", (jacket - jeans)[there].min())
        assert (belt.max(axis=0) - jacket.max(axis=0)).min() > 0.002, (sex, "its belt over it", (belt.max(axis=0) - jacket.max(axis=0)).min())
        bib = np.unique(cloth.triangles("bib"))
        bib = bib[np.abs(stood[bib, 0]) < 0.05]
        met = toon_tailor.met_from_the_front(SimpleNamespace(points=skin, triangles=look.skin.triangles), stood[bib, 0], stood[bib, 2])
        # And on the shoulders it stays where it was cut, under the collar.
        plain = worn("leather", sex)[1]["top"].cloth
        high = np.unique(cloth.pieces["bib"].grid[-4:])
        assert np.abs(plain.at[high] - cloth.at[high]).max() < 0.001, (sex, "the shirt under the collar")
        open_ = stood[bib, 2] > under[np.unique(below.cloth.triangles()), 2].max() + 0.040
        assert (met[:, 1] - stood[bib, 1])[open_].min() > 0.001, (sex, "the shirt before the skin")


def test_long_folds_go_down_from_the_belt_and_never_up():
    """With short gathers alone the skirt of a belted coat was a flat board: a few soft folds go on down it, not all as long, and none of them up over the breast."""
    v, u = np.meshgrid(np.linspace(0, 0.7, 700), np.linspace(-0.25, 0.25, 500), indexing="ij")
    part = SimpleNamespace(u=u, v=v, px=0.001, box=(slice(None), slice(None)))
    sheet = SimpleNamespace(bump=np.zeros(u.shape, np.float32), colour=np.ones(u.shape + (3,), np.float32))
    line = np.array([(-0.25, 0.45), (0.25, 0.45)])
    toon_outer.puckered(sheet, part, [line], 50, toon_outer.LET_DOWN)
    assert sheet.bump[v > 0.452].max() == 0 < 0.004 < sheet.bump.max()
    reach = [0.45 - v[:, 0][strip.max(axis=1) > 0.0008].min(initial=0.45) for strip in np.array_split(sheet.bump, 8, axis=1)]
    assert max(reach) > 0.15 and max(reach) - min(reach) > 0.05, reach


def test_the_body_of_a_coat_is_pulled_by_the_arms_and_by_its_button():
    """It was a smooth shell; and with folds alike on both sides of the button a star was drawn on it."""
    for kind, sharp in (("overcoat", 1.0), ("leather", 1.5)):
        look, hung = worn(kind, "male")
        cloth, how, m = hung["top"].cloth, hung["top"].how, toon_outer.tailored(look, hung["top"].how)[1]
        sheet = toon_clothes.laid_out(hung["top"], toon_clothes.inks(told(kind)), 512)
        sheet.bump[:] = 0
        toon_outer.strained(sheet, cloth, m, how, sharp)
        for name in ("front", "back"):
            form = sheet.bump[sheet.part(name).box]
            assert np.isfinite(form).all() and 0.0015 < form.max() < 0.0070, (kind, name, form.max())
        part = sheet.part("front")
        left, right = (np.abs(sheet.bump[part.box][np.sign(part.u) == side]).sum() for side in (1, -1))
        assert min(left, right) < 0.95 * max(left, right), (kind, left, right)


def test_a_belt_never_cuts_into_who_wears_it():
    """On a fat man the coat was drawn in at its belt closer than his belly allows: skin and what is worn under it lay outside, over the belt and below it."""
    for sex in SEXES:
        for kind in LONG:
            look, hung = worn(kind, sex, 0.06)
            cloth, follow = hung["top"].cloth, hung["top"].follow
            if "belt" not in cloth.pieces:
                continue
            stood = toon_tailor.standing(cloth.at, follow, look)
            belt = stood[np.unique(cloth.triangles("belt"))]
            middle, heights = np.array([0.0, np.median(belt[:, 1]), 0.0]), np.arange(belt[:, 2].min() - 0.12, belt[:, 2].max() + 0.08, 0.008)
            round_ = lambda points, faces: toon_tailor.rounds(SimpleNamespace(points=points, triangles=faces), middle, toon_tailor.axes_of(toon_tailor.UP), heights)
            coat = round_(stood, cloth.triangles("front", "back"))
            body = toon_tops.without_arms(look)
            body = round_(toon_tailor.standing(body.points, look.skin.weights, look), body.triangles)
            for what, inside in (("body", body), ("top", round_(stood, cloth.triangles("bib")))):
                gap = np.where(np.isfinite(inside) & np.isfinite(coat), coat - inside, 1.0)
                assert gap.min() > 0.0005, (kind, sex, what, round(float(gap.min()), 4), np.round(heights[gap.min(axis=1).argmin()] - belt[:, 2].min(), 3))


def test_the_knitted_cap_covers_the_crown_and_touches_no_brow():
    for times in (1.0, 1.15):
        face = head(times)
        made = toon_beanie.knitted(face, dict(cloth=(150, 40, 40), stripe=(240, 240, 240), pom=(240, 240, 240)))
        points = np.asarray(made.points)
        assert np.isfinite(points).all() and made.triangles <= toon_beanie.TRIANGLES_MOST, made.triangles
        told = (points - face.middle) / face.apart
        assert told[:, 2].max() > face.points[:, 2].max(), "over the crown"
        assert told[told[:, 1] < 0, 2].min() > face.brows[:, 2].mean() - 0.06, "off the brows"
        colour = toon_beanie.painted(made, dict(cloth=(150, 40, 40)), size=128)[0]
        assert np.isfinite(colour).all()


if __name__ == "__main__":
    run_all(globals(), "toon_outer")
