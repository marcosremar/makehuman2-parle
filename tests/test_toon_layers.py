"""What is worn for the weather, for sport and for work (`tools/toon_layers.py`), and how tops and trousers lie on one another, on the made-up person of `toon_dressed.py`: run with
`python tests/test_toon_layers.py` (numpy only; a few minutes)."""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_city  # noqa: E402
import toon_clothes  # noqa: E402
import toon_finer  # noqa: E402
import toon_layers  # noqa: E402
import toon_outfits  # noqa: E402
import toon_tailor  # noqa: E402
from toon_dressed import person, run_all, struck  # noqa: E402

COLOURS = dict(cloth=(60, 120, 200), trim=(230, 60, 50), side=(240, 240, 240), zip=(200, 200, 60), button=(20, 20, 20), lining=(250, 160, 40), cord=(240, 240, 240), apron=(40, 170, 80))
LEGS = dict(kind="trousers", pattern="plain", colours=dict(cloth=(190, 170, 130)))


@functools.lru_cache(maxsize=None)
def worn(kind, sex, apron=False, legs="trousers"):
    """Somebody whole in one of these over trousers, hung as the clothes step hangs it: (the person, {"top", "bottom"})."""
    look = person(sex, whole=True)
    look.collar, look.name = toon_clothes.collar_of(look) if getattr(toon_clothes.GARMENTS["top"][kind], "sewn", False) else toon_clothes.neckline_of(look), "nobody"
    about = toon_clothes.GARMENTS["top"][kind]
    colours = {word: COLOURS[word] for word in {*about.colours, "cloth", "trim"} | ({"apron"} if apron else set())}
    toon_outfits.OUTFITS["nobody"] = {"top": dict(kind=kind, pattern="plain", colours=colours, cut=dict(apron=dict(long=0.8)) if apron else {}), "bottom": {**LEGS, "kind": legs}}
    return look, toon_clothes.hung_on(look)


def stands(look, part):
    return toon_tailor.standing(part.cloth.at, part.follow, look)


def round_at(look, points, triangles, height):
    """How far a surface goes from the middle of the hips at a height, all round (`toon_tailor.ANGLES`)."""
    surface = SimpleNamespace(points=points, triangles=triangles)
    return toon_tailor.filled(toon_tailor.rounds(surface, np.array([0, look.joints["Hips"][1], 0.0]), toon_tailor.axes_of(toon_tailor.UP), np.array([height])))[0]


def test_each_of_them_can_be_cut_and_painted():
    for sex in ("female", "male"):
        for kind in toon_layers.KINDS:
            look, hung = worn(kind, sex)
            part, garment = hung["top"], toon_outfits.OUTFITS["nobody"]
            cloth = part.cloth
            # (The end of a cord is one place, and the numbers left over there stand for nothing.)
            used = np.unique(cloth.triangles())
            assert np.isfinite(cloth.at[used]).all() and len(cloth.triangles()) < 7500, (kind, sex, len(cloth.triangles()))
            assert np.allclose(part.follow[used].sum(axis=1), 1, atol=1e-5) and ((part.follow[used] > 1e-6).sum(axis=1) <= 4).all(), (kind, sex, "four weights to a place")
            told = dict(kind=kind, pattern="plain", colours={word: COLOURS[word] for word in {*toon_layers.KINDS[kind].colours, "cloth", "trim"}})
            sheet = toon_clothes.laid_out(part, toon_clothes.inks(told), 256)
            toon_clothes.painted(hung, "top", told, sheet, toon_clothes.inks(told))
            assert np.isfinite(sheet.colour).all() and np.isfinite(sheet.bump).all(), (kind, sex, garment)


def test_long_sleeves_reach_the_wrist_and_those_of_a_tunic_do_not():
    for sex in ("female", "male"):
        for kind in toon_layers.KINDS:
            look, hung = worn(kind, sex)
            elbow, wrist = look.joints["LeftForeArm"], look.joints["LeftHand"]
            grid = hung["top"].cloth.pieces["left"].grid
            end = hung["top"].cloth.at[grid[0, :-1]].mean(axis=0)
            share = (end - elbow) @ (wrist - elbow) / ((wrist - elbow) @ (wrist - elbow))
            assert share < 0 if kind == "scrubs" else 0.80 < share < 1.05, (kind, sex, share)


def test_ribs_close_the_hem_on_the_hips():
    """A jumper ends in ribs that lie on the trousers, and over them it is wider: hung like a T-shirt it was a bell."""
    for sex in ("female", "male"):
        off = {}
        for kind in ("jumper", "tee"):
            look, hung = worn(kind, sex)
            top, legs = hung["top"], hung["bottom"]
            at = lambda up: round_at(look, top.cloth.at, top.cloth.triangles("front", "back"), top.cut.hem + up)
            off[kind] = at(0.014) - round_at(look, legs.cloth.at, legs.cloth.triangles("left", "right"), top.cut.hem + 0.014)
            if kind == "jumper":
                over = at(top.how["ribbed"] + 0.030) - at(0.014)
        assert off["jumper"].max() < 0.020 and off["jumper"].mean() < off["tee"].mean(), (sex, off["jumper"].max(), off["jumper"].mean(), off["tee"].mean())
        assert np.median(over) > 0.002, (sex, "the cloth falls over its ribs", np.median(over))


def test_a_top_falls_on_the_seat_and_not_past_it():
    """Behind, the hem of a T-shirt hangs off the seat by two fingers and not by a hand."""
    for sex in ("female", "male"):
        look, hung = worn("tee", sex)
        top, legs = hung["top"], hung["bottom"]
        behind = np.abs(toon_tailor.ANGLES) > np.radians(140)
        height = top.cut.hem + 0.012
        off = round_at(look, top.cloth.at, top.cloth.triangles("front", "back"), height) - round_at(look, legs.cloth.at, legs.cloth.triangles("left", "right"), height)
        assert 0.002 < off[behind].min() and off[behind].max() < 0.036, (sex, off[behind].min(), off[behind].max())


def test_the_hem_of_a_tee_rests_on_the_hips_of_who_stands():
    """Beside the hips it lies on the trousers, and it follows the waist over them: it was the end of a cone, with a corner that floated off each hip."""
    for sex in ("female", "male"):
        look, hung = worn("tee", sex)
        top, legs = hung["top"], hung["bottom"]
        at, below = stands(look, top), stands(look, legs)
        hem = np.median(at[top.cloth.pieces["front"].grid[0]][:, 2])
        side = np.abs(np.abs(toon_tailor.ANGLES) - np.pi / 2) < np.radians(20)
        off = round_at(look, at, top.cloth.triangles("front", "back"), hem + 0.012) - round_at(look, below, legs.cloth.triangles("left", "right"), hem + 0.012)
        assert 0.001 < off[side].min() and off[side].max() < 0.016, (sex, off[side].min(), off[side].max())


def test_the_hem_stays_folded_in():
    """The edge that is turned in lies inside of the cloth all round after that was drawn on the seat: it came out through it as a ragged light line."""
    for sex in ("female", "male"):
        for kind in ("tee", "jumper", "scrubs"):
            look, hung = worn(kind, sex)
            cloth = hung["top"].cloth
            for at in (cloth.at, stands(look, hung["top"])):
                wall = SimpleNamespace(points=at, triangles=cloth.triangles("front", "back"))
                normal = toon_tailor.normals_of(at, wall.triangles)
                edge = at[cloth.pieces["hem"].grid[0]]
                triangle, shares, place = toon_tailor.near(edge, wall)
                out = ((edge - place) * (shares[:, :, None] * normal[wall.triangles[triangle]]).sum(axis=1)).sum(axis=1)
                assert out.max() < 0, (kind, sex, out.max())


def test_trousers_go_up_far_enough_under_what_hangs_over_them():
    """Who sits or bends lifts the hem behind: with three centimetres of trousers under it one saw a strip of the back."""
    for sex in ("female", "male"):
        look, hung = worn("tee", sex)
        top, legs = hung["top"], hung["bottom"]
        edge = legs.cloth.at[np.concatenate([legs.cut.left[-1], legs.cut.right[-1]])]
        assert edge[:, 2].min() - top.cut.hem > 0.050, (sex, edge[:, 2].min() - top.cut.hem)


def test_the_legs_meet_under_the_fork():
    """From the fork ten centimetres down no light falls through between the legs of trousers on who stands."""
    for sex in ("female", "male"):
        look, hung = worn("tee", sex)
        legs = hung["bottom"]
        at, cut = stands(look, legs), legs.cut
        fork = at[cut.left[cut.low]][:, 2].min()
        for grid, side in ((cut.left, 1), (cut.right, -1)):
            rings = at[grid[:cut.low + 1]]
            some = rings[..., 2].mean(axis=1) > fork - 0.045
            inner = (side * rings[some][..., 0]).min(axis=1)
            assert some.sum() >= 2 and inner.max() < 0.0015, (sex, side, inner)


def test_an_apron_hangs_before_the_legs():
    """No cloth of the trousers or of the top stands before an apron, on who stands; it is level at its hem; and the thighs take it along."""
    for sex in ("female", "male"):
        look, hung = worn("long_tee", sex, apron=True)
        top, legs = hung["top"], hung["bottom"]
        at, grid = stands(look, top), top.cloth.pieces["apron"].grid
        places = at[grid[1:-1, 2:-2].ravel()]
        corners = np.concatenate([stands(look, legs)[legs.cloth.triangles()], at[top.cloth.triangles("front", "back")]])
        ways = np.tile([0.0, -1.0, 0.0], (len(places), 1))
        assert struck(places, ways, corners, 0.0002, 0.05).mean() < 0.01, (sex, struck(places, ways, corners, 0.0002, 0.05).sum(), len(places))
        assert np.ptp(at[grid[0]][:, 2]) < 0.012, (sex, "level", np.ptp(at[grid[0]][:, 2]))
        thighs = top.follow[grid[0]][:, [look.bones.index("LeftUpLeg"), look.bones.index("RightUpLeg")]].sum(axis=1)
        assert thighs.min() > 0.9 and "apron band" in top.cloth.pieces, (sex, thighs.min())


def test_a_cook_can_wear_a_pleated_apron():
    """That is tied on when the jacket is told already how its mesh is parted (`toon_finer`): its pieces have to be told too, or there is no garment at all."""
    look = person("male", whole=True)
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    toon_outfits.OUTFITS["nobody"] = {"top": toon_city.aproned(dict(kind="whites", pattern="plain", colours={word: COLOURS[word] for word in ("cloth", "trim", "button")}, cut=dict(finer=1.0)), (120, 30, 50)), "bottom": LEGS}
    top = toon_clothes.hung_on(look)["top"]
    assert set(top.cloth.pieces) <= set(top.cloth.finer), set(top.cloth.pieces) - set(top.cloth.finer)
    assert all(np.isfinite(places).any() for places in toon_finer.parted_places(top.cloth, top.cloth.finer).values())


def test_what_is_carried_back_to_rest_stands_where_it_was():
    look, hung = worn("tee", "male")
    part = hung["bottom"]
    places = stands(look, part)
    assert np.abs(toon_layers.at_rest(places, part.follow, look) - part.cloth.at).max() < 1e-9


def test_a_hood_lies_on_the_shoulders_alike_on_both_sides():
    for sex in ("female", "male"):
        for kind in ("hoodie", "raincoat"):
            look, hung = worn(kind, sex)
            cloth = hung["top"].cloth
            hood = cloth.at[cloth.pieces["hood"].grid]
            assert np.abs(hood - hood[:, ::-1] * (-1, 1, 1)).max() < 1e-6, (kind, sex)
            assert hood[..., 2].max() < look.joints["Head"][2] + 0.03 and hood[0, :, 2].min() > look.joints["Spine"][2], (kind, sex, hood[..., 2].max(), hood[0, :, 2].min())


def test_a_tunic_is_open_in_a_point():
    """Its neckline goes down farther than that of a T-shirt, and is a V, if a soft one, and no U: half way out from the middle it has gone up a good part of the way."""
    for sex in ("female", "male"):
        low, share = {}, {}
        for kind in ("scrubs", "tee"):
            look, hung = worn(kind, sex)
            line = hung["top"].cloth.at[hung["top"].cut.neck]
            low[kind] = line[:, 2].min()
            front = line[line[:, 1] < line[:, 1].mean()]
            half = np.interp(0.5 * np.abs(front[:, 0]).max(), *zip(*sorted(zip(np.abs(front[:, 0]), front[:, 2]))))
            share[kind] = (half - front[:, 2].min()) / np.ptp(front[:, 2])
        assert low["scrubs"] < low["tee"] - 0.025 and share["tee"] + 0.05 < share["scrubs"] < 0.72, (sex, low, share)


if __name__ == "__main__":
    run_all(globals(), "toon_layers")
