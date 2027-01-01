"""The slack of jackets, jumpers and T-shirts (`toon_slack`): folds one can see that stay off the ribs and the zip, no cloth turned over at an elbow, and the same person always gets the same ones."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]
import toon_clothes  # noqa: E402
import toon_cities  # noqa: E402
import toon_finer  # noqa: E402
import toon_outfits  # noqa: E402
import toon_slack  # noqa: E402
from test_toon_outer import LEGS, told  # noqa: E402
from toon_dressed import person, run_all  # noqa: E402


def worn(sex, much, kind="bomber", words=None):
    """Somebody in a jacket with so much slack (0: as it was cut)."""
    look = person(sex, whole=True)
    look.collar, look.name = toon_clothes.collar_of(look) if getattr(toon_clothes.GARMENTS["top"][kind], "sewn", False) else toon_clothes.neckline_of(look), "nobody"
    word = words or ({"slack": much} if much else {})
    toon_outfits.OUTFITS["nobody"] = {"top": {**told(kind), "cut": word, "firm": word}, "bottom": LEGS}
    return toon_clothes.hung_on(look)["top"]


def test_the_folds_are_seen_and_keep_off_the_ribs_and_the_neck():
    for sex in ("female", "male"):
        plain, slack = worn(sex, 0), worn(sex, 1.0)
        far = np.linalg.norm(slack.cloth.at - plain.cloth.at, axis=1)
        front = slack.cloth.pieces["front"].grid
        assert 0.008 < far[front].max() < 0.045, (sex, far[front].max())
        assert far[front[0]].max() < 0.0005 and far[np.unique(slack.cloth.triangles("band"))].max() < 0.0005, (sex, "the hem and the band lie as they did")
        for name in ("left", "right"):
            grid = slack.cloth.pieces[name].grid
            assert far[grid].max() > 0.004 and far[grid[0]].max() < 0.0005, (sex, name, far[grid].max())


def test_no_cloth_is_turned_over():
    """At the crook of the elbow the way out went from that of the one bone to that of the other in a step, and one looked into the sleeve there."""
    for sex in ("female", "male"):
        plain, slack = worn(sex, 0), worn(sex, 1.0)
        for name in ("left", "right", "front", "back"):
            faces = slack.cloth.triangles(name)
            ways = [np.cross(*(at[faces[:, k]] - at[faces[:, 0]] for k in (1, 2))) for at in (plain.cloth.at, slack.cloth.at)]
            turned = (ways[0] * ways[1]).sum(axis=1) < 0
            assert not turned.any(), (sex, name, int(turned.sum()))


def test_a_tailored_sleeve_has_folds_at_the_crook_alone():
    """Leather and the wool of a coat: the outline of the sleeve breaks at the elbow; its cuff hangs open and smooth, the trunk lies as it was cut, and no cloth is turned over."""
    for kind, sex in (("leather", "female"), ("leather", "male"), ("overcoat", "male")):
        plain, folded = (worn(sex, 0, kind, {"finer": 1.0, "sleeve_slack": much}) for much in (0, toon_slack.SLEEVES[kind]))
        cloth, far = folded.cloth, np.linalg.norm(folded.cloth.at - plain.cloth.at, axis=1)
        sleeves = np.unique(cloth.triangles("left", "right"))
        assert far[np.setdiff1d(np.unique(cloth.triangles("front", "back")), sleeves)].max() < 1e-6, (kind, sex)
        assert np.array_equal(np.nan_to_num(cloth.off_the_line["front"]), np.nan_to_num(getattr(plain.cloth, "off_the_line", cloth.off_the_line)["front"])), (kind, sex, "a coat keeps the folds it hangs in")
        for name in ("left", "right"):
            grid = cloth.pieces[name].grid
            assert 0.004 < far[grid].max() < 0.020 and far[grid[:3]].max() < 0.002, (kind, sex, name, far[grid].max(), far[grid[:3]].max())
            faces = cloth.triangles(name)
            ways = [np.cross(*(at[faces[:, k]] - at[faces[:, 0]] for k in (1, 2))) for at in (plain.cloth.at, cloth.at)]
            assert not ((ways[0] * ways[1]).sum(axis=1) < 0).any(), (kind, sex, name)


def test_the_same_person_gets_the_same_ones():
    one, again = worn("male", 1.0), worn("male", 1.0)
    assert np.array_equal(one.cloth.at, again.cloth.at)


def test_the_finer_mesh_is_whole_and_not_too_heavy():
    part = worn("male", 1.0)
    sheet = toon_clothes.laid_out(part, toon_clothes.inks(told("bomber")), 128)
    points, faces, _, weights = toon_finer.finer(part.cloth, sheet, part.follow)
    assert np.isfinite(points).all() and np.allclose(weights.sum(axis=1), 1, atol=1e-5)
    assert len(faces) < 30000, len(faces)


def test_a_fold_ends_in_a_narrow_crease_that_spares_the_ribs():
    """The hollows alone were smudges: the darkest of a crease is narrower than its fold by far, and none runs onto the ribs."""
    slack = worn("male", 1.0).cloth.slack
    turn, up = np.meshgrid(np.radians(np.linspace(20, 100, 400)), np.linspace(slack.low, slack.pit, 500))
    at = np.stack([slack.middle[0] + slack.wide * np.sin(turn), slack.middle[1] - slack.wide * np.cos(turn), up], axis=-1)
    deep = toon_slack.on_the_trunk(at, slack, creases=True)
    assert 0.5 < deep.max() <= 1 and deep.min() >= 0, deep.max()
    assert 0.01 < (deep > 0.4).mean() < 0.15, (deep > 0.4).mean()
    assert deep[up < slack.low + 0.012].max() < 0.01


def test_no_fold_bends_the_strip_of_a_pocket():
    for sex in ("female", "male"):
        cloth = worn(sex, 1.0).cloth
        assert len(cloth.slack.pockets) == 2, sex
        for turn, low, high in cloth.slack.pockets:
            up = cloth.slack.low + np.linspace(low, high, 30)
            at = np.stack([cloth.slack.middle[0] + cloth.slack.wide * np.sin(np.radians(turn)) * np.ones(30), cloth.slack.middle[1] - cloth.slack.wide * np.cos(np.radians(turn)) * np.ones(30), up], axis=-1)
            assert np.ptp(toon_slack.on_the_trunk(at, cloth.slack)) < 0.0035, (sex, turn, np.ptp(toon_slack.on_the_trunk(at, cloth.slack)))


def test_the_cities_that_say_so_have_it():
    has = {name for name, city in toon_cities.CITIES.items() if city.get("slack")}
    assert has == {"newyork", "berlin", "rome"}, has
    look = toon_cities.look_of("kaua", "newyork_rua")
    assert look["outfit"]["top"]["cut"]["slack"] == toon_slack.MUCH["bomber"]


if __name__ == "__main__":
    run_all(globals(), "toon_slack")
