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


def worn(sex, much, kind="bomber"):
    """Somebody in a jacket with so much slack (0: as it was cut)."""
    look = person(sex, whole=True)
    look.collar, look.name = toon_clothes.collar_of(look) if getattr(toon_clothes.GARMENTS["top"][kind], "sewn", False) else toon_clothes.neckline_of(look), "nobody"
    word = {"slack": much} if much else {}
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


def test_the_same_person_gets_the_same_ones():
    one, again = worn("male", 1.0), worn("male", 1.0)
    assert np.array_equal(one.cloth.at, again.cloth.at)


def test_the_finer_mesh_is_whole_and_not_too_heavy():
    part = worn("male", 1.0)
    sheet = toon_clothes.laid_out(part, toon_clothes.inks(told("bomber")), 128)
    points, faces, _, weights = toon_finer.finer(part.cloth, sheet, part.follow)
    assert np.isfinite(points).all() and np.allclose(weights.sum(axis=1), 1, atol=1e-5)
    assert len(faces) < 30000, len(faces)


def test_the_cities_that_say_so_have_it():
    has = {name for name, city in toon_cities.CITIES.items() if city.get("slack")}
    assert has == {"newyork", "berlin", "rome"}, has
    look = toon_cities.look_of("kaua", "newyork_rua")
    assert look["outfit"]["top"]["cut"]["slack"] == toon_slack.MUCH["bomber"]


if __name__ == "__main__":
    run_all(globals(), "toon_slack")
