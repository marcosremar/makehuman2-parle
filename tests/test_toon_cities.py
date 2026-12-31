"""The looks of other cities and what they wear over their clothes, without Blender (`tools/toon_cities.py`, `toon_scarves`, `toon_berets`): `python tests/test_toon_cities.py`.

What one would see: somebody who cannot be dressed for a city; an outfit the rules object to; a shirt whose print is not drawn; a hat on a head full of hair; a scarf that is inside out, or sinks into
the neck or the clothes it lies on; a sash with a spike; a beret over the eyes."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "tools")]
import toon_berets as berets  # noqa: E402
import toon_cities as cities  # noqa: E402
import toon_city as common  # noqa: E402
import toon_clothes  # noqa: E402
import toon_people  # noqa: E402
import toon_prints  # noqa: E402
import toon_scarves as scarves  # noqa: E402
import toon_tailor  # noqa: E402
import toon_wardrobe as wardrobe  # noqa: E402
from test_toon_worn import head  # noqa: E402
from toon_egg import BROW, CROWN, fan  # noqa: E402

PEOPLE = list(wardrobe.PEOPLE_BY_NAME)
LOOKS = {(who, word): cities.look_of(who, word) for who in PEOPLE for word in cities.SITUATIONS}


def test_everybody_can_be_dressed_for_every_city():
    assert {"paris", "barcelona", "lisbon"} <= set(cities.CITIES)
    for name, city in cities.CITIES.items():
        assert len(city["looks"]) >= 6 and all(told["called"] and callable(told["of"]) for told in city["looks"].values()), name
    assert not [(key, what) for key, look in LOOKS.items() for what in cities.objections(look, key[1])]


def test_every_garment_is_one_that_can_be_made_for_who_wears_it():
    """A kind that is not cut for women or for men would be left out without a word, and a plain T-shirt or bare legs be there instead."""
    for (who, word), look in LOOKS.items():
        sex = "female" if wardrobe.about(who).her else "male"
        for part, garment in look["outfit"].items():
            how = getattr(toon_clothes.GARMENTS[part][garment["kind"]], "how", {}) if garment else {}
            assert sex in how or not {"female", "male"} & set(how), (who, word, garment["kind"])


def test_every_print_is_drawn():
    for name in cities.PRINTS:
        assert (toon_prints.FOLDER / f"{name}.png").exists() and name in toon_prints.WIDE and name.split("-")[0] in cities.CITIES, name


def test_a_name_with_a_low_line_is_a_look_of_a_city():
    assert toon_people.in_words("ana", "paris_cafe")["worn"] == cities.look_of("ana", "paris_cafe")["worn"]
    try:
        cities.look_of("ana", "paris_moon")
    except KeyError as wrong:
        assert "paris_cafe" in str(wrong)
    else:
        raise AssertionError("a look that is not there")


def test_one_hat_at_a_time_and_none_on_a_head_full_of_hair():
    for (who, word), look in LOOKS.items():
        hats = [one for one in common.HATS if (look.get("worn") or {}).get(one)]
        assert len(hats) <= 1, (who, word, hats)
        usual = wardrobe.kept(who)
        assert not (hats and common.curly(wardrobe.about(who))) or hats[0] in usual, (who, word, hats)


def test_trousers_unlike_the_jacket():
    near, far = toon_people.trousers((60, 60, 70)), toon_people.trousers((200, 190, 160))
    assert common.unlike((64, 60, 66), near, far) is far and common.unlike((220, 60, 60), near, far) is near and common.unlike((64, 60, 66), near) is near


def test_the_command():
    run = lambda *words: subprocess.run([sys.executable, str(ROOT / "tools" / "toon_cities.py"), *words], capture_output=True, text=True)
    assert json.loads(run("--who", "ana", "--for", "lisbon_fado").stdout)["as"] == "parle-ana-lisbon_fado"
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "cities.json"
        assert run("--who", "ana", "rafael", "--json", str(file)).returncode == 0
        told = json.loads(file.read_text(encoding="utf-8"))
        assert set(told["people"]) == {"ana", "rafael"} and set(told["people"]["ana"]) == set(told["situations"]) == set(cities.SITUATIONS)


# ---- over the clothes

def pillar(widths, deep=0.75, belly=0.0):
    """A made-up trunk with a neck: (height, how wide) from below, `deep` times as deep; `belly` stands out before it."""
    heights = np.linspace(widths[0][0], widths[-1][0], 90)
    wide = np.interp(heights, *np.array(widths).T)
    turn = 2 * np.pi * np.arange(72) / 72
    bulge = belly * np.exp(-((heights - 1.0) / 0.10) ** 2)[:, None] * np.maximum(np.cos(turn), 0) ** 2
    points = np.stack([wide[:, None] * np.sin(turn), -deep * wide[:, None] * np.cos(turn) - bulge, np.repeat(heights[:, None], 72, axis=1)], axis=-1)
    row, column = np.meshgrid(np.arange(89), np.arange(72), indexing="ij")
    a, b = row * 72 + column, row * 72 + (column + 1) % 72
    return points.reshape(-1, 3), np.concatenate([np.stack([a, b, b + 72], -1).reshape(-1, 3), np.stack([a, b + 72, a + 72], -1).reshape(-1, 3)])


TRUNK = ((0.80, 0.16), (1.00, 0.13), (1.30, 0.17), (1.40, 0.15), (1.43, 0.075), (1.46, 0.055), (1.56, 0.055))


def is_a_whole_cloth(made, most):
    assert np.isfinite(made.points).all() and made.triangles <= most and made.uv.min() >= 0 and made.uv.max() <= 1
    sides = {}
    for face in made.faces:
        for one, two in zip(face, face[1:] + face[:1]):
            sides[one, two] = sides.get((one, two), 0) + 1
    assert max(sides.values()) == 1 and all((two, one) in sides for one, two in sides), "no holes, and every face looks the same way as the one beside it"
    at = made.points[fan(made.faces)] - made.points.mean(axis=0)
    assert np.einsum("ij,ij->i", at[:, 0], np.cross(at[:, 1], at[:, 2])).sum() > 0, "seen from outside"


def off(points, body):
    """How far points are out of a pillar (metres), from the nearest place of it."""
    surface = SimpleNamespace(points=body[0], triangles=body[1])
    triangle, _, place = toon_tailor.near(points, surface)
    corners = body[0][body[1][triangle]]
    out = toon_tailor.unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    return np.einsum("ij,ij->i", points - place, out)


def test_a_scarf_lies_round_the_neck():
    body = pillar(TRUNK)
    neck = scarves.foot_of_the_neck(*body, np.array([0, 0, 1.42]), np.array([0, 0, 1.56]))
    assert 1.41 < neck.base[2] < 1.47, neck.base
    for told in (dict(), dict(small=True), dict(tucked=True), dict(long=0.75, thick=0.8)):
        made = scarves.scarf(neck, body, 0.5, {**scarves.SCARF, **told})
        is_a_whole_cloth(made, scarves.TRIANGLES_MOST["scarf"])
        # Its lowest coil goes into the shoulders, where nobody looks; round the neck none of it is in the skin.
        away = off(made.points, body)[made.points[:, 2] > neck.base[2] + 0.015]
        assert len(away) > 100 and away.min() > -0.002 and away.max() < 0.06, (told, away.min(), away.max())
        low = made.points[:, 2].min()
        assert low > 1.36 if told.get("tucked") else low < 1.40, (told, low)
    longer, short = (scarves.scarf(neck, body, 0.5, {**scarves.SCARF, "long": long}).points[:, 2].min() for long in (0.75, 0.40))
    assert 0.12 < short - longer < 0.22


def test_the_flowers_of_a_shawl_are_stitched_on_and_not_squeezed():
    pixel = 0.001
    u, v = np.meshgrid((np.arange(620) + 0.5) * pixel, (np.arange(200) + 0.5) * pixel)
    plain = np.ones((*u.shape, 3), np.float32) * np.array((0.5, 0.1, 0.2), np.float32)
    told = dict(petals=((226, 104, 92), (238, 200, 150)), heart=(250, 222, 130), leaf=(96, 128, 74))
    out = scarves.flowered(plain, u, v, told)
    sewn = np.abs(out - plain).max(axis=-1) > 0.08
    assert (out >= 0).all() and (out <= 1).all() and (plain == plain[0, 0]).all(), "what it is given stays as it is"
    assert 0.05 < sewn.mean() < 0.40, "flowers on cloth, and not a cloth of flowers"
    assert sewn[:60].mean() > 1.5 * sewn[100:].mean(), "most of them along the hem"
    # Where the cloth is half as long, the map is stretched by half: there the flowers stay as tall as they were.
    half = scarves.flowered(plain, u, v * 0.5, told)
    assert abs((np.abs(half - plain).max(axis=-1) > 0.08)[:80].mean() - sewn[:40].mean()) < 0.02


def test_a_shawl_lies_over_the_shoulders():
    body = pillar(TRUNK)
    neck = scarves.foot_of_the_neck(*body, np.array([0, 0, 1.42]), np.array([0, 0, 1.56]))
    made = scarves.shawl(neck, body, scarves.SHAWL)
    is_a_whole_cloth(made, scarves.TRIANGLES_MOST["shawl"])
    cloth = made.points[:made.cloth]
    assert off(cloth, body).min() > -0.004
    front, back = cloth[(np.abs(cloth[:, 0]) < 0.05) & (cloth[:, 1] < 0)], cloth[(np.abs(cloth[:, 0]) < 0.05) & (cloth[:, 1] > 0)]
    assert back[:, 2].min() < cloth[np.abs(cloth[:, 0]) > 0.15][:, 2].min() - 0.08, "a point down the back"
    assert np.abs(front[:, 0]).min() > 0.005, "open in front"


def test_a_sash_lies_round_the_waist_also_over_a_belly():
    for belly in (0.0, 0.08):
        for told in (dict(), dict(side=-1), dict(end=0), dict(buckle=(200, 180, 90), high=0.035, end=0)):
            body = pillar(TRUNK, belly=belly)
            made = scarves.sash(np.array([0, -belly / 2, 1.0]), body, {**scarves.SASH, **told})
            is_a_whole_cloth(made, scarves.TRIANGLES_MOST["sash"])
            # The first turn of 11 points at each angle; the ends hang straight down before what goes in under a belly.
            away = off(made.points[:52 * 11], body)
            assert away.min() > -0.004 and away.max() < 0.045, (belly, told, away.min(), away.max())


def test_no_button_is_half_under_a_sash():
    """A button that would be cut by the edge of the cloth has it move up or down, till all of the button is under it or free."""
    trunk = pillar(TRUNK)
    for high in np.linspace(0.93, 1.07, 8):
        turn = 2 * np.pi * np.arange(8) / 8
        before = trunk[0][np.abs(trunk[0][:, 2] - high) < 0.01][:, 1].min()
        button = np.concatenate([[[0, before - 0.003, high]], np.stack([0.006 * np.sin(turn), np.full(8, before - 0.002), high + 0.006 * np.cos(turn)], axis=1)])
        many = len(trunk[0])
        body = np.concatenate([trunk[0], button]), np.concatenate([trunk[1], [(many, many + 1 + k, many + 1 + (k + 1) % 8) for k in range(8)]])
        assert len(scarves.little(*body, ((-0.03, before - 0.02, 0.8), (0.03, before + 0.05, 1.2)))) == 1
        cloth = scarves.sash(np.array([0, 0, 1.0]), body, {**scarves.SASH, "end": 0}).points
        cloth = cloth[(np.abs(cloth[:, 0]) < 0.02) & (cloth[:, 1] < 0)][:, 2]
        assert min(abs(cloth.min() - high), abs(cloth.max() - high)) > 0.009, (high, cloth.min(), cloth.max())


def test_one_place_too_far_out_makes_no_spike():
    far = np.full((3, 52), 0.15)
    far[:, 13] = 0.30
    assert scarves.without_spikes(far).max() < 0.17


def test_soft_hats_sit_over_the_brows():
    face = head()
    for kind in berets.NAMES:
        for told in (dict(), dict(side=-1), dict(wide=0.85)):
            made = berets.soft_hat(face, dict(kind=kind, cloth=(150, 30, 40), **told))
            assert np.isfinite(made.points).all() and made.triangles <= berets.TRIANGLES_MOST, kind
            front = made.points[(np.abs(made.points[:, 0]) < 0.03) & (made.points[:, 1] < -0.10)]
            assert front[:, 2].min() > BROW - 0.004 and made.points[:, 2].max() > CROWN, (kind, front[:, 2].min(), made.points[:, 2].max())
            assert np.ptp(made.points[:, 0]) > 0.15


if __name__ == "__main__":
    from toon_dressed import run_all

    run_all(globals(), "toon_cities")
