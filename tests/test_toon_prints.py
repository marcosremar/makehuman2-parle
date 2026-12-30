"""Prints and badges (`tools/toon_prints.py`): run with `python tests/test_toon_prints.py` (numpy only; it takes some seconds).

A flat piece of cloth stands for a garment. What must hold: a shape has the size it says; pictures lie in even rows out from the middle, none cut by an
edge, and level on who stands, not on the cloth as it lies at rest."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_people  # noqa: E402
import toon_prints as prints  # noqa: E402
from toon_tailor import Cloth, Sheet, spread  # noqa: E402
from toon_dressed import run_all  # noqa: E402

GROUND, INK = np.array([0.1, 0.5, 0.5], np.float32), np.array([1.0, 1.0, 1.0], np.float32)


def flat(wide=0.40, tall=0.50, rows=10, columns=8, lean=0.0):
    """A piece `front`, flat, its lower corners cut off, on a map; who stands holds its right side higher by `lean` metres a metre."""
    cloth = Cloth()
    row, column = np.mgrid[0:rows + 1, 0:columns + 1]
    grid = cloth.piece("front", np.full(row.shape, -1), (row > 0) | ((column > 0) & (column < columns)))
    u, v = wide * (column / columns - 0.5), tall * row / rows
    cloth.at[grid[grid >= 0]] = np.stack([u, np.full(u.shape, -0.1), v + 1.0], axis=-1)[grid >= 0]
    cloth.pieces["front"].uv = np.where((grid >= 0)[..., None], np.stack([u, v], axis=-1), np.nan)
    sheet = Sheet(cloth, GROUND, size=512)
    stood = cloth.at + np.stack([np.zeros(len(cloth.at)), np.zeros(len(cloth.at)), lean * cloth.at[:, 0]], axis=1)
    places, sheet.there = spread(sheet, np.concatenate([cloth.at, stood], axis=1))
    sheet.places, sheet.stood = places[..., :3], places[..., 3:]
    return cloth, sheet


def inked(sheet):
    """The places (u, v) of the piece that are not the colour of the cloth."""
    part = sheet.part("front")
    ink = np.abs(sheet.colour[part.box] - GROUND).max(axis=2) > 0.25
    return part, np.stack([part.u[ink], part.v[ink]], axis=1)


def test_a_shape_has_the_size_it_says():
    line = np.linspace(-0.8, 0.8, 321)
    u, v = np.meshgrid(line, line)
    for name in ("palm", "blossom", "diamond", "round_", "SHIELD"):
        inside = getattr(prints, name)(u, v) < 0
        tall, wide = np.ptp(v[inside]), np.ptp(u[inside])
        assert 0.80 < tall < 1.10 and 0.60 < wide < 1.10 and abs(v[inside].max() + v[inside].min()) < 0.12, (name, tall, wide)
        assert not inside[[0, -1]].any() and not inside[:, [0, -1]].any(), name
    # What goes on a badge has room round it there.
    for mark in (prints.STAR, prints.leaflet):
        assert prints.SHIELD(u, v)[mark(u, v) < 0].max() < -0.08
    drawn_in = prints.smaller(prints.diamond, 0.1)(u, v) < 0
    assert (prints.diamond(u, v)[drawn_in] < -0.0999).all() and drawn_in.any()


def test_how_far_inside_an_outline():
    square = np.array([[(0, 0), (1, 0)], [(1, 0), (1, 1)], [(1, 1), (0, 1)], [(0, 1), (0, 0)]], float)
    assert np.allclose(prints.within(square, np.array([(0.5, 0.5), (0.1, 0.5), (0.5, 1.2), (-0.3, 0.5), (2.0, 0.2)])), [0.5, 0.1, -0.2, -0.3, -1.0])
    cloth, _ = flat()
    rim = prints.rim_of(cloth.pieces["front"])
    assert prints.within(rim, np.array([(-0.19, 0.01)]))[0] < 0 < prints.within(rim, np.array([(-0.19, 0.06)]))[0], "a corner that is cut off is outside"
    assert np.allclose(prints.placed(cloth, "front", np.array([(0.03, 0.21), (-0.11, 0.33)])), [(0.03, -0.1, 1.21), (-0.11, -0.1, 1.33)], atol=1e-9)


def test_a_print_lies_in_rows_and_no_edge_cuts_it():
    for lean in (0.0, 0.12):
        cloth, sheet = flat(lean=lean)
        prints.printed(sheet, cloth, [[(prints.round_, INK)]], (0.02, 0.02), (0.10, 0.08), 0.06)
        part, ink = inked(sheet)
        up = ink[:, 1] + lean * ink[:, 0]
        row = np.round((up - 0.06) / 0.08)
        assert set(row.astype(int)) == set(range(6)) and np.abs(up - 0.06 - 0.08 * row).max() < 0.0125, "level on who stands"
        aside = ink[:, 0] / 0.10 - 0.5 * (row % 2)
        assert np.abs(aside - np.round(aside)).max() < 0.13, "even steps out from the middle, every other row between those of the last"
        assert prints.within(prints.rim_of(cloth.pieces["front"]), ink).min() > 0.004, "whole, each of them"
        # One that may be cut goes on to the edge.
        prints.printed(sheet, cloth, [[(prints.round_, INK)]], (0.02, 0.02), (0.10, 0.08), 0.06, start=0.02, whole=False)
        assert prints.within(prints.rim_of(cloth.pieces["front"]), inked(sheet)[1]).min() < 0.002


def test_pictures_take_turns():
    cloth, sheet = flat()
    red, blue = np.array([1.0, 0.0, 0.0], np.float32), np.array([0.0, 0.0, 1.0], np.float32)
    prints.printed(sheet, cloth, [[(prints.round_, red)], [(prints.round_, blue)]], (0.02, 0.02), (0.06, 0.05), 0.06)
    colour = sheet.colour[sheet.part("front").box]
    share = (np.abs(colour - red).max(axis=2) < 0.1).sum() / (np.abs(colour - blue).max(axis=2) < 0.1).sum()
    assert 0.6 < share < 1.6, share


def test_a_picture_keeps_its_shape_where_the_map_is_stretched():
    # The map of a garment gives way over the chest: here it is a third shorter than the cloth, narrower, and leans.
    cloth, sheet = flat()
    piece = cloth.pieces["front"]
    true = np.array([[0.90, 0.12], [0.0, 0.66]])
    piece.uv = piece.uv @ true.T
    sheet = Sheet(cloth, GROUND, size=512)
    places, sheet.there = spread(sheet, np.concatenate([cloth.at, cloth.at], axis=1))
    sheet.places, sheet.stood = places[..., :3], places[..., 3:]
    prints.printed(sheet, cloth, [[(prints.round_, INK)]], (0.03, 0.03), (0.09, 0.05), 0.05)
    _, ink = inked(sheet)
    body = prints.placed(cloth, "front", ink)[:, [0, 2]]
    left = np.ones(len(body), bool)
    count = 0
    while left.any():
        near_ = left & (np.linalg.norm(body - body[left][0], axis=1) < 0.045)
        one = body[near_ & (np.linalg.norm(body - body[near_].mean(axis=0), axis=1) < 0.03)]
        assert np.abs(np.ptp(one, axis=0) - 0.03).max() < 0.0035, np.ptp(one, axis=0)
        far = np.linalg.norm(one - (one.min(axis=0) + one.max(axis=0)) / 2, axis=1).max()
        assert far < 0.0172, (far, "round, and not an egg")
        left &= np.linalg.norm(body - one.mean(axis=0), axis=1) > 0.022
        count += 1
    assert count > 12, count


def test_a_badge_is_at_its_place_and_stands_off_the_cloth():
    cloth, sheet = flat(lean=0.12)
    prints.badge(sheet, cloth, "front", (0.08, 0.30), 0.06, [(prints.SHIELD, INK), (prints.smaller(prints.SHIELD, 0.05), GROUND * 0.5), (prints.STAR, INK)])
    part, ink = inked(sheet)
    up = ink[:, 1] + 0.12 * ink[:, 0]
    assert abs((ink[:, 0].max() + ink[:, 0].min()) / 2 - 0.08) < 0.002 and abs((up.max() + up.min()) / 2 - 0.30) < 0.002 and abs(np.ptp(up) - 0.06) < 0.004
    bump = sheet.bump[part.box]
    assert abs(bump.max() - 0.0007) < 1e-5 and bump[np.hypot(part.u - 0.08, part.v - 0.30) > 0.05].max() == 0


def test_the_prints_of_rio_are_drawn_and_can_be_read():
    for name, about in toon_people.PRINTS.items():
        points = prints.picture(name)
        ink, wide = points[..., 3], points.shape[1] / prints.FINE
        assert about["wide"] - 0.002 < wide < 1.25 * about["wide"], (name, wide, "wide, and asked for", about["wide"])
        assert 0.03 < ink.mean() < 0.99 and (points[..., :3] <= ink[..., None] + 1 / 255).all(), (name, ink.mean())
        solid = points[ink > 0.98][:, :3]
        for words, colour, *_ in about["lines"]:
            there = (np.abs(solid - np.array(colour) / 255).max(axis=1) < 0.02).mean()
            assert there > 0.004, (name, words, colour, "is not on it")


def upright(sheet, lean):
    """What lies on the cloth: (its middle and its size to the right and up on who stands)."""
    _, ink = inked(sheet)
    at = np.stack([ink[:, 0], ink[:, 1] + lean * ink[:, 0]], axis=1)
    return (at.max(axis=0) + at.min(axis=0)) / 2, np.ptp(at, axis=0)


def test_a_print_stands_upright_in_its_size():
    cloth, sheet = flat(lean=0.12)
    stood = cloth.at + np.stack([np.zeros(len(cloth.at)), np.zeros(len(cloth.at)), 0.12 * cloth.at[:, 0]], axis=1)
    prints.lay_print(sheet, cloth, stood, "front", np.ones((300, 600, 4), np.float32), 1.30, 0.18)
    middle, size = upright(sheet, 0.12)
    assert np.abs(middle - (0.0, 0.30)).max() < 0.003 and np.abs(size - (0.18, 0.09)).max() < 0.004, (middle, size)


def test_a_print_on_a_chest_that_leans_back_keeps_its_shape_from_in_front():
    cloth, sheet = flat(lean=0.0)
    # The same cloth leant back: it stays as long, and from in front it is only 0.8 as high.
    leant = cloth.at @ np.array([[1, 0, 0], [0, 1, 0], [0, 0.6, 0.8]])
    cloth.at[:] = leant
    sheet.stood = spread(sheet, leant)[0]
    prints.lay_print(sheet, cloth, leant, "front", np.ones((300, 600, 4), np.float32), 0.8 * 1.30, 0.18)
    middle, size = upright(sheet, 0.0)
    assert np.abs(size - (0.18, 0.09 / 0.8)).max() < 0.004, (middle, size, "as long on the cloth as it takes to look 0.09 high")


def test_a_print_is_as_wide_as_told_from_in_front():
    """Round a chest it takes more cloth than it looks wide, but it never goes up to the seams."""
    cloth, round_ = Cloth(), 0.15
    row, column = np.mgrid[0:11, 0:25]
    grid = cloth.piece("front", np.full(row.shape, -1), np.ones(row.shape, bool))
    angle = np.pi * (column / 24 - 0.5)
    cloth.at[grid] = np.stack([round_ * np.sin(angle), -round_ * np.cos(angle), 1 + 0.05 * row], axis=-1)
    assert abs(prints.along_the_cloth(cloth, "front", 1.25, 0.15) - 2 * round_ * np.arcsin(0.5)) < 0.001
    assert prints.along_the_cloth(cloth, "front", 1.25, 0.40) < 0.8 * np.pi * round_
    # Every print of the people of Rio has a width of its own; what goes on a pocket or on a card has the size it is told in.
    small = {name for name, about in toon_people.PRINTS.items() if about["wide"] < 0.12}
    assert set(toon_people.PRINTS) - small <= set(prints.WIDE), set(toon_people.PRINTS) - small - set(prints.WIDE)
    assert all((0.06 if name in toon_people.PRINTS and name not in small else 0.03) < share < 0.16 for name, share in prints.WIDE.items())


def test_the_words_over_a_pocket_lie_at_their_place():
    cloth, sheet = flat(lean=0.12)
    stood = cloth.at + np.stack([np.zeros(len(cloth.at)), np.zeros(len(cloth.at)), 0.12 * cloth.at[:, 0]], axis=1)
    prints.lay_small(sheet, cloth, stood, "front", np.ones((round(0.03 * prints.FINE), round(0.07 * prints.FINE), 4), np.float32), (0.08, 0.30))
    middle, size = upright(sheet, 0.12)
    # Its middle is where it was told on the cloth, as high there as that place is on who stands.
    assert np.abs(middle - (0.08, 0.30 + 0.12 * 0.08)).max() < 0.003 and np.abs(size - (0.07, 0.03)).max() < 0.004, (middle, size)


def test_a_print_hangs_under_the_neckband_and_one_on_a_back_by_the_height():
    ids = np.arange(15).reshape(5, 3)
    for neck, tall in ((1.40, 1.70), (1.33, 1.70), (1.18, 1.40)):
        cloth = SimpleNamespace(at=np.array([(x, 0.0, z) for z in np.linspace(0.9, neck, 5) for x in (-0.1, 0.0, 0.1)]))
        m = SimpleNamespace(front=ids, back=ids, skin=SimpleNamespace(points=np.array([(0.0, 0.0, 0.0), (0.0, 0.0, tall)])))
        told = {side: prints.middle_height(cloth, m, side, "letras") for side in ("front", "back")}
        assert abs(neck - told["front"][0] - prints.UNDER * tall) < 1e-9 and abs(told["back"][0] - prints.BEHIND * tall) < 1e-9, told
        assert told["front"][1] == neck, "the edge of the neck in the middle"


def test_empty_margins_do_not_count():
    points = np.zeros((40, 60, 4), np.float32)
    points[5:25, 20:32] = 1.0
    assert prints.inked(points).shape == (20, 12, 4) and prints.inked(points).min() == 1.0
    # The numbers on the backs have some: as wide as told they are only without them.
    for name in ("sete", "dez"):
        assert prints.inked(prints.picture(name)).shape[1] < 0.8 * prints.picture(name).shape[1], name


def test_the_few_prints_that_lie_higher_are_there():
    assert set(prints.HIGHER) <= set(prints.WIDE), set(prints.HIGHER) - set(prints.WIDE)
    assert max(abs(more) for more in prints.HIGHER.values()) < 0.03, prints.HIGHER


if __name__ == "__main__":
    run_all(globals(), "toon_prints")
