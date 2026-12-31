"""Cloths with a pattern all over, without Blender (`tools/toon_patterns.py`): `python tests/test_toon_patterns.py`.

What one would see: a line wherever one square ends and the next begins; a pattern that is blurred from near, or eaten by steps; stripes that do not lie where the
cut says; a colour of somebody's table that is not there; leaves in a heap and bare cloth beside it; and a shirt that is another one on a larger map or at the next
run."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import toon_patterns as patterns  # noqa: E402

WHITE, YELLOW, ORANGE, PINK = (244, 242, 236), (250, 196, 40), (244, 124, 36), (240, 110, 150)
# One of each, as people of Rio wear them.
CLOTHS = {
    "promenade": (dict(cloth=(206, 38, 48), wave=WHITE), dict(repeat=0.08)),
    "foliage": (dict(cloth=WHITE, leaf=(30, 160, 160), other=(28, 84, 180), third=(240, 96, 84)), dict(repeat=0.14, seed=2)),
    "slivers": (dict(cloth=WHITE, leaf=(30, 160, 160), other=(28, 84, 180), third=(240, 96, 84)), dict(repeat=0.14, seed=2)),
    "chintz": (dict(cloth=(206, 34, 56), flower=(252, 238, 226), other=(250, 190, 50), third=(246, 130, 170), leaf=(24, 122, 70), middle=(250, 206, 60)),
               dict(repeat=0.10, seed=1)),
    "tiedye": (dict(cloth=(90, 40, 130), leaf=PINK, other=ORANGE, third=YELLOW), dict(repeat=0.16, seed=5)),
    "stripes": (dict(cloth=(16, 104, 84), stripe=WHITE, other=YELLOW), dict(repeat=0.07, order=(("cloth", 4), ("stripe", 1), ("cloth", 4), ("other", 1)))),
    "checks": (dict(cloth=(150, 186, 214), stripe=WHITE, line=(60, 96, 140)), dict(repeat=0.05)),
    "dots": (dict(cloth=(206, 38, 48), dot=WHITE), dict(repeat=0.032)),
    "confetti": (dict(cloth=(120, 20, 50), dot=(240, 190, 200), fleck=(70, 10, 30)), dict(repeat=0.15)),
    "leopard": (dict(cloth=(222, 170, 104), spot=(58, 38, 28), heart=(186, 122, 66)), dict(repeat=0.13)),
    "azulejo": (dict(cloth=WHITE, ink=(38, 78, 158), wash=(122, 162, 214)), dict(repeat=0.10)),
    "trencadis": (dict(cloth=WHITE, first=(24, 98, 166), second=(238, 186, 60), third=(38, 146, 132), fourth=(214, 92, 60)), dict(repeat=0.13, seed=3)),
    "panot": (dict(cloth=(206, 200, 190), ink=(142, 136, 128)), dict(repeat=0.09)),
    "houndstooth": (dict(cloth=WHITE, stripe=(40, 42, 50)), dict(repeat=0.045)),
    "herringbone": (dict(cloth=(150, 132, 112), stripe=(94, 80, 68)), dict(repeat=0.045)),
    "plaid": (dict(cloth=(186, 52, 44), stripe=(30, 58, 60), other=WHITE, line=YELLOW), dict(repeat=0.10)),
    "stitched": (dict(cloth=WHITE, first=(190, 34, 44), second=(28, 72, 142)), dict(repeat=0.10)),
}
TILES = {word: patterns.tile(word, *told) for word, told in CLOTHS.items()}
INKS = {word: {name: np.array(colour) / 255 for name, colour in colours.items()} for word, (colours, _) in CLOTHS.items()}


def spots(wide, fine):
    """The middles of the points of a map, over so many metres of cloth."""
    return np.meshgrid(*[(np.arange(int(wide * fine)) + 0.5) / fine] * 2)


def test_every_pattern_is_there():
    assert set(CLOTHS) == set(patterns.PATTERNS)
    for word, picture in TILES.items():
        count = round(CLOTHS[word][1]["repeat"] * patterns.FINE * patterns.OVER)
        assert picture.shape == (count, count, 3) and picture.dtype == np.float32 and picture.min() >= 0 and picture.max() <= 1, (word, picture.shape)
        # Without a cut there is still a cloth.
        assert np.isfinite(patterns.woven(word, CLOTHS[word][0])(np.zeros(3), np.ones(3))).all(), word


def test_a_square_goes_on_where_it_ends():
    """From its last row to its first, and from its last column to its first, no more changes than somewhere within."""
    for word, picture in TILES.items():
        for axis in (0, 1):
            change = np.abs(np.roll(picture, -1, axis=axis) - picture).mean(axis=(1 - axis, 2))
            assert change[-1] <= 1.02 * change[:-1].max() + 1e-6, f"{word}: a line at the end of the square, {change[-1]:.3f} against {change[:-1].max():.3f}"


def test_every_colour_told_is_there_and_no_other():
    for word, picture in TILES.items():
        inks = np.array(list(INKS[word].values()))
        for name, ink in INKS[word].items():
            much = (np.abs(picture - ink).max(axis=2) < 0.03).mean()
            assert much > 0.012, f"{word}: {100 * much:.1f}% of it is {name}"
        # The veins of a leaf and the middle of a petal are a darker tone of its own colour.
        assert (picture >= 0.71 * inks.min(axis=0)).all() and (picture <= inks.max(axis=0) + 1e-5).all(), word


def test_there_is_as_much_of_each_as_there_should_be():
    mean = {word: picture.mean(axis=(0, 1)) for word, picture in TILES.items()}
    ink = INKS["promenade"]
    assert np.allclose(mean["promenade"], (ink["cloth"] + ink["wave"]) / 2, atol=0.006)
    ink = INKS["stripes"]
    assert np.allclose(mean["stripes"], 0.8 * ink["cloth"] + 0.1 * ink["stripe"] + 0.1 * ink["other"], atol=0.004)
    ink, much = INKS["dots"], 2 * np.pi * 0.17 ** 2
    assert np.allclose(mean["dots"], (1 - much) * ink["cloth"] + much * ink["dot"], atol=0.006)


def test_stripes_lie_where_the_cut_says():
    colours, cut = CLOTHS["stripes"]
    # The first is 28 mm broad, then come 7, 28 and 7 mm.
    along, order = np.array([0.003, 0.014, 0.025, 0.0315, 0.038, 0.060, 0.0665]), ("cloth", "cloth", "cloth", "stripe", "cloth", "cloth", "other")
    for level in (False, True):
        weave = patterns.woven("stripes", colours, dict(cut, level=level))
        for far in (0.0, 0.07 * 5, -0.07 * 3):
            for beside in (-0.4, 0.013, 0.2):
                places = (along + far, np.full(len(along), beside))
                shown = weave(*places[::-1] if level else places)
                assert np.allclose(shown, [INKS["stripes"][name] for name in order], atol=0.01), (level, far, beside)
    # Two of one breadth, told by nothing but their colours; between two of them is never a line of the third.
    plain = patterns.tile("stripes", dict(cloth=(0, 0, 0), stripe=(255, 0, 0)))
    assert np.isclose(plain[..., 0].mean(), 0.5, atol=0.004) and np.ptp(plain, axis=0).max() < 1e-6
    order = (("cloth", 3), ("stripe", 1), ("other", 2))
    three = patterns.tile("stripes", dict(cloth=(0, 0, 255), stripe=(200, 0, 0), other=(255, 0, 0)), dict(order=order, repeat=0.08))
    assert three[0, int(len(three) * 0.55):int(len(three) * 0.95), 2].max() < 1e-6


def test_edges_are_sharp_and_have_no_steps():
    """On the points of a map the edge of a wave is a little over one point broad: less would be steps, more a blur."""
    u, v = spots(0.24, patterns.FINE)
    for word, name, long in (("promenade", "wave", 4 * 1.055 / 0.08), ("dots", "dot", 2 * 2 * np.pi * 0.17 / 0.032)):
        cloth, ink = INKS[word]["cloth"], INKS[word][name]
        share = (patterns.woven(word, *CLOTHS[word])(u, v) - cloth) @ (ink - cloth) / ((ink - cloth) @ (ink - cloth))
        broad = ((share > 0.04) & (share < 0.96)).mean() / long * patterns.FINE
        assert 0.8 < broad < 1.9, f"{word}: an edge is {broad:.2f} points broad"


def test_it_is_the_same_cloth_on_every_map():
    """Drawn for a coarse map and for a fine one it is one pattern, and the same at the next run; another seed throws another."""
    u, v = spots(0.10, 500)
    for word, (colours, cut) in CLOTHS.items():
        assert (patterns.tile(word, colours, cut) == TILES[word]).all(), word
        coarse, fine, other = (patterns.woven(word, colours, dict(cut, **more), many)(u, v) for many, more in ((900, {}), (1800, {}), (1800, dict(seed=77))))
        # What is left between the two are the edges, which are softer on the coarse one.
        apart = np.abs(coarse - fine).mean()
        assert apart < 0.03, (word, apart)
        if word in ("foliage", "slivers", "chintz", "tiedye", "leopard"):
            assert np.abs(other - fine).mean() > 4 * apart, (word, apart, np.abs(other - fine).mean())


def test_nothing_lies_in_a_heap():
    """In each of the nine parts of a square is some of what is strewn over it, and some of the cloth; and flowers do not lie on each other."""
    for word in ("foliage", "slivers", "chintz", "leopard"):
        colours, cut = CLOTHS[word]
        for seed in range(1, 6):
            bare = np.abs(patterns.tile(word, colours, dict(cut, seed=seed), 400) - INKS[word]["cloth"]).max(axis=2) < 0.03
            third = len(bare) // 3
            parts = [bare[row * third:(row + 1) * third, column * third:(column + 1) * third].mean() for row in range(3) for column in range(3)]
            assert 0.08 < min(parts) and max(parts) < 0.92, (word, seed, np.round(parts, 2))
    for seed in range(5):
        places, sizes = patterns.strewn(np.random.default_rng(seed), np.linspace(0.08, 0.05, 80))
        gap = np.abs(places[:, None] - places[None])
        room = np.linalg.norm(np.minimum(gap, 1 - gap), axis=2) - sizes - sizes[:, None] + 9 * np.eye(len(sizes))
        assert room.min() >= 0 and 25 < len(sizes) < 60, (seed, room.min(), len(sizes))


def test_slivers_are_small_and_as_many_of_each_colour():
    """Something over a third of the cloth, shared by the three colours; none longer than a quarter of the square, so that one sees many little ones and no leaves."""
    colours, cut = CLOTHS["slivers"]
    for seed in range(1, 6):
        picture = patterns.tile("slivers", colours, dict(cut, seed=seed), 600)
        much = np.array([(np.abs(picture - INKS["slivers"][name]).max(axis=2) < 0.2).mean() for name in ("leaf", "other", "third")])
        assert 0.28 < much.sum() < 0.46 and much.max() < 1.7 * much.min(), (seed, np.round(much, 3))
    # One alone, by itself on the cloth: how long it is, how broad, and on one side fuller than on the other.
    alone = patterns.Square(0.14, 2000, np.ones(3))
    patterns.slivers(alone, {name: np.zeros(3) for name in ("leaf", "other", "third")}, {}, alone=3, wings=0, birds=0)
    v, u = np.nonzero(alone.colour[..., 0] < 0.5)
    share = len(u) / alone.count ** 2
    assert 3 * 0.15 ** 2 * 0.26 * 0.55 < share < 3 * 0.245 ** 2 * 0.36 * 0.72, share


def test_a_colour_that_is_not_told_is_asked_for():
    try:
        patterns.tile("checks", dict(cloth=WHITE, stripe=PINK))
    except SystemExit as fault:
        assert "line" in str(fault)
    else:
        raise AssertionError("checks without the colour of their line")


def test_how_much_of_each_colour_lies_where():
    """Drawn once with a channel for each colour, and any other colours are one sum: for who is trying them out."""
    for word, (colours, cut) in CLOTHS.items():
        alone = {name: 255.0 * channel for name, channel in zip(colours, np.eye(len(colours)))}
        shares = patterns.tile(word, alone, cut)
        assert shares.shape == TILES[word].shape[:2] + (len(colours),), (word, shares.shape)
        far = np.abs(shares @ np.array([INKS[word][name] for name in colours]) - TILES[word]).max()
        assert far < 0.5 / 255, (word, far)
        weave = patterns.woven(word, alone, cut)
        assert weave(np.zeros((2, 3)), np.ones((2, 3))).shape == (2, 3, len(colours))


def test_dots_are_round_on_cloth_that_is_stretched():
    """The same piece of a map lain on a body flat, and one and a half times as broad: there the dots are as many, as high as before and no broader."""
    from types import SimpleNamespace
    import toon_tops
    size, step, spans = 256, 0.001, []
    v, u = np.mgrid[size - 1:-1:-1, 0:size] * step
    part = SimpleNamespace(name="front", box=(slice(None), slice(None)), u=u, v=v, px=step)
    for broad in (1.0, 1.5):
        half = np.stack([u[::2, ::2] * broad, 0 * u[::2, ::2], v[::2, ::2]], axis=-1).astype(np.float32)
        colour = toon_tops.round_dots(SimpleNamespace(places=half), part, dict(cloth=(0, 0, 0), dot=(255, 255, 255)), dict(repeat=0.064))
        inside = colour[size // 4:size // 4 * 3, size // 4:size // 4 * 3, 0] > 0.5
        # The longest runs of a dot along the map and up it, on the body.
        longest = lambda rows: max((len(part_) for row in rows for part_ in "".join("x" if one else " " for one in row).split()), default=0)
        spans.append((longest(inside) * step * broad, longest(inside.T) * step))
    for across, up in spans:
        assert abs(across - 0.0218) < 0.0030 and abs(up - 0.0218) < 0.0030, spans


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_patterns: ok")
