"""The hair of sculpted curls without Blender (`tools/toon_hair_curls.py`): `python tests/test_toon_hair_curls.py`.

What a player would see if it broke: scalp between the curls, hair in an eye or an ear, curls that all look alike, a band that floats over
the hair or sinks into it. On the made-up head of `toon_egg`, with a band tied round it."""
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "tools")]
import toon_hair_base as base  # noqa: E402
import toon_hair_curls as curls  # noqa: E402
import toon_hair_short as short  # noqa: E402
from toon_egg import APART, BROW, CROWN, EAR, EAR_HALF, EGG, MIDDLE, fan, inside_out, last_hit, over_the_egg, person  # noqa: E402

STYLE = curls.PEOPLE["dona-marta"]


def tied_band(fall=0.90, rows=5, across=80, loose=1.10):
    """A band of cloth round the head, from the forehead down over the ears to the nape, where it is tied: (points, triangles). `fall`: how
    much lower it is there, in distances between the eyes."""
    turn, high = np.meshgrid(np.arange(across) * 2 * np.pi / across, np.linspace(0.07, 0.69, rows))
    z = BROW + high * APART - fall * APART * (1 - np.cos(turn)) / 2
    share = np.sqrt(1 - ((z - MIDDLE[2]) / EGG[2]) ** 2)
    points = np.stack([loose * EGG[0] * share * np.sin(turn), MIDDLE[1] - loose * EGG[1] * share * np.cos(turn), z], axis=-1).reshape(-1, 3)
    row, column = np.meshgrid(np.arange(rows - 1), np.arange(across), indexing="ij")
    a, b = row * across + column, row * across + (column + 1) % across
    return points, np.concatenate([np.stack([a, b, b + across], -1).reshape(-1, 3), np.stack([a, b + across, a + across], -1).reshape(-1, 3)])


BAND = tied_band()


def person_asked(times=1.0):
    """What the hair is told of the made-up person: the points and triangles of the skin, the eyes and the brows."""
    points, faces, eyes, apart, brow = person(times)
    return points, faces, (eyes, apart), brow


@lru_cache
def grow(band=True, times=1.0, again=0, name="dona-marta", fall=0.90):
    """The hair under the band or without it, on the head `times` as big; `again`: once more, for the test that asks for it."""
    return curls.grow(*person_asked(times), curls.PEOPLE[name], tied_band(fall) if band else None)


# Under a band, and a short cut without one.
HAIR, CROP = grow(), grow(band=False, name="claudia")


def ways_over_the_scalp(hair, inner=0.05):
    """Ways out of the middle of the head that go through its scalp, that far inside the edge of the hair at the least (shares of the
    distance between the eyes): their places on the disc of the skull, and themselves."""
    x, y = np.meshgrid(np.linspace(-2, 2, 33), np.linspace(-2, 2, 33))
    spots = np.stack([x, y], axis=-1).reshape(-1, 2)
    spots = spots[np.linalg.norm(spots, axis=1) < 2.2]
    spots = spots[hair.edge.within(spots) > inner * APART]
    return spots, hair.head.skull.way(spots)


def test_no_scalp_shows():
    for hair in (HAIR, grow(band=False), CROP):
        spots, ways = ways_over_the_scalp(hair)
        far = last_hit(hair.head.skull.middle, ways, hair.made.points, fan(hair.made.faces))
        open_at = spots[far < hair.head.skull.radius(spots)]
        assert len(spots) > 200 and not len(open_at), (len(spots), open_at[:4].round(2))


def test_the_face_and_the_ears_are_free():
    points = HAIR.made.points
    # Over the brows hair lies behind the band only, none comes out under it.
    around = lambda some: np.arctan2(some[:, 0] / EGG[0], (MIDDLE[1] - some[:, 1]) / EGG[1])
    ahead, lower = (some[np.argsort(around(some))] for some in (points[(points[:, 1] < MIDDLE[1]) & (np.abs(points[:, 0]) < 0.85 * APART)], BAND[0].reshape(5, -1, 3)[0]))
    under = ahead[:, 2] - np.interp(around(ahead), around(lower), lower[:, 2])
    assert len(ahead) > 50 and under.min() > 0.05 * APART, under.min() / APART
    points = CROP.made.points
    assert points[(points[:, 1] < MIDDLE[1]) & (np.abs(points[:, 0]) < 0.85 * APART), 2].min() > BROW + 0.25 * APART
    # The cover ends in the root of the ear, a few millimetres over the skin, where the ear itself hides it. A curl does not come near.
    for hair in (HAIR, CROP):
        points, cover = hair.made.points, hair.made.tag == 0
        in_the_ear = (np.linalg.norm((points[:, 1:] - EAR) / (EAR_HALF * 0.75), axis=1) < 1) & (over_the_egg(points) > np.where(cover, 0.004, 0.002))
        assert not in_the_ear.any(), ((in_the_ear & cover).sum(), in_the_ear.sum())


def test_no_sideburns_of_a_man():
    """Before the ear the hair ends near the top of it. In full length it comes down half way: that is what the number is for."""
    def lowest(sideburn):
        head = curls.head_of(*person_asked(), {**STYLE, "sideburn": sideburn})
        ahead = head.edge[head.edge[:, 1] < EAR[0] - 0.8 * EAR_HALF[0]]
        return (ahead[:, 2].min() - EAR[1]) / EAR_HALF[1]

    assert lowest(STYLE["sideburn"]) > 0.7 > 0.5 > lowest(1.0), (lowest(STYLE["sideburn"]), lowest(1.0))


def test_it_stands_round_the_head():
    """As far off the head as the numbers say, on top, behind and at the sides, and down to the skin at its edge."""
    u = APART
    for hair, style in ((HAIR, STYLE), (CROP, curls.PEOPLE["claudia"])):
        points = hair.made.points
        top, back, side = points[:, 2].max() - CROWN, points[:, 1].max() - (MIDDLE[1] + EGG[1]), np.abs(points[:, 0]).max() - EGG[0]
        for far, told in ((top, style["top"]), (back, style["back"]), (side, style["side"])):
            assert 0.75 * told < far / u < told + 0.35, (far / u, told)
        cover = hair.whole.points[hair.whole.tag == 0]
        edge = np.abs(hair.edge.within(hair.head.skull.disc(cover))) < 0.03 * u
        # A round rim is that high so near to where it meets the skin, the steeper one behind a band.
        rim = 0.8 * style["side"] * np.sqrt(1 - (1 - 0.03 / (0.4 * style["edge"])) ** 2)
        assert edge.sum() > 60 and over_the_egg(cover[edge]).max() < (rim + 0.01) * u, (edge.sum(), over_the_egg(cover[edge]).max() / u, rim)


def test_every_face_looks_outwards():
    """The game draws the front of a face only: a lock turned inside out shows its dark under side there, and only there."""
    middle = HAIR.head.skull.middle
    for hair in (HAIR, CROP):
        assert not inside_out(hair.whole, hair.head.skull.middle), inside_out(hair.whole, hair.head.skull.middle)
    faces = [face[::-1] if HAIR.whole.piece[face[0]] in (0, 30) else face for face in HAIR.whole.faces]
    assert inside_out(SimpleNamespace(points=HAIR.whole.points, piece=HAIR.whole.piece, faces=faces), middle) == [0, 30]


def test_a_curl_winds():
    """It goes round as often as it is told, ends nearer to its middle than it began, and its band faces away from that and out."""
    one = SimpleNamespace(ring=0.02, turns=1.25, hand=-1, shrink=0.6, rise=0.01, sink=0.008)
    path, facing = curls.coil(np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 0, 0.3]), one)
    round_it = np.unwrap(np.arctan2(path[:, 1], path[:, 0]))
    assert abs(round_it[-1] - round_it[0] + 2 * np.pi * 1.25) < 1e-6
    far = np.hypot(path[:, 0], path[:, 1])
    assert abs(far[0] - 0.02) < 1e-9 and abs(far[-1] - 0.02 * 0.4) < 1e-9 and (np.diff(far) <= 1e-12).all()
    assert path[0, 2] < -0.007 and path[-1, 2] > 0.009 and (facing[:, 2] > 0.5).all() and ((facing[:, :2] * path[:, :2]).sum(axis=1) > 0).all()


def test_no_two_curls_are_one():
    """Of one size, one hand and one turn they looked like a pattern printed on a cap."""
    made = [one for one in HAIR.locks if one.kind == "curl"]
    assert 40 < len(made) < 140, len(made)
    assert 0.3 < np.mean([one.hand > 0 for one in made]) < 0.7 and np.ptp([one.turns for one in made]) > 0.25
    size = np.array([one.ring for one in made]) / APART
    assert size.max() > 1.5 * size.min() and len({one.tone for one in made}) > 3
    # And each is wide enough to be seen as one from where the camera of the game stands.
    assert np.median([2 * one.wide for one in made]) > 0.010


def hidden(hair, rows=5):
    """Which share of each row of points of the band, from the lower edge up, lies under hair, before the ears."""
    points, middle = BAND[0].reshape(rows, -1, 3), hair.head.skull.middle
    found = []
    for row in points:
        row = row[row[:, 1] < hair.head.ear_front + STYLE["band_to"] * APART]
        far = last_hit(middle, base.unit(row - middle), hair.made.points, fan(hair.made.faces))
        found.append((far - np.linalg.norm(row - middle, axis=1) > 0.001).mean())
    return np.array(found)


def test_a_band_presses_the_hair_down():
    """One sees the band and not hair that comes through it: only over its upper edge, and at its ends, a curl leans."""
    tied, loose = hidden(HAIR), hidden(grow(band=False))
    assert tied[:-1].max() < 0.20 and loose[:-1].sum() > 3 * tied[:-1].sum(), (tied.round(2), loose.round(2))
    # And on top the hair stands as high as it did.
    assert abs(HAIR.made.points[:, 2].max() - grow(band=False).made.points[:, 2].max()) < 0.12 * APART


# A band that passes high over the ears.
HIGH = 0.35


def before_the_ends(row, hair):
    """Those of a row of points along a band that lie before the ends of it, over which curls hang."""
    return row[row[:, 1] < hair.head.ear_front + STYLE["band_to"] * APART]


def test_no_skin_above_the_band():
    """The band hides the edge of the hair: right over it one sees hair all round, also at the temples, where the band goes down."""
    for hair, band in ((HAIR, BAND), (grow(fall=HIGH), tied_band(HIGH))):
        middle = hair.head.skull.middle
        row = before_the_ends(band[0].reshape(5, -1, 3)[-1], hair) + (0, 0, 0.05 * APART)
        ways = base.unit(row - middle)
        far = last_hit(middle, ways, hair.made.points, fan(hair.made.faces))
        skin = hair.head.skull.radius(hair.head.skull.disc(row))
        assert len(row) > 20 and (far > skin).all(), f"{int((far <= skin).sum())} of {len(row)} places show skin"


def test_only_curls_come_out_under_the_band():
    """Between a band and an ear one sees skin or a curl. The dark hair that lies under the curls, there by itself, looks like a piece cut
    out of black paper."""
    hair = grow(fall=HIGH)
    head, rim = hair.head, before_the_ends(tied_band(HIGH)[0].reshape(5, -1, 3)[0], hair)
    places = np.concatenate([rim - (0, 0, down * APART) for down in (0.05, 0.12, 0.25, 0.40)])
    ways, faces = base.unit(places - head.skull.middle), fan(hair.made.faces)
    curl = np.array([False] + [one.kind == "curl" for one in hair.locks])[hair.made.tag[faces[:, 0]]]
    dark, wound = (last_hit(head.skull.middle, ways, hair.made.points, faces[some]) for some in (~curl, curl))
    seen = (dark > head.skull.radius(head.skull.disc(places))) & (dark > wound)
    assert len(places) > 100 and not seen.any(), f"{int(seen.sum())} of {len(places)} places show the hair under the curls, one at {places[seen][0].round(3)}"


def test_no_curl_in_the_head():
    for hair in (HAIR, CROP):
        deep = over_the_egg(hair.whole.points[hair.whole.tag > 0]).min()
        assert deep > -0.0005, deep


def test_it_grows_with_the_head_and_is_the_same_every_time():
    big, plain = grow(band=False, times=1.2), grow(band=False)
    assert abs(np.ptp(big.made.points[:, 0]) / np.ptp(plain.made.points[:, 0]) - 1.2) < 0.03
    assert np.array_equal(grow(again=1).made.points, HAIR.made.points)


def test_it_is_not_heavy():
    """And not because the limit cut away what shows: then the outline goes to splinters."""
    for hair in (HAIR, CROP):
        assert 9000 < hair.made.triangles <= short.TRIANGLES_MOST and not curls.short_of(hair.made), hair.made.triangles
        uv = hair.made.uv
        assert uv.min() >= 0 and uv.max() <= 1 and len(uv) == sum(len(face) for face in hair.made.faces)


def test_the_maps():
    for style in curls.PEOPLE.values():
        colour, normal = curls.maps(style, 256)
        assert colour.shape == normal.shape == (256, 256, 3) and colour.min() >= 0 and colour.max() <= 1
        assert np.abs(np.linalg.norm(normal * 2 - 1, axis=2) - 1).max() < 1e-3
        # A dark brown, not a black cap and not red: the light of the game takes from both.
        red, green, blue = colour[:, :-12].reshape(-1, 3).mean(axis=0)
        light = 116 * np.cbrt(0.2126 * red ** 2.2 + 0.7152 * green ** 2.2 + 0.0722 * blue ** 2.2) - 16
        assert 17 < light < 26 and red > green > blue and (red - blue) / red < 0.45, (light, red, green, blue)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_hair_curls: ok")
