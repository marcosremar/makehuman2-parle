"""Waves from a parting and curls on a dark cap (`toon_hair_flow`), on a made-up head with a body under it whose measures are written down."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_hair_flow as flow  # noqa: E402
import toon_hair_rio as rio  # noqa: E402
import toon_hair_scalp as scalps  # noqa: E402
import toon_people  # noqa: E402
from toon_egg import APART, BROW, inside_out  # noqa: E402
from toon_torso import whole_person  # noqa: E402

POINTS, FACES, EYES, UNIT, BROWS = whole_person()
LIGHT = (((96, 62, 42), (196, 142, 84)), ((92, 60, 40), (176, 124, 74)))
LOOKS = {"long": dict(style="waves", line="parted", colour=(66, 43, 32), tip=(118, 80, 52), hem_at=2.5),
         "to the jaw": dict(style="waves", line="parted open", colour=(47, 31, 25), hem_at=1.0, bare=0.15, flick=0.2, steps=34),
         "curls": dict(style="curls", line="capped", colour=(66, 41, 28), ribs=132, low=-1.25, lights=0.20, streak_colours=LIGHT),
         "short curls": dict(style="curls", line=toon_people.OWN["bruno"]["scalp"]["line"], **toon_people.OWN["bruno"]["hair"])}
WAVES, CURLS = ("long", "to the jaw"), ("curls", "short curls")


def grown(name, **other):
    look = {**LOOKS[name], **other}
    scalp = scalps.Scalp(POINTS, FACES, (EYES, UNIT), BROWS, look["line"])
    sheet = rio.STYLES[look["style"]](scalp, rio.filled(look))
    return SimpleNamespace(hair=sheet.made(scalp), sheet=sheet, scalp=scalp, at=flow.Places(scalp))


MADE = {name: grown(name) for name in LOOKS}


def seen(one, places):
    """Places of the hair in gaps between the eyes: aside, back from the eyes, over the eyes."""
    return (places - (one.scalp.x0, one.scalp.head.eyes[1], one.scalp.head.eyes[2])) / one.scalp.head.unit


def test_no_more_triangles_than_were_asked_for():
    print("  ", {name: one.hair.triangles for name, one in MADE.items()})
    for name, one in MADE.items():
        assert 5000 < one.hair.triangles <= 32500, (name, one.hair.triangles)
        assert np.isfinite(one.hair.points).all() and one.hair.uv.min() >= 0 and one.hair.uv.max() <= 1, name


def test_the_edge_over_the_forehead_stays_over_the_brows():
    """Nothing hangs over the forehead lower than a finger over the brows, nor before the eyes and the cheeks."""
    for name, one in MADE.items():
        x, y, z = seen(one, one.hair.points).T
        # (Short ribbons fall forward over the edge of the curls, a tenth at the most; that of the short ones is another tenth lower.)
        least = {"curls": 0.68, "short curls": 0.58}.get(name, 0.72)
        before = (y < 0.15) & (np.abs(x) < 0.70) & (z > -1.0)
        assert z[before].min() > least, (name, z[before].min().round(2))
        assert one.hair.points[(np.abs(x) < 0.7) & (y < 0.15) & (z > 0), 2].min() > BROW, name


def test_no_curl_goes_through_the_face():
    """Each way of a curl stays out of the head, from where it has left the skin on."""
    for name in CURLS:
        one = MADE[name]
        ways = one.sheet.ribs[:, 8:]
        ways = ways[ways[..., 2] > one.at.level(-0.6)]
        skin = one.scalp.skin(ways / np.linalg.norm(ways, axis=1)[:, None])[0]
        assert (np.linalg.norm(ways, axis=1) - skin).min() > -0.05 * one.at.gap, (name, (np.linalg.norm(ways, axis=1) - skin).min() / one.at.gap)


def test_a_lock_is_one_from_the_parting_to_its_tip():
    """They begin at the parting or beside the crown, turn down outside of the face, and end where the hair ends, the upper layer higher up."""
    one = MADE["long"]
    ways = one.sheet.ribs / one.at.gap
    over = ways[..., 2] - one.at.eyes / one.at.gap
    assert (np.abs(ways[:, 0, 0]) < 0.36).all(), np.abs(ways[:, 0, 0]).max()
    # (The parting goes down behind the crown as well: only those before it begin over the forehead.)
    ahead = ways[:, 0, 1] < 0
    assert ahead.sum() > 12 and (over[ahead, 0] > 0.85).all() and (over[:, -1] < -0.7).all() and np.median(over[:, -1]) < -1.9, (over[ahead, 0].min(), over[:, -1].max())
    beside = (over < 0.1) & (over > -1.0) & (ways[..., 1] < one.at.ear / one.at.gap)
    assert np.abs(ways[..., 0])[beside].min() > 1.0, np.abs(ways[..., 0])[beside].min()


def test_no_two_locks_are_alike_and_none_leave_a_seam():
    """Behind they end at different heights, and some lie right over the middle, from the crown down: where both sides met there was a seam."""
    for name in WAVES:
        one = MADE[name]
        ways = one.sheet.ribs / one.at.gap
        over = ways[..., 2] - one.at.eyes / one.at.gap
        behind = ways[:, -1, 1] > one.at.ear / one.at.gap
        assert behind.sum() > 16 and np.ptp(over[behind, -1]) > 0.5, (name, behind.sum(), np.ptp(over[behind, -1]))
        for level in (1.0, 0.6, 0.2, -0.2):
            there = np.abs(over - level) < 0.12
            assert np.abs(ways[..., 0])[there & (ways[..., 1] > 0.5)].min() < 0.16, (name, level)


def test_the_curls_on_top_stand_up_by_a_finger_and_no_more():
    """The loose ones of the women: a thin loop over the crown looks like a handle."""
    look = dict(style="curls", line="capped", colour=(66, 41, 28), ribs=120, low=-1.0, uneven=0.6, out=1.9, over=0.34, **toon_people.LOOSE_CURLS)
    one = grown("curls", **look)
    crown = one.sheet.ribs[(one.sheet.ribs[:, [0, -1], 2] > one.at.level(0.85)).all(axis=1)]
    away = np.linalg.norm(crown, axis=2)
    skin, depth = one.scalp.skin((crown / away[..., None]).reshape(-1, 3))
    stand = away.ravel() - skin - flow.cushion(one.at, rio.filled(look), crown.reshape(-1, 3), depth) * one.at.gap
    # (At the edge the body under them is thin: there they stand up from it.)
    well = depth > 0.8 * one.at.gap
    assert len(crown) > 40 and stand[well].max() < 0.22 * one.at.gap, (len(crown), stand[well].max() / one.at.gap)


def test_many_curls_stand_off_the_head_and_few_are_light():
    one = MADE["curls"]
    assert len(one.sheet.ribs) > 90, len(one.sheet.ribs)
    x, _, z = seen(one, one.hair.points).T
    broad = lambda low, high: np.abs(x[(z > low) & (z < high)]).max()
    assert 1.8 < broad(-0.6, 0.4) < 2.4 and broad(-0.6, 0.4) > broad(1.0, 1.4) + 0.2, (broad(-0.6, 0.4), broad(1.0, 1.4))
    assert broad(-0.6, 0.4) > max(np.abs(seen(MADE["short curls"], MADE["short curls"].hair.points)[:, 0])) + 0.2


def test_the_faces_look_outwards():
    """The game draws the front of a face only. (The sheet behind the neck is open and is asked for by itself.)"""
    from test_toon_hair_rio import pieces
    for name in CURLS:
        hair = MADE[name].hair
        whole = SimpleNamespace(points=hair.points, faces=hair.faces.tolist(), piece=pieces(hair))
        assert not inside_out(whole, MADE[name].scalp.middle), name
    sheet = SimpleNamespace(add=lambda points, faces, uv: found.append((points, faces)))
    found, turn = [], np.linspace(1.5, 4.7, 9)
    flow.lappet(sheet, np.stack([np.stack([9 * np.sin(turn), -9 * np.cos(turn), np.full(9, high)], axis=1) for high in (3.0, 0.0, -3.0)], axis=1), 0, np.linspace(0, 1, 3))
    for (points, faces), way in zip(found, (1, -1)):
        a, b, c = np.moveaxis(points[faces], 1, 0)
        assert (way * (np.cross(b - a, c - a) * (a * (1, 1, 0))).sum(axis=1) > 0).all()


def test_the_crown_is_round():
    """With a `dome` the hair is highest in the middle of the head and falls to both sides alike."""
    one = grown("long", dome=0.30, arch=0.08)
    x, _, z = seen(one, one.hair.points).T
    top = lambda low, high: z[(x >= low) & (x < high)].max()
    middle, left, right = top(-0.35, 0.35), top(-1.2, -0.95), top(0.95, 1.2)
    assert middle - left > 0.10 and middle - right > 0.10 and abs(left - right) < 0.12, (middle, left, right)


def test_the_locks_fall_and_do_not_blow_away():
    """With `falls` the tips hang under the places the locks come down from, not far behind them, seen from the side."""
    behind = {}
    for falls in (0.0, 0.85):
        one = grown("long", spread=0.15, back=0.24, off=0.36, falls=falls)
        ways = seen(one, one.scalp.world(one.sheet.ribs.reshape(-1, 3)) if hasattr(one.scalp, "world") else one.scalp.middle + one.sheet.ribs.reshape(-1, 3) * one.scalp.cm).reshape(one.sheet.ribs.shape)
        cheek = np.abs(ways[..., 2] + 0.3).argmin(axis=1)
        behind[falls] = (ways[:, -1, 1] - ways[np.arange(len(ways)), cheek, 1]).max()
    assert behind[0.85] < 0.60 and behind[0.85] < 0.6 * behind[0.0], behind


def test_the_loose_curls_fall_and_do_not_blow_away():
    """Those of the women who have LOOSE_CURLS: beside the head the end of a curl hangs under its shoulder, seen from the side."""
    look = dict(style="curls", line="capped", colour=(66, 41, 28), ribs=120, low=-1.0, uneven=0.6, out=1.9, over=0.34, **toon_people.LOOSE_CURLS)
    behind = {}
    for sweep in (0.60, look["sweep"]):
        one = grown("curls", **{**look, "sweep": sweep})
        ways = seen(one, one.scalp.middle + one.sheet.ribs.reshape(-1, 3) * one.scalp.cm).reshape(one.sheet.ribs.shape)
        long = (ways[:, 0, 2] - ways[:, -1, 2] > 0.8) & (np.abs(ways[:, 30, 0]) > 1.0)
        assert long.sum() > 10, long.sum()
        behind[sweep] = np.median(ways[long, -1, 1] - ways[long, 15, 1])
    assert behind[look["sweep"]] < 0.20 and behind[look["sweep"]] < behind[0.60] - 0.12, behind


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    print(f"distance between the eyes {APART}")
