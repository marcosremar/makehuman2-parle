"""A mesh of cloth with fewer triangles (`tools/toon_lighter.py`): run with `python tests/test_toon_lighter.py` (numpy only; about a minute)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_clothes  # noqa: E402
import toon_lighter  # noqa: E402
import toon_outfits  # noqa: E402
import toon_sculpt  # noqa: E402
import toon_tailor  # noqa: E402
from toon_dressed import person, run_all  # noqa: E402


def cloth(fold=0.02):
    """Two pieces sewn together in the middle, a metre by a half, with one fold winding down the first: (points, faces, uv, weights)."""
    points, faces, uv = [], [], []
    for piece in (0, 1):
        x, y = np.meshgrid(np.linspace(0, 0.5, 26) + 0.5 * piece, np.linspace(0, 0.5, 26))
        number = np.arange(x.size).reshape(x.shape) + len(points) * x.size
        points.append(np.stack([x, y, fold * np.exp(-((x - 0.25 - 0.04 * np.sin(20 * y)) / 0.02) ** 2)], axis=-1).reshape(-1, 3))
        uv.append(np.stack([x + 0.2 * piece, y], axis=-1).reshape(-1, 2) / 1.3)
        faces += np.stack([number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]], axis=-1).reshape(-1, 4).tolist()
    points = np.concatenate(points)
    share = points[:, :1]
    return points, faces, np.concatenate(uv), np.concatenate([share, 1 - share], axis=1)


def edges(points, triangles):
    _, same = np.unique(np.round(points, 6), axis=0, return_inverse=True)
    some = same.ravel()[np.array(triangles)]
    pairs = np.sort(np.concatenate([some[:, [0, 1]], some[:, [1, 2]], some[:, [2, 0]]]), axis=1)
    return np.unique(pairs, axis=0, return_counts=True)[1]


def area(points, triangles):
    a, b, c = (points[np.array(triangles)[:, k]] for k in range(3))
    return np.cross(b - a, c - a)[:, 2].sum() / 2


def test_it_is_as_light_as_told_and_whole():
    came = cloth()
    points, triangles, uv, weights = toon_lighter.lighter(*came, 700, longest=0.2)
    assert 600 < len(triangles) <= 700 and len(points) == len(uv) == len(weights)
    assert abs(area(points, triangles) - 0.5) < 1e-9, "seen from above it covers what it covered, and nothing lies double"
    times = edges(points, triangles)
    assert times.max() == 2, "the seam is shut, and no edge has three sides"
    # What stays is what was there: its place, its spot on the map, its weights.
    every = {tuple(row) for row in np.round(np.concatenate([came[0], came[2], came[3]], axis=1), 9).tolist()}
    assert all(tuple(row) in every for row in np.round(np.concatenate([points, uv, weights], axis=1), 9).tolist())


def test_the_triangles_stay_where_the_fold_is():
    points, _, _, _ = toon_lighter.lighter(*cloth(), 700, longest=0.2)
    near, off = (np.abs(points[:, 0] - at) < 0.09 for at in (0.25, 0.75))
    assert near.sum() > 1.5 * off.sum(), (near.sum(), off.sum())
    assert points[:, 2].max() == cloth()[0][:, 2].max()


def test_what_is_not_to_go_stays():
    came = cloth()
    care = np.where(came[0][:, 1] < 0.03, np.inf, 1.0)
    points, triangles, _, _ = toon_lighter.lighter(*came, 900, care, longest=0.2)
    assert len(triangles) <= 900 and (points[:, 1] < 0.03).sum() == np.isinf(care).sum()


def test_no_edge_gets_longer_than_told_and_light_cloth_is_left_alone():
    points, triangles, _, _ = toon_lighter.lighter(*cloth(), 10, longest=0.05)
    ends = points[np.array(triangles)]
    assert np.linalg.norm(ends - np.roll(ends, 1, axis=1), axis=2).max() <= 0.05 + 1e-9
    came = cloth()
    points, triangles, _, _ = toon_lighter.lighter(*came, 10 ** 6)
    assert len(points) == len(came[0]) and len(triangles) == 2 * len(came[1])


def seated(points, weights, look):
    """The places of trousers with the thighs level and the shins down."""
    out, left = np.zeros_like(points), np.ones(len(points))
    turned = lambda at, pivot, down: pivot + np.stack([at[:, 0] - pivot[0], *(down * np.stack([at[:, 2] - pivot[2], pivot[1] - at[:, 1]]))], axis=1)
    for side in ("Left", "Right"):
        hip, knee = (np.array(look.joints[side + bone]) for bone in ("UpLeg", "Leg"))
        level = turned(points, hip, 1)
        for number, bone in enumerate(look.bones):
            bone = bone.split(":")[-1]
            if bone.startswith(side) and any(word in bone for word in ("Leg", "Foot", "Toe")):
                out += weights[:, number:number + 1] * (level if bone == side + "UpLeg" else points + turned(knee[None], hip, 1)[0] - knee)
                left -= weights[:, number]
    return out + left[:, None] * points


def test_trousers_keep_their_form_when_who_wears_them_sits():
    """Thinned by their places alone they were slit over the knees then, and the skin showed."""
    look = person("male", whole=True)
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    toon_outfits.OUTFITS["nobody"] = dict(bottom=dict(kind="trousers", pattern="plain", colours=dict(cloth=(120, 120, 80)), cut=dict(sculpted=toon_sculpt.MUCH["trousers"])),
                                          shoes=dict(kind="sneakers", pattern="plain", colours=dict(cloth=(240, 240, 240), sole=(250, 250, 250), detail=(20, 20, 20))))
    try:
        legs = toon_clothes.cut_and_painted(look, 256)["bottom"]
    finally:
        del toon_outfits.OUTFITS["nobody"]
    whole = toon_tailor.mesh_of(SimpleNamespace(at=legs.cloth.at, pieces=legs.cloth.pieces), legs.sheet, legs.follow)
    light = toon_tailor.mesh_of(legs.cloth, legs.sheet, legs.follow)
    assert sum(len(face) - 2 for face in whole[1]) > 20000 and len(light[1]) <= toon_lighter.MANY <= 4500

    def astray(mesh, at):
        places = seated(mesh[0], mesh[3], look) if at else mesh[0]
        return np.linalg.norm(toon_tailor.near(seated(whole[0], whole[3], look) if at else whole[0], SimpleNamespace(points=places, triangles=np.array(mesh[1])))[2] - (seated(whole[0], whole[3], look) if at else whole[0]), axis=1)

    blind = toon_lighter.lighter(*whole, toon_lighter.MANY)
    for at, mesh, least in ((False, light, 0.0025), (True, light, 0.0030)):
        assert np.quantile(astray(mesh, at), 0.99) < least, (at, np.quantile(astray(mesh, at), 0.99))
    assert np.quantile(astray(light, True), 0.99) < 0.8 * np.quantile(astray(blind, True), 0.99)


if __name__ == "__main__":
    run_all(globals(), "toon_lighter")
