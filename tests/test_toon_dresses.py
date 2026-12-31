"""The dress of the women of Rio (`tools/toon_dresses.py`) on the made-up person of `toon_dressed.py`: run with `python tests/test_toon_dresses.py` (numpy only)."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_clothes  # noqa: E402
import toon_dresses  # noqa: E402
import toon_outfits  # noqa: E402
import toon_tailor  # noqa: E402
from test_toon_tops_kinds import folded  # noqa: E402
from toon_dressed import person, reach, run_all, standing_over  # noqa: E402

COLOURS = {"plain": dict(cloth=(120, 200, 180)), "chintz": dict(cloth=(206, 34, 56), flower=(252, 238, 226), other=(250, 190, 50), third=(246, 130, 170), leaf=(60, 150, 80), middle=(250, 210, 90))}
MADE = {}


def worn(pattern="plain"):
    """The made-up woman in the dress: (who she is, the top as `cut_and_painted` gives it)."""
    if pattern not in MADE:
        look = person("female", whole=True)
        look.name, look.bottom, look.collar = "nobody", None, toon_clothes.neckline_of(look)
        toon_outfits.OUTFITS["nobody"] = {"top": dict(kind="dress", pattern=pattern, colours=COLOURS[pattern])}
        try:
            MADE[pattern] = look, toon_clothes.cut_and_painted(look, 512)["top"]
        finally:
            del toon_outfits.OUTFITS["nobody"]
    return MADE[pattern]


def test_the_dress_can_be_sewn_and_painted():
    for pattern in COLOURS:
        look, top = worn(pattern)
        cloth = top.cloth
        used = np.unique(np.concatenate([piece.grid.ravel() for piece in cloth.pieces.values()]))
        assert np.isfinite(cloth.at[used]).all() and np.isfinite(top.sheet.colour).all()
        assert max(folded(cloth.at, cloth.pieces[name].grid) for name in ("front", "back")) < 100
        assert len(cloth.triangles()) < 6000, len(cloth.triangles())
        # Both sides are the same, but for what lifts single places off the skin.
        assert np.abs(cloth.at[used] - cloth.at[cloth.twin[used]] * toon_tailor.FLIP)[np.isin(used, cloth.pieces["front"].grid)].max() < 0.002


def test_no_skin_stands_over_it():
    look, top = worn()
    trunk = top.cloth.triangles("front", "back")
    inside = (look.skin.points[:, 2] > top.cut.hem + 0.01) & (look.skin.points[:, 2] < top.cut.hole[0][2] - 0.01) & (np.abs(look.skin.points[:, 0]) < 0.17)
    arms = look.skin.weights[:, [number for number, bone in enumerate(look.bones) if "Arm" in bone or "Hand" in bone]].sum(axis=1) > 0.3
    over = standing_over(look.skin.points[inside & ~arms], top.cloth.at, trunk)
    assert np.nanmax(over) < 0.0005, np.nanmax(over)


def test_the_skirt_lies_on_the_hips_and_is_level():
    """On who stands. (Until 2026-12-24 it went out from the hips like a bell, and this asked for that: the owner wants a straight short skirt, as wide at the hem as at the hips.)"""
    look, top = worn()
    names, stood = top.cloth.triangles("front", "back"), toon_tailor.standing(top.cloth.at, top.follow, look)
    ring = np.unique(np.concatenate([top.cut.front[0], top.cut.back[0]]))
    low = stood[ring, 2]
    assert np.ptp(low) < 0.012 and abs(low.mean() - top.how["hem_at"] * look.skin.points[:, 2].max()) < 0.03, (np.ptp(low), low.mean())
    wide = np.array([reach(stood, names, height)[:2].sum() for height in np.linspace(low.max() + 0.005, top.cut.waist_at, 12)])
    assert np.argmin(wide) >= len(wide) - 2, np.round(wide, 3)
    assert 0.85 * wide.max() < wide[0] < 1.02 * wide.max(), np.round(wide, 3)


def test_the_bands_lie_on_the_cloth():
    """The two over the chest are each other's mirror and go up to the knot."""
    _, top = worn()
    cloth = top.cloth
    left, right = (cloth.pieces[f"band {side}"].grid for side in ("left", "right"))
    assert np.abs(cloth.at[left] - cloth.at[right[::-1]] * toon_tailor.FLIP).max() < 1e-6
    assert np.linalg.norm(cloth.at[left[:, -1]].mean(axis=0) - top.cut.knot) < 0.02
    # The other ends lie nowhere open: the two are one binding, and meet in the middle of the back.
    for grid in (left, right):
        end = cloth.at[grid[1:-1]][:, 0]
        end = end if np.abs(end[:, 0]).max() < 0.002 else cloth.at[grid[:, 0]]
        assert np.abs(end[:, 0]).max() < 0.002 and end[:, 1].min() > 0.02, end


def test_the_knots_lie_in_the_middle_and_hide_where_the_folds_begin():
    look, top = worn()
    cloth, m = top.cloth, top.cut
    for name in ("knot neck", "knot waist"):
        at = cloth.at[cloth.pieces[name].grid]
        assert abs(at[..., 0].mean()) < 0.001
        starts = [toon_tailor.on(cloth, piece, places)[0] for piece, places, *_ in m.folds + m.fine if piece == "front" and (places[0][1] > 0.9) == (name == "knot neck")]
        far = [np.abs(start[[0, 2]] - at.reshape(-1, 3)[:, [0, 2]].mean(axis=0)) for start in starts]
        assert len(far) > 4 and max(gap[1] for gap in far) < 0.022, far


def test_the_strap_lies_on_the_neck():
    look, top = worn()
    grid = top.cloth.pieces["strap"].grid
    gap = toon_tailor.near(top.cloth.at[grid[1:-1]].reshape(-1, 3), look.skin)[2] - top.cloth.at[grid[1:-1]].reshape(-1, 3)
    far = np.linalg.norm(gap, axis=1)
    assert 0.002 < far.min() and far.max() < 0.020, (far.min(), far.max())


def test_the_skirt_goes_with_both_thighs():
    look, top = worn()
    bones, front = list(look.bones), top.cut.front
    left, right = (top.follow[:, bones.index(name)] for name in ("LeftUpLeg", "RightUpLeg"))
    middle, side = front[1, front.shape[1] // 2], front[1, -3]
    assert abs(left[middle] - right[middle]) < 0.10 and left[middle] > 0.25
    assert left[side] > 0.6 and right[side] < 0.1
    # From one thread to the next nothing changes in a step.
    assert np.abs(np.diff(left[front[:8]], axis=1)).max() < 0.2
    for name, place in top.cut.knots.items():
        assert np.ptp(top.follow[top.cloth.pieces[name].grid], axis=(0, 1)).max() < 1e-9


def test_bare_shoulders_stay():
    look, top = worn()
    gives = toon_clothes.toon_tops.under_the_neckline(look, top.cut, top.how)
    # (The bust under the front goes in as well, up to a finger inside of its edges, or it came through between two threads; what is beside and behind stays.)
    under, high = look.skin.points[gives], top.cut.hole[0][2]
    over = under[under[:, 2] > high]
    assert gives.any() and (np.abs(over[:, 0]) < top.cut.hole[0][0]).all() and (over[:, 2] < top.cut.knot[2]).all() and (over[:, 1] < top.cut.knot[1] + 0.06).all()


if __name__ == "__main__":
    run_all(globals(), "toon_dresses")
