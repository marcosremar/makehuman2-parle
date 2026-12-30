"""
    License information: data/licenses/makehuman_license.txt

    The map of the skin: no pixel belongs to two places of the skin farther apart than 4 mm (but for a few in the fold at the corner of an eye, `FEW`), on the standard heads, the six people and all of the cast. The room the mouth has on the map (`toon_relief.ROOM`)
    once ran into the island of the upper arm, and the shade of an arm showed as a streak on a chin.   Run: python tests/test_toon_map.py [names]   (some two minutes on four cores; numpy alone)
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tools")]
import toon_heads  # noqa: E402
import toon_start  # noqa: E402

FAR = 0.004                                                        # metres
# What is left, and may be: some pixels in the fold at the corner of one eye, where a spiky line of old skin is sewn to the lid or a full lip goes back into the crease (at the most 49 of 4 million, 10 mm apart, on 2026-12-24).
FEW, NEVER = 60, 0.012


class Enough(Exception):
    """The map is known: nothing after it is wanted."""


def shared(who):
    """The pixels of the map that belong to two places: (who, how many, some of the places)."""
    one, kept = toon_heads.PEOPLE_AND_TARGETS.get(who), {}
    places = toon_start.toon_eyes.drawn_brows

    def seen(flat, faces, size, ground, rule):
        kept.update(flat=flat, faces=faces, points=sys._getframe(1).f_locals["skin"][sys._getframe(1).f_locals["of"]])
        raise Enough

    before, toon_start.painted, toon_start.keys_of = (toon_start.painted, toon_start.keys_of), seen, lambda points, *_: {name: np.zeros_like(points) for name in toon_start.KEYS}
    try:
        toon_start.made(one["sex"] if one else who, who if one else None)
    except Enough:
        pass
    finally:
        toon_start.painted, toon_start.keys_of = before
    assert places is toon_start.toon_eyes.drawn_brows
    pixel, which, inner, shares = toon_start.texels(kept["flat"], kept["faces"], toon_start.SKIN_MAP)
    own = inner > 0.02
    pixel, which, shares = pixel[own], which[own], shares[own]
    place = (kept["points"][kept["faces"][which]] * shares[..., None]).sum(axis=1)
    order = np.argsort(pixel, kind="stable")
    pixel, place = pixel[order], place[order]
    wrong = np.flatnonzero((pixel[1:] == pixel[:-1]) & (np.linalg.norm(place[1:] - place[:-1], axis=1) > FAR))
    worst = np.linalg.norm(place[wrong + 1] - place[wrong], axis=1).max(initial=0)
    return who, len(wrong), float(worst), [np.round(np.r_[place[one], place[one + 1]], 3).tolist() for one in wrong[:: max(len(wrong) // 3, 1)][:3]]


if __name__ == "__main__":
    names = sys.argv[1:] or ["female", "male", *toon_heads.PEOPLE_AND_TARGETS]
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        found = list(pool.imap(shared, names))
    wrong = [f"{who}: {many} pixels, up to {1000 * worst:.1f} mm apart, {places}" for who, many, worst, places in found if many > FEW or worst > NEVER]
    assert not wrong, "the map holds two places at once:\n" + "\n".join(wrong)
    print("ok each pixel one place,", len(names), "heads")
