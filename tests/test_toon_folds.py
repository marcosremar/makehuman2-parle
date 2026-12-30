"""
    License information: data/licenses/makehuman_license.txt

    No fold on the front of a face: on the two standard heads, the six people and all of the cast no part of the skin round nose, cheeks and mouth looks backwards (`toon_relief.turned_back`). With large
    cheeks the skin once lay over itself at the rim of the relief, seen as two small dark slits. The holes of the nose are holes (`nostril_rim`): their walls may look any way, but they go up into the nose.   Run: python tests/test_toon_folds.py [names]   (a minute and a half on four cores; numpy alone)
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tools")]
import toon_heads  # noqa: E402
import toon_relief as relief  # noqa: E402
import toon_start  # noqa: E402


def folds(who):
    one = toon_heads.PEOPLE_AND_TARGETS.get(who)
    sex, variant = (one["sex"], who) if one else (who, None)
    points = toon_start.to_blender(toon_start.shaped(sex, variant=variant))
    marks, laid = toon_heads.marks_of(points), toon_heads.LAID[sex, variant][0]
    local = (points[:relief.SKIN] - marks.middle) / marks.unit
    may = relief.inside().copy()
    may[relief.rings()[relief.CONTACT - relief.FIRST - len(relief.ROUND) + 1:relief.CONTACT - relief.FIRST + 1]] = True
    faces = toon_start.base().faces["body"][..., 0]
    if laid.field.told["nostril_rim"]:
        for _, loops, _ in relief.nostril_loops():
            may[np.concatenate(loops[:4])] = True
            # From the opening to the floor each loop lies higher in the nose than the one before; the floor itself is level.
            deep, high = ([float(one(local[loop]).mean()) for loop in loops[3::-1]] for one in (laid.field.nose, lambda place: place[:, 2]))
            if not (max(deep) < 0.001 and deep[-1] < deep[0] - 0.005 and all(b > a for a, b in zip(high[:3], high[1:3])) and high[3] > high[2] - 0.003):
                return who, [["a nostril is no hole", *np.round(deep + high, 3).tolist()]]
    return who, local[faces[relief.turned_back(local, faces, may, laid.field)]].mean(axis=1).round(2).tolist()


if __name__ == "__main__":
    names = sys.argv[1:] or ["female", "male", *toon_heads.PEOPLE_AND_TARGETS]
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        wrong = [f"{who}: {len(places)} at {places[:3]}" for who, places in pool.imap(folds, names) if places]
    assert not wrong, "folds on a face: " + "; ".join(wrong)
    print("ok no fold on", len(names), "heads")
