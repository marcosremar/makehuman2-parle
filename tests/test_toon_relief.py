"""
    License information: data/licenses/makehuman_license.txt

    Nose and mouth built of bodies (`tools/toon_relief.py`): on broad and narrow noses, thin and full lips, the young and the old, the finer net of the finished character lies on the surface that was told, also
    after a figure has let its head down (then the net once was laid at the old place, and the noses were in shreds); nothing is turned over; the lips meet at rest and part with the jaw.
    Run: python tests/test_toon_relief.py   (about a minute and a half; numpy alone)
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tools")]
import toon_heads  # noqa: E402
import toon_relief  # noqa: E402
import toon_start  # noqa: E402

WHO = [("female", "larissa"), ("female", "marta"), ("male", "pedro"), ("male", "manoel")]


def seen(sex, who):
    """The skin of a finished character round nose and mouth: places (eye distances), its triangles, the body, the field."""
    person = toon_start.made(sex, who)
    skin = person.parts[0]
    laid = toon_heads.LAID[sex, who][0]
    points = toon_start.shaped(sex, variant=who)
    marks = toon_heads.marks_of(toon_start.to_blender(points))
    large = person.large
    return (toon_start.to_blender(skin.points) / large - marks.middle) / marks.unit, skin, laid.field, marks.unit * large


def check(sex, who):
    local, skin, field, unit = seen(sex, who)
    x = np.abs(local[:, 0])
    front = (field.region(local) > 0.97) & (local[:, 1] < field.meet_y.min() + 0.02) & (toon_relief.corner_free(field, local) == 1)
    off = np.minimum(*(np.abs(field(local[front], np.full(front.sum(), low))) for low in (False, True)))
    assert front.sum() > 500, f"{who}: only {front.sum()} points in the middle of the face"
    # (Towards its rim the relief is evened into the cheek on purpose, up to 0.013; laid at the wrong place it was 0.052 off.)
    assert np.quantile(off, 0.99) < 0.020, f"{who}: the net lies {np.quantile(off, 0.99):.3f} eye distances off the bodies"
    # Every triangle there looks the way the surface looks.
    faces = skin.faces[front[skin.faces].all(axis=1)]
    a, b, c = (local[faces[:, corner]] for corner in range(3))
    across, middle = np.cross(b - a, c - a), (a + b + c) / 3
    slope = [field.slope(middle, np.full(len(middle), low)) for low in (False, True)]
    wrong = np.all([(across * way).sum(axis=1) < 0 for way in slope], axis=0) & (np.linalg.norm(across, axis=1) > 2e-5)
    assert wrong.sum() <= 0.01 * len(faces), f"{who}: {wrong.sum()} of {len(faces)} triangles turned over"
    # The two edges of the lips: together at rest, apart when the jaw is open.
    line = (x < 0.7 * field.half) & (np.abs(local[:, 2] - field.meet(local[:, 0])) < 0.012) & (np.min([np.abs(local[:, 1] - field.lip(np.minimum(x, field.half), low)[2]) for low in (False, True)], axis=0) < 0.02)
    falls = -toon_start.to_blender(skin.keys["jawOpen"])[line, 2] / unit
    assert line.sum() > 20 and falls.min() < 0.25 * falls.max() and falls.max() > 0.2, f"{who}: the jaw takes the lips {falls.min():.2f} to {falls.max():.2f} along"


if __name__ == "__main__":
    for sex, who in WHO:
        check(sex, who)
        print("ok", who, flush=True)
