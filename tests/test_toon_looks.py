"""
    License information: data/licenses/makehuman_license.txt

    What the finished faces do (`tools/toon_start.py`), on some of the cast with the form all of them have (`toon_heads.FORM`), which the made-up face of `test_toon_eyes` has not: a lid that shuts never lies in the
    globe and leaves no slit, beside the shut eye the face goes over into the temple without a step, with the jaw open nothing from inside of the mouth comes out through cheeks or chin and no skin lies over itself there,
    and the lower teeth in front are as tall as teeth.   Run: python tests/test_toon_looks.py [names]   (a minute on four cores; numpy and scipy alone)
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tools")]
import toon_eyes  # noqa: E402
import toon_heads  # noqa: E402
import toon_relief as relief  # noqa: E402
import toon_start  # noqa: E402
import toon_words  # noqa: E402

WHO = ("larissa", "rafael", "ana", "bruno", "manoel", "rosa")


def of_eyes(who, sex, points):
    """What is wrong with the lids of somebody."""
    wrong, eyes = [], toon_heads.eyes_of(points, sex, who)
    for eye in eyes.both:
        lids, unit, hidden = eye.lids, eye.unit, toon_eyes.HIDDEN_RINGS
        rest = lids.grid()
        for key, whole in toon_eyes.LID_KEYS.items():
            step = lids.grid(whole) - rest
            off = min(np.linalg.norm((rest + much * step)[hidden:], axis=2).min() for much in np.linspace(0, 1, 9)) - eye.radius
            if off < 0.002 * unit:
                wrong.append(f"{key} takes a lid {off / unit:.4f} near the globe")
        shut = lids.grid((1.0, 1.0))
        share, up = np.linspace(lids.look["inner"][0] + 0.03, lids.look["outer"][0] - 0.03, 60) * unit, toon_eyes.COLUMNS[0]
        line = lambda part: np.interp(share, *(shut[hidden][part][np.argsort(shut[hidden][part][:, 0])][:, :2].T))
        slit = (line(np.arange(up + 1)) - line(np.r_[np.arange(up, lids.count), 0])).max() / unit
        if slit > 0:
            wrong.append(f"shut there is a slit of {slit:.4f}")
        # Level lines over the end of the shut eye: the face falls away to the temple more and more, and nowhere stands out from that. (It stood out by 0.010 and more, seen as a light scar.)
        rings, count = shut.shape[:2]
        number = np.arange(rings * count).reshape(rings, count)
        on = np.roll(number, -1, axis=1)
        quads = np.stack([number[:-1], on[:-1], on[1:], number[1:]], axis=-1)[hidden:].reshape(-1, 4)
        front = toon_eyes.Front(shut.reshape(-1, 3) / unit, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]))
        corner = lids.start[up] / unit
        for high in (0.0, 0.04, 0.08):
            aside = corner[0] + np.linspace(-0.08, 0.05, 27)
            ahead = front.look(np.column_stack([aside, 0 * aside + corner[1] + high]))[2]
            ahead = ahead[np.isfinite(ahead)]
            even = np.polyval(np.polyfit(np.arange(len(ahead)), ahead, 2), np.arange(len(ahead)))
            if len(ahead) < 12 or np.abs(ahead - even).max() > 0.007:
                wrong.append(f"beside the shut eye, {high} over its corner, a step of {np.abs(ahead - even).max(initial=0):.3f} ({len(ahead)} places)")
    return wrong


def of_mouth(who, sex, points):
    """What is wrong with the open mouth, on the net of MakeHuman."""
    wrong, own = [], toon_start.shaped(sex, variant=who)
    marks = toon_heads.marks_of(points)
    known, unit = toon_heads.shape.known(marks), marks.unit
    plain = toon_start.shaped(sex, False, who)
    moves = toon_start.keys_of(own, toon_heads.told(sex, who)[0]["head"], toon_heads.jaw_share(own, plain), toon_heads.mouth_share(own, plain))
    rest, hidden = (points[:relief.SKIN] - marks.middle) / unit, relief.inside()
    faces = toon_start.triangles_of("body")[0]
    across = lambda place: np.cross(place[faces[:, 1]] - place[faces[:, 0]], place[faces[:, 2]] - place[faces[:, 0]])
    middle, shown = rest[faces].mean(axis=1), ~hidden[faces].any(axis=1)
    # (Not the lips and what is right beside them: they turn in and out on purpose.)
    away = np.hypot(middle[:, 0] / known.corner[0], (middle[:, 2] - known.mouth) / 0.30) > 1.25
    face = shown & away & (middle[:, 1] < 1.2) & (middle[:, 2] < known.mouth + 0.3) & (middle[:, 2] > known.foot[2] - 0.5)
    rows = relief.rings()
    for key in ("", "jawOpen", "viseme_O", "viseme_aa", "mouthSmileLeft"):
        now = rest + (toon_start.to_blender(moves[key][:relief.SKIN]) / unit if key else 0)
        one, two = across(rest), across(now)
        over = face & ((one * two).sum(axis=1) < 0)
        # (Slivers a millimetre wide under the chin of the stout may: 0.008 at the most on Tiao, where the cuts beside Rafael's chin once had 0.06.)
        if np.linalg.norm(one[over], axis=1).sum() > 0.012:
            wrong.append(f"{key}: {over.sum()} faces of cheeks and chin turned over, {middle[over][:2].round(2).tolist()}")
        # The pocket behind lips and cheeks stays behind the skin next to it. (Where the mouth is not.)
        lining = np.flatnonzero(hidden & (np.hypot(rest[:, 0] / known.corner[0], (rest[:, 2] - known.mouth) / 0.12) > 1.2) & (rest[:, 1] < 0.9))
        # (Not the skin of the nostrils and round them: that looks into the hole or straight down, and what lies behind the root of the lip is before it.)
        nostrils = np.concatenate([loop for _, loops, _ in relief.nostril_loops() for loop in loops])
        skin = np.setdiff1d(np.flatnonzero(~hidden & (rest[:, 1] < 1.2) & (np.hypot(rest[:, 0] / known.corner[0], (rest[:, 2] - known.mouth) / 0.12) > 1.0)), nostrils)
        far, near = cKDTree(now[skin]).query(now[lining])
        out = np.where(far < 0.15, ((now[lining] - now[skin[near]]) * relief.normals(now, faces[shown])[skin[near]]).sum(axis=1), 0)
        # And from the front the skin is met first. (Through the open mouth one sees to the back of the head: that is no skin before it.)
        seen = now[:, [0, 2, 1]] * (1, 1, -1)
        met = toon_eyes.Front(seen, faces[shown]).look(seen[lining][:, :2])[2]
        ahead = np.where(np.isfinite(met), seen[lining][:, 2] - met, 0)
        out = np.maximum(out, np.where(ahead < 0.5, ahead, 0))
        if out.max(initial=0) > 0.002:
            wrong.append(f"{key or 'at rest'}: the inside of the mouth comes {out.max():.3f} out of the skin at {rest[lining[out.argmax()]].round(2).tolist()}")
        # And no flap hangs across the corners: the first rows inside are nearly as broad as the lips.
        inner = min(np.abs(now[rows[relief.CONTACT - relief.FIRST + deep][[11, 12]], 0]).min() / np.abs(now[rows[relief.CONTACT - relief.FIRST][[11, 12]], 0]).min() for deep in (1, 2, 3))
        if inner < 0.75:
            wrong.append(f"{key or 'at rest'}: a flap across the corner of the mouth, {inner:.2f} of its breadth")
    # The lower row stays behind lip and chin, wide open too.
    first, last = toon_start.LOWER
    row, steps = toon_start.arch(own[first:last], True)[0], moves["jawOpen"]
    now = row + toon_start.kept_in(row, toon_start.along(own[first:last], steps[first:last], row), own, steps)
    ahead = now[:, 2] - toon_eyes.Front((own + steps)[:relief.SKIN], faces[shown]).look(now[:, :2])[2]
    ahead = ahead[np.isfinite(ahead) & (ahead < 0.035)] / unit
    if ahead.max(initial=-1) > 0:
        wrong.append(f"the lower teeth or their gum come {ahead.max():.3f} out of the chin")
    for (first, last), low in ((toon_start.UPPER, False), (toon_start.LOWER, True)):
        row = toon_start.arch(own[first:last], low)[0] / unit
        ahead = row[row[:, 2] > row[:, 2].max() - 0.12]
        if not 0.15 < np.ptp(ahead[:, 1]) < 0.45:
            wrong.append(f"the {'lower' if low else 'upper'} teeth in front with their gum are {np.ptp(ahead[:, 1]):.2f} tall")
    return wrong


def looked_at(who):
    sex = toon_heads.PEOPLE_AND_TARGETS[who]["sex"]
    points = toon_start.to_blender(toon_start.shaped(sex, variant=who))
    return who, of_eyes(who, sex, points) + of_mouth(who, sex, points)


if __name__ == "__main__":
    names = sys.argv[1:] or WHO
    toon_words.fill()
    if names == ["all"]:
        names = list(toon_heads.TARGETS)
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        found = [f"{who}: {one}" for who, wrong in pool.imap(looked_at, names) for one in wrong]
    assert not found, "\n".join(["what faces do:", *found])
    print("ok", len(names), "faces")
