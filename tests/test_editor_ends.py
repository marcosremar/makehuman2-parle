#!/usr/bin/env python3
"""
    The ends of the sliders of the face (`ENDS` in core/toon/shape.py) on our two standard heads, made here by `tools/toon_start.py`: nothing breaks at an end, nor where two sliders of one group
    stand at theirs together. Run: python tests/test_editor_ends.py   (about a minute; numpy, scipy, cv2; no window, no Blender)

    What breaks is told by measures, not by eye: skin that is turned over, a lid inside the globe, a tooth before the lips, an eye that does not shut, a mouth that stays open or does not open.
"""
import itertools
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import parle_mouth  # noqa: E402
import toon_eyes  # noqa: E402
import toon_start  # noqa: E402
from core.toon import shape  # noqa: E402
from core.toon.figure import Figure, Shaped  # noqa: E402

BLINK, OPEN = {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0}, {"jawOpen": 1.0}
FACE = [name for name, one in shape.SLIDERS.items() if one.tab == "face" and not one.side]


class Head:
    def __init__(self, path):
        self.figure = Figure.read(path, images=False)
        self.shaped = Shaped(self.figure, shape.SLIDERS)
        self.spans = {piece.part + piece.name: (points, self.figure.whole.triangles[triangles] - points.start) for piece, points, triangles in self.figure.whole.spans}
        self.skin, net = next(value for word, value in self.spans.items() if word.startswith("skin"))
        self.eyes = next(value for word, value in self.spans.items() if word.startswith("eyes"))
        self.teeth = next(value for word, value in self.spans.items() if "teeth" in word)[0]
        rest = self.figure.whole.points
        spot = shape.Spot(rest[self.skin], self.figure.marks, "any")
        self.known, self.unit = spot.known, self.figure.marks.unit
        # The head and the throat; what lies in the mouth no one sees, and it is folded at rest.
        shown = spot.z > self.known.foot[2] - 0.6
        self.net = net[shown[net].all(axis=1)]
        self.was = self.facing(rest[self.skin])
        self.big = np.linalg.norm(self.was, axis=1) > 2e-8
        self.front = net[(spot.y[net] < 0.6).all(axis=1) & (np.abs(spot.z[net]) < 2).all(axis=1)]
        # What a ray to the teeth can meet: the lower face alone, which is asked about a thousand times.
        self.lower = self.front[(spot.x[self.front] < 1.0).all(axis=1) & (np.abs(spot.z[self.front] - self.known.mouth) < 0.9).all(axis=1)]
        # Of these the ones that are no lining of the mouth, which lies on an island of the map of its own.
        self.outer = ~parle_mouth.skin_island(self.figure.piece("skin").uv)[self.lower].any(axis=1)
        self.upper = self.front[(spot.x[self.front] < 1.2).all(axis=1) & (np.abs(spot.z[self.front]) < 0.7).all(axis=1)]

    def facing(self, skin):
        a, b, c = (skin[self.net[:, corner]] for corner in range(3))
        return np.cross(b - a, c - a)

    def at(self, values, keys=None):
        points = self.shaped.at(values)[0]
        if keys:
            there, moves, _ = self.shaped.face(keys, values)
            points = points.copy()
            points[there] += moves
        return points

    def turned_over(self, points):
        """Triangles of the skin that look the other way than at rest."""
        now = self.facing(points[self.skin])
        cos = (self.was * now).sum(axis=1) / np.maximum(np.linalg.norm(self.was, axis=1) * np.linalg.norm(now, axis=1), 1e-16)
        return np.flatnonzero((cos < 0) & self.big)

    def in_the_globes(self, points, values):
        """How deep the lids lie in the eye (metres), and nothing for those that lay in it at rest."""
        deep, rest = 0.0, self.figure.whole.points[self.skin]
        for middle, radius, now, large in shape.globes(self.figure.marks, self.shaped.held(values)):
            some = (np.linalg.norm(rest - middle, axis=1) > radius) & (np.linalg.norm(rest - middle, axis=1) < 1.5 * radius)
            deep = max(deep, float((large - np.linalg.norm(points[self.skin][some] - now, axis=1)).max()))
        return deep

    def ahead(self, points, net=None):
        """The skin seen from the front, as a surface to ask how far ahead it is (aside, up)."""
        look = lambda some: some[:, [0, 2, 1]] * (1, 1, -1)
        return toon_eyes.Front(look(points[self.skin]), self.front if net is None else net), look

    def eye_shown(self, points):
        """What share of the globe's front, as wide as the open lids are, is not covered by skin."""
        skin, look = self.ahead(points, self.upper)
        globe = look(points[self.eyes[0]])
        middle = [(globe[mine].min(axis=0) + globe[mine].max(axis=0)) / 2 for mine in (globe[:, 0] > 0, globe[:, 0] < 0)]
        ball, out = toon_eyes.Front(globe, self.eyes[1]), []
        for one in middle:
            x, z = np.meshgrid(np.linspace(-0.24, 0.24, 17), np.linspace(-0.15, 0.15, 13))
            at = one[:2] + np.stack([x.ravel(), z.ravel()], axis=1) * self.unit
            out.append(float((ball.look(at)[2] > skin.look(at)[2] + 1e-5).mean()))
        return out

    def teeth_shown(self, points, beside=False):
        """How many points of the teeth and gums lie before the skin, seen from the front; `beside`: only those that are not in the mouth but come out through cheek or jaw."""
        skin, look = self.ahead(points, self.lower)
        teeth = look(points[self.teeth])
        which, _, ahead = skin.look(teeth[:, :2])
        shown = teeth[:, 2] > ahead + 1e-5
        return int((shown & (which >= 0) & self.outer[which] if beside else shown).sum())


HEADS = {}


def built(sex, folder):
    """One of the two files, made in a process of its own: both take as long as one."""
    subprocess.run([sys.executable, str(ROOT / "tools/toon_start.py"), str(folder), "--only", sex], check=True, stdout=subprocess.DEVNULL)
    return folder / f"{toon_start.SEXES[sex]}.glb"


def heads():
    if not HEADS:
        folder = Path(tempfile.mkdtemp(prefix="toon-ends-"))
        with ThreadPoolExecutor(2) as pool:
            for sex, path in pool.map(lambda sex: (sex, built(sex, folder)), toon_start.SEXES):
                HEADS[sex] = Head(path)
    return HEADS.items()


def singles():
    for name in FACE + ["head_big"]:
        one = shape.SLIDERS[name]
        yield {name: one.low}
        yield {name: one.high}


def pairs():
    """Two of one group, and nose with mouth, at all four corners."""
    for one, two in itertools.combinations(FACE, 2):
        groups = {shape.SLIDERS[one].group, shape.SLIDERS[two].group}
        if len(groups) == 1 or groups in ({"nose", "mouth"}, {"eyes", "brows"}, {"face", "jaw"}):
            for a, b in itertools.product(*((shape.SLIDERS[name].low, shape.SLIDERS[name].high) for name in (one, two))):
                yield {one: a, two: b}


def test_the_table():
    assert set(FACE) <= set(shape.ENDS), set(FACE) - set(shape.ENDS)
    for name, (low, high) in shape.ENDS.items():
        assert -1 <= low <= -0.2 and 0.2 <= high <= 1, name
        for one in (name, f"{name}_left", f"{name}_right"):
            assert one not in shape.SLIDERS or (shape.SLIDERS[one].low, shape.SLIDERS[one].high) == (low, high), one


def broken(head, values):
    points, out = head.at(values), []
    over = head.turned_over(points)
    if len(over):
        where = (points[head.skin][head.net[over]].mean(axis=(0, 1)) - head.figure.marks.middle) / head.unit
        out.append(f"{len(over)} triangles turned over, about {np.round(where, 2)}")
    deep = head.in_the_globes(points, values)
    if deep > 2e-4:
        out.append(f"a lid {1000 * deep:.2f} mm in the eye")
    if teeth := head.teeth_shown(points):
        out.append(f"{teeth} points of the teeth before the lips")
    return out


def whole(sex, head, values):
    wrong = broken(head, values)
    return [f"{sex} {values}: {'; '.join(wrong)}"] if wrong else []


def eyes(sex, head, values):
    shut, open_ = max(head.eye_shown(head.at(values, BLINK))), min(head.eye_shown(head.at(values))) if len(values) < 2 else 1
    return [f"{sex} {values}: shut {shut:.3f}, open {open_:.2f}"] if shut > 0.005 or open_ < 0.25 else []


def mouth(sex, head, values):
    points = head.at(values, OPEN)
    shown, out, falls = head.teeth_shown(points), head.teeth_shown(points, True), -head.shaped.face(OPEN, values)[1][:, 2].min() / head.unit
    return [f"{sex} {values}: {shown} points of the teeth are seen, {out} come out beside the mouth, the jaw goes {falls:.2f}"] if shown < 10 or out or falls < 0.25 else []


def on_both(judge, cases):
    """What `judge(sex, head, values)` says against each case (a list), on both heads at once, each in a process of its own."""
    heads()
    if not hasattr(os, "fork"):
        return [line for sex, head in heads() for values in cases for line in judge(sex, head, values)]
    import multiprocessing
    with multiprocessing.get_context("fork").Pool(1 if os.environ.get("TOON_PART") else 4) as pool:
        return [line for lines in pool.imap(_judged, [(judge.__name__, sex, cases[part::2]) for sex in HEADS for part in range(2)]) for line in lines]


def _judged(task):
    judge, sex, cases = task
    return [line for values in cases for line in globals()[judge](sex, HEADS[sex], values)]


def told(found):
    assert not found, f"{len(found)}:\n  " + "\n  ".join(found[:25])


def test_each_end():
    told(on_both(whole, list(singles())))


# All neighbours at their ends, a quarter of them in each: in one it took minutes.
def test_neighbours_at_their_ends_1():
    told(on_both(whole, list(pairs())[::4]))


def test_neighbours_at_their_ends_2():
    told(on_both(whole, list(pairs())[1::4]))


def test_neighbours_at_their_ends_3():
    told(on_both(whole, list(pairs())[2::4]))


def test_neighbours_at_their_ends_4():
    told(on_both(whole, list(pairs())[3::4]))


def test_an_end_is_reached():
    """What the window lets one drag to is what one gets: no end is quietly held back by much."""
    told([f"{sex} {name}: {head.shaped.held(values)[name]:.2f} of {value:.2f}" for sex, head in heads() for values in singles() for name, value in values.items()
          if abs(head.shaped.held(values)[name]) < 0.93 * abs(value)])


def test_the_ears_are_found_on_the_finer_net():
    """The ear the sliders turn about is the ear, however fine the net of the face beside it is: taken for half of the skull, it was made larger with the head behind it."""
    import toon_heads
    for sex, head in heads():
        points = toon_start.to_blender(toon_start.shaped(sex))
        marks = toon_heads.marks_of(points)
        local = (points[:toon_start.SKIN] - marks.middle) / marks.unit
        ear = local[(toon_heads.ear_points()[:toon_start.SKIN] > 0.97) & (local[:, 0] > 0)]
        half = np.ptp(ear, axis=0)[1:] / 2
        assert (head.known.ear_half < half + 0.03).all(), f"{sex}: an ear {np.round(head.known.ear_half, 2)} large, it is {np.round(half, 2)}"
        assert (np.abs(head.known.ear[1:] - (ear.max(axis=0) + ear.min(axis=0))[1:] / 2) < half).all(), f"{sex}: the ear lies at {np.round(head.known.ear, 2)}"


def test_pairs_that_are_too_much_are_braked():
    """Both at their high ends they stay under `TOGETHER` ends of one in all, one alone is not touched, and nothing jumps on the way."""
    for one, two in shape.BRAKES:
        high = {name: shape.SLIDERS[name].high for name in (one, two)}
        share = lambda values: sum(values[name] / high[name] for name in high)
        now = shape.braked(high)
        assert 1 < share(now) <= shape.TOGETHER, (one, two, now)
        assert shape.braked({one: high[one], two: 0.0}) == {one: high[one], two: 0.0}
        assert shape.braked({one: high[one], two: shape.SLIDERS[two].low}) == {one: high[one], two: shape.SLIDERS[two].low}
        way = [shape.braked({one: high[one], two: part * high[two]}) for part in np.linspace(0, 1, 201)]
        assert max(abs(share(b) - share(a)) for a, b in zip(way, way[1:])) < 0.01, (one, two)
        assert max(abs(b[one] - a[one]) for a, b in zip(way, way[1:])) < 0.01, (one, two)


def test_eyes_shut_and_open():
    of_eyes = [values for values in pairs() if {shape.SLIDERS[name].group for name in values} <= {"eyes", "brows"}]
    told(on_both(eyes, [{}, *singles(), *of_eyes]))


def test_the_mouth_opens():
    """With the jaw open the lower lip goes down by a quarter of an eye distance at least, and teeth are seen between the lips."""
    told(on_both(mouth, [{}, *singles()]))


if __name__ == "__main__":
    import time
    wanted, wrong = sys.argv[1:], 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not wanted or name[5:] in wanted):
            begun = time.time()
            try:
                test()
                print("ok", name[5:], f"{time.time() - begun:.0f} s", flush=True)
            except AssertionError as error:
                wrong += 1
                print("FAILED", name[5:], f"{time.time() - begun:.0f} s", error, flush=True)
    sys.exit(bool(wrong))
