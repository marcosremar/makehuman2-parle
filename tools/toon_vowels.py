"""The mouths of our own heads under the ruler of `native_mouth`, and the weights of their shapes that come nearest to the vowels of natives.

    python tools/toon_vowels.py heads FOLDER [NAME...]                      makes the heads (`toon_start`) and lays what is measured of them into FOLDER/<name>.npz, with <name>.glb beside it
    python tools/toon_vowels.py measure FOLDER viseme_O=0.5 jawOpen=0.1     what every head of the folder does under these weights
    python tools/toon_vowels.py recipes FOLDER OUT.json TABLE.json... [--forward FORWARD.json]     the recipes for the vowels of the tables of `native_mouth.py table`
    python tools/toon_vowels.py check FOLDER PHOTOS face_landmarker.task [TABLE.json...]     what the landmarker reads in photographs of whole faces (`toon_vowels_photo.py FOLDER PHOTOS trials --span 2.6
                                                                            --views front --who all`, or with the recipes in place of "trials") beside this ruler, and beside the natives of the tables

The points are found on every head by their place, none by hand: the corners and the line where the lips meet are the ring of the net where the jaw parts them (`toon_relief.rings`), the borders of the red
are where the paint of the lips ends on the middle line, the edges of the open lips are what one sees from the front (the lowest place of the upper lip, the highest of the lower one), the chin and the
bridge of the nose are the landmarks of the head, the corners of the eyes are those of the lids. All shapes are straight steps, so a head under any weights is a sum of a few numbers.

The measures have the names and the meaning of `native_mouth.measures`, in distances between the outer corners of the eyes, and are given against the closed mouth of the same head as
`native_mouth.about_rest` does: "wide" and "wide_in" as shares of it, "open" as it is, all others as steps away from it.

How far the ruler of the videos agrees (`check`: 13 mouths of each of 8 heads, photographed from the front and read by the landmarker): opening 1.02 times ours, jaw 0.98, corners up 1.14, width 0.90. On our
heads a mouth looks to it as much wider as it is open (`WIDER`, `as_read`). With people it does not: then an English "i" (0.98 of the closed mouth as read, 0.11 open) would be an eighth narrower than the
closed mouth. So the recipes are found with the true places of our points. Our closed lips it reads as 0.02 open. How far lips come forward it does not see from the front: no recipe leans on that.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_mouth  # noqa: E402

# Eight heads that have little in common, none with a beard over its lips: who, and of which sex.
HEADS = {"larissa": "female", "ana": "female", "rosa": "female", "mei": "female", "bruno": "male", "carlos": "male", "kaua": "male", "davi": "male"}
# What a recipe may be made of: the plain shapes, one movement each, and none of the `viseme_*`, so that a recipe stays right when those are drawn anew. The two sides of a shape go together.
# Tried and left out, for the pictures were wrong where the numbers were right: `mouthClose` (met the low jaw under nearly closed lips of an "oʊ", and the corners hung in folds), `mouthRoll*` (closed an "o" by
# rolling in lips that should come forward).
PAIRS = {"mouthStretch": ("mouthStretchLeft", "mouthStretchRight"), "mouthSmile": ("mouthSmileLeft", "mouthSmileRight")}
SHAPES = ("jawOpen", "mouthPucker", "mouthFunnel", "mouthStretch", "mouthSmile")
# Shapes that make a mouth narrow and such as make it broad are never in one recipe: they pull against each other, and what is left of both is an accident.
NARROW, BROAD = {"mouthPucker", "mouthFunnel"}, {"mouthStretch", "mouthSmile"}
# What the landmarker adds to the width of our own mouths (share of the closed mouth) for each eye distance they are open.
WIDER = 0.98
# How near a recipe is to a vowel is counted in these steps of each measure: as far off as this in one is as bad as this far off in another. How far the upper lip comes forward counts only where it was
# measured on heads that turn (`native_mouth_forward.py`, on the branch of the French): what the landmarker guesses of it from the front is nothing.
STEP = {"wide": 0.05, "open": 0.010, "jaw": 0.020, "corner_up": 0.030, "forward_up": 0.020}
# A shape more has to bring the heads nearer by at least this share, or it is left out.
WORTH, MOST = 0.12, 3
# And a shape at full weight costs as much as being off by this many steps: of two ways to one mouth the one with less in it is taken.
COST = 0.4
# Vowels that move, by the names of the aligner: they get a recipe for their beginning and one for their end too, read off their mean curve at these shares of the vowel.
MOVING, BEGIN_END = ("aj", "aw", "ɔj", "ej", "ow", "əw", "aɪ", "aʊ", "ɔɪ", "eɪ", "oʊ"), {"begin": 0.2, "end": 0.8}
# The round vowels are laid by eye, beside the photographs of the people: what the ruler sees (how far apart the corners are, how open the middle is) does not say how round a mouth is, and its recipes gave a flat
# slit where people pout, with full lips and a small hole in the middle. These are the "clear" ones; in running speech they are played by USUAL of it, and a vowel that ends round ends as the second table says.
BY_EYE = {"fr": {"y": {"viseme_U": 0.60}, "u": {"viseme_U": 0.60, "mouthFunnel": 0.20}, "o": {"viseme_U": 0.50, "mouthFunnel": 0.35}, "ɔ̃": {"viseme_U": 0.50, "mouthFunnel": 0.25},
                 "ø": {"viseme_U": 0.50, "mouthFunnel": 0.35}, "œ": {"viseme_U": 0.30, "viseme_O": 0.30}, "ɔ": {"viseme_U": 0.25, "viseme_O": 0.30}, "ɑ̃": {"viseme_U": 0.20, "viseme_O": 0.30},
                 "ə": {"viseme_U": 0.40, "mouthFunnel": 0.25}},
          "en": {"u": {"viseme_U": 0.45, "mouthFunnel": 0.15}, "oʊ": {"viseme_U": 0.30, "viseme_O": 0.25}, "ɔɹ": {"viseme_U": 0.50, "mouthFunnel": 0.20}, "ʊ": {"viseme_U": 0.30, "viseme_O": 0.20},
                 "ɔ": {"viseme_O": 0.40, "jawOpen": 0.28}},
          "pt": {"u": {"viseme_U": 0.45}, "ũ": {"viseme_U": 0.45}, "o": {"viseme_U": 0.35, "viseme_O": 0.15}, "õ": {"viseme_U": 0.35, "viseme_O": 0.15}, "ɔ": {"viseme_O": 0.40, "jawOpen": 0.16}}}
ENDS_ROUND, USUAL = {"en": {"oʊ": {"viseme_U": 0.45, "mouthFunnel": 0.15}}}, 0.85
# The mouths on which the two rulers are compared (`check`).
TRIALS = {"rest": {}, "jaw30": {"jawOpen": 0.3}, "jaw60": {"jawOpen": 0.6}, "aa": {"viseme_aa": 1.0}, "ee": {"viseme_E": 1.0}, "ih": {"viseme_I": 1.0}, "oh": {"viseme_O": 1.0}, "oh50": {"viseme_O": 0.5},
          "oo": {"viseme_U": 1.0}, "oo50": {"viseme_U": 0.5}, "pucker": {"mouthPucker": 1.0}, "funnel": {"mouthFunnel": 1.0}, "stretch": {"mouthStretch": 1.0}, "smile50": {"mouthSmile": 0.5}}
# The rings of the net (counted from the line where the lips meet, outwards below nought) whose places on the middle line can be the edge one sees of an open lip.
EDGE = (-4, 3)


def whole(weights):
    """Weights with the pairs written out: {"mouthSmile": 0.2} is that much of the left and of the right."""
    out = {}
    for name, much in weights.items():
        for one in PAIRS.get(name, (name,)):
            out[one] = out.get(one, 0.0) + much
    return out


# ---- the points of a head

def head_of(person, who):
    """What is measured of a finished character of `toon_start.made` (right after it was made: the relief of its lips is asked for): `rest`, places x 3, and `steps`, {key: places x 3}, in metres, x to the
    left of the character, y up, z ahead; `name`, which place is what."""
    import toon_heads
    import toon_relief as relief
    import toon_start as start
    skin = person.parts[0]
    order = np.full(skin.place.max() + 1, -1)
    order[skin.place] = np.arange(len(skin.place))
    points = start.to_blender(start.shaped(person.sex, variant=who))
    marks = toon_heads.marks_of(points)
    net, contact = relief.rings(), relief.CONTACT - relief.FIRST
    of_net = start.to_blender(skin.points[order[:start.SKIN]] / person.large)
    rows, names = [], []

    def place(name, *shares):
        """A place as shares of points of the skin: (point, share)..."""
        rows.append(shares)
        names.append(name)

    line = net[contact]
    left, right = line[np.argmax(of_net[line, 0])], line[np.argmin(of_net[line, 0])]
    for name, ring in (("corner", contact), ("inner", contact + 1)):
        # (The ring inside of it at the same two places.)
        place(name + "_right", (net[ring][list(line).index(right)], 1.0))
        place(name + "_left", (net[ring][list(line).index(left)], 1.0))
    laid = toon_heads.LAID.get((person.sex, who))
    paint = start.paint_for(person.sex, who)
    for name, middle, low in (("top", net[:, 0], 0), ("bottom", net[:, 19], 1)):
        line = middle[:contact + 1]
        share = np.linspace(0, 1, 21)[:-1]
        fine = np.concatenate([of_net[a] + share[:, None] * (of_net[b] - of_net[a]) for a, b in zip(line, line[1:])])
        if laid:
            red = relief.red(laid[0].field, (fine - marks.middle) / marks.unit, paint.get("lip_way"))[low]
        else:
            red = toon_heads.lip_share((fine - marks.middle) / marks.unit, toon_heads.shape.known(marks), paint["lips"])
        # From outside towards the line of the lips the first place that is half red.
        at = int(np.argmax(red >= 0.5))
        a, b = line[at // 20], line[at // 20 + 1]
        place(name, (a, 1 - share[at % 20]), (b, share[at % 20]))
        for ring in range(contact + EDGE[0], contact + EDGE[1] + 1):
            place(f"edge_{name}", (net[ring][0 if name == "top" else 19], 1.0))
    middle = np.flatnonzero(np.abs(of_net[:, 0]) < 0.02 * marks.unit)
    nearest = lambda spot: middle[np.linalg.norm(of_net[middle] - spot, axis=1).argmin()]
    place("chin", (nearest(marks.chin), 1.0))
    # (The landmarker's bridge lies between the inner corners of the eyes.)
    front = middle[of_net[middle, 1] < marks.middle[1] + 0.2 * marks.unit]
    place("bridge", (front[np.abs(of_net[front, 2] - marks.middle[2]).argmin()], 1.0))
    take = lambda values: np.array([sum(share * values[order[point]] for point, share in row) for row in rows])
    eyes = toon_heads.eyes_of(points, person.sex, who).both
    corners = [start.to_file(eye.outward(eye.lids.grid()[start.toon_eyes.HIDDEN_RINGS][start.toon_eyes.COLUMNS[0]])) * person.large for eye in eyes]
    keys = [key for key in skin.keys if key.startswith(("mouth", "viseme_", "jaw"))]
    return SimpleNamespace(who=who, sex=person.sex, name=np.array(names), rest=take(skin.points), steps={key: take(skin.keys[key]) for key in keys}, eyes=np.array(corners))


def kept(head, path):
    np.savez_compressed(path, who=head.who, sex=head.sex, name=head.name, rest=head.rest, keys=np.array(list(head.steps)), steps=np.array(list(head.steps.values())), eyes=head.eyes)


def fetched(path):
    held = np.load(path)
    return SimpleNamespace(who=str(held["who"]), sex=str(held["sex"]), name=held["name"], rest=held["rest"], steps=dict(zip(held["keys"].tolist(), held["steps"])), eyes=held["eyes"])


def built(task):
    """One head made and written (a picture of it can be taken from the .glb): seventeen seconds."""
    import toon_heads
    import toon_start
    import toon_words
    who, folder = task
    toon_words.fill()
    person = toon_start.made(toon_heads.PEOPLE_AND_TARGETS[who]["sex"], who)
    head = head_of(person, who)
    if folder:
        kept(head, Path(folder) / f"{who}.npz")
        toon_start.written(Path(folder) / f"{who}.glb", person, None)
    return head


def heads(names=tuple(HEADS), folder=None):
    """The heads of these people, several at once; those that lie in `folder` already are read there."""
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
    known = {who: fetched(Path(folder) / f"{who}.npz") for who in names if folder and (Path(folder) / f"{who}.npz").exists()}
    left = [(who, folder) for who in names if who not in known]
    if left:
        with Pool(min(4, os.cpu_count() or 1, len(left))) as pool:
            known |= {head.who: head for head in pool.imap(built, left)}
    return [known[who] for who in names]


def toon_glb_axes(places):
    """Places of a file (y up, the face to +z) in Blender's axes."""
    return np.stack([places[..., 0], -places[..., 2], places[..., 1]], axis=-1)


# ---- the ruler

def points_under(head, weights):
    """The places of a head under weights, in eye distances from the bridge of the nose."""
    now = head.rest + sum((much * head.steps[key] for key, much in whole(weights).items()), np.zeros_like(head.rest))
    unit = np.linalg.norm(head.eyes[0] - head.eyes[1])
    return (now - head.rest[head.name == "bridge"][0]) / unit


def absolute(head, weights):
    """The measures as they stand, not yet against the closed mouth."""
    now = points_under(head, weights)
    at = lambda name: now[head.name == name]
    one = lambda name: at(name)[0]
    top, bottom, chin = one("top"), one("bottom"), one("chin")
    # What one sees from the front of the edge of a lip: the lowest place of the upper one, the highest of the lower one.
    over, under = at("edge_top")[:, 1].min(), at("edge_bottom")[:, 1].max()
    corner = (one("corner_left") + one("corner_right")) / 2
    return {"wide": np.linalg.norm(one("corner_left") - one("corner_right")), "wide_in": np.linalg.norm(one("inner_left") - one("inner_right")), "open": over - under, "open_out": top[1] - bottom[1],
            "upper": top[1] - over, "lower": under - bottom[1], "jaw": -chin[1], "forward_up": top[2], "forward_low": bottom[2], "corner_forward": corner[2], "corner_up": corner[1]}


def measure(head, weights):
    """{measure: number} of a head under weights, against its own closed mouth, as `native_mouth.about_rest` gives them."""
    now, rest = absolute(head, weights), absolute(head, {})
    return {name: float(now[name] / rest[name] if name in ("wide", "wide_in") else max(now[name] - max(rest[name], 0.0), 0.0) if name == "open" else now[name] - rest[name]) for name in native_mouth.MEASURES}


def as_read(measures):
    """The same as the landmarker would read it from a photograph of our head: only the width is another."""
    return {**measures, "wide": measures["wide"] + WIDER * measures["open"], "wide_in": measures["wide_in"] + WIDER * measures["open"]}


# ---- the recipes

class Crowd:
    """Several heads under the ruler at once, for the many tries of a recipe: `read(shapes, weights)` gives heads x measures of STEP. The opening goes below nought where lips would run
    through each other."""

    def __init__(self, heads):
        names = heads[0].name
        assert all((head.name == names).all() for head in heads)
        self.at = {name: np.flatnonzero(names == name) for name in dict.fromkeys(names)}
        unit = np.array([np.linalg.norm(head.eyes[0] - head.eyes[1]) for head in heads])[:, None, None]
        self.rest = np.stack([head.rest for head in heads]) / unit
        self.steps = {shape: np.stack([sum(head.steps[key] for key in PAIRS.get(shape, (shape,))) for head in heads]) / unit for shape in SHAPES}
        self.still = self.raw(self.rest)

    def raw(self, now):
        one = lambda name: now[:, self.at[name][0]]
        return {"wide": np.linalg.norm(one("corner_left") - one("corner_right"), axis=1), "open": now[:, self.at["edge_top"], 1].min(axis=1) - now[:, self.at["edge_bottom"], 1].max(axis=1),
                "jaw": -one("chin")[:, 1], "corner_up": (one("corner_left") + one("corner_right"))[:, 1] / 2, "forward_up": one("top")[:, 2]}

    def read(self, shapes, weights):
        now = self.raw(self.rest + sum(much * self.steps[shape] for shape, much in zip(shapes, weights)))
        # (The lips overlap by a hair at rest: up to there nothing is open.)
        opened = now["open"] - np.maximum(self.still["open"], 0)
        out = {name: now[name] - self.still[name] for name in STEP} | {"open": opened, "wide": now["wide"] / self.still["wide"]}
        return np.stack([out[name] for name in STEP], axis=1)


def fit_together(shapes):
    """Whether shapes can be one recipe."""
    return not (shapes & NARROW and shapes & BROAD)


def recipe(targets, crowd, most=MOST):
    """The weights that bring the heads of `crowd` nearest to a vowel. `targets`: {measure: number} against the closed mouth, as the table of `native_mouth` has them; those of STEP count, one that is not
    told is free. Gives ({shape: weight}, {measure: (mean of the heads, how far the heads are from the target in the mean)}, how far off in all, in steps of STEP)."""
    from scipy.optimize import least_squares
    told = np.array([name in targets for name in STEP])
    aim, step = np.array([targets.get(name, 0.0) for name in STEP]), np.array(list(STEP.values()))

    def off(weights, shapes, cost=0.0):
        far = ((crowd.read(shapes, weights) - aim) / step)[:, told].ravel() / np.sqrt(len(crowd.rest))
        return np.concatenate([far, cost * np.asarray(weights)])

    def fitted(shapes):
        best = least_squares(off, np.full(len(shapes), 0.2), bounds=(0, 1), args=(shapes, COST), xtol=1e-4, ftol=1e-4, max_nfev=25)
        return 2 * best.cost, dict(zip(shapes, best.x))

    # Every single shape, then the best few with one more each, and again: few shapes rather than many.
    found, front = ((off(np.zeros(0), ()) ** 2).sum(), {}), [()]
    for _ in range(most):
        tried = {tuple(sorted((*before, shape))) for before in front for shape in SHAPES if shape not in before and fit_together({*before, shape})}
        rows = sorted((fitted(shapes) for shapes in tried), key=lambda row: row[0])
        front = [tuple(row[1]) for row in rows[:4]]
        if np.sqrt(rows[0][0]) < (1 - WORTH) * np.sqrt(found[0]) - 0.02:
            found = rows[0]
        elif found[1]:
            break
    weights = {shape: round(float(much), 2) for shape, much in found[1].items() if much >= 0.02}
    now = crowd.read(tuple(weights), tuple(weights.values()))
    near = {name: (round(float(now[:, n].mean()), 4), round(float(np.abs(now[:, n] - aim[n]).mean()), 4) if told[n] else None) for n, name in enumerate(STEP)}
    return weights, near, round(float(np.sqrt((off(tuple(weights.values()), tuple(weights)) ** 2).sum())), 2)


def tables_of(files):
    """What the languages found: ({language: {vowel: row}}, {language: {vowel: curve}}), out of files as `native_mouth.py table` writes them, or with one "language" and its "vowels"."""
    tables, curves = {}, {}
    for file in files:
        held = json.loads(Path(file).read_text(encoding="utf-8"))
        if "vowels" in held:
            tables[held["language"]], curves[held["language"]] = held["vowels"], held.get("curves", {})
        else:
            tables |= {language: rows for language, rows in held.items() if language in native_mouth.VOWELS}
            curves |= held.get("curves", {})
    return tables, curves


def told_by(row, ahead=None):
    """The targets of one vowel out of the table of `native_mouth`: {measure: mean of the people}; `ahead`, how far its upper lip comes forward if somebody measured that."""
    return {name: row[name][0] for name in STEP if name in row and name != "forward_up"} | ({} if ahead is None else {"forward_up": ahead})


def ahead_of(files):
    """{language: {vowel: how much further forward the upper lip is than in the spread vowels}} out of the files of `native_mouth_forward.py`. A single vowel is known too badly: all round ones get the number of
    the round ones together. In a spread vowel the upper lip of our heads stays where it is, so this is a step from the closed mouth."""
    out = {}
    for file in files:
        for language, groups in json.loads(Path(file).read_text(encoding="utf-8")).items():
            out[language] = {vowel: groups["round"]["up"][0] for vowel in ("y", "u", "ø", "œ", "o", "ɔ", "ɔ̃")} | {vowel: row["up"][0] for vowel, row in groups.items() if vowel == "ɑ̃"}
    return out


def on_curve(curve, share):
    """The targets at a `share` of the way through a vowel, out of the "curves" of the table: its first step lies before the vowel and its last after it."""
    inside = np.linspace(0, 1, native_mouth.STEPS - 2)
    return {name: float(np.interp(share, inside, curve[name][1:-1])) for name in STEP if name in curve and name != "forward_up"}


def cooked(task):
    language, vowel, kind, targets, crowd = task
    return language, vowel, kind, recipe(targets, crowd)


def rounded_by_eye(told):
    """The recipes {language: {vowel: {kind: weights}}} with the round vowels as BY_EYE has them."""
    import unicodedata
    plain = lambda vowel: unicodedata.normalize("NFD", vowel)
    out = {language: {vowel: dict(kinds) for vowel, kinds in vowels.items()} for language, vowels in told.items()}
    for language, vowels in out.items():
        by_eye, ends = ({plain(vowel): weights for vowel, weights in table.get(language, {}).items()} for table in (BY_EYE, ENDS_ROUND))
        for vowel, kinds in vowels.items():
            mine = by_eye.get(plain(vowel))
            if mine:
                kinds |= {"clear": dict(mine), "all": {name: round(USUAL * much, 3) for name, much in mine.items()}}
                if "begin" in kinds:
                    kinds["begin"] = dict(mine)
            if plain(vowel) in ends:
                kinds["end"] = dict(ends[plain(vowel)])
    return out


def recipes(tables, crowd, curves=None, ahead=None):
    """{language: {vowel: {"all" and "clear": {shape: weight}}}} for tables {language: {vowel: row}} of `native_mouth`, and beside it the same with what the heads do and how far they are off. A vowel that
    moves (MOVING) has "begin" and "end" too, if `curves` {language: {vowel: curve}} tells it."""
    tasks = [(language, vowel, kind, told_by(row[kind], (ahead or {}).get(language, {}).get(vowel)), crowd) for language, vowels in tables.items() for vowel, row in vowels.items() for kind in ("all", "clear") if kind in row]
    tasks += [(language, vowel, kind, on_curve(curve, share), crowd) for language, vowels in (curves or {}).items() if language in tables for vowel, curve in vowels.items()
              if vowel in MOVING and vowel in tables[language] for kind, share in BEGIN_END.items()]
    out, near = {}, {}
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        for language, vowel, kind, (weights, reached, far) in pool.imap(cooked, tasks):
            out.setdefault(language, {}).setdefault(vowel, {})[kind] = {name: much for shape, much in weights.items() for name in PAIRS.get(shape, (shape,))}
            near.setdefault(language, {}).setdefault(vowel, {})[kind] = {"off": far, "heads": reached}
    return rounded_by_eye(out), near


def seen_by_landmarker(photos, model):
    """What the landmarker reads in the photographs of `toon_vowels_photo.py` from the front: {(who, language, vowel): (weights, measures against the closed mouth of the same head)}."""
    import cv2
    import mediapipe as mp
    vision, rows, points, turns = mp.tasks.vision, [], [], []
    options = vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.IMAGE, output_facial_transformation_matrixes=True)
    with vision.FaceLandmarker.create_from_options(options) as finder:
        for row in json.loads((Path(photos) / "index.json").read_text(encoding="utf-8")):
            if not row["file"].endswith("-front.jpg"):
                continue
            picture = cv2.cvtColor(cv2.imread(str(Path(photos) / row["file"])), cv2.COLOR_BGR2RGB)
            seen = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=picture))
            if not seen.face_landmarks:
                print("no face seen in", row["file"])
                continue
            rows.append(row)
            points.append([(p.x * picture.shape[1], p.y * picture.shape[0], p.z * picture.shape[1]) for p in seen.face_landmarks[0]])
            turns.append(np.array(seen.facial_transformation_matrixes[0])[:3, :3])
    out = {}
    for who in dict.fromkeys(row["who"] for row in rows):
        mine = [number for number, row in enumerate(rows) if row["who"] == who]
        value = native_mouth.measures(native_mouth.upright(np.array(points)[mine], np.array(turns)[mine])[0])
        still = [n for n, number in enumerate(mine) if rows[number]["vowel"] == "rest"]
        if not still:
            raise SystemExit(f"no photograph of {who} with the mouth closed (vowel \"rest\")")
        rest = {name: float(value[name][still[0]]) for name in value}
        for n, number in enumerate(mine):
            row = rows[number]
            out[who, row["language"], row["vowel"]] = row["weights"], native_mouth.about_rest({"middle": {name: float(value[name][n]) for name in value}}, rest)
    return out


def checked(folder, photos, model, tables=None):
    """Prints both rulers side by side, measure by measure and mouth by mouth. Gives {measure: (likeness, slope, start, mean step between them)}, theirs = slope x ours + start."""
    seen, heads_, out = seen_by_landmarker(photos, model), {}, {}
    ours = {key: as_read(measure(heads_.setdefault(key[0], fetched(Path(folder) / f"{key[0]}.npz")), weights)) for key, (weights, _) in seen.items()}
    keys = [key for key in seen if key[2] != "rest"]
    for name in ("wide", "open", "jaw", "corner_up", "forward_up", "forward_low"):
        mine, theirs = np.array([ours[key][name] for key in keys]), np.array([seen[key][1][name] for key in keys])
        slope, start = np.polyfit(mine, theirs, 1)
        out[name] = np.corrcoef(mine, theirs)[0, 1], slope, start, np.abs(mine - theirs).mean()
        print(f"{name:12} likeness {out[name][0]:.2f}, the landmarker reads {slope:.2f} x ours {start:+.3f}, {out[name][3]:.3f} apart in the mean")
    native = {(language, vowel): row for language, vowels in (tables or {}).items() for vowel, row in vowels.items()}
    for language, vowel in dict.fromkeys(key[1:] for key in keys):
        mine = [key for key in keys if key[1:] == (language, vowel)]
        told = native.get((language, vowel), {}).get("clear", {})
        print(language, f"{vowel:8}", " | ".join(f"{name} ours {np.mean([ours[key][name] for key in mine]):.3f} read {np.mean([seen[key][1][name] for key in mine]):.3f}"
                                                 + (f" native {told[name][0]:.3f}" if name in told else "") for name in ("wide", "open", "jaw", "forward_low")))
    return out


def main(words):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=("heads", "measure", "recipes", "check"))
    parser.add_argument("folder")
    parser.add_argument("more", nargs="*")
    parser.add_argument("--forward", action="append", default=[], help="what native_mouth_forward.py wrote")
    asked = parser.parse_args(words)
    if asked.what == "heads":
        found = heads(tuple(asked.more) or tuple(HEADS), asked.folder)
        print(len(found), "heads:", ", ".join(head.who for head in found))
    elif asked.what == "measure":
        weights = {name: float(much) for name, much in (word.split("=") for word in asked.more)}
        for path in sorted(Path(asked.folder).glob("*.npz")):
            head = fetched(path)
            print(f"{head.who:8}", " ".join(f"{name} {number:.3f}" for name, number in measure(head, weights).items()))
    elif asked.what == "check":
        checked(asked.folder, asked.more[0], asked.more[1], tables_of(asked.more[2:])[0])
    else:
        tables, curves = tables_of(asked.more[1:])
        out, near = recipes(tables, Crowd(heads(tuple(HEADS), asked.folder)), curves, ahead_of(asked.forward))
        Path(asked.more[0]).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        for language, vowels in out.items():
            for vowel, kinds in vowels.items():
                for kind, weights in kinds.items():
                    one = near[language][vowel][kind]
                    print(language, vowel, kind, weights, "off", one["off"], {name: pair for name, pair in one["heads"].items() if pair[1] is not None})


if __name__ == "__main__":
    main(sys.argv[1:])
