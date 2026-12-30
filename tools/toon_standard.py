"""
    License information: data/licenses/makehuman_license.txt

    The style of this fork: one standard woman and one standard man, and nobody's measures.

    The ground is the anatomy of MakeHuman itself: the base mesh hm08 as a plain young adult (the mean of its three phenotypes, average in weight, muscle and height). How that figure is proportioned,
    standing in the first instant of `idle`, is told in `data/parle_toon/anatomy.json`. What makes a cartoon of it is told here, in round numbers chosen by eye, each group with its reason. No
    character of anybody was measured for them.

    The head is built the way one learns to draw it: a ball for the skull, an egg for the jaw, two balls for the cheeks and one for the chin, a ball for the tip of the nose, two small ones for its
    wings and a bar for its bridge (SOLIDS), run into each other softly. Where the eyes, the mouth and the edge of the lips are is told by itself (PLACES). `face` reads off that drawing all that
    `toon_face` asks of a face. The body is the anatomy, made taller and slimmer level by level (STANCE, WIDTHS); `body` gives it in the form `toon_body.to_shape` draws from.

    Faces are counted in eye distances from the middle between the eyes (aside, back, up), bodies in thousandths of the stature. numpy alone.
"""
import functools
import json
from pathlib import Path

import numpy as np

ANATOMY = Path(__file__).resolve().parents[1] / "data" / "parle_toon" / "anatomy.json"

# Each solid: its middle, half its size, and how softly it runs into those before it; the bridge has two ends, each with its thickness.
# A woman's face is a short egg, widest at the cheeks, with a small round chin; a man's is longer by a quarter of an eye distance, its jaw as wide as its cheeks and its chin broad. A small nose
# with a round tip looks friendly; a man's is half as large again. The skull is a plain ball, higher over the eyes than the face is under them: that looks young.
SOLIDS = {
    "female": dict(
        skull=((0, 0.82, 0.43), (1.05, 1.15, 1.13), 0), jaw=((0, 0.42, -0.50), (0.87, 0.63, 0.86), 0.45), cheek=((0.44, 0.13, -0.52), (0.42, 0.36, 0.40), 0.30),
        chin=((0, -0.02, -1.18), (0.28, 0.27, 0.22), 0.35), bridge=(((0, -0.13, 0.02), 0.12), ((0, -0.36, -0.42), 0.10), 0.16),
        wing=((0.12, -0.32, -0.55), (0.085, 0.115, 0.08), 0.06), tip=((0, -0.42, -0.50), (0.15, 0.16, 0.14), 0.10)),
    "male": dict(
        skull=((0, 0.86, 0.43), (1.07, 1.20, 1.14), 0), jaw=((0, 0.46, -0.62), (0.95, 0.68, 1.00), 0.45), cheek=((0.47, 0.16, -0.60), (0.42, 0.36, 0.44), 0.30),
        chin=((0, 0.00, -1.42), (0.36, 0.34, 0.24), 0.35), bridge=(((0, -0.12, 0.02), 0.14), ((0, -0.40, -0.50), 0.125), 0.16),
        wing=((0.16, -0.33, -0.655), (0.105, 0.14, 0.10), 0.06), tip=((0, -0.45, -0.605), (0.18, 0.19, 0.165), 0.10)),
}
# The lines of a drawn face, in heights under the eyes. A large eye is a third as high as it is wide apart from the other; its outer corner stands a little higher than the inner one, so the look is awake.
# The mouth lies in the upper half of what is under the nose. Lips: how high each is, and how far they stand before the skin.
PLACES = {
    "female": dict(inner=(0.24, -0.05), outer=(0.77, 0.00), lids=(0.165, -0.155), nose=-0.64, mouth=(0.35, -0.92), lips=(0.095, 0.125), full=0.075, fold=-1.10),
    "male": dict(inner=(0.25, -0.05), outer=(0.76, -0.01), lids=(0.145, -0.135), nose=-0.78, mouth=(0.42, -1.08), lips=(0.075, 0.115), full=0.055, fold=-1.27),
}
# An ear is as high as the nose is long, from the brow to its foot, and small: top, foot, front, back, how wide the head is there, how far it stands off.
EARS = {"female": (0.14, -0.50, 0.92, 1.26, 1.00, 0.20), "male": (0.14, -0.62, 0.97, 1.37, 1.04, 0.22)}


# ---- the drawing of a head

def ball(places, middle, size):
    """How far places are off a ball that is stretched along the axes (less than nothing in it): right at its skin, and near enough elsewhere."""
    away = (places - np.array(middle, float)) / size
    far = np.linalg.norm(away, axis=-1)
    return np.where(far < 1e-6, -min(size), far * (far - 1) / np.maximum(np.linalg.norm(away / size, axis=-1), 1e-9))


def bar(places, one, two):
    """The same of a bar with round ends, each as thick as it is told."""
    (start, thick), (end, thin) = one, two
    way = np.subtract(end, start).astype(float)
    share = np.clip((places - np.array(start, float)) @ way / (way @ way), 0, 1)
    return np.linalg.norm(places - start - share[..., None] * way, axis=-1) - thick - share * (thin - thick)


def joined(one, other, soft):
    if not soft:
        return np.minimum(one, other)
    near = np.maximum(soft - np.abs(one - other), 0) / soft
    return np.minimum(one, other) - near * near * soft / 4


def off(places, head):
    """How far places are off the drawn head, both sides alike."""
    places, found = np.abs(np.asarray(places, float) * (1, 0, 0)) + np.asarray(places, float) * (0, 1, 1), None
    for name, (one, two, soft) in head.items():
        far = bar(places, one, two) if name == "bridge" else ball(places, one, two)
        found = far if found is None else joined(found, far, soft)
    return found


def along(head, start, way, outside=True):
    """How far along a line the skin of the drawn head is: the first of it from outside, and the last from within; nan where there is none."""
    far = np.arange(0, 6 if outside else 1.9, 0.01)
    into = off(np.add(start, far[:, None] * np.asarray(way, float)), head)
    # Half across a nose is measured from its middle, which is in it.
    into *= np.sign(into[0]) if outside else -1
    cross = np.flatnonzero((into[:-1] > 0) & (into[1:] <= 0))
    if not len(cross):
        return np.nan
    at = cross[0] if outside else cross[-1]
    return float(far[at] + 0.01 * into[at] / (into[at] - into[at + 1]))


def in_front(head, aside, up):
    """The place of the skin one sees there from in front."""
    return np.array([aside, along(head, (aside, -3.0, up), (0, 1, 0)) - 3.0, up])


def face(sex, solids=None, places=None):
    """A face in the form of `toon_face.wanted_of`: what is told of it is what the drawing tells."""
    import toon_face

    head, at = solids or SOLIDS[sex], places or PLACES[sex]
    front = functools.partial(in_front, head)
    (wide, meet), (upper, lower), full = at["mouth"], at["lips"], at["full"]
    tip, wing, chin = head["tip"], head["wing"], head["chin"]
    bare = front(0, meet)[1]
    corner = front(wide, meet) + (0, 0.02, 0.01)
    # Over the mouth runs a bow from the middle to the corners; the lips stand before it, the more the nearer to the middle.
    bow = lambda share: bare + (corner[1] - bare) * abs(share) ** 2
    lip = lambda share, up, much: np.array([share * wide, bow(share) - full * much * (1 - 0.8 * share ** 2), meet + up * (1 - 0.6 * share ** 2)])
    named = {
        "root of the nose": front(0, -0.04), "bridge of the nose": front(0, (tip[0][2] - 0.04) / 2), "tip of the nose": np.array([0, tip[0][1] - tip[1][1], tip[0][2]]),
        "foot of the tip": front(0, tip[0][2] - 0.35 * tip[1][2]), "under the nose": front(0, at["nose"]) - (0, 0.03, 0),
        "edge of the upper lip": lip(0, upper, 0.70), "front of the upper lip": lip(0, 0.5 * upper, 1.0), "where the lips meet": lip(0, 0, 0.55), "front of the lower lip": lip(0, -0.5 * lower, 1.0),
        "edge of the lower lip": lip(0, -lower, 0.45), "fold under the lip": front(0, at["fold"]) + (0, 0.02, 0), "chin": front(0, chin[0][2] - 0.05), "foot of the chin": np.array([0, chin[0][1] - 0.35 * chin[1][1], chin[0][2] - chin[1][2] * 0.98]),
        "inner corner of the eye": np.array([at["inner"][0], -0.17, at["inner"][1]]), "outer corner of the eye": np.array([at["outer"][0], -0.10, at["outer"][1]]),
        "top of the eye": np.array([0.52, -0.27, at["lids"][0]]), "foot of the eye": np.array([0.51, -0.25, at["lids"][1]]),
        "top of the wing": np.array([0, 0, 0.055]) + wing[0] + (0.75 * wing[1][0], 0, 0), "wing of the nose": np.add(wing[0], (wing[1][0], 0, 0)), "foot of the wing": np.add(wing[0], (0.85 * wing[1][0], 0.04, -0.75 * wing[1][2])),
        "corner of the mouth": corner, "peak of the upper lip": lip(0.24, 1.10 * upper, 0.70), "side of the upper lip": lip(0.62, 1.10 * upper, 0.55), "side of the lower lip": lip(0.62, -lower, 0.40),
    }
    # Round the lips and at the nostrils a head has forms the drawing has not; there the lips are told by their own curve, and the rest is left as it is.
    far, rows = {}, (at["fold"] - meet, -lower, 0.0, upper)
    for name, start, way, outside in toon_face.lines({**named, **{part: np.full(3, np.nan) for part in toon_face.JAWS if part not in named}}):
        words = name.split()
        if name.startswith(("lip", "fine lip")):
            share, level = map(float, words[-2:])
            far[name] = 3 + (lip(share, 0, np.interp(level, (-1, -0.75, -0.35, 0, 0.25, 0.5, 1), (0.45, 0.85, 1.0, 0.55, 0.95, 1.0, 0.70)))[1] if level > -1.5 else front(share * wide, at["fold"])[1])
        # Nor has it a neck, which is where a line to the back ends under the ears.
        elif not name.startswith(("fine under", "nose from beside", "fine side", "neck", "over the lip")) and not (words[1] == "low" and (float(words[3]) > 100 or float(words[2]) > 2 and float(words[3]) > 80)):
            far[name] = along(head, start, way, outside)
    skin = np.array([place for turn in range(0, 181, 6) for up in range(-85, 40, 5) for way in [toon_face.heading(turn, up)] for place in [np.add((0, 0.42, meet), along(head, (0, 0.42, meet), way, False) * way)]])
    skin = skin[(skin[:, 1] < toon_face.JAW_BACK) & (skin[:, 2] < named["under the nose"][2])]
    edge = np.array([(skin @ toon_face.heading(turn, up)).max() for turn, up in toon_face.EDGE])
    ear = np.array([*EARS[sex], *(EARS[sex][5] * np.array([0.55, 0.65, 0.75, 0.9, 1.0, 1.0, 0.9, 0.75]))])
    return {"named": named, "far": far, "meets": np.interp(toon_face.MEETS, (0, 0.3, 0.7, 1), np.add(meet, (0.006, 0, -0.004, 0.01))), "edge": edge, "ear": ear, "fold": 0.07}


# ---- the body

# How tall (metres), how many heads, and how high over the floor the joints are (ankle, knee, hip, base of the neck, joint of the head). Life has seven and a half heads; with six a face is read across
# a room and the figure is still a grown one. The hips lie at the middle of the figure or over it: long legs are light. Then half the way between the joints of the shoulders, of the hips, of the knees and
# of the feet, how long the arms are for those of the anatomy, and how upper arm and forearm hang: degrees aside, degrees forward.
STANCE = {
    "female": dict(tall=1.65, heads=6.0, high=(44, 284, 515, 795, 850), shoulders=74, hips=54, knees=50, feet=46, arms=0.93, aside=(9, 10), forward=(-3, 10)),
    "male": dict(tall=1.77, heads=6.3, high=(42, 278, 505, 800, 857), shoulders=99, hips=52, knees=54, feet=56, arms=0.94, aside=(10, 9), forward=(-3, 12)),
}
# How wide and how deep the figure is by level, for the anatomy: slim where the joints are, so that the limbs read as drawn lines, and full between them.
WIDTHS = {
    "female": dict(
        trunk=((-0.25, 0.83, 0.90), (0.05, 0.89, 0.93), (0.20, 0.87, 0.90), (0.40, 0.81, 0.86), (0.55, 0.84, 0.88), (0.75, 0.85, 0.92), (0.85, 0.80, 0.90), (0.95, 0.80, 0.90), (1.05, 0.88, 0.96)),
        leg=((0.1, 0.88, 0.90), (0.5, 0.86, 0.87), (0.9, 0.82, 0.82), (1.05, 0.81, 0.82), (1.3, 0.87, 0.87), (1.7, 0.83, 0.84), (2.0, 0.88, 0.88)), arm=((0.1, 0.80, 0.82), (0.5, 0.81, 0.75), (1.0, 0.82, 0.76), (1.3, 0.83, 0.82), (2.0, 0.85, 0.82))),
    "male": dict(
        trunk=((-0.25, 0.86, 0.93), (0.05, 0.92, 0.94), (0.20, 0.94, 0.94), (0.40, 0.95, 0.93), (0.55, 0.96, 0.93), (0.75, 0.98, 0.95), (0.85, 0.96, 0.95), (0.95, 0.94, 0.97), (1.05, 0.80, 1.02)),
        leg=((0.1, 0.92, 0.92), (0.5, 0.88, 0.89), (0.9, 0.90, 0.87), (1.05, 0.91, 0.85), (1.3, 0.93, 0.91), (1.7, 0.92, 0.90), (2.0, 0.92, 0.85)), arm=((0.1, 0.95, 0.92), (0.5, 0.95, 0.92), (1.0, 0.92, 0.86), (1.3, 0.98, 0.95), (2.0, 0.95, 0.92))),
}


@functools.lru_cache(maxsize=1)
def anatomy():
    return json.loads(ANATOMY.read_text(encoding="utf-8"))


def by_level(rows, levels):
    rows = np.array(rows, float)
    return np.stack([np.interp(levels, rows[:, 0], rows[:, column]) for column in (1, 2)], axis=1)


def stretched(radii, wide, deep, round_=False):
    """A section told by how far its skin is in even steps from the front, made so many times as wide and as deep, told the same way again. `round_`: it goes all the way round, from the outside over the back."""
    fine = np.linspace(0, 2 * np.pi if round_ else np.pi, 361)
    turns = np.linspace(0, fine[-1], len(radii) + round_)
    far = np.interp(fine, turns, np.append(radii, radii[0]) if round_ else radii)
    aside, back = (far * np.cos(fine) * wide, far * np.sin(fine) * deep) if round_ else (far * np.sin(fine) * wide, -far * np.cos(fine) * deep)
    now = np.unwrap(np.arctan2(back, aside)) if round_ else np.arctan2(aside, -back)
    return np.interp(turns[:len(radii)], now, np.hypot(aside, back))


def body(sex):
    """The figure in the form of a table of builds (`toon_body.to_shape`)."""
    plain, stance, widths = anatomy()[sex], STANCE[sex], WIDTHS[sex]
    was = {name: np.array(place, float) for name, place in plain["joints"].items()}
    ankle, knee, hip, neck, head = stance["high"]
    floor = was["floor"][2]
    known = np.array([floor, was["Foot"][2], was["Leg"][2], 0, was["Neck"][2], was["Head"][2]])
    high = lambda up: float(np.interp(up, known, np.array([0, ankle, knee, hip, neck, head]) - hip))
    joints = {name: np.array([place[0], 0.9 * place[1], high(place[2])]) for name, place in was.items()}
    for name, aside in (("Arm", stance["shoulders"]), ("UpLeg", stance["hips"]), ("Leg", stance["knees"]), ("Foot", stance["feet"])):
        joints[name][0] = aside
    joints["Shoulder"][0] = was["Shoulder"][0] * stance["shoulders"] / was["Arm"][0]
    # A clip that is made for another figure stands with bent knees.
    joints["Leg"][1] *= 0.6
    joints["ToeBase"] = joints["Foot"] + 0.9 * (was["ToeBase"] - was["Foot"])
    for upper, lower, aside, forward in (("Arm", "ForeArm", *(stance[way][0] for way in ("aside", "forward"))), ("ForeArm", "Hand", *(stance[way][1] for way in ("aside", "forward")))):
        way = np.array([np.tan(np.radians(aside)), -np.tan(np.radians(forward)), -1.0])
        joints[lower] = joints[upper] + stance["arms"] * np.linalg.norm(was[lower] - was[upper]) * way / np.linalg.norm(way)
    joints["floor"] = np.array([0, 0, -float(hip)])
    rows = lambda name, columns: [(row[0], *(value * much for value, much in zip(row[1:], times[list(columns)]))) for row, times in zip(plain[name], by_level(widths[name], [row[0] for row in plain[name]]))]
    times = by_level(widths["trunk"], [row[0] for row in plain["outline"]])
    round_arm = by_level(widths["arm"], np.maximum([row[0] for row in plain["shoulder"]], 0.1))
    top = 1000 / stance["heads"]
    chin = 1000 - top - head
    whole = lambda row: tuple(round(float(value), 1) if place else round(float(value), 3) for place, value in enumerate(row))
    return {
        "stature": stance["tall"], "heads": stance["heads"], "eyes": round(top / (SOLIDS[sex]["skull"][0][2] + SOLIDS[sex]["skull"][1][2] - SOLIDS[sex]["chin"][0][2] + SOLIDS[sex]["chin"][1][2]), 1),
        "joints": {name: tuple(np.round(place, 1).tolist()) for name, place in joints.items()}, "head": (chin, chin + top, 5.0), "armpit": plain["armpit"],
        "trunk": [whole(row) for row in rows("trunk", (1, 0, 1))], "leg": [whole(row) for row in rows("leg", (0, 1, 0, 1))], "arm": [whole(row) for row in rows("arm", (0, 1, 0, 1))],
        "outline": [whole((row[0], row[1] * deep, *stretched(row[2:], wide, deep))) for row, (wide, deep) in zip(plain["outline"], times)],
        "shoulder": [whole((row[0], *stretched(row[1:], wide, deep, True))) for row, (wide, deep) in zip(plain["shoulder"], round_arm)],
        "hang": stance["aside"], "hang forward": stance["forward"],
    }
