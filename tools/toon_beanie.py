"""
    License information: data/licenses/makehuman_license.txt

    A knitted cap for the winter, for the pilot (`toon_pilot`), on the crown that `toon_worn` fits over a skull (`Crown`). `toon_worn.apply` puts it on.

    In the words of a person (`worn`, see `toon_people`), `beanie` with:

      cloth   its colour
      cuff    the colour of the edge that is turned up (that of the rest)
      stripe  the colour of two stripes round it, or none
      pom     the colour of a ball of wool on top, or none

    One closed cloth in rings: up inside, round the turned edge, over the head to the place on top where its ribs are gathered. The ribs are on its map of colours and on the one of its relief. Counted in distances
    between the eyes from the point between them, as in `toon_worn`. Only numpy above `apply`.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_berets import FIT as SOFT  # noqa: E402
from toon_worn import UP, Crown, Pieces, face_of, in_cell, round_cell, wrapped  # noqa: E402

NAME = "Acc_Gorro"
TRIANGLES_MOST = 2600
COLUMNS, SIZE, RIBS = 48, 1024, 46
# Down to the brows in front, over the top of the ears, low in the nape.
FIT = {**SOFT, "edge": ((0, "brow", 0.40), (35, "brow", 0.34), (None, "ear", 0.24), (140, "ear", 0.02), (180, "ear", -0.10)), "room": 0.06, "above": 0.20, "upright": (2.5, 2.3), "round": 2.3}
CUFF, THICK = 0.50, 0.075
CELLS = {"cuff": (0.0, 0.0, 1.0, 0.24), "crown": (0.0, 0.26, 1.0, 0.94), "inside": (0.0, 0.96, 0.10, 1.0), "pom": (0.14, 0.955, 0.40, 1.0)}


def knitted(face, style):
    """The cap (`style`: see above), in metres, as `Pieces.made` gives it, with how high its cloth is from the turned edge to the top (`high`) and how long it is round the head (`round`), both in metres."""
    crown = Crown(face, FIT)
    turn = 2 * np.pi * np.arange(COLUMNS) / COLUMNS
    out = np.stack([np.sin(turn), -np.cos(turn), 0 * turn], axis=1)
    foot = crown.edge(turn)
    at = lambda up, off: crown.smooth(turn, crown.rise_at(turn, foot + up)) + out * off
    # The turned edge is a soft roll below and lies over the rest above.
    inside = [at(0.62, -0.030), at(0.10, -0.020)]
    cuff = [at(0.0, 0.004) - 0.025 * UP, at(0.0, 0.055) - 0.020 * UP, at(0.07, THICK + 0.018), at(0.24, THICK + 0.022), at(CUFF - 0.07, THICK + 0.016), at(CUFF, THICK - 0.012), at(CUFF - 0.012, 0.030)]
    begins = crown.rise_at(turn, foot + CUFF)
    over = []
    for share in (0.0, 0.10, 0.22, 0.35, 0.48, 0.60, 0.71, 0.81, 0.89, 0.955):
        ring = crown.smooth(turn, begins + (1 - begins) * share)
        # The cloth is longer than the head is high: over it, it stands a little empty and leans to the back.
        empty = np.sin(np.pi * min(share / 1.15, 1) * 0.5) ** 2
        ring = ring + out * (0.034 + 0.030 * np.sin(np.pi * share)) + empty * np.array([0, 0.055, 0.115])
        over.append(ring)
    top = over[-1].mean(axis=0) + 0.010 * UP
    rings = inside + cuff + over
    # On the map: how far up along the cloth each ring is.
    path = lambda some: np.concatenate([[0], np.cumsum([np.linalg.norm(b - a, axis=1).mean() for a, b in zip(some, some[1:])])])
    low, high = path(cuff), path([*over, np.tile(top, (COLUMNS, 1))])
    dark = in_cell(CELLS["inside"], 0.5, 0.5)
    places = []
    for number, ring in enumerate(rings):
        k, n = number - len(inside), number - len(inside) - len(cuff)
        place = {"inside": [dark] * (COLUMNS + 1)}
        if 0 <= k < len(cuff):
            place["cuff"] = round_cell(CELLS["cuff"], COLUMNS, low[k] / low[-1])
        if n >= 0:
            place["crown"] = round_cell(CELLS["crown"], COLUMNS, high[n] / high[-1])
        places.append(place)
    strips = ["inside"] * 3 + ["cuff"] * (len(cuff) - 1) + ["inside"] + ["crown"] * (len(over) - 1) + ["crown"]
    pieces = Pieces()
    pieces.add(*wrapped(rings, places, strips, [(at(0.62, 0.0).mean(axis=0), dark), (top, in_cell(CELLS["crown"], 0.5, 1.0))]))
    if style.get("pom"):
        pieces.add(*ball(top + 0.20 * UP, 0.26))
    made = pieces.made()
    made.points = face.middle + face.apart * made.points
    made.cuff, made.high = low[-1] * face.apart, high[-1] * face.apart
    made.round = float(2 * np.pi * crown.reach(turn).mean() * face.apart)
    made.found = f"{1000 * (made.points[:, 2].max() - made.points[:, 2].min()):.0f} mm high"
    return made


def ball(middle, radius, around=16, rows=9):
    """A ball of cut wool: its threads end at many heights."""
    rng = np.random.default_rng(4)
    rings = []
    for row in range(1, rows):
        up, turn = np.pi * row / rows - np.pi / 2, 2 * np.pi * (np.arange(around) + 0.5 * (row % 2)) / around
        far = radius * (1 + 0.075 * rng.uniform(-1, 1, around))[:, None]
        rings.append(middle + far * np.stack([np.cos(up) * np.sin(turn), -np.cos(up) * np.cos(turn), 0.92 * np.sin(up) + 0 * turn], axis=1))
    places = [{"pom": round_cell(CELLS["pom"], around, row / rows)} for row in range(1, rows)]
    return wrapped(rings, places, ["pom"] * rows, [(middle - 0.92 * radius * UP, in_cell(CELLS["pom"], 0.5, 0.0)), (middle + 0.92 * radius * UP, in_cell(CELLS["pom"], 0.5, 1.0))])


def painted(made, style, size=SIZE):
    """The map of its colours (size x size x 3, 0..1, rows from below) and that of its relief."""
    own = lambda colour: np.array(colour, np.float32) / 255
    plain = own(style["cloth"])
    where = (np.arange(size) + 0.5) / size
    colour, relief = np.ones((size, size, 3), np.float32) * plain, np.zeros((size, size), np.float32)
    rng = np.random.default_rng(7)
    for name, (left, bottom, right, top) in CELLS.items():
        rows, columns = np.flatnonzero((where >= bottom - 0.008) & (where < top + 0.008)), np.flatnonzero((where >= left - 0.008) & (where < right + 0.008))
        # (As `in_cell` lays it.)
        u, v = np.meshgrid(((where[columns] - left) / (right - left) - 0.02) / 0.96, ((where[rows] - bottom) / (top - bottom) - 0.04) / 0.92)
        box = np.ix_(rows, columns)
        if name == "inside":
            colour[box] = 0.45 * plain
            continue
        if name == "pom":
            fluff = rng.uniform(0.72, 1.08, u.shape)
            colour[box] = own(style.get("pom") or style["cloth"]) * (0.5 * fluff + 0.5 * np.roll(fluff, 1, 0))[..., None]
            continue
        ink = own(style["cuff"]) if name == "cuff" and style.get("cuff") else plain
        tall = made.cuff if name == "cuff" else made.high
        # Two purl and two plain: a round rib and a furrow, and on the rib the stitches, one over the other like the ears of wheat.
        phase = u * RIBS
        rib = 0.5 + 0.5 * np.cos(2 * np.pi * phase)
        # (Towards the top the ribs come together: finer, and deeper between.)
        gathered = np.clip((v - 0.75) / 0.25, 0, 1) if name == "crown" else 0 * v
        slant = np.abs(((phase + 0.5) % 1) - 0.5)
        stitch = 0.5 + 0.5 * np.cos(2 * np.pi * (v * tall / 0.0062 - 1.3 * slant))
        here = np.broadcast_to(ink, u.shape + (3,)).copy()
        if name == "crown" and style.get("stripe"):
            for start in (0.14, 0.27):
                band = np.clip(((0.040 - np.abs(v - start - 0.012 * slant)) * tall) / 0.0006, 0, 1)[..., None]
                here = (1 - band) * here + band * own(style["stripe"])
        shade = (0.70 + 0.32 * rib ** 0.7) * (0.93 + 0.09 * stitch * rib) * (1 - 0.18 * gathered)
        if name == "crown":
            # In the shade of the turned edge.
            shade = shade * (1 - 0.35 * np.exp(-v * tall / 0.006))
        colour[box] = here * shade[..., None]
        relief[box] = 0.0016 * rib ** 0.8 + 0.0004 * stitch * rib
    # How many metres one point of the map is, round and along.
    across, along = made.round / (0.96 * size), made.high / (0.92 * (CELLS["crown"][3] - CELLS["crown"][1]) * size)
    side = (np.roll(relief, -1, 1) - np.roll(relief, 1, 1)) / (2 * across)
    up = (np.roll(relief, -1, 0) - np.roll(relief, 1, 0)) / (2 * along)
    normal = np.stack([-side, -up, np.ones_like(side)], axis=-1)
    normal = 0.5 + 0.5 * normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.clip(colour, 0, 1), normal.astype(np.float32)


def apply(scene):
    """The knitted cap of whoever wears one, whole on the head."""
    from toon_hair_locks import take_off

    style = ((getattr(scene, "who", None) or {}).get("worn") or {}).get("beanie")
    if not style:
        return
    start = time.time()
    made = knitted(face_of(scene, scene.marks()), style)
    take_off(scene, [obj for obj in scene.worn if obj.name.startswith(NAME)])
    obj = scene.add_mesh(NAME, made.points, made.faces, made.uv, scene.material("Toon_Gorro", roughness=0.95, two_sided=False, shine=0.0))
    colour, relief = painted(made, style)
    scene.write_map(obj, colour, name="beanie-colour")
    scene.write_map(obj, relief, "Normal", name="beanie-relief")
    scene.say(f"{NAME}: {made.triangles} triangles, {made.found} ({time.time() - start:.1f} s)")
