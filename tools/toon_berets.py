"""
    License information: data/licenses/makehuman_license.txt

    Soft things for the head, for the pilot (`toon_pilot`), on the crown that `toon_worn` fits over a skull (`Crown`): a beret and a flat cap. `toon_worn.apply` puts them on.

    In the words of a person (`worn`, see `toon_people`), each with a `cloth`, a colour or a pattern as a garment has it:

      beret     `side` where it falls over, 1 the character's left (usual) or -1; `band` the colour of its edge; `wide` how full it is (1)
      flatcap   `band` as well

    One closed cloth in rings from inside its band out over the widest place to the middle of the top; the cloth is painted from above in metres (`toon_patterns`), with the shade of its folds. The hair is pressed under
    it by the step of the hair, as under any hat. Counted in distances between the eyes from the point between them, as in `toon_worn`. Only numpy above `apply`.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_patterns  # noqa: E402
from toon_hair_base import smooth_step  # noqa: E402
from toon_worn import CAP, UP, Crown, Pieces, face_of, in_cell, round_cell, tube, wrapped  # noqa: E402

NAMES = {"beret": "Acc_Boina", "flatcap": "Acc_Bone"}
TRIANGLES_MOST = 2600
COLUMNS, SIZE = 48, 1024
# On the edge of the hair in front, a little over the ears, and lower behind.
FIT = {**CAP, "edge": ((0, "brow", 0.44), (35, "brow", 0.40), (None, "ear", 0.36), (140, "ear", 0.20), (180, "ear", 0.12)), "room": 0.05, "thick": 0.03, "above": 0.16, "upright": (3.0, 2.6), "round": 2.6, "least": (0.7, 0.7, 0.4), "rises": 0.45}
FIT = {word: value for word, value in FIT.items() if word != "tall"}
CELLS = {"top": (0.0, 0.25, 0.75, 1.0), "band": (0.0, 0.0, 1.0, 0.07), "inside": (0.80, 0.80, 0.90, 0.90), "under": (0.0, 0.08, 1.0, 0.24), "peak": (0.77, 0.30, 1.0, 0.75)}


def folded(turn, share, seed):
    """Soft folds of a full cloth that run from its band outwards."""
    return (0.6 * np.sin(5 * turn + seed) + 0.4 * np.sin(8 * turn + 2 * seed + 1.0)) * np.sin(np.pi * np.clip(share, 0, 1))


def soft_hat(face, style):
    """The beret or the flat cap (`style["kind"]`), in metres, as `Pieces.made` gives it, with `reach`: how far the cell of the top goes from its middle, in metres."""
    beret, crown = style["kind"] == "beret", Crown(face, FIT)
    turn = 2 * np.pi * np.arange(COLUMNS) / COLUMNS
    ways, thick = np.stack([np.sin(turn), -np.cos(turn), 0 * turn], axis=1), FIT["thick"]
    foot, out0 = crown.smooth(turn, 0 * turn), np.stack([np.sin(turn), -np.cos(turn), 0 * turn], axis=1)
    side, full = style.get("side", 1), style.get("wide", 1.0)
    reach = crown.reach(turn)
    band = 0.15 if beret else 0.05
    rise = crown.rise_at(turn, foot[:, 2] + band)
    wall = lambda much, off: crown.smooth(turn, rise * much) + out0 * off
    # How far it stands out over the head at its widest, by where: a beret falls to one side and to the back, a flat cap comes forward.
    if beret:
        more = full * (0.30 + 0.20 * side * np.sin(turn) - 0.05 * np.cos(turn))
        high = crown.top + 0.10
        dip = lambda x, y: -0.20 * side * x - 0.03 * (y - crown.middle)
    else:
        more = 0.10 + 0.17 * np.clip(np.cos(turn), 0, 1) ** 1.5 + 0.04 * np.clip(-np.cos(turn), 0, 1)
        high = crown.top + 0.03
        dip = lambda x, y: 0.13 * (y - crown.middle) - 0.02
    level = foot[:, 2] + band
    # The path from the band out and over to the middle: (share of the way out, height as a share of the way up to the top).
    path = ((0.55, 0.05), (0.88, 0.14), (1.0, 0.27), (1.0, 0.40), (0.94, 0.56), (0.83, 0.70), (0.68, 0.82), (0.50, 0.915), (0.30, 0.975), (0.12, 1.0)) if beret else (
        (0.45, 0.10), (0.85, 0.24), (1.0, 0.38), (0.99, 0.52), (0.92, 0.66), (0.80, 0.78), (0.65, 0.875), (0.48, 0.94), (0.29, 0.985), (0.12, 1.0))
    at, rings, safe = level + 0 * turn, [], np.linspace(0, 1, 120)
    skin = crown.smooth(turn[:, None], np.broadcast_to(safe, (COLUMNS, 120)))
    for number, (share, up) in enumerate(path):
        wide = reach + more
        far = reach + more * share if number < 2 else wide * share
        x, y = np.sin(turn) * far, crown.middle - np.cos(turn) * far
        z = at + (high - at) * up + dip(x, y) * smooth_step(np.array(up), 0.0, 0.35)
        z = z + 0.028 * folded(turn, np.array(up + 0.1), 1.3 if beret else 0.4) * (1.0 if beret else 0.15)
        # Never into the crown that leaves the head its room: it is lifted over that where it lies on it.
        radius = np.hypot(skin[..., 0], skin[..., 1] - crown.middle)
        over = np.array([np.interp(one, line[::-1], tall[::-1], right=-9.0) for one, line, tall in zip(far, radius, skin[..., 2])])
        z = np.maximum(z, over + (0.035 if number > 2 else -9.0))
        rings.append(np.stack([x, y, z], axis=1))
    middle = np.array([0.0, crown.middle, rings[-1][:, 2].mean() + 0.004])
    inner = [crown.smooth(turn, np.full(COLUMNS, 0.5)) - out0 * thick * 1.5, wall(0.35, -thick)]
    edge = [wall(0.0, -0.4 * thick), wall(0.0, 0.6 * thick), wall(0.5, 1.0 * thick), wall(1.0, 0.8 * thick)]
    whole = inner + edge + rings
    flat = lambda ring: ring[:, :2] - (0.0, crown.middle)
    most = max(np.abs(flat(ring)).max() for ring in rings) * 1.04
    # Seen from above, and for the under side one strip round.
    above = lambda ring: np.array([in_cell(CELLS["top"], 0.5 + 0.5 * x / most, 0.5 + 0.5 * y / most) for x, y in np.concatenate([flat(ring), flat(ring)[:1]])])
    dark, light = in_cell(CELLS["inside"], 0.5, 0.5), in_cell(CELLS["top"], 0.5, 0.5)
    places, first = [], len(inner) + len(edge)
    for number, ring in enumerate(whole):
        place = {"inside": [dark] * (COLUMNS + 1)}
        if len(inner) - 1 <= number < first:
            place["band"] = round_cell(CELLS["band"], COLUMNS, (number - len(inner) + 1) / len(edge))
        if first - 1 <= number <= first + 2:
            place["under"] = round_cell(CELLS["under"], COLUMNS, (number - first + 1) / 3)
        if number >= first + 2:
            place["top"] = above(ring)
        places.append(place)
    strips = ["inside", "inside"] + ["band"] * 4 + ["under"] * 3 + ["top"] * (len(rings) - 3) + ["top"]
    pieces = Pieces()
    pieces.add(*wrapped(whole, places, strips, [(middle - (0, 0, 0.12), dark), (middle, light)]))
    if beret:
        pieces.add(*tube(np.stack([middle + (0, 0, -0.01), middle + (0.004, 0, 0.05), middle + (0.02, 0.0, 0.095)]), (1, 0, 0), 0.020, 0.020, CELLS["inside"], sides=6))
    else:
        pieces.add(*peak(crown, thick))
    made = pieces.made()
    made.points = face.middle + face.apart * made.points
    made.reach, made.crown = most * face.apart, crown
    made.round = float(2 * np.pi * reach.mean() * face.apart)
    made.found = f"{2000 * face.apart * (reach + more).max():.0f} mm wide"
    return made


def peak(crown, thick, across=15, rows=5):
    """The small stiff peak of a flat cap, under its front."""
    turn = np.radians(np.linspace(-60, 60, across))
    foot = crown.smooth(turn, 0 * turn) + np.array([0, 0, 0.035])
    long = 0.42 * np.cos(np.linspace(-1, 1, across) * np.pi / 2) ** 0.6
    ahead = np.stack([0.45 * np.sin(turn), -np.ones(across), 0 * turn], axis=1)
    grid = np.array([foot + ahead * (long * share)[:, None] - UP * (0.16 * long * max(share, 0.0) ** 1.3 + 0.12 * np.sin(turn) ** 2 * share)[:, None] for share in np.linspace(-0.08, 1, rows)])
    points = np.concatenate([(grid + UP * 0.020).reshape(-1, 3), (grid - UP * 0.020).reshape(-1, 3)])
    number = lambda s, r, c: s * rows * across + r * across + c
    faces, uv, cell = [], [], CELLS["peak"]
    spot = lambda r, c: in_cell(cell, c / (across - 1), 1 - r / (rows - 1))
    for r in range(rows - 1):
        for c in range(across - 1):
            corners = [(r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)]
            faces += [tuple(number(0, *one) for one in corners), tuple(number(1, *one) for one in corners[::-1])]
            uv += [[spot(*one) for one in corners], [spot(*one) for one in corners[::-1]]]
    rim = [(0, c) for c in range(across)] + [(r, across - 1) for r in range(1, rows)] + [(rows - 1, c) for c in range(across - 2, -1, -1)] + [(r, 0) for r in range(rows - 2, 0, -1)]
    for one, two in zip(rim, rim[1:] + rim[:1]):
        faces.append((number(0, *two), number(0, *one), number(1, *one), number(1, *two)))
        uv.append([spot(*two), spot(*one), spot(*one), spot(*two)])
    return points, faces, uv


def painted(made, style, size=SIZE):
    """The map (size x size x 3, rows from below)."""
    cloth = style["cloth"] if isinstance(style["cloth"], dict) else dict(pattern="plain", colours=dict(cloth=style["cloth"]), cut={})
    own = lambda colour: np.array(colour, np.float32) / 255
    plain = own(cloth["colours"]["cloth"])
    scale = (CELLS["top"][2] - CELLS["top"][0]) * size / (2 * made.reach)
    weave = toon_patterns.woven(cloth["pattern"], cloth["colours"], cloth.get("cut"), scale) if cloth["pattern"] in toon_patterns.PATTERNS else lambda u, v: np.broadcast_to(plain, u.shape + (3,))
    out = np.ones((size, size, 3), np.float32) * plain
    where = (np.arange(size) + 0.5) / size
    for name, (left, bottom, right, top) in CELLS.items():
        rows, columns = np.flatnonzero((where >= bottom - 0.004) & (where < top + 0.004)), np.flatnonzero((where >= left) & (where < right + 0.004))
        u, v = np.meshgrid((where[columns] - left) / (right - left), (where[rows] - bottom) / (top - bottom))
        if name == "inside":
            colour = np.broadcast_to(0.55 * plain, u.shape + (3,))
        elif name == "band":
            colour = np.broadcast_to(own(style["band"]) if style.get("band") else 0.78 * plain, u.shape + (3,)) * (0.92 + 0.10 * np.cos(2 * np.pi * u * 150))[..., None]
        elif name == "under":
            colour = weave(u * made.round, v * 0.05) * (0.62 + 0.30 * v)[..., None]
        elif name == "peak":
            colour = weave(u * 0.14, v * 0.05) * (0.80 + 0.12 * (1 - v))[..., None]
        else:
            x, y = 2 * u - 1, 2 * v - 1
            far, turn = np.hypot(x, y), np.arctan2(x, -y)
            fold = folded(turn, np.clip(1.1 - far, 0, 1), 1.3 if style["kind"] == "beret" else 0.4)
            felt = np.random.default_rng(2).normal(0, 1, u.shape)
            felt = (felt + np.roll(felt, 1, 0) + np.roll(felt, 1, 1) + np.roll(felt, (1, 1), (0, 1))) / 2
            light = (1.02 - 0.16 * smooth_step(far, 0.62, 1.0)) * (1 + 0.075 * fold) * (1 + (0.022 if style["kind"] == "beret" else 0.012) * felt)
            if style["kind"] == "flatcap":
                # Sewn of two halves and a front.
                light = light * (1 - 0.22 * np.exp(-(x / 0.010) ** 2) * (y > -0.45)) * (1 - 0.22 * np.exp(-((y + 0.45 + 0.12 * x * x) / 0.010) ** 2))
            colour = weave((x + 1) * made.reach, (y + 1) * made.reach) * light[..., None]
        out[np.ix_(rows, columns)] = colour
    return np.clip(out, 0, 1)


def apply(scene):
    """What a person wears of these, whole on the head."""
    from toon_hair_locks import take_off

    told = (getattr(scene, "who", None) or {}).get("worn") or {}
    for kind, name in NAMES.items():
        if kind in told:
            start, style = time.time(), {**told[kind], "kind": kind}
            made = soft_hat(face_of(scene, scene.marks()), style)
            take_off(scene, [obj for obj in scene.worn if obj.name.startswith(name)])
            obj = scene.add_mesh(name, made.points, made.faces, made.uv, scene.material(name.replace("Acc_", "Toon_"), roughness=0.95, two_sided=False, shine=0.0))
            scene.write_map(obj, painted(made, style), name=f"{kind}-colour")
            scene.say(f"{name}: {made.triangles} triangles, {made.found} ({time.time() - start:.1f} s)")
