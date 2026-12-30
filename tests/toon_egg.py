"""A made-up head for the tests of the hair: an egg with two ears whose measures are written down, near the head of Carlos. What the
hair does on it can be said in numbers without asking the module that grew it. Only numpy."""
import numpy as np

# An egg of these half axes (the last one for what is under its middle) and its middle, near the head of Carlos.
EGG, UNDER, MIDDLE = np.array([0.0745, 0.100, 0.112]), 0.125, np.array([0.0, -0.053, 1.503])
CROWN, EYES, APART, BROW = 1.615, np.array([0.0, -0.118, 1.5075]), 0.0703, 1.530
# An ear: its middle, half as deep and half as tall as it is, and how far it stands out of the side.
EAR, EAR_HALF, EAR_OUT = np.array([-0.040, 1.483]), np.array([0.012, 0.029]), 0.016


def person(times=1.0, rows=96, across=170):
    """The skin of the head, `times` as big about the base of the neck (one number, or one a direction): (points, triangles, the point
    between the eyes, how far apart they are, the height of the brows)."""
    turn = np.arange(across) * 2 * np.pi / across
    points = []
    for z in np.concatenate([[1.36, 1.375], np.linspace(1.385, CROWN - 0.0004, rows)]):
        share = np.sqrt(max(1 - ((z - MIDDLE[2]) / (EGG[2] if z > MIDDLE[2] else UNDER)) ** 2, 0.0)) if z > 1.40 else 0.6
        points.append(np.stack([EGG[0] * share * np.sin(turn), MIDDLE[1] - EGG[1] * share * np.cos(turn), np.full(across, z)], axis=1))
    points, count = np.concatenate(points), len(points)
    ear = np.linalg.norm((points[:, 1:] - EAR) / EAR_HALF, axis=1)
    points[:, 0] += np.sign(points[:, 0]) * EAR_OUT * (np.abs(points[:, 0]) > 0.04) * np.clip((1 - ear) / 0.25, 0, 1)
    row, column = np.meshgrid(np.arange(count - 1), np.arange(across), indexing="ij")
    a, b = row * across + column, row * across + (column + 1) % across
    faces = np.concatenate([np.stack([a, b, b + across], -1).reshape(-1, 3), np.stack([a, b + across, a + across], -1).reshape(-1, 3)])
    foot = np.array([0, 0, 1.36])
    grown = lambda place: foot + (np.asarray(place, float) - foot) * times
    return grown(points), faces, grown(EYES), APART * np.broadcast_to(times, 3)[0], grown((0, 0, BROW))[2]


def fan(faces):
    """The triangles of faces of three or four corners."""
    return np.array([(face[0], face[step], face[step + 1]) for face in faces for step in range(1, len(face) - 1)])


def inside_out(whole, middle):
    """The pieces of a hair (`toon_hair_base.Mass.made`, before what nobody sees is left out) whose faces look inwards, by number. The game
    draws hair from the front of its faces only, so of such a lock the player sees the dark under side; Blender draws both and hides it.
    What a closed piece holds is less than nothing by its faces when they look in; an open sheet, as the cover, has to look away from
    `middle`, that of the head."""
    triangles = fan(whole.faces)
    piece, corners = whole.piece[triangles[:, 0]], whole.points[triangles]
    across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    bad = []
    for number in np.unique(piece):
        mine = piece == number
        ways = np.concatenate([corners[mine][:, a] - corners[mine][:, b] for a, b in ((1, 0), (2, 1), (0, 2))])
        start = np.concatenate([corners[mine][:, k] for k in range(3)])
        # Closed: every side of a face is that of another one the other way round. A tenth of a millimetre joins the points of a seam.
        sides = {tuple(row) for row in np.round(np.concatenate([start, start + ways], axis=1), 4)}
        closed = np.mean([row[3:] + row[:3] in sides for row in sides]) > 0.98
        seat = corners[mine].reshape(-1, 3).mean(axis=0) if closed else middle
        if np.einsum("ij,ij->", corners[mine][:, 0] - seat, across[mine]) < 0:
            bad.append(int(number))
    return bad


def fingerprint(made):
    """A hair as six numbers: how many points, triangles and faces it has, and three sums any moved point, corner of the map or face
    changes."""
    rows = (made.points, made.uv, np.concatenate([np.array(face) for face in made.faces]).astype(float))
    return len(made.points), made.triangles, len(made.faces), *[float((some * np.random.default_rng(seed).normal(size=some.shape)).sum()) for seed, some in enumerate(rows, 1)]


def over_the_egg(points):
    """How far points are out of the egg, about (metres)."""
    away = points - MIDDLE
    half = np.where(away[:, 2:] > 0, EGG, (*EGG[:2], UNDER))
    return (1 - 1 / np.linalg.norm(away / half, axis=1)) * np.linalg.norm(away, axis=1)


def last_hit(start, ways, points, faces):
    """How far from `start` each way (m x 3) leaves the mesh for good; less than none where it never meets it."""
    a, e1, e2 = points[faces[:, 0]], points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
    s = start - a
    q = np.cross(s, e1)
    found = np.full(len(ways), -1.0)
    for number, way in enumerate(ways):
        p = np.cross(way, e2)
        det = (e1 * p).sum(axis=1)
        det = np.where(np.abs(det) < 1e-14, np.inf, det)
        u, v, far = (s * p).sum(axis=1) / det, (q @ way) / det, (e2 * q).sum(axis=1) / det
        good = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (far > 1e-6)
        if good.any():
            found[number] = far[good].max()
    return found
