"""A body for the made-up head of `toon_egg`, for the tests of hair that hangs: a neck, shoulders and a back whose measures are written down,
near those of the women of the cast. Only numpy."""
import numpy as np

from toon_egg import person

# From the neck down: height, half its breadth and half its depth, round a middle this far back. The chin of the head over it.
BODY, BEHIND, CHIN = ((1.36, 0.045, 0.060), (1.335, 0.055, 0.062), (1.30, 0.120, 0.072), (1.20, 0.160, 0.090), (1.05, 0.155, 0.095), (0.90, 0.150, 0.095)), -0.035, 1.390

# The joints of the neck and of the head (y, z), where the cast has them, and how far back somebody who laughs throws them (degrees: the neck
# against the chest, the head against the neck): the farthest in the clips of the game in which people sit, stand, talk or walk.
JOINTS, THROWN = ((-0.031, 1.353), (-0.046, 1.410)), (16, 45)


def whole_person(across=60):
    """The head with the body under it: (points, triangles, the point between the eyes, how far apart they are, the height of the brows)."""
    points, faces, eyes, apart, brow = person()
    turn = np.arange(across) * 2 * np.pi / across
    rows = np.concatenate([np.stack([wide * np.sin(turn), BEHIND - deep * np.cos(turn), np.full(across, z)], axis=1) for z, wide, deep in BODY])
    row, column = np.meshgrid(np.arange(len(BODY) - 1), np.arange(across), indexing="ij")
    a, b = len(points) + row * across + column, len(points) + row * across + (column + 1) % across
    body = np.concatenate([np.stack([a, b + across, b], -1).reshape(-1, 3), np.stack([a, a + across, b + across], -1).reshape(-1, 3)])
    return np.concatenate([points, rows]), np.concatenate([faces, body]), eyes, apart, brow


def off_the_body(points):
    """How far points under the head are out of the body, about (metres; below 0 in it)."""
    table = np.array(BODY)[::-1]
    wide, deep = np.interp(points[:, 2], table[:, 0], table[:, 1]), np.interp(points[:, 2], table[:, 0], table[:, 2])
    return (np.hypot(points[:, 0] / wide, (points[:, 1] - BEHIND) / deep) - 1) * np.minimum(wide, deep)


def thrown_back(points, neck):
    """Where points of the hair are when somebody throws the head back, that hang on the neck by the shares `neck` and on the head by the
    rest. (The chest stays as it is, and with it all of the body under the neck.)"""
    def back(some, joint, angle):
        y, z = (some[:, 1:] - joint).T
        cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        return np.stack([some[:, 0], joint[0] + cos * y + sin * z, joint[1] - sin * y + cos * z], axis=1)

    by_neck, by_head = back(points, JOINTS[0], THROWN[0]), back(back(points, JOINTS[1], THROWN[1]), JOINTS[0], THROWN[0])
    return by_head + np.asarray(neck)[:, None] * (by_neck - by_head)
