"""
    License information: data/licenses/makehuman_license.txt

    Three plain sliders behind the interface of `core/toon/shape.py`, for the editor where that file is not there, and for the tests: a head, a height, hips.
    `sliders()` gives the real ones if they can be had.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(eq=False)
class Slider:
    name: str
    group: str
    label: dict
    low: float
    high: float
    field: object
    both_sides: bool = True


def rising(values, low, high):
    """0 under `low`, 1 over `high`, smooth between."""
    share = np.clip((values - low) / max(high - low, 1e-9), 0, 1)
    return share * share * (3 - 2 * share)


def head(points, marks):
    """The head a sixth larger, from the neck up: about the place it stands on."""
    step = 0.17 * (points - np.array([0.0, marks.joints["Head"][1], marks.chin[2]]))
    return step * rising(points[:, 2], marks.chin[2] - 0.25 * marks.head, marks.chin[2] + 0.1 * marks.head)[:, None]


def height(points, marks):
    """A tenth taller, all in the legs and the trunk; the head goes up whole."""
    hips, neck = marks.joints["Hips"][2], marks.joints["Neck"][2]
    up = np.minimum(points[:, 2], neck) - marks.floor
    out = np.zeros_like(points)
    out[:, 2] = 0.10 * up + 0.03 * np.minimum(up, hips - marks.floor)
    return out


def hips(points, marks):
    """Hips a fifth broader, going out above and below."""
    joints = marks.joints
    middle, over, under = joints["LeftUpLeg"][2], joints["Spine2"][2], joints["LeftLeg"][2]
    much = np.where(points[:, 2] > middle, 1 - rising(points[:, 2], middle, over), rising(points[:, 2], under, middle))
    reach = 1.6 * abs(joints["LeftUpLeg"][0])
    out = np.zeros_like(points)
    out[:, 0] = 0.20 * reach * np.tanh(points[:, 0] / reach) * much
    # The arms hang beside: they stand where they stood.
    out[:, 0] *= 1 - rising(np.abs(points[:, 0]), 2.0 * reach, 3.0 * reach)
    return out


SLIDERS = [Slider("head_size", "head", {"pt": "Tamanho da cabeça", "en": "Head size"}, -1, 1, head),
           Slider("height", "body", {"pt": "Altura", "en": "Height"}, -1, 1, height),
           Slider("hips_wide", "body", {"pt": "Largura do quadril", "en": "Hip width"}, -1, 1, hips)]


def sliders():
    """{name: slider}: those of `core/toon/shape.py`, or the three above."""
    try:
        from core.toon import shape
        found = shape.SLIDERS
    except (ImportError, AttributeError):
        found = SLIDERS
    return {slider.name: slider for slider in (found.values() if isinstance(found, dict) else found)}
