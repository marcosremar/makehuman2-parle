"""
    License information: data/licenses/makehuman_license.txt

    Tests of how the skin hangs at the root of the neck (tools/toon_neck.py), on the whole man and woman. They need no character of the cast and no Blender: python tests/test_toon_neck.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import toon_neck  # noqa: E402
import toon_whole  # noqa: E402

SEXES = ("male", "female")


def greatest(weights, sides, bone):
    """The greatest change of a bone's share from one end of a side to the other."""
    return np.abs(np.diff(weights[sides, bone], axis=1)).max()


def test_no_step_at_the_root_of_the_neck():
    """From one point to the next the share of an upper arm changes little where a fifth and more is the neck's, and so does that of the head where it begins."""
    sides = toon_whole.edges_of(toon_whole.base_mesh().triangles)
    for sex in SEXES:
        one = toon_whole.whole_one(sex)
        at, now = one.bones.index, toon_neck.rooted(one.weights, one.bones)
        neck = sides[one.weights[sides][:, :, at("Neck")].min(axis=1) > 0.2]
        low = neck[one.weights[neck][:, :, at("Head")].max(axis=1) < 0.2]
        for bone, some, before, after in (("LeftArm", neck, 0.10, 0.06), ("RightArm", neck, 0.10, 0.06), ("Head", low, 0.15, 0.03)):
            had, has = greatest(one.weights, some, at(bone)), greatest(now, some, at(bone))
            assert had > before, f"{sex}, {bone}: no step to take away, {had:.3f}"
            assert has < after, f"{sex}, {bone}: a step of {has:.3f}"


def test_the_rest_hangs_as_it_did():
    """What the neck has no share in stays, the arms and the face above all; nothing is lost, and no point gets a fifth bone."""
    for sex in SEXES:
        one = toon_whole.whole_one(sex)
        now = toon_neck.rooted(one.weights, one.bones)
        free = one.weights[:, one.bones.index("Neck")] == 0
        assert free.sum() > 0.8 * len(free) and (now[free] == one.weights[free]).all(), sex
        assert np.allclose(now.sum(axis=1), 1) and (now >= 0).all() and ((now > 0).sum(axis=1) <= 4).all(), sex


def test_no_fifth_bone():
    """A point that hangs on chest, neck, head and an upper arm gets the shoulder for a part of the arm: the least of the five goes, and the others hold all of it."""
    bones = ["Spine2", "Neck", "Head", "LeftArm", "LeftShoulder", "RightArm", "RightShoulder"]
    now = toon_neck.rooted(np.array([(0.35, 0.25, 0.15, 0.25, 0, 0, 0)]), bones)[0]
    assert (now > 0).sum() == 4 and abs(now.sum() - 1) < 1e-9 and now[4] > 0.1, now


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            start = time.time()
            test()
            print(f"ok {name} ({time.time() - start:.1f} s)")
