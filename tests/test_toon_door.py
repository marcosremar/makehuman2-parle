"""Nobody goes through a door they open: on the plain woman and man of `toon_start`, nothing of them, from head to foot, is in the leaf or its frame on any picture, and the handle is held while it is held:
`python tests/test_toon_door.py`."""
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "tools"), str(ROOT)]
import test_toon_clear as T  # noqa: E402
import toon_clear as C  # noqa: E402
import toon_daily as Y  # noqa: E402
import toon_things as things  # noqa: E402
from test_toon_moves import held_well  # noqa: E402
from toon_dressed import run_all  # noqa: E402

DOORS = ("parleDoorPull", "parleDoorPush")


def leaf(at, low=0.0):
    """A door of twelve triangles that stands still, `at` metres ahead."""
    return {"door": {"pieces": [things.box((.80, 2.05, .04), (0, low + 1.025, 0), "#7a4f2e")], "track": things.rows([[0, 0, at]], np.eye(3))}}


def test_a_hand_through_a_leaf_is_seen_whole():
    clip = T.gesture(.10); hand = max(float(clip["places"]["RightHand"][k, 2]) for k in range(27, 46)); clip["props"] = leaf(hand)
    assert C.measure(T.WORN, clip)["Right"]["door"][0] > 15  # half as thick as the leaf is as deep as anything gets
    clip["props"] = leaf(hand + .40); assert "door" not in C.measure(T.WORN, clip)["Right"]


def test_a_leg_in_a_leaf_is_seen():
    clip = T.gesture(.10); worn = T.WORN; foot = next(p for p, n in zip(worn.points, worn.strong) if "Leg" in n or "Foot" in n or "Toe" in n); clip["props"] = leaf(float(foot[2]), -.05)  # the made-up one has only the points of the soles, on the ground
    assert C.body_in(worn, clip)["door"][0] > 2; clip["props"] = leaf(1.0); assert C.body_in(worn, clip) == {}


def looked(sex, name, folder):
    """Runs in a process of its own: makes one movement on one body and fails if anything of them is in the door."""
    worn = C.Worn.read(str(next(Path(folder, sex).glob("*.glb")))); clip = Y.DAILY[name](worn.body); arms, rest = C.measure(worn, clip), C.body_in(worn, clip); print(sex, name, arms, rest, Y.told_grips(worn.body, clip), flush=True)
    assert not rest and not [w for side in arms.values() for w in side if w in ("door", "wall")], (sex, name, arms, rest)
    held_well(worn.body, name, clip)


def test_nobody_goes_through_the_door_they_open():
    with tempfile.TemporaryDirectory(prefix="toon-door-") as folder, ThreadPoolExecutor(2) as run:
        call = lambda words: subprocess.run([sys.executable, *map(str, words)], capture_output=True, text=True, timeout=300)
        made = list(run.map(call, [[ROOT / "tools/toon_start.py", Path(folder, sex), "--only", sex] for sex in ("female", "male")])); assert not any(r.returncode for r in made), [r.stderr[-900:] for r in made]
        told = list(run.map(call, [[__file__, "--one", sex, name, folder] for sex in ("female", "male") for name in DOORS])); [print("  ", r.stdout.strip()) for r in told]; assert not any(r.returncode for r in told), [r.stderr[-900:] for r in told if r.returncode]


if __name__ == "__main__":
    if "--one" in sys.argv:
        looked(*sys.argv[2:])
    else:
        run_all(globals(), "toon_door")
