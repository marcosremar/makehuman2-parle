"""However the bones of a body lie about their own axes at rest (another roll of the hand, of a finger or of the thumb), what is solved looks the same: `python tests/test_toon_axes.py [BODY.glb]`."""
import copy
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402
import toon_hold as hold  # noqa: E402
import toon_meet as meet  # noqa: E402
import toon_moves as moves  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_till as till  # noqa: E402
from toon_dressed import run_all  # noqa: E402

if len(sys.argv) > 1:
    BODY = moves.Body.read(sys.argv.pop(1))
else:
    from test_toon_moves import BODY


def rolled(b):
    """The same body, its left hand and all fingers with other axes of their own."""
    c = copy.deepcopy(b); rng = np.random.default_rng(3); own = {n: Rotation.from_rotvec([0, np.pi, 0]) if n.startswith("LeftHand") else Rotation.from_rotvec(rng.normal(size=3)) for n in b.names if "Hand" in n and n != "RightHand"}
    for i, n in enumerate(b.names):
        if n in own:
            c.world[i] = b.world[i] @ own[n].as_matrix()
    for i, j in enumerate(b.parent):
        c.turn[i] = c.world[i] if j < 0 else c.world[j].T @ c.world[i]; c.local[i] = c.place[i] if j < 0 else c.world[j].T @ (c.place[i] - c.place[j])
    return c


OTHER = rolled(BODY)


def seen(b, clip):
    """Where every bone is, and how what hangs on it is turned."""
    t, own, hips = clear.laid_out(b, clip); P, W = clear.walk(b, own, hips); return P, W @ np.swapaxes(b.world, 1, 2)


def same(name, a, b):
    (P, W), (Q, V) = seen(BODY, a), seen(OTHER, b); far, turn = 1000 * float(np.linalg.norm(P - Q, axis=-1).max()), float(np.degrees(np.arccos(np.clip((np.einsum("tbij,tbij->tb", W, V) - 1) / 2, -1, 1)).max())); assert far < .3 and turn < .5, (name, far, turn)


def test_the_two_bodies_differ_only_in_their_axes():
    assert np.allclose(BODY.place, OTHER.place) and max(abs(a - b).max() for a, b in zip(BODY.turn, OTHER.turn)) > .5


def test_what_is_solved_looks_the_same():
    first = lambda ways, make, sides, a, z, few=3: make(*ways[0], shop.HOW[1], True); keep = shop.chosen
    try:
        shop.chosen = till.chosen = meet.chosen = first
        for f in (shop.shelf_take, shop.slide, till.pay, till.key_in, meet.shake):
            same(f.__name__, f(BODY), f(OTHER))
    finally:
        shop.chosen = till.chosen = meet.chosen = keep
    for n in ("parleCheckWatch", "parleCountMoney"):
        same(n, moves.MOVES[n](BODY), moves.MOVES[n](OTHER))


def test_a_thing_put_into_a_hand_looks_the_same():
    same("hold", *(hold.hold(b, moves.MOVES["parleSoSo"](b), "glass", "Left", .5, 1.5) for b in (BODY, OTHER)))


if __name__ == "__main__":
    run_all(globals(), "axes of the bones")
