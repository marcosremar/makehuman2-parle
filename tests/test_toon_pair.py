"""Two people in one movement: the hands really meet, no one is inside the other, and both know where the other stands: `python tests/test_toon_pair.py [A.glb B.glb]`."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools")]
import toon_clear as clear  # noqa: E402
import toon_pair as pair  # noqa: E402

WHO = sys.argv[1:3] if len(sys.argv) > 2 else None


def people():
    here = Path(__file__).resolve().parents[2]
    return [clear.Worn.read(p) for p in (WHO or [here / "saida/katia.glb", here / "saida/pedro.glb"])]


def test_a_person_put_into_the_other_is_found(A, B):
    clips, at = pair.PAIR["parleFistBump"](A, B)
    apart = pair.bodies(A, B, clips, at, [0]); near = pair.bodies(A, B, clips, (0, .10), [0])
    assert max((v[0] for v in apart.values()), default=0) == 0 and max(v[0] for v in near.values()) > 20


def test_they_meet_and_do_not_go_in(A, B):
    """Nothing touching anything is not enough: fists that pass beside each other, palms that only meet at the fingertips and glasses a hand apart are clean too."""
    hand = [np.flatnonzero(np.char.startswith(w.strong.astype(str), "RightHand")) for w in (A, B)]
    for name in ("parleFistBump",):
        clips, at = pair.PAIR[name](A, B); told = pair.sure(A, B, clips, at); met = pair.meeting(A, B, clips, at, name); print("  ", name, met, "legs", told["A"]["legs"], told["B"]["legs"], flush=True)
        assert met and all(v <= pair.NEAR[k] for k, v in met.items()), (name, met)
        assert told["bodies"][0] <= 1, (name, told["bodies"])
        for k in "AB":
            assert all(v[0] <= 1.7 for side in told[k]["hands"].values() for v in side.values()), (name, told[k])
            assert max(told[k]["wrist"].values()) <= 45 and told[k]["slide"] <= 10 and told[k]["legs"][0] <= 15, (name, told[k])
        if name == "parleFistBump":
            i = int(round(1.16 * pair.FPS)); p, q = pair.posed(A, clips[0], i, hand[0]), pair.over(pair.posed(B, clips[1], i, hand[1]), at); assert np.linalg.norm((p.mean(0) - q.mean(0))[:2]) < .035
        far = pair.meeting(A, B, clips, (at[0], at[1] + .05), name); assert any(v > pair.NEAR[k] for k, v in far.items()), (name, "5 cm apart is not noticed", far)


if __name__ == "__main__":
    A, B = people()
    for name, f in list(globals().items()):
        if name.startswith("test_"): f(A, B); print("ok", name, flush=True)
