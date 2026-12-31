"""Two people in one movement: the hands really meet, no one is inside the other, and both know where the other stands: `python tests/test_toon_pair.py [A.glb B.glb]`.

Without two names they are Katia and Pedro of the owner's PC where those are, and else the plain woman and man of `toon_start`, made here from this repository alone (under a minute, no Blender, once
for every state of the tools): there is always somebody to try it on."""
import functools
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools")]
import toon_clear as clear  # noqa: E402
import toon_pair as pair  # noqa: E402
import toon_shop as shop  # noqa: E402

WHO = sys.argv[1:3] if len(sys.argv) > 2 else None


def plain():
    """The woman and the man of `toon_start`. Several parts of this file run at once: each may make them, and the first that is done lays them where the others find them."""
    root = Path(__file__).resolve().parents[1]; state = hashlib.sha256(b"".join(p.read_bytes() for p in sorted([*(root / "tools").glob("*.py"), *(root / "core").rglob("*.py")]))).hexdigest()[:16]
    names = ("mulher.glb", "homem.glb"); there = Path(tempfile.gettempdir()) / f"toon-pair-{state}"
    if not all((there / n).exists() for n in names):
        new = Path(tempfile.mkdtemp(prefix="toon-pair-new-")); subprocess.run([sys.executable, str(root / "tools/toon_start.py"), str(new)], check=True, stdout=subprocess.DEVNULL); there.mkdir(exist_ok=True)
        for n in names:
            os.replace(new / n, there / n)
        shutil.rmtree(new, ignore_errors=True)
    return [there / n for n in names]


@functools.lru_cache(None)
def people():
    """The two."""
    here = Path(__file__).resolve().parents[2]; files = WHO or [here / "saida/katia.glb", here / "saida/pedro.glb"]
    if not all(Path(p).exists() for p in files):
        assert not WHO, f"not there: {files}"
        files = plain()
    print("  ", *files, flush=True)
    two = [clear.Worn.read(p) for p in files]
    for w in two:  # as `toon_pair.main` does: the arms rest beside the clothes of this very person
        w.body.worn = w; shop.at_rest(w.body)
    return two


def test_a_person_put_into_the_other_is_found():
    A, B = people(); clips, at = pair.PAIR["parleFistBump"](A, B)
    apart = pair.bodies(A, B, clips, at, [0]); near = pair.bodies(A, B, clips, (0, .10), [0])
    assert max((v[0] for v in apart.values()), default=0) == 0 and max(v[0] for v in near.values()) > 20


def meeting(A, B, clips, at, name):
    """`toon_pair.meeting`, and what has to touch in the two it has no limit for: the hands that shake, and the heads (hair and hat too: those are what stops them)."""
    if name not in ("parleShake", "parleTwoKisses"):
        return {k: (v, pair.NEAR[k]) for k, v in pair.meeting(A, B, clips, at, name).items()}
    kiss = name == "parleTwoKisses"; rows = [np.flatnonzero(np.isin(w.strong, ("Head",)) if kiss else np.char.startswith(w.strong.astype(str), "RightHand")) for w in (A, B)]
    times = (1.29, 2.19) if kiss else (np.mean(clips[0]["clasp"]),); apart, roots = [], []
    for i in (int(round(t * pair.FPS)) for t in times):
        p, q = pair.posed(A, clips[0], i, rows[0]), pair.over(pair.posed(B, clips[1], i, rows[1]), at); apart.append(1000 * float(cKDTree(q).query(p)[0].min()))
        if not kiss:  # hands that slide along each other still touch: in a hand that is held the roots of the thumbs lie side by side (18-32 mm; 5 cm farther apart 65-70)
            p, q = (np.flatnonzero(w.strong == "RightHandThumb1") for w in (A, B)); p, q = pair.posed(A, clips[0], i, p), pair.over(pair.posed(B, clips[1], i, q), at); roots.append(1000 * float(cKDTree(q).query(p)[0].min()))
    return {"heads": (round(max(apart), 1), 10)} if kiss else {"hands": (round(max(apart), 1), 6), "roots of the thumbs": (round(max(roots), 1), 45)}


def meets(name):
    """Nothing touching anything is not enough: fists that pass beside each other, palms that only meet at the fingertips and glasses a hand apart are clean too."""
    A, B = people(); clips, at = pair.PAIR[name](A, B); told = pair.sure(A, B, clips, at); met = meeting(A, B, clips, at, name); print("  ", name, met, "legs", told["A"]["legs"], told["B"]["legs"], flush=True)
    assert met and all(v <= most for v, most in met.values()), (name, met)
    assert told["bodies"][0] <= 1, (name, told["bodies"])
    for k in "AB":
        assert all(v[0] <= 1.7 for side in told[k]["hands"].values() for v in side.values()), (name, told[k])
        assert max(told[k]["wrist"].values()) <= 45 and told[k]["slide"] <= 10 and told[k]["legs"][0] <= 15, (name, told[k])
    if name == "parleFistBump":
        hand = [np.flatnonzero(np.char.startswith(w.strong.astype(str), "RightHand")) for w in (A, B)]
        i = int(round(1.16 * pair.FPS)); p, q = pair.posed(A, clips[0], i, hand[0]), pair.over(pair.posed(B, clips[1], i, hand[1]), at); assert np.linalg.norm((p.mean(0) - q.mean(0))[:2]) < .035
    # Farther away, but for two: who is hugged has the hands behind the back and would be pressed into them, so nearer; cheeks slide along each other, so to the side, away from one of the two kisses.
    aside, back = {"parleHug": (0, -.05), "parleTwoKisses": (.05, 0)}.get(name, (0, .05))
    far = meeting(A, B, clips, (at[0] + aside, at[1] + back), name); assert any(v > most for v, most in far.values()), (name, "5 cm off is not noticed", far)


def test_the_fists_meet(): meets("parleFistBump")
def test_the_palms_meet(): meets("parleHighFive")
def test_the_glasses_meet(): meets("parleToast")
def test_a_document_changes_hands(): meets("parleGiveDocument")
def test_a_phone_changes_hands(): meets("parleGivePhone")
def test_money_changes_hands(): meets("parleGiveMoney")
def test_the_hands_shake(): meets("parleShake")
def test_they_hug(): meets("parleHug")
def test_the_two_kisses(): meets("parleTwoKisses")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"): f(); print("ok", name, flush=True)
