"""All movements with one command: every kind is made and looked at in its own way, what it carries is written, and a name that nothing makes is told: `python tests/test_toon_all.py`."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_all as A  # noqa: E402
import toon_day  # noqa: E402
import toon_outing  # noqa: E402
import toon_shop  # noqa: E402
import toon_talk  # noqa: E402
import toon_walk  # noqa: E402
from toon_dressed import run_all  # noqa: E402


def refused(argv):
    try:
        A.main(argv)
    except SystemExit as told:
        return str(told)
    return None


def test_a_name_that_nothing_makes_is_told():
    with tempfile.TemporaryDirectory() as out:
        assert "parleWaev" in refused([out, "nobody.glb", "--only", "parleWave", "parleWaev"]) and "parleWave," not in refused([out, "nobody.glb", "--only", "parleWave", "parleWaev"])
        assert "parleHug" in refused([out, "nobody.glb", "--only", "parleHug"]), "one alone does not hug"
        (Path(out) / "nobody.json").write_text(json.dumps({"clips": {"idle": {}}})); assert A.unknown(["idle", "parleHug", "parleSweep"], ["nobody.glb", "other.glb"][:1] * 2, out) == [] and A.unknown(["idle"], ["nobody.glb"]) == ["idle"]


def test_every_kind_is_looked_at_in_its_way_and_keeps_what_it_carries():
    seen = []; body = SimpleNamespace(); clip = lambda **k: lambda b: {"times": [0], "turns": {}, "hips": [[0, 0, 0]], "grips": [], **k}
    here = [(A.clear.Worn, "read", staticmethod(lambda glb: SimpleNamespace(body=body))), (toon_shop, "at_rest", lambda b: None), (toon_day, "looked", lambda worn, c: (seen.append("day"), ({"feet": np.float64(0)}, []))[1]), (toon_walk, "looked", lambda b, c: (seen.append("walk"), {"over": 0, "pull": {}, "legs": np.float64(4), "arms": {"Left": 9.0}})[1]), (toon_day, "faced", lambda b, c: (seen.append("face"), c)[1])]
    old = [(o, n, o.__dict__[n]) for o, n, _ in here]; moves = [(toon_talk.TALK, "parleWave", clip()), (toon_outing.OUTING, "parleEat", clip(face={"jawOpen": [.5]}, turned=3.0, props={"a": {}})), (toon_walk.WALK, "parleWalk", clip(speed=np.array([0, 0, 1.2]), loop=True, all=0))]; was = [(d, n, d[n]) for d, n, _ in moves]
    try:
        [setattr(*x) for x in here]; [d.__setitem__(n, f) for d, n, f in moves]
        with tempfile.TemporaryDirectory() as out:
            bad = A.shop(out, "somebody-home.glb", only=[n for _, n, _ in moves]); got = {n: json.loads((Path(out) / "somebody" / "own" / f"{n}.json").read_text())["clip"] for _, n, _ in moves}
    finally:
        [setattr(*x) for x in old]; [d.__setitem__(n, f) for d, n, f in was]
    assert sorted(seen) == ["day", "day", "face", "face", "face", "walk"] and bad["parleWave"] == [] and len(bad["parleWalk"]) == 2, (seen, bad)
    assert got["parleEat"]["face"] == {"jawOpen": [.5]} and got["parleEat"]["props"] == {"a": {}} and "turned" not in got["parleEat"], "that is a measure there, no turn of the person"
    assert got["parleWalk"]["speed"] == [0, 0, 1.2] and got["parleWalk"]["loop"] is True


if __name__ == "__main__":
    run_all(globals(), "all movements with one command")
