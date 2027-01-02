"""The gestures of people of a game made on the body of each one, for a game that turns the heads itself: `python tools/toon_game_gestures.py OUT.json BODY.glb`.
A gesture made for one and handed to another puts the arms of a broad one 5 cm into the clothes, so every one is made where it is used and seen to there (`toon_day.checked`): what goes through clothes, skin or hands is told under `wrong` and left out of `clips`."""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402
import toon_day as day  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_speaks as speaks  # noqa: E402
import toon_talk as talk  # noqa: E402

CAST = {"parleTalk": talk.talk, "parleListen": lambda b: talk.listen(b, led=True), "parleWave": lambda b: talk.wave(b, near=True), "parleGreet": lambda b: talk.wave(b, brief=True), "parleThink": lambda b: talk.think(b, led=True), **speaks.SPEAKS}


def cast(path):
    worn = clear.Worn.read(str(path)); b = worn.body; b.worn = worn; shop.at_rest(b); clips, wrong, told = {}, {}, {}
    for name, make in CAST.items():
        c = make(b); told[name], bad = day.checked(worn, name, c)
        if bad:
            wrong[name] = bad
        else:
            clips[name] = {k: c[k] for k in ("times", "turns", "hips")}
    return dict(clips=clips, wrong=wrong, told=told)


if __name__ == "__main__":
    out = cast(sys.argv[2]); Path(sys.argv[1]).write_text(json.dumps(out, default=lambda x: x.tolist())); print(Path(sys.argv[2]).stem, "good:", *out["clips"], "| wrong:", json.dumps(out["wrong"], default=str))
