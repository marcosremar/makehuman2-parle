"""
Which movement of ours takes the place of one the game has recorded: some recordings cannot be repaired, for what they show is not what they are called.

    python tools/toon_instead.py OUT.json BODY.glb [NAME ...]          the movements that take the place of these, made on this body, under the names of the game

    from toon_instead import INSTEAD, made
    clip = made(worn, "officePapers")       # worn = toon_clear.Worn; a movement with its things ("props") and its face, or None where the recording stays

A recording that reads as its name stays, and is finished by `toon_motion`. `WHY` tells of each of the others what is wrong with it; `BETTER` are those that read, where ours does it more plainly.
"""
import importlib
import json
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

INSTEAD = {
    # They do not read as their name.
    "officePapers": "parleSortPapers", "shakeNo": "parleNo", "happyGesture": "parleHappy", "textingStanding": "parleTexting", "sitDrinking": "parleSitDrink", "drinking": "parleDrinkCup", "acknowledging": "parleYes",
    # They read, and ours is clearly better.
    "nodYesFirm": "parleYes", "pointing": "parlePointAhead", "thankful": "parleThanks", "sitLookAround": "parleSitLook", "sitChairIdle": "parleSit",
}
WHY = {
    "officePapers": "both arms stand off like wings and there is no paper", "shakeNo": "the head goes to one side only", "happyGesture": "one hand held out low", "textingStanding": "the finger tips meet and nothing is between them",
    "sitDrinking": "the hand covers the nose and holds nothing", "drinking": "the fist is over the nose and holds nothing", "acknowledging": "one dip of the head that is hardly seen",
}
BETTER = {
    "nodYesFirm": "a second nod, and the chest goes with it", "pointing": "the fist is closed and the arm straight from the start", "thankful": "the palm lies on the shirt",
    "sitLookAround": "the shoulders follow the eyes, and there is a chair", "sitChairIdle": "the hands lie on the thighs finger by finger, and there is a chair",
}
# Where our movements are, and which of them still have to be led out of what is worn.
MODULES, LED = ("toon_moves", "toon_daily", "toon_street", "toon_walk", "toon_talk", "toon_moods"), ("toon_moves", "toon_daily")
KEPT = ("times", "turns", "hips", "props", "partner", "moved", "speed", "loop", "face", "marks")


def ours():
    """{movement of ours: (its module, what makes it)}."""
    out = {}
    for module in MODULES:
        for word, table in vars(importlib.import_module(module)).items():
            if word.isupper() and isinstance(table, dict) and table and all(callable(one) for one in table.values()):
                out.update({name: (module, one) for name, one in table.items() if name.startswith("parle")})
    return out


def made(worn, name):
    """Our movement for that name of the game on this person; None where the recording stays."""
    if name not in INSTEAD:
        return None
    import toon_clear
    import toon_shop
    module, make = ours()[INSTEAD[name]]
    body = worn.body
    body.worn = worn
    if "rest" not in body.__dict__:
        toon_shop.at_rest(body)
    # (`toon_walk` and `toon_talk` keep two different things under this one word.)
    body.__dict__.pop("hung", None)
    clip = make(body)
    clip = {key: clip[key] for key in KEPT if key in clip}
    return toon_clear.clear(worn, clip)[0] if module in LED else clip


def main(argv):
    import toon_clear
    out, glb, *names = argv
    worn, clips = toon_clear.Worn.read(glb), {}
    for name in names or INSTEAD:
        began = time.time()
        clip = made(worn, name)
        if clip is None:
            print(f"  {name:22s}the recording stays")
            continue
        clips[name] = clip
        print(f"  {name:22s}{INSTEAD[name]:18s}{time.time() - began:5.0f} s", flush=True)
        Path(out).write_text(json.dumps({"clips": clips}, separators=(",", ":"), default=lambda one: one.tolist()), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
