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

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

INSTEAD = {
    # They do not read as their name.
    "officePapers": "parleLookThrough", "shakeNo": "parleShakeNo", "happyGesture": "parleHappy", "textingStanding": "parleTextUpright", "sitDrinking": "parleSitDrink", "drinking": "parleDrinkLevel", "acknowledging": "parleGladYes",
    "talkConversation": "parleChat", "talkHandsForward": "parleLayOut", "talkArmSide": "parleOverThere",
    # They read, and ours is clearly better.
    "nodYesFirm": "parleNodFirm", "pointing": "parlePointThere", "thankful": "parleHandOnHeart", "sitLookAround": "parleSitLook", "sitChairIdle": "parleSitBack", "maleWalk": "parleWalkMan", "walkFemale": "parleWalkWoman",
    # Made for our two walks: they end and begin in the very picture the walk begins with. (`startWalk` and `stopWalk` are the woman's in the game.)
    "maleStartWalk": "parleSetOffMan", "maleStopWalk": "parleComeToRestMan", "startWalk": "parleSetOffWoman", "stopWalk": "parleComeToRestWoman",
    "thumbsUp": "parleThumbUp", "thinking": "parleThink", "shrugging": "parleShrug", "nodYes": "parleYes", "clapping": "parleClap", "standToSit": "parleSitDown", "sitToStand": "parleStandUp", "openingDoorInwards": "parleDoorPush", "angryGesture": "parleAngry",
}
WHY = {
    "officePapers": "both arms stand off like wings and there is no paper", "shakeNo": "the head goes to one side only", "happyGesture": "one hand held out low", "textingStanding": "the finger tips meet and nothing is between them",
    "sitDrinking": "the hand covers the nose and holds nothing", "drinking": "the fist is over the nose and holds nothing", "acknowledging": "one dip of the head that is hardly seen",
    "talkConversation": "both arms straight ahead, one hand hanging from its wrist", "talkHandsForward": "the arms of one who walks asleep, held there", "talkArmSide": "the hand stands still beside the face, as one that waves",
    "nodYes": "the head hardly goes down", "thumbsUp": "a lunge as of a fencer, and the thumb is lost in it", "thinking": "the hand stops before the chin, the elbow is held in nothing and the body hangs over to one side", "angryGesture": "the shoulders give a hint of a jerk and nothing else is seen", "openingDoorInwards": "the recording is not in the store of the game any more",
}
BETTER = {
    "nodYesFirm": "two deep nods, and the chest goes with them", "pointing": "the fist is closed and the arm straight from the start", "thankful": "the palm lies on the shirt",
    "sitLookAround": "the shoulders follow the eyes, and there is a chair", "sitChairIdle": "the hands lie on the thighs finger by finger, and there is a chair",
    "maleWalk": "the leg opens as the heel strikes and stays so while it carries: the recorded knees never do", "walkFemale": "the same, and the hips go over to the leg that carries",
    "maleStartWalk": "it ends in the first picture of our walk, and no recorded one does", "maleStopWalk": "it begins in the last picture of our walk", "startWalk": "as for a man", "stopWalk": "as for a man",
    "shrugging": "the shoulders go up and the palms show", "clapping": "it begins and ends with arms that hang, and the palms meet", "standToSit": "there is a chair, and nobody looks over the shoulder to the floor", "sitToStand": "there is a chair, and the hands leave the thighs when the legs carry",
}
# Where our movements are, and which of them still have to be led out of what is worn.
MODULES, LED = ("toon_moves", "toon_daily", "toon_street", "toon_walk", "toon_talk", "toon_moods", "toon_named"), ("toon_moves", "toon_daily")
# Who stands through these had legs like a post's: the weight goes over slowly.
SHIFTS = ("acknowledging", "nodYesFirm", "shakeNo", "drinking", "textingStanding", "thankful", "pointing", "officePapers")
# An arm that goes up or far out takes its shoulder along.
SHOULDERED = ("pointing", "happyGesture")
KEPT = ("times", "turns", "hips", "props", "partner", "moved", "speed", "went", "rests", "loop", "face", "marks")


def ours():
    """{movement of ours: (its module, what makes it)}."""
    out = {}
    for module in MODULES:
        for word, table in vars(importlib.import_module(module)).items():
            if word.isupper() and isinstance(table, dict) and table and all(callable(one) for one in table.values()):
                out.update({name: (module, one) for name, one in table.items() if name.startswith("parle")})
    return out


def drawn(worn, name):
    """Our movement for that name as it is made for this body, before what is the same for all: (the clip, what the eyes are on)."""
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
    eyes = clip.get("eyes")
    clip = {key: clip[key] for key in KEPT if key in clip}
    return (toon_clear.clear(worn, clip)[0] if module in LED else clip), eyes


def made(worn, name, drawing=None):
    """Our movement for that name of the game on this person; None where the recording stays. `drawing`: what `drawn` gave, if it is there already."""
    if name not in INSTEAD:
        return None
    import toon_answer
    import toon_collars
    import toon_faces
    import toon_weight
    clip, eyes = drawing or drawn(worn, name)
    if "rests" in clip:
        return toon_faces.given(worn.body, into_rest(worn, clip), name)
    # (Who walks has no arm that does nothing.)
    clip, went = (clip, None) if "speed" in clip else toon_answer.eased(worn, clip, shifts=name in SHIFTS)
    if eyes is not None and went is not None and len(went) == len(eyes[0]):   # (what they look at is in the hand, and goes with it)
        eyes = (eyes[0] + went, eyes[1])
    clip, told = toon_weight.carried(worn, clip, name)
    if name in SHOULDERED:   # (drawn with the arm alone: the shoulder takes its part of it, and the hand stays where it was)
        clip = toon_collars.repaired(worn, clip, name)[0]
    if eyes is not None and len(told.get("went", ())) == len(eyes[0]):
        eyes = (eyes[0] + told["went"], eyes[1])
    return toon_faces.given(worn.body, clip, name, on=eyes)


def into_rest(worn, clip):
    """The beginning or the end of a walk with arms that hang, while nobody walks, as those of everybody who stands, and in the walk as they swing there. ("rests": how much of it is standing, picture by picture.)"""
    import toon_answer
    import toon_rest
    clip = {**clip}
    rests = np.asarray(clip.pop("rests"), float)
    was, now = toon_answer.Whole(worn, clip), toon_answer.Whole(worn, toon_rest.beside(worn, clip)[0])
    if not was.whole or len(was.times) != len(rests):
        return clip
    for bone in clip["turns"]:
        if any(part in bone for part in ("Arm", "Hand")) and bone in worn.body.of:
            row = worn.body.of[bone]
            was.T[:, row] = toon_rest.part_of(was.T[:, row], now.T[:, row], rests)
            was.changed.add(bone)
    was.placed()
    return toon_answer.settles(worn, was.written(), rests)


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
