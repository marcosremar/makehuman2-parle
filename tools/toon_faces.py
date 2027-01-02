"""
What the face does in a movement, for those that do not say it: a face that is at ease instead of one that looks stern, a smile where somebody greets, thanks or is glad, brows that go along with what is said, and eyes on the thing in the hand.

    python tools/toon_faces.py OUT.json BODY.glb CLIPS.json [NAME ...]          the same movements with their faces

A face is {shape key: its weight picture by picture} under "face" in the movement, as `toon_outing.felt` writes it. Nothing else of the movement changes.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402

SIDES = ("Left", "Right")
# At ease: what nobody notices, but without it the brows of many people look angry. It is there all the time, at both ends too, so that one movement goes over into the next.
EASE = {"browInnerUp": .55, "browOuterUp": .30, "mouthSmile": .32}
FROWNS = .30   # brows that are drawn down so far, or corners of the mouth, are meant to be
# The moods: the weights at their height. A mood comes and goes with what the arms do, or is there all the time (`STAYS`).
MOODS = {
    "glad": {"mouthSmile": .78, "cheekSquint": .65, "browInnerUp": .60, "browOuterUp": .50},
    "warm": {"mouthSmile": .62, "cheekSquint": .25, "browInnerUp": .50, "browOuterUp": .35},
    "asks": {"mouthSmile": .32, "cheekSquint": .10, "browInnerUp": .80, "browOuterUp": .60},
    "no": {"browInnerUp": .70, "browOuterUp": .30},
    # (Those with corners that go down take the smile of who is at ease away, those with brows that do its raised brows.)
    "joy": {"mouthSmile": .90, "cheekSquint": .75, "browInnerUp": .65, "browOuterUp": .60, "jawOpen": .24},
    "laughs": {"mouthSmile": .95, "cheekSquint": .85, "eyeSquint": .45, "browInnerUp": .60, "browOuterUp": .45, "jawOpen": .38},
    "sad": {"mouthFrown": .55, "browInnerUp": .90, "eyeSquint": .25},
    "scared": {"mouthFrown": .35, "mouthStretch": .40, "jawOpen": .16, "eyeWide": .65, "browInnerUp": .95, "browOuterUp": .50},
    "angry": {"browDown": .70, "mouthFrown": .40, "eyeSquint": .30},
    "amazed": {"eyeWide": .65, "browInnerUp": .90, "browOuterUp": .85, "jawOpen": .30},
    "cold": {"mouthFrown": .35, "browOuterUp": .35, "eyeSquint": .20},
    "tired": {"mouthFrown": .30, "jawOpen": .60, "eyeSquint": .60, "browInnerUp": .70},
    "strains": {"browDown": .40, "mouthStretch": .35, "eyeSquint": .40},
}
# The mood of a movement by its name in the game; any other is at ease.
OF = {"waving": "glad", "happyGesture": "glad", "thankful": "glad", "talking": "warm", "talkConversation": "warm", "talkArmSide": "warm", "talkHandsForward": "warm", "talkQuestionOneHand": "asks", "walkFemale": "warm", "startWalk": "warm", "stopWalk": "warm", "shakeNo": "no", "acknowledging": "warm",
      "wavingEmotional": "glad", "talkAmused": "glad", "idleHappy": "glad", "walkHappy": "glad", "sittingTalking": "warm", "talkPhone": "warm", "talkQuestionTwoHands": "asks", "danceSambaPagode": "glad", "danceSalsaFemale": "glad", "danceHouse": "glad", "capoeiraGinga": "warm",
      "cheering": "joy", "victory": "joy", "excited": "joy", "laughing": "laughs", "sitLaughing": "laughs", "crying": "sad", "disappointed": "sad", "terrified": "scared", "surprised": "amazed", "angryGesture": "angry", "talkArguing": "angry",
      "whateverGesture": "cold", "dismissingHand": "cold", "yawn": "tired", "liftingHeavy": "strains"}
STAYS = ("waving", "walkFemale", "startWalk", "stopWalk", "idleHappy", "walkHappy", "danceSambaPagode", "danceSalsaFemale", "danceHouse", "cheering", "laughing", "sitLaughing", "crying", "terrified", "angryGesture")
TWICE = ("mouthSmile", "cheekSquint", "browOuterUp", "eyeBlink", "eyeLookDown", "eyeLookUp", "mouthFrown", "mouthStretch", "browDown", "eyeWide", "eyeSquint")   # told once for both sides
# Who talks moves the mouth: so many syllables a second, no two alike, in words with a breath between them. (The game's own mouth, where it has the sound, goes before this.)
TALKS, SYLLABLES, WORDS = ("talking", "talkConversation", "talkArmSide", "talkHandsForward", "talkQuestionOneHand", "talkQuestionTwoHands", "talkAmused", "talkArguing", "talkPhone", "sittingTalking"), 4.6, (1.7, .22)
# So much of it stays open between two syllables.
PARTED = .35
# A head that goes down shows the brows from above, and they look angry: from so far down to so far (degrees) they go up and the lids come down with it.
BOWS = (6.0, 26.0)
# Long hair falls down the back of a head that bows, by its key (`toon_hair_rio.falls`): not at all from so far down, wholly at so far (degrees).
HAIR, FALLS = "hairFalls", (4.0, 45.0)
# What the keys of the gaze do at their full weight (radians), and how far the lids come down with eyes that look down.
ASIDE, DOWN, LIDS = np.radians(30), np.radians(22), .30
# A blink goes to where the body is on its way, no farther than this (s), and never to where it does its utmost (the share of it): there the eyes are seen.
AWAY, UTMOST = 1.3, .55
# Eyes are ahead of a head that turns, by so much (s).
LEADS = .18
SHUTS, EVERY, LONG = .13, 3.1, 4.0   # a blink (s), and about how often; in a movement shorter than that nobody blinks: the eyes say something too


def put(face, many, **keys):
    """`face` with these weights where they are more than what is there."""
    for name, much in keys.items():
        for key in ([name + side for side in SIDES] if name in TWICE else [name]):
            there = np.asarray(face.get(key, np.zeros(many)), float)
            face[key] = np.clip(np.maximum(there, much), 0, 1)
    return face


def utmost(body, P, W, times):
    """How near (0 to 1) the body is to the strongest it does: arms that are up, a head that is turned or bowed. Nought all the time where nothing much happens, or the same does."""
    head = W[:, body.of["Head"]] @ body.world[body.of["Head"]].T
    off = np.arccos(np.clip(np.einsum("tij,ij->t", head, np.median(head[[0, -1]], 0)) / 2 - .5, -1, 1))
    off = off * (np.ptp(off) > np.radians(12)) / max(float(off.max()), 1e-6)
    arms = acted(body, P, times)
    arms = (arms - arms.min()) * (np.ptp(arms) > .3) / max(float(np.ptp(arms)), 1e-6)
    return np.maximum(arms, off)


def blinks(times, strong=None):
    """The lids of anybody, now and then; `strong`: how near they are to the strongest they do (`utmost`), for none falls there."""
    out, at = np.zeros(len(times)), 1.3
    while at < times[-1] - .3:
        when = at
        if strong is not None and np.interp(at, times, strong) > UTMOST:
            free = times[(strong <= UTMOST) & (times > .25) & (times < times[-1] - .3)]
            when = free[np.abs(free - at).argmin()] if len(free) else np.inf
        if abs(when - at) < AWAY:
            out = np.maximum(out, np.clip(1.25 - np.abs(times - when) / SHUTS, 0, 1))
        at += EVERY * (1 + .25 * np.sin(5.1 * at))
    return out


def spoken(times):
    """{key: its weight} of a mouth that says something, shut at both ends."""
    beat = times * SYLLABLES + .35 * np.sin(2.1 * times) + .25 * np.sin(5.3 * times + 1)
    within = times % sum(WORDS)
    word = np.clip(np.minimum(within, WORDS[0] - within) / .12, 0, 1)
    on = word * np.clip(np.minimum(times - .15, times[-1] - .45 - times) / .2, 0, 1)
    number = np.floor(beat)
    loud, wide = .65 + .35 * np.sin(2.4 * number + .6), np.sin(1.7 * number)
    opens = on * (PARTED + (1 - PARTED) * np.sin(np.pi * (beat - number)) ** 1.2)   # (within a word the lips do not meet at every syllable)
    return {"jawOpen": opens * (.16 + .26 * loud), "mouthFunnel": opens * np.clip(wide, 0, 1) * .45, "mouthStretchLeft": opens * np.clip(-wide, 0, 1) * .30, "mouthStretchRight": opens * np.clip(-wide, 0, 1) * .30}


def bowed(body, W, between=BOWS):
    """How far (0 to 1) the face looks down."""
    row = body.of["Head"]
    down = np.degrees(np.arcsin(np.clip(-(W[:, row] @ body.world[row].T)[:, 1, 2], -1, 1)))
    return np.clip((down - between[0]) / (between[1] - between[0]), 0, 1)


def acted(body, P, times):
    """How much (0 to 1) the arms are at it: from where they hang to where they are held up."""
    much = np.zeros(len(P))
    for side in SIDES:
        rise = (P[:, body.of[side + "Hand"]] - P[:, body.of[side + "Arm"]])[:, 1] / body.reach
        much = np.maximum(much, np.clip((rise + .88) / .35, 0, 1))
    wide = max(1, int(round(.35 / (times[-1] / max(len(times) - 1, 1)))))
    return np.convolve(np.pad(much, wide, mode="edge"), np.ones(2 * wide + 1) / (2 * wide + 1), "valid")


def eyes_on(body, P, W, face, place, much=1.0):
    """The eyes go to a place (frames, 3) as far as the head has not gone there, so much of the way (0 to 1, picture by picture)."""
    row = body.of["Head"]
    head = W[:, row] @ body.world[row].T
    way = np.einsum("tji,tj->ti", head, place - P[:, row]) - [0, .07, .06]
    aside, down = np.arctan2(way[:, 0], np.maximum(way[:, 2], .03)) / ASIDE * much, -np.arctan2(way[:, 1], np.hypot(way[:, 0], way[:, 2])) / DOWN * much
    left, right, down, up = (np.clip(v, 0, .9) for v in (aside, -aside, down, -down))
    return put(face, len(P), eyeLookOutLeft=left, eyeLookInRight=left, eyeLookInLeft=right, eyeLookOutRight=right, eyeLookDown=down, eyeLookUp=up, eyeBlink=LIDS * down)


def ahead(body, W, face, times, level):
    """Eyes that go where the head turns before it does, and wait there for it."""
    face_ = W[:, body.of["Head"]] @ body.world[body.of["Head"]].T
    yaw = np.interp(times, level, np.unwrap(np.arctan2(face_[:, 0, 2], face_[:, 2, 2])))
    goes = (np.interp(times + LEADS, times, yaw) - yaw) / ASIDE
    left, right = np.clip(goes, 0, .8), np.clip(-goes, 0, .8)
    return put(face, len(times), eyeLookOutLeft=left, eyeLookInRight=left, eyeLookInLeft=right, eyeLookOutRight=right)


def given(body, clip, name="", mood=None, on=None):
    """The movement with a face: what it told itself stays and is never less than at ease. `mood`: one of `MOODS`, else the one `OF` the name; `on`: (places (frames, 3), how much (frames)) the eyes are on."""
    times = np.asarray(clip["times"], float)
    many = len(times)
    face = {key: np.asarray(line, float) for key, line in clip.get("face", {}).items()}
    face = {key: line for key, line in face.items() if len(line) == many}
    fresh, mood = not face, mood or OF.get(name)
    shut = np.maximum(face.get("eyeBlinkLeft", 0), 0)
    _, own, hips = clear.laid_out(body, clip)
    P, W = clear.walk(body, own, hips)
    level = np.linspace(0, times[-1], len(P))
    if fresh and mood:
        # (the keys of a movement may be closer together than `laid_out` gives them)
        much = np.ones(many) if name in STAYS else .35 + .65 * np.interp(times, level, acted(body, P, level))
        put(face, many, **{key: top * much for key, top in MOODS[mood].items()})
    told = lambda key: np.max([face.get(key + side, np.zeros(many)) for side in SIDES], 0)   # (a frown that is meant stays one: nothing is at ease over it)
    brows, mouth = 1 - np.clip(told("browDown") / FROWNS, 0, 1), 1 - np.clip(told("mouthFrown") / FROWNS, 0, 1)
    put(face, many, **{key: top * (mouth if key == "mouthSmile" else brows) for key, top in EASE.items()}, cheekSquint=0)
    if mood and not fresh:   # (it has one of its own: as strong as the mood is)
        for key, top in MOODS[mood].items():
            for name_ in ([key + side for side in SIDES] if key in TWICE else [key]):
                face[name_] = np.clip(face[name_] * max(1, top / max(face[name_].max(), 1e-6)), 0, 1)
    if on is not None and len(P) == many:
        eyes_on(body, P, W, face, *on)
    low = np.interp(times, level, bowed(body, W))
    fallen = np.interp(times, level, bowed(body, W, FALLS))
    if fallen.max() > 0:
        face[HAIR] = fallen   # (by the head alone, whatever the movement told)
    else:
        face.pop(HAIR, None)
    put(face, many, browInnerUp=(EASE["browInnerUp"] + .40 * low) * brows, browOuterUp=(EASE["browOuterUp"] + .15 * low) * brows)
    if on is None:   # (who nods does not look up from under the brows)
        put(face, many, eyeLookDown=.45 * low, eyeBlink=.35 * low)
        if not any(key.startswith("eyeLook") and key[7:9] in ("In", "Ou") and max(line) > 0 for key, line in face.items()):
            ahead(body, W, face, times, level)
    if name in TALKS:
        put(face, many, **spoken(times))
    if mood == "no":   # nobody smiles to that
        shakes = np.clip(np.minimum(times, times[-1] - times) / .5, 0, 1)
        for side in SIDES:
            face["mouthSmile" + side] = face["mouthSmile" + side] * (1 - shakes)
        put(face, many, mouthPress=.35 * shakes, mouthFrownLeft=.35 * shakes, mouthFrownRight=.35 * shakes)
    put(face, many, eyeBlink=blinks(times, np.interp(times, level, utmost(body, P, W, level))) * (np.max(shut) < .2 and times[-1] > LONG))
    return {**clip, "face": {key: np.round(line, 3).tolist() for key, line in face.items()}}


def main(argv):
    from toon_moves import Body
    out, glb, clips, *names = argv
    body, source = Body.read(glb), json.loads(Path(clips).read_text(encoding="utf-8"))["clips"]
    done = {name: given(body, source[name], name) if not names or name in names else clip for name, clip in source.items()}
    Path(out).write_text(json.dumps({"clips": done}, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
