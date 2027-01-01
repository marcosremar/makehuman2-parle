"""
Six things somebody in front of one shows without a word: that one is welcome, that they are proud, surprised, in doubt, amused, or waiting. The whole face takes part, and the head, the shoulders and the breath go with it.

    python tools/toon_feel.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

Each comes in some 0.6 s, as smiles do (`toon_alive`), brows and lids before the mouth; a surprise comes in half of that. It is strongest at once and then settles to some two thirds, as a face never stands at its height. Made with `toon_talk.act`, checked by `tools/toon_day.py`.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from toon_moves import SIDES  # noqa: E402
from toon_talk import act, asker, feel, living  # noqa: E402

BEGINS = .35


def shown(end, top, comes=.60, stays=.68, at=0.0, goes=.95):
    """A part of a face over time: up to `top`, down to what stays of it, and slowly away."""
    a = BEGINS + at; return [(0, 0), (a, 0), (a + .55 * comes, .62 * top), (a + comes, top), (a + comes + .35, .93 * top), (a + comes + 1.0, stays * top), (end - goes - .25, .92 * stays * top), (end - .30, .0), (end, 0)]


def arms(b, end, go=.04, fold=.08):
    return {s: living(b, s, end, [(.5, -k * .01, .02), (1.1, go, fold), (1.9, .6 * go, .7 * fold), (2.6, .3 * go, .5 * fold)]) for s, k in SIDES.items()}


def both(end, *keys):
    return {s: [(0, 0), *keys, (end, 0)] for s in SIDES}


def welcome(b):
    """Come in, it is good to see you: brows up for a moment, a smile that reaches the eyes, the head goes aside and a little forward."""
    end = 3.9; who = asker(b)
    c = act(b, end, arms(b, end, .05, .10), [(0, (0, 0, 0)), (.40, ("at", who, 0)), (.75, (.02, -.07, .03)), (1.25, (.03, .07, .13)), (1.75, (.03, .0, .10)), (2.10, (.02, .13, .11)), (2.55, (.01, .0, .06)), (3.3, (0, .01, .02)), (end, (0, 0, 0))], bend=[(0, 0), (.6, -.01), (1.3, .05), (2.5, .035), (3.5, 0), (end, 0)], weight=[(0, 0), (1.3, .45), (2.6, .2), (3.5, 0), (end, 0)], lifted=both(end, (.5, 0), (1.0, .05), (1.8, .01)), seed=301)
    return feel(c, eyeBlink=[(0, 0), (.20, 0), (.30, 1), (.36, .95), (.54, .1), (.7, 0), (end, 0)], mouthSmile=shown(end, 1.0, stays=.84, goes=.55), browInnerUp=[(0, 0), (.28, 0), (.50, .8), (.90, .65), (1.6, .15), (2.5, .05), (3.2, 0), (end, 0)], browOuterUp=[(0, 0), (.28, 0), (.50, 1), (.90, .8), (1.6, .2), (2.5, .05), (3.2, 0), (end, 0)], jawOpen=shown(end, .26, at=.1, stays=.55, goes=1.3))


def proud(b):
    """Proud of somebody, or of oneself: the chest opens, the chin comes up, the lips stay together in a smile, the lids a little down; a slow nod."""
    end = 4.1; who = asker(b)
    c = act(b, end, arms(b, end, -.05, .05), [(0, (0, 0, 0)), (.40, ("at", who, 0)), (1.15, (.02, -.13, -.03)), (1.9, (.02, -.10, -.05)), (2.3, (.02, .06, -.04)), (2.75, (.01, -.08, -.03)), (3.5, (0, 0, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.5, .01), (1.25, -.075), (2.6, -.06), (3.6, 0), (end, 0)], weight=[(0, 0), (1.3, -.4), (2.8, -.2), (3.6, 0), (end, 0)], lifted=both(end, (.5, 0), (1.1, .07), (1.7, -.02), (2.8, -.015), (3.5, 0)), seed=303)
    return feel(c, mouthSmile=shown(end, .90, comes=.75, stays=.88, goes=.6), mouthPress=shown(end, .12, at=.15, stays=.8), mouthRollLower=shown(end, .25, at=.2, stays=.6), browInnerUp=shown(end, .34, at=-.05, stays=.6), browOuterUp=shown(end, .28, at=-.05, stays=.5), eyeSquint=shown(end, .28, at=.1, stays=.8))


def surprised(b):
    """What a surprise: eyes and brows fly open, the breath goes in, head and shoulders go back and up; then it melts into a smile."""
    end = 3.9; who = asker(b)
    c = act(b, end, arms(b, end, -.09, .14), [(0, (0, 0, 0)), (.33, ("at", who, 0)), (.62, (.01, -.11, -.03)), (1.15, (.02, -.07, -.03)), (1.8, (.03, .05, .06)), (2.8, (.02, .02, .05)), (3.5, (0, 0, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.36, .01), (.68, -.085), (1.2, -.06), (1.9, .02), (3.3, 0), (end, 0)], lifted=both(end, (.36, 0), (.64, .15), (1.15, .10), (1.9, 0)), seed=305)
    up = lambda top, rest=.25: [(0, 0), (.33, 0), (.52, .9 * top), (.66, top), (1.15, .86 * top), (1.75, rest * top), (2.9, .8 * rest * top), (3.5, 0), (end, 0)]
    return feel(c, browInnerUp=up(.55, .2), browOuterUp=up(1.0), eyeWide=[(0, 0), (.44, 0), (.56, 1), (.78, 1), (1.1, .7), (1.5, .1), (1.9, 0), (end, 0)], eyeBlink=[(0, 0), (.27, 0), (.36, .95), (.43, .9), (.56, 0), (end, 0)], jawOpen=[(0, 0), (.40, 0), (.62, .66), (.84, .52), (1.10, .44), (1.6, .16), (2.1, .24), (2.8, .08), (3.3, 0), (end, 0)], viseme_O=[(0, 0), (.44, 0), (.80, .34), (1.10, .36), (1.5, 0), (end, 0)], mouthSmile=[(0, 0), (1.15, 0), (1.55, .50), (2.0, .98), (2.8, .75), (3.6, .2), (end, 0)])


def doubt(b):
    """Is that so? One brow up and the other down, one corner of the mouth drawn in, the head goes aside, the eyes leave for a moment and come back."""
    end = 4.0; who = asker(b)
    c = act(b, end, arms(b, end, .03, .10), [(0, (0, 0, 0)), (.40, ("at", who, 0)), (1.05, (-.10, .03, .15)), (1.55, (-.03, .0, .18)), (1.95, (-.14, .02, .16)), (2.35, (-.04, .05, .13)), (2.8, (-.07, .03, .08)), (3.4, (0, 0, .01)), (end, (0, 0, 0))], bend=[(0, 0), (1.1, -.03), (2.3, -.01), (3.4, 0), (end, 0)], twist=[(0, 0), (1.1, -.05), (2.5, -.02), (3.4, 0), (end, 0)], lifted={"Right": [(0, 0), (.6, 0), (1.3, .09), (2.1, .03), (3.2, 0), (end, 0)]}, weight=[(0, 0), (1.2, -.5), (2.8, -.2), (3.6, 0), (end, 0)], seed=307)
    return feel(c, aside=[(1.45, 2.05, (.42, .20))], eyeBlinkLeft=[(0, 0), (.58, 0), (.68, 1), (.74, .95), (.92, .1), (1.1, 0), (end, 0)], browOuterUpLeft=shown(end, 1.0, comes=.45, stays=.85, goes=.6), browInnerUp=shown(end, .28, stays=.6), browDownRight=[(0, 0), (.36, 0), (.95, .55), (1.45, .50), (1.95, .90), (2.5, .5), (3.3, 0), (end, 0)], eyeSquintRight=shown(end, .95, at=.06, stays=.9, goes=1.2), cheekSquintRight=shown(end, .70, at=.1, stays=.85, goes=1.2), eyeBlinkRight=[(0, 0), (.58, 0), (.68, 1), (.74, .95), (.92, .16), (2.2, .14), (2.9, 0), (end, 0)], mouthFrownRight=shown(end, .75, at=.2, stays=.8, goes=1.4), mouthFrownLeft=shown(end, .45, at=.24, stays=.8, goes=1.4), mouthPucker=[(0, 0), (.6, 0), (1.15, .32), (1.6, .18), (1.95, .42), (2.5, .1), (3.1, 0), (end, 0)], mouthRollLower=shown(end, .22, at=.3))


def amused(b):
    """That is funny: it comes over them, the mouth opens, the shoulders shake a few times, less and less, the eyes nearly shut, the head goes back and comes down again."""
    end = 4.2; who = asker(b); first = 1.0; shakes = [(first + .21 * j, (.085 if j % 2 == 0 else .01) * .88 ** j) for j in range(8)]
    c = act(b, end, arms(b, end, .05, .14), [(0, (0, 0, 0)), (.40, ("at", who, 0)), (.95, (.03, -.14, .05)), (1.5, (.05, .02, .09)), (2.1, (.04, .12, .08)), (2.8, (.02, .03, .05)), (3.6, (0, 0, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.6, -.01), (.95, -.04)] + [(x, .012 + .30 * y) for x, y in shakes] + [(3.5, 0), (end, 0)], lifted=both(end, (.6, 0), *shakes, (3.0, 0)), weight=[(0, 0), (1.2, .5), (2.8, .2), (3.7, 0), (end, 0)], seed=309)
    return feel(c, mouthSmile=shown(end, 1.0, comes=.55, stays=.72), cheekSquint=shown(end, .55, stays=.7), jawOpen=[(0, 0), (.50, 0), (.85, .30)] + [(x, .30 * .87 ** j + (.06 if j % 2 == 0 else 0)) for j, (x, _) in enumerate(shakes)] + [(2.9, .02), (3.4, 0), (end, 0)], browInnerUp=shown(end, .45, stays=.5), browOuterUp=shown(end, .35, stays=.4), eyeBlink=[(0, 0), (.75, 0), (1.15, .42), (1.9, .34), (2.5, .05), (2.9, 0), (end, 0)], eyeSquint=shown(end, .32, at=.1, stays=.7))


def waiting(b):
    """Your turn: brows up, a small smile, the head a little aside, a look from eye to eye, lips together; a hint of a nod, go on."""
    end = 4.6; who = asker(b)
    c = act(b, end, arms(b, end, .03, .07), [(0, (0, 0, 0)), (.40, ("at", who, 0)), (1.1, (.05, .03, .10)), (2.1, (.05, -.02, .11)), (2.45, (.04, .09, .10)), (2.85, (.03, -.02, .08)), (3.9, (0, 0, .01)), (end, (0, 0, 0))], bend=[(0, 0), (1.1, .035), (2.6, .05), (3.9, 0), (end, 0)], weight=[(0, 0), (1.3, .7), (2.9, .4), (4.0, 0), (end, 0)], seed=311)
    return feel(c, said="listen", browInnerUp=[(0, 0), (.35, 0), (.85, .50), (1.6, .30), (2.1, .32), (2.45, .62), (3.0, .35), (3.9, 0), (end, 0)], browOuterUp=[(0, 0), (.35, 0), (.85, .42), (1.6, .22), (2.1, .25), (2.45, .55), (3.0, .25), (3.9, 0), (end, 0)], mouthSmile=[(0, 0), (.5, 0), (1.15, .60), (2.1, .50), (2.7, .85), (3.3, .70), (4.2, .1), (end, 0)], mouthRollLower=[(0, 0), (1.3, 0), (1.75, .5), (2.2, .1), (3.6, 0), (end, 0)])


FEEL = {"parleWelcome": welcome, "parleProud": proud, "parleSurprised": surprised, "parleDoubt": doubt, "parleAmused": amused, "parleWaiting": waiting}

if __name__ == "__main__":
    import toon_day
    toon_day.main(sys.argv[1:], FEEL)
