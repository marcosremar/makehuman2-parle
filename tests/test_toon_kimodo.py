"""The gestures the Parle game had made from words, on a body of ours: whole, standing, and as they were drawn: `python tests/test_toon_kimodo.py`. Licence: CC0."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as M  # noqa: E402
import toon_kimodo as K  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_moves import SIDES, unit  # noqa: E402
from toon_natural import walked  # noqa: E402

BODY = M.somebody()
DONE = {}


def made(name):
    if name not in DONE:
        told = K.read(name); DONE[name] = told, K.laid(BODY, told)
    return DONE[name]


def test_all_of_them_are_here_and_whole():
    assert len(K.names()) == 36, len(K.names())
    for name in K.names():
        told = K.read(name); n = told["frames"]; assert all(len(told["quaternions"][b]) == 4 * n for b in told["bones"]) and len(told["hipsWorld"]) == 3 * n, name


def test_only_what_may_be_shown_to_all_is_here():
    for name in K.names():  # recorded people (Mixamo, BEAT, films) stay in the game
        assert K.read(name)["source"].startswith("Kimodo " + K.MODEL), name


def test_each_tells_the_words_it_was_made_from():
    for name in K.names():
        w = K.words(name); assert w["prompt"].endswith(".") and w["seed"] > 0 and 2.5 <= w["seconds"] <= 7, w


def test_every_movement_is_whole_on_a_body():
    for name in K.names():
        told, clip = made(name); assert len(clip["times"]) == told["frames"] == len(clip["hips"]), name
        for bone, q in clip["turns"].items():
            q = np.array(q); assert q.shape == (told["frames"], 4) and abs(np.linalg.norm(q, axis=1) - 1).max() < 1e-3, (name, bone)


def test_the_arms_go_where_they_were_drawn():
    for name in ("greet-neutro", "talk-expansivo", "think-contido"):
        told, clip = made(name); P, _ = walked(BODY, clip); W = K.worlds(told)
        for s in SIDES:
            for a, z in (("Arm", "ForeArm"), ("ForeArm", "Hand")):
                drawn = W[s + a] @ unit(np.array(told["bindPositions"][s + z])); ours = unit(P[s + z] - P[s + a]); off = np.degrees(np.arccos(np.clip((drawn * ours).sum(1), -1, 1))).max(); assert off < 1, (name, s + a, off)


def test_who_greets_shows_the_palm():
    told, clip = made("greet-neutro"); _, W = walked(BODY, clip); P = walked(BODY, clip)[0]; i = int(P["RightHand"][:, 1].argmax()); F = W["RightHand"][i] @ BODY.world[BODY.of["RightHand"]].T @ BODY.hand["Right"]
    assert F[1, 0] > .8 and F[2, 1] > .6, F.round(2)


def test_the_feet_stay():
    for name in K.names():
        P, _ = walked(BODY, made(name)[1])
        for s in SIDES:
            assert np.linalg.norm(P[s + "Foot"] - P[s + "Foot"][0], axis=1).max() < .002, (name, s)


def test_the_rulers_tell_the_faults_they_are_for():
    told, _ = made("greet-neutro"); wrong = {**told, "quaternions": {**told["quaternions"], "RightArm": (Rotation.from_quat(np.reshape(told["quaternions"]["RightArm"], (-1, 4))) * Rotation.from_euler("z", 20, degrees=True)).as_quat().ravel().tolist()}}
    a, b = walked(BODY, K.laid(BODY, wrong))[0], walked(BODY, made("greet-neutro")[1])[0]; assert np.linalg.norm(a["RightHand"] - b["RightHand"], axis=1).max() > .05


if __name__ == "__main__":
    run_all(globals(), "the gestures made from words stand on our bodies")
