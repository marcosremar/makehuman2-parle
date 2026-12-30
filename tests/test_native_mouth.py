"""How `tools/native_mouth.py` reads a mouth: with a made-up head that speaks, turns and nods. Needs numpy only."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import native_mouth  # noqa: E402

EYES = 200.0  # pixels between the corners of the eyes


def speaker(turned=0.0, voice=True, size=EYES, beat=0.8):
    """Forty seconds of somebody who says "pa" and "pu" by turns, one each `beat` seconds, 25 pictures a second: (what `read` gives, the phones). Not `voice`: a face that keeps still while another speaks."""
    times = np.arange(0, 40, 0.04)
    phones, opening, width = [], np.zeros(len(times)), np.ones(len(times))
    for number, start in enumerate(np.arange(1.0, 39.0, beat)):
        vowel = "au"[number % 2]
        phones += [{"phone": "p", "from": start, "to": start + 0.1, "word": "p" + vowel}, {"phone": vowel, "from": start + 0.1, "to": start + beat, "word": "p" + vowel}]
        inside = np.clip(np.minimum(times - start - 0.05, start + beat + 0.05 - times) / 0.08, 0, 1)
        opening += inside * (0.20 if vowel == "a" else 0.05)
        width += inside * (0.02 if vowel == "a" else -0.20)
    if not voice:
        opening, width = opening * 0, width * 0 + 1
    face = np.zeros((len(times), 478, 3))
    for point, place in {33: (-.5, 0, -.1), 263: (.5, 0, -.1), 133: (-.2, 0, -.05), 362: (.2, 0, -.05), 168: (0, .05, .1), 6: (0, 0, .15), 197: (0, -.15, .22), 195: (0, -.25, .28), 127: (-.75, 0, -.8),
                         356: (.75, 0, -.8), 10: (0, .75, .05), 151: (0, .5, .1), 9: (0, .25, .1), 8: (0, .12, .1)}.items():
        face[:, point] = place
    for corner, side in ((61, -1), (291, 1), (78, -.9), (308, .9)):
        face[:, corner, 0], face[:, corner, 1] = 0.28 * side * width, -0.85
    face[:, 13, 1], face[:, 14, 1] = -0.85 + opening * 0.3, -0.85 - opening * 0.7
    face[:, 0, 1], face[:, 17, 1], face[:, 152, 1] = face[:, 13, 1] + 0.06, face[:, 14, 1] - 0.09, -1.4 - opening
    face[:, (0, 13, 14, 17), 2] = 0.1
    aside, nod = np.radians(turned * np.sin(times)), np.radians(0.5 * turned * np.cos(times))
    turns = np.array([[[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]] for a in aside]) @ np.array([[[1, 0, 0], [0, np.cos(n), -np.sin(n)], [0, np.sin(n), np.cos(n)]] for n in nod])
    points = np.einsum("fij,fpj->fpi", turns, face) * size * (1, -1, -1) + (640, 300, 0)
    return {"times": times, "points": points, "turns": 10 * turns, "weights": np.zeros((len(times), len(native_mouth.WEIGHTS)))}, phones


def refused(*arguments):
    try:
        native_mouth.tokens(*arguments)
    except SystemExit as reason:
        return str(reason)
    return ""


def test_the_vowels_come_out_as_they_went_in():
    for turned in (0.0, 18.0):
        one = native_mouth.tokens(*speaker(turned), "x", "pt", {"a", "u"})
        middle = {vowel: {name: np.median([native_mouth.about_rest(token, one["rest"])[name] for token in one["tokens"] if token["phone"] == vowel]) for name in native_mouth.MEASURES} for vowel in "au"}
        assert len(one["tokens"]) >= 40, (turned, len(one["tokens"]))
        for vowel, opening, width in (("a", 0.20, 1.02), ("u", 0.05, 0.80)):
            assert abs(middle[vowel]["open"] - opening) < 0.012 and abs(middle[vowel]["wide"] - width) < 0.02 and abs(middle[vowel]["jaw"] - opening) < 0.02, (turned, vowel, middle[vowel])


def test_the_course_of_a_vowel_opens_and_closes():
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "x.json"
        file.write_text(json.dumps(native_mouth.tokens(*speaker(), "x", "pt", {"a", "u"})), encoding="utf-8")
        drawn = native_mouth.curves([file])["pt"]
    assert len(drawn["a"]["open"]) == native_mouth.STEPS and drawn["a"]["speakers"] == 1
    assert abs(max(drawn["a"]["open"]) - 0.20) < 0.012 and min(drawn["a"]["open"][0], drawn["a"]["open"][-1]) < 0.05, drawn["a"]["open"]
    assert abs(min(drawn["u"]["wide"]) - 0.80) < 0.02 and abs(max(drawn["a"]["jaw"]) - 0.20) < 0.02, drawn


def test_a_picture_that_lags_is_found():
    seen, phones = speaker()
    seen["times"] = seen["times"] + 0.12
    assert abs(native_mouth.tokens(seen, phones, "x", "pt", {"a", "u"})["late"] - 0.12) < 0.03


def test_a_gap_in_the_times_is_a_pause():
    phones = [{"phone": "p", "from": 0.0, "to": 0.1}, {"phone": "a", "from": 0.1, "to": 0.3}, {"phone": "p", "from": 0.6, "to": 0.7}]
    assert [native_mouth.beside(phones, 1, step) for step in (-1, 1)] == ["p", ""]


def test_the_face_of_a_listener_is_refused():
    assert "do not meet" in refused(*speaker(voice=False), "x", "pt", {"a", "u"})


def test_the_questions_of_another_voice_are_left_out():
    seen, phones = speaker(beat=0.3)
    shut = 13.0, 21.5
    still = (seen["times"] > shut[0]) & (seen["times"] < shut[1])
    seen["points"][still] = seen["points"][5]
    # The listener smiles once, with an open mouth.
    seen["points"][(seen["times"] > 16) & (seen["times"] < 18)] = seen["points"][np.argmax(seen["points"][:, 14, 1] - seen["points"][:, 13, 1])]
    phones = [phone for phone in phones if not 12.6 < phone["from"] < 13.4 and not 20.6 < phone["from"] < 21.8]
    one = native_mouth.tokens(seen, phones, "x", "pt", {"a", "u"})
    asked = [token for token in one["tokens"] if shut[0] < token["from"] < shut[1]]
    assert not asked and len(one["tokens"]) >= 80 and 0.1 < one["other_voice"] < 0.35, (len(asked), len(one["tokens"]), one["other_voice"])
    # And one who speaks alone loses nothing.
    assert all(native_mouth.tokens(*speaker(beat=beat), "x", "pt", {"a", "u"})["other_voice"] == 0 for beat in (0.3, 0.8))


def test_a_vowel_the_aligner_cuts_short_gets_its_length_from_the_second_voice():
    first = [{"phone": "l", "from": 0.0, "to": 0.10}, {"phone": "ʊ", "from": 0.10, "to": 0.12}, {"phone": "k", "from": 0.12, "to": 0.30}, {"phone": "ʊ", "from": 0.90, "to": 0.92}]
    second = [{"phone": "L", "from": 0.0, "to": 0.09}, {"phone": "UH1", "from": 0.09, "to": 0.21}, {"phone": "K", "from": 0.21, "to": 0.30}]
    out = native_mouth.mended(first, second, {"ʊ": "UH"})
    assert [(phone["from"], phone["to"]) for phone in out[:3]] == [(0.0, 0.09), (0.09, 0.21), (0.21, 0.30)], out
    assert out[3]["to"] - out[3]["from"] >= native_mouth.SHORTEST and first[1]["to"] == 0.12


def test_a_vowel_laid_over_a_pause_is_left_out():
    seen, phones = speaker()
    phones = [phone for phone in phones if not 10.0 < phone["from"] < 13.0]
    last = max((phone for phone in phones if phone["from"] < 10.0), key=lambda phone: phone["from"])
    last["to"] = 13.0
    assert max(token["to"] - token["from"] for token in native_mouth.tokens(seen, phones, "x", "pt", {"a", "u"})["tokens"]) < 1


def test_a_still_picture_of_the_speaker_is_not_the_closed_mouth():
    seen, phones = speaker()
    seen["points"] = seen["points"] + 4 * np.sin(1.3 * seen["times"])[:, None, None] * (1, 0, 0)
    alone = native_mouth.tokens(seen, phones, "x", "pt", {"a", "u"})["rest"]["wide"]
    # A board for ten seconds: a portrait that smiles with closed lips.
    board = seen["times"] > 25
    seen["points"][board] = seen["points"][5]
    seen["points"][board, 61, 0] -= 20
    seen["points"][board, 291, 0] += 20
    phones = [phone for phone in phones if phone["to"] < 24.8]
    one = native_mouth.tokens(seen, phones, "x", "pt", {"a", "u"})
    assert native_mouth.frozen(seen)[board][15:].all() and not native_mouth.frozen(seen)[~board][:-15].any() and abs(one["rest"]["wide"] - alone) < 0.01, (alone, one["rest"]["wide"])


def test_a_face_too_small_is_refused():
    assert "large enough" in refused(*speaker(size=60.0), "x", "pt", {"a", "u"})


def test_the_dark_of_an_open_mouth_is_seen_where_the_points_miss_it():
    picture = np.full((400, 400, 3), 180, np.uint8)
    picture[200:260, 140:260] = (90, 90, 150)  # the lips
    points = np.zeros((478, 3))
    points[33], points[263], points[0], points[17] = (100, 60, 0), (300, 60, 0), (200, 200, 0), (200, 259, 0)
    assert native_mouth.dark_gap(picture, points) == 0
    picture[215:245, 150:250] = (20, 15, 30)  # the open mouth between them: 30 pixels of 200 between the eyes
    assert abs(native_mouth.dark_gap(picture, points) - 0.15) < 0.01


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    print("test_native_mouth: ok")
