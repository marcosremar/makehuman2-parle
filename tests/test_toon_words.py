"""Somebody told in words becomes numbers (`tools/toon_words.py`): run with `python tests/test_toon_words.py` (plain Python with numpy; a second)."""
import copy
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path[:0] = [str(TOOLS)]
import toon_figure  # noqa: E402
import toon_heads  # noqa: E402
import toon_people  # noqa: E402
import toon_words  # noqa: E402

BY_HAND = {name: copy.deepcopy(toon_heads.TARGETS[name]) for name in toon_heads.TARGETS}
FIGURES_BY_HAND = {name: copy.deepcopy(how) for name, how in toon_figure.FIGURES.items()}
# How much one sees of a difference in each number: that much of it counts as one.
SEEN = {"nose": 0.03, "mouth": 0.03, "chin": 0.05, "wing": 0.02, "tip": 0.04, "corner": 0.025, "cheek": 0.04, "ears": 0.10, "smile": 0.025}
# (And of the words for what lies beside chin and mouth, nought for who has none of them.)
SEEN_TOO = {"beside_chin": 0.4, "apples": 0.4, "low_cheeks": 0.4, "bridge": 0.02, "chin_ahead": 0.04}


def flat(one):
    """The numbers of a head in steps one can see."""
    head, eyes, paint = one["head"], one["eyes"], one["paint"]
    return np.concatenate([[head[name] / much for name, much in SEEN.items()], [head.get(name, 0.0) / much for name, much in SEEN_TOO.items()], np.array(head["outline"]) / 0.05, [head["more"].get(name, 0) / 0.4 for name in ("lip_upper", "jaw_corner", "nose_tip_big", "nose_bridge", "cheeks_full")],
                           [eyes["outer"][0] / 0.02, eyes["outer"][1] / 0.02, eyes["top"][0] / 0.015, eyes["brow"][2][1] / 0.03, eyes["brow_tall"][1] / 0.012], np.array(paint["tone"]) / 25])


def test_every_word_is_known():
    for name, (years, line) in toon_people.WORDS.items():
        assert toon_words.told(line), name
    try:
        toon_words.told("tall, green ears")
    except KeyError as wrong:
        assert "green ears" in str(wrong)
    else:
        raise AssertionError("a word nobody knows was taken in silence")


def test_no_two_have_the_same_head():
    everybody = {name: flat(toon_words.of(name)) for name in toon_people.WORDS}
    for one, other in combinations(everybody, 2):
        if toon_people.PEOPLE["rio-" + one]["sex"] == toon_people.PEOPLE["rio-" + other]["sex"]:
            # All they differ in taken together: two numbers far apart are seen as well as many that are a little.
            off = np.sort(np.abs(everybody[one] - everybody[other]))[::-1]
            assert np.linalg.norm(off) > 2.2, f"{one} and {other} differ in hardly anything: {off[:5].round(2)}"


def test_a_little_is_less_and_very_is_more():
    for line, number in (("broad nose", "wing"), ("wide mouth", "corner"), ("long chin", "chin"), ("large ears", "ears")):
        plain, little, much, very = (toon_words.entry("female", 25, begins + line if begins is not None else "", chance=0)["head"][number] for begins in (None, "a little ", "", "very "))
        assert plain < little < much < very, (line, plain, little, much, very)


def test_the_words_go_the_way_of_the_hand():
    """Who was made by hand differs from the standard head and figure of their sex; the words alone go to the same side, where the hand went far."""
    for name, by_hand in BY_HAND.items():
        words, sex = toon_words.of(name), by_hand["sex"]
        same = far = 0
        for number, much in SEEN.items():
            standard = toon_heads.STYLE[sex][number]
            hand, told = (one["head"].get(number, standard) - standard for one in (by_hand, words))
            if abs(hand) > 1.0 * much:
                far, same = far + 1, same + (hand * told > 0)
        assert same >= 0.7 * far, f"{name}: {same} of {far} go the same way"
    middle = lambda how: np.interp(0.7, *np.array(how["leg"]).T)
    for one, other in combinations([name for name in ("larissa", "rafael", "gabriela", "tiao") if name in FIGURES_BY_HAND], 2):
        hand = middle(FIGURES_BY_HAND[one]) - middle(FIGURES_BY_HAND[other])
        told = middle(toon_words.of(one)["figure"]) - middle(toon_words.of(other)["figure"])
        assert abs(hand) < 0.006 or hand * told > 0, f"the thighs of {one} and {other}: by hand {hand:.4f}, by the words {told:.4f}"


def test_who_has_no_line_of_their_own_is_told_what_all_have_in_common():
    """Each of the people of the game left out in turn: told by the others, the outline of the face comes nearer to what was set by eye than words alone."""
    rows = dict(toon_words.OWN)
    try:
        for sex, much in (("male", 0.65), ("female", 0.80)):
            names, far, near = [name for name in rows if toon_people.PEOPLE["rio-" + name]["sex"] == sex], [], []
            for name in names:
                toon_words.OWN = {other: row for other, row in rows.items() if other != name}
                toon_words.taught.cache_clear()
                told = toon_words.akin(sex, *toon_people.WORDS[name])
                own = np.log(rows[name]["face"])
                far.append(own)
                near.append(own - np.log(told["face"]))
            assert np.sqrt(np.mean(np.square(near))) < much * np.sqrt(np.mean(np.square(far))), sex
    finally:
        toon_words.OWN = rows
        toon_words.taught.cache_clear()
    # Nobody is told anything out of the way, however far their words go from those of the people of the game.
    for sex in ("male", "female"):
        for years, line in ((18, "very slim, very narrow face"), (85, "very stout, very broad face, very full cheeks")):
            told = toon_words.akin(sex, years, line)
            assert 0.55 < told["face"].min() and told["face"].max() < 1.6 and all(abs(value) < 2.5 for group in ("head", "more", "eye") for value in told[group].values()), (sex, line)


def test_grown_people_are_as_tall_as_grown_people():
    """Women between 158 and 168 cm, men between 160 and 172, as the people of the game are, and who is told tall is taller than who is told short."""
    tall = {"female": {}, "male": {}}
    for name, (years, line) in toon_people.WORDS.items():
        sex = toon_people.PEOPLE["rio-" + name]["sex"]
        tall[sex][name] = height = toon_words.stature_of(sex, years, line)
        least, most = toon_words.GROWN[sex]
        assert years < 18 or least <= height <= most, (name, height)
    assert abs(tall["female"]["larissa"] - 1.60) < 0.01 and tall["female"]["larissa"] < tall["female"]["renata"] < tall["female"]["ana"]
    assert tall["male"]["manoel"] < tall["male"]["marcos"] < tall["male"]["ze"]
    # And so they come out, not only on paper.
    toon_words.fill()
    for name in ("larissa", "pedro"):
        how = toon_figure.FIGURES[name]
        assert abs(1.5 * toon_figure.scale_of(name, 1.5) - how["stature"]) < 1e-9 and toon_figure.scale_of(name) == how["scale"], name


def test_all_stays_handsome():
    """The eyes with their gap fill some five sixths of the face, nose, mouth and chin keep their distances, whatever is said, also of people nobody has told yet."""
    lines = [(sex, years, line) for name, (years, line) in toon_people.WORDS.items() for sex in ("female", "male")]
    chance, words = np.random.default_rng(1), sorted(toon_words.WORDS)
    lines += [(("female", "male")[number % 2], int(chance.integers(16, 85)), ", ".join(("", "very ")[chance.integers(2)] + word for word in chance.choice(words, 9, replace=False))) for number in range(300)]
    for sex, years, line in lines:
        one = toon_words.entry(sex, years, line)
        head, eyes = one["head"], one["eyes"]
        fills = (0.5 + eyes["outer"][0]) / head["outline"][-1]
        # (Since all heads begin from one form (`toon_heads.FORM`, 0b3531d) both sexes have a narrow face between the temples, 0.94 and 0.93 eye distances to each side: there the eyes of
        # Larissa fill 0.83 of it and Rafael's 0.85. A woman's was 1.10 and filled 0.70. The span allowed is narrower than it was, 0.14 and 0.16 in place of 0.18.
        # The openings of all are a hundredth of an eye distance wider since, and the end of the span with them.)
        low, high = (0.77, 0.91) if sex == "female" else (0.77, 0.93)
        assert low < fills < high, f"{sex} {years} {line}: the eyes fill {fills:.2f}"
        # (The distances `toon_words.head_of` keeps for the noses and lips of that form, which are smaller; and the mouth against a face that is a sixth narrower beside it: Larissa's has 0.47 of it.)
        assert head["mouth"] - head["nose"] > 0.299 and head["chin"] - head["mouth"] > 0.419, (line, head)
        assert head["corner"] <= 0.601 * head["outline"][3], line
        assert all(np.isfinite(np.array(value, float)).all() for value in one["figure"].values() if not isinstance(value, (dict, bool))), line
        assert one["paint"]["lip"][0] - one["paint"]["lip"][1] > one["paint"]["tone"][0] - one["paint"]["tone"][1], f"{line}: the lips are no redder than the skin"


def test_who_was_made_by_hand_stays():
    toon_words.fill()
    for name, by_hand in BY_HAND.items():
        assert toon_heads.TARGETS[name] == by_hand
    for name, how in FIGURES_BY_HAND.items():
        # (But for how tall they are: the words tell that of everybody, 2676945.)
        now = dict(toon_figure.FIGURES[name])
        if name in toon_people.WORDS and "stature" not in how:
            assert now.pop("stature") == toon_words.stature_of(toon_people.PEOPLE["rio-" + name]["sex"], *toon_people.WORDS[name]), name
        assert now == how
    assert set(toon_people.WORDS) <= set(toon_heads.PEOPLE_AND_TARGETS) and set(toon_people.WORDS) <= set(toon_figure.FIGURES)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
