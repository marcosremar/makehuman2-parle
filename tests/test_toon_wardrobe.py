"""The wardrobe of the people of Rio (`tools/toon_wardrobe.py`): run with `python tests/test_toon_wardrobe.py` (plain Python; it takes a few seconds).

Everybody has a look for every situation, made only of what can be cut, painted and worn together; the old three stay as they stand in the table; the same question has the same answer every time; the weather
and the hour change what they should and nothing else; and no two of the people come dressed alike."""
import contextlib
import io
import json
import sys
import tempfile
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import toon_clothes  # noqa: E402
import toon_people  # noqa: E402
import toon_wardrobe as wardrobe  # noqa: E402
from toon_people import BLACK, PEOPLE, WHITE, dress_shoes, jeans, made, shorts, slides, stripes, suit, tee, wears  # noqa: E402

EVERYBODY = wardrobe.PEOPLE_BY_NAME


def test_everybody_has_a_look_for_every_situation():
    assert set(wardrobe.TASTE) == set(EVERYBODY) == set(toon_people.WORDS)
    assert {"festa", "formal", "esporte", "frio", "chuva", "escola", "dormir", "cozinha", "saude", "garcom"} <= set(wardrobe.MORE_LOOKS)
    for who in EVERYBODY:
        for situation in wardrobe.MORE_LOOKS:
            person = toon_people.person(f"parle-{who}-{situation}")
            assert person["look"] == situation and {"top", "bottom", "shoes"} <= set(person["outfit"]), (who, situation)
            for word, garment in person["outfit"].items():
                about = toon_clothes.GARMENTS[word][garment["kind"]]
                asked = set(about.colours) if word == "shoes" else {*about.colours, *about.patterns[garment["pattern"]].colours}
                missing = asked - set(garment["colours"]) - {"cloth", "other"}
                assert not missing or garment["kind"] in ("suit", "blazer", "coat"), (who, situation, word, garment["kind"], missing)
                assert person["sex"] in getattr(about, "how", {person["sex"]: 0}) or word == "shoes", (who, situation, garment["kind"])
                assert all(len(colour) == 3 and all(0 <= part <= 255 for part in colour) for colour in garment["colours"].values()), (who, situation, garment)


def test_the_old_looks_are_those_of_the_table():
    for who in EVERYBODY:
        for look in toon_people.LOOKS:
            assert wardrobe.look_of(who, look) is PEOPLE["rio-" + who]["looks"][look]


def test_who_asks_twice_gets_the_same():
    once, again = (wardrobe.written(wardrobe.listed()) for _ in range(2))
    assert once == again
    assert json.loads(once)["people"]["katia"]["festa"]["as"] == "parle-katia-festa"


def test_the_rules_have_nothing_against_any_look():
    for who in EVERYBODY:
        for situation in wardrobe.MORE_LOOKS:
            assert not wardrobe.objections(wardrobe.look_of(who, situation, strict=False), situation), (who, situation)


def test_the_rules_tell_what_does_not_go_together():
    jacket, below = suit((40, 44, 60), WHITE)
    of_two = stripes((WHITE, 1), (BLACK, 1))
    for look, situation in ((wears(jacket, below, slides(BLACK)), "formal"), (wears(jacket, shorts(BLACK), dress_shoes(BLACK)), "formal"), (wears(tee(WHITE), shorts(BLACK), dress_shoes(BLACK)), None),
                            (wears(tee(of_two), shorts(stripes((WHITE, 2), (BLACK, 1))), slides(BLACK)), None), (wears(tee((220, 30, 30)), shorts((230, 170, 20)), slides(BLACK)), None),
                            (wears(tee(WHITE), jeans("blue"), slides(BLACK)), "chuva"), (wears(tee(WHITE), jeans("blue"), dress_shoes(BLACK)), "dormir"), (wears(tee(WHITE), jeans("blue"), dress_shoes(BLACK)), "formal"),
                            (wears(made("coat", (60, 60, 70), {}, {}), jeans("blue"), slides(BLACK)), "frio")):
        assert wardrobe.objections(look, situation), look
    assert not wardrobe.objections(wears(jacket, below, dress_shoes(BLACK)), "formal")


def test_what_a_rule_forbids_is_not_worn():
    kept = wardrobe.OWN_LOOKS.copy()
    try:
        wardrobe.OWN_LOOKS["ana", "chuva"] = lambda p: wears(tee(WHITE), jeans("blue"), slides(BLACK))
        assert wardrobe.look_of("ana", "chuva") == wardrobe.look_of("ana", "frio")
    finally:
        wardrobe.OWN_LOOKS.clear()
        wardrobe.OWN_LOOKS.update(kept)


def test_the_weather_changes_what_one_goes_out_in():
    now = wardrobe.situation_for
    assert now("ana", "festa") == now("ana", "party") == now("ana", "party", weather="sun") == "festa"
    assert now("ana", "party", weather="rain") == "chuva" and now("ana", "party", weather="cold") == now("ana", "casa", weather=12.0) == "frio" and now("ana", "casa", weather=28.0) == "casa"
    # But not what one marries, works, runs or sleeps in.
    assert [now("ana", word, weather="cold") for word in ("formal", "cook", "sport", "sleep")] == ["formal", "cozinha", "esporte", "dormir"]
    assert [now("ana", word, weather="rain") for word in ("formal", "health")] == ["formal", "saude"]


def test_the_hour_and_how_dressed_up_one_has_to_be():
    now = wardrobe.situation_for
    assert [now("ze", hour=hour) for hour in (3, 10, 20, 23.5)] == ["dormir", "trabalho", "casa", "dormir"]
    assert [now("ze", hour=20, formality=much) for much in (0, 1, 2, 3)] == ["casa", "trabalho", "festa", "formal"]
    assert now("ze", "party", formality=3) == "formal" and now("ze", "casa", formality=2) == "festa"
    assert now("ze", hour=20, weather="rain") == "chuva"
    try:
        now("ze", "carnaval na lua")
    except KeyError as error:
        assert "festa" in error.args[0]
    else:
        raise AssertionError("a situation nobody knows")


def test_different_people_look_different():
    told = {who: {situation: wardrobe.look_of(who, situation)["outfit"] for situation in wardrobe.MORE_LOOKS} for who in EVERYBODY}
    for one, two in combinations(EVERYBODY, 2):
        # (Those of one trade may be dressed alike.)
        same = [situation for situation in wardrobe.MORE_LOOKS if not wardrobe.SITUATIONS[situation].get("trade") and told[one][situation] == told[two][situation]]
        assert not same, (one, two, same)
    # And nobody wears one thing for everything.
    for who, looks in told.items():
        assert len({repr(outfit) for outfit in looks.values()}) == len(looks), who


def test_who_is_no_grown_up_is_covered():
    for who, (years, _) in toon_people.WORDS.items():
        if years < 18:
            assert all("top" in wardrobe.look_of(who, situation)["outfit"] for situation in wardrobe.MORE_LOOKS)


def test_the_command():
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        assert wardrobe.main(["--who", "katia", "--for", "festa"]) == 0
    assert json.loads(said.getvalue())["as"] == "parle-katia-festa"
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        assert wardrobe.main(["--json", str(Path(folder, "list.json"))]) == 0 and wardrobe.main(["--check"]) == 0
        told = json.loads(Path(folder, "list.json").read_text(encoding="utf-8"))
    assert set(told["people"]) == set(EVERYBODY) and all(set(looks) == set(wardrobe.SITUATIONS) for looks in told["people"].values())


def test_the_list_in_the_repository_is_of_today():
    path = Path(wardrobe.__file__).resolve().parents[1] / "docs" / "cartoon" / "guarda-roupa.json"
    assert path.read_text(encoding="utf-8") == wardrobe.written(wardrobe.listed()), "python tools/toon_wardrobe.py --json docs/cartoon/guarda-roupa.json"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("toon_wardrobe: all passed")
