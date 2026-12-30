#!/usr/bin/env python3
"""
    Tests for core/toon/mix.py: versions of somebody, strangers, relatives, mixing people. Run: python tests/test_editor_mix.py
    The people are the small figure of `test_editor_shape.py`, cut finer or coarser and moved by sliders: so what has to come out is known.
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

for word in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(word, "1")
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import test_editor_shape as small  # noqa: E402
from core.toon import kinds, mix, shape  # noqa: E402
from core.toon.person import Person  # noqa: E402

NOSE = {"nose_long": 0.6, "nose_wide": -0.5, "nose_out": 0.5}
OTHER = {**NOSE, "face_wide": 0.5, "chin_long": -0.6, "eyes_big": 0.4, "eyes_apart": 0.5, "legs_long": 0.6, "shoulders_wide": 0.5, "head_big": 0.4}


def person(values=None, fine=1.0, name="ana", sex="female"):
    """Somebody as the map sees them: the net of the head and of each limb has a piece of it for itself. `fine`: into how many points it is cut."""
    marks = small.figure_marks()
    nets = [small.head_net(int(70 * fine), int(110 * fine))] + small.pieces(marks)[1:]
    points, triangles, uv, first = [], [], [], 0
    for number, (place, net) in enumerate(nets):
        columns = int(110 * fine) if number == 0 else 24
        across, down = np.meshgrid(np.linspace(0, 1, columns), np.linspace(0, 1, len(place) // columns))
        box = (0.01, 0.01, 0.58, 0.98) if number == 0 else (0.61 + 0.19 * ((number - 1) % 2), 0.01 + 0.165 * ((number - 1) // 2), 0.17, 0.15)
        points.append(place); triangles.append(net + first); uv.append(np.stack([box[0] + box[2] * across.ravel(), box[1] + box[3] * down.ravel()], 1))
        first += len(place)
    points, triangles, uv = np.concatenate(points), np.concatenate(triangles), np.concatenate(uv)
    order = np.random.default_rng(int(100 * fine)).permutation(len(points))
    back = np.argsort(order)
    marks = shape.measured(marks, points, triangles, np.concatenate([small.globe(1), small.globe(-1)]))
    found, area = mix.on_map(points[order], back[triangles], uv[order])
    one = mix.Likeness(np.concatenate([found, mix.looked_at(marks)]), area, marks, sex, name)
    return one.shaped(values) if values else one


BASE = person()
KIN = mix.Kin(BASE)


def test_a_place_of_the_map_is_the_same_place_on_everybody():
    finer = person(fine=1.37)
    skin = mix.KINDS == mix.PLACE
    both = skin & np.isfinite(BASE.rows[:, 0]) & np.isfinite(finer.rows[:, 0])
    assert both.sum() > 0.9 * (skin & np.isfinite(BASE.rows[:, 0])).sum() > 3000
    assert np.linalg.norm(BASE.rows[both] - finer.rows[both], axis=1).max() < 0.004
    whole = np.nansum(BASE.area) / mix.GRID ** 0
    assert 0.8 < whole / 1.2 < 2.5, whole


def test_the_sliders_bring_one_to_the_other():
    """Measured on the figure: longer legs and a taller figure are nearly the same, so the two share the work, and only of a slider that no other can stand for the value itself has to come back."""
    for fine in (1.0, 1.37):
        other = person(OTHER, fine, f"other-{fine}")
        values = KIN.toward(other)
        apart = other.rows[KIN.use] - KIN.at
        left, good = apart - KIN.moved(values), np.isfinite(apart).all(axis=1)
        head = KIN.of_head[KIN.use] > 0.5
        for words, mine in (("joints", KIN.kinds == mix.JOINT), ("head", (KIN.kinds == mix.PLACE) & head), ("body", (KIN.kinds == mix.PLACE) & ~head)):
            far, still = (np.linalg.norm(rows[mine & good], axis=1).mean() for rows in (apart, left))
            assert far > 0.03 and still < 0.05 * far, (fine, words, far, still)
        assert KIN.left_over(other) < 1.5, KIN.left_over(other)
        for name in (*NOSE, "face_wide", "chin_long", "eyes_apart"):
            assert abs(values.get(name, 0) - OTHER[name]) < 0.3, (fine, name, OTHER[name], values.get(name))
    assert KIN.toward(person(name="twin")) == {}


def test_how_the_arms_hang_is_no_shape():
    other = person(name="hanging")
    body = shape.Body(BASE.marks)
    arm = body.arm_share(np.nan_to_num(other.rows))[:, None] * np.isfinite(other.rows)
    side = np.where(np.nan_to_num(other.rows[:, :1]) < 0, -1, 1)
    off = np.nan_to_num(other.rows) * np.c_[side, side * 0 + 1, side * 0 + 1] - body.shoulder
    other.rows = other.rows + arm * 0.12 * np.stack([-off[:, 2] * side[:, 0], 0 * off[:, 0], off[:, 0]], axis=1)
    values = KIN.toward(other)
    assert max([abs(value) for value in values.values()] or [0]) < 0.3, values


def test_shares():
    one, two = person(OTHER, name="one"), person({"nose_long": -0.5, "mouth_wide": 0.6}, name="two")
    all_ = KIN.toward(one)
    half = KIN.mixed([(one, 0.5, {})])
    assert all(abs(half.get(name, 0) - value / 2) < 0.01 for name, value in all_.items()), "half of one, the rest stays"
    assert KIN.mixed([(one, 0.0, {})]) == {}
    both = KIN.mixed([(one, 1.0, {}), (two, 1.0, {})])
    for name in ("nose_long", "face_wide", "mouth_wide"):
        assert abs(both.get(name, 0) - (all_.get(name, 0) + KIN.toward(two).get(name, 0)) / 2) < 0.01, name
    nose = KIN.mixed([(one, 0.0, {"nose": 1.0}), (two, 0.0, {})])
    assert nose and {mix.region_of(name) for name in nose} == {"nose"} and abs(nose["nose_long"] - all_["nose_long"]) < 0.01
    assert set(mix.region_of(name) for name in shape.SLIDERS) == set(mix.REGIONS)


def test_arms_make_room():
    values = KIN.with_room({"hips_wide": 1.0, "waist_wide": 1.0})
    assert 0.1 < values["arms_open"] <= 1.0, values
    assert "arms_open" not in KIN.with_room({"nose_long": 1.0, "arms_open": 0.7})
    assert KIN.with_room({"weight": 1.0}).get("arms_open", 0) < 0.35, "weight opens them by itself"


def lot(words=None, makers=None):
    return mix.Lot(KIN, Person({"sex": "female", **(words or {})}), makers or {})


def far(six, one=None):
    return np.mean([KIN.unlike(version.person.shape(), one or {}) for version in six])


def test_versions():
    six = lot().versions(7, 0.5)
    assert len(six) == 6 and [one.changes for one in six] == [one.changes for one in lot().versions(7, 0.5)] != [one.changes for one in lot().versions(8, 0.5)]
    for number, one in enumerate(six):
        shaped = one.person.shape()
        assert not KIN.faults(shaped) and one.says and all(len(words) == 2 for words in one.says)
        assert shaped == {path[6:]: value for path, value in one.changes.items() if value is not None}, "the document is what the changes say"
        assert all(shape.ends(name, BASE.marks)[0] <= value <= shape.ends(name, BASE.marks)[1] for name, value in shaped.items())
        for other in six[:number]:
            assert KIN.unlike(shaped, other.person.shape()) > 0.6, "two of the six are the same"
    little, some, much = (far(lot().versions(3, how)) for how in (0.1, 0.45, 1.0))
    assert 0.3 < little < 0.6 * some and some < 0.8 * much, (little, some, much)


def test_only_what_may_change():
    own = {"shape": {"nose_wide": 0.5, "eyes_big": 0.3, "weight": 0.4, "cheeks_full_left": 0.3}, "mix": {"locked": ["shape.eyes_big"]}}
    faces = lot(own).versions(5, 0.8, ("face",), still=("nose", "ears"))
    assert len(faces) == 6
    for one in faces:
        now = one.person.shape()
        assert now["nose_wide"] == 0.5 and now["eyes_big"] == 0.3 and now["weight"] == 0.4 and now["cheeks_full_left"] == 0.3
        told = {path[6:] for path in one.changes}
        assert told and all(shape.SLIDERS[name].tab == "face" and mix.kinds.OF[name] not in ("nose", "ears") for name in told) and "eyes_big" not in told
    assert lot(own).versions(5, 0.8, ("face",), still=tuple(mix.kinds.FAMILIES)) == [], "nothing is left that may change"
    assert all("arms_open" in one.changes or "shape.arms_open" in one.changes for one in lot().versions(5, 0.8, ("body",)))


def test_strangers():
    new, versions = lot().versions(11, 1.0, new=True), lot().versions(11, 0.3)
    assert far(new) > 1.5 * far(versions)
    dice = [mix.kinds.stranger(np.random.default_rng(seed), True) for seed in range(40)]
    assert {one.age for one in dice} == {"young", "grown", "old"}


def test_people_who_are_described():
    """What was said is on everybody who comes; words nobody makes here are named and not written into the document."""
    told = SimpleNamespace(sex="female", years=None, kinds={"nose": ("broad", 1.0)}, values={"chin_long": 0.4}, words={"hair.style": "buns"}, missed=[])
    lot = mix.Lot(KIN, Person({"sex": "female"}), {})
    six = lot.told(4, told, 6)
    assert len(six) == 6 and len({str(one.changes) for one in six}) == 6
    wanted = kinds.values(BASE.marks, "nose", "broad")["nose_wide"]
    assert all(one.changes["shape.nose_wide"] > 0.5 * wanted > 0 for one in six), [one.changes.get("shape.nose_wide") for one in six]
    assert not any(path.startswith("hair") for one in six for path in one.changes)
    there, later = lot.understood(told)
    assert there == {} and len(later) == 1


def test_relatives():
    sisters, strangers = lot().relatives(4, "sibling"), lot().versions(4, 1.0, new=True)
    assert len(sisters) == 6 and 0.2 * far(strangers) < far(sisters) < 0.7 * far(strangers), (far(sisters), far(strangers))
    children = [one.person.shape() for one in lot().relatives(2, "child")]
    assert max(one["tall"] for one in children) < -0.4 and np.mean([one.get("head_big", 0) for one in children]) > 0.1
    ana = {"shape": {"nose_wide": 0.5, "cheeks_full_left": 0.3}, "hair": {"style": "curls", "colour": [40, 30, 20]}, "beard": {"kind": "full"}}
    makers = {part: SimpleNamespace(by_lot=lambda dice, person, much: {}) for part in ("skin", "hair")}
    older = lot(ana, makers).relatives(2, "older")
    for one in older:
        now = one.person.shape()
        assert now["ears_big"] > 0.1 and abs(now["nose_wide"] - 0.5) < 0.05 and now["cheeks_full_left"] == 0.3, "the same person, with the shape they have"
        assert one.person.get("old") is True and one.person.get("wrinkles") > 0.5 and 90 < one.person.get("hair.colour")[0] < 180
    assert all(one.person.said("beard") is None for one in lot(ana, makers).relatives(2, "child"))
    assert all(one.person.said("wrinkles") is None and one.person.said("hair") == ana["hair"] for one in lot(ana).relatives(2, "older")), "nobody makes a skin or hair here: nothing is said of them"


def test_what_others_throw():
    """Skin, hair, clothes and worn things come from the files that make them, in this order, and each is told what came before it."""
    heard = []

    def maker(word, throws):
        def by_lot(dice, person, much):
            heard.append((word, person.get("tone"), person.get("hair.style"), round(much, 2)))
            return throws
        return SimpleNamespace(by_lot=by_lot)
    makers = {"worn": maker("worn", {"worn": {"glasses": {"colour": [1, 2, 3], "size": 1.1}}}), "hair": maker("hair", {"hair.style": "afro", "hair.colour": [9, 9, 9]}), "skin": maker("skin", {"tone": "deep"}),
              "top": SimpleNamespace(READS={})}
    assert set(mix.may_change(makers)) == {"face", "body", "skin", "hair", "worn"} and set(mix.may_change({})) == {"face", "body"}
    one = lot({"tone": "fair", "mix": {"locked": ["hair.colour", "worn.glasses.size"]}, "hair": {"colour": [5, 5, 5]}, "worn": {"glasses": {"size": 0.9}}}, makers).version((1, 1), 0.7)
    assert heard == [("skin", "fair", None, 0.7), ("hair", "deep", None, 0.7), ("worn", "deep", "afro", 0.7)], heard
    assert one.person.get("hair") == {"style": "afro", "colour": [5, 5, 5]} and one.person.get("worn") == {"glasses": {"colour": [1, 2, 3], "size": 0.9}}, "what is locked is as it was"
    heard.clear()
    assert lot({}, makers).version((1, 1), 0.7, ("hair",)).changes == {"hair.style": "afro", "hair.colour": [9, 9, 9]} and [word for word, *_ in heard] == ["hair"]


def test_in_words():
    said = lambda was, now, sex="female": [words[0] for words in mix.in_words(KIN, Person({"sex": sex, "shape": was}), Person({"sex": sex, "shape": now}))]
    assert said({}, {"nose_wide": 0.8}) == ["nariz mais largo"] and said({"nose_wide": 0.8}, {}) == ["nariz mais estreito"]
    assert said({}, {"eyes_big": 0.8}) == ["olhos maiores"] and said({}, {"tall": -0.9}) == ["mais baixa"] and said({}, {"tall": -0.9}, "male") == ["mais baixo"]
    assert said({}, {}) == [] and len(said({}, {name: 0.7 for name in ("nose_wide", "eyes_big", "mouth_wide", "chin_long", "ears_big", "weight")})) == 4
    for name, one in shape.SLIDERS.items():
        if not one.side and name != "arms_open":
            for value in (one.low, one.high):
                words = mix._said(one, next((words for start, words in sorted(mix.ABOUT.items(), key=lambda pair: -len(pair[0])) if name.startswith(start)), None), value > 0, True)
                assert all(3 < len(word) < 48 and "None" not in word for word in words), (name, words)


def test_words_that_tell_them_apart():
    """All three have a broad jaw: what is said first is what only one of them has."""
    several = [Person({"sex": "female", "shape": {"jaw_wide": 0.9, **more}}) for more in ({"nose_wide": 0.6}, {"eyes_big": 0.5}, {"tall": -0.8})]
    first = [words[0][0] for words in mix.tell_apart(KIN, Person({"sex": "female"}), several)]
    assert first == ["nariz mais largo", "olhos maiores", "mais baixa"], first
    alone = mix.tell_apart(KIN, Person({"sex": "female"}), several[:1])[0]
    assert ("maxilar mais largo", "wide jaw") in alone, alone


def test_six_have_six_themes():
    """The first words of six versions are about six things, and the six differ in more than one part."""
    for seed in (7, 8):
        six = lot().versions(seed, 0.6)
        first = [mix.in_words(KIN, Person({"sex": "female"}), one.person) and one.says[0][0] for one in six]
        assert len(set(first)) == 6, first
        spread = [np.std([KIN.unlike_by_part(one.person.shape(), {})[part] for one in six]) for part in ("nose", "brows", "mouth", "proportion")]
        assert min(spread) > 0.03, spread
    assert mix.Lot(KIN, Person({"sex": "female"}), {}, stopped=lambda: True).versions(7, 0.5) == []


def test_a_broken_face_is_refused():
    assert KIN.faults({}) == []
    assert KIN.faults({"eyes_apart": -1.0, "eyes_big": 1.0, "eyes_wide": 1.0, "nose_bridge_wide": 1.0, "head_big": -1.0, "eyes_up": 1.0, "brows_up": -1.0, "brows_tilt": -1.0, "face_wide": -1.0})
    assert KIN.faults({"nose_long": 1.0, "mouth_up": 1.0, "nose_tip_up": -1.0, "chin_long": -1.0, "face_long": -1.0})


def test_a_document_that_is_mixed():
    """The mixture is slider values and the word `mix`; what somebody set by hand stays on top of it, also when the mixture goes again."""
    one = person(OTHER, name="one")
    known, mix.known = mix.known, lambda name, sex=None: {"one": one}.get(name)
    try:
        ana = Person({"base": "ana", "shape": {"nose_wide": 0.2, "ears_big": 0.3}})
        some = mix.changes(KIN, ana, [{"who": "one", "share": 0.5}, {"who": "nobody", "share": 0.5}])
        all_ = KIN.mixed([(one, 0.5, {})])
        assert some["mix.of"] == [{"who": "one", "share": 0.5}, {"who": "nobody", "share": 0.5}] and abs((some.get("shape.ears_big") or 0.3) - 0.3 - all_.get("ears_big", 0)) < 0.002, some
        assert abs(some["shape.nose_wide"] - (0.2 + all_["nose_wide"])) < 0.002 and abs(some["shape.face_wide"] - all_["face_wide"]) < 0.002
        for path, value in some.items():
            ana.set(path, value)
        for path, value in mix.changes(KIN, ana, []).items():
            ana.set(path, value)
        assert ana.said("mix") is None and {name: value for name, value in ana.shape().items() if abs(value) > 0.003} == {"nose_wide": 0.2, "ears_big": 0.3}, ana.words
        nose = mix.changes(KIN, ana, [{"who": "one", "share": 0, "nose": 1.0}])
        assert {mix.region_of(path[6:]) for path in nose if path != "mix.of"} == {"nose"}
    finally:
        mix.known = known


def test_one_of_each():
    entries = [SimpleNamespace(name=name, own=own) for name, own in (("ana-2", True), ("rio-tiao-trabalho", False), ("rio-tiao-praia", False), ("cast-rio-ana-casa", False), ("cast-tiao", False), ("cast-dona-rosa", False))]
    assert [entry.name for entry in mix.one_of_each(entries)] == ["rio-tiao-trabalho", "cast-rio-ana-casa", "cast-tiao", "cast-dona-rosa"]


def test_whose():
    other = Person({"sex": "female", "tone": "deep", "hair": {"style": "curls"}, "brows": {"thick": 1.2}, "outfit": {"top": {"kind": "tee"}}})
    assert mix.whose(other, "hair") == {"hair": {"style": "curls"}, "scalp": None, "brows": {"thick": 1.2}, "beard": None}
    assert mix.whose(other, "clothes")["outfit"] == {"top": {"kind": "tee"}} and mix.whose(other, "skin")["tone"] == "deep"


def test_kept():
    path = Path(tempfile.mkdtemp(prefix="toon-mix-")) / "ana.npz"
    BASE.write(path, "7")
    again = mix.Likeness.read(path, "7")
    path_size = path.stat().st_size
    assert mix.Likeness.read(path, "8") is None
    assert np.nanmax(np.abs(again.rows - BASE.rows)) < 1e-4 and np.array_equal(np.isfinite(again.rows), np.isfinite(BASE.rows)) and path_size < 200000, path_size
    kin = mix.Kin(again)
    other = person(OTHER, name="other")
    one, two = kin.toward(other), KIN.toward(other)
    assert all(abs(one.get(name, 0) - value) < 0.05 for name, value in two.items())
    path.unlink(); path.parent.rmdir()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
