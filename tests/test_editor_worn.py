"""What a person can wear, and what goes together (`core/toon/parts/worn.py`): run with `python tests/test_editor_worn.py`. Where the generators are found, they are asked whether they
know all that is offered."""
import json
from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace

import editor_small
import numpy as np
from editor_small import GLB

from core.toon import places, workshop
from core.toon.figure import Figure, Piece
from core.toon.parts import worn
from core.toon.parts.worn import GROUPS, SHELF, THINGS, clashes, in_the_way, put_on, take_off, worn_by
from core.toon.person import Person

CM = 0.156


def dressed(*names, hair="short"):
    """Somebody who puts on these things one after the other."""
    person = Person({"hair": {"style": hair}})
    for name in names:
        for path, value in put_on(person, name).items():
            person.set(path, value)
    return person


def test_each_thing_is_told_from_the_others():
    for name, thing in THINGS.items():
        person = dressed(name)
        assert list(worn_by(person)) == [name], (name, person.words)
        assert not person.check() and not clashes(person), person.check()
        assert thing.group in GROUPS and all(len(one) == 2 and all(one) for one in (thing.label, *(ask.label for ask in thing.asks)))
        assert not thing.gives_way_as or THINGS[thing.gives_way_as].word == thing.word and THINGS[thing.gives_way_as].takes != thing.takes
        for path, value in take_off(name).items():
            person.set(path, value)
        assert person.get("worn") == {} and "worn" not in person.words, "as if nobody had said anything"


def test_the_shelf_has_each_thing_once():
    assert sorted(SHELF) == sorted(THINGS) and all(all(thing.short) and max(map(len, thing.short)) <= 12 for thing in THINGS.values()), "and a name that fits under a picture"


def test_what_is_offered_can_be_chosen():
    for thing in THINGS.values():
        for ask in thing.asks:
            if ask.kind == "size":
                assert ask.low < (ask.start or ask.usual) < ask.high, (thing.name, ask)
            elif ask.kind == "colour":
                assert ask.start is None or ask.start in ask.among, (thing.name, ask.word, "one begins with a colour that is offered")
                assert len(set(ask.among)) == len(ask.among) and all(len(one) == 3 and 0 <= min(one) and max(one) <= 255 for one in ask.among)
            else:
                assert ask.kind == "choice" and ask.start in [value for value, _ in ask.among]


def test_one_place_for_one_thing():
    for first, second in permutations(THINGS, 2):
        person = dressed(first, second)
        assert second in worn_by(person), (first, second, person.words)
        assert not clashes(person), (first, second)
        there = first in worn_by(person)
        assert there == (THINGS[first].word != THINGS[second].word and THINGS[first].takes != THINGS[second].takes), (first, second, person.words)
    assert list(worn_by(dressed("round_glasses", "cap", "hoops"))) == ["round_glasses", "cap", "hoops"], "several at once"


def test_glasses_come_down_when_a_hat_is_put_on():
    person = dressed("sunglasses_up")
    person.set("worn.glasses.colour", (150, 58, 52))
    changes = put_on(person, "boater")
    assert changes["worn.glasses"] == {"shape": "round", "colour": [150, 58, 52], "lens": [26, 22, 24]} and changes["worn.hat"]["shape"] == "boater", changes
    assert set(worn_by(dressed("boater", "sunglasses_up"))) == {"sunglasses_up"}, "and who pushes glasses up takes the hat off for it"


def test_what_two_have_in_common_stays():
    person = dressed("round_glasses")
    person.set("worn.glasses.colour", (150, 58, 52))
    person.set("worn.glasses.thick", 1.3)
    assert put_on(person, "square_glasses") == {"worn.glasses": {"shape": "square", "colour": [150, 58, 52], "thick": 1.3}}
    assert put_on(person, "round_glasses") == {}, "nothing changes with what is there already"
    dark = dressed("square_glasses", "sunglasses")
    assert dark.get("worn.glasses.shape") == "square" and "lens" not in put_on(dark, "round_glasses")["worn.glasses"]


def test_the_hair_may_be_in_the_way():
    person = dressed("cap", "hoops", hair="turban")
    assert list(worn_by(person)) == ["hoops"] and put_on(person, "cap") == {} and len(in_the_way(person, "cap")) == 2 and in_the_way(person, "round_glasses") is None
    person.set("worn.cap", {"colour": (0, 0, 0)})
    person.set("worn.hat", {"shape": "straw", "colour": (0, 0, 0), "band": (0, 0, 0)})
    assert clashes(person) == [("cap", "straw_hat"), ("cap", "hair"), ("straw_hat", "hair")], clashes(person)


def test_what_nobody_knows_is_left_alone():
    person = dressed("hoops")
    person.set("worn.lantern", {"colour": (1, 2, 3)})
    for path, value in put_on(person, "studs").items():
        person.set(path, value)
    assert list(worn_by(person)) == ["studs"] and person.get("worn.lantern") == {"colour": [1, 2, 3]}


def ball(middle, radius, rows=9, across=14):
    """A closed ball: points and triangles that look outwards."""
    down, turn = np.meshgrid(np.pi * np.arange(1, rows) / rows, 2 * np.pi * np.arange(across) / across, indexing="ij")
    points = np.concatenate([np.stack([np.sin(down) * np.cos(turn), np.sin(down) * np.sin(turn), np.cos(down)], axis=-1).reshape(-1, 3), [(0, 0, 1), (0, 0, -1)]])
    a, b = np.meshgrid(np.arange(rows - 2) * across, np.arange(across), indexing="ij")
    one, two = (a + b).ravel(), (a + (b + 1) % across).ravel()
    ends = [(len(points) - 2, k, (k + 1) % across) for k in range(across)] + [((rows - 2) * across + k, len(points) - 1, (rows - 2) * across + (k + 1) % across) for k in range(across)]
    return np.asarray(middle) + radius * points, np.concatenate([np.stack([one, one + across, two], 1), np.stack([two, one + across, two + across], 1), ends])


def bust():
    """A figure that is a head alone: the egg with two ears of `toon_egg`, with a nose, eyes, brows and hair, that can smile (its cheeks and its lobes go up by 4 mm)."""
    from toon_egg import APART, BROW, EAR, MIDDLE, person
    points, faces, eyes, _, _ = person(1.0, 56, 100)
    away = np.hypot(points[:, 0] / 0.013, np.maximum(1.470 - points[:, 2], (points[:, 2] - 1.470) / 3.0) / 0.012)
    points[:, 1] -= (points[:, 1] < MIDDLE[1]) * 0.024 * np.exp(-away ** 2)
    low = np.flatnonzero((np.abs(points[:, 0]) > 0.03) & (points[:, 2] < EAR[1]))
    smile = {"smile": (low, np.tile([0.0, 0.0, 0.004], (len(low), 1)), np.zeros((len(low), 3)))}
    x = np.linspace(0.012, 0.052, 9)
    brow = np.concatenate([np.stack([hand * x, np.interp(x, (0, 0.055), (-0.158, -0.135)), np.full(9, BROW + up)], axis=1) for hand in (-1, 1) for up in (-0.006, 0.0)])
    strips = np.concatenate([np.stack([k, k + 1, k + 10]) + start for start in (0, 18) for k in [np.arange(8)]], axis=1).T
    top = points[:, 2] > 1.53
    piece = lambda name, part, where, triangles, **more: Piece(name=name, part=part, points=np.asarray(where, np.float32), triangles=np.asarray(triangles, np.int32),
                                                               bones=np.tile(np.uint8([1, 0, 0, 0]), (len(where), 1)), weights=np.tile(np.float32([1, 0, 0, 0]), (len(where), 1)), **more)
    globes = [ball(eyes + (hand * APART / 2, 0, 0), 0.012) for hand in (-1, 1)]
    hair = piece("Acc_Hair", "hair", MIDDLE + (points - MIDDLE) * 1.09, faces[top[faces].all(axis=1)])
    return Figure("bust", [piece("Body", "skin", points, faces, keys=smile), piece("Eyes", "eyes", np.concatenate([one for one, _ in globes]), np.concatenate([globes[0][1], globes[1][1] + len(globes[0][0])])),
                           piece("Brows", "brows", brow, strips), hair], SimpleNamespace(names=["Hips", "Head"], places={"Head": np.array([0, 0, 1.4])}, clips=[]))


BUST = bust()


def shop(told=None, own=()):
    """The workshop with that head in it, and somebody who has on at the start what is `told`: in the file those are the pieces `own`."""
    for part in ("worn", "hair"):
        BUST.back(part)
    BUST.own["worn"] = list(own)
    beside = GLB.with_suffix(".json")
    beside.write_text(json.dumps({"kind": "toon-person", "version": 1, "hair": {"style": "short"}, **({"worn": told} if told else {})}), encoding="utf-8")
    start = Person.start("cast-ana")
    assert start.get("worn") == (told or {}), start.words
    return workshop.Workshop(BUST, start, {part: worn for part in worn.READS}), start.copy()


def with_on(here, person, *names):
    """The pieces of who puts these things on, as the workshop has them made and shows them."""
    for name in names:
        for path, value in put_on(person, name).items():
            person.set(path, value)
    for part in here.wanted(person):
        if not here.quickly(part, person):
            here.put(part, person, here.make(part, person))
    return [piece for piece in here.figure.pieces if piece.part == "worn"]


def test_each_thing_is_made_on_a_head():
    here, begun = shop()
    marks = here.figure.marks
    for name, thing in THINGS.items():
        piece, *more = with_on(here, begun.copy(), name)
        assert [one.name for one in more] == (["Acc_Glasses+Lens"] if thing.word == "glasses" else []), (name, [one.name for one in more])
        for one in more:
            veil = one.image[..., 3] / 255
            assert one.seen_through == "BLEND" and not piece.seen_through and (veil.min() < 0.2 if "lens" not in thing.needs and thing.name != "sunglasses_up" else 0.6 < veil.min() < 0.9), (name, veil.min())
        assert piece.name == thing.piece and piece.image.dtype == np.uint8 and piece.image.ndim == 3 and np.ptp(piece.image) > 20, name
        assert piece.triangles.max() < len(piece.points) == len(piece.uv) == len(piece.normals) == len(piece.bones) and np.isfinite(piece.points).all(), name
        assert 0 <= piece.uv.min() and piece.uv.max() <= 1 and np.allclose(np.linalg.norm(piece.normals, axis=1), 1, atol=1e-3), name
        assert (piece.bones[:, 0] == 1).all() and (piece.weights[:, 0] == 1).all(), "it goes with the head"
        a, b, c = np.moveaxis(piece.points[piece.triangles].astype(float) - marks.middle, 1, 0)
        assert (a * np.cross(b, c)).sum() > 0, (name, "it looks outwards")
        low, high = piece.points.min(axis=0), piece.points.max(axis=0)
        if name in ("round_glasses", "square_glasses", "sunglasses"):
            assert low[1] < marks.middle[1] - 0.02 and low[2] < marks.middle[2] < high[2] < marks.middle[2] + 0.06 and abs(low[0] + high[0]) < 0.002, (name, low, high)
        elif thing.takes == "crown":
            assert high[2] > marks.crown[2], (name, "over the top of the head", high)
        else:
            assert low[2] < marks.middle[2] and high[0] > 0.07 and low[0] < -0.07, (name, low, high)


def test_the_colours_come_out_as_told():
    here, person = shop()
    for name, path in (("cap", "worn.cap.colour"), ("hoops", "worn.hoops.colour"), ("straw_hat", "worn.hat.colour")):
        with_on(here, person, name)
        for colour in ((206, 38, 48), (24, 134, 80)):
            person.set(path, colour)
            piece = next(piece for piece in with_on(here, person) if piece.name == THINGS[name].piece)
            corner = np.median(piece.image[(piece.uv[:, 1] * (piece.image.shape[0] - 1)).astype(int), (piece.uv[:, 0] * (piece.image.shape[1] - 1)).astype(int)], axis=0)
            assert np.argmax(corner) == np.argmax(colour) and np.abs(corner - colour).max() < 60, (name, colour, corner)


def test_another_colour_is_only_painted():
    here, person = shop()
    before, = with_on(here, person, "cap")
    was = person.copy()
    person.set("worn.cap.colour", (206, 38, 48))
    assert set(worn.tinted("worn", person, was, [before])) == {"Acc_Cap"}, "while it is made the light on it is another"
    after, = with_on(here, person)
    assert after is not before and after.image is not before.image and after.image[..., 0].mean() > before.image[..., 0].mean() + 40
    assert all(getattr(after, word) is getattr(before, word) for word in ("points", "triangles", "uv", "normals", "bones", "weights")), "the same body: the card gets a picture and nothing else"
    person.set("worn.cap.button", (244, 242, 236))
    assert worn.tinted("worn", person, was, [after]) == {}, "two colours are more than one factor"


def test_what_the_file_has_stays_as_it_is():
    glasses, second, necklace = (Piece(name, "worn", np.zeros((3, 3), np.float32), np.int32([[0, 1, 2]])) for name in ("Acc_Glasses", "Acc_Glasses+1", "Acc_Necklace"))
    here, person = shop({"glasses": {"shape": "round", "colour": [70, 46, 34]}}, (glasses, second, necklace))
    pieces = with_on(here, person, "hoops")
    assert [piece.name for piece in pieces] == ["Acc_Glasses", "Acc_Glasses+1", "Acc_Earrings", "Acc_Necklace"] and pieces[0] is glasses and pieces[1] is second and pieces[3] is necklace
    person.set("worn.glasses.colour", (150, 58, 52))
    assert [piece.name for piece in with_on(here, person)] == ["Acc_Glasses", "Acc_Glasses+Lens", "Acc_Earrings", "Acc_Necklace"] and here.figure.piece("worn") is not glasses
    for path, value in {**take_off("round_glasses"), **take_off("hoops")}.items():
        person.set(path, value)
    assert with_on(here, person) == [necklace], "of what no word tells nobody can say that it is taken off"


def test_earrings_go_with_the_lobes():
    here, person = shop()
    piece, = with_on(here, person, "hoops")
    places, moves, _ = piece.keys["smile"]
    assert len(places) == len(piece.points) and np.abs(moves - (0, 0, 0.004)).max() < 0.0015, "both rings go up, each as one"
    assert all(len(np.unique(np.round(moves[piece.points[places][:, 0] * hand > 0], 6), axis=0)) == 1 for hand in (-1, 1))


def test_glasses_lie_on_the_hair_that_is_there():
    here, person = shop()
    low, glass = with_on(here, person, "sunglasses_up")
    assert np.abs(glass.points.mean(axis=0) - low.points.mean(axis=0)).max() < 0.05, "the panes go with their frame"
    hair = here.figure.own["hair"][0]
    here.figure.put("hair", [replace(hair, points=hair.points + np.float32([0, 0, 0.03]), normals=None)])
    person.set("hair.style", "afro")
    high, above = with_on(here, person)
    assert 0.02 < high.points[:, 2].max() - low.points[:, 2].max() < 0.04 and 0.02 < above.points[:, 2].max() - glass.points[:, 2].max() < 0.04, "3 cm more hair"


def test_the_arms_of_glasses_go_by_the_hair():
    here, person = shop()
    ends = lambda piece: piece.points[piece.points[:, 1] > piece.points[:, 1].max() - 0.02, 2].min() - here.figure.marks.middle[2]
    hidden, _ = with_on(here, person, "round_glasses")
    assert ends(hidden) > 0.02, "straight back and up, into the hair"
    here.figure.put("hair", [])
    person.set("hair.style", "shaved")
    bare, _ = with_on(here, person)
    assert ends(bare) < -0.03, "nothing hides their ends: down behind the ears"


def test_the_hat_as_it_sits_for_who_lays_hair_under_it():
    here, person = shop()
    assert worn.hat_on(person, here.figure) is None
    piece, = with_on(here, person, "boater")
    hat = worn.hat_on(person, here.figure)
    assert hat.points is piece.points and hat.triangles is piece.triangles


def test_hair_goes_under_a_hat():
    from toon_worn import first_hit
    here, person = shop()
    own = here.figure.own["hair"]
    middle, below = np.array([0, *here.figure.marks.crown[1:]]) - (0, 0, 0.09), replace(own[0], points=own[0].points - np.float32([0, 0, 0.12]), normals=None)

    def through(hat, hair):
        """How far it stands out over the hat, where one looks at it from outside (towards the middle of the head) and there is any."""
        way = hair.points[::9] - middle
        far = np.linalg.norm(way, axis=1)
        met = [first_hit(hat.points.astype(float), hat.triangles, middle + 0.5 * one / long, -one / long)[0] for one, long in zip(way, far)]
        return max(long - (0.5 - hit) for long, hit in zip(far, met) if hit < 0.5)

    for name in ("cap", "boater"):
        hat, = with_on(here, person, name)
        hair, = worn.under_a_hat(own, person, here.figure)
        assert through(hat, own[0]) > 0.001 > through(hat, hair) and hair.triangles is own[0].triangles, (name, through(hat, own[0]), through(hat, hair))
        assert np.allclose(worn.under_a_hat([below], person, here.figure)[0].points, below.points, atol=1e-6), "what hangs down out of it stays"
        person.set(f"worn.{THINGS[name].word}.colour", (206, 38, 48))
        with_on(here, person)
        assert worn.under_a_hat(own, person, here.figure)[0] is hair, "another colour leaves the hair alone"
        # As long as nobody makes hair, that of the file is shown so.
        assert "hair" not in worn.READS or here.figure.piece("hair") is hair
    for path, value in take_off("boater").items():
        person.set(path, value)
    with_on(here, person)
    assert here.figure.piece("hair") is own[0] and worn.under_a_hat(own, person, here.figure) == list(own)


def test_hair_beside_the_edge_of_a_hat_gives_way_too():
    # A strip of squares, 1 long each, whose first two rows go in by 2; at every row two points in one place, as on a seam of the map.
    rows = np.arange(8)
    points = np.concatenate([np.stack([rows, 0 * rows + side, 0 * rows], axis=1) for side in (0, 1, 1, 2)]).astype(float)
    triangles = np.concatenate([[(low + k, low + k + 1, low + 8 + k), (low + k + 1, low + 9 + k, low + 8 + k)] for low in (0, 16) for k in range(7)])
    deep = worn.beside_as_well(points, 2.0 * (points[:, 0] < 1.5) * (points[:, 1] < 0.5), triangles, slope=0.5)
    assert np.allclose(deep[:8], [2, 2, 1.5, 1, 0.5, 0, 0, 0]), deep[:8]
    assert np.array_equal(deep[8:16], deep[16:24]) and deep[24:].max() < deep[8:16].max() < 2, "no gap at the seam, and less on its other side"
    assert not worn.beside_as_well(points, 0.0 * points[:, 0], triangles).any()


def test_a_band_of_the_file_goes_for_a_hat():
    band, bracelet = (Piece(name, "worn", np.zeros((3, 3), np.float32), np.int32([[0, 1, 2]])) for name in ("Acc_Turban_Band", "Acc_Bracelet"))
    here, person = shop(own=(band, bracelet))
    assert with_on(here, person, "round_glasses")[2:] == [band, bracelet]
    assert with_on(here, person, "cap")[3:] == [bracelet]
    assert len(worn.under_a_hat([*here.figure.own["hair"], band], person, here.figure)) == len(here.figure.own["hair"]), "also where it counts as hair"


def test_the_cast_of_before_says_what_it_came_with():
    for name, told in worn.CAME_WITH.items():
        person = Person({"worn": told})
        assert len(worn_by(person)) == len(told) and not person.check() and not clashes(person), name
    assert worn.came_with("carlos") == {}


def test_the_generators_know_all_of_it():
    places.tools()
    try:
        import toon_jewels
        import toon_people
        import toon_worn
    except ImportError as error:
        return print(f"   the generators are not there ({error}): not asked")
    made = lambda told: toon_worn.of_rio(told, CM) + toon_jewels.of_rio(told, CM)
    for name, thing in THINGS.items():
        begun = worn.told_of(thing)
        style, = made({thing.word: begun})
        named = {**toon_worn.NAMES, **toon_jewels.NAMES}[style["kind"]]
        assert named == thing.piece, (name, named)
        assert bool(style.get("pushed")) == (name == "sunglasses_up") and (style.get("lens") is True) == name.startswith("sunglasses"), name
        for ask in thing.asks:
            for value in [value for value, _ in ask.among] if ask.kind == "choice" else ask.among if ask.kind == "colour" else (ask.low, ask.high):
                other, = made({thing.word: {**begun, ask.word: value}})
                assert other != style or value in (begun.get(ask.word), ask.usual) or ask.start is None, (name, ask.word, value, "it makes no difference")
    # And the other way round: all that the people of Rio wear is one of these things.
    entries = [person for person in toon_people.PEOPLE.values()] + [look for person in toon_people.PEOPLE.values() for look in person["looks"].values()]
    for told in (entry.get("worn") or {} for entry in entries):
        person = Person({"worn": told})
        assert len(worn_by(person)) == len(told) and not clashes(person), told
        for name, said in worn_by(person).items():
            known = {ask.word for ask in THINGS[name].asks} | dict(THINGS[name].says).keys()
            assert set(said) <= known, (name, set(said) - known)
            for ask in THINGS[name].asks:
                assert ask.kind != "size" or ask.word not in said or ask.low <= said[ask.word] <= ask.high, (name, said)


if __name__ == "__main__":
    editor_small.run(globals())
