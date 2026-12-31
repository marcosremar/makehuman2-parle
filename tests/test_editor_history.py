"""The way back (`core/toon/history.py`): run with `python tests/test_editor_history.py`."""
import json
import random
import time

import editor_small  # noqa: F401 - the paths

from core.toon.history import History
from core.toon.person import Person


def test_a_drag_is_one_step():
    history = History(Person({"base": "x"}))
    for value in (0.1, 0.2, 0.3):
        assert history.change({"shape.height": value}, "Altura", going_on=True) == ["shape.height"]
    history.change({"shape.height": 0.4}, "Altura")
    assert len(history.done) == 1 and history.next_undo == "Altura"
    assert history.undo() == ["shape.height"] and history.person.words == {"base": "x"}
    assert history.next_undo is None and history.next_redo == "Altura"
    assert history.redo() == ["shape.height"] and history.person.get("shape.height") == 0.4
    history.change({"shape.height": 0.5}, "Altura")
    assert len(history.done) == 2, "the next drag of the same slider is a step of its own"


def test_there_and_back_is_no_step():
    history = History(Person())
    for value, going_on in ((0.2, True), (0.1, True), (0, True), (0, False)):
        history.change({"shape.height": value}, going_on=going_on)
    assert not history.done and not history.unsaved and history.person.words == {}
    assert history.change({"blush": 0}) == ["blush"], "said for the first time, even if it is nothing"


def test_many_words_at_once():
    history = History(Person({"hair": {"style": "bun"}}))
    history.change({"hair.style": "afro", "hair.tall": 3.0, "outfit.top.kind": "tee"}, "Conjunto")
    assert set(history.undo()) == {"hair.style", "hair.tall", "outfit.top.kind"} and history.person.words == {"hair": {"style": "bun"}}


def test_a_new_change_ends_what_was_undone():
    history = History(Person())
    history.change({"old": True}), history.undo(), history.change({"freckles": 5})
    assert history.redo() == [] and history.person.words == {"freckles": 5}


def test_whether_it_is_saved():
    history = History(Person())
    history.change({"freckles": 1})
    assert history.unsaved
    history.keep()
    assert not history.unsaved
    history.change({"freckles": 2})
    assert history.unsaved
    history.undo()
    assert not history.unsaved, "back at what was saved"


def test_what_is_typed_after_saving_is_not_saved():
    history = History(Person())
    history.change({"name": "Maria"}, going_on=True)
    history.keep()
    history.change({"name": "Maria Clara"}, going_on=True)
    assert history.unsaved and len(history.done) == 2
    history.undo()
    assert history.person.get("name") == "Maria" and not history.unsaved, "back at what was saved"


def test_what_was_saved_and_forgotten_is_not_what_is_there():
    history = History(Person(), most=3)
    for number in range(5):
        history.change({"freckles": number + 1})
    while history.undo():
        pass
    assert history.person.get("freckles") == 2 and history.unsaved


def test_hundreds_of_steps_back_and_forth():
    """At least 200 are asked for. Anything at all is said, and every state comes back as it was."""
    lot, person = random.Random(5), Person({"base": "x", "tattoos": [{"size": 1}]})
    history, states = History(person), [json.dumps(person.words, sort_keys=True)]
    for _ in range(600):
        path = lot.choice(["shape.a", "shape.b", "hair", "hair.colour", "hair.tip", "outfit.top.kind", "tattoos", "tattoos.0", "tattoos.0.size", "blush"])
        value = lot.choice([None, 0, 0.5, [1, 2, 3], {"colour": [1, 2, 3]}, [{"size": 2}, {"size": 3}]])
        if history.change({path: value}):
            states.append(json.dumps(person.words, sort_keys=True))
    began = time.process_time()
    for state in reversed(states[:-1]):
        history.undo()
        assert json.dumps(person.words, sort_keys=True) == state
    for state in states[1:]:
        history.redo()
        assert json.dumps(person.words, sort_keys=True) == state
    assert len(states) > 300 and time.process_time() - began < 2.0


def test_one_taken_out_of_the_middle_comes_back_there():
    history = History(Person({"tattoos": [{"motif": "star"}, {"motif": "heart"}, {"motif": "wave"}]}))
    history.change({"tattoos.1": None})
    assert [one["motif"] for one in history.person.get("tattoos")] == ["star", "wave"]
    assert history.undo() == ["tattoos.1"] and [one["motif"] for one in history.person.get("tattoos")] == ["star", "heart", "wave"]


def test_the_oldest_are_forgotten():
    history = History(Person(), most=10)
    for value in range(1, 31):
        history.change({"freckles": value})
    assert len(history.done) == 10
    while history.undo():
        pass
    assert history.person.get("freckles") == 20


if __name__ == "__main__":
    editor_small.run(globals())
