"""
    License information: data/licenses/makehuman_license.txt

    The pieces are made in a process of its own, so that the window never stands still: a head of hair takes seconds, and while it is made one goes on turning the figure
    and dragging sliders. `Helper` is the half of it in the window, `main` the other one.

        helper = Helper(heard)                                       # heard(message) is called with each message as it came, from another thread
        helper.ask(figure, glb, start, person, ["hair", "worn"])     # what is wanted now; what was asked before and is not begun yet is dropped. It never waits
        told = helper.read(message)                                  # in the thread of the window: `Told`, or None if that is about somebody who is not open any more
        helper.close()

    The helper reads the same file and has a `Workshop` of its own, so it knows what was made before. It works on the newest question alone, looks for one after each part, and
    sends each part as soon as it is made. With it comes for which words of the document it was made: whether they still are those of the person only the window knows.

    What both sides have does not go through the pipe (`Shared`): the pieces of the file, which both have read, and the arrays that were sent before and are still there. They
    go as their names. So in the window it is the same object again, and the figure sees that the hair in another colour has the body it had.

    The helper ends as soon as nobody holds the other end of the pipe, also when the window did not end well.
"""
import atexit
import io
import json
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
import time
import traceback
import weakref
from pathlib import Path
from typing import NamedTuple

import numpy as np

from core.toon import workshop
from core.toon.figure import Figure, finished
from core.toon.person import Person

ROOT = Path(__file__).resolve().parents[2]
# What was made before the helper needs only where a later part looks at an earlier one. For the way back the window has its own.
KEPT = 50_000_000


class Question(NamedTuple):
    number: int
    base: tuple                # the file, when it was written, how long it is, and the words of the person as it has them (JSON)
    person: dict
    parts: list                # what is wanted; nothing: have the figure ready
    have: set                  # the numbers of the arrays that are still there in the window


class Told(NamedTuple):
    """One part, or, without a part, that the question of that number is answered."""
    number: int
    part: str = None
    key: tuple = None          # `Workshop.key` of whom it was made for; None: nobody here makes that part
    pieces: list = None        # None: it could not be made,
    wrong: str = None          # and that is why. Without a part: the helper itself is gone
    took: float = 0.0          # milliseconds; 0: it was there already


def send(file, data):
    file.write(struct.pack("<q", len(data)))
    file.write(data)
    file.flush()


def receive(file):
    """The next message; None when there is nobody any more at the other end."""
    try:
        head = file.read(8)
        count = struct.unpack("<q", head)[0] if len(head) == 8 else 0
        data = file.read(count)
    except (OSError, ValueError):
        return None
    return data if count and len(data) == count else None


class Shared:
    """What both sides have, under the same names: ("hair", 0) is the first piece of hair of the file, ("hair", 0, "points") its points, and a number is an array that went
    through the pipe. Those are only known here, not kept: what no piece needs any more is gone, and the window says with each question which are left."""

    def __init__(self, figure):
        self.own = {}
        for part, pieces in figure.own.items():
            for number, piece in enumerate(pieces):
                self.own[part, number] = piece
                self.own.update({(part, number, word): value for word, value in vars(piece).items() if isinstance(value, (np.ndarray, dict))})
        self.names, self.arrays, self.count = {id(value): name for name, value in self.own.items()}, weakref.WeakValueDictionary(), 0

    def number(self, array):
        """Its number, a new one if it had none."""
        number = self.names.get(id(array))
        # (Where another array lay before it may have been given the number of that one.)
        if number is None or self.arrays.get(number) is not array:
            self.count = number = self.count + 1
            self.names[id(array)], self.arrays[number] = number, array
        return number


class Writer(pickle.Pickler):
    """A message for somebody who has the same `shared` and those arrays (`have`)."""

    def __init__(self, shared, have):
        self.file = io.BytesIO()
        super().__init__(self.file, pickle.HIGHEST_PROTOCOL)
        self.shared, self.have, self.fresh = shared, have, {}

    def persistent_id(self, one):
        name = self.shared.names.get(id(one))
        if name in self.shared.own:
            return name
        if isinstance(one, np.ndarray):
            number = self.shared.number(one)
            if number in self.have:
                return number
            self.fresh[number] = one
        return None

    def written(self, message):
        self.dump(message)
        # The numbers of what is new. (The arrays themselves are in the message already.)
        self.dump(dict(self.fresh))
        return self.file.getvalue()


class Reader(pickle.Unpickler):
    def __init__(self, shared, data):
        super().__init__(io.BytesIO(data))
        self.shared = shared

    def persistent_load(self, name):
        return self.shared.own[name] if name in self.shared.own else self.shared.arrays[name]

    def read(self):
        message = self.load()
        self.shared.arrays.update(self.load())
        return message


# ---- in the window

class Helper:
    def __init__(self, heard, command=None):
        self.heard, self.command = heard, command or [sys.executable, "-m", "core.toon.helper"]
        self.figure, self.shared, self.questions, self.keeper = None, None, None, None
        self.number, self.first, self.lent = 0, 1, {}

    def ask(self, figure, glb, start, person, parts=()):
        """`start` is the person as the file has them, `person` as the document has them now."""
        if figure is not self.figure or self.questions is None:
            # Somebody else, or another helper: nothing of what went before is known there.
            self.figure, self.shared, self.first, self.lent = figure, Shared(figure), self.number + 1, {}
        if self.questions is None:
            self.questions = queue.SimpleQueue()
            self.keeper = threading.Thread(target=self._keep, args=(self.questions,), daemon=True)
            self.keeper.start()
            atexit.register(self.close)
        self.number += 1
        # What the helper is told that it is there has to stay till the answer has come.
        self.lent[self.number] = dict(self.shared.arrays)
        path = Path(glb).resolve()
        base = str(path), path.stat().st_mtime_ns, path.stat().st_size, json.dumps(start.words, sort_keys=True)
        self.questions.put(pickle.dumps(Question(self.number, base, person.words, list(parts), set(self.lent[self.number]))))

    def knows(self, figure):
        """Whether it runs and has that figure (or is just reading it)."""
        return self.questions is not None and self.figure is figure

    def read(self, message):
        """What a message says; None if it is an answer to somebody else's question."""
        if not message:
            return Told(self.number, wrong="the process that makes the pieces has ended")
        number = struct.unpack("<q", message[:8])[0]
        if number < self.first:
            return None
        try:
            told = Reader(self.shared, message[8:]).read()
        except Exception:
            # What the two do not understand of each other must not leave the window waiting for ever: another one is started for the next question.
            traceback.print_exc()
            self.close()
            return Told(self.number, wrong="what the process that makes the pieces said was not understood")
        for old in [old for old in self.lent if old < number or old == number and told.part is None]:
            del self.lent[old]
        return told

    def close(self):
        """Has the helper end. It does so at once, whatever it is at."""
        atexit.unregister(self.close)
        questions, self.questions = self.questions, None
        if questions is not None:
            questions.put(None)
            self.keeper.join(3.0)

    def _keep(self, questions):
        """The thread that has the process: it starts it, hands it the questions and closes it. The window waits for none of these."""
        try:
            process = subprocess.Popen(self.command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None if sys.stderr else subprocess.DEVNULL,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
        except OSError:
            traceback.print_exc()
            return self._gone(questions)
        listener = threading.Thread(target=self._listen, args=(process.stdout, questions), daemon=True)
        listener.start()
        try:
            while (question := questions.get()) is not None:
                send(process.stdin, question)
            process.stdin.close()
        except OSError:
            # It is gone; who listens has heard that as well.
            pass
        listener.join()
        process.wait()

    def _listen(self, pipe, questions):
        while (message := receive(pipe)) is not None:
            self._pass_on(message)
        self._gone(questions)

    def _gone(self, questions):
        if self.questions is questions:
            # Nobody told it to end. The next question starts another one.
            self.questions = None
            questions.put(None)
            self._pass_on(b"")

    def _pass_on(self, message):
        try:
            self.heard(message)
        except RuntimeError:
            # The window has just been taken down.
            pass


# ---- in the helper

class Bench:
    """The figure, its workshop, and what both sides have. `say` takes a message, `newer` tells whether there is another question."""

    def __init__(self, say, newer):
        self.say, self.newer, self.base, self.tired = say, newer, None, set()

    def answer(self, question):
        if question.base != self.base:
            # (First the old one goes: two figures at a time are too much for this PC.)
            self.base = self.figure = self.shop = self.shared = None
            self.figure = Figure.read(question.base[0])
            self.shop, self.shared, self.base = workshop.Workshop(self.figure, Person(json.loads(question.base[3]))), Shared(self.figure), question.base
        person = Person(question.person)
        for part in question.parts:
            if part not in self.shop.makers:
                self.tell(Told(question.number, part, wrong=f"no file in core/toon/parts that can be read there makes {part}"), question)
        for part in self.shop.needed(question.parts):
            told = self.made(question.number, part, person)
            if part in question.parts:
                self.tell(told, question)
            if self.newer():
                # It names again what is still missing.
                return
        self.tell(Told(question.number), question)
        self.look_ahead(person)

    def made(self, number, part, person):
        began, key = time.perf_counter(), self.shop.key(part, person)
        try:
            there = self.shop.ready(part, person)
            if not there:
                self.shop.put(part, person, self.shop.make(part, person))
            pieces = [finished(piece, self.figure) for piece in self.figure.pieces if piece.part == part]
            return Told(number, part, key, pieces, took=0.0 if there else 1000 * (time.perf_counter() - began))
        except Exception:  # noqa: BLE001 - somebody else's file: the window says that it could not be made, and shows why where the program was started
            self.figure.back(part)
            self.shop.made.pop(part, None)
            return Told(number, part, key, wrong=traceback.format_exc())

    def tell(self, told, question):
        self.say(struct.pack("<q", question.number) + Writer(self.shared, question.have).written(told))

    def look_ahead(self, person):
        """What somebody will probably want next, as far as the files know it, a step at a time and only while nobody asks anything."""
        for file in {id(file): file for file in self.shop.makers.values()}.values():
            if not hasattr(file, "ahead") or id(file) in self.tired:
                continue
            try:
                for _ in file.ahead(person, self.figure):
                    if self.newer():
                        return
            except Exception:  # noqa: BLE001 - as above; it is only not asked again
                traceback.print_exc()
                self.tired.add(id(file))


def newest(asked):
    """The last question there is; it waits for one."""
    question = asked.get()
    while not asked.empty():
        question = asked.get()
    return pickle.loads(question)


def main():
    pipe, out = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    # Nobody else reads from or writes to these: what a generator prints goes where errors go. And whoever asks Windows what kind of file the standard input is, as some
    # libraries do while they are loaded, would wait till the thread that reads from it has got something.
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    import cv2
    cv2.setNumThreads(1)
    workshop.KEPT, asked = KEPT, queue.SimpleQueue()

    def listen():
        while (question := receive(pipe)) is not None:
            asked.put(question)
        # The window is gone: whatever is being made is of no use to anybody.
        os._exit(0)

    threading.Thread(target=listen, daemon=True).start()
    bench = Bench(lambda message: send(out, message), lambda: not asked.empty())
    while True:
        bench.answer(newest(asked))


if __name__ == "__main__":
    # By the name the window knows it by: what is sent carries the names of the classes it is made of.
    from core.toon import helper
    helper.main()
