"""
    License information: data/licenses/makehuman_license.txt

    The way back: every change of a person's document, one step for each thing somebody did. A slider that is dragged says a hundred values on its way and is one
    step; so is a button that changes many words at once (`change` takes them together).

        history = History(person)
        history.change({"shape.nose_wide": 0.1}, going_on=True)      # and so on while it is dragged
        history.change({"shape.nose_wide": 0.4})                     # let go: one step
        history.undo()                                               # gives back the paths that are different now

    A step holds the words it touched (all of `hair` for `hair.colour`) as they were before and after it, so it goes back to exactly what was said, also where something
    was taken out of a list. A thousand of them are a megabyte or so; the screen works out the rest.
"""
from types import SimpleNamespace

MOST = 1000
GONE = object()  # what was saved can no longer be stepped back to


class History:
    def __init__(self, person, most=MOST):
        self.person, self.most = person, most
        self.done, self.undone = [], []
        self.open, self.saved = False, None

    def change(self, values, title="", going_on=False):
        """Says `values` ({path: value}, in this order) in the document as one step. Gives back the paths of which something else is true now. `going_on` leaves
        the step open: the next change of the same paths goes into it. `title` is what one reads at the arrow back."""
        same, words = self.open and self.done[-1].paths == list(values), dict.fromkeys(path.split(".")[0] for path in values)
        before, changed = {word: self.person.said(word) for word in words}, []
        for path, value in values.items():
            old = self.person.said(path)
            self.person.set(path, value)
            if self.person.said(path) != old:
                changed.append(path)
        if changed:
            after = {word: self.person.said(word) for word in words}
            self.undone.clear()
            if same:
                self.done[-1].after = after
            else:
                self.done.append(SimpleNamespace(title=title, paths=list(values), before=before, after=after))
                if len(self.done) > self.most:
                    del self.done[:-self.most]
                    if self.saved is None:
                        self.saved = GONE
        self.open = going_on and (same or bool(changed))
        if same and not going_on and self.done[-1].before == self.done[-1].after:
            # Dragged there and back again: nothing happened.
            self.done.pop()
        return changed

    def undo(self):
        """One step back: the paths that are different now; nothing if there is none."""
        self.open = False
        if not self.done:
            return []
        step = self.done.pop()
        self.undone.append(step)
        for word, value in step.before.items():
            self.person.set(word, value)
        return list(step.paths)

    def redo(self):
        self.open = False
        if not self.undone:
            return []
        step = self.undone.pop()
        self.done.append(step)
        for word, value in step.after.items():
            self.person.set(word, value)
        return list(step.paths)

    @property
    def next_undo(self):
        """What the step back would take back, as it was told; None if there is nothing to take back."""
        return self.done[-1].title if self.done else None

    @property
    def next_redo(self):
        return self.undone[-1].title if self.undone else None

    def keep(self):
        """The document was written as it is now. What comes next is a step of its own, also where it goes on with the last one: else nobody would be asked about it."""
        self.open = False
        self.saved = self.done[-1] if self.done else None

    @property
    def unsaved(self):
        return (self.done[-1] if self.done else None) is not self.saved
