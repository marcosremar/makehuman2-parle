"""
    License information: data/licenses/makehuman_license.txt

    The tab from which somebody goes into the game: one button for who is open, a list for many, and in plain words what came out. And the other way: a garment, hair or an
    accessory that was made in another program comes in here (`Outside`).

    All that is done lies in `core/toon/build.py`; here it is shown, four times a second while something is made. Nobody waits for it: who is put into the list stays as they
    were then, and one goes on working, also on the same person. What comes in is read and put on by `core/toon/bring_in.py`.
"""
import time
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QPainter
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from core.toon import bring_in, build, library, places
from gui.toon import widgets
from gui.toon.words import LANGUAGE, say

WORDS = {
    "export_go": ("Gerar arquivo para o jogo", "Make the file for the game"),
    "export_ready": ("Fica pronto em {time}. Pode continuar trabalhando.", "Ready in {time}. You can go on working."),
    "export_blender": ("O Blender vai refazer {what}. Fica pronto em {time}. Pode continuar trabalhando.", "Blender makes {what} anew. Ready in {time}. You can go on working."),
    "export_unknown": ("Ainda não medi quanto demora neste computador. Pode continuar trabalhando.", "How long it takes on this computer was not measured yet. You can go on working."),
    "export_unknown_blender": ("O Blender vai refazer {what}. São alguns minutos: ainda não medi quantos neste computador. Pode continuar trabalhando.",
                               "Blender makes {what} anew. That takes some minutes: how many was not measured on this computer yet. You can go on working."),
    "export_after": ("{note} Antes há {count} na fila.", "{note} There are {count} before."), "export_replaces": ("{file} já está nessa pasta e será trocado.", "{file} is in that folder already and will be replaced."),
    "export_nobody": ("Abra uma pessoa para gerar o arquivo.", "Open somebody to make the file."),
    "export_folder": ("Pasta: {name}", "Folder: {name}"), "export_change": ("Trocar", "Change"), "export_open": ("Abrir", "Open"), "export_pick": ("Onde os arquivos vão ficar", "Where the files will be"),
    "export_light": ("Também versões leves, para multidão", "Light versions too, for crowds"),
    "export_list": ("Fila", "List"), "export_halt": ("Pausar", "Pause"), "export_halt_tip": ("Termina a pessoa de agora e não começa a próxima", "Finishes the one it is at and begins nobody else"),
    "export_on": ("Continuar", "Go on"), "export_clear": ("Limpar", "Clear"), "export_clear_tip": ("Tira da lista quem já terminou. Os arquivos ficam.", "Takes those that are done off the list. The files stay."),
    "export_all_left": ("Faltam {time} para todos.", "{time} left for all."),
    "export_stopped": ("Interrompido", "Stopped"), "export_left": ("{step}: faltam {time}", "{step}: {time} left"), "export_since": ("{step}: há {time}", "{step}: for {time}"),
    "export_stop": ("Parar", "Stop"), "export_up": ("Fazer antes", "Make it earlier"), "export_down": ("Fazer depois", "Make it later"), "export_away": ("Tirar da lista", "Take off the list"),
    "export_again": ("Tentar de novo", "Try again"), "export_log": ("Ver registro", "See the log"), "export_show": ("Ver no boneco", "Show it on the figure"),
    "export_came": ("{mb} MB, {triangles} triângulos\n{clips} animações, {expressions} expressões", "{mb} MB, {triangles} triangles\n{clips} clips, {expressions} expressions"),
    "export_came_light": ("{name}: {mb} MB, {triangles} triângulos", "{name}: {mb} MB, {triangles} triangles"),
    "export_not_light": ("{name} não passou na conferência e não foi entregue.", "{name} did not pass the check and was not handed over."),
    "export_clean": ("A pele não atravessa a roupa nas poses que conferi.", "No skin comes through the clothes in the poses that were looked at."),
    "export_as_before": ("Em algumas poses a pele atravessa a roupa ({part}). O modelo de origem já era assim.", "In some poses skin comes through the clothes ({part}). The model it was started from has that too."),
    "export_worse": ("Em algumas poses a pele atravessa a roupa ({part}), mais que no modelo de origem.", "In some poses skin comes through the clothes ({part}), more than on the model it was started from."),
    "export_done": ("Pronto: {name}", "Done: {name}"), "export_failed": ("Não deu certo: {name}", "It did not work: {name}"), "export_already": ("Já estava pronto, nada mudou.", "It was there already, nothing has changed."),
    "export_many": ("Várias de uma vez", "Many at once"), "export_mine": ("Todas as minhas pessoas ({count})", "All my people ({count})"), "export_files": ("Escolher arquivos", "Choose files"),
    "export_whole_folder": ("Uma pasta inteira", "A whole folder"), "export_drop": ("Também dá para soltar arquivos e pastas aqui.", "Files and folders can be dropped here as well."),
    "export_added": ("{count} na fila", "{count} on the list"), "export_not_people": ("Não são pessoas deste editor: {names}", "Not people of this editor: {names}"),
    "export_kind": ("Pessoas do editor (*.json)", "People of the editor (*.json)"),
    "brought_in": ("Trazer peça de fora", "Bring in a piece from outside"), "brought_choose": ("Escolher arquivo GLB ou OBJ", "Choose a GLB or OBJ file"),
    "brought_about": ("Roupa, cabelo ou acessório feito em outro programa. Também dá para soltar o arquivo aqui.", "A garment, hair or accessory made in another program. The file can be dropped here as well."),
    "brought_files": ("Peças 3D (*.glb *.obj)", "3D pieces (*.glb *.obj)"), "brought_nobody": ("Abra uma pessoa primeiro.", "Open somebody first."),
    "brought_what": ("{name}: o que é?", "{name}: what is it?"), "brought_several": ("{name} tem mais de uma peça. Qual você quer?", "There is more than one piece in {name}. Which do you want?"),
    "brought_on": ("{what} no boneco", "{what} on the figure"), "brought_other": ("É outra coisa", "It is something else"), "brought_off": ("Tirar", "Take off"),
    "brought_size": ("Tamanho", "Size"), "brought_up": ("Altura", "Height"), "brought_forth": ("Para a frente", "Forward"), "brought_turn": ("Girar", "Turn"), "brought_tip": ("Inclinar", "Tilt"),
    "brought_loose": ("Folga", "Room"), "brought_colour": ("Cor", "Colour"), "brought_side": ("Mão", "Hand"), "brought_right": ("Direita", "Right"), "brought_left": ("Esquerda", "Left"),
    "brought_along": ("Ao longo da mão", "Along the hand"),
    "time_moment": ("poucos segundos", "a few seconds"), "time_seconds": ("uns {count} segundos", "about {count} seconds"), "time_minute": ("cerca de 1 minuto", "about a minute"),
    "time_minutes": ("cerca de {count} minutos", "about {count} minutes"), "time_hours": ("cerca de {hours} h {count} min", "about {hours} h {count} min"),
}
widgets.ICONS.setdefault("up", '<path d="M7 14l5-5 5 5"/>')
widgets.ICONS.setdefault("away", '<path d="M7 7l10 10M17 7L7 17"/>')


def about(seconds):
    """A length of time as one says it. What was measured on a PC that does other things as well is never so exact that a single second would mean anything."""
    if seconds < 8:
        return say("time_moment")
    if seconds < 55:
        return say("time_seconds", count=10 * max(round(seconds / 10), 1))
    if seconds < 90:
        return say("time_minute")
    if seconds < 3570:
        return say("time_minutes", count=round(seconds / 60))
    return say("time_hours", hours=round(seconds / 60) // 60, count=round(seconds / 60) % 60)


def number(value):
    """With the marks of the language: 44.783 and 12,1 in Portuguese."""
    text = f"{value:,}"
    return text if LANGUAGE == "en" else text.translate(str.maketrans(",.", ".,"))


def sentence(why):
    """What `build` says of something that did not work: (a word of SAID, what stands in it)."""
    word, filled = why
    return say(tuple(build.SAID[word]), **{name: say(tuple(value)) if isinstance(value, (list, tuple)) else value for name, value in filled.items()})


def skin_line(report):
    """What the report says of skin and cloth: (the words, whether there is something to look at)."""
    now, before = report.get("through") or {}, report.get("before") or {}
    if now.get("cm2", 0) <= build.SEEN_CM2:
        return say("export_clean"), False
    word = "export_as_before" if now["cm2"] <= max(1.1 * before.get("cm2", 0), build.SEEN_CM2) else "export_worse"
    return say(word, part=say(f"part_{now.get('part') or 'top'}")), True


class Bar(QWidget):
    """How far something is. Where nobody can know it, a light goes to and fro and says only that work is being done."""

    def __init__(self):
        super().__init__()
        self.share = 0.0
        self.setFixedHeight(12)

    def show_share(self, share):
        self.share = share
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        groove = QRectF(0, 4, self.width(), 5)
        painter.setBrush(QColor(widgets.LINE))
        painter.drawRoundedRect(groove, 2.5, 2.5)
        painter.setBrush(QColor(widgets.WARM))
        if self.share is None:
            wide, at = groove.width() * 0.22, abs(time.monotonic() / 1.6 % 2 - 1)
            painter.setBrush(QColor(widgets.SOFT))
            painter.drawRoundedRect(QRectF((groove.width() - wide) * at, 4, wide, 5), 2.5, 2.5)
        elif self.share > 0:
            painter.drawRoundedRect(QRectF(0, 4, max(groove.width() * min(self.share, 1.0), 5), 5), 2.5, 2.5)


class Short(QLabel):
    """A line that is cut in the middle when it is too long."""

    def __init__(self, text="", name=None):
        super().__init__()
        self.whole = text
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if name:
            self.setObjectName(name)

    def tell(self, text, tip=None):
        self.whole = text
        self.setToolTip(tip or "")
        self._fit()

    def resizeEvent(self, event):
        self._fit()

    def _fit(self):
        self.setText(self.fontMetrics().elidedText(self.whole, Qt.TextElideMode.ElideMiddle, max(self.width(), 20)))


def wrapped(name="soft"):
    found = QLabel()
    found.setObjectName(name)
    found.setWordWrap(True)
    return found


class Entry(QWidget):
    """One person of the list: their name, what is being done or what came out, and what one can do about it."""

    def __init__(self, page, job):
        super().__init__()
        self.page, self.job, self.state, self.began = page, job, None, None
        inside = QVBoxLayout(self)
        inside.setContentsMargins(0, 4, 0, 4)
        inside.setSpacing(2)
        head = QHBoxLayout()
        head.setSpacing(0)
        self.title = Short(job.title)
        head.addWidget(self.title, 1)
        line, shut = page.line, lambda what: (lambda: (what(), page.show_line()))
        self.knobs = {
            "up": widgets.small("up", shut(lambda: line.move(job, -1)), "export_up"), "down": widgets.small("down", shut(lambda: line.move(job, 1)), "export_down"),
            "again": widgets.small("back", lambda: page.again(job), "export_again"), "stop": widgets.small("stop", shut(lambda: line.stop(job)), "export_stop"),
            "away": widgets.small("away", shut(lambda: line.remove(job)), "export_away")}
        for knob in self.knobs.values():
            head.addWidget(knob)
        inside.addLayout(head)
        self.bar, self.line, self.skin = Bar(), wrapped(), wrapped()
        self.look = widgets.button("export_show", action=lambda: page.show_where(job))
        self.log = widgets.button("export_log", action=lambda: page.open_file(job.log))
        for one in (self.bar, self.line, self.skin):
            inside.addWidget(one)
        self.below = QWidget()
        below = QHBoxLayout(self.below)
        below.setContentsMargins(0, 4, 0, 4)
        for one in (self.look, self.log):
            below.addWidget(one)
        below.addStretch()
        inside.addWidget(self.below)

    def show_job(self, first=False, last=False):
        """Everything of it, whenever something has changed in the list."""
        job, state = self.job, self.job.state
        for name, knob in self.knobs.items():
            knob.setVisible({"up": state == "waiting" and not first, "down": state == "waiting" and not last, "again": state in ("failed", "stopped"), "stop": state == "running",
                             "away": state != "running"}[name])
        self.title.tell(job.title, str(job.result))
        self.bar.setVisible(state == "running")
        skin = skin_line(job.report)[0] if state == "done" and job.report else ""
        self.skin.setText(skin)
        self.skin.setVisible(bool(skin))
        self.log.setVisible(state == "failed" and bool(job.log) and Path(job.log).is_file())
        self.show_look()
        self.line.setObjectName("" if state == "failed" else "soft")
        self.line.setStyleSheet("" if state == "failed" else f"color: {widgets.SOFT};")
        self.line.setText({"waiting": "", "stopped": say("export_stopped"), "failed": sentence(job.why) if job.why else "", "running": "", "done": came_out(job.report) if job.report else ""}[state])
        self.line.setVisible(state != "waiting")
        if state == "running":
            self.show_course()

    def show_look(self):
        """The place where skin comes through can be shown while it is this very person who stands there."""
        job = self.job
        self.look.setVisible(job.state == "done" and bool(job.report) and skin_line(job.report)[1] and self.page.is_open(job))
        self.below.setVisible(not (self.look.isHidden() and self.log.isHidden()))

    def show_course(self):
        """How far it is: called again and again while it is made."""
        job, now = self.job, time.monotonic()
        if job.step != self.state or self.began is None:
            self.state, self.began = job.step, now
        step, left = say(tuple(build.STEPS.get(job.step) or build.STEPS["read"])), job.left
        self.bar.show_share(job.share if left is not None else None)
        self.line.setText(say("export_left", step=step, time=about(left)) if left is not None else say("export_since", step=step, time=about(now - self.began)))


def came_out(report):
    """The finished one, and a line for each light version."""
    lines = [say("export_came", **{name: number(report[name]) for name in ("mb", "triangles", "clips", "expressions")})]
    for name, told in (report.get("light") or {}).items():
        lines.append(say("export_not_light", name=name) if told["wrong"] else say("export_came_light", name=name, **{word: number(told[word]) for word in ("mb", "triangles")}))
    return "\n".join(lines)


THINGS = (".glb", ".obj")
# What one may set of a thing, by the slot it is in: (word of the document, word on the row, from, to, at rest). Lengths are centimetres, turns are degrees.
ON_HEAD = (("size", "brought_size", 0.6, 1.6, 1.0), ("up", "brought_up", -12, 12, 0), ("forth", "brought_forth", -12, 12, 0), ("turn", "brought_turn", -180, 180, 0), ("tip", "brought_tip", -45, 45, 0))
SETS = {**dict.fromkeys(("top", "bottom"), (("size", "brought_size", 0.7, 1.4, 1.0), ("up", "brought_up", -12, 12, 0), ("loose", "brought_loose", 0.0, 3.0, 1.0))),
        "shoes": (("size", "brought_size", 0.7, 1.4, 1.0), ("up", "brought_up", -6, 6, 0)), **dict.fromkeys(("hair", "hat", "glasses"), ON_HEAD),
        "held": (("size", "brought_size", 0.3, 3.0, 1.0), ("up", "brought_along", -30, 30, 0), ("turn", "brought_turn", -180, 180, 0), ("tip", "brought_tip", -90, 90, 0))}
COLOURS = ((245, 245, 242), (35, 36, 40), (120, 122, 128), (200, 38, 44), (235, 140, 40), (240, 200, 60), (52, 140, 80), (40, 90, 190), (110, 70, 160), (230, 130, 165), (110, 70, 45), (205, 180, 145))


class Outside(QWidget, widgets.Group):
    """What was made in another program: a file is chosen, one says what of it is wanted, and what is worn of it can be set. The file is read once and not needed again."""
    path, changed = "brought", False

    def __init__(self, page, fold):
        QWidget.__init__(self)
        inside = QVBoxLayout(self)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.setSpacing(4)
        self._begin(page.editor, inside)
        self.page, self.fold, self.thing = page, fold, None
        self.about = self.note("brought_about")
        self.choose = self.add(widgets.button("brought_choose", action=self.choose_file))
        self.asked = wrapped("")
        self.add(self.asked).hide()
        self.kinds = self.add(QWidget())
        self.kinds.hide()
        self.shelf = QVBoxLayout(self.kinds)
        self.shelf.setContentsMargins(0, 0, 0, 0)
        self.worn = self.row(Worn(self))
        page.editor.awaiting.connect(lambda parts: parts or self.worn.show_notes())

    def choose_file(self):
        path = QFileDialog.getOpenFileName(self.window(), say("brought_choose"), "", say("brought_files"))[0]
        if path:
            self.bring(path)

    def bring(self, path):
        """Reads a file and asks what of it is wanted."""
        self.thing = None
        if self.editor.figure is None:
            return self.ask(say("brought_nobody"), ())
        try:
            self.thing = bring_in.read(path)
        except bring_in.Refused as why:
            return self.ask(outside(why.why), ())
        found = [kind for kind in bring_in.KINDS if any(part.kind == kind for part in self.thing.parts)] or [self.thing.kind]
        found, name = [kind for kind in found if kind], Path(path).name
        if len(found) == 1:
            # Its name says it: it is put on, and who sees that it is something else says so.
            self.put_on(found[0])
            return self.ask(say("brought_what", name=name), bring_in.KINDS)
        self.ask(say("brought_several" if found else "brought_what", name=name), found or bring_in.KINDS)

    def ask(self, words, kinds):
        self.asked.setText(words)
        self.asked.show()
        while self.shelf.count():
            old = self.shelf.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        knobs = [widgets.button(bring_in.KINDS[kind], action=lambda kind=kind: self.put_on(kind)) for kind in kinds]
        if knobs:
            self.shelf.addWidget(widgets.Flow(knobs, 2, 6))
        self.kinds.setVisible(bool(knobs))

    def put_on(self, kind):
        """What of the file is that, in its place on the figure. The same file as something else before: that goes."""
        name = bring_in.keep(self.thing, self.thing.of_kind(kind))
        slot, now = bring_in.SLOT_OF[kind], self.editor.person.get("brought") or {}
        changes = {f"brought.{other}": None for other, told in now.items() if other != slot and told.get("thing") == name}
        self.worn.last = slot
        self.editor.change_all({**changes, f"brought.{slot}": {"thing": name, "kind": kind}}, bring_in.KINDS[kind])

    def show_person(self, person):
        super().show_person(person)
        self.changed = bool(person.get("brought"))


class Worn(QWidget, widgets.Group):
    """The things from outside this person has on: a part for each, with what one may set, and what one has to know of it."""
    path, changed = "brought", False

    def __init__(self, place):
        QWidget.__init__(self)
        inside = QVBoxLayout(self)
        inside.setContentsMargins(0, 4, 0, 0)
        inside.setSpacing(2)
        self._begin(place.editor, inside)
        self.place, self.on, self.last, self.sections, self.notes = place, None, None, [], {}

    # A part tells its page when it opens: that is this list, and what has to be seen of it is seen by the tab.
    def ensureWidgetVisible(self, *where):
        self.place.page.ensureWidgetVisible(*where)

    def show_person(self, person):
        now = {slot: told.get("kind") or slot for slot, told in (person.get("brought") or {}).items() if isinstance(told, dict) and told.get("thing")}
        if now != self.on:
            self.on = now
            self._fill()
        super().show_person(person)
        self.changed = bool(now)
        self.show_notes()

    def _fill(self):
        self.empty()
        self.sections, self.notes = [], {}
        for slot, kind in self.on.items():
            part = self.row(widgets.Section(self, bring_in.KINDS[kind]))
            self.sections.append(part)
            self.notes[slot] = part.add(wrapped())
            for word, label, low, high, rest in SETS[slot]:
                part.slider(f"brought.{slot}.{word}", label, low, high, rest)
            if slot == "held":
                part.choice("brought.held.side", "brought_side", [(None, "brought_right"), ("Left", "brought_left")], columns=2, height=36)
            part.colour(f"brought.{slot}.colour", "brought_colour", COLOURS)
            part.add(widgets.button("brought_off", action=lambda slot=slot: self.editor.change(f"brought.{slot}", None, title="brought_off")))
            if slot == self.last:
                part.open()

    def show_notes(self):
        """What is to be known of each, as soon as it was made."""
        told = bring_in.notes(self.editor.person, self.editor.figure) if self.notes and self.editor.figure else {}
        for slot, line in self.notes.items():
            words = "\n".join(outside(one) for one in told.get(slot, ()))
            line.setText(words)
            line.setVisible(bool(words))


def outside(why):
    """What `bring_in` says of a thing: (a word of SAID, what stands in it)."""
    word, filled = why
    return say(bring_in.SAID[word], **{name: number(value) if isinstance(value, (int, float)) else value for name, value in filled.items()})


class Panel(widgets.Page):
    title, look = "export", "whole"

    def __init__(self, editor, line=None):
        super().__init__(editor)
        self.line, self.entries, self.known, self.seen, self.guess = line or build.Line(), {}, {}, None, None
        self.go = widgets.button("export_go", "first", self.make)
        self.go.setMinimumHeight(44)
        self.add(self.go)
        self.inside.setSpacing(4)
        self.foretold = self.note("")
        self._folder()
        self._light()
        self._list()
        many = self.more("export_many")
        self.mine = many.add(widgets.button("export_mine", action=self.add_mine))
        for word, action in (("export_files", self.add_files), ("export_whole_folder", self.add_folder)):
            many.add(widgets.button(word, action=action))
        many.inside.setSpacing(5)
        many.note("export_drop")
        many.knob.toggled.connect(lambda yes: yes and self.count_mine())
        self.many = many
        self.outside = self.more("brought_in")
        self.outside.row(Outside(self, self.outside))
        self.clock = QTimer(self, interval=250)
        self.clock.timeout.connect(self.tick)
        # Not at every letter of a name that is typed.
        self.soon = QTimer(self, singleShot=True, interval=150)
        self.soon.timeout.connect(self.foretell)
        QCoreApplication.instance().aboutToQuit.connect(self.line.close)
        self.setAcceptDrops(True)
        self.show_line()

    # ---- the parts of it

    def _folder(self):
        place = QWidget()
        row = QHBoxLayout(place)
        row.setContentsMargins(0, 8, 0, 0)
        row.setSpacing(6)
        self.where = Short()
        row.addWidget(self.where, 1)
        row.addWidget(widgets.button("export_change", action=self.choose_folder))
        row.addWidget(widgets.button("export_open", action=lambda: self.open_file(self.folder)))
        self.add(place)

    def _light(self):
        self.light = widgets.Switch()
        self.light.setAccessibleName(say("export_light"))
        self.light.setChecked(bool(build.choices().get("light")))
        self.light.clicked.connect(lambda yes: (build.choices(light=yes), self.foretell()))
        row = QWidget()
        inside = QHBoxLayout(row)
        inside.setContentsMargins(0, 6, 0, 6)
        inside.addWidget(QLabel(say("export_light")), 1)
        inside.addWidget(self.light)
        self.add(row).setVisible(bool(self.lighter()))

    def _list(self):
        self.shelf = QWidget()
        inside = QVBoxLayout(self.shelf)
        inside.setContentsMargins(0, 8, 0, 0)
        inside.setSpacing(0)
        head = QHBoxLayout()
        head.setSpacing(6)
        heading = QLabel(say("export_list"))
        heading.setObjectName("heading")
        self.halt, self.clear = widgets.button("export_halt", action=self.pause), widgets.button("export_clear", action=lambda: (self.line.clear(), self.show_line()), tip="export_clear_tip")
        head.addWidget(heading)
        head.addStretch()
        head.addWidget(self.halt)
        head.addWidget(self.clear)
        inside.addLayout(head)
        self.all_left = wrapped()
        inside.addWidget(self.all_left)
        self.rows_ = QVBoxLayout()
        self.rows_.setSpacing(0)
        inside.addLayout(self.rows_)
        self.add(self.shelf)

    # ---- the one who is open

    @property
    def folder(self):
        return build.chosen_folder()

    def lighter(self):
        """The shares of the triangles that light versions keep, none if this program cannot make them."""
        return (0.5, 0.2) if (build.HERE.parent / "light.py").is_file() else ()

    def wanted(self):
        return self.lighter() if self.light.isChecked() else ()

    def name(self):
        """What the file will be called: as the person is, else as their document is."""
        person = self.editor.person
        return library.slug(person.get("name") or (self.editor.path.stem if self.editor.path else Path(str(person.get("base"))).stem))

    def show_person(self, person):
        super().show_person(person)
        self.soon.start()
        for entry in self.entries.values():
            entry.show_look()

    def foretell(self):
        """What the button will do, and how long that takes, as far as somebody has measured it."""
        folder, person = self.folder, self.editor.person
        self.where.tell(say("export_folder", name=folder.name), str(folder))
        if self.editor.figure is None:
            self.go.setEnabled(False)
            return self.foretold.setText(say("export_nobody"))
        job = build.Job(person, self.name(), folder, self.wanted())
        seconds, plan = job.forecast(self.line.times, self.line.found), job.plan
        self.go.setEnabled(plan.why is None)
        if plan.why:
            return self.foretold.setText(sentence(plan.why))
        blender = plan.chain
        what, here = say(build.names_of(plan.parts)) if blender else "", self.line.running
        if here and seconds is not None and here.left is not None:
            seconds += here.left
        if seconds is None or here and here.left is None:
            note = say("export_unknown_blender", what=what) if blender else say("export_unknown")
        else:
            note = say("export_blender", what=what, time=about(seconds)) if blender else say("export_ready", time=about(seconds))
        if here:
            note = say("export_after", note=note, count=1)
        if job.result.is_file():
            note += "\n" + say("export_replaces", file=job.result.name)
        self.foretold.setText(note)

    def make(self):
        """The button: who is open goes before all who only wait."""
        if self.editor.figure is None:
            return
        self.line.go(self.line.add(self.editor.person, self.name(), self.folder, self.wanted()))
        self.show_line()

    def is_open(self, job):
        return self.editor.figure is not None and job.person.words == self.editor.person.words

    def show_where(self, job):
        """The pose in which most skin comes through, seen from the side where it does."""
        at = job.report["through"]
        if at["clip"] in self.editor.figure.clips:
            self.editor.view.show_pose(at["clip"], at.get("at", 0.0))
            self.editor.view.look("back" if at.get("behind") else "whole")

    def left(self):
        if self.editor.figure is not None and self.editor.figure.clips:
            self.editor.view.show_pose("idle" if "idle" in self.editor.figure.clips else self.editor.figure.clips[0], 0.0)

    # ---- the list

    def show_line(self):
        """The list as it is now. A row stays the same one as long as its person is in it, so nothing jumps under the hand."""
        jobs = list(self.line.jobs)
        self.seen = self.line.changes
        for job in [job for job in self.entries if job not in jobs]:
            entry = self.entries.pop(job)
            self.rows_.removeWidget(entry)
            entry.hide()
            entry.deleteLater()
        waiting = [job for job in jobs if job.state == "waiting"]
        # Who is being made stands above, then who waits, then who is done, the last one first.
        order = [*(job for job in jobs if job.state == "running"), *waiting, *(job for job in reversed(jobs) if job.state not in ("running", "waiting"))]
        for place, job in enumerate(order):
            if job not in self.entries:
                self.entries[job] = Entry(self, job)
            if self.rows_.indexOf(self.entries[job]) != place:
                self.rows_.removeWidget(self.entries[job])
                self.rows_.insertWidget(place, self.entries[job])
            self.entries[job].show_job(waiting[:1] == [job], waiting[-1:] == [job])
            self.entries[job].show()
        for job in jobs:
            if self.known.get(job) in ("waiting", "running") and job.state in ("done", "failed"):
                self.editor.said.emit(say(f"export_{job.state}", name=job.title))
        self.known = {job: job.state for job in jobs}
        self.shelf.setVisible(bool(jobs))
        busy = bool(self.line.running)
        self.halt.setVisible(bool(waiting) and (len(waiting) > 1 or busy or not self.line.going))
        self.halt.setText(say("export_halt" if self.line.going else "export_on"))
        self.halt.setToolTip(say("export_halt_tip") if self.line.going else "")
        self.clear.setVisible(any(job.state in ("done", "failed", "stopped") for job in jobs))
        self.show_left()
        if busy or self.line.worker:
            self.clock.start()
        self.soon.start()

    def show_left(self):
        """How long all of them take, if there is more than the one whose bar says it."""
        left = self.line.left() if self.line.going and self.line.waiting else None
        self.all_left.setText(say("export_all_left", time=about(left)) if left else "")
        self.all_left.setVisible(bool(left))

    def tick(self):
        if self.line.changes != self.seen:
            self.show_line()
        running = self.line.running
        if running in self.entries:
            self.entries[running].show_course()
            self.show_left()
        elif not self.line.worker:
            self.clock.stop()

    def pause(self):
        self.line.halt() if self.line.going else self.line.go()
        self.show_line()

    def again(self, job):
        self.line.go(self.line.again(job))
        self.show_line()

    # ---- many at once

    def count_mine(self):
        found = [entry.path for entry in library.entries() if entry.own]
        self.mine.setText(say("export_mine", count=len(found)))
        self.mine.setVisible(bool(found))
        return found

    def add_mine(self):
        self.add_paths(self.count_mine())

    def add_files(self):
        self.add_paths(QFileDialog.getOpenFileNames(self.window(), say("export_files"), str(places.own()), say("export_kind"))[0])

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self.window(), say("export_whole_folder"), str(places.own()))
        self.add_paths([folder] if folder else [])

    def add_paths(self, paths):
        """Puts these people (files, folders of files) at the end of the list and begins."""
        if not paths:
            return
        count, wrong = self.line.add_files(paths, self.folder, self.wanted())
        if count:
            self.line.go()
        self.editor.said.emit(say("export_added", count=count) if not wrong else say("export_not_people", names=", ".join(wrong[:3]) + ("…" if len(wrong) > 3 else "")))
        self.show_line()

    def dragEnterEvent(self, event):
        if self.dropped(event):
            event.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event):
        event.acceptProposedAction()
        paths = self.dropped(event)
        things = [path for path in paths if path.suffix.lower() in THINGS]
        self.add_paths([path for path in paths if path not in things])
        if things:
            self.outside.open()
            self.outside.rows[0].bring(things[0])

    @staticmethod
    def dropped(event):
        """What of it could be people, or a piece from outside."""
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        return [path for path in paths if path.is_dir() or path.suffix.lower() in (".json", *THINGS)]

    # ---- the folder

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self.window(), say("export_pick"), str(self.folder))
        if not folder:
            return
        try:
            build.chosen_folder(folder)
        except ValueError as project:
            self.editor.said.emit(sentence(("project", {"folder": Path(folder).name, "project": project})))
        self.foretell()

    def open_file(self, path):
        """A folder or a log, in the program this PC has for it."""
        if path and Path(path) == self.folder:
            Path(path).mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
