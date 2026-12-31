"""
    License information: data/licenses/makehuman_license.txt

    Somebody new out of a phrase in Portuguese, beside whatever else goes on: what `tools/toon_new.py` does at the command line, for the window.

        one = Newcomer("mulher negra de 28 anos, alta, cabelo black power, vestido amarelo", "Marina")
        one.start()                      # in a thread; `one.stop()` ends it, and what it had started
        one.state                        # "waiting", "running", "done", "failed" or "stopped"
        one.step, one.missed, one.sex    # what it is at (a pair of words); what of the phrase was not understood or cannot be made; None once it is `read`: nobody said, and it is a woman
        one.why, one.result              # of one that failed a sentence; of one that is done the finished GLB

    The finished person lies in `places.made()`: parle-marina-casa.glb with their document, their skin without clothes and a picture, all or nothing of it, and <marina>.json, the entry
    the steps look them up by. Nobody who is there already is ever written over: a second Marina is `marinab` in the files, and still "Marina" where one reads the name.
"""
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback

from core.toon import build, library, places

LOOK, VIEW = "casa", "donobusto"
FIRST = ("Rosto e corpo", "Face and figure")
SAID = {
    "nothing": ("Não entendi essa frase. Tente assim: {example}", "That phrase was not understood. Try it in Portuguese, like this: {example}"),
    "no_blender": ("Para criar alguém é preciso o Blender, e não o achei neste computador.", "To make somebody takes Blender, and it is not on this computer."),
}
EXAMPLE = "mulher negra de 28 anos, alta, cabelo black power, vestido amarelo"


def taken():
    """The names nobody new may have: those of the tables and those of whoever was made before."""
    places.tools()
    import toon_heads
    import toon_new_people
    import toon_people
    return {*toon_people.WORDS, *toon_heads.PEOPLE_AND_TARGETS, *toon_new_people.NEW, *(path.stem for path in places.made().glob("*.json"))}


def key_of(title):
    """A name as the steps want it, small letters and nothing else, that nobody has yet: a second "Marina" is marinab, a third marinac."""
    plain, others, number = re.sub("[^a-z]", "", library.slug(title)) or "pessoa", taken(), 0
    name = plain
    while name in others:
        number, left, ending = number + 1, number + 1, ""
        while left:
            left, letter = divmod(left, 26)
            ending = chr(97 + letter) + ending
        name = plain + ending
    return name


class Newcomer:
    def __init__(self, phrase, title=""):
        self.phrase, self.title = phrase.strip(), title.strip()
        self.state, self.step, self.why, self.result = "waiting", FIRST, "", None
        self.missed, self.sex, self.read, self.log = [], None, False, None
        self.unwanted, self.leash, self.last, self.worker = False, None, [], None

    def start(self):
        self.state = "running"
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def stop(self):
        """Ends it, and waits until nothing of it runs any more."""
        self.unwanted = True
        leash = self.leash
        if leash:
            leash.end()
        if self.worker and self.worker is not threading.current_thread():
            self.worker.join(20)

    def _work(self):
        try:
            self.state = self._made()
        except Exception:  # noqa: BLE001 - whatever it is, the window goes on and says so
            traceback.print_exc()
            self.why = build.SAID["broken"], {"step": self.step}
            self.state = "stopped" if self.unwanted else "failed"

    def _failed(self, sentence, **filled):
        self.why = sentence, filled
        return "stopped" if self.unwanted else "failed"

    def _made(self):
        tools = places.tools()
        import toon_new
        import toon_people
        told = toon_people.describe().read(self.phrase)
        if not (told.form or told.words or told.sex or told.years):
            return self._failed(SAID["nothing"], example=EXAMPLE)
        self.sex, self.read = told.sex, True
        name = key_of(self.title or ("pessoa" if told.sex != "male" else "homem"))
        one, self.missed = toon_new.from_phrase(self.phrase, name)
        one["name"] = self.title or name.capitalize()
        blender = build.blender()
        if blender is None:
            return self._failed(SAID["no_blender"])
        tag, work = f"parle-{name}-{LOOK}", places.made() / "obra" / name
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        (work / f"{name}.json").write_text(json.dumps(one, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (build.OUT / "registros").mkdir(parents=True, exist_ok=True)
        self.log = build.OUT / "registros" / f"{time.strftime('%Y-%m-%d-%H%M%S')}-{name}.txt"
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "TOON_CAST": str(work), "TOON_OUT": str(work / "passos"), "TOON_NEW": os.pathsep.join([str(work), os.environ.get("TOON_NEW", "")]),
               "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"}
        longest, before = build.LONGEST["chain"], build.slot(build.LONGEST["chain"])
        for command, slotted in (([sys.executable, str(tools / "toon_start.py"), str(work), "--only", one["sex"], "--variant", name], False),
                                 ([*before, str(blender), "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1", "-P", str(tools / "toon_pilot.py"), "--",
                                   str(work / f"{tag}.glb"), "--as", tag, "--photos", str(work / "fotos"), "--views", VIEW], bool(before))):
            if self.unwanted:
                return "stopped"
            if slotted:
                self.step = build.STEPS["place"]
            code = build.run(command, env, self._heard, self.log, self._held, longest + (60 if slotted else 0), True, slotted)
            if self.unwanted:
                return "stopped"
            if code:
                sentence = {build.NO_PLACE: "no_place", build.TOO_LONG: "too_long"}.get(code) or ("no_disk" if any("No space left" in line for line in self.last) else "broken")
                return self._failed(build.SAID[sentence], step=self.step)
        self._handed_over(work, name, tag)
        return "done"

    def _handed_over(self, work, name, tag):
        """All of them into the folder of the people; the GLB comes last, for by that one they are there."""
        folder = places.made()
        for path, there in ((work / f"{name}.json", f"{name}.json"), (work / f"{tag}.json", f"{tag}.json"), (work / f"{tag}.bare.npz", f"{tag}.bare.npz"),
                            (work / "fotos" / f"{tag}-{VIEW}.png", f"{tag}.png"), (work / f"{tag}.glb", f"{tag}.glb")):
            if path.is_file() or path.suffix == ".glb":
                build.laid_down(path, folder / there)
        self.result = folder / f"{tag}.glb"
        shutil.rmtree(work, ignore_errors=True)

    def _heard(self, line):
        self.last = [*self.last[-40:], line]
        found = re.match(r"STEP (\w+)$", line)
        if found:
            self.step = build.STEPS.get(build.CHAIN.get(found[1], "skin"), self.step)
        elif line.startswith("SAVED"):
            self.step = build.STEPS["check"]
        elif line.startswith("Blender ") or line.startswith("OPEN "):
            self.step = build.STEPS["blender"]

    def _held(self, leash):
        self.leash = leash
        if leash and self.unwanted:
            leash.end()
