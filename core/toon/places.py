"""
    License information: data/licenses/makehuman_license.txt

    Where the cartoon editor finds what is not in this repository: finished people, their pictures, and the generators, whose newest state may lie beside it
    (this repository is public: people and the measures they were made by stay outside of it). It works without any of them, with whatever GLB it is given.

      TOON_EDITOR   the folder of the editor (default: `editor` in the folder of the pilot, `tools/toon_run.py`). In it may lie `lugares.json`:
                      {"tools": "<folder of the generators>", "people": ["<folder of people to start from>", ...], "own": "<folder of one's own people>"}
                    Such a file beside `toon_editor.py` goes before that one: a copy of the program that is to stay as it was tried has the generators it was tried with.
      TOON_TOOLS    the folder of the generators, before what that file says; else `tools` of this repository
      TOON_PEOPLE   more folders of people to start from, in front of the others (with ; between them on Windows)
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("TOON_EDITOR") or Path(os.environ.get("TOON_OUT") or Path.home() / "Documents/avatares/piloto-makehuman") / "editor")


def told():
    """What `lugares.json` says, that of the folder of the editor and over it that beside the program; nothing if there is none. What is not a whole path is meant from where
    the file lies."""
    said = {}
    for folder in (HOME, ROOT):
        try:
            found = json.loads((folder / "lugares.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        whole = lambda name: os.path.normpath(folder / name)
        said.update({word: [whole(one) for one in value] if isinstance(value, list) else whole(value) for word, value in found.items()})
    return said


def tools():
    """The folder of the generators, in front of the path of Python, so that `import toon_glb` finds the newest."""
    folder = str(Path(os.environ.get("TOON_TOOLS") or told().get("tools") or ROOT / "tools"))
    if folder not in sys.path:
        sys.path.insert(0, folder)
    # Where the generators look up whoever was made out of a phrase (`tools/toon_new.py`).
    named = [name for name in os.environ.get("TOON_NEW", "").split(os.pathsep) if name]
    if str(HOME / "criadas") not in named:
        os.environ["TOON_NEW"] = os.pathsep.join([*named, str(HOME / "criadas")])
    return Path(folder)


def people():
    """The folders with people to start from, those that are there."""
    named = [*os.environ.get("TOON_PEOPLE", "").split(os.pathsep), *told().get("people", ()), HOME / "modelos", HOME / "criadas"]
    return [folder for folder in dict.fromkeys(Path(name) for name in named if str(name)) if folder.is_dir()]


def made():
    """The folder of whoever was made out of a phrase in the editor (`newcomer.py`), made when it is asked for."""
    folder = HOME / "criadas"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def own():
    """The folder of one's own people, made when it is asked for."""
    folder = Path(told().get("own") or HOME / "pessoas")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def glb(name):
    """The file of a finished person: `name` is a path, or the name of one in the folders above, with or without `cast-` before it. None if there is none."""
    if not name:
        return None
    if Path(name).suffix.lower() == ".glb":
        return Path(name) if Path(name).is_file() else None
    for folder in [*people(), Path(told().get("own") or HOME / "pessoas")]:
        for word in (f"{name}.glb", f"{name}/{name}.glb", f"cast-{name}.glb"):
            if (folder / word).is_file():
                return folder / word
    return None
