"""What the tests of the cartoon editor (`test_editor_*`) share; not a test itself: a folder of their own in the place of the owner's, with the small person of
`toon_small.py` in it to start from. So they need nothing private, and leave nothing behind among one's own people."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = Path(tempfile.mkdtemp(prefix="toon-editor-"))
os.environ.update(TOON_EDITOR=str(FOLDER), TOON_LANGUAGE="pt")
# (Who says another folder of generators, as `TOON_TOOLS=... python tests/test_editor_view.py`, holds the editor against those.)
os.environ.setdefault("TOON_TOOLS", str(ROOT / "tools"))
os.environ.pop("TOON_PEOPLE", None)
for word in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(word, "1")
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import toon_small  # noqa: E402

(FOLDER / "modelos").mkdir()
GLB = Path(toon_small.write(FOLDER / "modelos" / "cast-ana.glb"))


def run(found):
    """Every `test_...` of a file, in its order."""
    for name, test in list(found.items()):
        if name.startswith("test_"):
            test()
            print("ok", name[5:], flush=True)


def application():
    """A Qt application whose windows do not appear."""
    import faulthandler
    # A card that hangs must not hold up whoever waits for this. (On a PC that is busy a library alone may take two minutes to come.)
    faulthandler.dump_traceback_later(420, exit=True)
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication
    from gui.toon.view import wanted_format
    QSurfaceFormat.setDefaultFormat(wanted_format())
    return QApplication.instance() or QApplication(sys.argv[:1])


def hidden(widget, width=640, height=480):
    from PySide6.QtCore import Qt
    widget.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    widget.resize(width, height)
    widget.show()
    return widget
