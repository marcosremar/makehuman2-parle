"""
    License information: data/licenses/makehuman_license.txt

    What the cartoon editor needs besides when it is opened by a double click (`Editor de cartoon.vbs`, `toon_editor.py --own`). There is no console then: nobody reads what
    is wrong there, and who waits wants to see at once that something happens.

        log(folder)               what the program says goes into a file, for whoever has to find out later what was wrong
        missing(...)              the libraries that are not there; asked before anything is loaded
        tell("...")               one sentence in a small window of the system: works without any library
        only = Only("toon")       somebody presses twice because it takes a while: `only.first` is False for the second one, which brings the window of the first to the front
        Opening()                 the small window that is there until the large one is
"""
import ctypes
import faulthandler
import importlib.util
import os
import sys
from pathlib import Path

TITLE = "Editor de cartoon"
# What has to be there, and by which name it is installed.
NEEDED = {"PySide6": "PySide6-Essentials", "OpenGL": "PyOpenGL", "numpy": "numpy", "scipy": "scipy", "cv2": "opencv-python-headless", "psutil": "psutil"}


def log(folder):
    """Has all that is printed, and every mistake, go into `registro.txt` in that folder; that of the time before is kept beside it. Gives back the file."""
    file = Path(folder) / "registro.txt"
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.is_file():
            os.replace(file, file.with_name("registro-antes.txt"))
        sys.stdout = sys.stderr = open(file, "w", encoding="utf-8", buffering=1)
        faulthandler.enable(sys.stderr)
    except OSError:
        # Another one is open and holds it, or the folder may not be written into: then it is said nowhere, and the program goes on.
        sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")
    return file


def missing(needed=NEEDED):
    """The names under which those libraries are installed that are not there."""
    return [name for word, name in needed.items() if importlib.util.find_spec(word) is None]


def tell(line):
    print(line, flush=True)
    if os.name == "nt":
        # A sign of warning, in front of the other windows.
        ctypes.windll.user32.MessageBoxW(None, line, TITLE, 0x30 | 0x10000)


def own_icon():
    """In the row of open programs it is this one, and not one of many Pythons."""
    if os.name == "nt":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("makehuman2.cartoon")


def wanted_format():
    """What a window has to ask for before it is made: OpenGL 3.3. The samples of a point are in the frames of `Gathering` (`gui/toon/view.py`)."""
    from PySide6.QtGui import QSurfaceFormat
    wanted = QSurfaceFormat()
    wanted.setVersion(3, 3)
    wanted.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    wanted.setDepthBufferSize(24)
    return wanted


class Only:
    """Whether this is the first one of that name that runs. A second one tells the first to come to the front, and ends."""

    def __init__(self, name):
        from PySide6.QtNetwork import QLocalServer, QLocalSocket
        name, self.window, self.server = f"{name}-{os.environ.get('USERNAME') or os.environ.get('USER') or ''}", None, None
        other = QLocalSocket()
        other.connectToServer(name)
        self.first = not other.waitForConnected(400)
        if self.first:
            # What one left behind that ended badly is taken away first.
            QLocalServer.removeServer(name)
            self.server = QLocalServer()
            self.server.newConnection.connect(self._called)
            self.server.listen(name)
        elif os.name == "nt":
            # Only who has just been started by hand may bring a window to the front; it hands that on.
            ctypes.windll.user32.AllowSetForegroundWindow(-1)
        other.disconnectFromServer()

    def _called(self):
        self.server.nextPendingConnection().deleteLater()
        if self.window is not None:
            in_front(self.window)

    def watch(self, window):
        self.window = window

    def close(self):
        """The window is gone: whoever presses now is the first again."""
        if self.server is not None:
            self.server.close()


def in_front(window):
    if window.isMinimized():
        window.showNormal()
    if os.name == "nt":
        # Windows gives the keyboard only to a program one has just used. To lie above the others is allowed to all: as one that is always above them, and then no more.
        place = ctypes.windll.user32.SetWindowPos
        place.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + 4 * [ctypes.c_int] + [ctypes.c_uint]
        for above in (-1, -2):
            place(int(window.winId()), above, 0, 0, 0, 0, 0x13)
    window.raise_()
    window.activateWindow()


def Opening():
    """The small window that says that it is coming. (Made here and not in `widgets.py`: that one takes the libraries along that take the time.)"""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel
    small = QLabel("Abrindo o editor…")
    small.setWindowTitle(TITLE)
    small.setWindowFlags(Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
    small.setAlignment(Qt.AlignmentFlag.AlignCenter)
    small.setStyleSheet('QLabel { background: #171a20; color: #eceef2; font-family: "Segoe UI"; font-size: 17px; border: 1px solid #363d49; }')
    small.resize(320, 110)
    return small


def placed(window, file, wide=1240, high=820):
    """Has a window lie where it lay the last time (`file`), else in the middle of the screen, never larger than that is. Gives back whether there was a last time."""
    from PySide6.QtCore import QByteArray
    try:
        there = window.restoreGeometry(QByteArray.fromBase64(Path(file).read_bytes()))
    except OSError:
        there = False
    if not there:
        free = window.screen().availableGeometry()
        # Over the window there is the bar with its name.
        wide, high = min(wide, free.width() - 20), min(high, free.height() - 50)
        window.setGeometry(free.x() + (free.width() - wide) // 2, free.y() + (free.height() - high) // 2 + 15, wide, high)
    return there


def keep_place(window, file):
    try:
        Path(file).write_bytes(window.saveGeometry().toBase64().data())
    except OSError:
        pass
