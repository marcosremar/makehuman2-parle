"""
    License information: data/licenses/makehuman_license.txt

    How the pilot starts Blender on this PC and where its files are: the one place that knows, for the bench and the tests. Every
    default can be changed by a variable of the environment, for another machine:

      TOON_BLENDER   the program
      TOON_SLOT      a command put before every Blender run, that takes the seconds the run may last and then the run itself ("" for
                     none): a PC with 6 GB free takes two Blenders and no third, whoever starts it. By default the bash script
                     whose path is in TOON_OUT/limiter.txt, if that file is there: it belongs to the PC, not to the repository.
      TOON_CAST      the finished characters the pilot starts from (never written)
      TOON_CC        the Character Creator cast, to look at and to measure (never written, never copied from)
      TOON_OUT       where the results go
"""
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path.home()
BLENDER = os.environ.get("TOON_BLENDER", str(HOME / "tools/blender-4.5.16-windows-x64/blender.exe"))
CAST = Path(os.environ.get("TOON_CAST", ROOT.parent / "babylon-cinema/frontend/game/assets/npcs/cast"))
CC = Path(os.environ.get("TOON_CC", ROOT.parent / "babylon-cinema-worktrees/roupa-1.0/frontend/game/assets/npcs/cast"))
OUT = Path(os.environ.get("TOON_OUT", HOME / "Documents/avatares/piloto-makehuman"))
LIMITER = OUT / "limiter.txt"
# How long the limiter may wait for a free slot, and what it gives back when none came: the run did not start, so it is asked for again.
WAITS, NO_SLOT, ASKS = 2400, 75, 3


told = []


def bash():
    """Git's own bash: started from anywhere but Git Bash, the plain name finds the one of WSL, and `timeout` the one of Windows."""
    git = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
    return str(git) if git.exists() else shutil.which("bash") or "bash"


def slot():
    """The command every Blender run goes behind. A limiter that is written down and is not there stops the run: going on without it
    would start one Blender more than the PC has memory for, next to those of whoever else is at work."""
    if "TOON_SLOT" in os.environ:
        return shlex.split(os.environ["TOON_SLOT"])
    if not LIMITER.exists():
        if not told:
            told.append(LIMITER)
            print(f"no limiter in {LIMITER}: Blender runs start at once, however many there are", flush=True)
        return []
    script = Path(LIMITER.read_text(encoding="utf-8").strip())
    if not script.exists():
        raise SystemExit(f"the limiter {script} is gone: write where it is now in {LIMITER}, or set TOON_SLOT to nothing to run without one")
    return [bash(), script.as_posix()]


def command(script, words=(), seconds=400):
    """What runs a script in Blender: no window, no settings of the user's, and a failure that shows in the exit code."""
    before = slot()
    return [*before, *([str(seconds)] if before else []), BLENDER, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1", "-P", str(script), *(["--", *map(str, words)] if words else [])]


def run(script, words=(), seconds=400, log=None):
    """Runs a script in Blender: (exit code, all it said). `log` is a file that keeps what it said."""
    for asked in range(ASKS):
        try:
            # The limiter waits for a slot and then gives the run its `seconds`.
            done = subprocess.run(command(script, words, seconds), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=seconds + WAITS + 60, env={**os.environ, "PYTHONUTF8": "1"})
            code, said = done.returncode, done.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as late:
            code, said = 124, (late.stdout or b"").decode("utf-8", "replace") + "\nout of time"
        said = said.replace("\r\n", "\n")
        if code != NO_SLOT or not slot():
            break
        time.sleep(2)
    if log:
        Path(log).write_text(said, encoding="utf-8")
    return code, said
