"""Runs the tests of the fork on this machine, several at a time. Licence: CC0.

    python tools/toon_tests.py test_toon_ test_editor_    the whole round of the cartoon and its editor, in parts side by side: this one command and nothing else
    python tools/toon_tests.py                     every tests/test_*.py
    python tools/toon_tests.py toon eyes           only the ones whose name holds one of these words
    python tools/toon_tests.py --plain             only the ones that need no Blender (about half a minute)

Each test is a plain Python file that fails by raising. The ones that reach `bpy` or `mathutils`, by themselves or through a module of
tools/ or another test they import, run in Blender; the others run on this Python. A machine with 6 GB free cannot take a Blender per core, so the
Blender ones go through the limiter of the PC (`toon_run`) and two at a time here. Each test gets its own process: several set state
on their modules, and one that dies must not take the others with it.

A test that could not try what it is there for says "NOT TRIED: why" (or "skipped test_name: why"), and one that lets through what is known to be bad says "NOT GOOD YET ...". Both
lines are shown here, under the name of the file, and a file with something not tried is not counted among those that passed: silence would look like success.

Files that take minutes are cut into parts (`PARTS`), each a process with every n-th test of the file; the long ones begin first. A part goes on after a test that fails and
names all that did. The windows of the editor need a screen: on a Linux without one all of it runs again under `xvfb-run`.
"""
import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import toon_run

ROOT = toon_run.ROOT
SECONDS = 400
# Who needs longer, on a machine whose cores are all at work: two people are led out of each other round after round, a hug for minutes, five movements with things in the hands are worked out.
LONGER = {"test_toon_pair": 1800, "test_toon_day": 900, "test_toon_relief": 900, "test_toon_map": 900, "test_toon_moods": 900, "test_toon_instead": 1200, "test_toon_instead_more": 900, "test_toon_house": 1500}
# What a test says of itself though it did not fail.
SAID = re.compile(r"\s*(NOT TRIED|NOT GOOD YET|skipped test_)")
BLENDER_ONLY = {"bpy", "mathutils", "bmesh"}
# In how many parts a file runs, longest first. Only for those of this Python whose tests ask nothing of each other.
PARTS = {"test_toon_tops_kinds": 3, "test_toon_hair_short": 2, "test_toon_hair_locks": 2, "test_toon_face": 2, "test_toon_figure": 2, "test_toon_jackets": 2,
         "test_toon_shoes": 2, "test_toon_day": 4, "test_toon_pair": 10, "test_editor_ends": 4, "test_toon_legs": 2, "test_toon_sculpt": 3}
# These take long too, but in one piece (one of them shares its work among several processes by itself): they are not to begin last.
LONG = ("test_toon_body", "test_toon_door", "test_toon_hair_scene", "test_toon_hair_cuts", "test_toon_map", "test_toon_folds")


def imports(path):
    """The modules a file imports at its top, where they are needed for it to load at all (an import inside a function is not)."""
    found = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


def needs_blender(path, seen=None):
    """Whether the file reaches a module only Blender has, by itself or through the modules of tools/ and the other tests it loads."""
    seen = set() if seen is None else seen
    found = imports(path)
    if found & BLENDER_ONLY:
        return True
    for name in found - seen:
        seen.add(name)
        if any(module.exists() and needs_blender(module, seen) for module in (ROOT / "tools" / f"{name}.py", ROOT / "tests" / f"{name}.py")):
            return True
    return False


def run_part(path, part, parts):
    """Every `parts`-th test of a file from the one with the number `part` on, in this process; whether all went well."""
    sys.argv = [str(path)]
    # Who shares work among several processes does not here: the other parts have the other cores.
    os.environ["TOON_PART"] = "1"
    sys.path[:0] = [str(path.parent)]
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = sys.modules[path.stem] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names, bad = [name for name, one in vars(module).items() if name.startswith("test_") and callable(one)], []
    for name in names[part::parts]:
        begun = time.time()
        try:
            getattr(module, name)()
        except Exception:
            bad.append(name)
            traceback.print_exc()
        print(f"{'FAILED' if name in bad else 'ok'} {name} ({time.time() - begun:.1f} s)", flush=True)
    if bad:
        print(f"failed: {', '.join(bad)}", file=sys.stderr, flush=True)
    return not bad


def remarks(words):
    """The lines in which a test says that it did not try something, or let through what is not good yet."""
    return [line.strip() for line in words.splitlines() if SAID.match(line)]


def not_tried(lines):
    return [line for line in lines if not line.startswith("NOT GOOD YET")]


def run(path, blender, part=0, parts=1):
    """One test, or a part of it: (name, seconds, what the process gave back, its last words)."""
    start, seconds = time.time(), LONGER.get(path.stem, SECONDS)
    if blender:
        if not shutil.which(toon_run.BLENDER):
            return path.name, 0.0, 0, f"NOT TRIED: there is no Blender in {toon_run.BLENDER} (TOON_BLENDER names it)"
        code, words = toon_run.run(path, seconds=seconds)
        return path.name, time.time() - start, code, words
    try:
        words = [str(path)] if parts == 1 else [__file__, "--part", str(part), str(parts), str(path)]
        # One thread for each: several run at a time.
        env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **os.environ, "PYTHONUTF8": "1"}
        done = subprocess.run([sys.executable, *words], cwd=ROOT, capture_output=True, timeout=seconds, env=env)
        code, words = done.returncode, (done.stdout + b"\n" + done.stderr).decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        code, words = -1, "out of time"
    return path.name, time.time() - start, code, words


def on_a_screen(tests):
    """Runs all of it again under a made-up screen where there is none and the editor needs one."""
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and any(path.name.startswith("test_editor_") for path in tests) and shutil.which("xvfb-run"):
        sys.exit(subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24", sys.executable, __file__, *sys.argv[1:]]).returncode)


def main():
    if sys.argv[1:2] == ["--part"]:
        sys.exit(not run_part(Path(sys.argv[4]), int(sys.argv[2]), int(sys.argv[3])))
    asked = [word for word in sys.argv[1:] if not word.startswith("--")]
    tests = [path for path in sorted((ROOT / "tests").glob("test_*.py")) if not asked or any(word in path.name for word in asked)]
    kinds = {path: needs_blender(path) for path in tests}
    if "--plain" in sys.argv:
        tests = [path for path in tests if not kinds[path]]
    on_a_screen(tests)
    parts = {path: 1 if kinds[path] else PARTS.get(path.stem, 1) for path in tests}
    first = sorted(tests, key=lambda path: (parts[path] == 1 and path.stem not in LONG, path.name))
    with ThreadPoolExecutor(4) as plain, ThreadPoolExecutor(2) as blender:
        jobs = {path: [(blender if kinds[path] else plain).submit(run, path, kinds[path], part, parts[path]) for part in range(parts[path])] for path in first}
        bad, untried, weak = [], [], []
        for path in tests:
            for number, job in enumerate(jobs[path]):
                name, seconds, code, words = job.result()
                name += f" {number + 1}/{parts[path]}" if parts[path] > 1 else ""
                print(f"{'ok   ' if code == 0 else 'FAIL '} {name:36} {'blender' if kinds[path] else 'python '} {seconds:5.1f} s", flush=True)
                told = remarks(words)
                for line in told:
                    print(f"      {line}", flush=True)
                for some, true in ((bad, code), (untried, not_tried(told)), (weak, len(told) > len(not_tried(told)))):
                    if true and path.name not in some:
                        some.append(path.name)
                if code:
                    print("      " + "\n      ".join(words.strip().splitlines()[-12:]), flush=True)
    good = [path for path in tests if path.name not in bad and path.name not in untried]
    print(f"{len(good)} of {len(tests)} passed" + "".join(f"; {what}: {', '.join(names)}" for what, names in (("failed", bad), ("not tried, or not all of it", untried), ("not good yet in", weak)) if names))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
