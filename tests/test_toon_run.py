"""How the pilot starts Blender and how the tests are run (`tools/toon_run.py`, `tools/toon_tests.py`): run with
`python tests/test_toon_run.py` (no Blender: a small program stands in for it).

The PC takes two Blenders and no third, whoever starts it: a run that goes round the limiter takes the memory of all the others. And
a run the limiter had no slot for did not fail, it did not start."""
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import toon_run  # noqa: E402
import toon_tests  # noqa: E402

FOLDER = Path(tempfile.mkdtemp(prefix="toon-run-"))
os.environ.pop("TOON_SLOT", None)


def test_the_command():
    toon_run.LIMITER = FOLDER / "limiter.txt"
    assert toon_run.slot() == [], "no limiter is written down on this machine"
    assert toon_run.command("a.py")[:1] == [toon_run.BLENDER] and "--" not in toon_run.command("a.py")
    script = FOLDER / "with a space.sh"
    script.write_text("true\n")
    toon_run.LIMITER.write_text(f"{script}\n", encoding="utf-8")
    found = toon_run.command("a.py", ["x y", 3], 60)
    assert found[1:4] == [script.as_posix(), "60", toon_run.BLENDER] and found[-3:] == ["--", "x y", "3"], found
    assert "--factory-startup" in found and found[found.index("--python-exit-code") + 1] == "1", "without it a script that raises ends well"
    script.unlink()
    try:
        toon_run.command("a.py")
    except SystemExit as said:
        assert str(script) in str(said), said
    else:
        raise AssertionError("the limiter is gone and Blender starts without one")
    os.environ["TOON_SLOT"] = ""
    assert toon_run.slot() == [], "none, when it is asked for"
    os.environ["TOON_SLOT"] = "bash 'C:/a b/slot.sh'"
    assert toon_run.slot() == ["bash", "C:/a b/slot.sh"]


def test_a_run_with_no_slot_is_asked_for_again():
    count = FOLDER / "count.json"
    limiter = FOLDER / "limiter.py"
    # No slot twice, then what it was given: here a Python in Blender's place, that says what it was asked.
    limiter.write_text(f"""import json, pathlib, sys
count = pathlib.Path({str(count)!r})
asked = json.loads(count.read_text()) if count.exists() else 0
count.write_text(json.dumps(asked + 1))
if asked < 2:
    print("no slot")
    sys.exit(75)
print("ran", *sys.argv[1:], "acentuação")
sys.exit(3)
""", encoding="utf-8")
    os.environ["TOON_SLOT"] = f"'{Path(sys.executable).as_posix()}' '{limiter.as_posix()}'"
    real, toon_run.time.sleep = toon_run.time.sleep, lambda seconds: None
    try:
        log = FOLDER / "said.log"
        code, said = toon_run.run("a.py", ["b"], 50, log)
        assert code == 3 and "ran 50" in said and "acentuação" in said and said == log.read_text(encoding="utf-8"), (code, said)
        assert json.loads(count.read_text()) == 3, "asked for three times"
        count.write_text(json.dumps(-100))
        assert toon_run.run("a.py")[0] == toon_run.NO_SLOT and json.loads(count.read_text()) == -100 + toon_run.ASKS, "and not for ever"
    finally:
        toon_run.time.sleep = real


def test_which_tests_need_blender():
    tests = toon_run.ROOT / "tests"
    for name, blender in (("test_toon_glb.py", False), ("test_toon_run.py", False), ("test_toon_pilot.py", True), ("test_toon_photo.py", True), ("test_parle_style.py", False), ("test_garment_normals.py", True)):
        assert toon_tests.needs_blender(tests / name) == blender, name
    # By a module of tools/ it imports, and not by one a function of it would.
    probe = FOLDER / "test_probe.py"
    probe.write_text("import toon_pilot\n", encoding="utf-8")
    assert toon_tests.needs_blender(probe)
    probe.write_text("def inside():\n    import bpy\n", encoding="utf-8")
    assert not toon_tests.needs_blender(probe)


def test_what_was_not_tried_is_told():
    told = toon_tests.remarks("ok test_a\n   NOT TRIED: nobody is there\nskipped test_b: no file\nNOT GOOD YET lever 2.2\nSTEP skin is not written yet: skipped\n")
    assert told == ["NOT TRIED: nobody is there", "skipped test_b: no file", "NOT GOOD YET lever 2.2"] and toon_tests.not_tried(told) == told[:2], told
    # The whole way: a test that passes and tried nothing is shown and is not counted.
    folder = FOLDER / "tests"
    folder.mkdir()
    for name, says in (("good", "ok"), ("empty", "   NOT TRIED: nobody is there"), ("weak", "NOT GOOD YET lever 2.2")):
        (folder / f"test_{name}.py").write_text(f"print({says!r})\n", encoding="utf-8")
    real, asked, out = toon_tests.ROOT, sys.argv, io.StringIO()
    toon_tests.ROOT, sys.argv = FOLDER, ["toon_tests.py"]
    try:
        with contextlib.redirect_stdout(out):
            toon_tests.main()
    except SystemExit as said:
        assert said.code == 0
    finally:
        toon_tests.ROOT, sys.argv = real, asked
    assert "      NOT TRIED: nobody is there\n" in out.getvalue(), out.getvalue()
    assert out.getvalue().splitlines()[-1] == "2 of 3 passed; not tried, or not all of it: test_empty.py; not good yet in: test_weak.py", out.getvalue()


def test_no_blender_is_not_a_pass():
    real, toon_run.BLENDER = toon_run.BLENDER, str(FOLDER / "no-blender")
    try:
        name, _, code, words = toon_tests.run(toon_run.ROOT / "tests/test_toon_pilot.py", True)
    finally:
        toon_run.BLENDER = real
    assert code == 0 and toon_tests.not_tried(toon_tests.remarks(words)), words


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    print("test_toon_run: ok")
