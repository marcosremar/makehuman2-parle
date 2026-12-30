"""The bench of the pilot (`tools/toon_bench.py`): run with `python tests/test_toon_bench.py` (numpy and cv2, no Blender).

What the numbers of the sheet rest on: the colour of a face read off the skin that looks to the front, a hue near red that does not
jump by a whole turn, and lists that are written in two places, here and in the modules only Blender can load, being the same."""
import ast
import math
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import toon_small  # noqa: E402
import toon_bench  # noqa: E402
import toon_glb  # noqa: E402

FOLDER = Path(tempfile.mkdtemp(prefix="toon-bench-"))
TOOLS = Path(toon_bench.__file__).parent


def assigned(module, name):
    """The expression a module gives a name at its top, read and not run."""
    return next(node.value for node in ast.parse((TOOLS / module).read_text(encoding="utf-8")).body if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name)


def test_the_lists_are_the_ones_of_blenders_side():
    assert ast.literal_eval(assigned("toon_pilot.py", "STEPS")) == toon_bench.STEPS
    assert tuple(ast.literal_eval(key) for key in assigned("toon_photo.py", "VIEWS").keys[:8]) == toon_bench.SHEET
    for sex, targets in toon_bench.TARGETS.items():
        assert set(targets) <= set(toon_bench.SAID), f"a target of {sex} that no line shows"


def test_colours():
    assert abs(toon_bench.hue((1, 0, 0))) < 1e-9 and abs(toon_bench.hue((1, 1, 0)) - 60) < 1e-9 and abs(toon_bench.hue((0, 0, 1)) + 120) < 1e-9
    assert -12 < toon_bench.hue((0.8, 0.5, 0.55)) < 0, "a red that leans to pink is a little under none, not 350"
    assert toon_bench.hue((0.5, 0.5, 0.5)) == 0
    assert abs(toon_bench.lightness((1, 1, 1)) - 100) < 1e-6 and toon_bench.lightness((0, 0, 0)) == 0 and abs(toon_bench.lightness((0.4663, 0.4663, 0.4663)) - 50) < 0.1
    assert np.allclose(toon_bench.weighted_median([[1, 5], [2, 6], [9, 0]], [1, 1, 5]), (9, 0)), "the row that weighs most"
    assert np.allclose(toon_bench.weighted_median([[1.0], [2.0], [3.0]], [1, 1, 1]), 2)
    image = np.zeros((4, 4, 3))
    image[1, 2] = 1
    assert np.allclose(toon_bench.sampled(image, np.array([(0.6, 0.3), (1.6, -0.7), (0.1, 0.1)])), [[1] * 3, [1] * 3, [0] * 3]), "u across, v down, and the map goes on past its ends"


def test_the_measures_of_a_character():
    found = toon_bench.measured(toon_small.write(FOLDER / "cast-small.glb"))
    assert abs(found["matiz_rosto"] - toon_bench.hue(toon_small.SKIN)) < 0.7 and abs(found["rugosidade"] - toon_small.ROUGH) < 1e-6, found
    assert abs(found["saturacao_rosto"] - (1 - 120 / 204)) < 0.01 and set(toon_bench.SAID) <= set(found), set(toon_bench.SAID) - set(found)
    assert found["triangulos"] == sum(len(faces) for _, _, _, _, faces, _, _ in toon_small.parts())


def test_the_table():
    before = {name: 1.0 for name in toon_bench.SAID}
    target = toon_bench.TARGETS["female"] = {"cabecas": 6.0, "olho_forma": 0.5}
    line = lambda now, words: next(line for line in toon_bench.table("female", before, now, before) if words in line)
    assert line(before, "height in heads").endswith(" 0 %"), "no step taken is none of the way, and not -0"
    half = {**before, "cabecas": (1 + target["cabecas"]) / 2, "olho_forma": 1 + 2 * (target["olho_forma"] - 1)}
    assert line(half, "height in heads").endswith(" 50 %") and line(half, "eye height").endswith(" 200 %"), "past the target shows too"
    assert "%" not in line(before, "stature, m").replace(", %", ""), "no target, no way to go"


def test_the_sheet():
    colours = {"frente": (0, 0, 255), "perfil": (0, 255, 0)}
    for view, colour in colours.items():
        cv2.imwrite(str(FOLDER / f"a-{view}.png"), np.full((100, 100, 3), colour, np.uint8))
    path = FOLDER / "folha-ação.jpg"
    toon_bench.sheet([("one", toon_bench.taken(FOLDER, "a", colours)), ("two", toon_bench.taken(FOLDER, "b", colours))], list(colours), path)
    page = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR).astype(int)
    cell, edge, head = toon_bench.CELL, toon_bench.EDGE, toon_bench.HEAD
    assert page.shape == (head + 2 * cell, edge + 2 * cell, 3), page.shape
    assert np.abs(page[head + cell // 2, edge + cell // 2] - (0, 0, 255)).max() < 12 and np.abs(page[head + cell // 2, edge + cell + cell // 2] - (0, 255, 0)).max() < 12, "each in its cell, made as large as the cell"
    assert np.abs(page[head + cell + cell // 2, edge + cell // 2] - 235).max() < 6, "a photograph that is not there stays blank"


def test_the_words_it_is_called_with():
    asked = toon_bench.options([])
    assert asked.people == ["lucia", "carlos"] and asked.steps == list(toon_bench.STEPS) and asked.views == list(toon_bench.SHEET) and asked.out.name == "tudo"
    asked = toon_bench.options(["carlos", "--steps", "eyes,hair", "--views", "frente", "--measure"])
    assert (asked.people, asked.steps, asked.views, asked.measure, asked.out.name) == (["carlos"], ["eyes", "hair"], ["frente"], True, "eyes-hair"), "a folder for each set of steps"
    assert toon_bench.options(["--steps", "none"]).out.name == "vazia" and toon_bench.options(["--glb", "x/feitos"]).out.name == "feitos" and toon_bench.options(["--out", str(FOLDER / "aqui")]).out == (FOLDER / "aqui").resolve()
    for words in (["maria"], ["--fast"]):
        try:
            toon_bench.options(words)
        except SystemExit as said:
            assert words[0] in str(said)
        else:
            raise AssertionError(f"{words} went by")


if __name__ == "__main__":
    assert math.isclose(sum(toon_small.SKIN), 474)
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    print("test_toon_bench: ok")
