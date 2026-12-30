#!/usr/bin/env python3
"""
    License information: data/licenses/makehuman_license.txt

    What the faces of the people of the game do: eyes shut, half shut, one shut, the four ways of the gaze, a smile, the mouth open, an "O", anger (`toon_photo.FACES`), each at its full weight, on somebody
    with their hair, their beard and their clothes on, as `toon_start` and the steps of `toon_pilot` make them.

      python tools/toon_face_looks.py larissa rafael --number 6101 [--looks fechados,aberta] [--turn 34] [--out docs/cartoon/imagens] [--keep FOLDER] [--at-once 2]

    writes for each one sheet, rosto-<its first number>.jpg, every photograph with a number of its own; or with `--together` one sheet for each of the looks with all of the people on it, under one number and their names.
    `--turn`: "" from the front, 34 in three quarters, olho one eye from the side. `--keep`: where the bodies and the single photographs (713 x 870) stay, to be looked at large and to be used again. Needs Blender (TOON_BLENDER).
"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_people  # noqa: E402
from toon_face_people import titled  # noqa: E402
from toon_face_photo import ROOT, numbered, tiled  # noqa: E402
from toon_face_sheets import written  # noqa: E402

LOOKS = ("fechados", "pisca", "meio", "esquerda", "direita", "cima", "baixo", "sorriso", "aberta", "o", "bravo")
SAID = {"calmo": "calmo", "fechados": "olhos fechados", "pisca": "pisca um", "meio": "meio fechados", "esquerda": "para a esquerda", "direita": "para a direita", "cima": "para cima", "baixo": "para baixo", "sorriso": "sorriso",
        "aberta": "boca aberta", "o": "O", "bravo": "bravo"}


def photographs(name, looks, folder, turn=""):
    """The pictures of one of the people, look by look (rows x columns x 3); the body and each picture are made only if they are not in `folder` yet: after a change take away what is old."""
    sex, own, tag = toon_people.PEOPLE["rio-" + name]["sex"], Path(folder) / name, f"parle-{name}-trabalho"
    body, views = own / f"{toon_people.START[sex]}.glb", [(f"olho-{look}" if turn == "olho" else f"cara{turn}-{look}") for look in looks]
    own.mkdir(parents=True, exist_ok=True)
    wanted = [view for view in views if not (own / f"{tag}-{view}.png").exists()]
    steps = [] if body.exists() or not wanted else [[sys.executable, str(ROOT / "tools/toon_start.py"), str(own), "--only", sex, "--variant", name]]
    if wanted:
        steps.append([os.environ.get("TOON_BLENDER", "blender"), "-b", "--factory-startup", "-t", "2", "--python-exit-code", "1", "-P", str(ROOT / "tools/toon_pilot.py"), "--", str(body), str(own / "out.glb"), "--as", tag,
                      "--no-export", "--clips", "idle", "--photos", str(own), "--views", ",".join(wanted)])
    for step in steps:
        done = subprocess.run(step, capture_output=True, text=True, cwd=ROOT)
        if done.returncode:
            raise RuntimeError(f"{name}: " + "\n".join(line for line in (done.stdout + done.stderr).splitlines() if not line.startswith("Fra:"))[-2000:])
    return [cv2.imread(str(own / f"{tag}-{view}.png"))[:, :, ::-1] for view in views]


def small(picture, wide):
    return cv2.resize(picture, (wide, round(picture.shape[0] * wide / picture.shape[1])), interpolation=cv2.INTER_AREA)


def main(words):
    told = {"--number": "6101", "--looks": ",".join(LOOKS), "--turn": "", "--out": str(ROOT / "docs/cartoon/imagens"), "--keep": "", "--at-once": "2"}
    for word in told:
        if word in words:
            told[word] = words.pop(words.index(word) + 1)
            words.remove(word)
    together = "--together" in words
    names = [word for word in words if word != "--together"]
    looks, first, out = told["--looks"].split(","), int(told["--number"]), Path(told["--out"])
    if not names or any("rio-" + name not in toon_people.PEOPLE for name in names):
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory(prefix="toon-looks-") as folder, ThreadPoolExecutor(int(told["--at-once"])) as pool:
        made = list(pool.map(lambda name: photographs(name, looks, told["--keep"] or folder, told["--turn"]), names))
    if together:
        for place, look in enumerate(looks):
            sheet = tiled([titled(small(pictures[place], 230), name) for name, pictures in zip(names, made)], 8)
            bar = np.full((70, sheet.shape[1], 3), 255, np.uint8)
            bar[:, :600] = numbered(bar[:, :600], first + place)
            sheet = np.concatenate([bar, sheet])
            print(written(out / f"rosto-{first + place}.jpg", sheet), first + place, look, flush=True)
        return
    for person, (name, pictures) in enumerate(zip(names, made)):
        start = first + person * len(looks)
        cells = [titled(numbered(small(picture, 400), start + place), f"{name}: {SAID[looks[place]]}") for place, picture in enumerate(pictures)]
        print(written(out / f"rosto-{start}.jpg", tiled(cells, 4)), start, name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
