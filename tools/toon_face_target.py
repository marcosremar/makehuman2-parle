#!/usr/bin/env python3
"""
    License information: data/licenses/makehuman_license.txt

    One of the people of the game on a head of ours, head and shoulders: the head of `toon_heads.TARGETS` as `toon_start` makes and paints it, dressed and with their hair by the steps of
    `toon_pilot` for our own people, photographed by `toon_photo` in the dark studio of the owner. What one sees here is what the player sees.

      python tools/toon_face_target.py larissa --number 81 [--out docs/cartoon/imagens]

    or `larissa --middle --number 281`: only the middle of the face, brows to chin, one file for each of the three pictures (meio-281-larissa-34.jpg).

    writes alvo-<name>.jpg: three quarters, front and side, numbered from --number. Needs Blender (TOON_BLENDER); about two minutes.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_heads  # noqa: E402
import toon_start  # noqa: E402
from toon_face_photo import ROOT, numbered  # noqa: E402
from toon_face_sheets import written  # noqa: E402

VIEWS = ("donobusto", "donofrente", "donolado")


def photographs(name, folder, views=VIEWS):
    """Three pictures of one of the TARGETS through the whole chain of our own people: what the game shows."""
    one = toon_heads.TARGETS[name]
    source = Path(folder) / f"{toon_start.SEXES[one['sex']]}.glb"
    toon_start.written(source, toon_start.made(one["sex"], name))
    done = subprocess.run([os.environ.get("TOON_BLENDER", "blender"), "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1", "-P", str(ROOT / "tools/toon_pilot.py"), "--", str(source),
                           str(Path(folder) / f"{name}.glb"), "--as", one["as"], "--no-export", "--clips", "idle", "--photos", str(folder), "--views", ",".join(views)],
                          capture_output=True, text=True, cwd=ROOT)
    out = [cv2.imread(str(Path(folder) / f"{one['as']}-{view}.png")) for view in views]
    if done.returncode or any(picture is None for picture in out):
        raise SystemExit("\n".join(line for line in (done.stdout + done.stderr).splitlines() if not line.startswith("Fra:"))[-3000:])
    return [picture[:, :, ::-1] for picture in out]


def main(words):
    out, first = ROOT / "docs/cartoon/imagens", 1
    if "--middle" in words:
        # The middle of the face alone, brows to chin, one file for each picture: three quarters, front, side.
        words.remove("--middle")
        first = int(words.pop(words.index("--number") + 1))
        words.remove("--number")
        with tempfile.TemporaryDirectory(prefix="toon-target-") as folder:
            for place, (picture, view) in enumerate(zip(photographs(words[0], folder, ("meio34", "meiofrente", "meiolado")), ("34", "frente", "lado"))):
                picture = numbered(cv2.resize(picture, None, fx=900 / picture.shape[0], fy=900 / picture.shape[0], interpolation=cv2.INTER_CUBIC), first + place)
                print(written(out / f"meio-{first + place}-{words[0]}-{view}.jpg", picture), first + place)
        return
    if "--out" in words:
        out = Path(words.pop(words.index("--out") + 1))
        words.remove("--out")
    if "--number" in words:
        first = int(words.pop(words.index("--number") + 1))
        words.remove("--number")
    if len(words) != 1 or words[0] not in toon_heads.TARGETS:
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory(prefix="toon-target-") as folder:
        sheet = np.concatenate([numbered(picture, first + place) for place, picture in enumerate(photographs(words[0], folder))], axis=1)
        path = out / f"alvo-{words[0]}.jpg"
        print(f"{path}: {sheet.shape[1]} x {sheet.shape[0]}, {written(path, sheet) / 1000:.0f} KB")


if __name__ == "__main__":
    main(sys.argv[1:])
