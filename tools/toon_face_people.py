#!/usr/bin/env python3
"""
    License information: data/licenses/makehuman_license.txt

    The sheets with whole heads for the manager and the owner; those with the ends of the sliders are made by `toon_face_sheets.py`. Every photograph has a number of its own on a yellow badge.

      python tools/toon_face_people.py antes --old FOLDER      rosto-antes-depois.jpg, 21 to 32: the heads as they were (FOLDER with mulher.glb and homem.glb, made by `toon_start.py` of an
                                                               older commit) over the ones of now, three quarters, front and side
      python tools/toon_face_people.py de-novo --old FOLDER    rosto-comparacao-4.jpg: the heads of commit f39b9ef (39 to 44) over the ones of now (45 to 50)
      python tools/toon_face_people.py variantes               rosto-variantes.jpg, 1 to 6: three versions of the woman and three of the man
      python tools/toon_face_people.py seis                    rosto-seis.jpg, 11 to 16: six different people in the style
      python tools/toon_face_people.py expressoes              rosto-expressoes.jpg, 51 and up: what the two standard heads do with their faces

    Each about a minute on four kernels; needs Blender (TOON_BLENDER). `--out FOLDER` for another place than docs/cartoon/imagens.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_face_photo import ROOT, Sitter, numbered, shoot, tiled  # noqa: E402
import toon_heads  # noqa: E402
import toon_start  # noqa: E402
from toon_face_sheets import written  # noqa: E402

LOOKS = ("three", "front", "side")


def _made(task):
    folder, sex, variant = task
    path = Path(folder) / (variant or "padrao") / f"{toon_start.SEXES[sex]}.glb"
    path.parent.mkdir(parents=True, exist_ok=True)
    toon_start.written(path, toon_start.made(sex, variant))
    return path


def files(folder, wanted):
    """The files of some heads, [(sex, variant), ...], four at a time."""
    import multiprocessing
    with multiprocessing.get_context("spawn").Pool(min(4, len(wanted))) as pool:
        return pool.map(_made, [(str(folder), sex, variant) for sex, variant in wanted], chunksize=1)


def titled(picture, words):
    """A dark bar with words over a row of photographs."""
    bar = Image.new("RGB", (picture.shape[1], 30), (32, 38, 48))
    ImageDraw.Draw(bar).text((8, 5), words, (255, 255, 255), ImageFont.truetype("DejaVuSans-Bold.ttf", 17))
    return np.concatenate([np.array(bar), picture])


def rows(shots, names, first, size, columns):
    """A sheet: `columns` photographs a row, numbered from `first`, each row under its name."""
    pictures = [numbered(one, first + place) for place, one in enumerate(shoot(shots, size, 32))]
    return np.concatenate([titled(tiled(pictures[row * columns:(row + 1) * columns], columns), name) for row, name in enumerate(names)])


def again(folder, old):
    """The heads shown last, with the numbers they had there, and the ones of now with new numbers."""
    now = files(folder, [("female", None), ("male", None)])
    shots = [Sitter(path).shot(view=look) for new in now for path in (Path(old) / new.name, new) for look in LOOKS]
    names, first = ("Mulher: a última", "Mulher: agora", "Homem: o último", "Homem: agora"), (39, 45, 42, 48)
    pictures = shoot(shots, (400, 440), 32)
    return np.concatenate([titled(tiled([numbered(pictures[3 * row + one], first[row] + one) for one in range(3)], 3), name) for row, name in enumerate(names)])


def before(folder, old):
    now = files(folder, [("female", None), ("male", None)])
    shots = [Sitter(path).shot(view=look) for new in now for path in (Path(old) / new.name, new) for look in LOOKS]
    return rows(shots, ("Mulher: antes", "Mulher: agora", "Homem: antes", "Homem: agora"), 21, (400, 440), 3)


def variants(folder):
    paths = files(folder, [(sex, variant) for sex in toon_start.SEXES for variant in (None, "redonda", "marcada")])
    pictures = shoot([Sitter(path).shot(view=look) for path in paths for look in ("three", "front")], (400, 440), 32)
    # Both looks at one of them are one photograph with one number.
    pictures = [numbered(np.concatenate(pictures[2 * one:2 * one + 2]), one + 1) for one in range(6)]
    return np.concatenate([titled(np.concatenate(pictures[first:first + 3], axis=1), f"{name}: padrão, redonda, marcada") for first, name in ((0, "Mulher"), (3, "Homem"))])


def sitter_of(name, path):
    """One of `toon_heads.PEOPLE` with the hair and the shirt told there."""
    one = toon_heads.PEOPLE[name]
    return Sitter(path, style=one["hair"], tone=one["hair_tone"], cloth=one["shirt"])


def six(folder):
    people = toon_heads.PEOPLE
    paths = files(folder, [(one["sex"], name) for name, one in people.items()])
    sitters = [sitter_of(name, path) for name, path in zip(people, paths)]
    large, small = shoot([one.shot(view="bust34", span=0.84) for one in sitters], (400, 480), 32), shoot([one.shot(view="bust", span=0.62) for one in sitters], (130, 150), 48)
    out = []
    for number, (picture, face) in enumerate(zip(large, small)):
        # The same person from the front, small in the corner: one photograph, one number.
        picture = np.array(picture)
        picture[-156:, -136:] = 255
        picture[-153:-3, -133:-3] = face
        out.append(numbered(picture, 11 + number))
    return np.concatenate([titled(np.concatenate(out[first:first + 3], axis=1), name) for first, name in ((0, "Mulheres"), (3, "Homens"))])


EXPRESSIONS = (("Olhos fechados", {"eyeBlinkLeft": 1, "eyeBlinkRight": 1}), ("Boca toda aberta", {"jawOpen": 1}), ("Sorriso", {"mouthSmileLeft": 1, "mouthSmileRight": 1}), ("O", {"viseme_O": 1}),
               ("Espanto", {"browInnerUp": 1, "browOuterUpLeft": 1, "browOuterUpRight": 1, "jawOpen": 0.35}), ("Bravo", {"browDownLeft": 1, "browDownRight": 1, "mouthFrownLeft": 0.5, "mouthFrownRight": 0.5}),
               ("Olha para o lado", {"eyeLookOutLeft": 1, "eyeLookInRight": 1}), ("Beijo", {"mouthPucker": 1}))


def expressions(folder):
    shots = [Sitter(path).shot(keys=keys) for path in files(folder, [("female", None), ("male", None)]) for _, keys in EXPRESSIONS]
    names = [f"{who}: " + ", ".join(name.lower() for name, _ in EXPRESSIONS[start:start + 4]) for who in ("Mulher", "Homem") for start in (0, 4)]
    return rows(shots, names, 51, (300, 330), 4)


def main(words):
    out = ROOT / "docs/cartoon/imagens"
    told = {}
    for word in ("--out", "--old"):
        if word in words:
            told[word] = words.pop(words.index(word) + 1)
            words.remove(word)
    out = Path(told.get("--out", out))
    make = {"seis": six, "antes": lambda folder: before(folder, told["--old"]), "de-novo": lambda folder: again(folder, told["--old"]), "variantes": variants, "expressoes": expressions}
    names = {"seis": "rosto-seis", "antes": "rosto-antes-depois", "de-novo": "rosto-comparacao-4", "variantes": "rosto-variantes", "expressoes": "rosto-expressoes"}
    if len(words) != 1 or words[0] not in make or words[0] in ("antes", "de-novo") and "--old" not in told:
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory(prefix="toon-people-") as folder:
        image = make[words[0]](folder)
        path = out / f"{names[words[0]]}.jpg"
        print(f"{path}: {image.shape[1]} x {image.shape[0]}, {written(path, image) / 1000:.0f} KB")


if __name__ == "__main__":
    main(sys.argv[1:])
