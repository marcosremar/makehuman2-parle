#!/usr/bin/env python3
"""
    License information: data/licenses/makehuman_license.txt

    The sheets with both ends of every slider of the face, for the owner, who reads them on a phone: one JPEG for each region, a row a slider with its Portuguese name, and in it the lowest value,
    the middle and the highest one, on our standard woman and then on our standard man. Same light and same camera along a row. What stands in `core/toon/shape.py` is what is shown.

      python tools/toon_face_sheets.py [--only olhos,nariz] [--out docs/cartoon/imagens]

    writes extremos-<region>.jpg (at most 1200 pixels wide and 500 KB) and extremos.json: for each slider its low, middle and high end, the file the row (from 1) and the numbers of its first and last photograph. Each photograph has its number on it (`FIRST`). When the owner has marked what is
    too much, change the ends in the table `ENDS` of `core/toon/shape.py` and run it again; with --only the other rows of the .json stay. Needs Blender (TOON_BLENDER); a few minutes on four kernels.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_face_photo import ROOT, VIEWS, Sitter, numbered, shoot  # noqa: E402
from core.toon import shape  # noqa: E402

REGIONS = {"olhos": ("Olhos", ("eyes",)), "sobrancelhas": ("Sobrancelhas", ("brows",)), "nariz": ("Nariz", ("nose",)), "boca": ("Boca", ("mouth",)),
           "bochechas-maxilar": ("Bochechas, maxilar e queixo", ("face", "jaw")), "cabeca-orelhas": ("Cabeça inteira e orelhas", ("head", "ears"))}
# How each region is seen: (way, how far under the eyes the camera looks, how wide it sees), in eye distances.
CLOSE = {"olhos": (0.05, 2.3), "sobrancelhas": (0.0, 2.4), "nariz": (0.50, 1.9), "boca": (0.95, 1.9), "bochechas-maxilar": (0.55, 3.1), "cabeca-orelhas": (-0.15, 5.1)}
EARS = (0.15, 3.3)
# Rows that say nothing from the front.
SEEN = {word: "three" for word in ("eyes_deep", "brow_bone", "nose_wings", "face_round", "cheekbones_out", "cheekbones_high", "temples", "jaw_corner")}
SEEN |= {word: "side" for word in ("nose_out", "nose_root", "nose_bridge", "nose_tip_up", "mouth_out", "chin_out", "under_chin", "skull_back", "forehead_out", "skull_high", "ears_up", "ears_big")}
SEEN |= {"nostrils": "below"}
# The number of the first photograph of each sheet: then on row by row, six a row. Whoever answers does it with these numbers, so a new slider goes to the end of its sheet and the order stays.
FIRST = {"olhos": 101, "nariz": 201, "boca": 301, "bochechas-maxilar": 401, "cabeca-orelhas": 501, "sobrancelhas": 601}
CELL, GAP, TITLE, NAME = (198, 198), 2, 50, 25
MOST = 500_000


def rows_of(region):
    names = [name for name, one in shape.SLIDERS.items() if one.group in REGIONS[region][1] and one.tab == "face" and not one.side]
    return ["head_big"] + names if region == "cabeca-orelhas" else names


def sheet(region, sitters, ends=None):
    """The picture of a region (rows x columns x 3) and what its rows are: [(slider, low, high)]."""
    rows = [(name, *(ends or {}).get(name, (shape.SLIDERS[name].low, shape.SLIDERS[name].high))) for name in rows_of(region)]
    shots, number = [], {}

    def shot(who, name, value):
        way = SEEN.get(name, "front")
        down, wide = EARS if shape.SLIDERS[name].group == "ears" else CLOSE[region]
        key = who, way, wide, *((name, value) if value else ())
        if key not in number:
            number[key] = len(shots)
            VIEWS["close"] = VIEWS[way][0], down, wide
            one = sitters[who].shot({name: value} if value else {}, {}, "close")
            if way == "side" and region != "cabeca-orelhas":
                one["aim"][1] -= 0.10 * wide * sitters[who].figure.marks.unit
            elif way == "side":
                one["aim"][1] += (0.25 if shape.SLIDERS[name].group == "ears" else 0.45) * sitters[who].figure.marks.unit
            shots.append(one)
        return number[key]

    laid = [[shot(who, name, value) for who in range(2) for value in (low, 0.0, high)] for name, low, high in rows]
    pictures = shoot(shots, CELL, 12)
    wide, tall = 6 * CELL[0] + 5 * GAP, TITLE + len(rows) * (NAME + CELL[1] + GAP)
    page = Image.new("RGB", (wide, tall), (255, 255, 255))
    draw, font = ImageDraw.Draw(page), lambda size, bold=True: ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    draw.text((6, 6), REGIONS[region][0], (20, 24, 30), font(19))
    for column in range(6):
        word = ("Mulher: ", "Homem: ")[column // 3] * (column % 3 == 0) + ("mínimo", "meio", "máximo")[column % 3]
        draw.text((column * (CELL[0] + GAP) + (CELL[0] - draw.textlength(word, font(14, False))) / 2, TITLE - 20), word, (70, 76, 84), font(14, False))
    for row, (name, low, high) in enumerate(rows):
        top = TITLE + row * (NAME + CELL[1] + GAP)
        draw.rectangle((0, top, wide, top + NAME - 1), (32, 38, 48))
        one = shape.SLIDERS[name]
        draw.text((6, top + 3), f"{row + 1}. {one.label['pt']}", (255, 255, 255), font(15))
        words = f"{one.ends['pt'][0]} {low:+.2f}   ·   {one.ends['pt'][1]} {high:+.2f}"
        draw.text((wide - 6 - draw.textlength(words, font(13, False)), top + 5), words, (205, 212, 222), font(13, False))
        for column, which in enumerate(laid[row]):
            page.paste(Image.fromarray(numbered(pictures[which], FIRST[region] + 6 * row + column)), (column * (CELL[0] + GAP), top + NAME))
    return np.array(page), rows


def written(path, image):
    """As a JPEG that is not larger than `MOST`."""
    for quality in range(92, 40, -4):
        data = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        if len(data) <= MOST:
            break
    Path(path).write_bytes(data.tobytes())
    return len(data)


def main(words):
    out, only = ROOT / "docs/cartoon/imagens", list(REGIONS)
    if "--out" in words:
        out = Path(words[words.index("--out") + 1])
    if "--only" in words:
        only = words[words.index("--only") + 1].split(",")
    if wrong := [word for word in only if word not in REGIONS]:
        raise SystemExit(f"no region {', '.join(wrong)}; there are {', '.join(REGIONS)}")
    begun = time.time()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="toon-heads-") as folder:
        from toon_face_people import files
        sitters = [Sitter(path) for path in files(folder, [("female", None), ("male", None)])]
        told = out / "extremos.json"
        kept = json.loads(told.read_text(encoding="utf-8")) if told.exists() else []
        for region in only:
            image, rows = sheet(region, sitters)
            path = out / f"extremos-{region}.jpg"
            size = written(path, image)
            kept = [one for one in kept if one["arquivo"] != path.name]
            kept += [{"controle": name, "nome": shape.SLIDERS[name].label["pt"], "minimo": low, "meio": 0.0, "maximo": high, "arquivo": path.name, "linha": row + 1, "fotos": [FIRST[region] + 6 * row, FIRST[region] + 6 * row + 5]} for row, (name, low, high) in enumerate(rows)]
            print(f"{path.name}: {len(rows)} rows, {image.shape[1]} x {image.shape[0]}, {size / 1000:.0f} KB, {time.time() - begun:.0f} s", flush=True)
        order = [f"extremos-{region}.jpg" for region in REGIONS]
        kept.sort(key=lambda one: (order.index(one["arquivo"]), one["linha"]))
        told.write_text(json.dumps(kept, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
