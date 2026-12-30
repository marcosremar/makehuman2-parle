"""
    License information: data/licenses/makehuman_license.txt

    The bench of the pilot: runs the chain (`toon_pilot`) on Lúcia and Carlos at the same time, photographs what came out, measures it,
    and lays it on a sheet of three rows: the original of MakeHuman, the pilot, the Character Creator one. Run with a Python that has
    numpy and cv2, not in Blender:

      python tools/toon_bench.py                              both characters, every step that is written: about a minute and a half
      python tools/toon_bench.py lucia --steps eyes           one character, one step
      python tools/toon_bench.py --views frente,olhos         only these photographs, for a quicker turn (`toon_photo.VIEWS`)
      python tools/toon_bench.py --measure                    no Blender: measures and lays the sheets from what is already there
      python tools/toon_bench.py --glb FOLDER                 the same bench for characters another tool wrote (FOLDER/cast-lucia.glb)
      --out FOLDER                                            where to write; by default TOON_OUT/<the steps>, "tudo" for all of them

    Two agents at work at the same time need a folder each. In the folder: `cast-<name>.glb`, `<name>-<view>.png`, `folha-<name>.jpg`,
    `medidas.json`, `<name>.log`. The photographs of the two casts are taken once and kept in TOON_OUT/base.

    The Character Creator files are looked at and measured, nothing else: see `toon_glb`.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import toon_glb
import toon_run

PEOPLE = {"lucia": "female", "carlos": "male"}
STEPS = ("body", "marks", "clothes", "eyes", "smile", "skin", "worn", "hair", "own")
# The names of the views on the sheet; `toon_photo.SHEET` is where they are defined, in a module only Blender can load.
SHEET = ("frente", "tresquartos", "perfil", "corpo", "sorriso", "aa", "U", "piscar")
# What to aim at, by sex: a measure of `SAID` and its number. Empty: whoever has targets of their own puts them here.
TARGETS = {"female": {}, "male": {}}
SAID = {"altura": "stature, m", "cabecas": "height in heads", "cabeca_mm": "head, mm", "olho_abre_sobre_rosto": "eye opening / eye to chin", "olho_forma": "eye height / width",
        "olho_area_pct": "eye area, % of the face", "nariz_sai_sobre_entre": "nose out / eye distance", "ombro_sobre_cabeca": "shoulders / head height", "braco_sobre_altura": "arm / stature",
        "cabelo_acima_pele_mm": "hair above the skull, mm", "matiz_rosto": "hue of the face, degrees", "saturacao_rosto": "saturation of the face", "claro_rosto": "lightness of the face (L*)",
        "rugosidade": "roughness of the skin", "olho_piscando_pct": "eye still seen in a blink, %", "boca_aa_mm": "mouth opened by viseme_aa, mm", "triangulos": "triangles", "megabytes": "megabytes"}
CELL, EDGE, HEAD = 440, 34, 30


# ---- the colour of the skin

def weighted_median(values, weights):
    """The median of each column of `values` (n x k), each row counting by its weight."""
    out = []
    for column in np.asarray(values, float).T:
        order = np.argsort(column)
        share = np.cumsum(np.asarray(weights, float)[order])
        out.append(column[order][np.searchsorted(share, share[-1] / 2)])
    return np.array(out)


def hue(colour):
    """The hue of a colour (r, g, b) in degrees, from -180 to 180: 0 red, 30 orange, 60 yellow, -10 a red that leans to pink."""
    r, g, b = (float(value) for value in colour)
    high, low = max(r, g, b), min(r, g, b)
    if high - low < 1e-9:
        return 0.0
    turn = (g - b) / (high - low) if high == r else 2 + (b - r) / (high - low) if high == g else 4 + (r - g) / (high - low)
    return (60 * turn + 180) % 360 - 180


def lightness(colour):
    """L* of an sRGB colour (0..1)."""
    linear = np.where(np.asarray(colour) <= 0.04045, np.asarray(colour) / 12.92, ((np.asarray(colour) + 0.055) / 1.055) ** 2.4)
    y = float(linear @ (0.2126, 0.7152, 0.0722))
    return 116 * np.cbrt(y) - 16 if y > 0.008856 else 903.3 * y


def picture(body, slot):
    """The pixels of a texture slot of a material of a GLB (rows from the top, r g b, 0..1), or None."""
    if not slot:
        return None
    texture = body.doc["textures"][slot["index"]]
    source = texture.get("source")
    if source is None:
        source = next(iter(texture["extensions"].values()))["source"]
    layout = body.doc["bufferViews"][body.doc["images"][source]["bufferView"]]
    start = layout.get("byteOffset", 0)
    found = cv2.imdecode(np.frombuffer(bytes(body.binary[start:start + layout["byteLength"]]), np.uint8), cv2.IMREAD_COLOR)
    return None if found is None else found[:, :, ::-1].astype(np.float32) / 255


def sampled(image, uv):
    """The colour of an image at places of its map (n x 2)."""
    tall, wide = image.shape[:2]
    return image[np.clip((uv[:, 1] % 1 * tall).astype(int), 0, tall - 1), np.clip((uv[:, 0] % 1 * wide).astype(int), 0, wide - 1)]


def skin_look(body):
    """The colour a viewer sees on the front of the face, eyes and lips and shadows outvoted: the median over the skin that looks to
    the front, each triangle by the area it shows. And how rough the material says it is."""
    at = toon_glb.marks(toon_glb.gathered(body.meshes, "skin"), toon_glb.gathered(body.meshes, "eye"))
    colours, areas, rough = [], [], []
    for mesh in body.meshes:
        if mesh.part != "skin" or mesh.uv is None:
            continue
        shader = mesh.material.get("pbrMetallicRoughness", {})
        corner = mesh.points[mesh.triangles]
        middle, cross = corner.mean(axis=1), np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]) / 2
        facing = -cross[:, 1] / np.maximum(np.linalg.norm(cross, axis=1), 1e-15)
        mine = (facing > 0.35) & (np.abs(middle[:, 0] - at.middle[0]) < 0.95 * at.unit) & (middle[:, 2] > at.chin[2] + 0.1 * at.unit) & (middle[:, 2] < at.middle[2] + 0.8 * at.unit) & (middle[:, 1] < at.middle[1] + 0.02)
        image = picture(body, shader.get("baseColorTexture"))
        if image is None or not mine.any():
            continue
        colours.append(sampled(image, mesh.uv[mesh.triangles[mine]].mean(axis=1)) * shader.get("baseColorFactor", (1, 1, 1, 1))[:3])
        areas.append(-cross[mine, 1])
        map_of = picture(body, shader.get("metallicRoughnessTexture"))
        rough.append((shader.get("roughnessFactor", 1.0) * (1 if map_of is None else float(np.median(sampled(map_of, mesh.uv[mesh.triangles[mine]].mean(axis=1))[:, 1]))), areas[-1].sum()))
    colour = weighted_median(np.concatenate(colours), np.concatenate(areas))
    return {"matiz_rosto": hue(colour), "saturacao_rosto": float(1 - colour.min() / max(colour.max(), 1e-9)), "claro_rosto": float(lightness(colour)),
            "rugosidade": sum(value * area for value, area in rough) / sum(area for _, area in rough)}


def measured(path):
    """Every measure of a character, by name."""
    pair = toon_glb.read(path)
    body = toon_glb.character(pair)
    out = {**toon_glb.proportions(body), **toon_glb.moves(path), **skin_look(body), "triangulos": sum(toon_glb.triangles_of(pair[0]).values()), "megabytes": Path(path).stat().st_size / 1e6}
    return {name: float(value) for name, value in out.items()}


def table(sex, before, now, other):
    """The measures as lines: the original, the pilot, the Character Creator one, the target, and how much of the way from the original
    to the target the pilot went."""
    lines = [f"  {'':32}{'MakeHuman':>11}{'pilot':>11}{'CC':>11}{'target':>11}{'way':>8}"]
    for name, words in SAID.items():
        target = TARGETS[sex].get(name)
        way = "" if target is None or abs(target - before[name]) < 1e-9 else f"{round(100 * (now[name] - before[name]) / (target - before[name]))} %"
        shown = [f"{found[name]:11.0f}" if name in ("triangulos", "cabeca_mm") else f"{found[name]:11.3f}" if abs(found[name]) < 10 else f"{found[name]:11.1f}" for found in (before, now, other)]
        lines.append(f"  {words:32}{''.join(shown)}{'' if target is None else target:>11}{way:>8}")
    return lines


# ---- the sheet

def written(image, words, at, size=0.6, dark=(40, 40, 40)):
    cv2.putText(image, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, dark, 1, cv2.LINE_AA)


def sheet(rows, views, path):
    """Lays photographs on a sheet: `rows` is a list of (name of the row, {view: file}). A photograph that is not there stays blank."""
    page = np.full((HEAD + CELL * len(rows), EDGE + CELL * len(views), 3), 235, np.uint8)
    for column, name in enumerate(views):
        written(page, name, (EDGE + column * CELL + 8, 21))
    for row, (name, files) in enumerate(rows):
        label = np.full((EDGE, CELL, 3), 235, np.uint8)
        written(label, name, (12, 23))
        top = HEAD + row * CELL
        page[top:top + CELL, :EDGE] = cv2.rotate(label, cv2.ROTATE_90_COUNTERCLOCKWISE)
        for column, view in enumerate(views):
            file = files.get(view)
            image = cv2.imread(str(file)) if file and Path(file).exists() else None
            if image is not None:
                page[top:top + CELL, EDGE + column * CELL:EDGE + (column + 1) * CELL] = image if image.shape[:2] == (CELL, CELL) else cv2.resize(image, (CELL, CELL), interpolation=cv2.INTER_AREA)
    # cv2 writes no file whose name the Windows of this PC cannot spell in its own code page; numpy does.
    cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(path))


# ---- the runs

def taken(folder, tag, views):
    return {view: Path(folder) / f"{tag}-{view}.png" for view in views}


def base(name, views):
    """Photographs the original and the Character Creator one of a character, the views not taken yet."""
    folder = toon_run.OUT / "base"
    code = 0
    for tag, path in ((f"mh-{name}", toon_run.CAST / f"cast-{name}.glb"), (f"cc-{name}", toon_run.CC / f"cast-{name}.glb")):
        left = [view for view, file in taken(folder, tag, views).items() if not file.exists()]
        if left and path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            code = max(code, toon_run.run(toon_run.ROOT / "tools/toon_photo.py", [folder, "--views", ",".join(left), f"{tag}={path}"], log=folder / f"{tag}.log")[0])
    return code


def pilot(name, asked):
    """Runs the chain on one character and photographs the file it wrote; or only photographs it, with --glb."""
    out, views = asked.out, ["--views", ",".join(asked.views)]
    if asked.glb:
        return toon_run.run(toon_run.ROOT / "tools/toon_photo.py", [out, *views, f"{name}={Path(asked.glb).resolve() / f'cast-{name}.glb'}"], log=out / f"{name}.log")
    words = [toon_run.CAST / f"cast-{name}.glb", out / f"cast-{name}.glb", "--steps", ",".join(asked.steps) or "none", "--photos", out, *views]
    # Under twelve minutes: past that the limiter of this PC takes the run for dead and lets a third one in.
    return toon_run.run(toon_run.ROOT / "tools/toon_pilot.py", words, seconds=700, log=out / f"{name}.log")


def options(words):
    asked = SimpleNamespace(people=[], steps=list(STEPS), views=list(SHEET), out=None, glb=None, measure=False)
    left = list(words)
    while left:
        word = left.pop(0)
        if word == "--steps":
            asked.steps = [name for name in left.pop(0).split(",") if name not in ("", "none")]
        elif word == "--views":
            asked.views = left.pop(0).split(",")
        elif word in ("--out", "--glb"):
            setattr(asked, word[2:], left.pop(0))
        elif word == "--measure":
            asked.measure = True
        elif word in PEOPLE:
            asked.people.append(word)
        else:
            raise SystemExit(f"{word}: neither an option nor one of {', '.join(PEOPLE)}")
    asked.people = asked.people or list(PEOPLE)
    folder = "tudo" if asked.steps == list(STEPS) else "-".join(asked.steps) or "vazia"
    asked.out = (Path(asked.out) if asked.out else toon_run.OUT / (Path(asked.glb).name if asked.glb else folder)).resolve()
    return asked


def main(words):
    asked, start = options(words), time.time()
    asked.out.mkdir(parents=True, exist_ok=True)
    failed = []
    if not asked.measure:
        with ThreadPoolExecutor(2) as pool:
            runs = {name: pool.submit(pilot, name, asked) for name in asked.people}
            bases = [pool.submit(base, name, asked.views) for name in asked.people]
            for name, run in runs.items():
                code, said = run.result()
                told = [line for line in said.splitlines() if line.startswith(("OPEN", "STEP", "SAVED", "CHECK", "PILOT", "  ")) or "Error" in line]
                print(f"== {name}: {'ok' if code == 0 else f'FAILED ({code}), see {asked.out / name}.log'}", *told[-60 if code else 0:], sep="\n", flush=True)
                if code:
                    failed.append(name)
            if any(run.result() for run in bases):
                print("some of the photographs of the two casts failed: see the .log files in", toon_run.OUT / "base")
    kept = asked.out / "medidas.json"
    found = json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else {}
    for name in asked.people:
        mine = (Path(asked.glb) if asked.glb else asked.out) / f"cast-{name}.glb"
        if name in failed or not mine.exists():
            continue
        with ThreadPoolExecutor(3) as pool:
            before, now, other = pool.map(measured, (toon_run.CAST / f"cast-{name}.glb", mine, toon_run.CC / f"cast-{name}.glb"))
        found[name] = {"makehuman": before, "piloto": now, "cc": other, "alvo": TARGETS[PEOPLE[name]]}
        print(f"== {name}", *table(PEOPLE[name], before, now, other), sep="\n")
        path = asked.out / f"folha-{name}.jpg"
        sheet([("MakeHuman 20/11", taken(toon_run.OUT / "base", f"mh-{name}", asked.views)), ("pilot", taken(asked.out, name, asked.views)),
               ("Character Creator", taken(toon_run.OUT / "base", f"cc-{name}", asked.views))], asked.views, path)
        print("  sheet:", path)
    kept.write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(f"BENCH {'FAILED: ' + ', '.join(failed) if failed else 'ok'} in {time.time() - start:.0f} s, {asked.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
