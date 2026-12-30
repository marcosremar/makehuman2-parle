"""
    License information: data/licenses/makehuman_license.txt

    Everybody of `toon_people.WORDS` through the chain and on to numbered sheets.

      python tools/toon_cast.py <folder> [--look trabalho,casa,praia] [--only ana,bruno] [--round 0] [--views donocorpo,donobusto] [--sheets FOLDER] [--name elenco] [--at-once 2] [--singles FOLDER]

    Each is made by `toon_start` in <folder>/<name>-body and by `toon_pilot` in <folder>/<name>-<look>; who breaks is noted with the last lines of what they said and passed over. The number of a photograph is the place in the
    table: 1001 to 1043 whole at work, 3001 at home, 4001 on the beach, 50 more for the bust, 100 more for each round. With --sheets the photographs that are there are laid four across and three down, the name under each; with --lay
    nobody is made anew. With --singles each photograph of a head is laid there by itself as soon as it is taken, with its number: 5101 to 5143 from the front, 5201 to 5243 in three quarters, 1000 more for each round. A sheet of a few (--only) is called by its first number too, with `teste` before it, and lies in <folder>.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_people  # noqa: E402

TOOLS = Path(__file__).resolve().parent
ACROSS, DOWN, WIDE, MOST = 4, 3, 480, 880_000
FIRST = {"trabalho": 1001, "casa": 3001, "praia": 4001}
BUST = 50


def made(name, looks, folder, views):
    """One person through the chain in some looks, all from one body: [(name and look, whether it went well, seconds, what was said last)]."""
    sex, out, body = toon_people.PEOPLE["rio-" + name]["sex"], [], folder / f"{name}-body"
    body.mkdir(parents=True, exist_ok=True)

    def run(step, log):
        with open(log, "w") as said:
            return subprocess.run(step, stdout=said, stderr=subprocess.STDOUT, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"}).returncode

    def last(log):
        return " | ".join([line for line in log.read_text(errors="replace").splitlines() if line.strip() and not line.startswith(("Fra:", "Saved", "Time:", "Blender quit"))][-3:])[-400:]

    began = time.time()
    if run([sys.executable, str(TOOLS / "toon_start.py"), str(body), "--only", sex, "--variant", name], body / "log.txt"):
        return [(f"{name}-{look}", False, time.time() - began, last(body / "log.txt")) for look in looks]
    for look in looks:
        own, tag = folder / f"{name}-{look}", f"parle-{name}-{look}"
        own.mkdir(parents=True, exist_ok=True)
        for old in own.glob("*.png"):
            old.unlink()
        run([os.environ.get("TOON_BLENDER", "blender"), "-b", "--factory-startup", "-t", "2", "--python-exit-code", "1", "-P", str(TOOLS / "toon_pilot.py"), "--", str(body / f"{toon_people.START[sex]}.glb"),
             str(own / "out.glb"), "--as", tag, "--photos", str(own), "--views", ",".join(views), "--no-export", "--clips", "idle"], own / "log.txt")
        there = all((own / f"{tag}-{view}.png").exists() for view in views)
        out.append((f"{name}-{look}", there, time.time() - began, "" if there else last(own / "log.txt")))
        began = time.time()
    return out


HEADS = {"donofrente": (5101, "frente"), "donobusto": (5201, "34")}


def single(folder, out, name, look, view, turn):
    """The photograph of a head by itself, with its number."""
    from PIL import Image

    import toon_numbered

    if view not in HEADS:
        return
    first, word = HEADS[view]
    number = first + 1000 * turn + list(toon_people.WORDS).index(name)
    out.mkdir(parents=True, exist_ok=True)
    toon_numbered.badged(Image.open(folder / f"{name}-{look}" / f"parle-{name}-{look}-{view}.png"), number).save(out / f"rosto43-{number}-{name}-{word}.jpg", quality=85)


def laid(cells, path):
    """A sheet of (photograph, number, name under it)."""
    from PIL import Image, ImageDraw

    import toon_numbered

    first = toon_numbered.badged(Image.open(cells[0][0]), 0)
    high = round(WIDE * first.height / first.width)
    rows = (len(cells) + ACROSS - 1) // ACROSS
    sheet = Image.new("RGB", (WIDE * min(ACROSS, len(cells)), (high + 34) * rows), (18, 20, 26))
    draw, letters = ImageDraw.Draw(sheet), toon_numbered.font(20)
    for number, (photo, badge, name) in enumerate(cells):
        x, y = WIDE * (number % ACROSS), (high + 34) * (number // ACROSS)
        sheet.paste(toon_numbered.badged(Image.open(photo), badge).resize((WIDE, high), Image.LANCZOS), (x, y))
        draw.text((x + 14, y + high + 5), name, font=letters, fill=(226, 228, 232))
    quality = 90
    while True:
        sheet.save(path, quality=quality)
        if path.stat().st_size < MOST or quality < 50:
            return path
        quality -= 4


def main(words):
    def option(name, default):
        if name not in words:
            return default
        at = words.index(name)
        value = words[at + 1]
        del words[at:at + 2]
        return value

    lay = "--lay" in words
    words = [word for word in words if word != "--lay"]
    looks, only, turn = option("--look", "trabalho").split(","), option("--only", ""), int(option("--round", "0"))
    views, sheets = option("--views", "donocorpo,donobusto").split(","), option("--sheets", "")
    singles = option("--singles", "")
    title, at_once, folder = option("--name", "elenco"), int(option("--at-once", "2")), Path(words[0]).resolve()
    everybody = list(toon_people.WORDS)
    names = [name for name in everybody if not only or name in only.split(",")]
    if not lay:
        with ThreadPoolExecutor(at_once) as pool:
            def one(name):
                found = made(name, looks, folder, views)
                for look, (_, there, _, _) in zip(looks, found):
                    for view in views if singles and there else ():
                        single(folder, Path(singles), name, look, view, turn)
                return found

            for found in pool.map(one, names):
                for name, there, seconds, said in found:
                    print(f"{'ok    ' if there else 'BROKEN'} {name} {seconds:.0f} s {said}", flush=True)
    out = Path(sheets) if sheets else folder
    out.mkdir(parents=True, exist_ok=True)
    for look in looks:
        for view in views:
            first = FIRST[look] + 100 * turn + BUST * (view in HEADS)
            cells = [(folder / f"{name}-{look}" / f"parle-{name}-{look}-{view}.png", first + everybody.index(name), name) for name in names]
            cells = [cell for cell in cells if cell[0].exists()]
            for some in (cells[at:at + ACROSS * DOWN] for at in range(0, len(cells), ACROSS * DOWN)):
                print(laid([(photo, badge, toon_people.PEOPLE["rio-" + name]["name"]) for photo, badge, name in some], out / f"{'teste-' if only else ''}{title}-{some[0][1]}.jpg"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
