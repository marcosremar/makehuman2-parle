"""All movements for finished bodies, with one command, whenever the bodies change:

    python tools/toon_all.py OUT NAME.glb [NAME.glb ...] [--game FOLDER] [--part K/N] [--only WORD ...]

Our own movements are worked out for each body and then led out of clothes, skin, things and the other person (`toon_clear`), the partner being the next body of the list.
With `--game`, the movements in FOLDER/NAME.json (as the game lays them on that body) are led out too. One file a movement: OUT/NAME/own/*.json and OUT/NAME/game/*.json, each
{"told": what was in, what still is, how far a hand was led; "clip": the movement, or null when nothing had to change}. The movements in a shop, at a till, over a counter, in the street, at home, in talk, on the way and of the whole body (`toon_shop`, `toon_till`, `toon_day`) are made and checked in the same run, and so are those that two do together (`toon_pair`), each body with the next of the list:
OUT/NAME-NEXT/pair/*.json, {"told": what was measured, "wrong": what is not good, "apart": how far apart they stand, "clips": {NAME: movement, NEXT: movement}}. What is there already is left alone, so a run that was stopped goes on; a new body wants a new OUT.
`--only` takes names of movements, with spaces between them; one that is not there is told and nothing is made."""
import json
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402
import toon_shop  # noqa: E402

KEPT = ("times", "turns", "hips", "props", "partner", "moved", "face", "feet")


def own_moves():
    import toon_daily
    import toon_moves
    return {**toon_moves.MOVES, **{n: f for n, f in toon_daily.DAILY.items() if n not in toon_daily.STOPPED and n not in toon_moves.MOVES}}


def written(path, told, clip):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps({"told": told, "clip": clip}, separators=(",", ":")))


def dressed(glb):
    """A person read, who stands as their clothes let them."""
    worn = clear.Worn.read(str(glb)); worn.body.worn = worn; toon_shop.at_rest(worn.body); return worn


def one_body(out, glb, mate=None, game=None, part=(0, 1), only=()):
    """Everything for one body. Gives {movement: told}."""
    glb = Path(glb); name = glb.stem.split("-")[0]; worn = other = None; rows = {}; wanted = lambda names: [n for n in names if not only or n in only][part[0]::part[1]]
    for n in wanted(sorted(own_moves())):
        path = Path(out) / name / "own" / f"{n}.json"
        if not path.exists():
            worn = worn or dressed(glb); start = time.time(); f = own_moves()[n]; clip = f(worn.body); others = ()
            if "partner" in clip and mate:
                other = other or dressed(mate); p = clip["partner"]; others = clear.beside(other, own_moves()[p["clip"]](other.body), p["at"], p["turn"], len(clip["times"]))
            clip = {k: clip[k] for k in KEPT if k in clip}; clip, told = clear.clear(worn, clip, others=others); told["body in"] = clear.body_in(worn, clip); written(path, {**told, "s": round(time.time() - start, 1)}, clip)
        rows[n] = json.loads(path.read_text())["told"]; print(name, n, json.dumps(rows[n]), flush=True)
    if game:
        clips = json.loads((Path(game) / f"{name}.json").read_text())["clips"]
        for n in wanted(sorted(clips, key=lambda c: clips[c]["times"][-1])):
            path = Path(out) / name / "game" / f"{n}.json"
            if not path.exists():
                worn = worn or dressed(glb); start = time.time(); clip, told = clear.clear(worn, clips[n]); written(path, {**told, "s": round(time.time() - start, 1)}, None if clip is clips[n] else clip)
            rows[n] = json.loads(path.read_text())["told"]; print(name, n, json.dumps(rows[n]), flush=True)
    return rows


def day_moves():
    import toon_day
    import toon_till
    return {**toon_shop.SHOP, **toon_till.TILL, **toon_day.all_moves()}


def kept(name):
    """What is written of a movement that `shop` makes."""
    import toon_walk
    return toon_walk.KEPT if name in toon_walk.WALK else KEPT


def unknown(only, bodies, game=None):
    """The names of `only` that nothing here makes for these bodies."""
    import toon_pair
    there = {*own_moves(), *day_moves(), *(toon_pair.PAIR if len(bodies) > 1 else ())}
    for glb in bodies if game else ():
        there |= set(json.loads((Path(game) / f"{Path(glb).stem.split('-')[0]}.json").read_text())["clips"])
    return [n for n in only if n not in there]


def shop(out, glb, mate=None, part=(0, 1), only=()):
    """The movements in a shop and of a day: each is made to stay out of everything from the start, so nothing is led away, only checked on every picture (`toon_sure`). Gives {movement: what is not good}."""
    import toon_day
    import toon_sure
    day = toon_day.all_moves(); made = day_moves(); name = Path(glb).stem.split("-")[0]; bad = {}; worn = other = None
    for n in [n for n in sorted(made) if not only or n in only][part[0]::part[1]]:
        path = Path(out) / name / "own" / f"{n}.json"
        if not path.exists():
            if worn is None:
                worn = clear.Worn.read(str(glb)); worn.body.worn = worn; toon_shop.at_rest(worn.body)
            clip = made[n](worn.body); pair = None
            if "partner" in clip and mate:
                if other is None:
                    other = clear.Worn.read(str(mate)); other.body.worn = other; toon_shop.at_rest(other.body)
                pair = (other, made[clip["partner"]["clip"]](other.body))
            if n in day:
                told, wrong = toon_day.checked(worn, n, clip)
            else:
                told = toon_sure.sure(worn, clip, pair); wrong = toon_sure.wrong(told)
            clip = toon_day.faced(worn.body, clip)
            written(path, json.loads(json.dumps({**told, "wrong": wrong}, default=lambda o: o.tolist())), json.loads(json.dumps({k: clip[k] for k in kept(n) if k in clip}, default=lambda o: o.tolist())))
        bad[n] = json.loads(path.read_text())["told"]["wrong"]; print(name, n, "; ".join(bad[n]) or "good", flush=True)
    return bad


def together(out, ga, gb, part=(0, 1), only=()):
    """The movements that two do together. Gives {movement: what is not good}."""
    import toon_pair
    a, b = (Path(g).stem.split("-")[0] for g in (ga, gb)); two = None; bad = {}
    for n in [n for n in sorted(toon_pair.PAIR) if not only or n in only][part[0]::part[1]]:
        path = Path(out) / f"{a}-{b}" / "pair" / f"{n}.json"
        if not path.exists():
            if two is None:
                two = [clear.Worn.read(str(g)) for g in (ga, gb)]
                for w in two:
                    w.body.worn = w; toon_shop.at_rest(w.body)
            clips, gap = toon_pair.PAIR[n](*two); told = {**toon_pair.sure(*two, clips, gap), "meet": toon_pair.meeting(*two, clips, gap, n)}
            path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps({"told": told, "wrong": toon_pair.wrong(told), "apart": list(gap), "clips": {w: {k: c[k] for k in toon_pair.KEPT if k in c} for w, c in zip((a, b), clips)}}, separators=(",", ":"), default=lambda o: o.tolist()))
        bad[n] = json.loads(path.read_text())["wrong"]; print(a, b, n, "; ".join(bad[n]) or "good", flush=True)
    return bad


def main(argv):
    game, part, only = None, (0, 1), []
    if "--only" in argv:
        i = argv.index("--only"); only = argv[i + 1:]; argv = argv[:i]
    for word in ("--game", "--part"):
        if word in argv:
            i = argv.index(word); value = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
            if word == "--game":
                game = value
            else:
                part = tuple(map(int, value.split("/")))
    out, *bodies = argv; bad = []; none = unknown(only, bodies, game)
    if none:
        raise SystemExit(f"no such movement for {len(bodies)} {'bodies' if len(bodies) > 1 else 'body'}: {', '.join(none)}")
    for k, glb in enumerate(bodies):
        for n, told in one_body(out, glb, bodies[(k + 1) % len(bodies)], game, part, only).items():
            deep = max(clear.deepest(told["after"]), clear.deepest({"body": told.get("body in", {})}))
            if deep > 1000 * clear.TOLERANCE:
                bad.append((Path(glb).stem, n, deep))
        for n, wrong in shop(out, glb, bodies[(k + 1) % len(bodies)] if len(bodies) > 1 else None, part, only).items():
            if wrong:
                bad.append((Path(glb).stem, n, 0)); print(Path(glb).stem, n, "; ".join(wrong))
    for ga, gb in zip(bodies, bodies[1:] + (bodies[:1] if len(bodies) > 2 else [])):
        for n, wrong in together(out, ga, gb, part, only).items():
            if wrong:
                bad.append((f"{Path(ga).stem}+{Path(gb).stem}", n, 0)); print(Path(ga).stem, Path(gb).stem, n, "; ".join(wrong))
    print(len(bad), "not good (mm still in something):", *(f"{a} {b} {c} mm;" for a, b, c in sorted(bad, key=lambda r: -r[2])))


if __name__ == "__main__":
    main(sys.argv[1:])
