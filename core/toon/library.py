"""
    License information: data/licenses/makehuman_license.txt

    The people one can open: those to start from (a folder with <name>.glb and, beside it, <name>.json with what is known of them, <name>.jpg or .png, a picture, and
    <name>.bare.npz, their skin before the clothes, without which they keep what they wear: `Figure.undress`; `core/toon/places.py` knows which folders) and one's own
    (<name>.json and <name>.png). Everything may be missing but the GLB, and the folders too.
"""
import json
import re
import unicodedata
from collections import Counter
from types import SimpleNamespace

from core.toon import places
from core.toon.person import Person

TILES = places.HOME / "miniaturas"
PICTURES = TILES / "pessoas"


def slug(title):
    """A name as a file can have it: "Dona Tião 2" is dona-tiao-2."""
    plain = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub("[^a-z0-9]+", "-", plain.lower()).strip("-") or "pessoa"


def tile(path, value):
    """Where the small picture of a choice lies: of what the person looks like with `value` at `path` of the document (`python toon_editor.py --tiles hair.style` takes them)."""
    said = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return TILES / path / f"{slug(said)[:60]}.png"


def group(name):
    """Where somebody to start from belongs, by the name of the file: the people of Rio, or the cast."""
    return "rio" if re.match("(cast-)?rio-", name) else "cast"


def unfinished(path):
    """Whether somebody to start from still carries what an old file gave them: the JSON beside the GLB says so (`"kept_old": ["hair"]`), and they are not shown before that is made anew."""
    try:
        told = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(told, dict) and bool(told.get("kept_old"))


def entries():
    """Everybody there is: one's own, the newest first, then who was made out of a phrase, the people of Rio, the cast: `name`, `title`, `own`, `group`, `path` (what one opens), `picture` (None: there is
    none yet). Who is not finished is left out (`unfinished`). Of whom there are several looks, the look is said beside the name: "Tião (praia)"."""
    found = []
    for path in sorted(places.own().glob("*.json"), key=lambda path: -path.stat().st_mtime):
        try:
            person = Person.read(path)
        except (OSError, ValueError):
            continue
        picture = path.with_suffix(".png")
        found.append(SimpleNamespace(name=path.stem, title=person.get("name") or path.stem, own=True, group="own", path=path, picture=picture if picture.is_file() else None))
    seen, others = set(), []
    for folder in places.people():
        for path in sorted(folder.glob("*.glb")):
            if path.stem in seen:
                continue
            seen.add(path.stem)
            if unfinished(path):
                continue
            picture = next((one for one in (path.with_suffix(".jpg"), path.with_suffix(".png"), PICTURES / f"{path.stem}.png") if one.is_file()), None)
            others.append(SimpleNamespace(name=path.stem, title=Person.start(path.stem).get("name") or path.stem, own=False, group="made" if folder == places.HOME / "criadas" else group(path.stem), path=path, picture=picture))
    titles = Counter((entry.group, entry.title) for entry in others)
    for entry in others:
        if entry.group == "rio" and titles[entry.group, entry.title] > 1:
            entry.title = f"{entry.title} ({entry.name.rsplit('-', 1)[1]})"
    return found + sorted(others, key=lambda entry: (("made", "rio", "cast").index(entry.group), slug(entry.title), entry.name))


def without_picture():
    """Those to start from of whom there is no picture, or one that is older than they are."""
    return [entry for entry in entries() if not entry.own and (entry.picture is None or entry.picture.stat().st_mtime < entry.path.stat().st_mtime)]


def free_name(title):
    """The name for a new file of one's own that nobody has yet."""
    name, number = slug(title), 1
    while (places.own() / f"{name}.json").exists():
        number += 1
        name = f"{slug(title)}-{number}"
    return name


def save(person, path=None):
    """Writes a person among one's own: into `path`, or into a new file named as they are. Gives back the path; the picture goes beside it, as <name>.png."""
    path = path or places.own() / f"{free_name(person.get('name') or person.get('base'))}.json"
    person.write(path)
    return path


def twice(path):
    """A copy of one of one's own, named "... 2"."""
    person = Person.read(path)
    title = re.sub(r" \d+$", "", person.get("name") or path.stem)
    number = 2
    while (places.own() / f"{slug(f'{title} {number}')}.json").exists():
        number += 1
    person.set("name", f"{title} {number}")
    new = save(person)
    if path.with_suffix(".png").is_file():
        new.with_suffix(".png").write_bytes(path.with_suffix(".png").read_bytes())
    return new


def forget(path):
    """Takes one of one's own out of the library: the files go into the folder `lixo` there, and stay."""
    if path.parent != places.own():
        raise ValueError(f"{path.name} is not one of one's own")
    bin_ = places.own() / "lixo"
    bin_.mkdir(exist_ok=True)
    for one in path.parent.glob(f"{path.stem}.*"):
        if one.stem == path.stem:
            one.replace(bin_ / one.name)
