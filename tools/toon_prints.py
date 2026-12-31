"""
    License information: data/licenses/makehuman_license.txt

    What is printed on a cloth or sewn on it, for the clothes step (`toon_clothes`): small pictures drawn by rule, on the library `toon_tailor`. Numpy alone.

    A picture is a list of (shape, colour), the lowest first. A shape is a function of (u, v), to the right and up from its middle in shares of the height of the
    picture: how far outside of the shape that place is, less than nothing inside. `printed` lays pictures in rows all over the pieces of a garment and `badge`
    sews one on, both upright and level on who stands with the arms down. A new print is a shape or two here and one line in the painter of a garment.
"""
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_tailor import bent, closest, cover, dot, eased, larger, levelled, lifted, mixed, spread, stands_at, unit  # noqa: E402


# ---- a piece on its map

def cells_of(grid):
    """The faces of a grid as numbers of its cells (q x 4), only those that are cloth."""
    cell = np.arange(grid.size).reshape(grid.shape)
    faces = np.stack([cell[:-1, :-1], cell[:-1, 1:], cell[1:, 1:], cell[1:, :-1]], axis=-1).reshape(-1, 4)
    return faces[(grid.ravel()[faces] >= 0).all(axis=1)]


def rim_of(piece):
    """The outline of a piece on the map as its sides (k x 2 x 2, metres): the threads that only one face lies at."""
    faces = cells_of(piece.grid)
    sides = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 3]], faces[:, [3, 0]]]), axis=1)
    found, seen = np.unique(sides, axis=0, return_counts=True)
    return piece.uv.reshape(-1, 2)[found[seen == 1]]


def within(rim, points):
    """How far inside an outline (its sides, k x 2 x 2) points (n x 2) lie; less than nothing outside of it."""
    one, side = rim[:, 0], rim[:, 1] - rim[:, 0]
    gap = points[:, None] - one[None]
    t = np.clip(dot(gap, side[None]) / np.maximum(dot(side, side), 1e-12), 0, 1)
    far = np.linalg.norm(gap - t[..., None] * side[None], axis=2).min(axis=1)
    # From inside, a line to the right meets the outline an odd number of times.
    between = (rim[None, :, 0, 1] > points[:, None, 1]) != (rim[None, :, 1, 1] > points[:, None, 1])
    meets = one[None, :, 0] + gap[..., 1] / np.where(np.abs(side[:, 1]) < 1e-12, 1e-12, side[:, 1])[None] * side[None, :, 0]
    return np.where((between & (meets > points[:, None, 0])).sum(axis=1) % 2 == 1, far, -far)


def upon(cloth, name, points):
    """Of points of the map (n x 2, metres) of a piece: the numbers of the three places of the face each lies in, and the shares of those (both n x 3)."""
    piece = cloth.pieces[name]
    faces = cells_of(piece.grid)
    faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
    flat = np.pad(np.nan_to_num(piece.uv.reshape(-1, 2)), ((0, 0), (0, 1)))
    best, shares = np.zeros(len(points), int), np.zeros((len(points), 3))
    for start in range(0, len(points), 200):
        some = slice(start, start + 200)
        found, far = closest(np.pad(np.asarray(points[some], float), ((0, 0), (0, 1)))[:, None], flat[faces][None])
        best[some] = far.argmin(axis=1)
        shares[some] = found[np.arange(len(found)), best[some]]
    return piece.grid.ravel()[faces[best]], shares


def sewn_on(cloth, name, host, flat, high, normals):
    """A piece laid on another and standing up from it: `flat` its places on the map of that (rows x columns x 2, metres), `high` how far off it each is."""
    if name not in cloth.pieces:
        cloth.piece(name, np.full(flat.shape[:2], -1))
        cloth.upon[name] = host
    piece = cloth.pieces[name]
    piece.uv = np.array(flat, float)
    three, shares = upon(cloth, host, piece.uv.reshape(-1, 2))
    up = (shares[..., None] * normals[three]).sum(axis=1)
    cloth.at[piece.grid.ravel()] = (shares[..., None] * cloth.at[three]).sum(axis=1) + np.ravel(high)[:, None] * up / np.linalg.norm(up, axis=1, keepdims=True)


def riding(cloth, follow):
    """The weights with those of what is sewn on another piece: it goes as the cloth under it, or that would come through."""
    follow = follow.copy()
    for name, host in cloth.upon.items():
        three, shares = upon(cloth, host, cloth.pieces[name].uv.reshape(-1, 2))
        own = (shares[..., None] * follow[three]).sum(axis=1)
        np.put_along_axis(own, np.argsort(own, axis=1)[:, :-4], 0.0, axis=1)
        follow[cloth.pieces[name].grid.ravel()] = own / own.sum(axis=1, keepdims=True)
    return follow


def placed(cloth, name, points):
    """Where on the body points of the map (n x 2, metres) of a piece are."""
    piece = cloth.pieces[name]
    faces = cells_of(piece.grid)
    faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
    flat, at = np.pad(np.nan_to_num(piece.uv.reshape(-1, 2)), ((0, 0), (0, 1))), cloth.at[piece.grid.ravel()]
    shares, far = closest(np.pad(np.asarray(points, float), ((0, 0), (0, 1)))[:, None], flat[faces][None])
    best = far.argmin(axis=1)
    return (shares[np.arange(len(points)), best][..., None] * at[faces[best]]).sum(axis=1)


# ---- shapes

def shape_of(line):
    """The shape inside an outline (k x 2, one round)."""
    line = np.asarray(line, float)
    rim = np.stack([line, np.roll(line, -1, axis=0)], axis=1)
    return lambda u, v: -within(rim, np.stack([np.ravel(u), np.ravel(v)], axis=1)).reshape(np.shape(u))


def smaller(shape, by):
    """A shape drawn in on all sides."""
    return lambda u, v: shape(u, v) + by


def stroke(u, v, line, wide):
    """A stroke of the brush: a soft line through a few places (k x 2), `wide` across at even steps of it."""
    line = bent(line, 6)
    wide = np.interp(np.linspace(0, 1, len(line)), np.linspace(0, 1, len(wide)), wide)
    out = np.full(np.shape(u), np.inf)
    for one, two, a, b in zip(line[:-1], line[1:], wide[:-1], wide[1:]):
        side = two - one
        t = np.clip(((u - one[0]) * side[0] + (v - one[1]) * side[1]) / max(float(side @ side), 1e-12), 0, 1)
        out = np.minimum(out, np.hypot(u - one[0] - t * side[0], v - one[1] - t * side[1]) - (a + t * (b - a)) / 2)
    return out


def round_(u, v, wide=1.0, at=(0.0, 0.0)):
    """A round, `wide` across."""
    return np.hypot(u - at[0], v - at[1]) - wide / 2


def diamond(u, v, wide=0.86, tall=1.0):
    """A square on its point."""
    return (np.abs(u) / wide + np.abs(v) / tall - 0.5) / np.hypot(1 / wide, 1 / tall)


def blossom(u, v, petals=5):
    """A flower of round petals."""
    turn = np.radians(90) + 2 * np.pi * np.arange(petals) / petals
    return np.minimum.reduce([round_(u, v, 0.46, (0.27 * np.cos(a), 0.27 * np.sin(a))) for a in turn])


def palm(u, v):
    """A palm tree: a bent stem, six leaves that hang over."""
    crown = np.array([0.05, 0.17])
    far = stroke(u, v, [(-0.10, -0.50), (-0.055, -0.25), (0.0, 0.0), crown], [0.085, 0.062, 0.050, 0.046])
    for way, long, drop in ((172, 0.42, 0.21), (140, 0.40, 0.10), (100, 0.31, 0.03), (62, 0.33, 0.05), (28, 0.41, 0.13), (2, 0.42, 0.24)):
        c, s = np.cos(np.radians(way)), np.sin(np.radians(way))
        leaf = [crown + long * share * np.array([c, s]) - (0, drop * share ** 2) for share in (0.0, 0.35, 0.7, 1.0)]
        far = np.minimum(far, stroke(u, v, leaf, [0.040, 0.112, 0.092, 0.008]))
    return far


def leaflet(u, v):
    """A leaf that leans, with a line cut out along its middle."""
    a, b = (u + v) / 2 ** 0.5, (v - u) / 2 ** 0.5
    blade = np.maximum(np.hypot(a, b - 0.20), np.hypot(a, b + 0.20)) - 0.38
    return np.maximum(blade, 0.022 - np.abs(b) + 0.03 * np.maximum(a, 0))


SHIELD = shape_of([(-0.43, 0.42), (-0.22, 0.45), (0.0, 0.50), (0.22, 0.45), (0.43, 0.42), (0.43, 0.06), (0.37, -0.16), (0.24, -0.34), (0.0, -0.50), (-0.24, -0.34),
                   (-0.37, -0.16), (-0.43, 0.06)])
STAR = shape_of([(0.21 * (0.42 if point % 2 else 1.0) * np.cos(np.radians(90 + 36 * point)), 0.03 + 0.21 * (0.42 if point % 2 else 1.0) * np.sin(np.radians(90 + 36 * point)))
                 for point in range(10)])


# ---- on the cloth

def true_to(cloth, name, at, step=0.004, most=1.8):
    """How the cloth is stretched where a picture is to lie: the 2 x 2 table that turns a step on the map (right, up) into the one it is on the body, up along the
    threads and to the right square to them. The map gives way over the chest so that a stripe stays level; drawn by this a flower stays round there."""
    middle, right, up = placed(cloth, name, np.array([at, at + (step, 0), at + (0, step)]))
    right, up = (right - middle) / step, (up - middle) / step
    long = np.clip(np.linalg.norm(up), 1 / most, most)
    leans = np.clip(right @ unit(up), -0.5, 0.5)
    wide = np.clip(np.sqrt(max(right @ right - leans ** 2, 0)), 1 / most, most)
    return np.array([[wide, 0.0], [leans, long]])


def drawn(sheet, part, up, at, tall, picture, stretch=np.eye(2)):
    """One picture, `tall` metres high, with its middle at a place of the map (`at`; `up`, see `lifted`; `stretch`, see `true_to`)."""
    reach = 0.75 * tall / min(stretch[0, 0], stretch[1, 1], 1.0)
    columns = slice(*np.searchsorted(part.u[0], (at[0] - reach, at[0] + reach)))
    rows = slice(*np.searchsorted(part.v[:, 0], (at[1] - reach - up.max(), at[1] + reach - up.min())))
    box = (part.box[0].start + rows.start, part.box[1].start + columns.start)
    box = slice(box[0], box[0] + rows.stop - rows.start), slice(box[1], box[1] + columns.stop - columns.start)
    aside, above = part.u[rows, columns] - at[0], part.v[rows, columns] + up[rows, columns] - at[1]
    u, v = stretch[0, 0] * aside / tall, (stretch[1, 0] * aside + stretch[1, 1] * above) / tall
    if u.size:
        for shape, colour in picture:
            sheet.colour[box] = mixed(sheet.colour[box], colour, cover(tall * shape(u, v), part.px * np.sqrt(np.linalg.det(stretch))))
    return box, u, v


def printed(sheet, cloth, pictures, size, apart, low, start=0.0, names=("front", "back", "left", "right"), level=("front", "back"), whole=True, clear=0.006):
    """Pictures (`size`: wide, tall, metres) printed all over some pieces, in turn if there are more than one: in rows from `low` up, every other one moved on by half a
    step (`apart`: from one to the next, and from row to row), out from the middle of each piece (`start` of a step beside it). On the pieces `level` they are upright
    on who stands, on the others, the sleeves, along the cloth. If they are to be `whole`, there is none where a seam or an edge would cut it."""
    corners = np.array([(x, y) for x in (-0.5, 0.0, 0.5) for y in (-0.5, 0.0, 0.5)]) * size
    for name in names:
        if name not in cloth.pieces:
            continue
        part, piece = sheet.part(name), cloth.pieces[name]
        up, rim = lifted(sheet, part) if name in level else np.zeros(part.u.shape, np.float32), rim_of(piece)
        middle = piece.uv[0, piece.grid.shape[1] // 2, 0]
        reach, rows = int(np.ceil(np.ptp(part.u[0]) / apart[0])), int(max(part.v.max() + up.max() - low, 0) / apart[1]) + 2
        for row in range(rows):
            for step in range(-reach, reach + 1):
                at = np.array([middle + (step + start + 0.5 * (row % 2)) * apart[0], low + row * apart[1]])
                spot = levelled(part, up, at[None], 1)
                if within(rim, spot)[0] < (clear if whole else -max(size)):
                    continue
                stretch = true_to(cloth, name, spot[0])
                inside = within(rim, levelled(part, up, at + corners @ np.linalg.inv(stretch).T, 1))
                if (inside.min() < clear) if whole else (inside.max() < 0):
                    continue
                drawn(sheet, part, up, at, size[1], pictures[(row + 2 * step) % len(pictures)], stretch)


def badge(sheet, cloth, name, at, tall, picture, high=0.0007):
    """A picture sewn on a piece at one place of the map, `tall` metres high; it stands a little off the cloth up to the edge of its lowest shape."""
    part = sheet.part(name)
    up = lifted(sheet, part)
    box, u, v = drawn(sheet, part, up, at, tall, picture, true_to(cloth, name, levelled(part, up, np.array([at], float), 1)[0]))
    sheet.bump[box] += (high * eased(0.5 - tall * picture[0][0](u, v) / 0.0016)).astype(np.float32)


# ---- pictures

# Where the prints lie that `toon_motifs` drew, <name>.png, and how many points of them a metre of cloth has: that of a map has some 1200.
FOLDER, FINE = Path(__file__).resolve().parent.parent / "data" / "toon_prints", 3200


def saved_picture(path, points):
    """A picture (rows from the top x columns x red, green, blue, cover, 0..255) as a PNG that `picture` can read: each row as what it differs by from the one above it."""
    points = np.asarray(points, np.uint8)
    tall, wide = points.shape[:2]
    rows = points.reshape(tall, -1)
    rows = np.concatenate([np.full((tall, 1), 2, np.uint8), np.diff(rows, axis=0, prepend=np.zeros((1, 4 * wide), np.uint8))], axis=1)
    pack = lambda word, body: len(body).to_bytes(4, "big") + word + body + zlib.crc32(word + body).to_bytes(4, "big")
    head = wide.to_bytes(4, "big") + tall.to_bytes(4, "big") + bytes((8, 6, 0, 0, 0))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + pack(b"IHDR", head) + pack(b"IDAT", zlib.compress(rows.tobytes(), 9)) + pack(b"IEND", b""))


def picture(name):
    """One of the prints (rows from the top x columns x 4, 0..1), its colours already times how much of the cloth they cover."""
    data, at, body, size = (FOLDER / f"{name}.png").read_bytes(), 8, b"", None
    while at < len(data):
        long, word = int.from_bytes(data[at:at + 4], "big"), data[at + 4:at + 8]
        if word == b"IHDR":
            size, kind = [int.from_bytes(data[at + k:at + k + 4], "big") for k in (8, 12)], data[at + 16:at + 21]
        body += data[at + 8:at + 8 + long] if word == b"IDAT" else b""
        at += 12 + long
    rows = np.frombuffer(zlib.decompress(body), np.uint8).reshape(size[1], 1 + 4 * size[0])
    if kind != bytes((8, 6, 0, 0, 0)) or (rows[:, 0] != 2).any():
        raise ValueError(f"{name}.png is not as saved_picture writes them: draw it again with tools/toon_motifs.py")
    points = np.cumsum(rows[:, 1:], axis=0, dtype=np.uint8).reshape(size[1], size[0], 4).astype(np.float32) / 255
    points[..., :3] *= points[..., 3:]
    return points


def seen(points, across, down, step):
    """What a picture shows at places of it (points from its left and upper edge), each as large as `step` points of it: clear past its edges."""
    many = max(int(round(step)), 1)
    tall, wide = (many * int(np.ceil(size / many)) for size in points.shape[:2])
    points = np.pad(points, ((0, tall - points.shape[0]), (0, wide - points.shape[1]), (0, 0)))
    points = np.pad(points.reshape(tall // many, many, wide // many, many, 4).mean(axis=(1, 3)), ((1, 1), (1, 1), (0, 0)))
    x, y = (np.clip(place / many + 0.5, 0, size - 1.001) for place, size in ((across, points.shape[1]), (down, points.shape[0])))
    i, j = x.astype(int), y.astype(int)
    s, t = (x - i)[..., None], (y - j)[..., None]
    return (1 - t) * ((1 - s) * points[j, i] + s * points[j, i + 1]) + t * ((1 - s) * points[j + 1, i] + s * points[j + 1, i + 1])


def middle_of(grid):
    """The column down the middle of a front or a back; of a front that is open there, the edge of its left side."""
    middle = grid.shape[1] // 2
    return middle if grid[:, middle].max() >= 0 else middle + 1


def beside_the_middle(cloth, name):
    """How far each place of the front or the back lies from the line down its middle, along the cloth, to the right as one looks at it; and how far up that line runs from
    the hem to a height: (rows x columns, the heights of the line, its lengths)."""
    grid = cloth.pieces[name].grid
    middle = middle_of(grid)
    at = np.where((grid >= 0)[..., None], cloth.at[grid], np.nan)
    steps = np.concatenate([np.zeros((len(grid), 1)), np.nancumsum(np.linalg.norm(np.diff(at, axis=1), axis=-1), axis=1)], axis=1)
    line = at[np.isfinite(at[:, middle, 0]), middle]
    return steps - steps[:, middle:middle + 1], line[:, 2], np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])


def upright_on(sheet, cloth, stood, name):
    """For each point of the map of the front or the back: how far it lies from the line down its middle, along the cloth, and how far up that line its level is on who stands
    (`stood`, the places then); and the heights of that line at rest, with the lengths along it."""
    part, grid = sheet.part(name), cloth.pieces[name].grid
    beside, heights, lengths = beside_the_middle(cloth, name)
    values = np.zeros((len(cloth.at), 1))
    values[grid[grid >= 0], 0] = beside[grid >= 0]
    across = larger(spread(sheet, values, names=(name,))[0][..., 0])[part.box]
    level = larger(sheet.stood[..., 2])[part.box]
    line = grid[:, middle_of(grid)]
    return part, across, np.interp(level, stood[line[line >= 0]][:, 2], lengths), heights, lengths


def inked_in(sheet, part, points, across, up, fine):
    """Lays a picture on a piece of the map: `across` and `up` tell how far each of its points lies from the middle of the picture, that has `fine` points a metre."""
    ink = seen(points, across * fine + points.shape[1] / 2, -up * fine + points.shape[0] / 2, part.px * fine)
    sheet.colour[part.box] = sheet.colour[part.box] * (1 - ink[..., 3:]) + ink[..., :3]


def lay_small(sheet, cloth, stood, name, points, at):
    """A small picture, a badge or the words over a pocket, in its own size with its middle at a place of the map (metres); like a print it stands upright and keeps its shape."""
    part, across, up, *_ = upright_on(sheet, cloth, stood, name)
    here = np.unravel_index(np.argmin((part.u - at[0]) ** 2 + (part.v - at[1]) ** 2), part.u.shape)
    inked_in(sheet, part, points, across - across[here], up - up[here], FINE)


def lay_print(sheet, cloth, stood, name, points, height, wide, broad=None):
    """A picture on the front or the back of a top, `wide` metres of cloth broad, its middle at a `height` (metres, at rest). It stands upright on who stands (`stood`, the places then).
    Across it keeps its measure along the cloth: over a belly or a bust its letters are as broad as at the sides. Upwards it keeps that from in front, where it looks `broad` metres
    wide: on a chest that leans back the picture would look pressed flat."""
    part, across, up, heights, lengths = upright_on(sheet, cloth, stood, name)
    inked_in(sheet, part, points, across, (np.interp(up, lengths, heights) - height) * wide / (broad or wide), points.shape[1] / wide)


# How wide the prints of the people of Rio are, as shares of how tall who wears them is: read off the pictures of the owner of the cast. One not told here is as wide as `ANY`.
WIDE = {
    "arpoador": 0.120, "respeita-o-mar": 0.122, "charme": 0.148, "biscoito": 0.114, "cria-do-rio": 0.114, "livro": 0.136, "volei": 0.124, "sete": 0.0985, "carioca": 0.123,
    "samba-e-oracao": 0.115, "lapa": 0.114, "feijoada": 0.140, "capoeira": 0.139, "axe": 0.133, "rio": 0.122, "santa-teresa": 0.132, "avo": 0.136, "padaria": 0.132,
    "pagode": 0.128, "boteco": 0.152, "barbearia-costas": 0.153, "samba-de-raiz": 0.132, "extra": 0.114, "quiosque-do-beto": 0.140, "agua-de-coco": 0.141, "churrasco": 0.129,
    "14-bis": 0.112, "vai-viajar": 0.127, "futevolei": 0.141, "dez": 0.141, "pe-na-areia": 0.144, "madureira": 0.136, "limpeza-urbana": 0.122, "rio-limpo": 0.148,
    "nota-10": 0.119, "colonia-de-pesca": 0.132, "historia-de-pescador": 0.125, "queijo-coalho": 0.100, "passinho": 0.115, "baile-charme": 0.106, "copacabana": 0.092,
    "axe-e-poesia": 0.102, "surf-das-minas": 0.115, "mate-limao": 0.106, "natacao": 0.112, "ipanema": 0.114, "bom-dia-rio": 0.099, "acai": 0.114, "saude": 0.106, "letras": 0.100,
    "vovo-da-praia": 0.119, "floricultura": 0.115, "aumigos": 0.100, "sol-e-mar": 0.102, "guarda-vidas": 0.098, "salva-mar": 0.123, "studio-katia": 0.124, "entrega-ja": 0.094,
    "entrega-costas": 0.127, "funk": 0.115, "corre-rio": 0.098, "aterro": 0.096,
    # Over a breast pocket.
    "barbearia": 0.054, "mercadinho": 0.0595, "agencia-postal": 0.0445, "taxi": 0.039, "cafe-do-calcadao": 0.0485,
}
ANY = 0.125
# Where they lie, as shares of the same. On the front the middle of a print hangs `UNDER` the lower edge of the neckband, however high or deep that lies on somebody, on a back it lies
# `BEHIND` over the soles; its upper edge is at least `CLEAR` under the neck in front, behind less. The words over a breast pocket lie `POCKET` over the soles, `ASIDE` of the middle.
UNDER, CLEAR, BEHIND, POCKET, ASIDE = 0.0915, {"front": 0.018, "back": 0.008}, 0.721, 0.7275, 0.040
# Half of the flap of a shirt, and how far from it the words over a pocket begin (metres).
FLAP, CLEAR_OF_IT = 0.017, 0.017
# The one that lies lower on theirs than that rule has it, by how much.
HIGHER = {"queijo-coalho": -0.028}
# How much of the trunk under the arms a print takes at the most.
MOST = 0.84
# Behind, less: with the arms down their sleeves come round to the back, and a line of words as wide as in front began and ended under them.
MOST_BEHIND = 0.70


def along_the_cloth(cloth, name, height, broad):
    """How many metres of cloth a print takes on the front or the back that is to look `broad` metres wide from in front, at a height: round a chest it is more. Never up to the seams."""
    grid = cloth.pieces[name].grid
    middle = middle_of(grid)
    rows = np.flatnonzero(grid[:, middle] >= 0)
    row = grid[rows[np.abs(cloth.at[grid[rows, middle], 2] - height).argmin()], middle:]
    line = cloth.at[row[row >= 0]]
    gone = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    aside = np.maximum.accumulate(np.abs(line[:, 0] - line[0, 0]))
    return 2 * float(np.interp(min(broad / 2, 0.94 * aside[-1]), aside, gone))


def on_the_breast(sheet, cloth, m, name):
    """The words over the breast pocket of a shirt, on the side of the heart."""
    points, tall = picture(name), stands_at(m, 1.0) - stands_at(m, 0.0)
    part, across, up, heights, lengths = upright_on(sheet, cloth, m.stood, "front")
    line = cloth.pieces["front"].grid[:, middle_of(cloth.pieces["front"].grid)]
    high = np.interp(stands_at(m, POCKET), m.stood[line[line >= 0]][:, 2], lengths)
    fine = points.shape[1] / (WIDE[name] * tall) if name in WIDE else FINE
    # Clear of the flap with the buttons by a finger: longer words began right on its edge.
    aside = max(ASIDE * tall, FLAP + CLEAR_OF_IT + inked(points).shape[1] / fine / 2)
    inked_in(sheet, part, points, across - aside, up - high, fine)


def inked(points, least=0.05):
    """A picture without its empty margins: what is told of a print is how wide one sees it."""
    there = points[..., 3] > least
    (top, low), (left, right) = (np.flatnonzero(there.any(axis=axis))[[0, -1]] for axis in (1, 0))
    return points[top:low + 1, left:right + 1]


def middle_height(cloth, m, side, name):
    """How high the middle of a print lies on the front or the back (`side`) of a top on its cut `m`, and the edge of the neck over it (metres, at rest)."""
    grid = getattr(m, side)
    line, tall = grid[:, middle_of(grid)], stands_at(m, 1.0) - stands_at(m, 0.0)
    neck = cloth.at[line[line >= 0], 2].max()
    return (neck - UNDER * tall if side == "front" else stands_at(m, BEHIND)) + HIGHER.get(name, 0.0) * tall, neck


def on_the_trunk(sheet, cloth, m, side, name):
    """The print `name` (a file of `data/toon_prints`) on the front or the back (`side`) of a top on its cut `m`, as wide and as high up as it is told above."""
    points, tall = inked(picture(name)), stands_at(m, 1.0) - stands_at(m, 0.0)
    # On a slim body no wider than most of the trunk there.
    line = cloth.at[getattr(m, side)[getattr(m, side) >= 0]]
    middle, neck = middle_height(cloth, m, side, name)
    trunk = np.ptp(line[np.abs(line[:, 2] - middle) < 0.025, 0])
    broad = min(WIDE.get(name, ANY) * tall, (MOST if side == "front" else MOST_BEHIND) * trunk)
    height = min(middle, neck - CLEAR[side] * tall - broad * points.shape[0] / points.shape[1] / 2)
    lay_print(sheet, cloth, m.stood, side, points, height, along_the_cloth(cloth, side, middle, broad), broad)
