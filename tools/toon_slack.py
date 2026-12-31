"""The slack of a jacket, a jumper or a T-shirt (numpy only): the roll in which it hangs over its ribs, the folds it sinks into at the waist and over the cuffs, those at the crook of an arm and from an armpit.
They are modelled and not simulated: where each may run is told by hand (`TRUNK`, `SLEEVE`), who wears it says how large it is and to which side (`toon_sculpt.seed_of`). They are laid in the net that
`toon_finer` parts, and their hollows are told on the map as well. Only a cut with the word `slack` (how much, 1 for all) is treated so; how much each kind takes is in `MUCH`."""
from types import SimpleNamespace

import numpy as np

import toon_finer
from toon_sculpt import seed_of
from toon_tailor import blurred, eased, larger, spread, standing

# How much of it each kind has: thick soft cloth sinks into few large folds, denim stands by itself.
MUCH = {"hoodie": 1.0, "bomber": 1.0, "track_top": 0.9, "jumper": 0.75, "denim_jacket": 0.55, "long_tee": 0.6, "tee": 0.42}
# And of a tailored garment how much its sleeves alone have: soft leather and the wool of a coat lie in folds at the crook, a suit nearly none.
SLEEVES = {"leather": 0.75, "overcoat": 0.65, "trench": 0.70, "coat": 0.55, "blazer": 0.35, "suit": 0.35}
# The folds of one side of the trunk: (places as degrees from the middle in front and share of the way from the ribs or the hem up to the armpit, how high (metres), how broad, does it hang over what is under it).
# The other side has them a little higher or lower and of other sizes.
TRUNK = (
    (((104, 0.50), (74, 0.42), (46, 0.36), (16, 0.40)), 0.0075, 0.0110, True), (((100, 0.27), (66, 0.17), (36, 0.13), (10, 0.19)), 0.0090, 0.0115, True),
    (((84, 0.98), (62, 0.82), (40, 0.70), (18, 0.66)), 0.0075, 0.0105, False), (((84, 0.86), (68, 0.68), (50, 0.56)), 0.0055, 0.0100, False),
    (((92, 0.42), (118, 0.33), (150, 0.36)), 0.0080, 0.0110, True), (((94, 0.22), (124, 0.14), (164, 0.19)), 0.0090, 0.0115, True), (((98, 0.98), (122, 0.78), (152, 0.68)), 0.0070, 0.0110, False),
)
# The folds of a sleeve: (places as degrees round the arm, 0 in front and 90 on its outer side, and metres: over the cuff ("cuff"), from the elbow up ("elbow") or from the armhole down ("pit"), …).
SLEEVE = (
    ("cuff", ((-120, 0.012), (-40, 0.020), (40, 0.012), (120, 0.020)), 0.0050, 0.0085, True), ("cuff", ((60, 0.036), (140, 0.046), (230, 0.034)), 0.0065, 0.0085, True),
    ("cuff", ((-70, 0.060), (10, 0.048), (90, 0.062)), 0.0055, 0.0090, True),
    ("elbow", ((-70, 0.004), (-10, 0.014), (60, 0.030)), 0.0075, 0.0085, True), ("elbow", ((-80, -0.014), (-20, -0.022), (50, -0.038)), 0.0065, 0.0085, True),
    ("elbow", ((-75, 0.030), (-20, 0.050), (30, 0.062)), 0.0050, 0.0085, True), ("pit", ((-100, -0.030), (-40, -0.055), (30, -0.066)), 0.0055, 0.0095, False),
)
# The roll over the ribs: how far out (metres), how high over them its middle lies, how high it is. And the small gathers that go up from them.
ROLL, GATHERS = (0.0130, 0.024, 0.026), (18, 0.0060, 0.0085)
# How much larger the folds of the trunk and of the sleeves are than told (high, broad).
LOUD = (2.00, 1.45), (1.60, 1.45)
# How much darker a hollow is for each metre it lies lower than what is about it.
SHADE = 40.0
# The crease under a fold, on the map alone: how broad it is as a share of the fold, how deep (metres), and how much darker at the most. Without it a fold was a smudge.
CREASE = (0.26, 0.0044, 0.40)


def ridge(far, wide, hangs):
    """A fold seen across, at `far` metres above its line: a soft back, a hollow under it, steeper on its lower side if it hangs over."""
    lower = 0.78 if hangs else 0.95
    out = np.exp(-0.5 * (far / (wide * np.where(far < 0, lower, 1.25))) ** 2)
    return out - 0.50 * np.exp(-0.5 * ((far + 2.0 * wide) / (0.9 * wide)) ** 2)


def crease(far, wide, along):
    """The crease in which a fold ends below, seen across (0..1): sharp towards the fold that lies over it, running out on the other side; deepest where the fold comes from, gone at its end."""
    off = (far + 1.15 * wide) / (CREASE[0] * wide)
    return np.exp(-0.5 * (off / np.where(off > 0, 0.70, 1.8)) ** 2) * eased((0.92 - along) / 0.60) * eased(along / 0.10)


def beside(line, x, y, around=None):
    """How far places (metres) lie from a line, more than 0 above it, and how far along it. `around`: after how much x comes round again."""
    line = np.asarray(line, float)
    t = np.linspace(0, 1, 13)
    gone = np.linspace(0, 1, len(line))
    # (A smooth line through its places.)
    line = np.stack([np.interp(t, gone, line[:, k]) for k in (0, 1)], axis=1)
    for _ in range(2):
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    least, side, along = np.full(x.shape, np.inf), np.ones(x.shape), np.zeros(x.shape)
    for k, (one, two) in enumerate(zip(line[:-1], line[1:])):
        dx = x - one[0]
        if around is not None:
            dx = (dx - (two[0] - one[0]) / 2 + around / 2) % around - around / 2 + (two[0] - one[0]) / 2
        way, dy = two - one, y - one[1]
        share = np.clip((dx * way[0] + dy * way[1]) / (way @ way), 0, 1)
        off = dx - share * way[0], dy - share * way[1]
        far = np.hypot(*off)
        near = far < least
        above = off[1] * abs(way[0]) - off[0] * way[1] * np.sign(way[0]) >= 0
        least[near], side[near], along[near] = far[near], np.where(above, 1, -1)[near], ((k + share) / (len(line) - 1))[near]
    return least * side, along


def folds_of(slack):
    """The folds of the trunk and of each arm, for who wears it."""
    chance = np.random.default_rng(slack.seed)
    trunk, arms = [], {}
    for side in (1, -1):
        shift = chance.uniform(-0.05, 0.05) + 0.04 * side
        for line, high, wide, hangs in TRUNK:
            size = chance.uniform(0.65, 1.2)
            line = [(side * (turn + chance.uniform(-5, 5)), up + (shift if hangs else 0) + chance.uniform(-0.02, 0.02)) for turn, up in line]
            trunk.append((line, LOUD[0][0] * high * size, LOUD[0][1] * wide * chance.uniform(0.9, 1.25), hangs))
    for name in ("Left", "Right"):
        off = chance.uniform(-25, 25)
        arms[name] = [(where, [(turn + off, up + 0.004 * chance.uniform(-1, 1)) for turn, up in line], LOUD[1][0] * high * chance.uniform(0.6, 1.2), LOUD[1][1] * wide * chance.uniform(0.9, 1.2), hangs) for where, line, high, wide, hangs in SLEEVE]
    gathers = np.stack([np.linspace(-180, 180, GATHERS[0], endpoint=False) + chance.uniform(-4, 4, GATHERS[0]), chance.uniform(0.3, 1.0, GATHERS[0]), chance.uniform(0.022, 0.060, GATHERS[0])], axis=1)
    return SimpleNamespace(trunk=trunk, arms=arms, gathers=gathers)


def on_the_trunk(at, slack, creases=False):
    """How far out of its smooth round each place of the trunk goes (metres), for places as one stands. `creases`: how deep each lies in a crease instead (0..1)."""
    turn = np.degrees(np.arctan2(at[..., 0] - slack.middle[0], slack.middle[1] - at[..., 1]))
    long = max(slack.pit - slack.low, 0.05)
    x, up, out = np.radians(turn) * slack.wide, at[..., 2] - slack.low, np.zeros(turn.shape)
    deep = np.zeros(turn.shape)
    for line, high, wide, hangs in slack.folds.trunk:
        far, along = beside([(np.radians(a) * slack.wide, share * long) for a, share in line], x, up, 2 * np.pi * slack.wide)
        out += high * ridge(far, wide, hangs) * eased((1 - along) / 0.40) * (0.35 + 0.65 * eased(along / 0.40))
        deep = np.maximum(deep, crease(far, wide, along) * min(high / 0.014, 1)) if creases else deep
    if slack.ribs:
        high, over, tall = ROLL
        uneven = 0.75 + 0.25 * np.sin(np.radians(3 * turn) + slack.seed % 7) * np.cos(np.radians(2 * turn))
        out += high * uneven * np.exp(-0.5 * ((up - over) / np.where(up < over, 0.55 * tall, 1.5 * tall)) ** 2)
        for where, much, tall in slack.folds.gathers:
            far = np.radians((turn - where + 180) % 360 - 180) * slack.wide
            out += GATHERS[1] * much * np.exp(-0.5 * (far / GATHERS[2]) ** 2) * eased(1 - up / tall)
    # (All of it a little fuller, so that a hollow has somewhere to go.)
    out += 0.0050 * eased(1.6 - up / long)
    # Nothing on the ribs themselves nor on the hem, little where the arms hang, none down the middle, where the zip or the buttons and a print are, and none over the armpits.
    out *= eased(up / 0.010) * eased((slack.pit + 0.030 - at[..., 2]) / 0.040)
    calm = eased((np.abs(turn) - 4) / 12) if slack.opens else 1.0
    # Nor do they run over a pocket: its strip went over them in a zigzag.
    flat = 1.0
    for side, low, high in slack.pockets:
        far = np.hypot(np.radians(turn - side) * slack.wide, up - np.clip(up, low, high))
        flat = flat * (1 - 0.90 * eased((0.050 - far) / 0.034))
    if creases:
        return min(slack.much, 1) * deep * calm * flat * eased((up - 0.012) / 0.015) * eased((slack.pit + 0.030 - at[..., 2]) / 0.040)
    return slack.much * np.maximum(out * (0.35 + 0.65 * calm) * flat, -0.0040)


def on_an_arm(at, slack, name, creases=False):
    """The same for a sleeve, at rest: (how far out, which way)."""
    arm, told = slack.arms[name], []
    for one, two, begins in arm.bones:
        way = two - one
        long = np.linalg.norm(way)
        way = way / long
        gone = (at - one) @ way
        far = np.clip(gone, 0 if begins else -np.inf, np.inf if begins else long)
        off = at - one - far[..., None] * way
        front = np.array((0.0, -1.0, 0.0)) - way * -way[1]
        front /= np.linalg.norm(front)
        outer = np.cross(front, way) * (1 if np.cross(front, way)[2] > 0 else -1)
        told.append((np.linalg.norm(off, axis=-1), off, off @ outer, off @ front, gone if begins else gone - long))
    # (From the one bone to the other evenly: with a step at the elbow the cloth of the crook was turned over.)
    share = eased(0.5 + (told[1][0] - told[0][0]) / 0.030 + (told[0][4] + told[1][4]) / 0.060)
    size, off, aside, ahead, up = (share.reshape(share.shape + (1,) * (a.ndim - share.ndim)) * a + (1 - share.reshape(share.shape + (1,) * (a.ndim - share.ndim))) * b for a, b in zip(*told))
    ways, turn, out = off / np.maximum(np.linalg.norm(off, axis=-1), 1e-9)[..., None], np.degrees(np.arctan2(aside, ahead)), np.zeros(at.shape[:-1])
    deep = np.zeros(at.shape[:-1])
    # (`up`: metres from the elbow, more than 0 towards the shoulder.)
    for where, line, high, wide, hangs in slack.folds.arms[name]:
        base = {"cuff": arm.cuff, "elbow": 0.0, "pit": arm.pit}[where]
        far, along = beside([(np.radians(a) * arm.wide, base + h) for a, h in line], np.radians(turn) * arm.wide, up, 2 * np.pi * arm.wide)
        out += high * ridge(far, wide, hangs) * eased(along / 0.30) * eased((1 - along) / 0.30)
        deep = np.maximum(deep, crease(far, wide, along) * min(high / 0.009, 1)) if creases else deep
    if creases:
        return min(slack.much, 1) * deep * eased((up - arm.cuff - 0.004) / 0.008) * eased((arm.pit - up) / 0.035), ways
    # (All of it a little fuller; one that is tailored is so at the crook alone.)
    out += 0.0030 * (np.exp(-(up / 0.060) ** 2) if hasattr(slack, "sleeves_only") else 1.0)
    out *= eased((up - arm.cuff) / 0.008) * eased((arm.pit - up) / 0.035)
    return slack.much * np.maximum(out, -0.0035), ways


def loosened(cloth, m, how, follow, look):
    """The garment with its slack: the places it was cut with are moved, and those between them are told to lie on the folds and not midway."""
    slack = cloth.slack = SimpleNamespace(seed=seed_of(look, how), much=float(how["slack"]), ribs=bool(how.get("ribbed")), arms={}, opens=how.get("closes") is not None)
    stood = standing(cloth.at, follow, look)
    trunk = np.unique(np.concatenate([m.front[m.front >= 0], m.back[m.back >= 0]]))
    slack.low = stood[m.front[0], 2].mean() + (how["ribbed"] if slack.ribs else 0.012)
    slack.pit = m.hole[:, 2].min()
    belt = trunk[np.abs(stood[trunk, 2] - (slack.low + slack.pit) / 2) < 0.05]
    slack.middle = np.append((stood[belt, :2].min(axis=0) + stood[belt, :2].max(axis=0)) / 2, 0)
    slack.wide = np.linalg.norm(stood[belt, :2] - slack.middle[:2], axis=1).mean()
    if how.get("long"):
        slack.arms = arms_of(cloth, how, look, trunk)
    slack.folds, slack.pockets = folds_of(slack), []
    for name in ("welt left", "welt right"):
        if name in cloth.pieces:
            strip = stood[np.unique(cloth.triangles(name))]
            middle = strip.mean(axis=0) - slack.middle
            slack.pockets.append((np.degrees(np.arctan2(middle[0], -middle[1])), strip[:, 2].min() - slack.low, strip[:, 2].max() - slack.low))
    cloth.finer = toon_finer.parted(cloth, {**toon_finer.PARTED, "front": (2, 2), "back": (2, 2)})
    fine, there = toon_finer.parted_places(cloth, cloth.finer), {}
    ways = lambda name: toon_finer.spread_out(np.where((cloth.pieces[name].grid >= 0)[..., None], follow[cloth.pieces[name].grid], np.nan), *cloth.finer[name])
    slack.stood, slack.rest = stood, cloth.at.copy()
    for name in ("front", "back"):
        there[name] = trunk_moved(fine[name].reshape(-1, 3), ways(name).reshape(-1, follow.shape[1]), look, slack).reshape(fine[name].shape)
    sleeves = [name for name in cloth.pieces if name.split(" ")[0] in ("left", "right")] if slack.arms else []
    for name in ("left", "right") if sleeves else ():
        there[name] = arm_moved(fine[name], slack, name.capitalize())
    on_arms = {name: np.setdiff1d(np.unique(np.concatenate([cloth.pieces[one].grid.ravel() for one in sleeves if one.split(" ")[0] == name])), np.append(trunk, -1)) for name in ("left", "right")} if sleeves else {}
    others = [name for name in cloth.pieces if name.split(" ")[0] not in ("left", "right")]
    rest = np.unique(np.concatenate([cloth.pieces[name].grid.ravel() for name in others]))
    rest = np.setdiff1d(rest, np.append(-1, np.concatenate(list(on_arms.values())) if on_arms else []))
    cloth.at[rest] = trunk_moved(cloth.at[rest], follow[rest], look, slack)
    for name, places in on_arms.items():
        cloth.at[places] = arm_moved(cloth.at[places], slack, name.capitalize())
    toon_finer.put_between(cloth, there)


def arms_of(cloth, how, look, trunk):
    """What the folds of the two sleeves go by, {side: its two bones, from where the cuff and the armhole are, how wide it is}."""
    arms = {}
    for name, side in (("left", "Left"), ("right", "Right")):
        grid = cloth.pieces[name].grid
        shoulder, elbow, wrist = (look.joints[side + bone] for bone in ("Arm", "ForeArm", "Hand"))
        up = lambda place: (place - elbow) @ (elbow - wrist) / np.linalg.norm(elbow - wrist)
        low = max(up(cloth.at[place]) for place in np.unique(grid[0][grid[0] >= 0]))
        some = np.unique(grid[grid >= 0])
        fore = cloth.at[some]
        far = fore - elbow - ((fore - elbow) @ (elbow - wrist) / ((elbow - wrist) @ (elbow - wrist)))[:, None] * (elbow - wrist)
        rim = np.intersect1d(some, trunk)
        way = (shoulder - elbow) / np.linalg.norm(shoulder - elbow)
        arms[side] = SimpleNamespace(bones=((elbow, shoulder, True), (wrist, elbow, False)), cuff=low + how.get("ribbed", how.get("cuff", 0.02)), pit=((cloth.at[rim] - elbow) @ way).min() if len(rim) else 0.10,
                                           wide=float(np.median(np.linalg.norm(far, axis=1))))
    return arms


def sleeves_loosened(cloth, m, how, look):
    """A garment that is tailored, with slack in its sleeves alone (`sleeve_slack`), once its other places are parted: an arm in leather or wool is no smooth tube, and its trunk hangs as it was cut."""
    slack = cloth.slack = SimpleNamespace(seed=seed_of(look, how), much=float(how["sleeve_slack"]), ribs=False, arms={}, opens=False, pockets=[], sleeves_only=True, rest=cloth.at.copy(), stood=np.zeros_like(cloth.at), low=0.0, pit=0.3, wide=0.15)
    names = [name for name in cloth.pieces if name.split(" ")[0] in ("left", "right")]
    trunk = np.unique(np.concatenate([cloth.pieces[name].grid.ravel() for name in cloth.pieces if name not in names]))
    slack.arms = arms_of(cloth, how, look, trunk)
    slack.folds = folds_of(slack)
    # (None over the cuff, which hangs open: sunk down on it the sleeve was one with ribs. Those at the crook are the louder for it.)
    slack.folds.arms = {side: [(where, line, high * (1.25 if where == "elbow" else 1.0), wide, hangs) for where, line, high, wide, hangs in all_ if where != "cuff"] for side, all_ in slack.folds.arms.items()}
    fine = toon_finer.parted_places(cloth, cloth.finer)
    # (What hangs in folds already keeps them: a coat.)
    before = getattr(cloth, "off_the_line", {})
    there = {name: arm_moved(fine[name] + before.get(name, 0), slack, name.capitalize()) for name in ("left", "right")}
    for side in ("left", "right"):
        places = np.setdiff1d(np.unique(np.concatenate([cloth.pieces[one].grid.ravel() for one in names if one.split(" ")[0] == side])), np.append(trunk, -1))
        cloth.at[places] = arm_moved(cloth.at[places], slack, side.capitalize())
    toon_finer.put_between(cloth, there)
    cloth.off_the_line.update({name: off for name, off in before.items() if name not in names})


def trunk_moved(at, follow, look, slack):
    from toon_skirts import at_rest
    good, out = np.isfinite(at).all(axis=1) & np.isfinite(follow).all(axis=1), at.copy()
    stood = standing(at[good], follow[good], look)
    way = (stood - slack.middle) * (1, 1, 0)
    stood = stood + on_the_trunk(stood, slack)[:, None] * way / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
    out[good] = at_rest(stood, follow[good], look)
    return out


def arm_moved(at, slack, name):
    good, out = np.isfinite(at).all(axis=-1), at.copy()
    far, way = on_an_arm(at[good], slack, name)
    out[good] += far[:, None] * way
    return out


def told_on(sheet, cloth):
    """The hollows a breath darker and the ridges a breath paler, once the map is painted: lit from in front a fold is hardly seen."""
    slack = cloth.slack
    names = (*(() if hasattr(slack, "sleeves_only") else ("front", "back")), *(("left", "right") if slack.arms else ()))
    drawn, there = spread(sheet, np.concatenate([slack.stood, slack.rest], axis=1), names=names)
    high, deep = np.zeros((2, sheet.size, sheet.size), np.float32)
    for name in names:
        box = sheet.part(name).box
        half = tuple(slice(one.start // 2, (one.stop + 1) // 2) for one in box)
        for sheet_, creases in ((high, False), (deep, True)):
            far = on_the_trunk(drawn[half][..., :3], slack, creases) if name in ("front", "back") else on_an_arm(drawn[half][..., 3:].astype(float), slack, name.capitalize(), creases)[0]
            full = np.zeros(drawn.shape[:2])
            full[half] = far
            sheet_[box] = larger(full)[box]
    light = np.clip(sheet.colour.mean(axis=2), 0, 1)
    shade = 0.7 * SHADE * (high - blurred(high, 26)) + 1.1 * SHADE * (high - blurred(high, 9))
    sheet.colour *= ((1 + np.clip(shade * (1 - 0.6 * light ** 2), -0.32, 0.10)) * (1 - CREASE[2] * deep * (1 - 0.35 * light ** 2)))[..., None].astype(np.float32)
    sheet.bump -= CREASE[1] * deep
