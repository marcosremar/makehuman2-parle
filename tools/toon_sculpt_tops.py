"""Tees and shirts with folds that are modelled and not drawn (numpy only), as `toon_sculpt` does it for trousers: the pulls from an armpit to the chest and to the shoulder blade, the slack over the waist, what hangs
from the bust, a belly or the blades down to the hem, and the breaks of a sleeve. Nothing is simulated: where folds may run is told by hand (`TRUNK`, `LONG`, `SHORT`), by the place they belong to and in several ways
each; who wears them (`toon_sculpt.seed_of`) says which of the ways either side has and how large each fold is: no side is like the other, and the same person always gets the same ones.

Only a cut with the word `modelled` is treated so (how much, 1 for a tee). The cloth is cut, hung and painted as ever, without the folds that are drawn otherwise; when it becomes a mesh its net is parted
(`toon_finer`), the places go out by the folds, and each square is cut along the fold that crosses it (`split`). They only go out, and in by no more than `INTO`: whatever the cloth covered it covers still, and it hangs as it was cut."""
from types import SimpleNamespace

import numpy as np

import toon_finer
import toon_lighter
import toon_tailor
from toon_sculpt import lies_at, seed_of
from toon_tailor import bent, blurred, eased, larger, spread, standing, unit

# How the net is parted. (Once more, rows every seven millimetres, it was 27000 triangles, and beside this one nobody saw which was which.)
# What lies on the cloth is parted as that is, or it came through between two threads: a hem with teeth of its other layer.
NET = {**toon_finer.PARTED, "front": (2, 2), "back": (2, 2), "front hem roll": (1, 2), "back hem roll": (1, 2), "placket": (2, 1)}
# How far the hollows may go in under where the cloth lay (metres), on the chest and from the waist down, where it lies on what the legs wear; how far a fold may stand out, and how much looser all of it hangs, so that a hollow has somewhere to go.
INTO, OUT, AIR = (0.0030, 0.0012), 0.0190, 0.0040
# How many triangles are left of it in the end: above 4500 the packer of the game would cut it down itself, and has no eye for a hem.
MANY = 4450
# How much it counts there that cloth follows other bones than it did (`toon_lighter.BENDS`): without it the stripes of who sat were ragged over the back.
BENDS = 0.075
# How much more than the rest of it the hems, the cuffs and the neck count then.
HEMS = 4.0
PULLED, LIES = True, False
# One side of the trunk, by the place a fold belongs to: some ways each, of which a side gets one. Its places are degrees from the middle in front (90 the side, 180 the middle behind) and heights: 0 the hem, 1 the waist,
# 2 under the arm, 3 the pit of the neck. How high and how broad it is (millimetres), how sharp (0 a soft roll, 1 a pinch), and whether something pulls it: then it begins narrow and is lost, broad, at its end.
TRUNK = {
    # From the armpit over the chest.
    "chest": [
        [([(82, 1.96), (62, 1.80), (40, 1.70), (14, 1.72)], 7.5, 12, 0.60, PULLED), ([(80, 1.76), (66, 1.56), (48, 1.44)], 4.0, 10, 0.5, PULLED)],
        [([(74, 2.24), (56, 2.08), (36, 1.98), (10, 2.00)], 6.5, 12, 0.55, PULLED), ([(80, 1.92), (68, 1.66), (56, 1.36), (50, 1.10)], 5.0, 12, 0.45, PULLED)],
        [([(82, 1.90), (64, 1.64), (46, 1.34), (34, 1.02)], 7.5, 13, 0.50, PULLED), ([(72, 2.28), (56, 2.17), (40, 2.12)], 3.5, 10, 0.6, PULLED)]],
    # From it to the shoulder blade, and down to the small of the back.
    "blade": [
        [([(100, 1.98), (118, 1.90), (140, 1.92), (160, 2.00)], 7.0, 10, 0.75, PULLED), ([(100, 1.76), (118, 1.58), (138, 1.48)], 4.5, 11, 0.5, PULLED)],
        [([(100, 1.94), (116, 1.74), (134, 1.54), (154, 1.42)], 8.0, 12, 0.6, PULLED), ([(106, 2.24), (122, 2.12), (140, 2.08)], 3.5, 9, 0.7, PULLED)],
        [([(104, 2.18), (120, 2.02), (140, 1.94), (158, 1.94)], 7.0, 11, 0.7, PULLED), ([(100, 1.86), (112, 1.64), (124, 1.36)], 5.0, 11, 0.5, PULLED)]],
    # The slack over the waist: from the side seam it falls aslant to the middle. (Level, one over the other, they were the rolls of a belly; one that began low at the seam and rose was a dent.)
    "waist": [
        [([(94, 1.42), (76, 1.14), (56, 0.92), (32, 0.80)], 6.5, 12, 0.60, PULLED)],
        [([(94, 1.58), (78, 1.32), (58, 1.12), (36, 1.02)], 6.0, 13, 0.55, PULLED)],
        [([(94, 1.20), (78, 0.92), (62, 0.66), (50, 0.38)], 7.0, 13, 0.55, PULLED)]],
    "small": [
        [([(96, 1.40), (114, 1.10), (138, 0.90), (162, 0.84)], 7.0, 12, 0.60, PULLED)],
        [([(96, 1.62), (114, 1.34), (138, 1.16), (160, 1.10)], 6.5, 13, 0.55, PULLED)],
        [([(94, 1.22), (112, 0.94), (128, 0.66), (138, 0.36)], 7.0, 13, 0.55, PULLED)]],
    # What hangs from the bust or beside a belly, and from the blade, soft and broad, down to the hem and out of it.
    "falls": [
        [([(36, 1.45), (39, 1.00), (43, 0.50), (46, -0.20)], 6.5, 16, 0.15, LIES)], [([(58, 1.30), (61, 0.90), (64, 0.45), (66, -0.20)], 7.0, 17, 0.15, LIES)],
        [([(28, 1.20), (30, 0.80), (32, 0.35), (33, -0.20)], 5.5, 15, 0.15, LIES)]],
    "drops": [
        [([(138, 1.50), (142, 1.00), (146, 0.50), (148, -0.20)], 7.0, 17, 0.15, LIES)], [([(120, 1.20), (123, 0.80), (126, 0.40), (128, -0.20)], 6.5, 16, 0.15, LIES)],
        [([(156, 1.30), (157, 0.90), (158, 0.45), (158, -0.20)], 6.0, 16, 0.15, LIES)]],
}
# On a woman, and over a belly, they go over the bust or under it: one that died out on it was a point where none is, or a lump.
OVER_A_BUST = [
    [([(82, 1.76), (66, 1.52), (46, 1.38), (22, 1.34)], 7.0, 12, 0.55, PULLED), ([(70, 2.30), (56, 2.24), (40, 2.24)], 3.0, 10, 0.5, PULLED)],
    [([(74, 2.26), (58, 2.19), (40, 2.19), (18, 2.26)], 5.0, 12, 0.50, PULLED), ([(82, 1.66), (70, 1.40), (58, 1.12)], 5.0, 12, 0.5, PULLED)],
    [([(82, 1.70), (68, 1.44), (54, 1.14), (44, 0.80)], 7.0, 13, 0.50, PULLED)]]
# A sleeve that covers the elbow: degrees round it (0 in front, 90 its outer side, -90 the side of the trunk), and up it 0 its end, 1 the elbow, 2 under the arm.
LONG = {
    "pit": [
        [([(-80, 1.90), (-35, 1.74), (15, 1.62), (50, 1.58)], 6.0, 10, 0.7, PULLED)], [([(-85, 1.80), (-45, 1.58), (-5, 1.40)], 6.0, 11, 0.6, PULLED), ([(-80, 1.95), (-30, 1.90), (20, 1.86)], 3.5, 9, 0.6, PULLED)]],
    "crook": [
        [([(-75, 1.02), (-20, 1.06), (40, 1.16), (85, 1.30)], 7.0, 9, 0.85, PULLED), ([(-75, 0.92), (-20, 0.84), (45, 0.70)], 5.5, 9, 0.8, PULLED)],
        [([(-80, 0.98), (-25, 0.94), (35, 0.86), (80, 0.70)], 7.0, 9, 0.85, PULLED), ([(-70, 1.12), (-20, 1.22), (30, 1.36)], 5.5, 10, 0.7, PULLED)]],
    "elbow": [
        [([(200, 1.12), (150, 1.04), (105, 1.06)], 5.0, 10, 0.6, LIES)], [([(195, 0.92), (150, 0.86), (100, 0.92)], 5.0, 10, 0.6, LIES)]],
}
# One that ends over it hangs from the shoulder: a pull from the armpit, and a broad one down it. None goes out of its end: the cuff flared to a point there.
SHORT = {
    "pit": [
        [([(-80, 1.80), (-35, 1.45), (10, 1.22), (45, 1.12)], 6.0, 10, 0.65, PULLED)], [([(-80, 1.55), (-40, 1.10), (-5, 0.70), (15, 0.35)], 6.0, 11, 0.5, PULLED)]],
    "behind": [
        [([(-100, 1.80), (-145, 1.45), (-190, 1.20)], 5.5, 10, 0.65, PULLED)], [([(-100, 1.50), (-140, 1.05), (-170, 0.65), (-185, 0.30)], 5.5, 11, 0.5, PULLED)]],
    "end": [
        [([(60, 1.60), (68, 1.10), (74, 0.60), (77, 0.10)], 4.0, 13, 0.15, LIES)], [([(125, 1.65), (118, 1.15), (112, 0.60), (108, 0.10)], 4.0, 13, 0.15, LIES)]],
}
# How much higher and broader all of them are than told: our own figures have few folds and large ones.
LOUD = 2.7, 1.10
# How much darker a hollow is for each metre it lies lower than what is about it, and how much at the most: the light of the scene does the rest.
SHADE, DARKEST = 26.0, 0.24


def wears(how):
    """Whether a top has its folds in the mesh."""
    return bool(how.get("modelled"))


def side_of(chance, table, much, straighter):
    """The folds of one side: [(line, high, broad, sharp, pulled)], in metres but for the places of the line."""
    out = []
    for place, ways in table.items():
        share = much * straighter.get(place, 1.0) * chance.uniform(0.85, 1.15)
        for line, high, wide, sharp, pulled in ways[straighter["ways"][place]]:
            line = np.array(line, float) + np.stack([np.full(len(line), chance.uniform(-4, 4)) + chance.uniform(-2, 2, len(line)), np.full(len(line), chance.uniform(-0.05, 0.05)) + chance.uniform(-0.015, 0.015, len(line))], axis=1)
            out.append((line, 0.001 * LOUD[0] * high * share * chance.uniform(0.85, 1.15), 0.001 * LOUD[1] * wide * chance.uniform(0.9, 1.2), float(np.clip(sharp + chance.uniform(-0.12, 0.12), 0, 1)), pulled))
    return out


def chosen(seed, much, long, belly, bust=False):
    """The folds of who wears it: those of the trunk, (0..360 degrees round it), and those of each sleeve."""
    chance = np.random.default_rng(seed)
    trunk, arms = [], {}
    more = int(chance.integers(2))
    kinds, table = LONG if long else SHORT, {**TRUNK, "chest": OVER_A_BUST if bust or belly else TRUNK["chest"]}
    if belly:
        # (One long one a side, round the upper half of it: on the slope between that and the neck all were lumps.)
        table["chest"] = [OVER_A_BUST[0][:1], [([(82, 1.66), (70, 1.56), (58, 1.52), (46, 1.56)], 5.0, 13, 0.40, PULLED)], OVER_A_BUST[2]]
    # (Both sides never go the same way.)
    order = {place: chance.permutation(len(ways)) for place, ways in {**TRUNK, **{f"arm {place}": ways for place, ways in kinds.items()}}.items()}
    for side in (0, 1):
        # On the one side the cloth is pulled more, on the other it hangs.
        share = {"chest": (1.0, 0.70), "blade": (0.70, 1.0), "waist": (0.65, 1.0), "small": (1.0, 0.75), "falls": (1.0, 0.40), "drops": (0.45, 1.0)}
        told = {place: two[side ^ more] for place, two in share.items()}
        told["ways"] = {place: int(order[place][side]) for place in TRUNK}
        if belly:
            # A belly holds the cloth taut before it: there is no slack on it, and what falls beside it falls from there.
            told["chest"], told["waist"], told["falls"], told["ways"]["falls"] = 0.45 * told["chest"], 0.0, 1.0 if side == more else 0.35, 1
        for line, *rest in side_of(chance, table, much, told):
            trunk.append((line * ((-1, 1) if side else (1, 1)), *rest))
        told = {"ways": {place: int(order[f"arm {place}"][side]) for place in kinds}}
        arms["Right" if side else "Left"] = side_of(chance, kinds, much, told)
    return trunk, arms


def stands(folds, turn, up, wide, heights):
    """How far the folds stand out (metres) at places `turn` degrees round a trunk or an arm `wide` metres thick, and `up` metres high; `heights`: at which of these the marks 0, 1, 2 … of a line lie. Seen across a fold comes up
    slowly from above, breaks over a narrow back and goes in at once under it, where its hollow lies."""
    out = np.zeros(turn.shape)
    u, around = np.asarray(turn, float) / 360 % 1.0, np.full(turn.shape, 2 * np.pi * wide)
    for line, high, broad, sharp, pulled in folds:
        steep = np.ptp(line[:, 0]) < 25
        # (Past the hem the marks go on as they came.)
        marks = np.interp(line[:, 1], *zip(*heights)) + np.minimum(line[:, 1] - heights[0][0], 0) * 0.10
        line = np.stack([line[:, 0] / 360, marks], axis=1)
        some = np.flatnonzero(((up > marks.min() - 5 * broad) & (up < marks.max() + 6 * broad)).ravel())
        if not len(some):
            continue
        far, along = lies_at(line, u.ravel()[some], up.ravel()[some], around.ravel()[some])
        grows = 0.70 + (0.9 if pulled else 0.3) * along
        much = 1.25 * eased(along / 0.22) * (1 - along) ** 0.80 if pulled else eased(along / 0.40) if steep else np.sin(np.pi * np.clip(along, 0, 1) ** 0.8) ** 0.9
        tip = 0.001 * (9.0 - 7.5 * sharp) * grows
        # (One that falls has no upper side: it is as steep on both.)
        slope = broad * grows * (0.85 if steep else np.where(far > 0, 1.10, 0.55))
        ridge = np.exp(-(np.hypot(far, tip) - tip) / slope)
        low = 0.75 * broad * grows + 0.35 * tip
        hollow = 0.30 * (np.exp(-((far + 2.6 * low) / (1.2 * low)) ** 2) + np.exp(-((far - 2.6 * low) / (1.2 * low)) ** 2)) if steep else 0.55 * np.exp(-((far + 1.9 * low) / (0.95 * low)) ** 2)
        out.ravel()[some] += high * much * (ridge - hollow) * eased(1.6 * (1 - np.abs(far) / (5.5 * broad)))
    return out


# ---- where a place lies

def modelled(cloth, m, how, follow, look):
    """Tells the cloth its folds, once it is cut and hangs. Nothing of it moves yet: that is for `mesh_of` below."""
    m.soft = []
    stood = standing(cloth.at, follow, look)
    trunk = np.unique(np.concatenate([m.front[m.front >= 0], m.back[m.back >= 0]]))
    low, pit, neck = stood[m.front[0], 2].mean(), m.hole[:, 2].min(), stood[m.neck][:, 2].min()
    waist = low + 0.45 * (pit - low)
    belt = trunk[np.abs(stood[trunk, 2] - waist) < 0.06]
    middle = np.append((stood[belt, :2].min(axis=0) + stood[belt, :2].max(axis=0)) / 2, 0)
    long = bool(how.get("long"))
    told = cloth.modelled = SimpleNamespace(low=low, pit=pit, middle=middle, wide=np.linalg.norm((stood[belt] - middle)[:, :2], axis=1).mean(), heights=((0, low), (1, waist), (2, pit), (3, max(neck, pit + 0.06))),
                                            calm=0.35 if how.get("closes") is not None or "collar_columns" in how else 1.0, stood=stood, rest=cloth.at.copy(), arms={}, look=look, seed=seed_of(look, how), into=INTO)
    told.trunk, folds = chosen(told.seed, float(how["modelled"]), long, bool(how.get("paunch")), look.sex == "female")
    told.held = stood[np.unique(np.concatenate([m.neck, m.left, m.right]))]
    # Where the side seams run, seen from the middle (height, degrees): on who has a belly that lies far in front, and they well behind the side.
    rows = m.front[(m.front[:, [0, -1]] >= 0).all(axis=1)][:, [0, -1]]
    ends = stood[rows]
    order = np.argsort(ends[..., 2].mean(axis=1))
    told.seam = ends[..., 2].mean(axis=1)[order], np.degrees(np.arctan2(np.abs(ends[..., 0] - middle[0]), middle[1] - ends[..., 1])).mean(axis=1)[order]
    for name, side in (("left", "Left"), ("right", "Right")):
        if name not in cloth.pieces:
            continue
        grid = cloth.pieces[name].grid
        shoulder, elbow, wrist = (look.joints[side + bone] for bone in ("Arm", "ForeArm", "Hand"))
        some = np.unique(grid[grid >= 0])
        arm = SimpleNamespace(bones=(shoulder, elbow, wrist), folds=folds[side])
        rim = np.intersect1d(some, trunk)
        _, up, _, size = round_the_arm(cloth.at[some], arm)
        ends = round_the_arm(cloth.at[np.unique(grid[0][grid[0] >= 0])], arm)[1]
        arm.end, arm.pit, arm.wide = ends.mean(), round_the_arm(cloth.at[rim], arm)[1].min(), float(np.median(size))
        middle_ = 0.0 if arm.end < -0.03 else (arm.end + arm.pit) / 2
        arm.heights = ((0, arm.end), (1, middle_), (2, arm.pit), (3, arm.pit + 0.08))
        arm.held = cloth.at[rim]
        told.arms[side] = arm


def round_the_arm(at, arm):
    """Of places at rest: how many degrees round the arm (0 in front, 90 its outer side), how far up it from the elbow (metres), which way out of it is, and how far off its middle."""
    shoulder, elbow, wrist = arm.bones
    told = []
    for one, two, begins in ((elbow, shoulder, True), (wrist, elbow, False)):
        way = unit(two - one)
        gone = (at - one) @ way
        off = at - one - np.clip(gone, 0 if begins else -np.inf, np.inf if begins else np.linalg.norm(two - one))[..., None] * way
        front = unit(np.array((0.0, -1.0, 0.0)) + way * way[1])
        outer = np.cross(front, way)
        told.append((np.linalg.norm(off, axis=-1), off, off @ (outer if outer[2] > 0 else -outer), off @ front, gone if begins else gone - np.linalg.norm(two - one)))
    # (From the one bone to the other evenly: with a step at the elbow the cloth of the crook was turned over.)
    share = eased(0.5 + (told[1][0] - told[0][0]) / 0.030 + (told[0][4] + told[1][4]) / 0.060)
    mix = lambda one, two: share.reshape(share.shape + (1,) * (one.ndim - share.ndim)) * one + (1 - share.reshape(share.shape + (1,) * (one.ndim - share.ndim))) * two
    size, off, aside, ahead, up = (mix(one, two) for one, two in zip(*told))
    return np.degrees(np.arctan2(aside, ahead)), up, off / np.maximum(np.linalg.norm(off, axis=-1), 1e-9)[..., None], size


def away(at, held):
    """How far places are from the nearest of `held`."""
    flat = at.reshape(-1, 3)
    return np.concatenate([np.sqrt(((some[:, None] - held[None]) ** 2).sum(axis=-1)).min(axis=1) for some in np.array_split(flat, len(flat) // 4000 + 1)]).reshape(at.shape[:-1])


def held_in(out, into):
    """What folds come to at most: out as far as `OUT`, going flat before that, and in by `into`."""
    out = out + AIR
    return np.where(out > 0, OUT * np.tanh(out / OUT), -into * np.tanh(-out / into))


def on_the_trunk(at, told):
    """How far out each place of the trunk goes (metres), for places as one stands."""
    turn = np.degrees(np.arctan2(at[..., 0] - told.middle[0], told.middle[1] - at[..., 1]))
    up = at[..., 2]
    out = stands(told.trunk, turn, up, told.wide, told.heights)
    # None at the seam of a sleeve and at the neck, less down the middle of a shirt, where its buttons are.
    # (And in the outline, at the side seams, all the breaks of the waist one over the other were a crumpled bag. Right under the arm as well: with that up, the thick end of a fold to the shoulder blade was a horn there.)
    out = out * (1 - 0.90 * eased((32 - np.abs(np.abs(turn) - np.interp(up, *told.seam))) / 18) * eased((told.pit + 0.010 - up) / 0.030)) * (told.calm + (1 - told.calm) * eased((np.abs(turn) - 5) / 14))
    free, waist = eased((away(at, told.held) - 0.004) / 0.030), told.heights[1][1]
    chest = eased((up - waist) / 0.10)
    out = held_in(out, told.into[1] + (told.into[0] - told.into[1]) * chest)
    # (At the hem not in at all: there it lies close on what the legs wear, and that came through as a nick.)
    return free * np.where(out < 0, out * eased((up - told.low - 0.02) / 0.05), out)


def on_an_arm(at, told, side):
    """The same for a sleeve, at rest: (how far out, which way)."""
    arm = told.arms[side]
    turn, up, ways, _ = round_the_arm(at, arm)
    out = stands(arm.folds, turn, up, arm.wide, arm.heights)
    # (Flat at its end too, when it is short.)
    ends = eased((up - arm.end - 0.005) / 0.080) if arm.end > -0.03 else 1.0
    return ends * eased((away(at, arm.held) - 0.004) / 0.028) * held_in(out, told.into[1]), ways


# ---- the finer net

def parted_again(net, how):
    """A net with the new places of `toon_finer` in it: {at, pieces, uv, follow}, one place for what lies along a seam in both its pieces."""
    places = toon_finer.parted_places(net, how)
    at, follow, spots, grids, uv = [], [], [], {}, {}
    start = 0
    for name, piece in net.pieces.items():
        g, (up, across), fine = piece.grid, how[name], places[name]
        good = np.isfinite(fine).all(axis=-1)
        grids[name] = np.full(good.shape, -1)
        grids[name][good] = np.arange(int(good.sum())) + start
        start += int(good.sum())
        at.append(fine[good])
        there = (g >= 0)[..., None]
        follow.append(np.nan_to_num(toon_finer.spread_out(np.where(there, net.follow[g], np.nan), up, across)[good]))
        uv[name] = toon_finer.spread_out(np.where(there, net.uv[name], np.nan), up, across)
    at, follow = np.concatenate(at), np.concatenate(follow)
    _, first, same = np.unique(np.round(at, 7), axis=0, return_index=True, return_inverse=True)
    same = np.append(same.ravel(), -1)
    return SimpleNamespace(at=at[first], follow=follow[first], uv=uv, pieces={name: SimpleNamespace(grid=same[grid]) for name, grid in grids.items()})


def finer_net(cloth, sheet, follow):
    """The whole garment on the finer net, before its folds."""
    return parted_again(SimpleNamespace(at=cloth.at, follow=follow, uv={name: sheet.uv(name) for name in cloth.pieces}, pieces=cloth.pieces), toon_finer.parted(cloth, NET))


def mesh_of(cloth, sheet, follow):
    """The garment as a mesh, as `toon_tailor.mesh_of` gives it, on the finer net and with its folds."""
    from toon_skirts import at_rest
    told = cloth.modelled
    net = finer_net(cloth, sheet, follow)
    of = lambda names: np.unique(np.concatenate([net.pieces[name].grid.ravel() for name in names] + [[-1]]))[1:]
    trunk = of(["front", "back"])
    every, done, out = of(net.pieces), [], np.zeros(len(net.at))
    for side in told.arms:
        some = np.setdiff1d(of([name for name in net.pieces if name.split(" ")[0] == side.lower()]), trunk)
        far, ways = on_an_arm(net.at[some], told, side)
        net.at[some] += far[:, None] * ways
        out[some] = far
        done.append(some)
    some = np.setdiff1d(every, np.concatenate([[-1], *done]))
    stood = standing(net.at[some], net.follow[some], told.look)
    way = unit((stood - told.middle) * (1, 1, 0))
    out[some] = on_the_trunk(stood, told)
    net.at[some] = at_rest(stood + out[some][:, None] * way, net.follow[some], told.look)
    apart = SimpleNamespace(at=net.at, pieces=net.pieces)
    care = with_care(net)
    points, faces, uv, weights = toon_tailor.mesh_of(apart, SimpleNamespace(uv=lambda name: net.uv[name]), np.concatenate([toon_tailor.strongest(net.follow), out[:, None], care[:, None]], axis=1))
    return toon_lighter.lighter(points, split(faces, weights[:, -2]), uv, weights[:, :-2], MANY, weights[:, -1], bends=BENDS)


def with_care(net):
    """How much a point counts when there are to be fewer: more at the hem, the cuffs and the neck, whose lines are seen, and all of a button, and of the hem with the cloth under it: it lies on that by a millimetre, and with other
    triangles in the one than in the other that came through it as a dark tooth. So may the front under the placket."""
    care = np.ones(len(net.at))
    parts = {name: np.unique(piece.grid[piece.grid >= 0]) for name, piece in net.pieces.items()}
    for name, some in parts.items():
        if name not in ("front", "back", "left", "right"):
            care[some] = HEMS
    if "placket" in parts:
        side, high = np.ptp(net.at[parts["placket"]], axis=0)[0] / 2 + 0.008, net.at[parts["placket"]]
        under = parts["front"][np.abs(net.at[parts["front"], 0] - high[:, 0].mean()) < side]
        care[under] = care[parts["placket"]] = 4 * HEMS
    for name, some in parts.items():
        if name.startswith("button") or name.endswith("hem roll"):
            care[some] = np.inf
        if name.endswith("hem roll"):
            # (Up to the first thread of the cloth above it.)
            over = parts[name.split(" ")[0]]
            care[over[net.at[over, 2] < net.at[some, 2].max() + 0.002]] = np.inf
            if name.startswith("front") and "placket" in parts:
                # (And the end of the strip with the buttons, where it goes over the hem: one place less, and the line of the hem had a nick there.)
                over = np.union1d(parts["placket"], under)
                care[over[net.at[over, 2] < net.at[some, 2].max() + 0.015]] = np.inf
    return care


def split(faces, out):
    """Every square as two triangles, cut between the two corners that stand alike far out: along a fold and not over it. Cut anyhow, one that runs aslant over so wide a net had teeth."""
    done = []
    for face in faces:
        if len(face) == 4 and np.ptp(out[face]) > 1e-4:
            a, b, c, d = face
            done += [[a, b, c], [a, c, d]] if abs(out[a] - out[c]) < abs(out[b] - out[d]) else [[a, b, d], [b, c, d]]
        else:
            done.append(face)
    return done


def told_on(sheet, cloth):
    """The hollows a breath darker, once the map is painted: lit from in front a fold is hardly seen. No line is drawn."""
    told = cloth.modelled
    names = ("front", "back", *(side.lower() for side in told.arms))
    drawn, _ = spread(sheet, np.concatenate([told.stood, told.rest], axis=1), names=names)
    high = np.zeros((sheet.size, sheet.size), np.float32)
    for name in names:
        box = sheet.part(name).box
        half = tuple(slice(one.start // 2, (one.stop + 1) // 2) for one in box)
        at, full = drawn[half].astype(float), np.zeros(drawn.shape[:2])
        full[half] = on_the_trunk(at[..., :3], told) if name in ("front", "back") else on_an_arm(at[..., 3:], told, name.capitalize())[0]
        high[box] = larger(full)[box]
    lower = SHADE * (0.6 * (high - blurred(high, 26)) + (high - blurred(high, 9)))
    light = np.clip(sheet.colour.mean(axis=2), 0, 1)
    sheet.colour *= (1 + np.clip(lower * (1 - 0.35 * light ** 2), -DARKEST, 0.05))[..., None].astype(np.float32)
