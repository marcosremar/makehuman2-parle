"""
    License information: data/licenses/makehuman_license.txt

    Where a man of our own (`toon_start`) has a beard on his skin: by the landmarks of his head and shares chosen by eye. A short beard with a clean upper edge from the ear to the moustache
    ("full"), a closed ring round the mouth ("goatee"), a moustache, a tuft on the chin, or what a day leaves. Places are counted in eye distances from the middle between the eyes (aside, back, up), `known` is `core/toon/shape.py`'s. Numpy alone.
"""
import numpy as np


def rise(low, high, value):
    share = np.clip((value - low) / (high - low), 0, 1)
    return share * share * (3 - 2 * share)


def curve(at, places, values):
    """A smooth line through some places, level past its ends: straight pieces between them drew a beard with corners."""
    places, values = np.array(places, float), np.array(values, float)
    long, steep = np.diff(places), np.diff(values) / np.diff(places)
    slope = np.concatenate([steep[:1], (steep[:-1] * long[1:] + steep[1:] * long[:-1]) / (long[1:] + long[:-1]), steep[-1:]])
    at = np.clip(at, places[0], places[-1])
    k = np.clip(np.searchsorted(places, at, side="right") - 1, 0, len(long) - 1)
    t = (at - places[k]) / long[k]
    return (1 + 2 * t) * (1 - t) ** 2 * values[k] + t * (1 - t) ** 2 * long[k] * slope[k] + t * t * (3 - 2 * t) * values[k + 1] + t * t * (t - 1) * long[k] * slope[k + 1]


# How far aside one sees the line of the mouth end, against the corner of the net behind it; and how far under the foot of the chin (`known.foot`, where it is foremost) the chin one sees ends.
SEEN, CHIN = 0.92, 0.10


def full(x, back, up, known, soft, thin=0.52):
    """Cheeks, chin and moustache: under a line that comes down before the ear, runs on over the jaw and up to the moustache. `thin`: how much thinner it stands on both sides of the tuft under the lower lip."""
    corner, mouth, under = known.corner[0], known.mouth, known.under
    # (The moustache stands over it as a low hill, and beside the mouth the line comes down close to its corner.)
    top = min(mouth + 0.205, under - 0.035)
    front = curve(x, (0, 0.10, corner * 0.70, corner + 0.05, corner + 0.24), (top - 0.012, top, top - 0.022, mouth + 0.105, mouth + 0.05))
    ear = known.lobe[1] - 0.03
    # One line from the corner of the mouth to the front of the ear, a little hollow, and all under it is beard.
    lobe = max(mouth + 0.42, known.lobe[2] + 0.12)
    along = np.clip((back - known.corner[1] - 0.05) / (ear - 0.01 - known.corner[1]), 0, 1)
    # (Right before the ear it goes up a little: there it meets what is left of the sideburn.)
    side = mouth + 0.10 + (lobe - mouth - 0.10) * along - 0.03 * np.sin(np.pi * along) + 0.09 * rise(0.84, 0.97, along)
    edge = np.where(x > corner + 0.05, np.maximum(front, side), front)
    # Behind it goes from under the lobe in one bow round the corner of the jaw and under it to the throat. (On down the neck it was a dark flap from the side, by the marks of the jaw a row of steps; cut in a slant from the front of the ear it left the corner of the jaw bare.)
    down = np.clip((known.lobe[2] + 0.04 - up) / (known.lobe[2] + 0.04 - known.foot[2]), 0, 1.2)
    behind = ear + curve(down, (0, 0.09, 0.17, 0.27, 0.40, 0.58, 0.74, 0.88, 1.0, 1.2), (0.03, 0.045, 0.085, 0.125, 0.11, 0.02, -0.14, -0.42, -0.80, -1.40))
    thin = 1 - thin * np.exp(-((x - 0.180) / 0.068) ** 2 - ((up - mouth + 0.250) / 0.095) ** 2) * rise(0.45, 0.20, back)
    # (As far back as the front of the lobe, however broad the face is there: told by how far aside a place lies, a broad one had none before the ear.)
    return rise(-soft, soft, edge - up) * rise(-0.26, -0.16, up - known.foot[2]) * rise(-0.025, 0.035, behind - back) * thin


def goatee(x, back, up, known, soft):
    """A ring close round the mouth: a narrow moustache that follows the upper lip, a band that begins at each corner and is broadest a little under it, and the whole chin; bare skin under the lower lip, from band to band."""
    corner, mouth, low = SEEN * known.corner[0], known.mouth, known.foot[2] - CHIN
    deep, down = mouth - low, np.clip((mouth - up) / (mouth - low), 0, 1.1)
    wide = corner + curve(down, (0, 0.13, 0.30, 0.50, 0.70, 0.86, 1.0, 1.1), (-0.005, 0.040, 0.064, 0.050, -0.005, -0.105, -0.240, -0.38))
    bare = curve(down, (0, 0.20, 0.38, 0.50, 0.58), (corner - 0.050, corner - 0.060, corner - 0.090, corner - 0.140, 0.0))
    # (The bare patch ends a little higher in the middle, where the tuft under the lip begins.)
    foot = mouth - deep * (0.48 - 0.06 * np.exp(-(x / 0.13) ** 2) - 0.16 * np.clip(x / (corner - 0.09), 0, 1) ** 5)
    beard = rise(-soft, soft, wide - x) * (1 - rise(-soft, soft, bare - x) * rise(-1.6 * soft, 1.6 * soft, up - foot)) * rise(-soft, soft, mouth - 0.006 - up)
    over = band(x, up, known, soft, corner, (0, 0.12, 0.33, 0.55, 0.76, 0.90, 1.0), (0.172, 0.182, 0.182, 0.160, 0.114, 0.060, 0.004), (0.122, 0.120, 0.112, 0.084, 0.044, 0.014, -0.004), notch=0.010)
    # (Seen from the side it is cut off a little behind the front of the chin: farther back it ran out in a wedge under the jaw.)
    return np.maximum(beard, over) * rise(known.foot[1] + 0.42, known.foot[1] + 0.26, back) * rise(-0.10, -0.02, up - low - 0.30 * np.clip(back - known.foot[1] - 0.10, 0, 1.6))


def band(x, up, known, soft, end, along, upper, lower, notch=0.0):
    """Hair over the upper lip, to `end` aside: its upper and its lower edge over the line of the mouth, told at shares `along` of the way there; `notch`: how deep it is parted in the middle."""
    high = curve(x / end, along, upper) - notch * np.exp(-(x / 0.022) ** 2)
    return rise(-soft, soft, up - known.mouth - curve(x / end, along, lower)) * rise(-soft, soft, known.mouth + high - up) * rise(end + soft, end - soft, x)


def stubble(x, back, up, known, soft):
    """What a day leaves: the full beard, without an edge."""
    return full(x, back, up, known, 3 * soft, 0.0)


def moustache(x, back, up, known, soft, size=1.0, wide=0.0):
    """Over the upper lip from corner to corner, fullest in the middle and round at its hanging ends. A larger one (`size`) grows down over the lip, at 1.8 as far as the line of the mouth; `wide`: how much farther aside it ends.
    (Its upper edge stays clear of the foot of the nose: higher up it went into the nostrils and stood there as two white spikes.)"""
    lies, most = 1 - 1.2 * (size - 1), known.under - known.mouth - 0.022
    return band(x, up, known, soft, SEEN * known.corner[0] - 0.02 + 0.06 * (size - 1) + wide, (0, 0.12, 0.40, 0.62, 0.84, 1.0), np.minimum(np.array((0.200, 0.200, 0.188, 0.152, 0.094, 0.024)) + 0.03 * (size - 1), most),
                np.array((0.118, 0.112, 0.092, 0.060, 0.018, 0.002)) * lies - 0.01 * (size - 1), notch=0.005) * rise(0.75, 0.45, back)


def thin_moustache(x, back, up, known, soft):
    """No more than a line right over the lip, parted in the middle."""
    return band(x, up, known, 0.6 * soft, SEEN * known.corner[0] - 0.02, (0, 0.20, 0.40, 0.65, 0.87, 1.0), (0.158, 0.162, 0.153, 0.122, 0.070, 0.016), (0.134, 0.134, 0.119, 0.083, 0.036, 0.004)) * rise(0.004, 0.018, x) * rise(0.75, 0.45, back)


def chin_tuft(x, back, up, known, soft):
    """The chin alone: a dome that begins well under the lip and reaches the foot of the chin."""
    low = known.foot[2] - CHIN
    down = np.clip((known.mouth - up) / (known.mouth - low), 0, 1.1)
    wide = curve(down, (0.40, 0.43, 0.46, 0.52, 0.64, 0.82, 0.94, 1.05), (-0.05, 0.0, 0.075, 0.130, 0.180, 0.225, 0.238, 0.205))
    return rise(-1.5 * soft, 1.5 * soft, wide - x) * rise(0.45, 0.25, back) * rise(-0.10, -0.02, up - low - 0.30 * np.clip(back - known.foot[1] - 0.10, 0, 1.6))


KINDS = {"full": full, "goatee": goatee, "stubble": stubble, "moustache": moustache, "thin moustache": thin_moustache, "chin tuft": chin_tuft}


def share(local, known, beard):
    """How much of the colour of the beard each place has (n)."""
    kind = KINDS.get(beard.get("kind"))
    if kind is None:
        return np.zeros(len(local))
    # (A white beard is all white: the skin does not shine through beside its tuft.)
    grey = kind in (full, moustache) and np.mean(beard.get("colour", 0)) > 110
    more = {"size": beard.get("size", 1.0), "wide": beard.get("wide", 0.0)} if kind is moustache else {"thin": 0.0} if grey else {}
    x, back, up = np.abs(local[:, 0]), local[:, 1], local[:, 2]
    # Short hair: fine short grains, a little longer than broad, of two sizes; at the edge they stand thinner and the skin shines through. (Long ones looked combed down.)
    fine = np.clip(0.5 + 1.5 * (0.55 * grain(local, 0.009, 0.015) + 0.45 * grain(local, 0.017, 0.024) - 0.5), 0, 1)
    # (All but the stubble are cut clean: a little ragged and next to no fading, or a small moustache is gone.)
    much = kind(x, back, up + (0.018 if kind is stubble else 0.012 if kind is full else 0.007) * (fine - 0.5), known, 0.042 if kind is stubble else 0.036 if kind is full else 0.018 if kind is goatee else 0.013, **more)
    if grey and beard.get("hairs"):
        return np.clip(much * (0.80 + 0.30 * fine), 0, 0.97)
    return np.clip((0.98 if grey else beard.get("strength", 0.8)) * much * (0.96 if grey else 0.45 + 0.80 * fine if kind is stubble else 0.76 + 0.30 * fine + 0.06 * (much > 0.98)), 0, 1)


def grain(local, wide, tall):
    """A number of chance (0 to 1) for each little cell of the skin, soft from one to the next."""
    around = np.arctan2(local[:, 0], 0.6 - local[:, 1])
    at = np.stack([around / wide, local[:, 2] / tall + 0.37 * np.sin(around * 40)], axis=1)
    low = np.floor(at)
    share = at - low
    share = share * share * (3 - 2 * share)
    chance = lambda right, over: np.modf(np.abs(np.sin((low[:, 0] + right) * 12.9898 + (low[:, 1] + over) * 78.233) * 43758.5453))[0]
    return ((chance(0, 0) * (1 - share[:, 0]) + chance(1, 0) * share[:, 0]) * (1 - share[:, 1]) + (chance(0, 1) * (1 - share[:, 0]) + chance(1, 1) * share[:, 0]) * share[:, 1])


def colour(local, known, beard):
    """The colour of the beard at each place (n x 3): a light on the ball of the chin and along the cheek, darker under the jaw and right under the lip, so that one sees the form."""
    chin = np.exp(-(local[:, 0] / 0.22) ** 2 - ((local[:, 2] - known.foot[2] - 0.17) / 0.10) ** 2)
    cheek = 0.45 * np.exp(-((local[:, 1] - 0.55) / 0.35) ** 2 - ((local[:, 2] - known.mouth + 0.10) / 0.20) ** 2)
    under = rise(known.foot[2] + 0.10, known.foot[2] - 0.10, local[:, 2])
    lip = np.exp(-(local[:, 0] / 0.16) ** 2 - ((local[:, 2] - known.mouth + 0.17) / 0.035) ** 2)
    light = 1.20 + 0.30 * chin + 0.35 * cheek - 0.30 * under - 0.25 * lip + 0.16 * (grain(local, 0.010, 0.020) - 0.5)
    told = np.array(beard["colour"], float)
    if told.mean() > 110 and beard.get("hairs"):
        # Told `hairs`: single ones, light over dark, longer than broad, so that a white beard is hair and no foam. The skin comes through a little (`share`).
        hair = 0.6 * grain(local, 0.007, 0.050) + 0.4 * grain(local, 0.015, 0.028)
        return np.minimum(told * (1.05, 1.0, 1.03) * ((0.54 + 0.18 * light) * (0.76 + 0.48 * hair))[:, None], 242)
    if told.mean() > 110:
        # A grey one is cool and as bright as the hair, or the light of the photographs makes it yellow.
        return np.minimum(told * (1.15, 1.10, 1.21) * (0.80 + 0.17 * light[:, None]), 238)
    return told * light[:, None]
