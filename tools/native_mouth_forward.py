"""How far the lips of somebody who speaks come forward, read from the flat picture alone.

    python tools/native_mouth_forward.py OUT.json READ.npz:TOKENS.json ...

`native_mouth.py` gives "forward_up" and "forward_low" out of the depth the landmarker guesses, and that depth hardly answers to round lips. But nobody holds the head quite still: on a head turned by an angle,
a point that lies further forward by z is seen z * sin(angle) further aside. So the pose of the head is taken from the flat places of the points that do not move in speech, and the middle of the lips, which has
no other reason to go aside, is laid out as: place = b + sin(angle) * (z + d), with one d for each group of vowels. d is how much further forward the lips are than in the spread vowels, in eye distances.
One speaker says little: the numbers are put together over the people, each weighed by how sure it is, and how sure is found by drawing the vowels anew (bootstrap).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_mouth  # noqa: E402

SPREAD = {"fr": ("i", "e", "ɛ", "a", "ɛ̃"), "pt": ("i", "e", "ɛ", "a", "ĩ", "ẽ")}
GROUPS = {"fr": {"round": ("y", "u", "ø", "œ", "o", "ɔ", "ɔ̃"), "y": ("y",), "ø œ": ("ø", "œ"), "u": ("u",), "o": ("o",), "ɔ": ("ɔ",), "ɔ̃": ("ɔ̃",), "ɑ̃": ("ɑ̃",)},
          "pt": {"round": ("u", "o", "ɔ", "õ", "ũ"), "u ũ": ("u", "ũ"), "o õ": ("o", "õ"), "ɔ": ("ɔ",), "ɐ": ("ɐ",), "ɐ̃": ("ɐ̃",)}}
LIPS = {"up": native_mouth.TOP, "low": native_mouth.BOTTOM}
DRAWS, FEWEST = 200, 8


def asides(seen, one):
    """For each token of `one`: its vowel, and for both lips (the share of depth that shows aside, the place aside), the mean over two moments of its middle."""
    face, _, _ = native_mouth.upright(seen["points"], seen["turns"])
    fine, times, still = np.isfinite(face[:, 0, 0]), seen["times"], np.array(native_mouth.STILL)
    head, flat = np.median(face[fine][:, still], axis=0), np.asarray(seen["points"], float)[:, :, :2] * (1, -1)
    out = []
    for token in one["tokens"]:
        long, found = token["to"] - token["from"], []
        for share in (0.35, 0.65):
            frame = int(np.argmin(np.abs(times - token["from"] - share * long - one["late"])))
            if not fine[frame]:
                continue
            fit = np.linalg.lstsq(np.c_[head, np.ones(len(head))], flat[frame, still], rcond=None)[0][:3].T
            u, size, v = np.linalg.svd(fit, full_matrices=False)
            pose, scale = u @ v, size.mean()
            zero = flat[frame, still].mean(axis=0) - scale * pose @ head.mean(axis=0)
            found.append([(pose[0, 2], (flat[frame, point, 0] - zero[0]) / scale - pose[0, 1] * face[frame, point, 1]) for point in LIPS.values()])
        if found:
            out.append((token["phone"], np.mean(found, axis=0)))
    return out


def forward(told, spread, group, seed=0):
    """{lip: [how much further forward in `group` than in `spread`, how sure]} of one speaker, or None with too few vowels."""
    chosen = [(phone in group, place) for phone, place in told if phone in spread or phone in group]
    is_in, place = np.array([a for a, _ in chosen], float), np.array([b for _, b in chosen])
    if is_in.sum() < FEWEST or (1 - is_in).sum() < FEWEST:
        return None
    draw, out = np.random.default_rng(seed), {}
    inside, outside = np.flatnonzero(is_in), np.flatnonzero(1 - is_in)
    for number, lip in enumerate(LIPS):
        turn, aside = place[:, number, 0], place[:, number, 1]
        rows = np.c_[np.ones(len(turn)), turn, turn * is_in]
        fits = [np.linalg.lstsq(rows[one], aside[one], rcond=None)[0][2] for one in (np.concatenate([draw.choice(inside, len(inside)), draw.choice(outside, len(outside))]) for _ in range(DRAWS))]
        out[lip] = [float(np.linalg.lstsq(rows, aside, rcond=None)[0][2]), float(np.std(fits))]
    return out


def together(people):
    """[mean, how sure, number of people] of [value, how sure] of several people, the surer ones weighing more, and the difference between the people counted into it."""
    value, sure = np.array(people, float).T
    weight = 1 / sure ** 2
    mean = (weight * value).sum() / weight.sum()
    apart = max(0.0, ((weight * (value - mean) ** 2).sum() - (len(value) - 1)) / (weight.sum() - (weight ** 2).sum() / weight.sum())) if len(value) > 1 else 0.0
    weight = 1 / (sure ** 2 + apart)
    return [round(float((weight * value).sum() / weight.sum()), 4), round(float(weight.sum() ** -0.5), 4), len(value)]


def main(arguments):
    held, language = {}, None
    for pair in arguments[1:]:
        read, tokens = pair.rsplit(":", 1)
        one = json.loads(Path(tokens).read_text(encoding="utf-8"))
        language, told = one["language"], asides(np.load(read), one)
        for name, group in GROUPS[language].items():
            found = forward(told, SPREAD[language], group)
            if found:
                held.setdefault(name, {})[one["speaker"]] = found
    out = {name: {**{lip: together([one[lip] for one in people.values()]) for lip in LIPS}, "people": {who: {lip: [round(x, 4) for x in one[lip]] for lip in LIPS} for who, one in people.items()}} for name, people in held.items()}
    Path(arguments[0]).write_text(json.dumps({language: out}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, row in out.items():
        print(name, "up", row["up"], "low", row["low"])


if __name__ == "__main__":
    main(sys.argv[1:])
