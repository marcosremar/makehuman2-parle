"""How the mouth of somebody who speaks moves: read from a video with the MediaPipe face landmarker, and cut into the vowels that are said.

    python tools/native_mouth.py read VIDEO OUT.npz [--from S] [--to S] [--crop LEFT,TOP,RIGHT,BOTTOM] [--model face_landmarker.task]
    python tools/native_mouth.py hear SOUND.wav WORDS.json --language pt|en|fr            (faster-whisper; the sound: ffmpeg -nostdin -i VIDEO -ac 1 -ar 16000 SOUND.wav)
    python tools/native_mouth.py phones SOUND.wav WORDS.json PHONES.json --language ...    (Montreal Forced Aligner; how it is started here: the variable MFA, "mfa" if not set)
    python tools/native_mouth.py vowels READ.npz PHONES.json OUT.json --speaker NAME --language pt|en|fr
    python tools/native_mouth.py look VIDEO READ.npz TOKENS.json      (does the landmarker see this mouth open? see `look`)
    python tools/native_mouth.py photos VIDEO READ.npz TOKENS.json FOLDER [--each 3]
    python tools/native_mouth.py table OUT.json TOKENS.json...        (the table, and under "curves" the mean course of each vowel)

Only numbers leave a video: distances between points of the face, in shares of the distance between the outer corners of the speaker's eyes ("eyes"), with the turn of the head taken out. The points are
measured themselves. A video is refused whose lips do not meet in the "p", "b" and "m" of its sound: then the face is not that of the voice (a listener beside the speaker, a voice from outside the
picture). Where such a voice only asks between the answers, its stretches of speech are left out: the lips of the one who listens keep still in them. Frames with two faces are left out; `--crop` (shares of the picture) takes one of two people. The ready weights of the landmarker (`mouthPucker`, `mouthFunnel`, `jawOpen`) are kept only to be compared: they stay near nothing for lips that are plainly round.

PHONES.json: [{"phone": "a", "from": seconds, "to": seconds, "word": "casa"}, ...], every phone, not only the vowels.
The table has each vowel twice: "all" as it comes in running speech, and "clear" for the longest third of each speaker, where the mouth has the time to arrive
(but for those before a pause: they are long because the voice runs out, with a mouth that closes).
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import unicodedata
import wave
from pathlib import Path

import numpy as np

# Points of the landmarker (478 of a face). Left and right are those of the picture.
EYES = (33, 263)
STILL = (33, 133, 362, 263, 168, 6, 197, 195, 127, 356, 10, 151, 9, 8)
CORNERS, INNER_CORNERS = (61, 291), (78, 308)
TOP, UNDER_TOP, OVER_BOTTOM, BOTTOM = 0, 13, 14, 17
CHIN, BRIDGE = 152, 168
WEIGHTS = ("jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthStretchLeft", "mouthStretchRight", "mouthSmileLeft", "mouthSmileRight")
MEASURES = ("wide", "wide_in", "open", "open_out", "upper", "lower", "jaw", "forward_up", "forward_low", "corner_forward", "corner_up")
# Heads turned further than this (degrees) are left out: the depth of the points is a guess of the landmarker, and the width of a mouth seen from the side is all depth.
TURNED = 25.0
# Steps of a curve, and how long before and after the vowel it reaches (seconds). As in the library of the game.
STEPS, AROUND = 20, 0.12
SHORTEST = 0.05
# A vowel longer than this is a mistake of the aligner, which lays the sound over a pause: they would all land in "clear", the longest third.
LONGEST = 0.8
# A face smaller than this (pixels between the outer corners of the eyes) is too small to measure lips on.
SMALLEST = 90
# How much of the usual opening may be left in "p", "b" and "m".
STILL_OPEN = 0.5
# Speech is cut into stretches at pauses of this length (seconds). In a stretch of another voice the lips of the face move slower than this share of their speed in its own (seen: 0.27 at most, against 0.36).
PAUSE, MOVES = 0.3, 0.32
LIPS_MEET = ("p", "b", "m", "pʰ", "bʲ", "pʲ", "mʲ")
QUIET = ("", "sil", "sp", "spn", "<eps>")


# What the aligner calls its models: of the sound, of the words, and of the spelling of words it does not know.
MODELS = {"pt": ("portuguese_mfa", "portuguese_brazil_mfa", "portuguese_brazil_mfa"), "en": ("english_mfa", "english_us_mfa", "english_us_mfa"), "fr": ("french_mfa", "french_mfa", "french_mfa")}
# A phone to which the voice of MODELS gives one and the same length, too short to measure (0.02 s for every "ʊ" of English): where it is comes out right, its length is taken from a second voice, which calls it so.
SECOND = {"en": ("english_us_arpa", "english_us_arpa", "english_us_arpa")}
MENDED = {"en": {"ʊ": "UH"}}
# Speech the transcriber is less sure of than this is left out.
SURE = 0.6


def hear(sound, out, language, model="large-v3-turbo"):
    """The words of a sound file (mono, 16 000 a second) and when they are said."""
    from faster_whisper import WhisperModel
    film = wave.open(str(sound))
    samples = np.frombuffer(film.readframes(film.getnframes()), np.int16).astype(np.float32) / 32768
    parts, _ = WhisperModel(model, device="cpu", compute_type="int8").transcribe(samples, language=language, word_timestamps=True, vad_filter=True, condition_on_previous_text=False)
    said = [{"text": part.text.strip(), "words": [(word.word.strip(), round(word.start, 2), round(word.end, 2), round(word.probability, 2)) for word in part.words]} for part in parts]
    Path(out).write_text(json.dumps(said, ensure_ascii=False, indent=0), encoding="utf-8")
    return said


def align(here, parts, models):
    """The pieces of sound in `here`/in with their words, aligned with one voice of the aligner: every phone."""
    voice, book, spelling = models
    subprocess.run([*shlex.split(os.environ.get("MFA", "mfa")), "align", str(here / "in"), book, voice, str(here / voice), "--g2p_model_path", spelling, "--output_format", "json", "--clean",
                    "--single_speaker", "-j", "2", "--quiet", "--beam", "20", "--retry_beam", "80"], check=True)
    found = []
    for number, start in parts:
        file = here / voice / "one" / f"{number:04d}.json"
        if file.exists():
            tiers = json.loads(file.read_text(encoding="utf-8"))["tiers"]
            for begin, end, phone in tiers["phones"]["entries"]:
                word = next((entry[2] for entry in tiers["words"]["entries"] if entry[0] <= begin + 1e-3 and end <= entry[1] + 1e-3), None)
                found.append({"phone": unicodedata.normalize("NFC", phone), "from": round(start + begin, 3), "to": round(start + end, 3), "word": word})
    return found


def mended(found, second, names):
    """`found` with the phones of `names` as long as a `second` voice has them ({name here: name there, without the number of the stress}), at least SHORTEST, and their neighbours cut back to that."""
    found = [dict(phone) for phone in found]
    for at, phone in enumerate(found):
        if phone["phone"] not in names:
            continue
        middle = (phone["from"] + phone["to"]) / 2
        same = [other for other in second if other["phone"].rstrip("012") == names[phone["phone"]] and other["from"] - 0.05 <= middle <= other["to"] + 0.05]
        begin, end = (same[0]["from"], same[0]["to"]) if same else (phone["from"], phone["to"])
        more = max(SHORTEST + 0.002 - (end - begin), 0) / 2
        phone["from"], phone["to"] = round(begin - more, 3), round(end + more, 3)
        if at and found[at - 1]["to"] > phone["from"]:
            found[at - 1]["to"] = max(phone["from"], found[at - 1]["from"])
        if at + 1 < len(found) and found[at + 1]["from"] < phone["to"]:
            found[at + 1]["from"] = min(phone["to"], found[at + 1]["to"])
    return found


def phones(sound, words, out, language):
    """When each phone is said, by the Montreal Forced Aligner. Its files lie beside `out`."""
    here = Path(out).with_suffix(".mfa")
    shutil.rmtree(here, ignore_errors=True)
    (here / "in" / "one").mkdir(parents=True)
    film = wave.open(str(sound))
    rate, parts = film.getframerate(), []
    for number, part in enumerate(json.loads(Path(words).read_text(encoding="utf-8"))):
        if not part["words"] or np.mean([word[3] for word in part["words"]]) < SURE:
            continue
        start, stop = max(part["words"][0][1] - 0.25, 0), part["words"][-1][2] + 0.25
        film.setpos(int(start * rate))
        with wave.open(str(here / "in" / "one" / f"{number:04d}.wav"), "wb") as piece:
            piece.setparams((1, 2, rate, 0, "NONE", ""))
            piece.writeframes(film.readframes(int((stop - start) * rate)))
        (here / "in" / "one" / f"{number:04d}.lab").write_text(" ".join(word[0] for word in part["words"]), encoding="utf-8")
        parts.append((number, start))
    found = align(here, parts, MODELS[language])
    if language in MENDED:
        found = mended(found, align(here, parts, SECOND[language]), MENDED[language])
    Path(out).write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    return found


def read(video, start, stop, model, crop=(0, 0, 1, 1)):
    import cv2
    import mediapipe as mp
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.VIDEO, num_faces=2,
                                           output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    film = cv2.VideoCapture(str(video))
    rate = film.get(cv2.CAP_PROP_FPS)
    film.set(cv2.CAP_PROP_POS_MSEC, 1000 * start)
    times, points, turns, weights, last = [], [], [], [], -1
    with vision.FaceLandmarker.create_from_options(options) as finder:
        while True:
            good, picture = film.read()
            at = film.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not good or (stop and at > stop):
                break
            whole = picture.shape[:2]
            aside, down = int(crop[0] * whole[1]), int(crop[1] * whole[0])
            picture = np.ascontiguousarray(picture[down:int(crop[3] * whole[0]), aside:int(crop[2] * whole[1])])
            stamp = max(int(1000 * at), last + 1)
            last = stamp
            seen = finder.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)), stamp)
            times.append(at)
            if len(seen.face_landmarks) != 1:
                points.append(np.full((478, 3), np.nan))
                turns.append(np.full((3, 3), np.nan))
                weights.append(np.full(len(WEIGHTS), np.nan))
                continue
            high, broad = picture.shape[:2]
            points.append(np.array([(p.x * broad + aside, p.y * high + down, p.z * broad) for p in seen.face_landmarks[0]]))
            turns.append(np.array(seen.facial_transformation_matrixes[0])[:3, :3])
            known = {shape.category_name: shape.score for shape in seen.face_blendshapes[0]}
            weights.append(np.array([known.get(name, np.nan) for name in WEIGHTS]))
    return dict(times=np.array(times), points=np.array(points, np.float32), turns=np.array(turns, np.float32), weights=np.array(weights, np.float32), rate=rate)


def upright(points, turns):
    """The points of each frame with the turn of the head taken out: x to the right, y up, z towards the one who looks, in eye distances, the bridge of the nose at nought. And the turn in degrees."""
    # The matrix goes with y up and z towards the camera; the points with y down and z away from it.
    turn = turns / np.linalg.norm(turns, axis=1, keepdims=True)
    flat = points * (1, -1, -1)
    out = np.einsum("fji,fpj->fpi", turn, flat - flat[:, [BRIDGE]])
    scale = np.linalg.norm(out[:, EYES[0]] - out[:, EYES[1]], axis=1)
    out = out / scale[:, None, None]
    # What the matrix leaves of the turn is taken out with the points that never move in speech, laid on the middle of all frames.
    fine = np.isfinite(out[:, 0, 0])
    still = np.array(STILL)
    for _ in range(3):
        middle = np.median(out[fine][:, still], axis=0)
        for frame in np.flatnonzero(fine):
            own = out[frame, still]
            a, b = own - own.mean(axis=0), middle - middle.mean(axis=0)
            u, size, v = np.linalg.svd(a.T @ b)
            size[2] *= np.sign(np.linalg.det(u @ v))
            u[:, 2] *= np.sign(np.linalg.det(u @ v))
            out[frame] = (out[frame] - own.mean(axis=0)) @ (u @ v) * (size.sum() / (a * a).sum()) + middle.mean(axis=0)
    aside = np.degrees(np.arcsin(np.clip(turn[:, 0, 2], -1, 1)))
    nod = np.degrees(np.arcsin(np.clip(turn[:, 1, 2], -1, 1)))
    return out, aside, nod


def measures(face):
    """{name: one number a frame} of upright points, in eye distances."""
    corner = (face[:, CORNERS[0]] + face[:, CORNERS[1]]) / 2
    return {"wide": np.linalg.norm(face[:, CORNERS[0]] - face[:, CORNERS[1]], axis=1), "wide_in": np.linalg.norm(face[:, INNER_CORNERS[0]] - face[:, INNER_CORNERS[1]], axis=1),
            "open": face[:, UNDER_TOP, 1] - face[:, OVER_BOTTOM, 1], "open_out": face[:, TOP, 1] - face[:, BOTTOM, 1],
            "upper": face[:, TOP, 1] - face[:, UNDER_TOP, 1], "lower": face[:, OVER_BOTTOM, 1] - face[:, BOTTOM, 1], "jaw": -face[:, CHIN, 1],
            "forward_up": face[:, TOP, 2], "forward_low": face[:, BOTTOM, 2], "corner_forward": corner[:, 2], "corner_up": corner[:, 1]}


def spoken(phones, times):
    """Which frames lie in a phone, and which in quiet at least 0.15 s away from all of them."""
    loud = np.zeros(len(times), bool)
    near = np.zeros(len(times), bool)
    for phone in phones:
        if phone["phone"] in QUIET:
            continue
        loud |= (times >= phone["from"]) & (times < phone["to"])
        near |= (times >= phone["from"] - 0.15) & (times < phone["to"] + 0.15)
    return loud, ~near


def lag(opening, times, phones, usual):
    """How much later the picture is than the sound (seconds): where the lips are nearest to each other in the "p", "b" and "m" of the sound. And how much of the `usual` opening of the speech is then left."""
    middles = np.array([(p["from"] + p["to"]) / 2 for p in phones if p["phone"] in LIPS_MEET])
    if len(middles) < 8:
        return 0.0, None
    good = np.isfinite(opening)
    tries = np.arange(-0.30, 0.301, 0.01)
    left = np.array([np.nanmedian(np.interp(middles + by, times[good], opening[good])) for by in tries])
    low = left <= left.min() + 0.1 * max(usual - left.min(), 0)
    return float(tries[low].mean()), max(float(left.min()), 0.0) / usual if usual > 0.005 else None


def own_voice(opening, times, phones):
    """The phones said by the face itself: those of the stretches between two pauses in which its lips open and close all the time. A question from outside the picture is a stretch in which they rest, or open once
    for a smile: so the middle speed counts, not how far they go."""
    good = np.isfinite(opening)
    stretches = []
    for phone in phones:
        if phone["phone"] in QUIET:
            continue
        if stretches and phone["from"] - stretches[-1][-1]["to"] < PAUSE:
            stretches[-1].append(phone)
        else:
            stretches.append([phone])
    speed = np.full(len(stretches), np.nan)
    for number, stretch in enumerate(stretches):
        inside = good & (times >= stretch[0]["from"]) & (times < stretch[-1]["to"])
        if inside.sum() >= 5:
            speed[number] = np.median(np.abs(np.interp(times[inside] + 0.05, times[good], opening[good]) - np.interp(times[inside] - 0.05, times[good], opening[good])))
    if not np.isfinite(speed).any():
        return phones
    usual = np.nanpercentile(speed, 75)
    return [phone for stretch, much in zip(stretches, speed) if not much < MOVES * usual for phone in stretch]


def frozen(seen):
    """Which frames show a still picture of the face (a board between two talks): the head of somebody alive drifts by more than a hundredth of the eye distance in three and a half seconds."""
    times, places = seen["times"], seen["points"][:, (*EYES, BRIDGE, CHIN), :2].mean(axis=1)
    size = np.nanmedian(np.linalg.norm(seen["points"][:, EYES[0], :2] - seen["points"][:, EYES[1], :2], axis=1))
    half = np.floor((times - times[0]) / 0.5).astype(int)
    middle = np.full((half.max() + 1, 2), np.nan)
    for number in np.unique(half[np.isfinite(places[:, 0])]):
        middle[number] = np.nanmean(places[half == number], axis=0)
    still = np.zeros(len(middle), bool)
    for number in range(len(middle) - 6):
        around = middle[number:number + 7]
        if np.isfinite(around).all() and np.ptp(around, axis=0).max() < 0.01 * size:
            still[number:number + 7] = True
    return still[half]


def beside(phones, at, step):
    """The phone before (-1) or after (1) one, or "" at a pause. The aligner does not write the pauses down: they are gaps in the times."""
    if not 0 <= at + step < len(phones):
        return ""
    early, late = (phones[at], phones[at + step]) if step > 0 else (phones[at + step], phones[at])
    return phones[at + step]["phone"] if late["from"] - early["to"] < 0.04 else ""


def tokens(seen, phones, speaker, language, vowels):
    face, aside, nod = upright(seen["points"], seen["turns"])
    times, value = seen["times"], measures(face)
    size = np.linalg.norm(seen["points"][:, EYES[0], :2] - seen["points"][:, EYES[1], :2], axis=1)
    good = np.isfinite(value["open"]) & (np.abs(aside) < TURNED) & (np.abs(nod) < TURNED) & (size >= SMALLEST)
    if good.sum() < 500:
        raise SystemExit(f"refused: only {good.sum()} of {len(times)} frames show one face, large enough and not turned away")
    all_of_them, phones = len(phones), own_voice(np.where(good, value["open"], np.nan), times, phones)
    loud, quiet = spoken(phones, times)
    late, left = lag(np.where(good, value["open"], np.nan), times, phones, float(np.median(value["open"][good & loud])) if (good & loud).any() else 0.0)
    if left is None or left > STILL_OPEN:
        raise SystemExit(f"refused: the lips do not meet in p, b and m ({left} of the usual opening is left; at most {STILL_OPEN})")
    shut = good & (value["open"] < 0.02)
    alive = quiet & shut & ~frozen(seen)
    rest = alive if alive.sum() >= 10 else quiet & shut if (quiet & shut).sum() >= 10 else shut if shut.sum() >= 10 else good & (value["open"] <= np.nanpercentile(value["open"][good], 10))
    base = {name: float(np.median(value[name][rest])) for name in MEASURES}
    out = []
    for at, phone in enumerate(phones):
        long = phone["to"] - phone["from"]
        if phone["phone"] not in vowels or not SHORTEST <= long <= LONGEST:
            continue
        inside = (times >= phone["from"] + late) & (times < phone["to"] + late)
        if inside.sum() < 1 or good[inside].mean() < 0.99:
            continue
        around = (times >= phone["from"] + late - AROUND - 0.05) & (times <= phone["to"] + late + AROUND + 0.05) & good
        if around.sum() < 4:
            continue
        core = np.linspace(phone["from"] + 0.35 * long, phone["to"] - 0.35 * long, 5) + late
        run = np.concatenate([[phone["from"] - AROUND], np.linspace(phone["from"], phone["to"], STEPS - 2), [phone["to"] + AROUND]]) + late
        middle = {name: float(np.mean(np.interp(core, times[around], value[name][around]))) for name in MEASURES}
        out.append({"phone": phone["phone"], "word": phone.get("word"), "from": phone["from"], "to": phone["to"], "speaker": speaker, "language": language,
                    "before": beside(phones, at, -1), "after": beside(phones, at, 1),
                    "middle": {name: round(number, 4) for name, number in middle.items()},
                    "curve": {name: np.round(np.interp(run, times[around], value[name][around]), 4).tolist() for name in MEASURES},
                    "weights": {name: round(float(np.interp(core[2], times[around], seen["weights"][around, number])), 3) for number, name in enumerate(WEIGHTS)}})
    said = good & loud
    reach = {name: [round(float(number), 4) for number in np.percentile(value[name][said], (5, 50, 95))] for name in MEASURES} if said.any() else {}
    return {"speaker": speaker, "language": language, "rest": base, "reach": reach, "late": round(late, 3), "shut_left": left, "frames": int(len(times)), "used": int(good.sum()),
            "loud": int(said.sum()), "other_voice": round(1 - len(phones) / max(all_of_them, 1), 3), "tokens": out}


def about_rest(token, rest):
    """A vowel against the speaker's own closed mouth: widths as shares of it, all else as steps away from it, in eye distances."""
    now = token["middle"]
    return {name: now[name] / rest[name] if name in ("wide", "wide_in") else now[name] - rest[name] if name != "open" else max(now[name], 0.0) for name in MEASURES}


def table(files):
    """{language: {vowel: {"speakers", "all" and "clear": {"tokens", and for each measure [mean of the speakers' medians, spread between them]}}}}."""
    held = {}
    for file in files:
        one = json.loads(Path(file).read_text(encoding="utf-8"))
        for token in one["tokens"]:
            held.setdefault(one["language"], {}).setdefault(token["phone"], {}).setdefault(one["speaker"], []).append((-1.0 if token["after"] in QUIET else token["to"] - token["from"], about_rest(token, one["rest"])))
    out = {}
    for language, vowels in held.items():
        for vowel, people in sorted(vowels.items()):
            row = out.setdefault(language, {})[vowel] = {"speakers": len(people)}
            for kind in ("all", "clear"):
                chosen = [[token for _, token in (said if kind == "all" else sorted(said, key=lambda one: -one[0])[:max(1, len(said) // 3)])] for said in people.values()]
                own = np.array([[np.median([token[name] for token in said]) for name in MEASURES] for said in chosen])
                row[kind] = {"tokens": sum(map(len, chosen)), **{name: [round(float(own[:, n].mean()), 4), round(float(own[:, n].std(ddof=1)), 4) if len(own) > 1 else None] for n, name in enumerate(MEASURES)}}
    return out


DRAWN = ("open", "wide", "jaw", "forward_up", "forward_low")


def curves(files):
    """{language: {vowel: {"speakers", "tokens", and for each measure of DRAWN its mean course in STEPS steps}}}: against the closed mouth as in the table, the mean within a speaker first, then over the speakers.
    The first step lies AROUND seconds before the vowel, the last as long after it, the others spread evenly over it."""
    held = {}
    for file in files:
        one = json.loads(Path(file).read_text(encoding="utf-8"))
        for token in one["tokens"]:
            run = [np.array(token["curve"][name]) for name in DRAWN]
            run = [line / one["rest"][name] if name == "wide" else np.maximum(line, 0) if name == "open" else line - one["rest"][name] for name, line in zip(DRAWN, run)]
            held.setdefault(one["language"], {}).setdefault(token["phone"], {}).setdefault(one["speaker"], []).append(run)
    return {language: {vowel: {"speakers": len(people), "tokens": sum(map(len, people.values())),
                               **{name: np.round(np.mean([np.mean(said, axis=0)[n] for said in people.values()], axis=0), 4).tolist() for n, name in enumerate(DRAWN)}}
                       for vowel, people in sorted(vowels.items())} for language, vowels in held.items()}


def photos(video, seen, one, folder, each):
    """For each vowel the `each` tokens nearest to the speaker's own median of it, one picture of the mouth from the middle of each. The mouth only, upright, never the whole face."""
    import cv2
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    film, listed = cv2.VideoCapture(str(video)), []
    for vowel in sorted({token["phone"] for token in one["tokens"]}):
        said = [token for token in one["tokens"] if token["phone"] == vowel]
        rows = np.array([[token["middle"][name] for name in ("wide", "open", "jaw", "forward_up")] for token in said])
        far = np.abs((rows - np.median(rows, axis=0)) / (rows.std(axis=0) + 1e-6)).sum(axis=1)
        for number, chosen in enumerate(np.argsort(far)[:each]):
            token = said[chosen]
            at = (token["from"] + token["to"]) / 2 + one["late"]
            frame = int(np.nanargmin(np.abs(seen["times"] - at)))
            film.set(cv2.CAP_PROP_POS_MSEC, 1000 * float(seen["times"][frame]))
            good, picture = film.read()
            points = seen["points"][frame]
            if not good or not np.isfinite(points[0, 0]):
                continue
            left, right = points[EYES[0], :2], points[EYES[1], :2]
            slope, eyes = np.degrees(np.arctan2(*(right - left)[::-1])), np.linalg.norm(right - left)
            middle = points[[TOP, BOTTOM], :2].mean(axis=0)
            size = 480
            place = cv2.getRotationMatrix2D(tuple(map(float, middle)), slope, size / (1.35 * eyes))
            place[:, 2] += size / 2 - middle
            name = f"{one['language']}-{one['speaker']}-{vowel}-{number + 1}.jpg"
            cv2.imencode(".jpg", cv2.warpAffine(picture, place, (size, size), flags=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(folder / name))
            listed.append({"file": name, "phone": vowel, "word": token["word"], "second": round(float(seen["times"][frame]), 2), "eyes_px": round(float(eyes)), "middle": token["middle"]})
    (folder / f"{one['language']}-{one['speaker']}.json").write_text(json.dumps(listed, ensure_ascii=False, indent=1), encoding="utf-8")
    return listed


# A point between the lips is the inside of the mouth below this share of the lightness of the lower lip, and a miss is this much more of it (eye distances) than the points say. Set on ten speakers of French.
DARK, MISSED = 0.45, 0.03
OPEN_VOWELS = ("a", "ɛ", "æ", "ɐ", "ɑ", "ɛ̃", "aː", "ɑː")


def dark_gap(picture, points):
    """How high the dark between the lips is in the picture itself, in eye distances, on the line from a little above the upper lip to the bottom of the lower one: where the points miss an open mouth, that of the
    upper lip lies in the dark already. Teeth are light and are not counted: it says too little rather than too much."""
    top, bottom, eyes = points[TOP, :2], points[BOTTOM, :2], np.linalg.norm(points[EYES[0], :2] - points[EYES[1], :2])
    high = np.linalg.norm(bottom - top) / eyes
    down = (bottom - top) / (high * eyes + 1e-9)
    aside, line = np.array([-down[1], down[0]]), np.linspace(-0.05, high - 0.01, 140)
    places = top + eyes * (line[:, None, None] * down + np.linspace(-0.03, 0.03, 7)[None, :, None] * aside)
    column, row = (np.clip(np.rint(places[..., axis]).astype(int), 0, picture.shape[1 - axis] - 1) for axis in (0, 1))
    light = np.median(picture[row, column].astype(float), axis=1) @ (0.114, 0.587, 0.299)
    inside = np.flatnonzero(light < DARK * np.median(light[line > high - 0.05]))
    return float((inside[-1] - inside[0] + 1) * (line[1] - line[0])) if len(inside) else 0.0


def look(video, seen, one, most=45):
    """{"vowels", "points", "picture", "missed"}: the opening of open vowels by the points and by the dark in the picture (medians), and the share of them where the picture shows plainly more. The lips of a mouth may
    meet in "p", "b" and "m" and the landmarker still not see it open (thin lips over a dark mouth): 0.8 were missed of such a speaker, 0.0 to 0.3 of nine others. Above 0.5 look at the pictures and leave the speaker out."""
    import cv2
    film, rows = cv2.VideoCapture(str(video)), []
    said = [token for token in one["tokens"] if token["phone"] in OPEN_VOWELS]
    for token in [said[number] for number in np.random.default_rng(1).permutation(len(said))[:most]]:
        frame = int(np.nanargmin(np.abs(seen["times"] - (token["from"] + token["to"]) / 2 - one["late"])))
        film.set(cv2.CAP_PROP_POS_MSEC, 1000 * float(seen["times"][frame]))
        good, picture = film.read()
        if good and np.isfinite(seen["points"][frame, 0, 0]):
            rows.append((token["middle"]["open"], dark_gap(picture, seen["points"][frame])))
    points, dark = np.array(rows).T
    return {"vowels": len(rows), "points": round(float(np.median(points)), 3), "picture": round(float(np.median(dark)), 3), "missed": round(float((dark > points + MISSED).mean()), 2)}


VOWELS = {
    "pt": ("a", "ɐ", "ɐ̃", "e", "ẽ", "ɛ", "i", "ĩ", "o", "õ", "ɔ", "u", "ũ", "ɪ", "ʊ", "ə"),
    "en": ("i", "iː", "ɪ", "e", "eɪ", "ej", "ɛ", "æ", "a", "aː", "ɑ", "ɑː", "ɒ", "ɒː", "ɔ", "ɔː", "o", "oʊ", "ow", "əw", "ʊ", "u", "uː", "ʉ", "ʉː", "ʌ", "ɐ", "ə", "ɚ", "ɝ", "ɜ", "ɜː", "aj", "aw", "ɔj"),
    "fr": ("i", "y", "u", "e", "ø", "o", "ə", "ɛ", "œ", "ɔ", "a", "ɑ", "ɛ̃", "œ̃", "ɑ̃", "ɔ̃")}


def main(arguments):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=("read", "vowels", "look", "photos", "table", "hear", "phones"))
    parser.add_argument("files", nargs="+")
    parser.add_argument("--from", dest="start", type=float, default=0.0)
    parser.add_argument("--to", dest="stop", type=float, default=0.0)
    parser.add_argument("--crop", default="0,0,1,1")
    parser.add_argument("--model", default="face_landmarker.task")
    parser.add_argument("--speaker", default="")
    parser.add_argument("--language", default="", choices=("", *VOWELS))
    parser.add_argument("--each", type=int, default=3)
    asked = parser.parse_args(arguments)
    if asked.what == "read":
        np.savez_compressed(asked.files[1], **read(asked.files[0], asked.start, asked.stop, asked.model, tuple(map(float, asked.crop.split(",")))))
    elif asked.what == "hear":
        print(len(hear(asked.files[0], asked.files[1], asked.language)), "parts")
    elif asked.what == "phones":
        print(len(phones(asked.files[0], asked.files[1], asked.files[2], asked.language)), "phones")
    elif asked.what == "vowels":
        said = json.loads(Path(asked.files[1]).read_text(encoding="utf-8"))
        for phone in said:
            phone["phone"] = unicodedata.normalize("NFC", phone["phone"])
        one = tokens(np.load(asked.files[0]), said, asked.speaker, asked.language, {unicodedata.normalize("NFC", vowel) for vowel in VOWELS[asked.language]})
        Path(asked.files[2]).write_text(json.dumps(one, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({key: value for key, value in one.items() if key != "tokens"}, ensure_ascii=False), len(one["tokens"]), "vowels")
    elif asked.what == "look":
        print(json.dumps(look(asked.files[0], np.load(asked.files[1]), json.loads(Path(asked.files[2]).read_text(encoding="utf-8")))))
    elif asked.what == "photos":
        print(len(photos(asked.files[0], np.load(asked.files[1]), json.loads(Path(asked.files[2]).read_text(encoding="utf-8")), asked.files[3], asked.each)), "pictures")
    else:
        Path(asked.files[0]).write_text(json.dumps({**table(asked.files[1:]), "curves": curves(asked.files[1:])}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
