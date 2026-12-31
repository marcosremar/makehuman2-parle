"""From the tokens of `native_mouth.py vowels` to what a language gives to the others: its table and its mean curves, under the names of the vowels in docs/cartoon/bocas-ordem.md.

    python tools/native_mouth_publish.py LANGUAGE OUT.json TOKENS.json...

The aligner has its own names (`ow`, `ej`, `ʉː`); NAMES turns them into ours. The table is that of `native_mouth.table`, with how many people it is of, and nothing of any one of them: what is measured on a face stays with the tokens, out of the repository. The curves have 20 steps (the first 0.12 s before
the vowel, the last 0.12 s after it, 18 across it), against the closed mouth of each speaker: `wide` in shares of its width, the rest in eye distances. First the median within a person, then the mean of the people.

Left out: the vowels of hesitation ("uh", "um") and those the dictionary of the aligner has wrong ("going" as "goyng"). Apart: the English ɔ, ɑ and ʊ before an r ("for", "start", "sure"), which the r rounds: they stand as ɔɹ, ɑɹ, ʊɹ. `beside` counts what stands next to a vowel, since
the neighbours colour it.
"""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_mouth  # noqa: E402

NAMES = {"en": {"iː": "i", "i": "i", "ɪ": "ɪ", "ej": "eɪ", "ɛ": "ɛ", "æ": "æ", "ɑ": "ɑ", "ɑː": "ɑ", "ɒ": "ɔ", "ɒː": "ɔ", "ow": "oʊ", "ʊ": "ʊ", "ʉ": "u", "ʉː": "u", "ɐ": "ʌ", "ə": "ə", "ɝ": "ɝ", "ɚ": "ɚ",
                "aj": "aɪ", "aw": "aʊ", "ɔj": "ɔɪ"}}
BEFORE_R = {"en": ("ɔ", "ɑ", "ʊ")}
HESITATION = {"en": ("uh", "um", "ah", "er", "hm", "hmm", "mm"), "pt": ("ah", "eh", "ahn", "hã", "hum", "hm", "uhum", "aham")}
# Vowels the aligner's dictionary gives to words that do not have them: "going" as a quick "goyng".
MISTAKEN = {"en": {("ɔj", "going"), ("ɔj", "goin'"), ("ɔj", "soichi")}}
CURVES = ("open", "wide", "jaw", "forward_up", "forward_low")
# Fewer tokens of a vowel than this, and a person does not count for it.
ENOUGH = 8


def renamed(one):
    names, tokens = NAMES.get(one["language"], {}), []
    for token in one["tokens"]:
        if token["word"] in HESITATION.get(one["language"], ()) or (token["phone"], token["word"]) in MISTAKEN.get(one["language"], ()):
            continue
        vowel = names.get(token["phone"], token["phone"])
        tokens.append({**token, "phone": vowel + "ɹ" if token["after"] == "ɹ" and vowel in BEFORE_R.get(one["language"], ()) else vowel})
    return {**one, "tokens": tokens}


def neighbours(people, vowel):
    """{"before" and "after": {phone: how often}}, the six most frequent; "" is a pause."""
    return {side: dict(Counter(token[side] for one in people for token in one["tokens"] if token["phone"] == vowel).most_common(6)) for side in ("before", "after")}


def curves(people):
    """{vowel: {measure: 20 numbers}}: the median curve of each person against the own closed mouth, then the mean of the people who have the vowel often enough (all of them, if none has)."""
    out = {}
    for vowel in sorted({token["phone"] for one in people for token in one["tokens"]}):
        said = [(one["rest"], [token["curve"] for token in one["tokens"] if token["phone"] == vowel]) for one in people]
        said = [pair for pair in said if len(pair[1]) >= ENOUGH] or [pair for pair in said if pair[1]]
        out[vowel] = {"speakers": len(said)}
        for name in CURVES:
            own = [np.median([curve[name] for curve in held], axis=0) for _, held in said]
            own = [line / rest[name] if name == "wide" else np.maximum(line, 0) if name == "open" else line - rest[name] for line, (rest, _) in zip(own, said)]
            out[vowel][name] = np.round(np.mean(own, axis=0), 4).tolist()
    return out


def publish(files, language):
    people = [renamed(json.loads(Path(file).read_text(encoding="utf-8"))) for file in files]
    counts = {}
    for one in people:
        for token in one["tokens"]:
            row = counts.setdefault(token["phone"], {})
            row[one["speaker"]] = row.get(one["speaker"], 0) + 1
    enough = [{**one, "tokens": [token for token in one["tokens"] if counts[token["phone"]][one["speaker"]] >= ENOUGH]} for one in people]
    with tempfile.TemporaryDirectory() as folder:
        for one in enough:
            (Path(folder) / f"{one['speaker']}.json").write_text(json.dumps(one, ensure_ascii=False), encoding="utf-8")
        table = native_mouth.table(sorted(Path(folder).glob("*.json")))[language]
    for vowel, row in table.items():
        row["beside"] = neighbours(people, vowel)
    return {"language": language, "names": NAMES.get(language, {}), "enough": ENOUGH, "short": {vowel: sum(row.values()) for vowel, row in counts.items() if sum(number >= ENOUGH for number in row.values()) < 3},
            "vowels": table, "curves": curves(people)}


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(publish(sys.argv[3:], sys.argv[1]), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
