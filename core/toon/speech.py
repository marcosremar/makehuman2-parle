"""
    License information: data/licenses/makehuman_license.txt

    A sentence in Portuguese as a row of mouths with times, to try a person out: one types it, and the face says it. By plain rules, from letters to sounds as they are
    said in Rio, and from sounds to the shapes a finished person has: no voice, no dictionary, no service from outside.

        speech = Speech("Bom dia! O pão custa R$ 5.")
        speech.length               # seconds
        speech.at(0.42)             # {"viseme_O": 0.5, "mouthFunnel": 0.13, ...}: what the face does then, each 0 to 1; what is not named is at rest
        speech.letters_at(1.9)      # (21, 25): the letters of the text that are being said ("R$ 5"), for a window that marks them; None in a pause
        speech.mouths               # [Mouth(sound, start, end, strength, letters), ...], one after the other

    How it comes about:
      - `read_out` makes words of figures, signs and short forms ("R$ 5" is "cinco reais"), and pauses of the stops.
      - RULES say what letters sound like; the first that fits at a place is taken. A phrase goes through them as a whole, for the s of "os" is another one before
        "amigos". Only what a mouth can be told apart by is told apart: s and z look alike, and so do p, b and m.
      - `stressed` finds the vowel a word is said loudest at, by the accent that is written or by its ending: that one is longer and opens wider, and the last one of a
        word is hardly said. Small words (de, que, um) lean on the next.
      - The mouth does not go from one shape to the next (`Speech.curves`). It is on its way to a vowel before that begins, to a round one earlier still, and a t or a k is
        said by the tongue, behind lips that have the shape of the vowel already (Cohen and Massaro, 1993). But what the lips do themselves they do wholly, however fast one
        talks: at a p, b or m they are shut, at an f or v the teeth are on the lip.
      - The strengths are those the game plays the same shapes with, about half; at full strength they are made to be told apart, not to talk with.
      - The eyes blink every two to four seconds, in a pause if there is one about then (`blinks`). The same text is always said the same way.
"""
import re
import zlib
from dataclasses import dataclass

import numpy as np

# What each sound looks like, how long it is (seconds, when one talks calmly) and how firmly the lips hold it against the sounds beside it. They are written as in
# Portuguese, but for w and j, the second half of "eu" and "ei"; x, the sound of "xícara" and "já", and of the t in "tia" and the s in "três"; h, the strong r of
# "rua"; r, the weak one of "caro".
A, O = {"viseme_aa": 0.55, "jawOpen": 0.20}, {"viseme_O": 0.55, "mouthFunnel": 0.14}
U, X, TONGUE = {"viseme_U": 0.55, "mouthPucker": 0.14}, {"viseme_CH": 0.50, "mouthFunnel": 0.12}, 0.35
SOUNDS = {
    "a": (A, 0.110, 1.0), "ã": ({"viseme_aa": 0.38, "jawOpen": 0.08}, 0.110, 1.0),
    "é": ({"viseme_E": 0.55, "jawOpen": 0.10}, 0.110, 1.0), "e": ({"viseme_E": 0.50, "jawOpen": 0.04}, 0.105, 1.0),
    "i": ({"viseme_I": 0.50}, 0.090, 1.0), "j": ({"viseme_I": 0.40}, 0.050, 0.8),
    "ó": ({**O, "jawOpen": 0.12}, 0.110, 1.4), "o": ({**O, "jawOpen": 0.04}, 0.105, 1.4), "u": (U, 0.090, 1.4), "w": (U, 0.050, 1.0),
    "t": ({"viseme_DD": 0.45}, 0.060, TONGUE), "d": ({"viseme_DD": 0.45}, 0.055, TONGUE), "r": ({"viseme_DD": 0.35}, 0.035, TONGUE),
    "n": ({"viseme_nn": 0.45}, 0.060, TONGUE), "l": ({"viseme_nn": 0.45}, 0.060, TONGUE), "lh": ({"viseme_nn": 0.45}, 0.070, TONGUE), "nh": ({"viseme_nn": 0.45}, 0.070, TONGUE),
    "k": ({"viseme_kk": 0.45}, 0.065, TONGUE), "g": ({"viseme_kk": 0.45}, 0.060, TONGUE), "h": ({"viseme_kk": 0.40}, 0.060, TONGUE),
    "s": ({"viseme_SS": 0.50}, 0.090, 0.7), "x": (X, 0.095, 1.2),
    "p": ({"viseme_PP": 1.0}, 0.080, 0.0), "b": ({"viseme_PP": 1.0}, 0.075, 0.0), "m": ({"viseme_PP": 1.0}, 0.075, 0.0),
    "f": ({"viseme_FF": 0.80}, 0.090, 0.0), "v": ({"viseme_FF": 0.80}, 0.080, 0.0)}
VOWELS, ROUND, BY_THE_LIPS = set("aãéeióou"), set("óouwx"), set("pbmfv")
BLINK = ("eyeBlinkLeft", "eyeBlinkRight")
# All that a face is asked for: a finished person has every one of these.
SHAPES = tuple(dict.fromkeys([shape for look, _, _ in SOUNDS.values() for shape in look] + list(BLINK)))

# How much longer the loudest vowel of a word is, and the last such one before a pause once more; how short the last one of a word; and how far each opens.
LOUD, LAST_LOUD, FADING = 1.45, 1.25, 0.80
OPEN, OPEN_LOUD, OPEN_FADING = 0.85, 1.08, 0.70
# How long before a sound the lips set out for it, any and a round one, and how long after it they have left it; before a pause they take their time (seconds).
SETS_OUT, SETS_OUT_ROUND, LEAVES, LEAVES_LAST = 0.10, 0.15, 0.09, 0.18
# How long they take to shut and to open again at a p or an f.
SHUTS = 0.055
# How long one is silent at each stop, in seconds.
PAUSES = {",": 0.22, ";": 0.34, ":": 0.34, "(": 0.16, ")": 0.22, "—": 0.34, "–": 0.34, " - ": 0.34, ".": 0.50, "!": 0.50, "?": 0.50, "\n": 0.55, "…": 0.70}


# ---- what is written, as words

ONES = "zero um dois três quatro cinco seis sete oito nove dez onze doze treze quatorze quinze dezesseis dezessete dezoito dezenove".split()
TENS = "vinte trinta quarenta cinquenta sessenta setenta oitenta noventa".split()
HUNDREDS = "cento duzentos trezentos quatrocentos quinhentos seiscentos setecentos oitocentos novecentos".split()
ORDER = "primeiro segundo terceiro quarto quinto sexto sétimo oitavo nono décimo".split()
LETTERS = dict(zip("abcdefghijklmnopqrstuvwxyz", "á bê cê dê é efe gê agá i jota cá ele eme ene ó pê quê erre esse tê u vê dáblio xis ípsilon zê".split()))
SHORT = {"sr": "senhor", "sra": "senhora", "dr": "doutor", "dra": "doutora", "prof": "professor", "profa": "professora", "av": "avenida", "etc": "etcétera", "vc": "você",
         "vcs": "vocês", "pq": "porque", "tb": "também", "tbm": "também", "blz": "beleza", "obg": "obrigado", "vlw": "valeu", "tmj": "tamo junto", "pfv": "por favor",
         "hj": "hoje", "q": "que", "kg": "quilos", "km": "quilômetros"}
SIGNS = {"%": "por cento", "&": "e", "+": "mais", "=": "igual a", "@": "arroba"}
WORD = r"[^\W\d_]+(?:['’][^\W\d_]+)*"
WRITTEN = re.compile(rf"""(?P<money>R\$\s?(?P<whole>\d{{1,3}}(?:\.\d{{3}})+|\d+)(?:,(?P<cents>\d\d))?(?!\d)) | (?P<time>\b(?P<hour>\d{{1,2}})(?:h|[h:](?P<minute>\d\d)(?:min)?)\b)
                       | (?P<order>\d+[ºª°]) | (?P<number>(?:\d{{1,3}}(?:\.\d{{3}})+|\d+)(?:,(?P<parts>\d+))?) | (?P<short>\b(?:sr|sra|dr|dra|prof|profa|av)\.) | (?P<word>{WORD})
                       | (?P<sign>[%&+=@]) | (?P<stop>\.\.\.|\s-\s|[,;:()—–.!?…\n])""", re.VERBOSE | re.IGNORECASE)


def number(value):
    """A whole number as one says it: 1250 is "mil duzentos e cinquenta"."""
    for size, one, many in ((10 ** 9, "um bilhão", "bilhões"), (10 ** 6, "um milhão", "milhões"), (1000, "mil", "mil")):
        if value >= size:
            first, rest = divmod(value, size)
            said = one if first == 1 else f"{number(first)} {many}"
            return said if not rest else f"{said}{' e' if rest < 100 or rest < 1000 and rest % 100 == 0 else ''} {number(rest)}"
    if value == 100:
        return "cem"
    if value > 100:
        return HUNDREDS[value // 100 - 1] + (f" e {number(value % 100)}" if value % 100 else "")
    if value >= 20:
        return TENS[value // 10 - 2] + (f" e {ONES[value % 10]}" if value % 10 else "")
    return ONES[value]


def for_her(said):
    """A number that counts something female: "duas horas"."""
    return re.sub(r"\bum$", "uma", re.sub(r"\bdois$", "duas", said))


def as_words(found):
    """What one says for a piece of the text that WRITTEN found."""
    kind, text = found.lastgroup, found[0]
    count = lambda figures: int(figures.replace(".", ""))
    if kind == "money":
        whole, cents = count(found["whole"]), int(found["cents"] or 0)
        said = [f"{number(whole)} {'real' if whole == 1 else 'reais'}"] if whole or not cents else []
        return " e ".join(said + ([f"{number(cents)} {'centavo' if cents == 1 else 'centavos'}"] if cents else []))
    if kind == "time":
        hour, minute = int(found["hour"]), int(found["minute"] or 0)
        return for_her(number(hour)) + (f" e {number(minute)}" if minute else " hora" if hour == 1 else " horas")
    if kind == "order":
        value = int(text[:-1])
        said = number(value) if not 0 < value < 20 else ORDER[value - 1] if value <= 10 else f"décimo {ORDER[value - 11]}"
        return re.sub(r"o\b", "a", said) if text[-1] == "ª" and 0 < value < 20 else said
    if kind == "number":
        whole, parts = text.split(",")[0], found["parts"] or ""
        # 0800, and what is as long as a telephone number, is told figure by figure.
        said = " ".join(ONES[int(figure)] for figure in whole) if len(whole) > 9 and "." not in whole or len(whole) > 1 and whole[0] == "0" else number(count(whole))
        return said if not parts.strip("0") else f"{said} vírgula {'zero ' * (len(parts) - len(parts.lstrip('0')))}{number(int(parts))}"
    if kind == "sign":
        return SIGNS[text]
    plain = text.lower().rstrip(".").replace("'", "").replace("’", "")
    if plain in SHORT:
        return SHORT[plain]
    # What has no vowel is told letter by letter: TV, CPF.
    return plain if re.search("[aeiouyáéíóúâêôãõàü]", plain) or not text.isupper() else " ".join(LETTERS.get(letter, "") for letter in plain)


def read_out(text):
    """The text as one reads it out: phrases, each a list of (word, its letters in the text as (from, to)), and after each how long one is silent (seconds)."""
    phrases = [([], 0.0)]
    for found in WRITTEN.finditer(text):
        if found["stop"]:
            quiet = PAUSES["…" if found[0] == "..." else " - " if "-" in found[0] else found[0]]
            words, before = phrases[-1]
            if words:
                phrases[-1] = words, quiet
                phrases.append(([], 0.0))
            elif len(phrases) > 1:
                # Two stops one after the other ("?!") are one, as long as the longer.
                phrases[-2] = phrases[-2][0], max(phrases[-2][1], quiet)
        else:
            phrases[-1][0].extend((word, found.span()) for word in as_words(found).split())
    return [phrase for phrase in phrases if phrase[0]]


# ---- words, as sounds

V, C, SOFT = "[aeiouyáéíóúâêôãõàü]", "[bcçdfghjklmnpqrstvwxz]", "(?=[eiyéêí])"
# An x is said in four ways, and nothing in the word tells which: those that are a k and an s, and those that are an s, stand here by what is before them.
X_IS_KS = r"(?:(?<=\bfi)|(?<=[eui]fi)|(?<=fle)|(?<=ple)|(?<=ne)|(?<=t[oó])|(?<=\bse)|(?<=bo)|(?<=do))x(?=[aeiouíáó])|(?<=t[aá])x(?=[ií])|(?<=\b[oó])x(?=i)|(?<=sa)x(?=o)|x\b"
X_IS_S = r"(?:(?<=pr[oó])|(?<=m[aá])|(?<=trou)|(?<=au))x|(?<=\be)x(?=V)"
RULES = [(re.compile(re.sub(r"\bV\b", V, re.sub(r"\bC\b", C, letters)).replace("SOFT", SOFT)), said) for letters, said in (
    # consonants
    (r"ch|sh", "x"), (r"lh", "lh"), (r"nh", "nh"), (r"rr|\br|(?<=[nls])r", "h"), (r"r(?= ?h?V)", "r"), (r"r", "h"),
    (X_IS_KS, "k s"), (X_IS_S, "s"), (r"x(?=cSOFT)", ""), (r"x", "x"),
    (r"ss|s?ç|s?cSOFT", "s"), (r"[sz](?= ?h?V)", "s"), (r"[sz]", "S"), (r"c?k|c", "k"),
    (r"(?:(?<=cin)|(?<=tran)|(?<=fre))qu|(?<=se)qu(?=ê)", "k w"), (r"quSOFT", "k"), (r"qu", "k w"), (r"q", "k"),
    (r"(?<=a)gu(?=ent)|(?<=[lp]in)gu(?=[ií])", "g w"), (r"guSOFT", "g"), (r"gu(?=[aãáâ])", "g w"), (r"gSOFT|j", "x"), (r"g", "g"),
    (r"[td](?=[iíy]|es?\b)", "x"), (r"[td]\b", "x i"), (r"t", "t"), (r"d", "d"), (r"l(?=V)", "l"), (r"l", "w"),
    # An m or n that no vowel follows is not said: the vowel before it goes through the nose.
    (r"m(?=V)", "m"), (r"n(?=V)", "n"), (r"[mnh]", ""), (r"p", "p"), (r"b", "b"), (r"f", "f"), (r"v", "v"), (r"w", "w"),
    # vowels
    (r"ão|am\b", "ã w"), (r"ã[ei]", "ã j"), (r"õe", "o j"), (r"[eéê](?:m\b|n(?=s\b))", "e j"), (r"[aâá](?=[mn])|[ãâ]", "ã"), (r"[aàá]", "a"), (r"é", "é"), (r"ó", "ó"), (r"ou", "o"),
    (r"(?:(?<=[aeoáéóâêôãõ])|(?<=[^qg]u))[iy](?!nh|[rlzmn]\b|[mn]C)", "j"), (r"(?<=[aeoáéóêôi])u(?!nh|[rlzm]\b|[mn]C)", "w"),
    # Whether an e or an o is an open one is not written, but these endings mostly have it: "ela", "perto", "festa", "hotel"; "bola", "gostosa", "nova", "agora".
    (r"e(?=las?\b|rt[ao]s?\b|st[ao]s?\b|l\b)", "é"), (r"o(?=las?\b|sas?\b|vas?\b|l\b)|(?<![dst])o(?=ras?\b)", "ó"),
    (r"e(?=s?\b)|e(?=[ao]s?\b)|[iíy]", "i"), (r"o(?=s?\b)|[uúü]", "u"), (r"[eê]", "e"), (r"[oôõ]", "o"))]
SMALL_WORDS = set("a o as os um uma de do da dos das em no na nos nas ao aos à às e ou que se me te lhe nos com por pra pro pras pros para mas sem num numa cê cês".split())


def sounds(phrase, rio=True):
    """What a phrase sounds like (small letters, a space between two words): [(sound, the place of its letters), ...]. `rio`: an s that no vowel follows is said as there,
    "três" with the end of the English "fresh"; elsewhere it stays an s."""
    found, at = [], 0
    while at < len(phrase):
        fits, said = next(((fits, said) for letters, said in RULES if (fits := letters.match(phrase, at)) and fits.end() > at), (None, ""))
        found += [({"S": "x" if rio else "s"}.get(one, one), at) for one in said.split()]
        at = fits.end() if fits else at + 1
    return found


def stressed(word, vowels):
    """At which letter a word is said loudest, of those of its `vowels`; None for the small words, which lean on the next, and where there is no vowel."""
    if not vowels or word in SMALL_WORDS:
        return None
    for accents in ("áéíóúâêô", "ãõ"):
        marked = [at for at in vowels if word[at] in accents]
        if marked:
            return marked[-1]
    return vowels[-2] if len(vowels) > 1 and re.search("(?:[aeo]s?|[ae]m|ens)$", word) else vowels[-1]


# ---- sounds, as mouths

@dataclass
class Mouth:
    sound: str                 # one of SOUNDS
    start: float               # seconds
    end: float
    strength: float            # how far it goes, of what SOUNDS says
    letters: tuple             # from which letter of the text to which


def smooth(share):
    share = np.clip(share, 0, 1)
    return share * share * (3 - 2 * share)


def bump(times, first, last, before, after):
    """1 from `first` to `last`, coming up to it from `before` seconds earlier and gone `after` seconds later: times x as many as there are."""
    return smooth(np.minimum((times[:, None] - first + before) / before, (last + after - times[:, None]) / after))


class Speech:
    def __init__(self, text, pace=1.0, rio=True):
        """`pace` is how fast one talks: 1 calmly, 0.7 as to somebody who is learning."""
        self.text, self.mouths, self.pauses, now = text, [], [], SETS_OUT_ROUND
        for words, quiet in read_out(text):
            phrase, start, spans, loudest = " ".join(word for word, _ in words), 0, [], []
            for word, span in words:
                spans.append((start, start + len(word), word, span))
                start += len(word) + 1
            said = [(sound, at, next(one for one in spans if one[0] <= at <= one[1])) for sound, at in sounds(phrase, rio)]
            for first, last, word, _ in spans:
                loudest.append(stressed(word, [at - first for sound, at, one in said if one[0] == first and sound in VOWELS]))
            loud = {span[0] + at for span, at in zip(spans, loudest) if at is not None}
            for number_, (sound, at, (first, last, word, letters)) in enumerate(said):
                _, long, _ = SOUNDS[sound]
                strength = OPEN if sound in VOWELS else 1.0
                if sound in VOWELS and at in loud:
                    long, strength = long * LOUD * (LAST_LOUD if at == max(loud) else 1), OPEN_LOUD
                elif sound in VOWELS and not any(other in VOWELS for other, _, one in said[number_ + 1:] if one[0] == first) and len(word) > 2:
                    long, strength = long * FADING, OPEN_FADING
                self.mouths.append(Mouth(sound, now, now + long / pace, strength, letters))
                now += long / pace
            self.pauses.append((now, now + quiet / pace))
            now += quiet / pace
        # It begins and ends at rest.
        self.length = self.mouths[-1].end + LEAVES_LAST if self.mouths else 0.0
        self.pauses = [(first, last) for first, last in self.pauses if last > first and first < self.length - 0.2]
        self.blinks = blinks(self.length, self.pauses, zlib.crc32(text.encode("utf-8")))
        self._table = np.array([[one.strength * SOUNDS[one.sound][0].get(shape, 0.0) for shape in SHAPES] for one in self.mouths]).reshape(-1, len(SHAPES))

    def curves(self, times):
        """How strong each of SHAPES is at each of these times (times x shapes).

        Each sound pulls the mouth towards its own shape, the more firmly the more the lips have to do with it, and the mouth is the mean of all that pull at a time; with nobody
        left it goes to rest. Over that lies what is done by the lips alone: there nothing else counts."""
        times, out = np.atleast_1d(np.asarray(times, float)), np.zeros((np.size(times), len(SHAPES)))
        if self.mouths:
            first, last = (np.array([getattr(one, word) for one in self.mouths]) for word in ("start", "end"))
            hold, lips = np.array([SOUNDS[one.sound][2] for one in self.mouths]), np.array([one.sound in BY_THE_LIPS for one in self.mouths])
            early = np.array([SETS_OUT_ROUND if one.sound in ROUND else SETS_OUT for one in self.mouths])
            late = np.where(np.append(first[1:] > last[:-1] + 0.01, True), LEAVES_LAST, LEAVES)
            pulls = bump(times, first, last, early, late)
            pull = pulls * hold
            out = pull @ self._table / np.maximum(pull.sum(axis=1) + 0.4 * (1 - pulls.max(axis=1)), 1e-9)[:, None]
            if lips.any():
                # Quite shut in the middle of it, for a fifth of its time at the least.
                middle, half = (first + last)[lips] / 2, 0.1 * (last - first)[lips]
                shut = bump(times, middle - half, middle + half, SHUTS, SHUTS)
                most = shut.max(axis=1, keepdims=True)
                out = (1 - most) * out + most * (shut @ self._table[lips] / np.maximum(shut.sum(axis=1, keepdims=True), 1e-9))
        if len(self.blinks):
            shut = bump(times, self.blinks + 0.07, self.blinks + 0.10, 0.07, 0.15).max(axis=1)
            for eye in BLINK:
                out[:, SHAPES.index(eye)] = shut
        return out

    def at(self, time):
        """What the face does at that time: {shape: 0 to 1}, those that are not at rest."""
        return {shape: float(much) for shape, much in zip(SHAPES, self.curves(time)[0]) if much > 0.001}

    def letters_at(self, time):
        """The letters of the text that are being said then, as (from, to); None in a pause."""
        return next((one.letters for one in self.mouths if one.start <= time < one.end), None)


def blinks(length, pauses, seed):
    """When the eyes shut (seconds), over a length of time: every two to four seconds, at the beginning of a pause if one begins about then. `seed` makes it another row for
    another text, and the same for the same."""
    chance, found, now = np.random.default_rng(seed), [], 0.0
    while True:
        now += chance.uniform(2.0, 4.0) if found else chance.uniform(0.8, 2.5)
        near = [first for first, _ in pauses if abs(first - now) < 1.0 and (not found or first - found[-1] > 1.2)]
        now = min(near, key=lambda first: abs(first - now)) if near else now
        if now > length - 0.3:
            return np.array(found)
        found.append(now)
