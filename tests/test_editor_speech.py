"""A sentence as a row of mouths (`core/toon/speech.py`): run with `python tests/test_editor_speech.py`. With TOON_BODIES, a folder of finished files (cast-*.glb), it is
also asked whether those have all the shapes that are used."""
import os
from pathlib import Path

import editor_small
import numpy as np

from core.toon import places, speech
from core.toon.speech import SHAPES, SOUNDS, VOWELS, Speech, read_out, sounds

SAID = {
    "casa": "k a s a", "chuva": "x u v a", "filho": "f i lh u", "rainha": "h a i nh a", "carro": "k a h u", "caro": "k a r u", "honra": "o h a", "mulher": "m u lh e h",
    "gente": "x e x i", "noite": "n o j x i", "cidade": "s i d a x i", "tia": "x i a", "te": "x i", "desde": "d e x x i", "internet": "i t e h n e x i",
    "hotel": "o t é w", "brasil": "b r a s i w", "sol": "s ó w", "homem": "o m e j", "jovens": "x o v e j x", "falam": "f a l ã w", "bom": "b o", "um": "u",
    "mão": "m ã w", "mães": "m ã j x", "põe": "p o j", "limões": "l i m o j x", "muito": "m u j t u", "cama": "k ã m a", "campo": "k ã p u",
    "quente": "k e x i", "quatro": "k w a t r u", "cinquenta": "s i k w e t a", "frequência": "f r e k w e s i a", "guerra": "g e h a", "água": "a g w a", "linguiça": "l i g w i s a",
    "exame": "e s ã m i", "caixa": "k a j x a", "xícara": "x i k a r a", "táxi": "t a k s i", "taxa": "t a x a", "sexo": "s e k s u", "sexta": "s e x t a", "próximo": "p r ó s i m u",
    "excelente": "e s e l e x i", "nascer": "n a s e h", "exceção": "e s e s ã w", "escola": "e x k ó l a", "luz": "l u x", "praça": "p r a s a",
    "saída": "s a i d a", "juiz": "x u i x", "raul": "h a u w", "mau": "m a w", "viu": "v i w", "céu": "s é w", "falou": "f a l o", "europa": "e w r o p a", "ideia": "i d e j a", "praia": "p r a j a",
    "quilo": "k i l u", "seguir": "s e g i h", "área": "a r i a", "show": "x o w", "os amigos": "u s ã m i g u x", "os dois": "u x d o j x", "mar azul": "m a r a s u w",
    # As they talk in the street.
    "bora": "b ó r a", "pra": "p r a", "tá": "t a", "cê": "s e", "né": "n é", "tô": "t o", "peraí": "p e r a i", "valeu": "v a l e w", "mermão": "m e h m ã w", "partiu": "p a h x i w",
    "é nóis": "é n ó j x", "tamo junto": "t ã m u x u t u", "ué": "u é", "eita": "e j t a", "professora": "p r o f e s o r a", "ela": "é l a", "ele": "e l i"}
LOUDEST = {"café": "é", "você": "ê", "obrigado": "a", "animal": 4, "história": "ó", "coração": "ã", "falam": 1, "ônibus": "ô", "abacaxi": "i", "tio": "i", "maria": "i", "hotel": "e",
           "homem": 1, "jardim": "i", "viagem": "a", "caju": "u", "comeu": "e", "falou": "o", "órfão": "ó", "manhã": "ã", "muito": "u", "cantor": "o", "de": None, "que": None}
TEXT = "Bom dia! Eu moro no Rio, pertinho da praia. Hoje o mar está uma beleza, vamos tomar um café? Custa R$ 5,50 e fica aberto até as 10h30."
FRAME = 1 / 60


def test_letters_and_what_they_sound_like():
    wrong = {word: heard for word, said in SAID.items() if (heard := " ".join(sound for sound, _ in sounds(word))) != said}
    assert not wrong, wrong
    assert " ".join(sound for sound, _ in sounds("os dois", rio=False)) == "u s d o j s", "only in Rio is it said that way"


def test_where_a_word_is_said_loudest():
    for word, there in LOUDEST.items():
        at = speech.stressed(word, [at for sound, at in sounds(word) if sound in VOWELS])
        assert at == (there if there is None or isinstance(there, int) else word.rindex(there) if word != "obrigado" else 5), (word, at)


def test_a_sentence_of_the_street():
    said = Speech("Fala, meu camarada! Bora pra Lapa? Cê tá vindo, né?")
    assert " ".join(one.sound for one in said.mouths) == "f a l a m e w k ã m a r a d a b ó r a p r a l a p a s e t a v i d u n é"
    assert len(said.pauses) == 4 and 3.5 < said.length < 5.5, (said.pauses, said.length)
    strong = {said.text[slice(*one.letters)] for one in said.mouths if one.strength > 1}
    assert strong == {"Fala", "meu", "camarada", "Bora", "Lapa", "tá", "vindo", "né"}, strong
    assert [word for word, _ in read_out("vlw, tmj")[1][0]] == ["tamo", "junto"]


def test_figures_and_signs_are_read_out():
    for text, said in {"R$ 5": "cinco reais", "R$ 1,00": "um real", "R$ 1.250,99": "mil duzentos e cinquenta reais e noventa e nove centavos", "R$ 0,50": "cinquenta centavos", "10h30": "dez e trinta",
                       "às 2h": "às duas horas", "21:00": "vinte e uma horas", "1h": "uma hora", "1º": "primeiro", "3ª": "terceira", "12ª": "décima segunda", "2h30min": "duas e trinta", "100%": "cem por cento", "3,05": "três vírgula zero cinco", "0": "zero",
                       "2026": "dois mil e vinte e seis", "1100": "mil e cem", "1.234.567": "um milhão duzentos e trinta e quatro mil quinhentos e sessenta e sete", "0800": "zero oito zero zero",
                       "21987654321": "dois um nove oito sete seis cinco quatro três dois um", "Sr. Zé": "senhor zé", "vc": "você", "TV": "tê vê", "SUS": "sus", "copo d'água": "copo dágua"}.items():
        assert [" ".join(word for word, _ in words) for words, _ in read_out(text)] == [said], (text, read_out(text))
    phrases = read_out("Oi... tudo bem?! Guarda-chuva - sim")
    assert [len(words) for words, _ in phrases] == [1, 2, 2, 1] and [quiet for _, quiet in phrases] == [0.70, 0.50, 0.34, 0.0], phrases
    assert read_out("") == read_out("... !") == read_out("🙂") == []


def test_it_takes_as_long_as_somebody_who_talks_calmly():
    said = Speech(TEXT)
    talking = sum(one.end - one.start for one in said.mouths)
    assert 4.0 < sum(one.sound in VOWELS for one in said.mouths) / talking < 6.0, "syllables a second"
    slow = Speech(TEXT, pace=0.5)
    assert abs(slow.mouths[-1].end - slow.mouths[0].start - 2 * (said.mouths[-1].end - said.mouths[0].start)) < 1e-6
    ends = [one.end for one in said.mouths]
    assert all(before <= after.start + 1e-9 for before, after in zip(ends, said.mouths[1:])), "one after the other"


def test_the_lips_do_what_is_theirs_to_do():
    for pace in (0.7, 1.0, 1.6):
        said = Speech(TEXT, pace)
        for one in said.mouths:
            face = said.at((one.start + one.end) / 2)
            if one.sound in "pbm":
                assert face["viseme_PP"] > 0.95 and face.get("jawOpen", 0) < 0.02 and face.get("viseme_aa", 0) < 0.04, (pace, one, face)
            elif one.sound in "fv":
                assert face["viseme_FF"] > 0.75 and face.get("jawOpen", 0) < 0.02, (pace, one, face)
            elif one.sound in "aéóeoiu" and one.strength > 1 and pace <= 1:
                # Who talks fast does not get as far with these, and that is as it is.
                shape = max((shape for shape in SOUNDS[one.sound][0]), key=SOUNDS[one.sound][0].get)
                assert face[shape] > 0.30 and shape == max((name for name in face if name.startswith("viseme")), key=face.get), (pace, one, face)


def test_a_round_mouth_is_on_its_way_before_the_sound():
    round_, flat = Speech("tu").mouths[0], Speech("ti").mouths[0]
    assert round_.sound == "t" and Speech("tu").at(round_.start).get("viseme_U", 0) > 0.15, Speech("tu").at(round_.start)
    assert Speech("ti").at(flat.start).get("viseme_U", 0) == 0


def test_the_face_never_jumps_and_begins_and_ends_at_rest():
    said = Speech(TEXT)
    every = said.curves(np.arange(0, said.length + FRAME, FRAME))
    assert every.min() >= 0 and every.max() <= 1 + 1e-9 and every.shape[1] == len(SHAPES)
    of_the_mouth = [number for number, shape in enumerate(SHAPES) if shape.startswith("viseme")]
    assert every[:, of_the_mouth].sum(axis=1).max() < 1.05
    assert np.abs(np.diff(every, axis=0)).max() < 0.50, "from one picture to the next"
    assert said.at(0) == {} and said.at(said.length) == {}
    middle = [(first + last) / 2 for first, last in said.pauses if last - first > 0.45]
    of_lips = [max([much for shape, much in said.at(time).items() if "Blink" not in shape], default=0) for time in middle]
    assert middle and max(of_lips) < 0.03, of_lips
    assert Speech("").length == 0 and Speech("").at(0.3) == {} and Speech("").letters_at(0) is None


def test_the_eyes_blink_now_and_then():
    said = Speech(" ".join([TEXT] * 4))
    apart = np.diff(said.blinks)
    assert 1.0 < apart.min() and apart.max() < 5.2 and 2.0 < apart.mean() < 4.0, apart
    begun = np.array([first for first, _ in said.pauses])
    assert (np.abs(said.blinks[:, None] - begun).min(axis=1) < 1e-6).mean() > 0.4, "most of them where the sentence pauses"
    for time in said.blinks:
        face = said.at(time + 0.085)
        assert face["eyeBlinkLeft"] == face["eyeBlinkRight"] > 0.99
    assert (Speech(TEXT).blinks == Speech(TEXT).blinks).all(), "the same is said the same way each time"


def test_the_letters_that_are_being_said():
    said = Speech("Custa R$ 5, tá?")
    marked = [said.text[slice(*said.letters_at((one.start + one.end) / 2))] for one in said.mouths]
    assert list(dict.fromkeys(marked)) == ["Custa", "R$ 5", "tá"], marked
    assert said.letters_at(0) is None and said.letters_at(sum(said.pauses[0]) / 2) is None


def test_a_finished_person_has_all_the_shapes():
    folder = os.environ.get("TOON_BODIES")
    if not folder:
        return print("   no TOON_BODIES: not asked of finished files")
    places.tools()
    import toon_glb
    for path in sorted(Path(folder).glob("cast-*.glb"))[:3]:
        there = {shape for names in toon_glb.shape_names(toon_glb.read(path)[0]).values() for shape in names}
        assert set(SHAPES) <= there, (path.name, set(SHAPES) - there)


if __name__ == "__main__":
    editor_small.run(globals())
