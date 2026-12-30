"""
    License information: data/licenses/makehuman_license.txt

    People told in words: what somebody types in Portuguese becomes a person, and a person becomes a line of Portuguese.

        told = read("mulher, uns 60 anos, baixinha, rosto redondo, nariz largo, cabelo grisalho cacheado, vestido azul")
        told.sex, told.years         # "female", 60; None where nobody said it
        told.kinds                   # {"proportion": ("short", 1.0), "face": ("round", 1.0), "nose": ("broad", 1.0)}: of `kinds.FAMILIES`, and how much of it
        told.values                  # {slider: value}: what no kind says, told from a middling person as they are. What years do is not in it (`aged`)
        told.words                   # {"hair": {...}, "outfit.top": {...}, "wrinkles": 0.55}: {path of the document: value}; None takes a word out
        told.missed                  # ["nariz torto"]: what was not understood, as it was typed
        told.document()              # the words of a document for who starts from a standard woman or man, with `shape`; what nobody said is left out
        say(words)                   # "mulher de 60 anos, baixa, rosto redondo, nariz largo, cabelo cacheado médio grisalho, vestido azul"
        shape_of("short, very stout, round face, double chin", 52)       # {slider: value}, for who is told in a table: `FORMS` has the words

    Nobody is measured here. A word moves a few sliders from where a middling person has them, by numbers chosen by eye, and is no more than where one begins: every slider can be moved
    afterwards. Whatever is a kind of `core/toon/kinds.py` (a round face, a snub nose) is told by its name and has its numbers there.

    How it reads: from left to right, always the longest phrase it knows. A noun opens a subject ("nariz"), and what follows is said of that ("largo e curto") until something follows that
    nobody can say of a nose; after a comma it is rather said of the person, if it can be ("nariz largo, gorda"). Accents, capitals, gender and number do not matter, and a word with a slip
    of the finger in it is taken for its neighbour in the lists. What it does not know it gives back, so that the window can say so: nothing is guessed in silence. Where a word needs
    something nobody said (a dress its cloth, curls their length) it takes what is common, and `say` tells what came out.

    Who wants it to know more words adds them to the lists. The first way to say a thing is the one that `say` takes.
"""
import colorsys
import copy
import difflib
import math
import re
import unicodedata
from dataclasses import dataclass, field

from core.toon import kinds, shape

VERY, LITTLE = 1.3, 0.5


# ---- what somebody looks like

@dataclass(frozen=True)
class Form:
    """`ways`: how one says it, of a person in the masculine. `kind` (family, name) of `kinds.FAMILIES`, or `values`, {slider: value}; `much`: how much of the kind it is."""
    ways: tuple
    kind: tuple = ()
    values: dict = field(default_factory=dict)
    much: float = 1.0

    def does(self):
        """{slider: value} of all of it, those sliders that are there."""
        values = kinds.FAMILIES[self.kind[0]].kind(self.kind[1]).values if self.kind else self.values
        return {slider: self.much * value for slider, value in values.items() if slider in shape.SLIDERS}


def split(ways):
    return tuple(way.strip() for way in ways.split(","))


def is_kind(ways, much=1.0, **of):
    return Form(split(ways), kind=next(iter(of.items())), much=much)


def moves(ways, **values):
    return Form(split(ways), values=values)


FORMS = {
    # ---- the whole figure
    "short": is_kind("baixo, baixote, pequeno", proportion="short"),
    "of low stature": moves("estatura baixa, de baixa estatura", tall=-0.70),
    "tall": moves("alto, altão, de alta estatura, estatura alta", tall=0.55, legs_long=0.10),
    "giant": is_kind("enorme, grandão, gigante, grandalhão", proportion="giant"),
    "thin": is_kind("magro, magrelo, magricela, franzino, magrinho", build="slim"),
    "slim": moves("esbelto, esguio, delgado", weight=-0.14, waist_wide=-0.10, upper_arms=-0.08, thighs=-0.08),
    "average": is_kind("de corpo comum, corpo comum, corpo normal, corpo médio, peso normal", build="middling"),
    "athletic": is_kind("atlético, sarado, malhado, em forma, corpo definido", build="athletic"),
    "strong": is_kind("forte, musculoso, fortão, parrudo, bombado, robusto", build="strong"),
    "full": is_kind("cheio, cheinho, gordinho, rechonchudo, fofinho, encorpado, acima do peso", build="plump"),
    "stout": is_kind("gordo, gordão, obeso, corpulento", build="stout"),
    "curvy": is_kind("curvilíneo, corpo violão, corpo de violão, com curvas, cheio de curvas", build="curvy"),
    "pear-shaped": is_kind("corpo de pera, formato de pera, em forma de pera", build="pear"),
    "barrel-shaped": is_kind("corpo de barril, formato de barril", build="barrel"),
    "round belly": moves("barriga redonda, barrigudo, pançudo, barriga grande, barriga saliente, barriga de chope, barrigão", belly=0.55),
    "flat belly": moves("barriga reta, barriga chapada, barriga lisa, barriga sequinha", belly=-0.25),
    "broad shoulders": moves("ombros largos", shoulders_wide=0.50),
    "narrow shoulders": moves("ombros estreitos", shoulders_wide=-0.45),
    "sloping shoulders": moves("ombros caídos", shoulders_high=-0.45),
    "round back": moves("corcunda, curvado, encurvado, costas curvadas", back_round=0.60),
    "broad back": moves("costas largas", back_broad=0.50),
    "deep chest": moves("peito largo, peitoral largo, peitoral forte, peito estufado", chest_deep=0.45, chest_wide=0.25),
    "large bust": moves("busto grande, seios grandes, peitudo, busto farto", bust_big=0.55),
    "small bust": moves("busto pequeno, seios pequenos", bust_big=-0.45),
    "slim waist": moves("cintura fina, cinturinha", waist_wide=-0.45),
    "broad waist": moves("cintura larga, cintura grossa, sem cintura", waist_wide=0.45),
    "broad hips": moves("quadril largo, ancas largas", hips_wide=0.50, buttocks=0.25),
    "narrow hips": moves("quadril estreito", hips_wide=-0.40),
    "round seat": moves("bumbum grande, bunda grande, bumbum redondo", buttocks=0.60),
    "long legs": is_kind("pernas compridas, pernas longas, pernudo", 0.8, proportion="long_legs"),
    "short legs": moves("pernas curtas", legs_long=-0.45),
    "long trunk": moves("tronco comprido, tronco longo", torso_long=0.45, legs_long=-0.25),
    "thick legs": moves("pernas grossas, coxas grossas, pernas fortes", thighs=0.45, calves=0.45, ankles=0.25),
    "thin legs": moves("pernas finas, canelas finas", thighs=-0.40, calves=-0.45, ankles=-0.25),
    "thick arms": moves("braços grossos, braços fortes, braçudo", upper_arms=0.45, forearms=0.45, wrists=0.25),
    "thin arms": moves("braços finos", upper_arms=-0.45, forearms=-0.40),
    "long arms": moves("braços compridos, braços longos", arms_long=0.50),
    "short arms": moves("braços curtos", arms_long=-0.45),
    "long neck": moves("pescoço comprido, pescoço longo, pescoçudo", neck_long=0.50, neck_thick=-0.10),
    "short neck": moves("pescoço curto, sem pescoço", neck_long=-0.50),
    "thick neck": moves("pescoço grosso, pescoço largo, pescoço forte", neck_thick=0.50),
    "thin neck": moves("pescoço fino", neck_thick=-0.45),
    "large hands": moves("mãos grandes", hands_big=0.50),
    "small hands": moves("mãos pequenas", hands_big=-0.35),
    "large feet": moves("pés grandes", feet_big=0.50),
    "large head": is_kind("cabeça grande, cabeçudo, cabeção", proportion="big_head"),
    "small head": moves("cabeça pequena", head_big=-0.35),
    # ---- the face
    "oval face": is_kind("rosto oval, rosto ovalado", face="oval"),
    "round face": is_kind("rosto redondo, rosto arredondado, rosto cheio, rosto gordo, rosto de lua", face="round"),
    "square face": is_kind("rosto quadrado, rosto anguloso", face="square"),
    "heart-shaped face": is_kind("rosto de coração, rosto em forma de coração, rosto em formato de coração, rosto triangular", face="heart"),
    "long face": is_kind("rosto comprido, rosto longo, rosto alongado", face="long"),
    "big jaw": is_kind("queixo grande, queixudo, queixão, maxilar largo", face="broad_jaw"),
    "broad face": moves("rosto largo", face_wide=0.50, jaw_wide=0.20),
    "narrow face": moves("rosto estreito, rosto fino, rosto magro", face_wide=-0.45, jaw_wide=-0.20),
    "high forehead": moves("testa alta, testa grande, testudo", forehead_high=0.50),
    "low forehead": moves("testa baixa, testa curta, testa pequena", forehead_high=-0.45),
    "broad forehead": moves("testa larga", forehead_wide=0.45, temples=0.25),
    "full cheeks": moves("bochechas cheias, bochechudo, bochechas grandes, bochechas gordas, bochechas fofas, bochechas redondas", cheeks_full=0.50),
    "hollow cheeks": moves("bochechas fundas, rosto encovado, bochechas magras", cheeks_full=-0.50),
    "hanging cheeks": moves("bochechas caídas, bochechas flácidas", jowls=0.60),
    "high cheekbones": moves("maçãs altas, maçãs do rosto altas, maçãs marcadas, maçãs salientes", cheekbones_out=0.45, cheekbones_high=0.35),
    "strong jaw": moves("maxilar forte, maxilar marcado, maxilar quadrado, maxilar definido", jaw_wide=0.35, jaw_corner=0.50, chin_out=0.15),
    "soft jaw": moves("maxilar suave, maxilar delicado, maxilar redondo", jaw_corner=-0.45, jaw_wide=-0.15),
    "pointed chin": moves("queixo fino, queixo pontudo, queixo pontiagudo", chin_wide=-0.50, chin_long=0.10),
    "broad chin": moves("queixo largo, queixo quadrado", chin_wide=0.50),
    "long chin": moves("queixo comprido, queixo longo", chin_long=0.50),
    "short chin": moves("queixo curto, queixo pequeno", chin_long=-0.45),
    "chin set forward": moves("queixo para frente, queixo saliente, queixo projetado", chin_out=0.45),
    "chin set back": moves("queixo recuado, queixo para trás, sem queixo", chin_out=-0.45),
    "double chin": moves("papada, queixo duplo", under_chin=0.60),
    # ---- eyes and brows
    "large eyes": is_kind("olhos grandes, olhão, olhudo, olhos enormes", eyes="large"),
    "small eyes": is_kind("olhos pequenos, olhos miúdos, olhinhos", eyes="small"),
    "round eyes": is_kind("olhos redondos, olhos arregalados", eyes="round"),
    "almond eyes": is_kind("olhos amendoados", eyes="almond"),
    "slanted eyes": is_kind("olhos puxados, olhos oblíquos", eyes="slanted"),
    "drooping eyes": is_kind("olhos caídos, olhos tristes", eyes="drooping"),
    "narrow eyes": moves("olhos apertados, olhos estreitos, olhos semicerrados", eyes_high=-0.50),
    "eyes set wide": moves("olhos afastados, olhos separados", eyes_apart=0.45),
    "eyes set close": moves("olhos juntos, olhos próximos", eyes_apart=-0.40),
    "deep-set eyes": moves("olhos fundos, olhos profundos", eyes_deep=0.45, brow_bone=0.25),
    "bulging eyes": moves("olhos saltados, olhos esbugalhados", eyes_deep=-0.50),
    "bags under the eyes": moves("olheiras, bolsas nos olhos, bolsas embaixo dos olhos, bolsas sob os olhos, olhos cansados", eye_bags=0.60),
    "heavy lids": moves("pálpebras caídas, pálpebras pesadas, olhos pesados", lid_hood=0.60),
    "high brows": is_kind("sobrancelhas altas", brows="high"),
    "fierce brows": is_kind("sobrancelhas bravas, cara de bravo, cara fechada, bravo", brows="fierce"),
    "sad brows": is_kind("sobrancelhas tristes, cara de triste, triste", brows="sad"),
    "low brows": moves("sobrancelhas baixas", brows_up=-0.45),
    "joined brows": moves("sobrancelhas juntas, monocelha", brows_apart=-0.60),
    "marked brow bone": moves("testa marcada", brow_bone=0.50),
    # ---- the nose
    "small nose": is_kind("nariz pequeno, narizinho, nariz delicado", nose="small"),
    "thin nose": is_kind("nariz fino, nariz afilado, nariz estreito", nose="thin"),
    "broad nose": is_kind("nariz largo, nariz alargado", nose="broad"),
    "snub nose": is_kind("nariz arrebitado, nariz empinado", nose="snub"),
    "hooked nose": is_kind("nariz aquilino, nariz adunco, nariz curvado, nariz de gavião", nose="hooked"),
    "round nose": is_kind("nariz de batata, nariz redondo, nariz arredondado, nariz de bolota, nariz gordo", nose="bulbous"),
    "large nose": moves("nariz grande, narigudo, narigão", nose_long=0.30, nose_wide=0.30, nose_out=0.35, nose_tip_big=0.30),
    "long nose": moves("nariz comprido, nariz longo", nose_long=0.50),
    "short nose": moves("nariz curto", nose_long=-0.45),
    "flat nose": moves("nariz achatado, nariz chato", nose_out=-0.45, nose_root=-0.35),
    # ---- the mouth, the ears
    "small mouth": is_kind("boca pequena, boquinha", mouth="small"),
    "full lips": is_kind("lábios cheios, lábios carnudos, lábios grossos, boca carnuda, beiçudo", mouth="full"),
    "thin lips": is_kind("lábios finos, boca fina", mouth="thin"),
    "wide mouth": is_kind("boca larga, boca grande, bocão, bocudo", mouth="wide"),
    "heart-shaped mouth": is_kind("boca de coração, lábios de coração", mouth="heart"),
    "smiling mouth": is_kind("boca sorridente, sorridente, risonho, boca risonha", mouth="smiling"),
    "stern mouth": moves("boca séria, sério, cara séria, sisudo", mouth_corners=-0.35),
    "small ears": is_kind("orelhas pequenas", ears="small"),
    "large ears": is_kind("orelhas grandes, orelhudo", ears="large"),
    "ears that stand off": is_kind("orelhas de abano, orelhas abertas", ears="standing_off"),
}
# What a subject is called; the first is the one the ways above are told with.
SUBJECTS = {name: ways or name for name, ways in {
    "corpo": "corpo, físico, porte", "estatura": "estatura, altura", "barriga": "barriga, pança", "ombros": "", "costas": "", "peito": "", "peitoral": "peitoral, tórax", "busto": "busto, seios", "cintura": "",
    "quadril": "quadril, quadris, ancas", "bumbum": "bumbum, bunda", "pernas": "pernas, coxas, canelas", "braços": "", "pescoço": "", "mãos": "", "pés": "pés, pé", "cabeça": "",
    "rosto": "rosto, face, rostinho", "testa": "", "bochechas": "", "maçãs": "maçãs do rosto, maçãs", "maxilar": "maxilar, mandíbula", "queixo": "", "olhos": "olhos, olhar", "pálpebras": "",
    "sobrancelhas": "", "nariz": "", "boca": "boca, lábios, beiços", "orelhas": ""}.items()}
# What years do besides is in `kinds.AGES`. From `GROWN` to `AGED` somebody comes into it, and beyond that it goes on; wrinkles come by the same way.
GROWN, AGED, YOUNG = 42, 70, 21
WRINKLED = {42: 0.0, 55: 0.35, 70: 0.80, 85: 1.0}
# From these years on hair is grey, and white, if nobody says its colour.
GREY_FROM, WHITE_FROM = 62, 74


# ---- colours, by their names

COLOURS = {
    "branco": (244, 242, 236), "creme": (238, 226, 200), "off white": (238, 226, 200), "bege": (206, 184, 150), "areia": (206, 184, 150), "caqui": (168, 146, 104), "caramelo": (176, 112, 62),
    "marrom": (112, 76, 52), "café": (84, 56, 40), "preto": (32, 32, 36), "grafite": (62, 64, 70), "chumbo": (62, 64, 70), "cinza": (120, 122, 128), "cinza claro": (184, 186, 190),
    "amarelo": (250, 196, 40), "mostarda": (208, 154, 40), "laranja": (244, 124, 36), "coral": (240, 96, 84), "salmão": (244, 150, 124), "vermelho": (206, 38, 48), "vinho": (120, 28, 48),
    "bordô": (120, 28, 48), "rosa": (240, 110, 150), "rosa claro": (248, 186, 204), "rosa choque": (232, 40, 124), "pink": (232, 40, 124), "lilás": (180, 150, 214), "roxo": (112, 60, 160),
    "violeta": (112, 60, 160), "verde": (24, 134, 80), "verde escuro": (16, 88, 64), "verde claro": (132, 204, 140), "verde limão": (170, 224, 50), "limão": (170, 224, 50), "verde musgo": (94, 108, 70),
    "musgo": (94, 108, 70), "oliva": (94, 108, 70), "verde água": (120, 210, 190), "turquesa": (30, 160, 160), "petróleo": (20, 92, 104), "azul": (28, 84, 180), "azul claro": (120, 190, 230),
    "azul bebê": (160, 206, 236), "azul marinho": (28, 40, 78), "marinho": (28, 40, 78), "azul escuro": (28, 40, 78), "azul royal": (32, 66, 190), "dourado": (236, 184, 72), "ouro": (236, 184, 72),
    "prateado": (206, 208, 214), "prata": (206, 208, 214),
}
# Of hair: names as people say them of a head.
HAIRS = {
    "preto": (46, 34, 29), "castanho escuro": (58, 39, 29), "castanho": (84, 55, 38), "castanho claro": (122, 82, 54), "mel": (168, 116, 64), "loiro escuro": (160, 116, 68), "loiro": (212, 168, 102),
    "loiro claro": (232, 204, 146), "loiro platinado": (236, 226, 206), "platinado": (236, 226, 206), "ruivo": (172, 74, 36), "acobreado": (150, 76, 40), "grisalho": (152, 147, 143),
    "cinza": (152, 147, 143), "branco": (216, 212, 206), "escuro": (46, 34, 29), "marrom": (84, 55, 38), "dourado": (212, 168, 102),
}
# Those of the clothes that hair is dyed in; the others stay names of a cloth.
DYES = {name: COLOURS[name] for name in ("azul", "rosa", "roxo", "verde", "vermelho", "laranja", "lilás")}
# The tones of `toon_people.TONES`, from dark to light, and the colours of its EYES.
SKINS = {
    "deep": "retinta, negra retinta, muito escura, bem escura, muito negra, bem negra", "deep-warm": "negra, preta", "dark": "escura", "dark-brown": "morena escura, marrom, bem morena, muito morena",
    "brown": "morena, parda escura", "golden-brown": "dourada, morena dourada", "light-brown": "morena clara, parda, parda clara", "tanned": "bronzeada, queimada de sol",
    "olive": "oliva, azeitonada", "fair": "clara, branca", "fair-rosy": "clara rosada, rosada, muito clara, bem clara, pálida, muito branca, bem branca",
}
IRISES = {
    "dark": "castanhos escuros, pretos, escuros, negros", "brown": "castanhos, marrons", "light-brown": "castanhos claros", "honey": "cor de mel, mel, âmbar", "green": "verdes, claros", "blue": "azuis",
    "grey": "cinzentos, cinzas, acinzentados",
}
FRECKLES = 40
FRAME = (70, 46, 34)              # of glasses, if nobody says its colour
INK, PEARL, GOLD = (26, 20, 18), (244, 240, 232), (236, 184, 72)


# ---- hair and beard

# What a word says of hair: its style, how long it is, and what else the generator knows (`toon_people`).
HAIR = {
    "liso, escorrido, alisado": dict(style="waves", wave=0.0),
    "ondulado, ondas": dict(style="waves"),
    "cacheado, cachos, cachinhos, encaracolado, enrolado, cachiado": dict(style="curls"),
    "crespo": dict(style="tight"),
    "black power, blackpower, black, afro": dict(style="afro", length="long"),
    "de tranças, tranças, trança, box braids, tranças soltas, trancinhas, trançado": dict(style="box_braids"),
    "trança nagô, nagô, trança raiz, tranças coladas, trancinhas coladas": dict(style="cornrows"),
    "de dreads, dreads, dreadlocks, rasta, rastafári": dict(style="dreads"),
    "coque, preso em coque, coque alto": dict(style="bun", high=0.8),
    "coque baixo": dict(style="bun", high=-0.6),
    "dois coques, coques, chiquinhas, maria chiquinha, pompons, dois pompons": dict(style="puffs"),
    "rabo de cavalo, rabo, preso, amarrado": dict(style="ponytail"),
    "topete": dict(style="short", way="front", quiff=1.0),
    "penteado para trás, para trás, lambido": dict(style="short", way="back"),
    "de lado, para o lado, penteado de lado, joãozinho, pixie": dict(style="short", way="side"),
    "arrepiado, espetado": dict(style="top", length="long"),
    "chanel": dict(style="waves", length="chin", inward=1.0),
    "careca, raspado, calvo, máquina zero, sem cabelo": dict(style="bald"),
    "de turbante, turbante, turbante na cabeça, lenço na cabeça, pano na cabeça": dict(style="turban"),
    "bem curto, muito curto, rente, batidinho, militar, curtíssimo": dict(length="close"),
    "curto, curtinho": dict(length="short"),
    "médio, na altura do ombro, até o ombro, no ombro, meio comprido": dict(length="middle"),
    "até o queixo, na altura do queixo": dict(length="chin"),
    "comprido, longo, grande, até a cintura, nas costas, até as costas, no meio das costas": dict(length="long"),
    "bem comprido, muito comprido, bem longo, muito longo": dict(length="long", much=1.15),
    "cheio, volumoso, armado, com volume": dict(full=1.3),
    "ralo, fino, pouco": dict(full=0.7),
    "degradê, disfarçado, fade, raspado dos lados, raspado do lado, lados raspados, raspado nas laterais": dict(fade=(0.6, 5.0)),
    "com entradas, entradas, meio careca, ficando careca, calvície": dict(line="receding"),
    "partido no meio, dividido no meio": dict(way="middle"),
    "com franja, franja, franjinha": dict(fringe=0.9),
    "solto, natural, normal": {},
}
# What of it one also says of the person: "homem careca", "moça de tranças".
OF_A_PERSON = ("cacheado, crespo, black power, afro, de tranças, tranças, trancinhas, trança nagô, nagô, de dreads, dreads, dreadlocks, rasta, coque, dois coques, coques, chiquinhas, maria chiquinha, "
               "rabo de cavalo, topete, careca, calvo, turbante, lenço na cabeça, pano na cabeça, meio careca, franja, com franja, com entradas")
STRANDS = {"streaks": "mechas, luzes, reflexos, com mechas, com luzes", "tip": "pontas, com pontas, nas pontas, ombré, californianas"}
# How long hair is, in the numbers of each style (`toon_people`): the word there, how long if nobody says it, and the lengths.
LENGTHS = ("close", "short", "chin", "middle", "long")
LONG = {style: (word, usual, dict(zip(LENGTHS, sizes))) for style, (word, usual, sizes) in {
    "curls": ("long", "middle", (7.5, 10.0, 13.0, 17.0, 23.0)), "waves": ("long", "middle", (8.0, 11.0, 13.0, 20.0, 31.0)), "box_braids": ("long", "long", (12.0, 17.0, 17.5, 26.0, 36.0)),
    "dreads": ("long", "middle", (9.0, 12.0, 13.0, 17.0, 26.0)), "ponytail": ("long", "middle", (10.0, 14.0, 14.5, 22.0, 30.0)), "afro": ("tall", "middle", (1.6, 2.4, 3.2, 3.6, 5.2)),
    "coils": ("tall", "short", (0.6, 1.0, 1.3, 1.4, 1.8)), "top": ("tall", "middle", (1.4, 2.0, 2.5, 2.6, 3.3)), "short": ("lift", "short", (0.7, 1.3, 1.8, 1.9, 2.2)),
    "puffs": ("size", "middle", (2.8, 3.4, 3.8, 3.9, 4.8))}.items()}
TWO_PUFFS = ((-6.2, 5.6, 166.0), (6.5, 5.6, 166.0))
BEARD = {
    "cheia, cerrada, grande, comprida, longa, grossa, densa, fechada": dict(kind="full", strength=0.88),
    "curta, aparada, bem feita, feita, desenhada": dict(kind="full", strength=0.80),
    "por fazer, rala, de três dias, curtinha, falhada": dict(kind="stubble", strength=0.36),
}
MOUSTACHE = {"fino, fininho, ralo": dict(kind="thin moustache", strength=0.86), "grosso, grande, cheio": dict(kind="moustache", strength=0.86, size=1.5)}
# (its ways, what it is); that of the chin and that of the lip take different words after them.
BEARDS = (("barba, barbudo", "beard", dict(kind="full", strength=0.86)), ("cavanhaque", "beard", dict(kind="goatee", strength=0.86)), ("barbicha", "beard", dict(kind="chin tuft", strength=0.86)),
          ("bigode", "moustache", dict(kind="moustache", strength=0.86)), ("bigodudo, bigodão", "moustache", dict(kind="moustache", strength=0.86, size=1.5)),
          ("bigodinho", "moustache", dict(kind="thin moustache", strength=0.86)))


# ---- what people wear

@dataclass(frozen=True)
class Garment:
    ways: tuple
    slot: str
    female: str = ""              # what it is for a woman and for a man in `toon_clothes.GARMENTS`; nothing: there is none
    male: str = ""
    cloth: tuple = COLOURS["branco"]
    second: str = ""              # what a second colour that is said is of
    cut: str = "cloth"            # which of its colours is the one that is said first
    more: dict = field(default_factory=dict)          # the colours it needs besides
    patterned: bool = False
    denim: str = ""
    parts: tuple = ()             # which of PARTS may have a colour of their own


def garment(ways, slot, female="", male="", **about):
    return Garment(split(ways), slot, female, male, **about)


SOLE = dict(shoe=(70, 56, 46), insole=(70, 56, 46))
GARMENTS = {
    "tee": garment("camiseta, camiseta de malha, t shirt, blusa, blusinha, baby look", "top", "tee", "tee", second="trim", patterned=True, parts=("trim", "sleeves")),
    "shirt": garment("camisa, camisa social, camisa de botão", "top", "", "shirt", second="collar", more=dict(button=(246, 244, 238)), patterned=True, parts=("collar",)),
    "tank": garment("regata, camiseta regata, camisa regata", "top", "", "tank", second="trim", parts=("trim",)),
    "suit": garment("terno, terno e gravata, paletó, terno completo", "top", "", "suit", cloth=COLOURS["azul marinho"]),
    "blazer": garment("blazer, casaquinho, terninho", "top", "blazer", "", cloth=COLOURS["azul marinho"]),
    "dress": garment("vestido, vestidinho", "top", "dress", "", cloth=COLOURS["azul"], patterned=True),
    "swim": garment("biquíni, maiô, roupa de banho, roupa de praia", "top", "swim", "", cloth=COLOURS["coral"], second="edge", patterned=True, parts=("edge",)),
    "shorts": garment("short, shortinho, bermuda, calção, bermuda de praia, sunga, calção de banho", "bottom", "shorts", "shorts", cloth=COLOURS["cinza"], second="side", more=dict(cord=COLOURS["branco"]),
                      patterned=True, parts=("side", "waistband")),
    "denim shorts": garment("short jeans, bermuda jeans, short de jeans", "bottom", "denim_shorts", "", denim="blue"),
    "jeans": garment("calça jeans, jeans, calça de jeans", "bottom", "jeans", "trousers", denim="blue"),
    "trousers": garment("calça, calça comprida, calça de sarja", "bottom", "trousers", "trousers", cloth=COLOURS["grafite"], second="side", parts=("side",)),
    "suit trousers": garment("calça social, calça de alfaiataria", "bottom", "suit_trousers", "suit_trousers", cloth=COLOURS["grafite"]),
    "sneakers": garment("tênis, tênis de corrida, tênis esportivo", "shoes", "sneakers", "sneakers", second="detail", cut="shoe", more=dict(sole=COLOURS["branco"]), parts=("sole", "detail")),
    "dress shoes": garment("sapato social, sapato, sapato de couro, mocassim", "shoes", "", "dress_shoes", cloth=COLOURS["preto"], cut="shoe"),
    "heels": garment("salto alto, salto, sapato de salto, scarpin, sapato social, sapato", "shoes", "heels", "", cloth=COLOURS["preto"], cut="shoe"),
    "sandals": garment("sandália, rasteirinha, sandália de couro", "shoes", "sandals", "slides", cloth=COLOURS["caramelo"], cut="strap", more=SOLE),
    "slides": garment("chinelo slide, slide", "shoes", "slides", "slides", cloth=COLOURS["preto"], cut="strap", more=SOLE),
    "flipflops": garment("chinelo, chinelo de dedo, havaianas", "shoes", "flipflops", "flipflops", cloth=COLOURS["azul"], second="insole", cut="strap"),
}
WASHES = {"blue": "azul", "dark": "azul escuro, escuro, azul marinho", "light": "azul claro, claro, lavado, desbotado", "black": "preto", "white": "branco", "sand": "bege, caqui"}
DENIM = {
    "blue": dict(cloth=(64, 98, 146), worn=(122, 150, 184), thread=(190, 156, 108)), "dark": dict(cloth=(44, 62, 98), worn=(84, 104, 140), thread=(168, 136, 96)),
    "light": dict(cloth=(120, 158, 196), worn=(172, 198, 220), thread=(206, 176, 130)), "black": dict(cloth=(52, 54, 60), worn=(88, 90, 98), thread=(108, 106, 104)),
    "white": dict(cloth=(232, 230, 222), worn=(244, 243, 238), thread=(206, 202, 190)), "sand": dict(cloth=(200, 186, 160), worn=(222, 212, 192), thread=(176, 158, 128)),
}
PATTERNS = {
    "plain": "liso, de uma cor só, básico", "stripes": "listrado, de listras, com listras, listras", "checks": "xadrez, de xadrez, quadriculado", "dots": "de bolinhas, com bolinhas, poá, de poá, bolinhas",
    "chintz": "florido, floral, de flores, com flores, estampa de flores, estampado de flores", "foliage": "de folhas, com folhas, folhagem, de folhagem, tropical, estampado, estampa de folhas",
    "leopard": "de oncinha, de onça, oncinha, onça, animal print", "tiedye": "tie dye", "promenade": "de calçadão, calçadão, ondas de copacabana, com ondas, de ondas",
}
# The colours a pattern has besides its cloth (`toon_patterns`), and what they are if nobody says so; None: whatever goes with the cloth. And how wide a tile is, metres.
COLOURED = {
    "stripes": (0.05, dict(stripe=None)), "checks": (0.05, dict(stripe=None, line=(248, 246, 240))), "dots": (0.032, dict(dot=None)), "promenade": (0.09, dict(wave=None)),
    "chintz": (0.09, dict(flower=None, other=(238, 100, 78), third=(250, 196, 60), leaf=(24, 122, 70), middle=(250, 206, 60))),
    "foliage": (0.14, dict(leaf=(24, 134, 80), other=(20, 104, 98), third=(244, 170, 60))), "tiedye": (0.14, dict(leaf=(240, 110, 150), other=(244, 124, 36), third=(250, 196, 40))),
    "leopard": (0.075, dict(spot=(58, 38, 28), heart=(186, 122, 66))),
}
# The cloth of a pattern that has one of its own.
GROUND = {"foliage": COLOURS["creme"], "chintz": COLOURS["creme"], "promenade": (24, 24, 28), "leopard": (222, 170, 104)}
PARTS = {"trim": "gola, barra, com gola", "sleeves": "mangas, com mangas", "collar": "colarinho", "side": "faixa, faixa lateral, listra lateral", "sole": "sola, solado", "waistband": "cós, elástico",
         "edge": "borda", "detail": "detalhe, detalhes, com detalhes, cadarço"}
GLASSES = {
    "redondos, de armação redonda": dict(shape="round"), "quadrados, retangulares, de armação quadrada": dict(shape="square"), "de grau, de armação, armação, de leitura": {},
    "escuros, de sol": dict(lens=(26, 22, 24)), "na cabeça, no cabelo": dict(up=True, lens=(26, 22, 24)), "grossos, de armação grossa": dict(thick=1.3), "finos, de armação fina": dict(thick=0.85),
}
# Of the other things that are worn (`toon_people`, worn): how they are called, what they are if nobody says more, and what one says of them.
WORN = {
    "hoops": ("argolas, brincos de argola", dict(size=1.4, colour=GOLD), {"grandes, enormes": dict(size=2.0), "pequenas": dict(size=1.1)}),
    "studs": ("brincos, brinquinhos", dict(colour=GOLD), {"de pérola, pérola": dict(colour=PEARL)}),
    "cap": ("boné", dict(colour=COLOURS["azul marinho"]), {}),
    "hat": ("chapéu", dict(shape="straw", colour=(222, 186, 120), band=(150, 60, 40)),
            {"de palha": dict(shape="straw"), "panamá, de sambista, de malandro": dict(shape="boater", colour=(244, 238, 222), band=(170, 26, 34))}),
}


# ---- words as they are typed

# Gone from a phrase before it is looked up.
ARTICLES = {"o", "a", "os", "as", "um", "uma", "uns", "umas"}
# One word for another: prepositions with their articles, and what is often written another way.
SAME = {**dict.fromkeys("da do das dos d".split(), "de"), **dict.fromkeys("na no nas nos num numa ao aos".split(), "em"), **dict.fromkeys("pelo pela pelos pelas".split(), "por"), "pra": "para", "pro": "para",
        "c": "com", "duas": "dois", "sombrancelha": "sobrancelha", "sombrancelhas": "sobrancelhas", "loura": "loira", "louro": "loiro", "louras": "loiras", "louros": "loiros", "jeens": "jeans", "jean": "jeans",
        "marron": "marrom", "marrons": "marrom", "cabelao": "cabelo", "cabelinho": "cabelo", "mexas": "mechas", "shorts": "short", "labios": "boca", "labio": "boca", "beicos": "boca"}
# Words that say nothing of anybody.
GLUE = set("e de em com que tem ter usa usando usar veste vestindo vestida vestidas esta estar ser sendo sao eh ela ele seu sua seus suas por para tipo estilo cor cores tom tons pessoa personagem "
           "alguem figura aparencia jeito cerca mais ou mas tambem todo toda quero queria faz faca cria crie criar gera gere me etc bom boa idade aproximadamente dois par roupa roupas traje calcando forma formato "
           "brasileiro brasileira carioca bonito bonita simpatico simpatica elegante estampa la ja anos".split())
MUCH = {**dict.fromkeys("muito muita muitos muitas bem super bastante extremamente mega hiper tao demais".split(), VERY),
        **dict.fromkeys("pouco pouca poucos poucas pouquinho meio levemente ligeiramente quase algumas alguns".split(), LITTLE)}
NOT = {"nao", "nunca", "nem"}
NUMBERS = {"dezesseis": 16, "dezessete": 17, "dezoito": 18, "dezenove": 19, "vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60, "setenta": 70, "oitenta": 80, "noventa": 90}
ONES = {"um": 1, "uma": 1, "dois": 2, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9, "poucos": 3, "tantos": 7, "tal": 4}
# Who somebody is: (sex, years), None where the word does not say it; "ending": the ending tells the sex.
PEOPLE = {
    "mulher": ("female", None), "homem": ("male", None), "moça": ("ending", 23), "rapaz": ("male", 23), "senhora": ("ending", 62), "menina": ("ending", 17), "garota": ("ending", 17), "jovem": (None, 21),
    "adolescente": (None, 16), "velho": ("ending", 73), "velhinho": ("ending", 77), "idoso": ("ending", 73), "vovozinha": ("ending", 73), "coroa": (None, 56), "adulto": ("ending", 35), "tio": ("ending", 48),
    "meia idade": (None, 50), "trintão": ("ending", 34), "quarentão": ("ending", 44), "cinquentão": ("ending", 54), "sessentão": ("ending", 64), "cara": ("male", None), "sujeito": ("male", None),
    "novinho": ("ending", 18), "maduro": ("ending", 50),
}


def plain(text):
    """Lower case, without accents: what people leave out when they type."""
    return "".join(letter for letter in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(letter))


def root(word):
    """A word without its ending, gender and number. Those of the lists and those that are typed go through it alike, so it need not be a word."""
    if len(word) < 4:
        return word
    for end, other in (("oes", "ao"), ("aes", "ao"), ("ais", "al"), ("eis", "el"), ("uis", "ul"), ("ns", "m"), ("res", "r"), ("zes", "z"), ("s", "")):
        if word.endswith(end):
            word = word[:-len(end)] + other
            break
    return word[:-1] if len(word) > 3 and word[-1] in "aoe" else word


def key(text):
    """A phrase as it is looked up: the roots of its words, without articles."""
    return tuple(root(SAME.get(word, word)) for word in re.findall(r"[a-z]+", plain(text)) if word not in ARTICLES)


def gender(word):
    """"f" or "m" by the ending of a word; None where it does not tell."""
    return {"a": "f", "o": "m", "r": "m", "l": "m", "z": "m"}.get(re.sub("s$", "", plain(word))[-1:])


def lookup(table):
    """{key: what it means} from {"one way, another": what it means}."""
    return {key(way): meaning for ways, meaning in table.items() for way in split(ways)}


def lookup_back(table):
    """The same from {what it means: "one way, another"}."""
    return {key(way): meaning for meaning, ways in table.items() for way in split(ways)}


SUBJECT_OF = lookup_back(SUBJECTS)


def of_the_forms():
    """What is said of a person, {key: word of FORMS}, and what of a subject, {subject: {key: word}}."""
    person, subjects = {}, {name: {} for name in SUBJECTS}
    for word, form in FORMS.items():
        for whole in map(key, form.ways):
            person.setdefault(whole, word)
            count = next((count for count in (3, 2, 1) if len(whole) > count and whole[:count] in SUBJECT_OF), None)
            if count:
                subjects[SUBJECT_OF[whole[:count]]].setdefault(whole[count:], word)
    return person, subjects


FORM_OF_PERSON, FORM_OF = of_the_forms()
HAIR_SAYS, BEARD_SAYS, MOUSTACHE_SAYS, GLASSES_SAY, PERSON_OF = (lookup(table) for table in (HAIR, BEARD, MOUSTACHE, GLASSES, PEOPLE))
SKIN_OF, IRIS_OF, PATTERN_OF, PART_OF, WASH_OF, STRAND_OF = (lookup_back(table) for table in (SKINS, IRISES, PATTERNS, PARTS, WASHES, STRANDS))
COLOUR_OF, HAIR_COLOUR_OF, NAMED = lookup(COLOURS), lookup({**DYES, **HAIRS}), {key(way) for way in split(OF_A_PERSON)}
WORN_OF = {name: lookup(says) for name, (_, _, says) in WORN.items()}
WORN_NAMES = lookup_back({name: ways for name, (ways, _, _) in WORN.items()})
BEARD_NAMES = {key(way): (subject, says) for ways, subject, says in BEARDS for way in split(ways)}
# What a woman and a man call alike may be two garments: the names of both.
GARMENT_OF = {}
for _name, _one in GARMENTS.items():
    for _way in map(key, _one.ways):
        GARMENT_OF[_way] = (*GARMENT_OF.get(_way, ()), _name)
BROWS = lookup({"grossas, cheias": ("thick", 1.35), "finas, ralas": ("thick", 0.72), "arqueadas": ("arch", 1.35), "retas": ("arch", 0.70), "com risco, falhada, com falha, com corte": ("slit", True)})
# What is said of a person and means their skin or their hair: "negra", "loiro".
SKINNED = lookup({"negro, preto": "deep-warm", "retinto, negro retinto": "deep", "moreno": "brown", "moreno claro, pardo": "light-brown", "moreno escuro": "dark-brown", "branco": "fair", "bronzeado, queimado de sol": "tanned"})
DYED = lookup({"loiro": "loiro", "ruivo": "ruivo", "grisalho": "grisalho"})
NOTHING = lookup({
    "barba, cavanhaque, bigode": {"beard": None}, "óculos": {"worn.glasses": None}, "brincos, argolas": {"worn.hoops": None, "worn.studs": None}, "boné": {"worn.cap": None}, "chapéu": {"worn.hat": None},
    "sardas": {"freckles": 0}, "rugas": {"wrinkles": 0.0}, "sapatos, tênis, sandália, chinelo": {"outfit.shoes": None}, "maquiagem": {"makeup": None}, "tatuagem": {"tattoos": None}})
SINGLE = lookup({"sardas, sardento": "freckles", "rugas, enrugado, marcas de expressão": "wrinkles", "corado, bochechas rosadas, bochechas coradas": "blush", "descalço, pés descalços": "barefoot",
                 "cabelo, cabeleira, penteado": "hair", "pele": "skin", "cabeludo": "long hair", "óculos": "glasses", "óculos escuros, óculos de sol": "sunglasses"})
ROOTS = {word for table in (FORM_OF_PERSON, SUBJECT_OF, HAIR_SAYS, BEARD_SAYS, GLASSES_SAY, COLOUR_OF, HAIR_COLOUR_OF, SKIN_OF, IRIS_OF, PATTERN_OF, PART_OF, GARMENT_OF, PERSON_OF, SINGLE)
         for phrase in table for word in phrase}
KNOWN = sorted(word for word in ROOTS if len(word) > 4)


# ---- what was told

@dataclass
class Told:
    sex: str = None
    years: int = None
    kinds: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)
    words: dict = field(default_factory=dict)
    missed: list = field(default_factory=list)
    form: list = field(default_factory=list)          # [(word of FORMS, how much)], as it was said

    def line(self):
        """The form as a line that can be read again (`shape_of`)."""
        return ", ".join({VERY: "very ", LITTLE: "a little "}.get(much, "") + word for word, much in self.form)

    def shape(self, marks=None):
        """What the sliders say then, years and all: {slider: value}."""
        return summed(self.kinds, self.values, self.years, marks)

    def document(self, marks=None):
        """The words of a document (`core/toon/person.py`), nested as they are there, with nothing in them that nobody said."""
        out = {"sex": self.sex or "female", "years": self.years, "form": self.line(), "shape": self.shape(marks)}
        for path, value in self.words.items():
            place, *more = path.split(".")
            if not more:
                out[place] = value
            elif value is not None:
                out[place] = {**(out.get(place) or {}), more[0]: value}
        return {word: value for word, value in out.items() if value not in (None, "", {})}


def add(form, much, told_kinds, values):
    """Lays a word of FORMS over what was told. Of two kinds of one family the second comes on top by its sliders: "baixa, cabeçuda" are both proportions."""
    if form.kind and form.kind[0] not in told_kinds:
        told_kinds[form.kind[0]] = (form.kind[1], round(form.much * much, 3))
    elif not form.kind or told_kinds[form.kind[0]][0] != form.kind[1]:
        for slider, value in form.does().items():
            values[slider] = round(values.get(slider, 0.0) + much * value, 3)


def phrases_of(line):
    """[(word of FORMS, how much)] of a line in those words, with `very` or `a little` before each that is more or less."""
    out = []
    for phrase in filter(None, (part.strip() for part in line.split(","))):
        start, much = next(((start, much) for start, much in (("very ", VERY), ("a little ", LITTLE)) if phrase.startswith(start)), ("", 1.0))
        word = phrase[len(start):]
        if word not in FORMS:
            raise KeyError(f"nobody knows {phrase!r}; near it: {', '.join(difflib.get_close_matches(word, FORMS, 3, 0.4)) or 'nothing'}")
        out.append((word, much))
    return out


def form_of(line):
    """The kinds and the values of a line in the words of FORMS: ({family: (name, much)}, {slider: value})."""
    told_kinds, values = {}, {}
    for word, much in phrases_of(line):
        add(FORMS[word], much, told_kinds, values)
    return told_kinds, values


def aged(years):
    """What years do to a shape, {slider: value}: the young have something of what is young, from forty-two on one comes into age, and at seventy one is there."""
    if years is None:
        return {}
    share, of = (min((years - GROWN) / (AGED - GROWN), 1.4), "old") if years > GROWN else (min((YOUNG + 4 - years) / 8, 1.0), "young")
    return {slider: round(share * value, 3) for slider, value in kinds.AGES[of][1].items() if slider in shape.SLIDERS} if share > 0 else {}


def wrinkled(years):
    """How many wrinkles somebody has at that age, 0..1."""
    ages = sorted(WRINKLED)
    years = min(max(years, ages[0]), ages[-1])
    low, high = max(age for age in ages if age <= years), min(age for age in ages if age >= years)
    return round(WRINKLED[low] + (WRINKLED[high] - WRINKLED[low]) * ((years - low) / (high - low) if high > low else 0), 2)


def summed(told_kinds, values, years=None, marks=None):
    """{slider: value} of all that was told, as far as the sliders go."""
    more = dict(values)
    for slider, value in aged(years).items():
        more[slider] = more.get(slider, 0.0) + value
    return {slider: round(value, 3) for slider, value in kinds.shape_of(told_kinds, more, marks).items() if abs(value) > 0.004}


def shape_of(line, years=None, marks=None):
    """{slider: value} of somebody told by a line in the words of FORMS and their years."""
    return summed(*form_of(line), years, marks)


# ---- reading

@dataclass
class Token:
    start: int
    end: int
    word: str = ""                # plain, without accents
    root: str = ""                # nothing: a mark, or an article
    stop: bool = False


def tokens_of(text):
    """The words of a text with their places in it, and its marks. "avó" and "avô" are told apart here, before the accent is gone."""
    out = []
    for found in re.finditer(r"\d+|[^\W\d_]+|[^\w\s]|\n", text):
        raw = found.group()
        if raw.isalnum():
            word = {"avô": "vovozinho", "vovô": "vovozinho", "avó": "vovozinha", "vovó": "vovozinha"}.get(raw.lower()) or plain(raw)
            word = SAME.get(word, word)
            out.append(Token(found.start(), found.end(), word, "" if word in ARTICLES else root(word)))
        elif raw not in "-'’´`\"“”":
            out.append(Token(found.start(), found.end(), stop=True))
    return out


class Reader:
    """One text on its way through the lists. `subjects` is what is being spoken of: parts of the face or the body (`SUBJECTS`), "hair", "skin", "beard", "moustache", "glasses", one of
    `WORN`, or a garment, that is a dict with what was said of it."""

    def __init__(self, text):
        self.text, self.tokens, self.told = text, tokens_of(text), Told()
        self.subjects, self.opened, self.said = [], 0, True
        self.hair, self.beard, self.glasses, self.worn, self.clothes = {}, None, None, {}, []
        self.part, self.hints, self.lost, self.supposed, self.metres = None, [], [], None, None

    # ---- looking up

    def ahead(self, at):
        """The places of the words that follow without a mark between them, at most six."""
        found = []
        for place in range(at, len(self.tokens)):
            if self.tokens[place].stop or len(found) == 6:
                break
            if self.tokens[place].root:
                found.append(place)
        return found

    def longest(self, at, table):
        """(how many words, the place after it, what it means) of the longest phrase of a table that begins here; (0, at, None) if none does."""
        places = self.ahead(at)
        roots = tuple(self.tokens[place].root for place in places)
        for count in range(len(places), 0, -1):
            if roots[:count] in table:
                return count, places[count - 1] + 1, table[roots[:count]] if isinstance(table, dict) else True
        return 0, at, None

    def coloured(self, at, table):
        """The same for a colour. "cor de", "de" and the like may stand before it, "claro" and "escuro" behind it."""
        before, start = 0, at
        while before < 3:
            count, end, colour = self.longest(start, table)
            if count:
                after = self.ahead(end)
                shade = self.tokens[after[0]].root if after else ""
                if shade in ("clar", "escur") and self.tokens[end - 1].root not in ("clar", "escur"):
                    colour = tuple(round(value + 0.45 * (255 - value) if shade == "clar" else 0.55 * value) for value in colour)
                    return before + count + 1, after[0] + 1, colour
                return before + count, end, colour
            places = self.ahead(start)
            if not places or self.tokens[places[0]].word not in ("de", "cor", "em", "tom"):
                break
            before, start = before + 1, places[0] + 1
        return 0, at, None

    # ---- the way through

    def run(self):
        at, much, comma, against, strange = 0, None, True, None, False
        while at < len(self.tokens):
            token = self.tokens[at]
            if token.stop:
                much, comma, against, strange, self.part = None, True, None, False, None
            if not token.root:
                at += 1
                continue
            if token.word in NOT:
                against = at if against is None else against
                at += 1
                continue
            if strange:
                # "bota preta": the colour of a thing nobody knows is not the colour of the person.
                end = max(self.longest(at, COLOUR_OF)[1], self.longest(at, PATTERN_OF)[1])
                if end > at:
                    self.lost.append((at, end))
                    at = end
                    continue
            before = copy.deepcopy(self.__dict__) if against is not None else None
            end = self.number(at) or self.phrase(at, much, comma)
            if end:
                if against is not None:
                    # "não muito alto": nobody said what they are, so nothing of it is done, and it is given back.
                    self.__dict__.update(before)
                    self.lose(against, end)
                at, much, comma, against, strange = end, None, False, None, False
            elif token.word == "demais" and self.told.form:
                self.told.form[-1] = (self.told.form[-1][0], VERY)
                at += 1
            elif token.word in MUCH:
                much, at = MUCH[token.word], at + 1
            elif token.word == "sem":
                at, comma = self.without(at), False
            elif token.word in GLUE or self.is_dressed(at):
                at += 1
            else:
                near = self.nearest(token.root)
                if near:
                    token.root = near
                else:
                    self.lose(at, at + 1)
                    at, much, strange = at + 1, None, True
        self.close()
        return self.finish()

    def is_dressed(self, at):
        """"vestido com", "vestido de terno": no garment, but how they are dressed."""
        places = self.ahead(at + 1)
        return self.tokens[at].word == "vestido" and len(places) > 1 and self.tokens[places[0]].word in ("com", "de") and self.longest(places[1], GARMENT_OF)[0] > 0

    def nearest(self, word):
        """The root this one is a diminutive of ("baixinha"), or was with a finger beside it, if there is one near enough: from five letters on."""
        if word in ROOTS:
            return None
        if word.endswith("inh"):
            stem = word[:-3].removesuffix("z")
            for whole in (stem, stem[:-2] + "c" if stem.endswith("qu") else stem, stem[:-1] if stem.endswith("gu") else stem):
                if whole in ROOTS:
                    return whole
        if word.replace("ss", "c") in ROOTS:
            return word.replace("ss", "c")
        found = difflib.get_close_matches(word, KNOWN, 1, 0.84) if len(word) > 4 else []
        return found[0] if found and found[0] != word else None

    def number(self, at):
        """Years, or how tall somebody is, if a number begins here: the place after it."""
        token, places = self.tokens[at], self.ahead(at)
        words = [self.tokens[place].word for place in places]
        height = re.match(r"1\s*(?:[.,]|m)\s*(\d{1,2})(?!\d)\s*(?:m(?:etros?)?\b)?(?:\s*de altura)?", self.text[token.start:])
        if height:
            self.metres = 1 + int(height.group(1).ljust(2, "0")) / 100
            stop = token.start + height.end()
            return next((place for place in range(at, len(self.tokens)) if self.tokens[place].start >= stop), len(self.tokens))
        value, used = int(token.word) if token.word.isdigit() else NUMBERS.get(token.word), 1
        if value is None:
            return None
        if len(words) > 2 and words[1] == "e" and words[2] in ONES and value % 10 == 0:
            value, used = value + ONES[words[2]], 3
        if len(words) > used and words[used] in ("anos", "ano", "aninhos"):
            used += 1
        elif not (at and (self.tokens[at - 1].word in ("uns", "umas", "de", "com") or token.word in NUMBERS)):
            return None
        if not 12 <= value <= 110:
            return None
        self.told.years = value
        return places[used - 1] + 1

    def phrase(self, at, much, comma):
        """What begins at this word, if anything does: the place after it. The longest goes before; of two as long, after a comma, what is said of a person, else what is said of the subject.
        A phrase that begins with a word like "muito" is longer than that word."""
        least = 1 if self.tokens[at].word in MUCH or self.tokens[at].word in GLUE else 0
        of_subject = [] if comma and self.disagrees(at) else [offer for subject in self.subjects for offer in self.said_of(subject, at, much)]
        offers = [(count, not comma, act) for count, act in of_subject] + [(count, comma, act) for count, act in self.said_of_a_person(at, much)]
        offers = [offer for offer in offers if offer[0] > least]
        if not offers:
            return None
        count, mine, _ = max(offers, key=lambda offer: offer[:2])
        # "nariz e boca pequenos": the same is said of both.
        acts = [act for how_long, whose, act in offers if (how_long, whose) == (count, mine)]
        ends = [act() for act in (acts if len(self.subjects) > 1 and mine != comma else acts[:1])]
        return ends[-1]

    def disagrees(self, at):
        """After a comma a word that goes with the person and not with the thing: "rosto redondo, magra"."""
        ends, noun = gender(self.tokens[at].word), self.tokens[self.opened].word
        of_noun = {"pele": "f", "mao": "f", "maos": "f"}.get(noun) or gender(noun)
        return bool(ends and of_noun and ends != of_noun and self.told.sex and ends == self.told.sex[0].replace("m", "m"))

    # ---- what is said of a subject: [(how many words, what to do)], and what is done gives the place after it

    def said_of(self, subject, at, much):
        if isinstance(subject, dict):
            return self.said_of_a_garment(subject, at)
        found = []

        def offer(entry, act):
            count, end, meaning = entry
            if count:
                found.append((count, lambda: act(meaning, end)))

        if subject in FORM_OF:
            offer(self.known_form(at, FORM_OF[subject]), lambda word, end: self.shapes(word, much, end))
            if subject == "corpo":
                offer(self.known_form(at, FORM_OF_PERSON), lambda word, end: self.shapes(word, much, end))
            if subject == "olhos":
                offer(self.longest(at, IRIS_OF), lambda iris, end: self.sets("eyes", iris, end))
            if subject == "sobrancelhas":
                offer(self.longest(at, BROWS), lambda says, end: self.sets("brows." + says[0], round(1 + (says[1] - 1) * (much or 1), 2) if says[0] != "slit" else True, end))
                offer(self.coloured(at, HAIR_COLOUR_OF), lambda colour, end: self.sets("brows.colour", shaded(colour), end))
        elif subject == "skin":
            offer(self.longest(at, SKIN_OF), lambda tone, end: self.sets("tone", tone, end))
        elif subject == "hair":
            offer(self.longest(at, STRAND_OF), self.names_strands)
            offer(self.longest(at, HAIR_SAYS), lambda says, end: self.adds(self.hair, says, end))
            offer(self.coloured(at, HAIR_COLOUR_OF), self.dyes)
        elif subject in ("beard", "moustache"):
            offer(self.longest(at, BEARD_SAYS if subject == "beard" else MOUSTACHE_SAYS), lambda says, end: self.adds(self.beard, says, end))
            offer(self.coloured(at, HAIR_COLOUR_OF), lambda colour, end: self.adds(self.beard, {"colour": colour}, end))
        elif subject == "glasses":
            offer(self.longest(at, GLASSES_SAY), lambda says, end: self.adds(self.glasses, says, end))
            offer(self.coloured(at, COLOUR_OF), lambda colour, end: self.adds(self.glasses, {"colour": colour}, end))
        else:
            offer(self.longest(at, WORN_OF[subject]), lambda says, end: self.adds(self.worn[subject], says, end))
            offer(self.coloured(at, COLOUR_OF), lambda colour, end: self.adds(self.worn[subject], {"band" if subject == "hat" else "colour": colour}, end))
        return found

    def said_of_a_garment(self, one, at):
        """A pattern, a part of it, a colour, what is printed on it."""
        about, found = GARMENTS[one["names"][0]], []
        words = re.match(r"(?:com\s+)?(?:a\s+frase|escrit[oa]s?|estampa\s+(?:de|do|da))\s+[\"“'‘]?([^\"”'’,;.]+)", self.text[self.tokens[at].start:], re.IGNORECASE)
        name = printed(words.group(1)) if words and "tee" in one["names"] else None
        if name:
            stop = self.tokens[at].start + words.end()
            end = next((place for place in range(at, len(self.tokens)) if self.tokens[place].start >= stop), len(self.tokens))
            found.append((7, lambda: self.adds(one, {"front": name}, end)))
        count, end_w, wash = self.longest(at, WASH_OF) if about.denim else (0, at, None)
        if count:
            found.append((count, lambda: self.adds(one, {"wash": wash}, end_w)))
        count, end_n, pattern = self.longest(at, PATTERN_OF)
        if count and (about.patterned or pattern == "plain"):
            found.append((count, lambda: self.adds(one, {"pattern": pattern}, end_n)))
        count, end_p, part = self.longest(at, PART_OF)
        if count and part in about.parts:
            found.append((count, lambda: self.names_a_part(part, end_p)))
        count, end_c, colour = self.coloured(at, COLOUR_OF)
        if count and not about.denim:
            found.append((count, lambda: self.colours(one, colour, end_c)))
        return found

    def known_form(self, at, table):
        """A phrase that says a form, if its sliders are there."""
        count, end, word = self.longest(at, table)
        return (count, end, word) if count and FORMS[word].does() else (0, at, None)

    # ---- what is said of a person, and what opens a subject

    def said_of_a_person(self, at, much):
        found = []

        def offer(entry, act):
            count, end, meaning = entry
            if count:
                found.append((count, lambda: act(meaning, end)))

        # "cara" is a face where something follows that is said of one, else somebody.
        after = self.ahead(at + 1)
        if self.tokens[at].word == "cara" and after and self.longest(after[0], FORM_OF["rosto"])[0]:
            return [(1, lambda: self.opens("rosto", at, at + 1))]
        if not self.is_dressed(at):
            offer(self.longest(at, GARMENT_OF), lambda names, end: self.puts_on(names, at, end))
        offer(self.known_form(at, FORM_OF_PERSON), lambda word, end: self.is_so(word, much, at, end))
        offer(self.longest(at, PERSON_OF), lambda who, end: self.is_somebody(who, end))
        offer(self.longest(at, SINGLE), lambda what, end: self.has(what, much, at, end))
        offer(self.longest(at, BEARD_NAMES), lambda says, end: self.has_a_beard(says, at, end))
        offer(self.longest(at, WORN_NAMES), lambda name, end: self.wears(name, at, end))
        offer(self.longest(at, SKINNED), lambda tone, end: self.is_coloured(tone, at, end))
        offer(self.longest(at, DYED), lambda name, end: self.hint(at) or self.opens("hair", at, end) and self.adds(self.hair, {"colour": HAIRS[name]}, end))
        offer(self.longest(at, NAMED), lambda _, end: self.hint(at) or self.opens("hair", at, end) and self.adds(self.hair, self.longest(at, HAIR_SAYS)[2], end))
        offer(self.longest(at, SUBJECT_OF), lambda subject, end: self.opens(subject, at, end))
        return found

    def hint(self, at):
        """A word for a person says by its ending what they are, if nothing else does."""
        if gender(self.tokens[at].word) and len(self.told.form) + len(self.hints) < 50:
            self.hints.append(gender(self.tokens[at].word))

    def is_so(self, word, much, at, end):
        """A form that is said of the person: "gorda". What was open is closed by it, but a noun in the phrase opens itself: "nariz largo e curto"."""
        subject = next((SUBJECT_OF[whole] for whole in (tuple(self.tokens[place].root for place in self.ahead(at)[:count]) for count in (3, 2, 1)) if whole in SUBJECT_OF), None)
        if subject:
            self.opens(subject, at, end)
            # "nariz e boca pequenos": what is said of the last is said of those before it.
            roots = tuple(self.tokens[place].root for place in self.ahead(at) if place < end)
            says = next((says for says, name in FORM_OF[subject].items() if name == word and says == roots[-len(says):]), None)
            for other in self.subjects[:-1]:
                if says in FORM_OF[other] and FORMS[FORM_OF[other][says]].does():
                    self.shapes(FORM_OF[other][says], much, end)
                else:
                    self.lost.append((self.opened, self.opened + 1))
        else:
            self.hint(at)
            self.close()
        return self.shapes(word, much, end)

    def is_somebody(self, who, end):
        sex, years = who
        if sex == "ending":
            sex = {"f": "female", "m": "male"}.get(gender(self.tokens[end - 1].word))
        self.told.sex, self.supposed = self.told.sex or sex, self.supposed or years
        self.close()
        return end

    def is_coloured(self, tone, at, end):
        self.hint(at)
        self.opens("skin", at, end)
        return self.sets("tone", tone, end)

    def has(self, what, much, at, end):
        if what in ("hair", "skin"):
            return self.opens(what, at, end)
        if what == "long hair":
            self.hint(at)
            self.opens("hair", at, end)
            return self.adds(self.hair, {"length": "long"}, end)
        if what in ("glasses", "sunglasses"):
            self.opens("glasses", at, end)
            self.glasses = {**(self.glasses or {}), **(dict(lens=(26, 22, 24)) if what == "sunglasses" else {})}
            return self.done(end)
        self.close()
        if self.tokens[at].root in ("sardent", "enrugad", "corad", "descalc"):
            self.hint(at)
        many = {VERY: 2.0, LITTLE: 0.4}.get(much, 1.0)
        return self.sets(*{"freckles": ("freckles", round(FRECKLES * many)), "wrinkles": ("wrinkles", min(0.6 * many, 1.0)), "blush": ("blush", 0.85), "barefoot": ("outfit.shoes", None)}[what], end)

    def has_a_beard(self, says, at, end):
        subject, kind = says
        # "barba e bigode" are one beard.
        self.beard = {**kind, **(self.beard or {})} if self.beard else dict(kind)
        self.hints += ["m"] * 9
        self.opens(subject, at, end)
        return self.done(end)

    def wears(self, name, at, end):
        self.worn.setdefault(name, {})
        self.opens(name, at, end)
        return self.done(end)

    def puts_on(self, names, at, end):
        self.close()
        self.clothes.append({"names": names, "at": (at, end)})
        self.subjects, self.opened = [self.clothes[-1]], at
        return end

    def opens(self, subject, at, end):
        """A noun: what follows is said of it. Of two with nothing between them that is said of the first, what follows is said of both: "nariz e boca pequenos"."""
        together = bool(self.subjects) and not self.said and subject in FORM_OF
        if not together:
            self.close()
            self.opened = at
        self.subjects, self.said, self.part = [*self.subjects, subject] if together else [subject], False, None
        return end

    def close(self):
        """A noun of which nothing was said was not understood."""
        if self.subjects == ["barriga"] and not self.said:
            # Everybody has one: whoever says so of somebody means a round one.
            self.shapes("round belly", None, 0)
        elif self.subjects and not self.said:
            self.lost.append((self.opened, self.opened + 1))
        self.subjects, self.said, self.part = [], True, None

    # ---- what is done with it

    def done(self, end):
        self.said = True
        return end

    def shapes(self, word, much, end):
        # Said twice it is not twice as much: the last word counts.
        self.told.form = [*(one for one in self.told.form if one[0] != word), (word, much or 1.0)]
        return self.done(end)

    def sets(self, path, value, end):
        self.told.words[path] = value
        return self.done(end)

    def adds(self, place, says, end):
        place.update(says)
        return self.done(end)

    def names_strands(self, part, end):
        self.part = part
        self.hair.setdefault(part, HAIRS["loiro"])
        return self.done(end)

    def dyes(self, colour, end):
        self.hair[self.part or "colour"] = colour
        self.part = None
        return self.done(end)

    def names_a_part(self, part, end):
        self.part = part
        return self.done(end)

    def colours(self, one, colour, end):
        if self.part:
            one.setdefault("parts", {})[self.part] = colour
            self.part = None
        else:
            one.setdefault("colours", []).append(colour)
        return self.done(end)

    def without(self, at):
        """"sem": what is not there, or not any more."""
        count, end, _ = max((self.longest(at, table) for table in (FORM_OF_PERSON, HAIR_SAYS)), key=lambda entry: entry[0])
        if count > 1:
            if self.longest(at, HAIR_SAYS)[0]:
                self.opens("hair", at, end)
                return self.adds(self.hair, self.longest(at, HAIR_SAYS)[2], end)
            return self.shapes(self.longest(at, FORM_OF_PERSON)[2], None, end)
        places = self.ahead(at + 1)
        end = places[0] + 1 if places else at + 1
        self.close()
        count, after, says = self.longest(at + 1, NOTHING)
        if count:
            self.told.words.update(says)
            return after
        if places and self.tokens[places[0]].root == root("barriga"):
            return self.shapes("flat belly", None, end)
        self.lost.append((at, end))
        return end

    def lose(self, start, end):
        """Remembers what was not understood, with the noun it was said of if nothing else was."""
        if self.subjects and not self.said and self.opened < start:
            start, self.said = self.opened, True
        self.lost.append((start, end))

    # ---- the end

    def finish(self):
        told = self.told
        if told.sex is None:
            # What only one of the two can wear here, then the endings.
            only = [GARMENTS[name] for one in self.clothes for name in one["names"][:1] if len(one["names"]) == 1]
            for women, men in ((sum(not one.male for one in only), sum(not one.female for one in only)), (self.hints.count("f"), self.hints.count("m"))):
                if women != men and told.sex is None:
                    told.sex = "female" if women > men else "male"
        told.years = told.years or self.supposed
        for word, much in told.form:
            add(FORMS[word], much, told.kinds, told.values)
        if self.metres:
            told.values["tall"] = round(as_tall(self.metres, told.sex) + told.values.get("tall", 0.0), 3)
        if told.years and told.years > GROWN:
            told.words.setdefault("wrinkles", wrinkled(told.years))
        self.finish_hair()
        self.finish_worn()
        self.finish_clothes()
        told.missed = self.pieces()
        return told

    def finish_hair(self):
        words, hair, woman, years = self.told.words, dict(self.hair), self.told.sex != "male", self.told.years or 0
        colour, streaks, tip, fade, line, full, long = (hair.pop(word, None) for word in ("colour", "streaks", "tip", "fade", "line", "full", "length"))
        much, style = hair.pop("much", 1.0), hair.pop("style", None)
        grey = HAIRS["grisalho" if years < WHITE_FROM else "branco"] if years >= GREY_FROM else None
        if style not in ("bald", "turban"):
            colour = colour or grey
        if style == "tight":
            style = "afro" if long in ("middle", "long", "chin") or full or woman and long is None else "coils"
        if style is None and (long or full or hair):
            style = "waves" if woman or long in ("middle", "long", "chin") else "short"
        below = grey if style == "turban" else colour or grey
        # Who dyes their hair purple has the brows they were born with.
        dark = shaded(below) if below and below not in DYES.values() else None
        light = {"streaks": 0.35, "streak_colours": ((colour or HAIRS["castanho"], streaks),)} if streaks else {}
        if style == "bald":
            words.update({"hair": {"style": "bald"}, "scalp": dict(line="receding", strength=0.5, colour=dark or INK) if line else None})
        elif style:
            made = {"style": style, **hair, **light, **({"tip": tip} if tip else {}), **({"colour": colour} if colour else {})}
            if style in LONG:
                word, usual, sizes = LONG[style]
                made[word] = round(sizes[long or usual] * much * ((full or 1.0) if style in ("afro", "coils", "top") else 1.0), 2)
            if full and style in ("curls", "waves"):
                made["lift"] = round((1.0 if style == "curls" else 0.6) * full, 2)
            if style == "puffs":
                made.update(at=TWO_PUFFS, tie=COLOURS["laranja"])
            if style == "turban":
                made.update(colour=colour or COLOURS["vermelho"], flowers=())
            words["hair"] = made
            words["scalp"] = {"line": line or ("soft" if woman else "straight"), **({"fade": fade} if fade else {}), "colour": dark or INK}
        else:
            words.update({"hair." + word: value for word, value in light.items()})
            words.update({path: value for path, value in {"hair.colour": colour, "hair.tip": tip, "scalp.colour": dark, "scalp.fade": fade, "scalp.line": line}.items() if value})
        if dark:
            words.setdefault("brows.colour", dark)
        if self.beard:
            words["beard"] = {**self.beard, "colour": shaded(self.beard["colour"]) if "colour" in self.beard else dark or INK}

    def finish_worn(self):
        words = self.told.words
        if self.glasses is not None:
            words["worn.glasses"] = {"shape": "round", **({} if "lens" in self.glasses else {"colour": FRAME}), **self.glasses}
        for name, says in self.worn.items():
            words["worn." + name] = {**WORN[name][1], **says}
        for one, other in (("worn.hat", "worn.cap"), ("worn.cap", "worn.hat")):
            if words.get(one) and not words.get(other):
                words[other] = None

    def finish_clothes(self):
        words, sex = self.told.words, self.told.sex or "female"
        fits = lambda name: GARMENTS[name].female if sex == "female" else GARMENTS[name].male
        for one in self.clothes:
            names = [name for name in one["names"] if fits(name)]
            # What a woman calls "camisa" is a tee here: there is no shirt for her yet, and people say it of both.
            if not names and one["names"] == ("shirt",) and sum(bool(token.root) for token in self.tokens[slice(*one["at"])]) == 1:
                names = ["tee"]
            if not names:
                self.lost.append(one["at"])
                continue
            about, name = GARMENTS[names[0]], names[0]
            made = words["outfit." + about.slot] = sewn(about, fits(name), one)
            if name == "dress":
                words["outfit.bottom"] = None
            if name == "swim":
                words["outfit.bottom"] = {**made, "colours": dict(made["colours"])}
            if name == "suit":
                made["under"] = sewn(GARMENTS["shirt"], "shirt", {})
                words["outfit.bottom"] = dict(kind="suit_trousers", pattern="plain", colours=dict(cloth=made["colours"]["cloth"]))
            if name == "blazer":
                made["under"] = dict(kind="blouse", pattern="plain", colours=dict(cloth=COLOURS["creme"]))
                words.setdefault("outfit.bottom", sewn(GARMENTS["suit trousers"], "suit_trousers", {}))

    def pieces(self):
        """What was not understood, as it was typed; what stands side by side is one piece."""
        spans = []
        for start, end in sorted(self.lost):
            while start and not self.tokens[start - 1].stop and self.tokens[start - 1].word in MUCH:
                start -= 1
            if spans and all(not token.stop and (not token.root or token.word in GLUE) for token in self.tokens[spans[-1][1]:start]):
                spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
            else:
                spans.append((start, end))
        return [self.text[self.tokens[start].start:self.tokens[end - 1].end] for start, end in spans]


def shaded(colour):
    """The colour of brows, beard and scalp under hair of that colour: darker, but light hair keeps something of its light."""
    return tuple(round((0.58 if sum(colour) < 420 else 0.74) * value) for value in colour)


# By how much of their size the whole slider `tall` makes somebody taller (`shape.tall`).
TALLER = 0.075


def as_tall(metres, sex):
    """The slider for somebody of so many metres; 0 is a middling woman or man."""
    return max(min((metres / (1.77 if sex == "male" else 1.64) - 1) / TALLER, 1.0), -1.0)


def printed(words):
    """The print of ours that says these words, or is called so; None if there is none."""
    try:
        from core.toon import places
        places.tools()
        import toon_people
    except ImportError:
        return None
    small, found = {"de", "e", "em"}, None
    wanted = set(key(words)) - small
    for name, one in toon_people.PRINTS.items():
        written = set(word for line in one["lines"] for word in key(line[0])) - small
        if wanted and wanted in (written, set(key(name.replace("-", " "))) - small):
            return name
        found = found or (name if wanted and wanted <= written else None)
    return found


def other_than(colour):
    """What goes with a cloth as its second colour if nobody names one: white on whatever is dark or bright, navy on what is nearly white."""
    return COLOURS["azul marinho"] if min(colour) > 185 else COLOURS["branco"]


def sewn(about, kind, one):
    """A garment in the words of `toon_people`: `one` has the colours that were said, one after the other, a pattern, a print, the colours of parts."""
    said, parts = one.get("colours", []), {name: colour for name, colour in one.get("parts", {}).items() if name in about.parts}
    if about.denim:
        return dict(kind=kind, pattern="denim", colours=dict(DENIM[one.get("wash", about.denim)]))
    pattern = one.get("pattern", "plain")
    first = said[0] if said else GROUND.get(pattern, about.cloth)
    colours, more = {about.cut: first, **about.more}, {}
    if about.slot == "shoes":
        if kind == "flipflops":
            colours.update(shoe=first, insole=COLOURS["branco"])
        if about.second:
            colours.update({about.second: said[1]} if len(said) > 1 else {} if kind == "flipflops" else {about.second: first})
        return dict(kind=kind, colours={**colours, **parts})
    if pattern in COLOURED:
        repeat, besides = COLOURED[pattern]
        rest = list(said[1:]) if pattern != "leopard" else []
        colours.update({name: rest.pop(0) if rest else usual or other_than(first) for name, usual in besides.items()})
        more["cut"] = {"repeat": repeat, **(dict(order=(("cloth", 1.4), ("stripe", 1.0)), level=True) if pattern == "stripes" else {})}
    elif len(said) > 1 and about.second:
        colours[about.second] = said[1]
    if one.get("front"):
        more["front"] = one["front"]
    return dict(kind=kind, pattern=pattern, colours={**colours, **parts}, **more)


def read(text):
    """What a text in Portuguese says of somebody: `Told`."""
    return Reader(text).run()


# ---- saying

def called(colour, names):
    """The name of the colour that is nearest: by hue as a place on a circle, how much of it there is, and lightness."""
    def place(one):
        hue, light, _ = colorsys.rgb_to_hls(*(value / 255 for value in one))
        strong = (max(one) - min(one)) / 255
        return strong * math.cos(2 * math.pi * hue), strong * math.sin(2 * math.pi * hue), 1.1 * light
    here = place(colour)
    return min(names, key=lambda name: sum((a - b) ** 2 for a, b in zip(place(names[name]), here)))


def ending(phrase, woman):
    """What the lists have in the masculine, for a woman or a man, or for the noun it is said of. What is named after a thing ("vinho") stays as it is."""
    first, *rest = phrase.split(" ")
    if woman and len(first) > 2 and first not in ("vinho", "musgo", "ouro", "caramelo"):
        first = re.sub("o$", "a", re.sub("ão$", "ona", first))
    return " ".join([first, *rest])


def of_a_thing(noun, *words):
    """A noun and what is said of it: "camiseta", "amarelo" -> "camiseta amarela"."""
    return " ".join([noun, *(ending(word, gender(noun.split(" ")[0]) == "f") for word in words if word)])


def in_plural(phrase):
    """What the lists have in the masculine, for "mechas" and "sobrancelhas": "loiro" -> "loiras", "azul" -> "azuis"."""
    return " ".join(re.sub("ls$", "is", re.sub("ms$", "ns", ending(word, True) + "s")) for word in phrase.split(" "))


def forms_of(values, most=9):
    """The words of FORMS that say a shape best, [(word, how much)] in the order of the list: the one that explains the most of it, then the one that explains the most of what is left."""
    left, said = {name: value for name, value in values.items() if abs(value) > 0.03}, {}
    whole, taken = sum(value * value for value in left.values()), set()
    options = [(word, form.kind[:1], form.does()) for word, form in FORMS.items()]
    while len(said) < most:
        best = (max(0.03, 0.02 * whole), None, None, None, None)
        for word, family, does in options:
            size = sum(value * value for value in does.values())
            if not size or word in said or family and family[0] in taken:
                continue
            fits = sum(left.get(name, 0.0) * value for name, value in does.items()) / size
            much = VERY if fits > 1.16 else 1.0 if fits > 0.72 else LITTLE if fits > 0.32 else 0.0
            gain = sum(left.get(name, 0.0) ** 2 - (left.get(name, 0.0) - much * value) ** 2 for name, value in does.items())
            if much and gain > best[0]:
                best = (gain, word, much, does, family)
        _, word, much, does, family = best
        if word is None:
            break
        said[word] = much
        taken.update(family)
        left = {name: left.get(name, 0.0) - much * does.get(name, 0.0) for name in {**left, **does}}
    return [(word, said[word]) for word in FORMS if word in said]


def say(person, marks=None):
    """A person in one line of Portuguese, from the words of a document (or a `Person`); with the `marks` of a figure also what they have of their own already."""
    words = getattr(person, "words", person)
    woman, years, values, line = words.get("sex") != "male", words.get("years"), dict(words.get("shape") or {}), words.get("form")
    if line and (not values or values == shape_of(line, years, marks)):
        # Nobody has moved a slider since: they are what they were told to be.
        forms = phrases_of(line)
    else:
        for more, sign in ((kinds.of_their_own(marks) if marks is not None else {}, 1), (aged(years), -1)):
            for name, value in more.items():
                values[name] = values.get(name, 0.0) + sign * value
        forms = forms_of(values)
    out = [("mulher" if woman else "homem") + (f" de {years} anos" if years else "")]
    for word, much in forms:
        way, degree = FORMS[word].ways[0], {VERY: "muito ", LITTLE: "um pouco "}.get(much, "")
        if degree and " de " in way:
            # Nobody has "nariz um pouco de batata".
            way = next((other for other in FORMS[word].ways if " de " not in other), way)
        noun, _, rest = way.partition(" ")
        if key(way)[:1] in SUBJECT_OF:
            out.append(f"{noun} {degree}{rest}")
        else:
            out.append(degree + (ending(way, woman) if not rest else way))
    out += ["pele " + split(SKINS[words["tone"]])[0]] if words.get("tone") in SKINS else []
    out += ["olhos " + split(IRISES[words["eyes"]])[0]] if words.get("eyes") in IRISES else []
    thick = (words.get("brows") or {}).get("thick", 1.0)
    out += ["sobrancelhas " + ("grossas" if thick > 1 else "finas")] if abs(thick - 1) > 0.2 else []
    out += said_hair(words)
    if words.get("freckles"):
        out.append(("muitas " if words["freckles"] > 60 else "algumas " if words["freckles"] < 24 else "") + "sardas")
    if words.get("wrinkles") and not years:
        out.append(("muitas " if words["wrinkles"] > 0.85 else "algumas " if words["wrinkles"] < 0.45 else "") + "rugas")
    return ", ".join([*out, *said_worn(words.get("worn") or {}), *said_clothes(words.get("outfit") or {})])


# How a style is said between "cabelo" and how long it is.
STYLED = {"curls": "cacheado", "afro": "black power", "coils": "crespo", "top": "arrepiado", "short": "", "box_braids": "de tranças", "cornrows": "de trança nagô", "dreads": "de dreads", "bun": "preso em coque",
          "puffs": "de chiquinhas", "ponytail": "com rabo de cavalo"}
BEARDED = {"full": "barba", "stubble": "barba por fazer", "goatee": "cavanhaque", "moustache": "bigode", "thin moustache": "bigode fino", "chin tuft": "barbicha"}


def said_hair(words):
    hair, beard = words.get("hair") or {}, words.get("beard")
    style, colour, names, out = hair.get("style"), hair.get("colour"), {**DYES, **HAIRS}, []
    if style in ("bald", "turban"):
        out.append("careca" if style == "bald" else of_a_thing("turbante", called(colour, COLOURS)))
    elif style or colour:
        how = STYLED.get(style, "liso" if hair.get("wave") == 0 else "ondulado") if style else ""
        long, way = "", "com topete" if hair.get("quiff") else {"back": "penteado para trás", "side": "de lado"}.get(hair.get("way"), "") if style == "short" else ""
        if style in LONG and hair.get(LONG[style][0]):
            word, usual, sizes = LONG[style]
            usual = "long" if style == "afro" else usual
            near = min(sizes, key=lambda name: abs(sizes[name] - hair[word]))
            if near != usual and not (near == "chin" and usual == "middle"):
                long = {"close": "bem curto", "short": "curto", "chin": "até o queixo", "middle": "médio", "long": "comprido"}[near]
        light = hair.get("streak_colours")
        out.append(" ".join(filter(None, ("cabelo", how, long, way, called(colour, names) if colour else "", "com mechas " + in_plural(called(light[0][1], names)) if light else ""))))
    return [*out, *([BEARDED[beard["kind"]]] if beard and beard.get("kind") in BEARDED else [])]


def said_worn(worn):
    out, glasses, hat = [], worn.get("glasses"), worn.get("hat")
    if glasses and glasses.get("lens"):
        out.append("óculos escuros" + (" na cabeça" if glasses.get("up") else ""))
    elif glasses:
        out.append(f"óculos {'quadrados' if glasses.get('shape') == 'square' else 'redondos'}" + (f" de cor {called(glasses['colour'], COLOURS)}" if glasses.get("colour") and tuple(glasses["colour"]) != FRAME else ""))
    out += [of_a_thing("boné", called(worn["cap"]["colour"], COLOURS))] if worn.get("cap") else []
    out += ["chapéu " + ("de sambista" if hat.get("shape") == "boater" else "de palha")] if hat else []
    return [*out, *(["argolas"] if worn.get("hoops") else []), *(["brincos"] if worn.get("studs") else [])]


def said_clothes(outfit):
    out = []
    for slot in ("top", "bottom", "shoes"):
        one = outfit.get(slot) or {}
        denim = one.get("pattern") == "denim"
        about = next((about for about in GARMENTS.values() if about.slot == slot and one.get("kind") in (about.female, about.male) and bool(about.denim) == denim), None)
        whole = {"suit": "suit_trousers", "swim": "swim"}.get((outfit.get("top") or {}).get("kind"))
        if not about or not one.get("kind") or slot == "bottom" and one["kind"] == whole:
            continue
        if denim:
            wash = min(DENIM, key=lambda name: sum(abs(a - b) for a, b in zip(DENIM[name]["cloth"], one["colours"]["cloth"])))
            out.append(f"{about.ways[0]} {split(WASHES[wash])[0]}")
            continue
        pattern = one.get("pattern", "plain")
        cloth = one["colours"].get(about.cut) or one["colours"].get("cloth") or about.cloth
        out.append(of_a_thing(about.ways[0], split(PATTERNS[pattern])[0] if pattern in PATTERNS and pattern != "plain" else "", "" if pattern == "leopard" else called(cloth, COLOURS)))
    return out
