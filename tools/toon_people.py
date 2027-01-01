"""
    License information: data/licenses/makehuman_license.txt

    The new people of Rio: data only, one entry a person: who each of the forty-three is, and what they wear at work, at home and on the beach. The cast of
    before is told by lists in every step (`OUTFITS`, `STYLE_OF`, `STYLES`, `SHAPES`...), which works while a person has one look; these have three each and
    differ in all that a step can change, so all that is said about one of them stands here, in one place, and a step asks `scene.who` before its own list.

    `rio-<name>-<look>` is a person in one look (`rio-ana-casa`), the looks are `trabalho` (work), `casa` (home) and `praia` (beach). `person("rio-ana-casa")`
    is the entry with that look laid over it. Lengths are in metres and colours are red, green and blue, 0..255, if nothing else is said.

      name, job   as they are written on a sheet
      code        what the owner's pictures of them are called
      sex, old    "female" or "male"; old is who has grandchildren
      build       a word for the body: slim, average, athletic, full, heavy, old, or own for who is like nobody else; the measures are not here
      base        the character of the old cast whose MakeHuman file it is made from: for the face, the body is made whole and shaped afterwards
      tone        of the skin, a word of `TONES`, and eyes, of `EYES`
      brows       `thick` and `arch` (1 is the middle), `colour`; `slit` is a line shaved through the outer third
      beard       `kind` full, stubble, goatee (round the mouth), moustache, thin moustache or chin tuft; `strength` how dark, 0..1; `size`, and `wide`, how much farther aside a moustache ends (negative: less far); `colour`
      scalp       the hair that is painted on the skin under the locks: `line` in front straight, soft (a woman's) or receding; `fade` shaved sides, none at
                  the first height and in full at the second; `strength`; `razor_line` a line shaved on one side; `colour`
      wrinkles    0..1, freckles how many, blush 0..1 (0.5 if it is not told)
      hair        `style` and its options, below
      worn        `glasses`: shape round or square, `colour`, and pushed up into the hair with dark `lens` for who has them `up`; `hat`: shape boater or straw,
                  `colour`, `band`; `cap`: `colour`, `button`; `hoops`: `size` in cm, and `studs`: `colour`
      looks       for each look its `outfit`, and `hair` and `worn` where they are not those of every day (all of it: nothing is added to the other)

    Hair. The numbers are those of the hair the owner drew, in centimetres, on a head of 23 cm from chin to crown with its middle at (0.14, 4.0, 157.0), facing
    -y, and the hair line at 163.0 (a soft one at 163.4, a receding one at 165.2): heights and places go to another head by that. A `fade` counts from 153.3 at
    the sides and from 149.8 at the nape. All styles have `colour`, and most a `tip` the locks turn to from `tip_from` of their length on; `streaks` is the
    share of locks in `streak_colours`, each with the colour at the root and at the tip.

      top         short sides, twisted tufts on top: `tall`, `clump` (how thick a tuft is), `cut` (the height above which they grow), `fringe`
      coils       close coils all over: `tall`, `clump`, `cut`
      afro        round and full: `tall`, `clump`, `grid`
      curls       ringlets: `long`, `lift` (off the head), `locks` (how many), `apart`, `turn` (how wide a ringlet is), `pitch` (between turns), `thick`,
                  `points` a turn, `way` they fall (middle, back, side, front), `parting`, `crown`; `under` cuts them at a height, for a hat
      waves       long and wavy: `long`, `lift`, `parting`
      dreads      `long`
      cornrows    plaits along the head: `locks`, `ends` (how far they hang), `beads` at the ends, or a `bun` of them
      box_braids  thin plaits from everywhere: `long`, `thick`, `locks`, `apart`, `way`, and `under`, `rise` under a cap
      puffs       two balls tied up: `at`, `size`, `clump`, `tie`; `lines` combed to them, how deep, `line_depth`, and `groove`
      ponytail    `long`, `tie`, `groove`, `lines` combed into it and how deep, `line_depth`
      short       combed: `way`, `lift`, `quiff`
      turban      a cloth with `flowers` on it
      bald        none

    Garments, in the words of `toon_outfits` (`kind`, `pattern`, `colours`, `cut`); a print is named here and told in `PRINTS`:

      tee            `trim` neck band and ends of the sleeves, `sleeves` of another colour; `bands` round it, (from, to, cloth) in shares of its height from the
                     hem up; `front` a print with its middle at 0.60 of that height, `back` one at 0.66; `longer` lets the hem down, over a belly;
                     `cuff` how deep the ends of the sleeves are
      shirt          open at the neck, sleeves turned up below the elbow: `collar`, `placket`, `cuffs`, `bands`; `pocket` a print on the breast, `back`;
                     `longer` as on a tee, less than nothing where the hem goes up
      suit           a jacket with two buttons over a shirt, `under`; `pocket` a badge; `button`, `tie` with a `tie_stripe`, `square` the silk in the breast pocket. blazer: the same for a woman, over a blouse with a small V;
                     `hem_at` where it ends, in shares of the body's height: the owner's end at other heights from one to the next, and a coat is longer; or
                     `under_hips`, how far under the joints of the hips, in the same shares
      suit_trousers  what goes with them
      dress          tied at the neck, gathered at the waist, to the middle of the thigh
      swim           plain and sporty: a top and short shorts, `edge` of another colour
      shorts         to above the knee: `side` a stripe down the leg, `waistband`, `hem`, `cord`
      denim_shorts, jeans   of one of the `WASHES`; the jeans end over the ankle, turned up
      trousers       `side`; `bands` round the leg, in metres from the floor
      slides         one broad crossed strap; sandals the same for a woman. flipflops: `strap`, the side of the sole in its colour, `insole`
      sneakers       `shoe`, `sole`, `detail`: the tongue on a woman's, the laces on a man's
      heels, dress_shoes
    (What people wear beside these three looks, for a party, in the rain or in bed, is made by `toon_wardrobe` out of who they are, with kinds of its own.)

    Patterns: plain; foliage and slivers (`leaf`, `other`, `third`), chintz (`flower`, `other`, `third`, with leaves), promenade (the waves of the pavement of
    Copacabana: `wave`), tiedye, stripes, checks (`stripe`, and a `line` in the middle of the ground), dots, leopard. `cut` has what they are drawn by: `repeat`
    how wide a tile is, `seed`, `order` of the stripes and how broad each is against the others, `level` for stripes that lie, `scale` of the flowers.
"""

WHITE, CREAM, SAND, BROWN, BLACK, GREY = (244, 242, 236), (238, 226, 200), (206, 184, 150), (112, 76, 52), (32, 32, 36), (98, 100, 106)
YELLOW, ORANGE, CORAL, RED, WINE, PINK, LILAC = (250, 196, 40), (244, 124, 36), (240, 96, 84), (206, 38, 48), (120, 28, 48), (240, 110, 150), (180, 150, 214)
GREEN, PINE, LIME, TEAL, SKY, BLUE, NAVY = (24, 134, 80), (16, 104, 84), (200, 240, 60), (30, 160, 160), (120, 190, 230), (28, 84, 180), (28, 40, 78)
PAVEMENT, GOLD = (24, 24, 28), (236, 184, 72)
# The buttons of a suit, a blazer and a coat for which nobody asks others: dark horn.
HORN = (66, 50, 44)
# Black hair: of the locks, and of what is painted on the skin.
JET, INK = (57, 39, 32), (34, 24, 20)

# From dark to light: what the map of the skin gets. In the light of a picture it comes out about two steps darker.
TONES = {
    "deep": (134, 86, 62), "deep-warm": (143, 92, 65), "dark": (152, 100, 74), "dark-brown": (172, 117, 87), "brown": (186, 129, 96),
    "golden-brown": (198, 141, 103), "light-brown": (208, 153, 118), "tanned": (223, 168, 131), "olive": (228, 175, 141), "fair": (232, 181, 148),
    "fair-rosy": (236, 187, 157),
}

# The iris, round the pupil and at its edge.
EYES = {
    "dark": ((92, 52, 28), (40, 20, 12)), "brown": ((132, 76, 38), (62, 32, 17)), "light-brown": ((168, 102, 50), (88, 46, 24)),
    "honey": ((196, 132, 62), (112, 64, 28)), "green": ((150, 142, 78), (70, 78, 46)), "blue": ((112, 156, 192), (46, 78, 112)), "grey": ((150, 160, 166), (78, 88, 98)),
}

# Denim: the cloth, where it is worn, and the thread.
WASHES = {
    "blue": dict(cloth=(64, 98, 146), worn=(122, 150, 184), thread=(190, 156, 108)),
    "dark": dict(cloth=(44, 62, 98), worn=(84, 104, 140), thread=(168, 136, 96)),
    "light": dict(cloth=(120, 158, 196), worn=(172, 198, 220), thread=(206, 176, 130)),
    "black": dict(cloth=(52, 54, 60), worn=(88, 90, 98), thread=(108, 106, 104)),
    "white": dict(cloth=(232, 230, 222), worn=(244, 243, 238), thread=(206, 202, 190)),
    "sand": dict(cloth=(200, 186, 160), worn=(222, 212, 192), thread=(176, 158, 128)),
}


# ---- cloths

def pattern(name, colours, **cut): return dict(pattern=name, colours=colours, cut=cut)
def foliage(cloth, leaf, other, third, **cut): return pattern("foliage", dict(cloth=cloth, leaf=leaf, other=other, third=third), **cut)
def slivers(cloth, leaf, other, third, **cut): return pattern("slivers", dict(cloth=cloth, leaf=leaf, other=other, third=third), **cut)
def tiedye(cloth, leaf, other, third, **cut): return pattern("tiedye", dict(cloth=cloth, leaf=leaf, other=other, third=third), **cut)
def promenade(cloth=PAVEMENT, wave=WHITE, **cut): return pattern("promenade", dict(cloth=cloth, wave=wave), **cut)
def checks(cloth, stripe, line, **cut): return pattern("checks", dict(cloth=cloth, stripe=stripe, line=line), **cut)
def dots(cloth, dot, **cut): return pattern("dots", dict(cloth=cloth, dot=dot), **cut)
def confetti(cloth, dot, fleck, **cut): return pattern("confetti", dict(cloth=cloth, dot=dot, fleck=fleck), **cut)
def leopard(**cut): return pattern("leopard", dict(cloth=(222, 170, 104), spot=(58, 38, 28), heart=(186, 122, 66)), **cut)


def chintz(cloth, flower, other, third, **cut):
    return pattern("chintz", dict(cloth=cloth, flower=flower, other=other, third=third, leaf=(24, 122, 70), middle=(250, 206, 60)), **cut)


def stripes(*rows, **cut):
    """`rows` are (colour, how broad), in their order; the first is the cloth."""
    names = dict(zip(dict.fromkeys(colour for colour, _ in rows), ("cloth", "stripe", "other")))
    cut.setdefault("repeat", 0.05)
    return pattern("stripes", {name: colour for colour, name in names.items()}, order=tuple((names[colour], broad) for colour, broad in rows), **cut)


def made(kind, cloth, colours, cut=None, **more):
    """A garment: its cloth is a colour or one of the patterns above; colours and words that are None are not told."""
    about = cloth if isinstance(cloth, dict) else dict(pattern="plain", colours=dict(cloth=cloth), cut={})
    garment = dict(kind=kind, pattern=about["pattern"], colours={**about["colours"], **{name: colour for name, colour in colours.items() if colour}})
    return {**garment, **{word: value for word, value in dict(cut={**about["cut"], **(cut or {})}, **more).items() if value}}


# ---- garments

def tee(cloth, trim=None, sleeves=None, bands=None, front=None, back=None, **cut):
    return made("tee", cloth, dict(trim=trim, sleeves=sleeves), cut, bands=bands, front=front, back=back)


def shirt(cloth, collar=None, placket=None, cuffs=None, bands=None, pocket=None, back=None, **cut):
    return made("shirt", cloth, dict(collar=collar, placket=placket, cuffs=cuffs, button=(246, 244, 238)), cut, bands=bands, pocket=pocket, back=back)


def horn_on(cloth):
    """The horn a tailor takes for the buttons of a cloth: dark, and dyed towards it. (Of one tan for every suit they were what one saw first on a navy one.) On a pale cloth they are of a shade of it (`toon_clothes.inks`)."""
    cloth = cloth["colours"]["cloth"] if isinstance(cloth, dict) else cloth
    return tuple(round(0.55 * horn + 0.36 * own) for horn, own in zip(HORN, cloth)) if sum(cloth) < 560 else None


def suit(cloth, under, pocket=None, collar=None, button=None, tie=None, tie_stripe=None, square=None, **cut):
    """Two garments, as the two below: the jacket with what is under it, and the trousers."""
    return made("suit", cloth, dict(button=button or horn_on(cloth), tie=tie, tie_stripe=tie_stripe, square=square), cut, under=made("shirt", under, dict(collar=collar)), pocket=pocket), made("suit_trousers", cloth, {})


def blazer(cloth, under, trousers, pocket=None, button=None, **cut):
    return made("blazer", cloth, dict(button=button or horn_on(cloth)), cut, under=made("blouse", under, {}), pocket=pocket), made("suit_trousers", trousers, {})


def swim(cloth, edge=None, below=None): return made("swim", cloth, dict(edge=edge)), made("swim", below or cloth, dict(edge=edge))
def dress(cloth): return made("dress", cloth, {})
def shorts(cloth, side=None, waistband=None, hem=None): return made("shorts", cloth, dict(side=side, waistband=waistband, hem=hem, cord=WHITE))
def trousers(cloth, side=None, bands=None): return made("trousers", cloth, dict(side=side, button=(90, 60, 40)), bands=bands)
def denim_shorts(wash): return dict(kind="denim_shorts", pattern="denim", colours=WASHES[wash])
def jeans(wash): return dict(kind="jeans", pattern="denim", colours=WASHES[wash])
def slides(strap): return dict(kind="slides", colours=dict(strap=strap, shoe=(92, 74, 60), insole=(188, 156, 118)))
def sandals(strap): return dict(kind="sandals", colours=dict(strap=strap, shoe=(70, 56, 46), insole=(70, 56, 46)))
def flipflops(strap, insole): return dict(kind="flipflops", colours=dict(strap=strap, shoe=strap, insole=insole))
def sneakers(shoe, detail=None, sole=WHITE): return dict(kind="sneakers", colours=dict(shoe=shoe, detail=detail or shoe, sole=sole))
def heels(shoe): return dict(kind="heels", colours=dict(shoe=shoe))
def dress_shoes(shoe=(38, 32, 30)): return dict(kind="dress_shoes", colours=dict(shoe=shoe))


def wears(top=None, bottom=None, shoes=None, **other):
    """A look: the garments, and the hair and what is worn on the head where they are not those of every day."""
    return dict(outfit={word: garment for word, garment in (("top", top), ("bottom", bottom), ("shoes", shoes)) if garment}, **other)


# ---- prints

# What is printed on tees, breast pockets and backs, under a name: `lines` one under the other, each (words, colour, share of the width it is drawn to);
# `wide` the width; `font` hand (a brush), narrow (tall and heavy), heavy (broad), serif or sign (thin and even). Over the lines a `drawing`, `share` of the
# width broad, in `ink` and the other colours it names:
#   hills (Sugarloaf over the sea, with a `sun`), sea (three waves), record (with a `label`), ball (`second`, `third`), badge (round: sun, Sugarloaf, waves),
#   arches (of Lapa, with a `moon`), berimbau, loaf, scissors, fish, lime, bowl (of açaí), heart, flower (`middle`), paw, dashes (a shoe that runs), cheese (two
#   skewers of grilled cheese over sun and sea, with `rays`), cross (of a doctor or a chemist: green, for the red one is a protected sign).
# `outline` goes round the letters; `plate` is a badge with the words on it.
PRINTS = {
    "arpoador": dict(lines=(("ARPOADOR", WHITE), ("surf desde o amanhecer", WHITE, 0.9)), font="hand", wide=0.195, drawing="hills", ink=WHITE, sun=YELLOW,
                     share=0.72),
    "respeita-o-mar": dict(lines=(("RESPEITA", TEAL), ("O MAR", CORAL)), font="narrow", wide=0.195, drawing="sea", ink=TEAL, share=0.8),
    "charme": dict(lines=(("CHARME", YELLOW), ("BLACK MUSIC", WHITE)), font="heavy", wide=0.195, drawing="record", ink=BLACK, label=YELLOW, share=0.72),
    "biscoito": dict(lines=(("BISCOITO", RED), ("DE POLVILHO", GREEN), ("doce e salgado", RED, 0.8)), font="heavy", wide=0.195, outline=WHITE),
    "cria-do-rio": dict(lines=(("CRIA", LIME), ("DO RIO", WHITE, 0.9)), font="narrow", wide=0.195),
    "livro": dict(lines=(("LIVRO", PINE), ("É LUGAR", BROWN), ("DE SONHO", CORAL)), font="serif", wide=0.195),
    "volei": dict(lines=(("IPANEMA", BLUE), ("VÔLEI DE PRAIA", GREEN)), font="narrow", wide=0.195, drawing="ball", ink=WHITE, second=YELLOW, third=BLUE,
                  share=0.62),
    "sete": dict(lines=(("7", BLUE, 0.42),), font="narrow", wide=0.17),
    "carioca": dict(lines=(("CARIOCA", (20, 70, 130)),), font="hand", wide=0.195, drawing="badge", share=0.8),
    "samba-e-oracao": dict(lines=(("SAMBA", WHITE), ("É ORAÇÃO", (18, 110, 64))), font="hand", wide=0.195),
    "lapa": dict(lines=(("LAPA", LIME), ("sound system", WHITE, 0.92)), font="narrow", wide=0.195, drawing="arches", ink=WHITE, moon=LIME, share=0.98),
    "cafe-do-calcadao": dict(lines=(("CAFÉ", WHITE, 0.62), ("DO CALÇADÃO", WHITE)), font="heavy", wide=0.075),
    "feijoada": dict(lines=(("SÁBADO", BROWN), ("TEM", RED, 0.5), ("FEIJOADA", BLACK)), font="heavy", wide=0.195),
    "capoeira": dict(lines=(("CAPOEIRA", GREEN), ("ginga e axé", BROWN, 0.85)), font="hand", wide=0.195, drawing="berimbau", share=0.6),
    "axe": dict(lines=(("AXÉ", RED),), font="heavy", wide=0.195),
    "rio": dict(lines=(("RIO", (20, 120, 90)),), font="narrow", wide=0.17, drawing="badge", share=0.9),
    "santa-teresa": dict(lines=(("SANTA", CREAM), ("TERESA", YELLOW)), font="hand", wide=0.195),
    "mercadinho": dict(lines=(("MERCADINHO", GREEN), ("DO MANOEL", GREEN)), font="heavy", wide=0.075),
    "avo": dict(lines=(("AVÔ", PINE, 0.7), ("DE PRIMEIRA", RED)), font="serif", wide=0.195),
    "padaria": dict(lines=(("PADARIA", RED), ("DO JORGE", BROWN), ("pão quentinho", BROWN, 0.85)), font="heavy", wide=0.195, drawing="loaf", share=0.72),
    "pagode": dict(lines=(("DOMINGO", WHITE), ("É PAGODE", YELLOW)), font="hand", wide=0.195),
    "boteco": dict(lines=(("BOTECO", YELLOW), ("DO TIÃO", WHITE), ("petisco e resenha", YELLOW, 0.9)), font="heavy", wide=0.195),
    "barbearia": dict(lines=(("BARBEARIA", (30, 70, 150)), ("DO NELSON", RED)), font="heavy", wide=0.075),
    "barbearia-costas": dict(lines=(("BARBEARIA", (30, 70, 150)), ("DO NELSON", RED)), font="heavy", wide=0.24, drawing="scissors", ink=(30, 70, 150),
                             share=0.5),
    "samba-de-raiz": dict(lines=(("SAMBA", BROWN), ("de raiz", BROWN, 0.9)), font="serif", wide=0.195, drawing="record", ink=BLACK, label=GREEN, share=0.6),
    "extra": dict(lines=(("EXTRA!", RED), ("EXTRA!", BLACK)), font="narrow", wide=0.195),
    "quiosque-do-beto": dict(lines=(("QUIOSQUE", YELLOW), ("DO BETO", WHITE), ("Posto 6", YELLOW, 0.6)), font="heavy", wide=0.195, drawing="hills", ink=WHITE,
                             sun=YELLOW, share=0.72),
    "agua-de-coco": dict(lines=(("ÁGUA", GREEN, 0.9), ("DE COCO", GREEN), ("CURA TUDO", BROWN)), font="hand", wide=0.195),
    "agencia-postal": dict(lines=(("AGÊNCIA", (24, 70, 150)), ("POSTAL", (24, 70, 150))), font="heavy", wide=0.065),
    "churrasco": dict(lines=(("CHURRASCO", WHITE), ("NA LAJE", YELLOW)), font="heavy", wide=0.195),
    "cracha-heitor": dict(lines=(("HEITOR", (24, 52, 104)),), font="heavy", wide=0.05, plate=YELLOW),
    "14-bis": dict(lines=(("14 BIS", BLUE), ("o voo é nosso", RED, 0.95)), font="hand", wide=0.195),
    "vai-viajar": dict(lines=(("VAI", YELLOW, 0.6), ("VIAJAR", WHITE)), font="narrow", wide=0.195),
    "futevolei": dict(lines=(("FUTEVÔLEI", ORANGE), ("LEME", WHITE, 0.55)), font="narrow", wide=0.195, drawing="ball", ink=WHITE, second=ORANGE, third=BLACK,
                      share=0.62),
    "dez": dict(lines=(("10", ORANGE, 0.7),), font="narrow", wide=0.19),
    "pe-na-areia": dict(lines=(("PÉ NA", WHITE), ("AREIA", YELLOW)), font="hand", wide=0.195),
    "taxi": dict(lines=(("TÁXI", (30, 70, 150)),), font="narrow", wide=0.055),
    "madureira": dict(lines=(("BOM DIA,", WHITE), ("MADUREIRA", NAVY)), font="heavy", wide=0.195),
    "limpeza-urbana": dict(lines=(("LIMPEZA", WHITE), ("URBANA", WHITE)), font="heavy", wide=0.195),
    "rio-limpo": dict(lines=(("RIO LIMPO", WHITE),), font="heavy", wide=0.22),
    "nota-10": dict(lines=(("NOTA 10", YELLOW), ("na avenida", WHITE, 0.95)), font="hand", wide=0.195),
    "colonia-de-pesca": dict(lines=(("COLÔNIA", WHITE), ("DE PESCA", WHITE), ("Posto 6", (250, 226, 150), 0.7)), font="heavy", wide=0.195, drawing="fish",
                             ink=WHITE, share=0.58),
    "historia-de-pescador": dict(lines=(("HISTÓRIA", BLUE), ("DE PESCADOR", BROWN)), font="serif", wide=0.195),
    "queijo-coalho": dict(lines=(("QUEIJO", (226, 104, 58)), ("COALHO", (0, 132, 122)), ("na brasa", (96, 62, 44), 0.48)), font="heavy", wide=0.195,
                          drawing="cheese", ink=(0, 132, 122), sun=(244, 190, 40), rays=(226, 104, 58), share=0.9),
    "passinho": dict(lines=(("PASSINHO", LIME), ("É ARTE", WHITE, 0.9)), font="narrow", wide=0.195),
    "baile-charme": dict(lines=(("BAILE", WHITE), ("CHARME", WINE)), font="hand", wide=0.155),
    "copacabana": dict(lines=(("COPACABANA", BLACK), ("princesinha do mar", CORAL, 0.95)), font="hand", wide=0.155),
    "axe-e-poesia": dict(lines=(("AXÉ", WINE), ("E POESIA", WINE)), font="serif", wide=0.155),
    "surf-das-minas": dict(lines=(("SURF", (20, 80, 140)), ("DAS MINAS", CORAL)), font="narrow", wide=0.155, drawing="sea", ink=WHITE, share=0.8),
    "mate-limao": dict(lines=(("MATE", WHITE), ("LIMÃO", (214, 240, 90)), ("geladinho!", WHITE, 0.9)), font="heavy", wide=0.155, drawing="lime", share=0.55),
    "natacao": dict(lines=(("NATAÇÃO", WHITE), ("IPANEMA", YELLOW)), font="heavy", wide=0.155, drawing="sea", ink=SKY, share=0.8),
    "ipanema": dict(lines=(("IPANEMA", WHITE),), font="hand", wide=0.155, drawing="hills", ink=WHITE, sun=(255, 226, 120), share=1.0),
    "bom-dia-rio": dict(lines=(("BOM DIA,", WHITE), ("RIO!", WHITE, 0.8)), font="hand", wide=0.155),
    "acai": dict(lines=(("AÇAÍ", (84, 30, 110)), ("NA TIGELA", (84, 30, 110))), font="heavy", wide=0.155, drawing="bowl", share=0.7),
    "cruz-verde": dict(lines=(), font="sign", wide=0.023, drawing="cross", ink=(0, 138, 92), share=1.0),
    "saude": dict(lines=(("SAÚDE", WHITE), ("e samba no pé", YELLOW, 0.95)), font="hand", wide=0.155, drawing="heart", ink=CORAL, share=0.4),
    "letras": dict(lines=(("LETRAS", CREAM), ("UNIVERSIDADE", CREAM, 0.95)), font="serif", wide=0.155),
    "vovo-da-praia": dict(lines=(("VOVÓ", CORAL), ("DA PRAIA", TEAL)), font="hand", wide=0.155, drawing="badge", share=0.7),
    "floricultura": dict(lines=(("FLORICULTURA", WHITE), ("DA ROSA", (250, 190, 210))), font="serif", wide=0.155, drawing="flower", ink=PINK, middle=YELLOW,
                         share=0.36),
    "aumigos": dict(lines=(("AUMIGOS", WHITE), ("passeio de cães", YELLOW, 0.95)), font="hand", wide=0.155, drawing="paw", ink=WHITE, share=0.55),
    "sol-e-mar": dict(lines=(("SOL", ORANGE, 0.8), ("E MAR", TEAL)), font="hand", wide=0.155),
    "guarda-vidas": dict(lines=(("GUARDA-", YELLOW), ("VIDAS", YELLOW)), font="heavy", wide=0.155),
    "salva-mar": dict(lines=(("SALVA", YELLOW), ("MAR", YELLOW, 0.7)), font="heavy", wide=0.17),
    "studio-katia": dict(lines=(("STUDIO", WHITE), ("KÁTIA", WHITE), ("unhas", YELLOW, 0.6)), font="hand", wide=0.155, drawing="flower", ink=WHITE,
                         middle=YELLOW, share=0.3),
    "entrega-ja": dict(lines=(("ENTREGA", BLACK), ("JÁ!", RED, 0.6)), font="narrow", wide=0.155),
    "entrega-costas": dict(lines=(("ENTREGA JÁ", BLACK),), font="narrow", wide=0.17),
    "funk": dict(lines=(("FUNK", (240, 80, 180)), ("É CULTURA", WHITE)), font="narrow", wide=0.155),
    "corre-rio": dict(lines=(("CORRE,", WHITE), ("RIO!", YELLOW, 0.7)), font="narrow", wide=0.155, drawing="dashes", ink=WHITE, share=0.7),
    "aterro": dict(lines=(("ATERRO", WHITE), ("domingo sem carro", NAVY, 0.95)), font="hand", wide=0.155),
}


# ---- the people

PEOPLE = {
    "rio-rafael": dict(
        name="Rafael", job="executive", code="H01", sex="male", old=False, build="average", base="marcelo",
        tone="golden-brown", eyes="brown", brows=dict(thick=1.1, arch=0.9, colour=(34, 24, 20)),
        beard=dict(kind="full", strength=0.8, colour=(34, 24, 20)), scalp=dict(line="straight", fade=(0.6, 5.5), colour=(34, 24, 20)),
        hair=dict(style="top", colour=(52, 36, 28), clump=1.15, tall=2.0, cut=160.6),
        looks=dict(
            trabalho=wears(*suit(NAVY, under=(206, 222, 238), tie=(136, 34, 54), tie_stripe=(214, 190, 150), square=(226, 230, 236), hem_at=0.465), dress_shoes()),
            casa=wears(tee(stripes((WHITE, 6.5), (NAVY, 4.5), repeat=0.066, level=True)), shorts((196, 172, 134)), slides(NAVY)),
            praia=wears(bottom=shorts(slivers(NAVY, (70, 120, 170), (236, 240, 240), (40, 84, 140), repeat=0.15, seed=4)), shoes=slides(NAVY)))),
    "rio-bruno": dict(
        name="Bruno", job="surfer", code="H02", sex="male", old=False, build="athletic", base="surfista",
        tone="tanned", eyes="green", brows=dict(thick=1.0, arch=0.9, colour=(92, 62, 38)),
        scalp=dict(line="straight", colour=(96, 66, 40)), freckles=46,
        hair=dict(style="curls", colour=(128, 90, 52), tip=(222, 178, 108), long=10.5, lift=0.9, locks=58, apart=2.0, turn=0.68, thick=0.88, pitch=5.1,
                  way="middle", parting=1.6, points=19, crown=4.5),
        looks=dict(
            trabalho=wears(tee(TEAL, trim=WHITE, front="arpoador"), shorts(slivers(WHITE, TEAL, BLUE, CORAL, repeat=0.14, seed=2), waistband=TEAL),
                           slides(CORAL)),
            casa=wears(tee(CREAM, front="respeita-o-mar"), shorts((214, 84, 60)), slides(TEAL)),
            praia=wears(bottom=shorts(promenade((20, 92, 150), WHITE, repeat=0.09), waistband=(20, 92, 150)), shoes=slides((20, 92, 150))))),
    "rio-thiago": dict(
        name="Thiago", job="lawyer", code="H03", sex="male", old=False, build="average", base="fabio",
        tone="deep", eyes="dark", brows=dict(thick=1.12, arch=0.95, colour=INK),
        beard=dict(kind="goatee", strength=0.86, colour=INK), scalp=dict(line="straight", fade=(1.0, 6.0), colour=INK),
        hair=dict(style="coils", colour=JET, tall=1.05, cut=160.4),
        looks=dict(
            trabalho=wears(*suit((62, 66, 76), under=WHITE, hem_at=0.465), dress_shoes()),
            casa=wears(tee(WINE, trim=YELLOW, front="charme"), shorts(GREY), slides(WINE)),
            praia=wears(bottom=shorts(stripes((PINE, 4), (WHITE, 1), (PINE, 4), (YELLOW, 1), repeat=0.07), waistband=PINE), shoes=slides(PINE)))),
    "rio-diego": dict(
        name="Diego", job="sells biscuits on the beach", code="H04", sex="male", old=False, build="slim", base="heitor",
        tone="dark-brown", eyes="brown", brows=dict(thick=1.05, arch=1.0, colour=INK, slit=True),
        beard=dict(kind="thin moustache", strength=0.86, colour=INK), scalp=dict(line="straight", fade=(0.6, 5.0), colour=INK),
        hair=dict(style="coils", colour=(232, 206, 150), tall=1.15, cut=160.8), worn=dict(studs=dict(colour=(240, 240, 245))),
        looks=dict(
            trabalho=wears(tee(YELLOW, trim=RED, front="biscoito"), shorts(GREEN, side=YELLOW), slides(RED)),
            casa=wears(tee(BLACK, trim=LIME, front="cria-do-rio"), shorts((70, 72, 80), side=LIME), slides(BLACK)),
            praia=wears(bottom=shorts(slivers(ORANGE, YELLOW, GREEN, (200, 60, 40), repeat=0.13, seed=6), waistband=GREEN), shoes=slides(ORANGE)))),
    "rio-marcos": dict(
        name="Marcos", job="teacher", code="H05", sex="male", old=False, build="average", base="leo",
        tone="dark-brown", eyes="dark", brows=dict(thick=1.1, arch=1.0, colour=INK),
        beard=dict(kind="full", strength=0.80, colour=INK), scalp=dict(line="straight", colour=INK),
        hair=dict(style="afro", colour=(44, 33, 28), tall=2.9, clump=1.3, grid=30), worn=dict(glasses=dict(shape="round", colour=(38, 28, 24))),
        looks=dict(
            trabalho=wears(shirt(checks((150, 186, 214), WHITE, (60, 96, 140), repeat=0.05)), trousers((166, 138, 102)),
                           sneakers((120, 78, 50), detail=(140, 94, 62), sole=(230, 222, 206))),
            casa=wears(tee(CREAM, front="livro"), shorts((94, 108, 70)), slides(BROWN)),
            praia=wears(bottom=shorts(WINE, side=CREAM), shoes=slides(WINE)))),
    "rio-lucas": dict(
        name="Lucas", job="beach volleyball player", code="H06", sex="male", old=False, build="athletic", base="andre",
        tone="olive", eyes="light-brown", brows=dict(thick=1.05, arch=0.9, colour=(44, 30, 24)),
        beard=dict(kind="stubble", strength=0.22, colour=(94, 80, 70)), scalp=dict(line="straight", fade=(0.0, 4.6), colour=(44, 30, 24)),
        hair=dict(style="top", colour=(58, 39, 29), tip=(116, 80, 50), tip_from=0.45, clump=1.35, tall=2.9, cut=160.6, fringe=1.3),
        looks=dict(
            trabalho=wears(tee((250, 214, 60), trim=GREEN, front="volei", back="sete"), shorts(BLUE, side=YELLOW), slides(GREEN)),
            casa=wears(tee(SKY, front="carioca"), shorts(CREAM), slides(BLUE)),
            praia=wears(bottom=shorts(YELLOW, side=GREEN, waistband=GREEN), shoes=slides(YELLOW)))),
    "rio-pedro": dict(
        name="Pedro", job="samba musician", code="H07", sex="male", old=False, build="slim", base="peladeiro",
        tone="deep", eyes="dark", brows=dict(thick=1.0, arch=1.15, colour=INK),
        beard=dict(kind="thin moustache", strength=0.86, colour=INK), scalp=dict(line="straight", fade=(0.6, 5.0), colour=INK),
        hair=dict(style="coils", colour=JET, tall=0.95, cut=160.2),
        looks=dict(
            trabalho=wears(*suit((240, 236, 226), under=stripes((RED, 1), (WHITE, 1), repeat=0.042, level=True), collar=WHITE, hem_at=0.50), dress_shoes((232, 228, 218)),
                           hair=dict(style="bald"), worn=dict(hat=dict(shape="boater", colour=(244, 238, 222), band=(170, 26, 34)))),
            casa=wears(tee((236, 120, 160), trim=(18, 120, 70), sleeves=(18, 120, 70), front="samba-e-oracao"), shorts((18, 110, 64)), slides(PINK)),
            praia=wears(bottom=shorts(promenade(RED, WHITE, repeat=0.08), waistband=RED), shoes=slides(RED)))),
    "rio-gabriel": dict(
        name="Gabriel", job="DJ in Lapa", code="H08", sex="male", old=False, build="slim", base="tiao",
        tone="dark-brown", eyes="brown", brows=dict(thick=1.0, arch=0.95, colour=INK),
        beard=dict(kind="goatee", strength=0.8, colour=INK), scalp=dict(line="straight", colour=INK),
        hair=dict(style="dreads", colour=JET, long=17, streaks=0.24, streak_colours=(((60, 42, 32), (206, 154, 84)), ((60, 42, 32), (182, 128, 70)))),
        looks=dict(
            trabalho=wears(tee(BLACK, trim=LIME, front="lapa"), trousers((58, 60, 70)), sneakers((44, 46, 54), detail=LIME)),
            casa=wears(tee(BLACK, bands=((0.44, 0.53, RED), (0.53, 0.62, YELLOW), (0.62, 0.71, GREEN))), shorts((110, 74, 54)), slides(GREEN)),
            praia=wears(bottom=shorts(tiedye((90, 40, 130), PINK, ORANGE, YELLOW, repeat=0.16, seed=5), waistband=(90, 40, 130)),
                        shoes=slides((90, 40, 130))))),
    "rio-carlos": dict(
        name="Carlos", job="waiter at a beach kiosk", code="H09", sex="male", old=False, build="average", base="carlos",
        tone="olive", eyes="brown", brows=dict(thick=1.08, arch=0.95, colour=(38, 28, 24)),
        scalp=dict(line="straight", fade=(-1.6, 3.6), colour=(38, 28, 24)),
        hair=dict(style="short", colour=JET, way="front", lift=1.7, quiff=1.0),
        looks=dict(
            trabalho=wears(shirt(TEAL, collar=WHITE, placket=WHITE, pocket="cafe-do-calcadao"), trousers(BLACK), sneakers((52, 52, 58))),
            casa=wears(tee((250, 240, 224), front="feijoada"), shorts((70, 96, 130)), slides(BROWN)),
            praia=wears(bottom=shorts(stripes((BLUE, 3), (WHITE, 1), (SKY, 2), repeat=0.08, level=True), waistband=BLUE), shoes=slides(BLUE)))),
    "rio-joao": dict(
        name="João", job="capoeira player", code="H10", sex="male", old=False, build="athletic", base="roberto",
        tone="brown", eyes="dark", brows=dict(thick=1.1, arch=0.95, colour=INK),
        beard=dict(kind="chin tuft", strength=0.86, colour=INK), scalp=dict(line="straight", strength=0.9, colour=INK),
        hair=dict(style="cornrows", colour=JET, locks=11, ends=6.0, beads=(GOLD, (200, 52, 44))),
        looks=dict(
            trabalho=wears(tee(WHITE, trim=GREEN, front="capoeira"), trousers((242, 240, 234), side=GREEN, bands=((0.845, 0.885, YELLOW),)), sneakers(WHITE)),
            casa=wears(tee(YELLOW, trim=RED, front="axe"), shorts((168, 60, 40)), slides(YELLOW)),
            praia=wears(bottom=shorts(WHITE, side=GREEN, waistband=YELLOW, hem=GREEN), shoes=slides(GREEN)))),
    "rio-rafa": dict(
        name="Rafa", job="shows friends the city", code="H11", sex="male", old=False, build="average", base="surfista",
        tone="fair", eyes="light-brown", brows=dict(thick=1.1, arch=0.95, colour=(64, 43, 31)),
        beard=dict(kind="stubble", strength=0.23, colour=(98, 86, 76)), scalp=dict(line="straight", fade=(-1.6, 3.6), colour=(64, 43, 31)),
        hair=dict(style="short", colour=(98, 66, 44), tip=(142, 100, 66), way="back", lift=2.1, quiff=0.8),
        looks=dict(
            trabalho=wears(tee(WHITE, trim=(20, 120, 90), sleeves=(20, 120, 90), front="rio"), trousers((66, 92, 132)), sneakers(WHITE, detail=(20, 120, 90))),
            casa=wears(tee((56, 120, 150), front="santa-teresa"), shorts(SAND), slides((56, 120, 150))),
            praia=wears(bottom=shorts(promenade(repeat=0.08), waistband=BLACK), shoes=slides(BLACK)))),
    "rio-manoel": dict(
        name="Manoel", job="grocer", code="H12", sex="male", old=True, build="own", base="seu-manoel",
        tone="fair-rosy", eyes="brown", brows=dict(thick=1.25, arch=0.9, colour=(128, 122, 118)),
        beard=dict(kind="moustache", strength=0.94, size=1.6, colour=(168, 166, 170)), scalp=dict(line="receding", strength=0.5, colour=(150, 146, 142)),
        wrinkles=0.85, blush=0.75,
        hair=dict(style="short", colour=(168, 164, 160), way="back", lift=1.3, quiff=0.2), worn=dict(glasses=dict(shape="square", colour=(70, 46, 34))),
        looks=dict(
            trabalho=wears(shirt(stripes(((206, 226, 206), 1), (WHITE, 2), repeat=0.032), pocket="mercadinho"), trousers((150, 128, 96)),
                           sneakers((96, 66, 46), detail=(110, 78, 56), sole=(210, 196, 170))),
            casa=wears(tee((240, 238, 230), front="avo"), shorts((96, 104, 116)), slides(PINE)),
            praia=wears(bottom=shorts((26, 58, 110), side=WHITE), shoes=slides((26, 58, 110))))),
    "rio-jorge": dict(
        name="Jorge", job="baker", code="H13", sex="male", old=True, build="own", base="guia",
        tone="brown", eyes="dark", brows=dict(thick=1.15, arch=1.0, colour=(176, 170, 164)),
        beard=dict(kind="full", strength=0.8, colour=(188, 182, 175)), scalp=dict(line="receding", strength=0.55, colour=(196, 190, 182)), wrinkles=0.7,
        hair=dict(style="coils", colour=(188, 183, 177), tall=1.0, cut=None),
        looks=dict(
            trabalho=wears(tee(WHITE, trim=RED, front="padaria"), trousers((238, 234, 224)), sneakers(WHITE, sole=(214, 200, 174))),
            casa=wears(tee((40, 90, 140), front="pagode"), shorts((200, 176, 136)), slides((40, 90, 140))),
            praia=wears(bottom=shorts(slivers((30, 110, 120), (90, 180, 160), YELLOW, WHITE, repeat=0.14, seed=9)), shoes=slides(TEAL)))),
    "rio-tiao": dict(
        name="Tião", job="owns a bar", code="H14", sex="male", old=False, build="own", base="vendedor-mate",
        tone="golden-brown", eyes="dark", brows=dict(thick=1.2, arch=0.95, colour=(40, 34, 32)),
        beard=dict(kind="goatee", strength=0.86, size=1.15, colour=(40, 34, 32)), wrinkles=0.25,
        hair=dict(style="bald"),
        looks=dict(
            trabalho=wears(tee(RED, trim=YELLOW, front="boteco", longer=0.065), shorts(BLACK), slides(RED)),
            casa=wears(tee(WHITE, trim=WINE, bands=((0.375, 0.476, GREEN), (0.476, 0.51, WHITE), (0.51, 0.62, WINE)), longer=0.069), shorts((230, 196, 90)),
                       slides(GREEN)),
            praia=wears(bottom=shorts(slivers(YELLOW, RED, ORANGE, GREEN, repeat=0.14, seed=12)), shoes=slides(RED)))),
    "rio-nelson": dict(
        name="Nelson", job="barber", code="H15", sex="male", old=True, build="own", base="seu-nelson",
        tone="deep-warm", eyes="dark", brows=dict(thick=1.2, arch=1.0, colour=(190, 184, 178)),
        beard=dict(kind="moustache", strength=0.86, size=1.5, wide=-0.025, colour=(206, 203, 202)), scalp=dict(line="receding", strength=0.6, colour=(206, 200, 194)),
        wrinkles=0.8,
        hair=dict(style="coils", colour=(196, 191, 185), tall=0.8, cut=None),
        looks=dict(
            trabalho=wears(shirt(WHITE, collar=RED, placket=(30, 70, 150), cuffs=(30, 70, 150), pocket="barbearia", back="barbearia-costas"), trousers(BLACK),
                           sneakers((40, 40, 46), sole=(60, 60, 66))),
            casa=wears(tee((236, 226, 200), front="samba-de-raiz"), shorts((70, 104, 80)), slides(BROWN)),
            praia=wears(bottom=shorts((120, 30, 44), side=CREAM), shoes=slides((120, 30, 44))))),
    "rio-ze": dict(
        name="Zé", job="newsagent", code="H16", sex="male", old=False, build="slim", base="seu-ze",
        tone="fair", eyes="brown", brows=dict(thick=1.05, arch=1.0, colour=(66, 46, 34)),
        beard=dict(kind="stubble", strength=0.23, colour=(98, 86, 76)), scalp=dict(line="receding", strength=0.8, colour=(66, 46, 34)), wrinkles=0.3,
        hair=dict(style="short", colour=(84, 58, 42), way="back", lift=1.25, quiff=0.25), worn=dict(glasses=dict(shape="square", colour=(30, 40, 64))),
        looks=dict(
            trabalho=wears(shirt(checks((70, 110, 160), (200, 216, 232), (200, 60, 50), repeat=0.046)), trousers((110, 100, 86)),
                           sneakers((90, 96, 110), detail=(120, 126, 140))),
            casa=wears(tee((244, 236, 214), front="extra"), shorts((226, 130, 60)), slides(BLUE)),
            praia=wears(bottom=shorts(stripes(((30, 90, 150), 3), (WHITE, 1), (RED, 1), (WHITE, 1), repeat=0.08), waistband=(30, 90, 150)),
                        shoes=slides(BLUE)))),
    "rio-beto": dict(
        name="Beto", job="owns a beach kiosk", code="H17", sex="male", old=False, build="own", base="paulo",
        tone="olive", eyes="brown", brows=dict(thick=1.15, arch=0.9, colour=(38, 30, 27)),
        beard=dict(kind="full", strength=0.76, colour=(38, 30, 27)), scalp=dict(line="straight", fade=(-1.0, 4.0), colour=(38, 30, 27)), wrinkles=0.3,
        hair=dict(style="top", colour=(48, 39, 35), tip=(108, 100, 94), tip_from=0.55, clump=1.05, tall=1.5, cut=159.6, fringe=0.4),
        looks=dict(
            trabalho=wears(tee((24, 60, 110), trim=YELLOW, front="quiosque-do-beto"), shorts((206, 190, 160)), slides(YELLOW)),
            casa=wears(tee((250, 244, 230), front="agua-de-coco"), shorts((66, 120, 120)), slides(GREEN)),
            praia=wears(bottom=shorts(promenade((20, 110, 110), (240, 230, 206), repeat=0.09), waistband=(20, 110, 110)), shoes=slides(TEAL)))),
    "rio-roberto": dict(
        name="Roberto", job="post office clerk", code="H18", sex="male", old=False, build="own", base="banhista",
        tone="light-brown", eyes="brown", brows=dict(thick=1.1, arch=0.95, colour=INK),
        beard=dict(kind="moustache", strength=0.80, size=0.9, colour=INK), scalp=dict(line="straight", fade=(0.0, 5.0), colour=INK),
        hair=dict(style="coils", colour=JET, tall=0.9, cut=160.0), worn=dict(glasses=dict(shape="square", colour=(28, 26, 30))),
        looks=dict(
            trabalho=wears(shirt((252, 206, 44), collar=(24, 70, 150), placket=(24, 70, 150), cuffs=(24, 70, 150), pocket="agencia-postal"), trousers(NAVY),
                           sneakers((40, 44, 60), sole=(230, 226, 214))),
            casa=wears(tee((60, 120, 90), front="churrasco"), shorts((124, 50, 54)), slides(GREEN)),
            praia=wears(bottom=shorts(checks(ORANGE, YELLOW, WHITE, repeat=0.07), waistband=ORANGE), shoes=slides(ORANGE)))),
    "rio-heitor": dict(
        name="Heitor", job="guide at the airport", code="H19", sex="male", old=False, build="average", base="artista",
        tone="dark", eyes="brown", brows=dict(thick=1.0, arch=1.05, colour=INK),
        beard=dict(kind="thin moustache", strength=0.7, colour=INK), scalp=dict(line="straight", fade=(1.4, 5.6), colour=INK),
        hair=dict(style="top", colour=JET, clump=0.98, tall=3.3, cut=161.2, fringe=0.2),
        looks=dict(
            trabalho=wears(*suit((24, 52, 104), under=WHITE, pocket="cracha-heitor", tie=YELLOW, tie_stripe=(24, 52, 104), hem_at=0.495), dress_shoes()),
            casa=wears(tee((244, 240, 228), front="14-bis"), shorts((40, 130, 130)), slides(BLUE)),
            praia=wears(bottom=shorts(slivers((40, 40, 60), PINK, ORANGE, YELLOW, repeat=0.13, seed=15)), shoes=slides(PINK)))),
    "rio-andre": dict(
        name="André", job="travel agent", code="H20", sex="male", old=False, build="average", base="tiao",
        tone="fair", eyes="honey", brows=dict(thick=1.05, arch=1.0, colour=(36, 26, 22)),
        beard=dict(kind="full", strength=0.70, colour=(36, 26, 22)), scalp=dict(line="straight", fade=(0.4, 5.0), colour=(36, 26, 22)),
        hair=dict(style="top", colour=(54, 37, 29), tip=(108, 73, 47), tip_from=0.45, clump=1.3, tall=2.7, cut=160.8, fringe=1.2),
        looks=dict(
            trabalho=wears(shirt(slivers((238, 234, 220), (40, 130, 110), (90, 160, 90), CORAL, repeat=0.16, seed=3)), trousers((70, 84, 110)),
                           sneakers(WHITE, detail=(40, 130, 110))),
            casa=wears(tee((110, 70, 130), front="vai-viajar"), shorts((40, 54, 90)), slides(LILAC)),
            praia=wears(bottom=shorts((110, 70, 130), side=YELLOW), shoes=slides((110, 70, 130))))),
    "rio-wellington": dict(
        name="Wellington", job="footvolley player", code="H21", sex="male", old=False, build="athletic", base="leo",
        tone="dark-brown", eyes="dark", brows=dict(thick=1.08, arch=0.95, colour=INK),
        beard=dict(kind="chin tuft", strength=0.8, colour=INK), scalp=dict(line="straight", fade=(0.8, 5.0), strength=0.92, razor_line=True, colour=INK),
        hair=dict(style="coils", colour=(42, 31, 27), tall=0.5, clump=0.78, cut=161.0), worn=dict(studs=dict(colour=(244, 244, 248))),
        looks=dict(
            trabalho=wears(tee(BLACK, trim=ORANGE, front="futevolei", back="dez"), shorts(ORANGE, side=BLACK), slides(ORANGE)),
            casa=wears(tee((214, 40, 60), front="pe-na-areia"), shorts(WHITE), slides(BLACK)),
            praia=wears(bottom=shorts(LIME, side=BLACK, waistband=BLACK), shoes=slides(BLACK)))),
    "rio-valdir": dict(
        name="Valdir", job="taxi driver", code="H22", sex="male", old=False, build="own", base="vendedor-mate",
        tone="olive", eyes="brown", brows=dict(thick=1.15, arch=0.95, colour=(34, 26, 23)),
        beard=dict(kind="moustache", strength=0.74, size=1.25, colour=(34, 26, 23)), scalp=dict(line="straight", fade=(-1.6, 3.4), colour=(34, 26, 23)),
        wrinkles=0.25,
        hair=dict(style="short", colour=(48, 35, 30), way="side", lift=1.7, quiff=0.5),
        looks=dict(
            trabalho=wears(shirt((250, 206, 60), collar=(30, 70, 150), bands=((0.556, 0.609, (30, 70, 150)),), pocket="taxi"), trousers((50, 58, 80)),
                           sneakers((60, 62, 70))),
            casa=wears(tee((120, 170, 200), front="madureira"), shorts((60, 96, 70)), slides(NAVY)),
            praia=wears(bottom=shorts(stripes((YELLOW, 2), (WHITE, 1), repeat=0.06), waistband=(30, 70, 150)), shoes=slides(YELLOW)))),
    "rio-robson": dict(
        name="Robson", job="street sweeper", code="H23", sex="male", old=False, build="average", base="marcelo",
        tone="olive", eyes="honey", brows=dict(thick=1.1, arch=0.95, colour=(66, 45, 32)),
        beard=dict(kind="goatee", strength=0.8, colour=(66, 45, 32)), scalp=dict(line="straight", fade=(-1.2, 3.8), colour=(66, 45, 32)),
        hair=dict(style="short", colour=(92, 63, 44), way="back", lift=0.75, quiff=0.4),
        looks=dict(
            trabalho=wears(tee((240, 102, 26), trim=(214, 240, 90), bands=((0.215, 0.288, (214, 240, 90)), (0.231, 0.270, (232, 236, 236))),
                               front="limpeza-urbana", back="rio-limpo"),
                           trousers((240, 102, 26), bands=((0.27, 0.33, (214, 240, 90)), (0.286, 0.314, (232, 236, 236)))),
                           sneakers((54, 50, 48), sole=(80, 76, 72)), hair=dict(style="bald"),
                           worn=dict(cap=dict(colour=(238, 104, 28), button=(238, 104, 28)))),
            casa=wears(tee((40, 50, 90), front="nota-10"), shorts((150, 154, 160)), slides(ORANGE)),
            praia=wears(bottom=shorts(dots((214, 60, 50), WHITE, repeat=0.032), waistband=WHITE), shoes=slides(RED)))),
    "rio-edson": dict(
        name="Edson", job="fisherman", code="H24", sex="male", old=False, build="own", base="guia",
        tone="tanned", eyes="honey", brows=dict(thick=1.15, arch=0.9, colour=(44, 32, 26)),
        beard=dict(kind="full", strength=0.9, colour=(44, 32, 26)), scalp=dict(line="straight", colour=(44, 32, 26)), wrinkles=0.3, blush=0.8,
        hair=dict(style="curls", colour=(78, 54, 38), tip=(176, 128, 78), long=8.5, lift=0.85, locks=60, apart=2.0, turn=0.64, thick=0.88, pitch=4.9,
                  way="back", points=17, crown=5.0),
        looks=dict(
            trabalho=wears(tee((90, 140, 160), front="colonia-de-pesca"), shorts((150, 128, 96)), slides((60, 90, 110)),
                           hair=dict(style="curls", colour=(78, 54, 38), tip=(176, 128, 78), long=7.5, lift=0.35, under=160.6, locks=70, apart=2.0, turn=0.45,
                                     thick=0.7, pitch=3.8, way="back", points=12),
                           worn=dict(hat=dict(shape="straw", colour=(222, 186, 120), band=(150, 60, 40)))),
            casa=wears(tee((236, 228, 208), front="historia-de-pescador"), shorts((130, 50, 56)), slides(BLUE)),
            praia=wears(bottom=shorts(promenade((30, 80, 120), (170, 206, 214), repeat=0.08)), shoes=slides((30, 80, 120))))),
    "rio-kaua": dict(
        name="Kauã", job="sells grilled cheese on the beach", code="H25", sex="male", old=False, build="slim", base="heitor",
        tone="light-brown", eyes="brown", brows=dict(thick=1.02, arch=1.05, colour=INK, slit=True),
        scalp=dict(line="straight", fade=(0.8, 5.6), razor_line=True, colour=INK),
        hair=dict(style="coils", colour=JET, tall=1.35, cut=160.8),
        looks=dict(
            trabalho=wears(tee((232, 222, 200), trim=(0, 132, 122), front="queijo-coalho"), shorts(YELLOW), slides(BLUE)),
            casa=wears(tee((60, 60, 70), trim=LIME, front="passinho"), shorts((40, 150, 150)), slides(BLACK)),
            praia=wears(bottom=shorts(slivers((24, 60, 120), YELLOW, GREEN, SKY, repeat=0.13, seed=21), waistband=YELLOW), shoes=slides(BLUE)))),

    "rio-ana": dict(
        name="Ana", job="executive", code="M01", sex="female", old=False, build="average", base="ivone",
        tone="deep-warm", eyes="dark", brows=dict(thick=0.92, arch=1.15, colour=INK),
        scalp=dict(line="soft", colour=INK),
        hair=dict(style="box_braids", colour=JET, long=36, thick=0.46, locks=100, apart=1.75), worn=dict(hoops=dict(size=1.5, colour=GOLD)),
        looks=dict(
            trabalho=wears(*blazer((188, 28, 42), under=(244, 238, 226), trousers=(36, 34, 40), button=GOLD), heels((36, 32, 34))),
            casa=wears(tee((236, 150, 130), front="baile-charme"), denim_shorts("blue"), flipflops((226, 176, 84), insole=WHITE)),
            praia=wears(*swim((248, 190, 30), edge=(40, 34, 30)), flipflops((248, 190, 30), insole=(60, 48, 42))))),
    "rio-beatriz": dict(
        name="Beatriz", job="on the beach of Copacabana", code="M02", sex="female", old=False, build="average", base="sandra",
        tone="fair", eyes="brown", brows=dict(thick=0.9, arch=1.1, colour=(40, 28, 23)),
        scalp=dict(line="soft", colour=(40, 28, 23)),
        hair=dict(style="waves", colour=(66, 43, 32), tip=(118, 80, 52), long=31),
        looks=dict(
            trabalho=wears(tee(WHITE, bands=((0.0, 0.24, promenade(repeat=0.07)),), front="copacabana"), jeans("blue"), sneakers(WHITE, detail=BLACK)),
            casa=wears(dress(slivers((250, 236, 214), GREEN, TEAL, CORAL, repeat=0.15, seed=8)), shoes=sandals(CORAL)),
            praia=wears(*swim(promenade(repeat=0.044)), flipflops(BLACK, insole=WHITE)))),
    "rio-juliana": dict(
        name="Juliana", job="lawyer", code="M03", sex="female", old=False, build="average", base="juliana",
        tone="brown", eyes="brown", brows=dict(thick=0.95, arch=1.1, colour=INK),
        scalp=dict(line="soft", colour=INK),
        hair=dict(style="curls", colour=(54, 38, 30), long=18, lift=1.2, pitch=6.2, turn=0.85, points=28, thick=0.98, apart=2.25, locks=48),
        worn=dict(hoops=dict(size=1.1, colour=GOLD)),
        looks=dict(
            trabalho=wears(*blazer((184, 124, 72), under=(246, 242, 234), trousers=(34, 44, 76), button=(84, 54, 34)), heels((150, 96, 56))),
            casa=wears(tee((248, 196, 60), trim=WINE, front="axe-e-poesia"), denim_shorts("white"), flipflops(WINE, insole=YELLOW)),
            praia=wears(*swim(dots((206, 30, 46), WHITE, repeat=0.017)), flipflops(RED, insole=WHITE)))),
    "rio-camila": dict(
        name="Camila", job="surfer", code="M04", sex="female", old=False, build="athletic", base="mariana",
        tone="tanned", eyes="green", brows=dict(thick=0.9, arch=1.0, colour=(92, 62, 40)),
        scalp=dict(line="soft", colour=(98, 68, 42)), freckles=64,
        hair=dict(style="waves", colour=(140, 98, 58), tip=(224, 182, 116), long=26, lift=0.7),
        worn=dict(glasses=dict(shape="square", lens=(26, 22, 24), up=True)),
        looks=dict(
            trabalho=wears(tee(SKY, front="surf-das-minas"), shorts(slivers((20, 90, 130), SKY, WHITE, CORAL, repeat=0.15, seed=5)),
                           sneakers(CORAL, detail=(40, 60, 90))),
            casa=wears(dress((120, 200, 180)), shoes=sandals((120, 200, 180))),
            praia=wears(*swim(tiedye(WHITE, SKY, TEAL, BLUE, repeat=0.08, seed=8)), flipflops(TEAL, insole=SKY)))),
    "rio-larissa": dict(
        name="Larissa", job="sells iced mate on the beach", code="M05", sex="female", old=False, build="average", base="bia",
        tone="brown", eyes="dark", brows=dict(thick=0.92, arch=1.1, colour=INK),
        scalp=dict(line="soft", colour=INK),
        hair=dict(style="puffs", colour=JET, at=((-5.5, 4.5, 167.1), (5.7, 4.5, 167.1)), size=3.85, clump=1.2, tie=(240, 150, 30)),
        worn=dict(hoops=dict(size=1.3, colour=GOLD)),
        looks=dict(
            trabalho=wears(tee((244, 118, 28), trim=(110, 180, 40), front="mate-limao"), denim_shorts("light"), flipflops(GREEN, insole=(214, 240, 90))),
            casa=wears(dress(chintz(RED, (250, 238, 226), (250, 200, 60), (250, 238, 226), repeat=0.1, seed=5)), shoes=sandals(RED)),
            praia=wears(*swim((252, 210, 40), edge=(20, 136, 76), below=(20, 136, 76)), flipflops(GREEN, insole=YELLOW)))),
    "rio-fernanda": dict(
        name="Fernanda", job="swimmer in Ipanema", code="M06", sex="female", old=False, build="athletic", base="lucia",
        tone="olive", eyes="honey", brows=dict(thick=0.92, arch=1.05, colour=(30, 23, 21)),
        scalp=dict(line="soft", colour=(30, 23, 21)),
        hair=dict(style="waves", colour=(44, 33, 30), long=15, lift=0.55), worn=dict(studs=dict(colour=(244, 240, 232))),
        looks=dict(
            trabalho=wears(tee((24, 44, 96), trim=YELLOW, front="natacao"), shorts((24, 44, 96), side=YELLOW), sneakers(YELLOW, detail=(24, 44, 96))),
            casa=wears(tee(CORAL, front="ipanema"), denim_shorts("white"), flipflops(CORAL, insole=WHITE)),
            praia=wears(*swim((22, 40, 92), edge=YELLOW), flipflops((22, 40, 92), insole=YELLOW)))),
    "rio-mariana": dict(
        name="Mariana", job="journalist", code="M07", sex="female", old=False, build="average", base="renata",
        tone="fair", eyes="light-brown", brows=dict(thick=0.92, arch=1.1, colour=(40, 28, 22)),
        scalp=dict(line="soft", colour=(40, 28, 22)),
        hair=dict(style="curls", colour=(78, 50, 35), tip=(128, 86, 54), long=14.5, lift=0.95, pitch=5.7, turn=0.78, points=24, thick=0.94, apart=2.2,
                  locks=50),
        worn=dict(hoops=dict(size=1.0, colour=GOLD)),
        looks=dict(
            trabalho=wears(*blazer((30, 72, 168), under=WHITE, trousers=(54, 58, 70), button=GOLD), heels((40, 40, 50))),
            casa=wears(tee((222, 164, 50), front="bom-dia-rio"), jeans("dark"), sneakers((222, 164, 50), detail=BLACK)),
            praia=wears(*swim(slivers((240, 110, 50), YELLOW, (250, 230, 200), (200, 60, 60), repeat=0.13, seed=11)), flipflops(ORANGE, insole=WHITE)))),
    "rio-patricia": dict(
        name="Patrícia", job="sells açaí on the beach", code="M08", sex="female", old=False, build="average", base="claudia",
        tone="dark-brown", eyes="brown", brows=dict(thick=0.92, arch=1.15, colour=INK),
        scalp=dict(line="soft", fade=(0.2, 4.0), colour=(150, 108, 60)),
        hair=dict(style="coils", colour=(222, 176, 104), tall=1.35, cut=158.6, clump=0.95), worn=dict(hoops=dict(size=2.0, colour=GOLD)),
        looks=dict(
            trabalho=wears(tee((250, 206, 60), trim=(84, 30, 110), front="acai"), denim_shorts("blue"), flipflops((84, 30, 110), insole=YELLOW)),
            casa=wears(dress(chintz((28, 110, 150), (250, 238, 226), (248, 190, 44), (244, 120, 160), repeat=0.1, seed=7)), shoes=sandals(YELLOW)),
            praia=wears(*swim(chintz((230, 40, 110), (250, 238, 226), (248, 190, 44), (120, 220, 190), repeat=0.065, seed=9)),
                        flipflops(PINK, insole=YELLOW)))),
    "rio-renata": dict(
        name="Renata", job="doctor", code="M09", sex="female", old=False, build="average", base="helena",
        tone="dark", eyes="dark", brows=dict(thick=0.95, arch=1.1, colour=INK),
        scalp=dict(line="soft", colour=INK),
        hair=dict(style="afro", colour=JET, tall=5.0), worn=dict(hoops=dict(size=1.25, colour=GOLD)),
        looks=dict(
            trabalho=wears(*blazer((246, 246, 242), under=(120, 190, 206), trousers=(40, 74, 104), pocket="cruz-verde", under_hips=0.055),
                            heels((236, 232, 224))),
            casa=wears(tee((90, 40, 96), front="saude"), denim_shorts("blue"), flipflops(LILAC, insole=WHITE)),
            praia=wears(*swim((98, 44, 120), edge=(236, 226, 240)), flipflops((98, 44, 120), insole=LILAC)))),
    "rio-gabriela": dict(
        name="Gabriela", job="university student", code="M10", sex="female", old=False, build="average", base="dona-rosa",
        tone="fair-rosy", eyes="honey", brows=dict(thick=0.92, arch=1.0, colour=(46, 31, 24)),
        scalp=dict(line="soft", colour=(46, 31, 24)), freckles=24,
        hair=dict(style="curls", colour=(88, 56, 38), long=20, lift=1.05, streaks=0.3,
                  streak_colours=(((96, 62, 42), (196, 142, 84)), ((92, 60, 40), (176, 124, 74))), pitch=6.0, turn=0.8, points=30, thick=0.94, apart=2.2,
                  locks=48),
        worn=dict(glasses=dict(shape="round", colour=(150, 58, 52))),
        looks=dict(
            trabalho=wears(tee((40, 110, 100), trim=CREAM, front="letras"), jeans("light"), sneakers((200, 60, 60), detail=(50, 50, 58))),
            casa=wears(tee(stripes((WHITE, 7), (CORAL, 5), repeat=0.062, level=True)), shorts((120, 40, 60)), sneakers(WHITE, detail=CORAL)),
            praia=wears(*swim(chintz((244, 130, 166), (250, 240, 230), (250, 240, 230), (248, 196, 60), repeat=0.06, seed=12)),
                        flipflops(PINK, insole=WHITE)))),
    "rio-sofia": dict(
        name="Sofia", job="pupil", code="M11", sex="female", old=False, build="average", base="mariana",
        tone="fair", eyes="light-brown", brows=dict(thick=0.92, arch=1.0, colour=(50, 34, 26)),
        scalp=dict(line="soft", colour=(50, 34, 26)), freckles=18,
        hair=dict(style="waves", colour=(84, 55, 38), tip=(142, 98, 64), long=27, parting=1.4, lift=0.65),
        looks=dict(
            trabalho=wears(tee(stripes((WHITE, 6), ((40, 80, 140), 4.5), repeat=0.0505, level=True)), jeans("blue"),
                           sneakers((214, 70, 70), detail=(60, 62, 70))),
            casa=wears(dress(slivers((236, 240, 240), (50, 110, 170), (110, 170, 200), (40, 80, 140), repeat=0.15, seed=14)), shoes=sandals((50, 110, 170))),
            praia=wears(*swim((40, 176, 170), edge=WHITE), flipflops(TEAL, insole=WHITE)))),
    "rio-marta": dict(
        name="Marta", job="neighbour", code="M12", sex="female", old=True, build="old", base="dona-marta",
        tone="fair-rosy", eyes="brown", brows=dict(thick=0.95, arch=1.05, colour=(176, 170, 164)),
        scalp=dict(line="soft", strength=0.55, colour=(206, 200, 194)), wrinkles=0.85, blush=0.7,
        hair=dict(style="afro", colour=(194, 189, 183), tall=2.3, clump=1.15),
        worn=dict(glasses=dict(shape="round", colour=(176, 130, 60)), studs=dict(colour=(248, 244, 236))),
        looks=dict(
            trabalho=wears(tee(chintz((196, 170, 214), (250, 244, 238), (150, 90, 160), (250, 244, 238), repeat=0.09, seed=15, scale=0.8), trim=(150, 90, 160), cuff=0.009),
                           jeans("sand"), sneakers((236, 232, 224), detail=(170, 150, 190))),
            casa=wears(dress(chintz((60, 110, 170), (250, 244, 236), (250, 210, 90), (250, 244, 236), repeat=0.1, seed=16)), shoes=sandals((90, 60, 50))),
            praia=wears(tee((250, 244, 226), front="vovo-da-praia"), shorts(TEAL, side=WHITE), sneakers(WHITE, detail=TEAL)))),
    "rio-rosa": dict(
        name="Rosa", job="florist", code="M13", sex="female", old=False, build="full", base="lia",
        tone="dark", eyes="brown", brows=dict(thick=0.95, arch=1.1, colour=INK),
        scalp=dict(line="soft", colour=INK), wrinkles=0.15,
        hair=dict(style="turban", colour=(206, 34, 56), flowers=((252, 238, 226), (250, 190, 50), (246, 130, 170))),
        worn=dict(hoops=dict(size=1.7, colour=GOLD)),
        looks=dict(
            trabalho=wears(tee((34, 112, 70), trim=PINK, front="floricultura"), jeans("dark"), sneakers(PINK, detail=(40, 70, 50))),
            casa=wears(dress(chintz((206, 34, 56), (252, 238, 226), (250, 190, 50), (246, 130, 170), repeat=0.1, seed=1)), shoes=sandals((206, 34, 56))),
            praia=wears(*swim(slivers((16, 84, 70), (90, 170, 90), YELLOW, (40, 140, 110), repeat=0.13, seed=17)), flipflops(GREEN, insole=PINK)))),
    "rio-yasmin": dict(
        name="Yasmin", job="walks dogs", code="M14", sex="female", old=False, build="average", base="sandra",
        tone="light-brown", eyes="honey", brows=dict(thick=0.92, arch=1.05, colour=(38, 27, 22)),
        scalp=dict(line="soft", colour=(38, 27, 22)), freckles=16,
        hair=dict(style="curls", colour=(72, 47, 34), long=23, lift=1.3, streaks=0.35,
                  streak_colours=(((80, 52, 37), (190, 134, 78)), ((78, 50, 36), (166, 112, 66))), pitch=6.5, turn=0.88, points=32, thick=1.0, apart=2.25,
                  locks=47),
        worn=dict(hoops=dict(size=1.2, colour=GOLD)),
        looks=dict(
            trabalho=wears(tee((160, 120, 206), trim=YELLOW, front="aumigos"), shorts((50, 48, 62), side=(160, 120, 206)),
                           sneakers(YELLOW, detail=(90, 60, 130))),
            casa=wears(tee((250, 226, 130), front="sol-e-mar"), jeans("white"), sneakers(ORANGE, detail=(90, 90, 96))),
            praia=wears(*swim(tiedye(PINK, ORANGE, YELLOW, PINK, repeat=0.08, seed=11)), flipflops(PINK, insole=ORANGE)))),
    "rio-jaqueline": dict(
        name="Jaqueline", job="lifeguard", code="M15", sex="female", old=False, build="athletic", base="claudia",
        tone="deep", eyes="dark", brows=dict(thick=0.95, arch=1.05, colour=INK),
        scalp=dict(line="soft", strength=0.9, colour=INK),
        hair=dict(style="cornrows", colour=JET, locks=11, ends=0, bun=2.9), worn=dict(studs=dict(colour=GOLD)),
        looks=dict(
            trabalho=wears(tee((206, 26, 34), trim=YELLOW, front="guarda-vidas", back="salva-mar"), shorts((206, 26, 34), side=YELLOW),
                           sneakers(YELLOW, detail=(206, 26, 34))),
            casa=wears(dress((230, 160, 40)), shoes=sandals((150, 86, 40))),
            praia=wears(*swim((206, 26, 34), edge=YELLOW), flipflops(RED, insole=YELLOW)))),
    "rio-katia": dict(
        name="Kátia", job="manicurist", code="M16", sex="female", old=False, build="heavy", base="dona-rosa",
        tone="golden-brown", eyes="brown", brows=dict(thick=0.95, arch=1.15, colour=(36, 26, 22)),
        scalp=dict(line="soft", colour=(36, 26, 22)), blush=0.7,
        hair=dict(style="curls", colour=(66, 45, 34), long=18, lift=1.15, streaks=0.55,
                  streak_colours=(((104, 70, 44), (224, 176, 106)), ((92, 62, 42), (206, 156, 92))), pitch=6.1, turn=0.84, points=28, thick=0.97, apart=2.25,
                  locks=48),
        worn=dict(hoops=dict(size=1.8, colour=GOLD)),
        looks=dict(
            trabalho=wears(tee((230, 40, 120), trim=WHITE, front="studio-katia"), jeans("black"), sneakers((230, 40, 120), detail=BLACK)),
            casa=wears(tee(leopard(repeat=0.13), trim=BLACK), denim_shorts("black"), flipflops((222, 170, 104), insole=BLACK)),
            praia=wears(*swim(leopard(repeat=0.075), edge=BLACK), flipflops(BLACK, insole=(222, 170, 104))))),
    "rio-luana": dict(
        name="Luana", job="courier", code="M17", sex="female", old=False, build="average", base="bia",
        tone="brown", eyes="brown", brows=dict(thick=0.92, arch=1.05, colour=INK),
        scalp=dict(line="soft", colour=INK),
        hair=dict(style="box_braids", colour=JET, long=33, thick=0.46, locks=100, apart=1.75, way="back", streaks=0.42,
                  streak_colours=(((52, 38, 34), (190, 64, 150)), ((52, 38, 34), (120, 70, 190)))),
        worn=dict(hoops=dict(size=1.2, colour=GOLD)),
        looks=dict(
            trabalho=wears(tee(YELLOW, trim=BLACK, sleeves=BLACK, front="entrega-ja", back="entrega-costas"), shorts(BLACK, side=YELLOW),
                           sneakers((190, 64, 150), detail=BLACK),
                           hair=dict(style="box_braids", colour=JET, long=30, thick=0.46, locks=100, apart=1.75, way="back", under=160.8, rise=0.05,
                                     streaks=0.42, streak_colours=(((52, 38, 34), (190, 64, 150)), ((52, 38, 34), (120, 70, 190)))),
                           worn=dict(cap=dict(colour=YELLOW, button=(30, 30, 34)))),
            casa=wears(tee(BLACK, trim=(240, 80, 180), front="funk"), denim_shorts("blue"), flipflops((240, 80, 180), insole=BLACK)),
            praia=wears(*swim(LIME, edge=(240, 80, 180)), flipflops((240, 80, 180), insole=LIME)))),
    "rio-thais": dict(
        name="Thaís", job="runner", code="M18", sex="female", old=False, build="athletic", base="lucia",
        tone="fair-rosy", eyes="light-brown", brows=dict(thick=0.92, arch=1.0, colour=(74, 48, 34)),
        scalp=dict(line="soft", colour=(74, 48, 34)), freckles=34,
        hair=dict(style="ponytail", colour=(98, 64, 43), tip=(150, 104, 66), long=26, tie=(236, 84, 96), groove=0.0, lines=40, line_depth=0.3),
        looks=dict(
            trabalho=wears(tee((40, 176, 170), trim=WHITE, front="corre-rio"), shorts((40, 44, 60), side=(40, 176, 170)),
                           sneakers((236, 84, 96), detail=(40, 44, 60))),
            casa=wears(tee((170, 176, 184), front="aterro"), jeans("blue"), sneakers(TEAL, detail=(80, 84, 92))),
            praia=wears(*swim(stripes(((30, 80, 160), 1), (WHITE, 1), repeat=0.022)), flipflops((30, 80, 160), insole=WHITE)))),
}


LOOKS = ("trabalho", "casa", "praia")


# What is true of somebody of whom nobody said it.
# The same people told in words, as one tells somebody about a person: how old they are, and what they look like in the words of `core/toon/describe.py`. No measure of anybody is in here.
# `parle-<name>-<look>` is who comes of it: the standard woman or man (START) in that form, with the name, the skin, the hair and the clothes of the table above.
WORDS = {
    "rafael": (33, "long trunk, broad shoulders, long face, strong jaw, long nose, full lips"),
    "bruno": (22, "athletic, narrow shoulders, slim waist, oval face, short chin, soft jaw, eyes set wide, small nose, snub nose, a little thin lips, a little wide mouth"),
    "thiago": (36, "long trunk, strong, broad shoulders, square face, high cheekbones, broad nose, full lips, broad chin"),
    "diego": (21, "slim, a little narrow shoulders, thin legs, round face, short chin, a little broad nose, round nose, full lips"),
    "marcos": (38, "long trunk, broad shoulders, a little full, oval face, broad nose, a little full cheeks"),
    "lucas": (24, "tall, athletic, narrow shoulders, a little small head, long face, soft jaw, a little round nose, a little wide mouth"),
    "pedro": (29, "tall, slim, a little narrow shoulders, oval face, broad nose, flat nose, full lips, wide mouth"),
    "gabriel": (26, "slim, narrow shoulders, oval face, broad nose, very full lips"),
    "carlos": (31, "long trunk, broad shoulders, square face, broad face, long nose, a little thin lips, a little narrow eyes, low brows"),
    "joao": (27, "long trunk, athletic, a little broad shoulders, long face, high cheekbones, broad nose, full lips, pointed chin"),
    "rafa": (28, "long trunk, broad shoulders, long face, narrow face, long chin, thin nose, thin lips"),
    "manoel": (68, "a little long trunk, short, stout, very round belly, very thick legs, short neck, very large head, round face, very full cheeks, short chin, double chin, short nose, round nose, thin lips"),
    "jorge": (66, "a little long trunk, a little round belly, thick arms, very thick legs, a little large head, a little long face, high forehead, full cheeks, round nose, large ears"),
    "tiao": (52, "stout, very round belly, short neck, thick neck, thick arms, thick legs, round face, broad face, full cheeks, double chin, broad nose, round nose, small eyes, low brows"),
    "nelson": (70, "full, broad shoulders, round belly, round face, full cheeks, broad nose, round nose, a little narrow eyes, stern mouth"),
    "ze": (41, "tall, very thin, small head, long face, very narrow face, hollow cheeks, long nose, long chin, thin lips, very large ears"),
    "beto": (45, "a little long trunk, strong, deep chest, a little round belly, a little thick legs, square face, broad nose, a little full lips"),
    "roberto": (48, "a little long trunk, broad shoulders, full, round belly, round face, full cheeks, a little double chin, broad nose, stern mouth"),
    "heitor": (23, "a little long trunk, tall, slim, long neck, a little small head, narrow face, high cheekbones, small nose, full lips, pointed chin"),
    "andre": (30, "a little long trunk, a little broad shoulders, oval face, short nose, very short chin, a little strong jaw"),
    "wellington": (28, "long trunk, very athletic, broad shoulders, long face, hollow cheeks, high cheekbones, strong jaw, broad nose, full lips"),
    "valdir": (50, "a little long trunk, a little broad shoulders, stout, round belly, broad face, square face, full cheeks, long chin, a little large nose"),
    "robson": (35, "a little long trunk, strong, square face, very short chin, a little broad nose, full lips, a little large ears"),
    "edson": (47, "a little long trunk, athletic, a little thin legs, long face, hollow cheeks, long nose, marked brow bone, deep-set eyes"),
    "kaua": (17, "very thin, long neck, thin arms, thin legs, oval face, very short chin, narrow face, soft jaw, small nose, a little large ears"),
    "ana": (32, "tall, slim, long legs, a little narrow shoulders, very short arms, very small head, oval face, high cheekbones, slanted eyes, a little broad nose, full lips"),
    "beatriz": (25, "a little long trunk, large head, heart-shaped face, a little full cheeks, small nose, round nose, small mouth, large eyes"),
    "juliana": (34, "slim, slim waist, a little narrow shoulders, short arms, small head, oval face, high cheekbones, pointed chin, broad nose, full lips, slanted eyes"),
    "camila": (22, "a little long trunk, slim, athletic, large head, oval face, short nose, snub nose, large eyes, a little full lips"),
    "larissa": (20, "short, short arms, small bust, broad hips, thick legs, slim waist, round face, very full cheeks, short chin, small nose, round nose, full lips, a little smiling mouth"),
    "fernanda": (27, "a little long trunk, athletic, a little broad shoulders, narrow hips, small bust, large head, oval face, a little strong jaw, short nose"),
    "mariana": (35, "slim, a little narrow shoulders, short arms, a little small head, narrow face, high cheekbones, long chin, pointed chin, thin nose, long nose, slanted eyes"),
    "patricia": (24, "a little long trunk, slim, small bust, long neck, large head, narrow face, high cheekbones, a little broad nose, full lips, soft jaw"),
    "renata": (37, "a little long trunk, oval face, soft jaw, broad nose, very full lips, a little full cheeks"),
    "gabriela": (21, "short arms, oval face, soft jaw, a little full cheeks, small nose, large eyes"),
    "sofia": (19, "slim, narrow shoulders, short arms, heart-shaped face, small nose, thin nose, small mouth"),
    "marta": (72, "short, a little full, sloping shoulders, a little large bust, large head, round face, full cheeks, small nose, thin lips, smiling mouth"),
    "rosa": (44, "broad hips, thick arms, long neck, long face, full cheeks, broad nose, full lips"),
    "yasmin": (23, "a little full, a little narrow shoulders, short arms, round face, short nose, wide mouth, a little smiling mouth"),
    "jaqueline": (29, "tall, very athletic, narrow hips, small head, long face, long chin, strong jaw, high cheekbones, broad nose, full lips"),
    "katia": (42, "stout, narrow shoulders, very short arms, a little large bust, broad hips, thick arms, round face, broad face, full cheeks, a little double chin, round nose, full lips, smiling mouth"),
    "luana": (22, "a little long trunk, slim, thin legs, large head, oval face, broad nose, full lips, eyes set wide"),
    "thais": (26, "athletic, slim, small bust, thin legs, long face, narrow face, hollow cheeks, pointed chin, thin nose, snub nose"),
}
# How their clothes are cut on our own figures, where that is not as the kind has it (`toon_tops.TOPS`, `toon_legs.LEGS`): by person, look and garment.
CUTS = {
    "rafael": {"trabalho": {"top": dict(closes=0.75, buttons=((0.71, 0.001), (0.38, 0.001)), gap=((0.75, -0.008), (0.36, -0.008), (0.0, 0.010)), elbows=1.25)}},
    **{name: {"trabalho": {"bottom": dict(bow="over", tails=0.040)}} for name in ("yasmin", "thais")},
    "tiao": {"trabalho": {"top": dict(round=(0.0075, 0.0420, 1.8, 0.0110), falls=(0.006, 0.014, 1.0), tail=(0.014, 2)), "bottom": dict(over_knee=0.112)}},
    "marta": {"trabalho": {"top": dict(swing=((0.012, 0.012, 0.026), 0.012, -0.035, 0.012))}},
}
# What is so on all of ours, by the kind of a garment: cloth one sees the thickness of at hem and sleeve, a broader band, sleeves that stand off the arm a little.
# And its neck hole right at the foot of the neck, close round it, with a narrow flat band.
OURS = {"tee": dict(thick=0.0050, folded=0.020, band=0.016, round=(0.0065, 0.0290, 2.1, 0.0100), flat=0.80)}
# What else is said of one of our own and not of the one in the table: the words of an entry, laid over it. `arms_out`: how many degrees the arms may hang farther out over a belly.
# Of several of them: how shaved sides go over from bare to dark (centimetres of the common head, as `painted` takes them), close coils as small flat curls, and white coils without dark furrows.
SHAVED, CLOSE_COILS, WHITE_COILS = (0.9, 7.2), dict(sheen=0.6, lumps=True, curled=1.05, grid=36), dict(colour=(128, 127, 126), tip=(224, 222, 218), tip_from=0.30, clump=0.80, deep=0.95, curled=1.05, lumps=True, grid=38)
# Small curls in the place of lumps, that go over softly into the shaved side.
CURLED = dict(lumps=True, sheen=0.35, grid=34, curled=1.0, melts=4.5, deep=1.0)
# Loose curls to the chin and longer: slim ones that wind and end in a point, long waves that fall back from the face, a clean dark line at the forehead.
LOOSE_CURLS = dict(sweep=0.12, wave=0.80, swing=0.125, fore=False, arc=0.90, band=0.138, rise=0.13, loops=0.17, bent=2.4, fuller=0.19, beside=0.50, on_top=56, top_apart=0.185, tips_long=0.62, pointed=True, tips_up=0.10, row_in=0.05, along_edge=0.27, sides=1.25, mass=1.50, under_top=20)
# Big curls cut short: a thick cap of small single ones with light tips, that ends at the lobe.
SHORT_CURLS = dict(cap_of=0.60, crest=0.44, off=0.33, locks=130, close=0.21, breadth=0.11, bend=0.36, tip_from=0.10)
OWN = {"larissa": {"scalp": dict(line="tight", colour=(50, 32, 24)), "hair": dict(colour=(50, 32, 24), at=((-5.6, 5.4, 167.3), (5.8, 5.4, 167.3)), size=3.55, clump=1.0, grid=15, shell=20, lines=58, groove=0.12, line_depth=0.75)},
       "rafael": {"scalp": dict(line="cut"), "hair": dict(tall=1.55, clump=1.0, cut=161.0, hang=0.10, edge=0.05, colour=(58, 34, 22), **CURLED)},
       "lucas": {"scalp": dict(line="cut, 0.06 lower"), "hair": dict(box=0.05, hang=0.10, clump=1.0, colour=(52, 31, 20), tip=(106, 69, 41), by_height=(160.5, 167.0), fringe=0.35, **CURLED)}, "beto": {"scalp": dict(line="cut, 0.07 lower", colour=(82, 74, 69)), "hair": dict(hang=0.12, clump=1.0, **{**CURLED, "sheen": 1.0}, by_height=(160.5, 166.0), colour=(66, 57, 51), tip=(112, 102, 93))},
       "heitor": {"scalp": dict(line="cut, 0.05 lower"), "hair": dict(box=0.05, hang=0.14, clump=1.0, colour=(46, 30, 22), **CURLED)}, "andre": {"scalp": dict(line="faded, 0.05 higher"), "hair": dict(box=0.17, hang=0.14, clump=1.0, colour=(66, 38, 24), tip=(106, 68, 41), fringe=0.35, **CURLED)},
       "kaua": {"scalp": dict(line="cut"), "hair": dict(style="top", tall=1.5, clump=0.8, cut=161.0, fringe=0.3, hang=0.12, colour=(45, 29, 21), **CURLED)}, "marcos": {"scalp": dict(line="straight"), "hair": dict(tall=3.4, clump=1.25, rises=0.60, close=1.2, colour=(42, 27, 19), sheen=0.35, lumps=True, curled=1.0, grid=30)},
       # White coils only on top; under the height of the brows the side is shaved close, a flat grey on the skin.
       "jorge": {"scalp": dict(line="silver", strength=0.97, colour=(186, 182, 178)), "hair": dict(cut=160.8, **{**WHITE_COILS, "colour": (108, 106, 105), "tip": (190, 186, 182)})}, "nelson": {"scalp": dict(line="silver", strength=0.97, colour=(194, 190, 186)), "hair": dict(cut=160.8, **{**WHITE_COILS, "colour": (116, 114, 113), "tip": (204, 200, 196)})},
       "marta": {"scalp": dict(line="trim, 0.09 lower"), "hair": dict(clump=1.0, tall=2.2, close=1.30, lumps=True, curled=1.10, grid=36)}, "renata": {"scalp": dict(line="round"), "hair": dict(tall=4.75, lumps=True, clump=1.35, rises=0.60, close=1.2, colour=(38, 26, 20), sheen=0.35, curled=1.0, grid=32)},
       "thiago": {"scalp": dict(line="cut"), "hair": dict(tall=0.55, clump=0.86, colour=(46, 31, 25), **CLOSE_COILS)}, "wellington": {"scalp": dict(line="cut"), "hair": dict(tall=0.45, clump=0.84, colour=(46, 31, 25), **CLOSE_COILS)},
       "diego": {"scalp": dict(line="cut, 0.04 lower"), "hair": dict(filled_from=0.1, clump=0.90, grid=38, curled=1.05, lumps=True, colour=(182, 122, 68), tip=(226, 192, 140))}, "patricia": {"scalp": dict(line="level"), "hair": dict(clump=0.92, grid=38, curled=1.05, lumps=True, colour=(186, 138, 68), tip=(224, 182, 104))},
       "roberto": {"scalp": dict(line="faded, 0.07 higher"), "hair": dict(colour=(48, 32, 26), **CLOSE_COILS)},
       "ana": {"scalp": dict(line="round"), "hair": dict(colour=(50, 34, 27), bare=-0.70, behind=7, trail=0.35)}, "luana": {"scalp": dict(line="round"), "hair": dict(behind=9, trail=0.35, streaks=0.17, streak_colours=(((168, 56, 134), (206, 78, 164)), ((112, 66, 178), (142, 92, 212))))},
       "beatriz": {"scalp": dict(line="parted"), "hair": dict(hem_at=2.5, off=0.36, back=0.24, spread=0.15, far=1.60, swing=0.092, dome=0.36, arch=0.04, falls=0.85, fan=0.7, flat=0.6)}, "camila": {"scalp": dict(line="parted"), "hair": dict(hem_at=2.5, off=0.36, back=0.24, spread=0.15, far=1.60, swing=0.092, dome=0.36, arch=0.04, falls=0.85, fan=0.7, flat=0.6, seed=12)}, "sofia": {"scalp": dict(line="parted"), "hair": dict(hem_at=2.5, off=0.36, back=0.24, spread=0.15, far=1.60, swing=0.092, dome=0.36, arch=0.04, falls=0.85, fan=0.7, flat=0.6, seed=13)},
       "fernanda": {"scalp": dict(line="parted open"), "hair": dict(colour=(47, 31, 25), hem_at=1.0, spread=0.10, off=0.36, back=0.32, swing=0.100, wave=0.76, far=1.62, near=1.42, bare=0.15, flick=0.10, steps=34, dome=0.36, arch=0.04, falls=0.85, fan=0.7, flat=0.6)},
       "pedro": {"slim_hat": True, "scalp": dict(line="cut")}, "joao": {"scalp": dict(line="cut, 0.05 lower")}, "gabriel": {"scalp": dict(line="straight")}, "jaqueline": {"scalp": dict(line="round")}, "thais": {"scalp": dict(line="round"), "hair": dict(drawn=0.26, plump=1.6, tail_locks=22, lock=1.12)},
       "rafa": {"hair": dict(higher=0.10, comb=0.18, full_sides=0.55, colour=(72, 47, 31), tip=(100, 67, 44))}, "ze": {"hair": dict(higher=0.10, comb=0.18)}, "manoel": {"hair": dict(higher=0.10, full_sides=0.65, comb=0.22)}, "carlos": {"hair": dict(strands_behind=0.42, waved=0.8, up=0.45, lift=0.8, colour=(46, 31, 25))}, "valdir": {"hair": dict(strands_behind=0.42, waved=0.8, up=0.1, goal=(10.5, 4.5, 149.5), colour=(48, 32, 26))},
       # The big curls: which whole locks are light, by places on the common head (`toon_hair_rio.lit`).
       "juliana": {"scalp": dict(line="capped"), "hair": dict(colour=(54, 35, 26), tip=(74, 48, 34), ribs=120, low=-0.75, uneven=0.40, out=1.85, over=0.34, **LOOSE_CURLS)},
       "yasmin": {"scalp": dict(line="capped"), "hair": dict(colour=(66, 41, 28), ribs=118, low=-1.30, out=2.00, over=0.39, **LOOSE_CURLS, uneven=0.65, streak_colours=(((76, 47, 31), (160, 106, 60)), ((72, 45, 30), (150, 99, 56))), lights=0.20, lights_beside=(0, 3, 6), lights_over=(5,), lights_on_top=4)},
       "katia": {"scalp": dict(line="capped, 0.10 lower"), "hair": dict(colour=(62, 40, 28), streak_colours=(((76, 49, 33), (208, 158, 94)), ((72, 47, 32), (198, 148, 86))), ribs=120, low=-1.05, out=1.88, over=0.44, **{**LOOSE_CURLS, "fuller": 0.27, "on_top": 68, "top_apart": 0.168, "under_top": 36}, uneven=0.60, lights=0.20, lights_beside=(1, 4, 6, 8), lights_at_face=(0, 2), lights_over=(1, 3, 5, 7), lights_on_top=14, lights_back=1.5)},
       "gabriela": {"scalp": dict(line="capped"), "worn": dict(glasses=dict(shape="round", colour=(196, 46, 44))),
                    "hair": dict(colour=(88, 54, 35), streak_colours=(((100, 62, 39), (172, 120, 70)), ((96, 59, 37), (162, 112, 64))), ribs=120, low=-1.0, out=1.98, over=0.37, **LOOSE_CURLS, uneven=0.60, lights=0.20, lights_beside=(1, 4), lights_over=(5,), lights_on_top=4)},
       "mariana": {"scalp": dict(line="capped, 0.10 higher"), "hair": dict(colour=(80, 51, 32), tip=(122, 82, 50), mixed=True, ribs=105, low=-0.78, uneven=0.45, out=1.68, over=0.34, **{**LOOSE_CURLS, "beside": 0.44})},
       "bruno": {"scalp": dict(line="capped, 0.10 lower"), "hair": dict(colour=(146, 100, 55), tip=(166, 118, 67), ribs=120, low=-0.56, out=1.62, beside=0.34, over=0.30, arc=0.62, on_top=58, top_apart=0.175, on_edge=0.21, band=0.125, tips_out=0.12, rise=0.15, loops=0.22, bent=0.8, wave=0.46, swing=0.060, cap=0.08, cap_colour=0.86, fore=False, dark_edge=True, per_row=8,
                 rows=((1.00, 0.50, 1.0, 60), (0.70, 0.50, 1.0, 66), (0.40, 0.48, 0.97, 74), (0.10, 0.46, 0.92, 90), (-0.18, 0.40, 0.82, 102)), lights=0.62, streak_colours=(((178, 132, 74), (232, 192, 118)), ((168, 122, 68), (222, 180, 106))))},
       # (Nothing to say of these two, and nothing to be told them by the kind of their hair.)
       "robson": {}, "rosa": {},
       "edson": {"scalp": dict(line="bow"), "hair": dict(colour=(60, 40, 28), tip=(156, 108, 60), **{**SHORT_CURLS, "crest": 0.34})}, "tiao": {"arms_out": 8.0}}
# What of somebody's figure is told by hand and not by the words (`toon_words.figure_of`). Her head goes down less between her shoulders: they stood square beside it, and the collar far under the chin.
FIGURE = {"katia": dict(sink=0.28)}
# Whose dress has short sleeves; that of the others is tied at the neck.
SLEEVED = ("marta", "rosa", "jaqueline")
START = {"female": "mulher", "male": "homem"}
# What the table above says of somebody because of the file or the measures they were made by, and of a garment because of one figure: the cut decides that now.
BY_MEASURE, BY_FIGURE = {"build", "base", "old", "looks"}, {"hem_at", "under_hips", "longer"}

SILENT = {"beard": None, "scalp": None, "wrinkles": 0.0, "freckles": 0, "blush": 0.5, "worn": {}}


def person(name):
    """The entry of `rio-<name>-<look>` with the look laid over it, and `look`, `outfit` and `person` (`rio-<name>`), or of `parle-<name>-<look>` (`in_words`); None for who is neither. Also of a person of the editor, by the path
    of their file (`of_file`)."""
    if name.endswith(".json"):
        return of_file(name)
    who, _, look = name.rpartition("-")
    if name.startswith("parle-"):
        return in_words(who.removeprefix("parle-"), look)
    if not name.startswith("rio-"):
        return None
    if who not in PEOPLE or look not in LOOKS:
        raise KeyError(f"{name}: a person of Rio is one of {', '.join(PEOPLE)}, with -{', -'.join(LOOKS)} after it")
    return {**SILENT, **PEOPLE[who], **PEOPLE[who]["looks"][look], "person": who, "look": look}


def in_words(who, look):
    """The entry of `parle-<who>-<look>`: the words of the table that are the owner's own ideas, and for the figure the sliders that `describe` makes of WORDS."""
    import toon_new

    toon_new.known(who)                                   # one of the new people is laid into the tables here
    # (What is worn beside the three looks of the table is made by the wardrobe, which reads this table itself.)
    import toon_wardrobe

    if "_" in look:
        # What is worn in another city, `paris_cafe`.
        import toon_cities as wardrobe
        known = tuple(wardrobe.SITUATIONS)
    else:
        wardrobe, known = toon_wardrobe, (*LOOKS, *toon_wardrobe.MORE_LOOKS)
    if who not in WORDS or look not in known:
        raise KeyError(f"parle-{who}-{look}: a person told in words is one of {', '.join(WORDS)}, with -{', -'.join(known)} after it")
    plain = lambda told: {word: plain(value) for word, value in told.items() if word not in BY_FIGURE} if isinstance(told, dict) else told
    one, (years, form) = PEOPLE["rio-" + who], WORDS[who]
    said = plain({word: value for word, value in {**one, **wardrobe.look_of(who, look)}.items() if word not in BY_MEASURE})
    if years < 18 and look in LOOKS and "top" not in said["outfit"]:
        # Who is no grown-up keeps the T-shirt of home on, on the beach too.
        said["outfit"] = {"top": plain(one["looks"]["casa"]["outfit"]["top"]), **said["outfit"]}
    import toon_words

    of_all, by_hand = toon_words.worn_by(one["sex"], form), CUTS.get(who, {}).get(look, {})
    said["outfit"] = toon_words.fallen(toon_words.swim_of(said["outfit"]))
    # (A dress of the wardrobe stays one; that of the three looks is a T-shirt and shorts.)
    said["outfit"] = toon_words.home_of(said["outfit"], years) if look in LOOKS and not said.pop("in_dresses", False) else toon_words.home_dress(said["outfit"], sleeved=who in SLEEVED)
    for word, garment in said["outfit"].items():
        firm = garment.pop("firm", {})
        if garment.pop("swim", None) or garment.pop("whole", None):
            continue
        cut = {**OURS.get(garment["kind"], {}), **toon_words.cut_of(one["sex"], garment["kind"], form), **by_hand.get(word, {}), **(garment.get("cut", {}) if garment["kind"] == "shorts" else {}), **firm}
        said["outfit"] = {**said["outfit"], word: {**garment, "cut": {**garment.get("cut", {}), **cut}}} if cut else said["outfit"]
    said["outfit"] = toon_words.modelled(who, look, said["outfit"])
    line = (said.get("scalp") or {}).get("line")
    if line not in ("soft", "straight"):
        of_all.pop("scalp")
    if line == "receding":
        of_all["scalp"] = dict(line="high")
    if said["hair"]["style"] == "short":
        of_all["scalp"] = dict(line="combed high" if line == "receding" else "combed")
    said["hair"] = toon_words.hair_of(said["hair"])
    if "hat" in said.get("worn", {}) and "under" in said["hair"]:
        # Under a hat that sits on the edge of the hair, all is pressed flat: only what is under the brim shows.
        said["hair"].update(under=159.6, lift=0.30, push=0.55)
    said["worn"] = {thing: {**how, **toon_words.WORN.get(thing, {})} for thing, how in said.get("worn", {}).items()}
    if (said.get("scalp") or {}).get("colour"):
        said["scalp"] = {**said["scalp"], "colour": tuple(max(part, least) for part, least in zip(said["scalp"]["colour"], toon_words.LEAST_SCALP))}
    if (said.get("scalp") or {}).get("fade"):
        said["scalp"] = {**said["scalp"], "fade": tuple(round(high + more, 2) for high, more in zip(said["scalp"]["fade"], toon_words.FADES))}
    of_own = dict(OWN[who] if who in OWN else by_the_hair(one["sex"], years, said["hair"]))
    if of_own.pop("slim_hat", None) and "hat" in said["worn"]:
        of_own["worn"] = {"hat": {**said["worn"]["hat"], "slim": True, "tall": 0.98}}
    for word, more in [*of_all.items(), *of_own.items()]:
        said[word] = {**(said.get(word) or {}), **more} if isinstance(more, dict) else more
    if one["sex"] == "male" and said["hair"]["style"] != "short" and ((said.get("scalp") or {}).get("fade") or ((said.get("scalp") or {}).get("line") or "").startswith("silver")):
        # All shaved sides go over alike: dark from a third of a gap between the eyes over the ear, down to a day's growth beside it.
        said["scalp"] = {**said["scalp"], "fade": SHAVED}
    return {**SILENT, **said, "old": False, "build": "average", "base": START[one["sex"]], "start": START[one["sex"]], "years": years, "form": form, "shape": describe().shape_of(form, years),
            "person": "parle-" + who, "look": look}


def by_the_hair(sex, years, hair):
    """What `OWN` says of the hair of those of the table, for somebody who does not stand there: by the kind of hair and how long it is."""
    kind, long, silver = hair["style"], hair.get("long", 0), min(hair.get("colour") or (0,)) > 120
    hers = sex == "female"
    if kind == "waves":
        fall = dict(hem_at=2.5, off=0.36, back=0.24, spread=0.15, far=1.60, swing=0.092, dome=0.36, arch=0.04, falls=0.85, fan=0.7, flat=0.6) if long > 20 else dict(
            hem_at=1.0, off=0.36, back=0.32, spread=0.10, far=1.62, near=1.42, swing=0.100, wave=0.76, bare=0.15, flick=0.10, steps=34, dome=0.36, arch=0.04, falls=0.85, fan=0.7, flat=0.6)
        return {"scalp": dict(line="parted" if long > 20 else "parted open"), "hair": fall}
    if kind == "curls" and long < 10:
        return {"scalp": dict(line="bow"), "hair": dict(SHORT_CURLS)}
    if kind == "curls":
        # The longer, the deeper it hangs and the farther it stands out. (Whole rows, of heads that were looked at: with other numbers of `ribs` other locks stand up, and one of them like a handle.)
        ribs, low, uneven, out, over = min(((abs(long - much), row) for much, row in ((14, (105, -0.78, 0.45, 1.68, 0.34)), (18, (120, -0.75, 0.40, 1.85, 0.34)), (20, (120, -1.00, 0.60, 1.98, 0.37)),
                                                                                (23, (118, -1.30, 0.65, 2.00, 0.39)))))[1]
        return {"scalp": dict(line="capped"), "hair": dict(ribs=ribs, low=low, uneven=uneven, out=out, over=over, **LOOSE_CURLS)}
    if kind == "coils" and (silver or years > 62):
        return {"scalp": dict(line="silver", strength=0.97), "hair": {**{name: value for name, value in WHITE_COILS.items() if name not in ("colour", "tip")}, "cut": 160.8}}
    if kind in ("top", "coils"):
        return {"scalp": dict(line="level" if hers else "cut"), "hair": {**CURLED, "hang": 0.12, "clump": 1.0} if kind == "top" else dict(CLOSE_COILS, clump=0.84)}
    if kind == "afro":
        return {"scalp": dict(line="round" if hers else "straight"), "hair": dict(lumps=True, clump=1.45, rises=0.6, close=1.2, sheen=0.35, curled=1.0, grid=32) if hers else dict(tall=3.4, clump=1.25, rises=0.60, close=1.2, sheen=0.35, lumps=True, curled=1.0, grid=30)}
    if kind == "short":
        return {"hair": dict(higher=0.10, comb=0.18, full_sides=0.55) if hair.get("way") == "back" else dict(waved=0.8, up=0.45 if hair.get("way") == "front" else 0.10)}
    if kind == "puffs":
        return {"scalp": dict(line="tight"), "hair": dict(at=((-5.6, 5.4, 167.3), (5.8, 5.4, 167.3)), size=3.55, clump=1.0, grid=15, shell=20, lines=58, groove=0.12, line_depth=0.75)}
    if kind == "ponytail":
        # (Deep lines between white hair are grey stripes from afar, and white hair that begins high over the forehead is a bathing cap.)
        return {"scalp": dict(line="round, 0.08 lower" if silver else "round"), "hair": dict(groove=0.0, lines=56 if silver else 40, line_depth=0.20 if silver else 0.30)}
    if kind == "dreads":
        return {"scalp": dict(line="straight"), "hair": dict(meets=True) if hair.get("way", "middle") == "middle" else {}}
    line = {"cornrows": "round" if hers else "cut", "box_braids": "round"}.get(kind)
    return {"scalp": dict(line=line)} if line else {}


def describe():
    """`core/toon/describe.py`: beside the folder of the tools, or where TOON_CORE says."""
    import importlib
    import os
    import sys
    from pathlib import Path

    for place in (os.environ.get("TOON_CORE"), Path(__file__).resolve().parents[1]):
        if place and (Path(place) / "core" / "toon" / "describe.py").exists() and str(place) not in sys.path:
            sys.path.insert(0, str(place))
    return importlib.import_module("core.toon.describe")


def of_file(path):
    """The entry of a person made in the editor (`core/toon/person.py`): the file holds the words of this table that were chosen for them, whom they began from (`base`), and what only the
    editor has (`shape`, `makeup`, `tattoos`, `mix`). What it does not say is as it is of that one, and so are the measures of the body and the old file it is made from: `person` stays
    `rio-ana` for whoever began from her, and a body that was kept serves them too as long as they change nothing of it. `look` is the name of the file: pictures and results go by it.
    Who began from a finished person of somebody's own is looked up in the file beside that one (`document`), or beside their own; `begun` tells whom of the table all this comes from."""
    import json

    with open(path, encoding="utf-8") as file:
        words = json.load(file)
    name = path.replace("\\", "/").rpartition("/")[2][:-len(".json")]
    if not isinstance(words, dict) or words.get("kind") != "toon-person":
        raise KeyError(f"{name}.json is no person of the editor")
    path, place = path.replace("\\", "/"), str(words.get("base", "")).replace("\\", "/").removesuffix(".glb")
    begun = place.rpartition("/")[2]
    if begun.startswith("parle-"):
        # Of the new people the entry lies in the folder of the result or over it.
        import toon_new

        here = path.rpartition("/")[0] or "."
        toon_new.known(begun.removeprefix("parle-").rpartition("-")[0], (here, here + "/.."))
    from_whom = person(begun)
    for beside in (f"{place}.json", f"{path.rpartition('/')[0]}/{begun}.json"):
        if from_whom is None and begun and beside != path:
            try:
                from_whom = of_file(beside)
            except OSError:
                pass  # no such file: the next place
    if from_whom is None:
        # Of the cast of before the table says nothing: all there is stands in the document.
        cast = begun.removeprefix("cast-")
        if not cast or not {"sex", "tone", "eyes", "brows", "hair"} <= set(words):
            raise KeyError(f"{name}.json begins from {cast or 'nobody'}: of whom is not of Rio it has to say sex, tone, eyes, brows and hair itself")
        from_whom = {**SILENT, "name": name, "old": False, "build": "average", "outfit": {}, "base": cast, "person": cast}
    # A colour is a key in some of the steps: what is a list in the file is a tuple here.
    if from_whom.get("person", "").startswith("parle-") and "begun" not in from_whom:
        # What the words say of the shape of one of our own is in the body already (`document`): to a file it is no slider.
        from_whom = {word: value for word, value in from_whom.items() if word != "shape"}
        if words.get("shape") == person(begun)["shape"]:
            words = {word: value for word, value in words.items() if word != "shape"}        # a file of before 2026-12-31
    packed = lambda value: {word: packed(one) for word, one in value.items()} if isinstance(value, dict) else tuple(map(packed, value)) if isinstance(value, list) else value
    # The tag of a picture is `person`-`look`, and is taken apart at the last line between them.
    said = {word: value for word, value in words.items() if word not in ("kind", "version", "base", "kept_old")}
    return {"begun": begun, **from_whom, **packed(said), "look": name.replace("-", "_")}


def document(who):
    """An entry as the editor opens a person, the way back from `of_file`: all that is said of them, and as `base` whom of this table they began from, where their measures and their old file
    are looked up. The chain lays it beside the file it makes. The body of one of our own (`parle-...`) is built from the words of `form` (`toon_words`): the same words as sliders (`shape`) are not told
    once more, or the editor lays them over it a second time (a stout man was half as broad again as his file, 2026-12-31)."""
    of_the_chain = {"base", "person", "look", "looks", "code", "begun"} | ({"shape"} if who["person"].startswith("parle-") and "begun" not in who else set())
    said = {word: value for word, value in who.items() if word not in of_the_chain and (word not in SILENT or value != SILENT[word])}
    return {"kind": "toon-person", "version": 1, "base": who.get("begun", f"{who['person']}-{who['look']}"), **said}
