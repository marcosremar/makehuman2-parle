"""
    License information: data/licenses/makehuman_license.txt

    What people wear in Berlin, for `toon_cities`: black in the clubs, long coats between the galleries, denim in Kreuzberg, down in January, and the park in July.
"""
from toon_city import curly, with_on
from toon_city_newyork import OLIVE, RUST, STEEL, long_over
from toon_outer import BELTED
from toon_people import BLACK, checks, dress_shoes, jeans, made, shirt, shorts, sneakers, stripes, tee, trousers, wears
from toon_wardrobe import CHARCOAL, MILK, STONE, apart_from, boots, calm, darker, deep, layer, light, lighter, one_of

SOOT, MUSTARD, PETROL, BRICK = (36, 36, 40), (206, 152, 44), (30, 84, 96), (150, 62, 48)


def clube(p):
    """The clubs: a jacket of black leather over a black polo neck, black jeans, heavy boots."""
    return wears(long_over("leather", (34, 32, 34), one_of(p.who, "polo", (24, 24, 28), (146, 148, 154), (120, 30, 36)), buckle=STEEL), jeans("black"), boots((30, 28, 30)))


def galeria(p):
    """From one gallery to the next: a long dark coat, a jumper with a colour under it, wide trousers."""
    ink = one_of(p.who, "coat", (46, 48, 54), PETROL, (138, 84, 54), (84, 34, 46))
    under = one_of(p.who, "polo", MUSTARD, MILK, BRICK, (170, 176, 180))
    legs = {**trousers(SOOT if light(ink) > 0.20 else (112, 108, 104)), "cut": dict(wider=0.35)}
    return wears(long_over("overcoat", ink, under, button=darker(ink, 0.4), **(dict(cut=BELTED, buckle=darker(ink, 0.3)) if p.her else {})), legs, boots((36, 32, 32)) if p.her else dress_shoes((34, 30, 30)),
                 # (Round black frames, as every other one wears them there who has none of their own.)
                 worn=with_on(p) if "glasses" in with_on(p) else with_on(p, glasses=dict(shape="round", colour=(30, 28, 30), thick=1.35)))


def kreuzberg(p):
    """Kreuzberg in spring: a bomber with dark ribs and a stripe in them of the orange on its back, trousers of black, light shoes."""
    ink = one_of(p.who, "bomber", OLIVE, SOOT, BRICK, PETROL)
    return wears(layer("bomber", ink, dict(closes="zip"), trim=darker(ink, 0.62), rib_stripe=(232, 116, 40), zip=(150, 152, 158), back="berlin-costas"), {**trousers(SOOT if light(ink) > 0.18 else (128, 120, 104)), "cut": dict(wider=0.2)}, sneakers(MILK, detail=ink))


def inverno(p):
    """January: a quilted jacket in a quiet colour with a scarf in a loud one."""
    ink = one_of(p.who, "puffer", SOOT, PETROL, (96, 100, 72), (84, 60, 92))
    scarf = apart_from(ink, one_of(p.who, "scarf", MUSTARD, (190, 60, 48), (212, 206, 194)), MUSTARD, (212, 206, 194))
    return wears(layer("puffer", ink, dict(band=0.010)), jeans("black") if light(ink) > 0.17 else jeans("dark"), boots((44, 38, 36)),
                 worn=with_on(p, scarf=dict(cloth=scarf), **({} if curly(p) else dict(beanie=dict(cloth=scarf)))))


def parque(p):
    """The old airfield in July: a T-shirt with the tower on it, its neck and sleeves edged in the dark colour of the bermudas."""
    ink = one_of(p.who, "tee", MILK, (170, 186, 150), MUSTARD, (176, 200, 196))
    dark = one_of(p.who, "legs", (62, 66, 50), (48, 52, 66))
    return wears(tee(ink, trim=dark, front="berlin-turm"), shorts(dark) if p.her else made("bermudas", dark, {}), sneakers(dark, detail=MILK))


def turm(b, ink, ball):
    """The tower on the square in one piece: a shaft that grows thinner, a ball with its band and its light, the mast; before it the roofs, the dome and the gate with its columns."""
    b.shape([(0.468, 0.62), (0.486, 0.24), (0.514, 0.24), (0.532, 0.62)], ink)
    b.shape([(0.487, 0.20), (0.490, 0.115), (0.4965, 0.0), (0.5035, 0.0), (0.510, 0.115), (0.513, 0.20)], ink)
    b.shape([(0.480, 0.150), (0.520, 0.150), (0.520, 0.164), (0.480, 0.164)], ink)
    b.disc(0.5, 0.222, 0.128, ink)
    b.disc(0.5, 0.222, 0.108, ball)
    b.shape([(0.436, 0.216), (0.564, 0.216), (0.564, 0.232), (0.436, 0.232)], ink)
    b.shape([(0.470, 0.330), (0.530, 0.330), (0.530, 0.342), (0.470, 0.342)], ink)
    roofs = [(0.0, 0.62), (0.0, 0.51), (0.05, 0.51), (0.05, 0.47), (0.12, 0.47), (0.12, 0.53), (0.155, 0.53), (0.155, 0.455), (0.175, 0.435), (0.205, 0.420), (0.217, 0.385), (0.229, 0.420), (0.259, 0.435), (0.279, 0.455), (0.279, 0.53),
             (0.32, 0.53), (0.32, 0.48), (0.39, 0.48), (0.39, 0.54), (0.60, 0.54), (0.60, 0.62)]
    b.shape(roofs, ink)
    # The gate: a beam with what stands on it, six columns, and between them the cloth.
    b.shape([(0.63, 0.455), (0.90, 0.455), (0.90, 0.495), (0.63, 0.495)], ink)
    b.shape([(0.715, 0.455), (0.725, 0.432), (0.805, 0.432), (0.815, 0.455)], ink)
    b.shape([(0.745, 0.432), (0.752, 0.402), (0.778, 0.402), (0.785, 0.432)], ink)
    for column in range(6):
        left = 0.635 + column * 0.0476
        b.shape([(left, 0.495), (left + 0.022, 0.495), (left + 0.022, 0.62), (left, 0.62)], ink)
    b.shape([(0.60, 0.598), (1.0, 0.598), (1.0, 0.62), (0.60, 0.62)], ink)
    b.shape([(0.93, 0.62), (0.93, 0.49), (1.0, 0.49), (1.0, 0.62)], ink)


def feira(p):
    """Sunday at the flea market: a jacket of black or pale denim, wide trousers in a warm colour, a kerchief or a scarf from one of the stalls."""
    pale = not p.her
    jacket = layer("denim_jacket", (136, 160, 186) if pale else (64, 66, 74), button=(190, 186, 176), thread=(222, 206, 176) if pale else (150, 150, 156))
    legs = {**trousers(one_of(p.who, "legs", (132, 74, 48), (96, 94, 62), (168, 134, 84))), "cut": dict(wider=0.30)}
    return wears(jacket, legs, sneakers(MILK, detail=SOOT), worn=with_on(p, scarf=dict(cloth=one_of(p.who, "found", MUSTARD, BRICK, PETROL), small=True)))


CITY = dict(name="berlin", called="Berlim", draped=1.5, simulated=1.0, sculpted=1.0, slack=1.0, looks={
    "clube": dict(of=clube, called="club", formal=1, out=True, warm=1), "galeria": dict(of=galeria, called="gallery", formal=2, out=True, warm=2),
    "kreuzberg": dict(of=kreuzberg, called="street", formal=0, out=True, warm=1), "inverno": dict(of=inverno, called="winter", formal=1, out=True, warm=2),
    "parque": dict(of=parque, called="park", formal=0, out=True, warm=0),
    "feira": dict(of=feira, called="flea market", formal=0, out=True, warm=1)},
    prints={"berlin-costas": dict(lines=(("KREUZBERG", (240, 236, 226)), ("36", (232, 116, 40), 0.42)), font="narrow", wide=0.20, share_of_height=0.115),
            "berlin-turm": dict(lines=(("BERLIN", (196, 60, 48)),), font="narrow", wide=0.195, drawing="turm", ink=(70, 78, 92), ball=(196, 60, 48), share=0.98, share_of_height=0.112)},
    drawings={"turm": (0.62, turm)})
