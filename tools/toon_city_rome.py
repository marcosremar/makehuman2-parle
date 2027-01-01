"""
    License information: data/licenses/makehuman_license.txt

    What people wear in Rome, for `toon_cities`: linen in the heat, a suit without a tie in the evening, leather on the scooter, a trench coat when the plane trees turn, Sunday lunch.
"""
from toon_city import curly, in_the_pocket, with_on
from toon_city_newyork import CAMEL, STEEL, long_over
from toon_people import NAVY, WHITE, checks, dots, dress, dress_shoes, heels, jeans, made, sandals, shirt, shorts, sneakers, stripes, suit, tee, trousers, wears
from toon_wardrobe import MILK, STONE, apart_from, calm, darker, deep, jeans_for, layer, light, lighter, one_of, skirt

LINEN, SKY_, TERRACOTTA, OLIVE_LEAF, LEMON, POMPEII = (238, 230, 212), (168, 196, 220), (196, 98, 66), (124, 134, 88), (246, 212, 92), (164, 44, 40)


def passeio(p):
    """Through the old town in the heat: he in a linen shirt and light trousers, she in a summer dress with a belt."""
    if p.her:
        cloth = one_of(p.who, "dress", dots(POMPEII, LINEN, repeat=0.023), LEMON, dots((34, 72, 110), LINEN, repeat=0.023), TERRACOTTA, (92, 128, 104))
        # A round neckline that shows the collarbones, a slim belt of the leather of the sandals, a hem without a seam one sees.
        gown = dress(cloth)
        cut = dict(round=(0.0200, 0.0560, 2.1, 0.0090), belted=True, sleeved=True, band=(0.024, 0.0056, 0.0), longer=0.12, wider=0.30, blind=True, cuff=0.009)
        return wears(dict(gown, colours={**gown["colours"], "band": (120, 70, 42), "button": (226, 192, 124)}, cut=cut), None, sandals((104, 60, 38)),
                     worn=with_on(p, **({} if curly(p) else dict(hat=dict(shape="straw", colour=(232, 206, 152), band=(120, 70, 42))))))
    ink = one_of(p.who, "shirt", SKY_, MILK, (222, 186, 160), stripes((MILK, 3), (SKY_, 2), repeat=0.018))
    return wears(shirt(ink), trousers(one_of(p.who, "legs", (202, 182, 146), (180, 160, 128), (62, 78, 104))), dress_shoes((128, 78, 46)))


def noite(p):
    """The evening on the square: he in a light suit without a tie, she in a dress as red as the walls of Pompeii or as green as a bottle."""
    if p.her:
        ink = one_of(p.who, "night", (120, 36, 78), POMPEII, (40, 34, 40), (28, 82, 66))
        # A deep neckline cut to a point and sleeves nearly to the elbow, a slim belt with a gold buckle, and a full skirt that swings.
        cut = dict(round=(0.0220, 0.0780, 1.45, 0.0085), sleeve_long=0.56, belted=True, sleeved=True, band=(0.024, 0.0054, 0.0), longer=0.28, wider=0.55, wrapped=1.0, blind=True, cuff=0.009, fabric="crepe")
        gown = dress(ink)
        return wears(dict(gown, colours={**gown["colours"], "band": (190, 150, 84), "button": (242, 212, 142)}, cut=cut), None, heels((206, 160, 88)), worn=with_on(p, hoops=None, studs=dict(colour=(214, 178, 116))))
    ink = one_of(p.who, "suit", (178, 160, 130), (46, 62, 98), (112, 118, 104), (52, 60, 86))
    jacket, below = suit(ink, (212, 222, 234))
    # (No tie, but a square of silk.)
    jacket = in_the_pocket(jacket, one_of(p.who, "silk", (134, 48, 50), (236, 200, 120), (222, 214, 196)))
    return wears(jacket, below, dress_shoes((118, 70, 42)))


def vespa(p):
    """On the scooter: a jacket of brown leather over a light polo neck, jeans, soft shoes."""
    return wears(long_over("leather", one_of(p.who, "skin", (118, 70, 42), (84, 50, 36), (146, 92, 54)), one_of(p.who, "polo", MILK, (226, 210, 180), (54, 70, 100)), buckle=STEEL), jeans("dark" if not p.her else "light"),
                 dress_shoes((92, 54, 36)) if not p.her else sneakers(MILK, detail=(118, 70, 42)))


def outono(p):
    """October along the river: a trench coat with its belt."""
    ink = one_of(p.who, "trench", (204, 176, 134), (204, 176, 134), (62, 72, 96), (140, 128, 98))
    return wears(long_over("trench", ink, MILK if light(ink) < 0.4 else one_of(p.who, "polo", (46, 52, 72), (128, 38, 40), MILK), buckle=(96, 62, 38), button=(88, 58, 38)),
                 jeans("dark") if light(ink) > 0.4 else trousers(STONE), dress_shoes((74, 44, 32)) if not p.her else heels((74, 44, 32)))


def domingo(p):
    """Sunday lunch with the family: a knitted jumper with broad bands across the chest, trousers of a light colour."""
    ink, second, third = one_of(p.who, "jumper", (TERRACOTTA, LINEN, (110, 52, 40)), (OLIVE_LEAF, LINEN, (66, 76, 50)), ((60, 92, 130), LINEN, (30, 46, 78)), ((150, 52, 56), LINEN, (84, 28, 36)), (LINEN, TERRACOTTA, OLIVE_LEAF))
    top = layer("jumper", ink, trim=ink, bands=[(0.50, 0.60, second), (0.47, 0.485, third), (0.615, 0.63, third)], cut=dict(close=0.0062) if p.her else None)
    legs = trousers((222, 206, 176) if light(ink) < 0.7 else (150, 122, 88))
    return wears(top, legs, sneakers(MILK, detail=ink if light(ink) < 0.7 else TERRACOTTA) if p.her else dress_shoes((112, 68, 42)))


def gelato(p):
    """An ice cream by the fountain: a T-shirt with the old arches on it, short trousers, light shoes."""
    ink = one_of(p.who, "tee", LINEN, (238, 196, 150), (176, 206, 196), TERRACOTTA)
    return wears(tee(ink, front="rome-arcos" if light(ink) > 0.55 else "rome-arcos-claro"), shorts(one_of(p.who, "legs", (92, 104, 78), (70, 84, 112), (150, 96, 66)) if light(ink) > 0.35 else (222, 206, 176)), sneakers(MILK, detail=TERRACOTTA))


def coliseu(b, ink, hollow):
    """The great ring of arches, broken on one side."""
    b.shape([(0.02, 0.56), (0.02, 0.10), (0.10, 0.045), (0.30, 0.01), (0.56, 0.0), (0.60, 0.075), (0.66, 0.085), (0.69, 0.165), (0.80, 0.18), (0.84, 0.255), (0.98, 0.29), (0.98, 0.56)], ink)
    for row, (low, tall, last) in enumerate(((0.535, 0.115, 0.95), (0.365, 0.105, 0.95), (0.205, 0.095, 0.62))):
        for number in range(11):
            x = 0.085 + 0.083 * number
            if x > last or row == 1 and x > 0.93:
                continue
            half = 0.024
            b.shape([(x - half, low), (x - half, low - tall + half), (x + half, low - tall + half), (x + half, low)], hollow)
            b.disc(x, low - tall + half, 2 * half, hollow)


CITY = dict(name="rome", called="Roma", draped=1.5, simulated=1.0, sculpted=1.0, slack=1.0, looks={
    "passeio": dict(of=passeio, called="walk", formal=1, out=True, warm=0), "noite": dict(of=noite, called="night", formal=2, out=True, warm=0),
    "vespa": dict(of=vespa, called="scooter", formal=0, out=True, warm=1), "outono": dict(of=outono, called="autumn", formal=2, out=True, warm=2),
    "domingo": dict(of=domingo, called="sunday", formal=1, out=True, warm=1),
    "gelato": dict(of=gelato, called="ice cream", formal=0, out=True, warm=0)}, drawings={"coliseu": (0.56, coliseu)},
    prints={"rome-arcos": dict(lines=(("ROMA", (150, 58, 44)),), font="serif", wide=0.19, drawing="coliseu", ink=(204, 128, 78), hollow=(120, 62, 44), share=0.95, share_of_height=0.112),
            "rome-arcos-claro": dict(lines=(("ROMA", (250, 240, 218)),), font="serif", wide=0.19, drawing="coliseu", ink=(250, 226, 186), hollow=(150, 66, 46), share=0.95, share_of_height=0.112)})
