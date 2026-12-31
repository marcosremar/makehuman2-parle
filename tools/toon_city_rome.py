"""
    License information: data/licenses/makehuman_license.txt

    What people wear in Rome, for `toon_cities`: linen in the heat, a suit without a tie in the evening, leather on the scooter, a trench coat when the plane trees turn, Sunday lunch.
"""
from toon_city_newyork import CAMEL, long_over
from toon_people import NAVY, WHITE, checks, dots, dress, dress_shoes, heels, jeans, made, sandals, shirt, sneakers, stripes, suit, tee, trousers, wears
from toon_wardrobe import MILK, STONE, apart_from, calm, darker, deep, jeans_for, layer, light, lighter, one_of, skirt

LINEN, SKY_, TERRACOTTA, OLIVE_LEAF, LEMON, POMPEII = (238, 230, 212), (168, 196, 220), (196, 98, 66), (124, 134, 88), (246, 212, 92), (164, 44, 40)


def passeio(p):
    """Through the old town in the heat: he in a linen shirt and light trousers, she in a summer dress with a belt."""
    if p.her:
        cloth = one_of(p.who, "dress", dots(POMPEII, LINEN), LEMON, dots((34, 72, 110), LINEN), TERRACOTTA, (92, 128, 104))
        return wears(dict(dress(cloth), cut=dict(belted=True, sleeved=True, band=(0.030, 0.0060, 0.0), longer=0.12, wider=0.15)), None, sandals((84, 46, 30)))
    ink = one_of(p.who, "shirt", SKY_, MILK, (222, 186, 160), stripes((MILK, 3), (SKY_, 2), repeat=0.018))
    return wears(shirt(ink), trousers(one_of(p.who, "legs", (222, 208, 180), (180, 160, 128), (62, 78, 104))), dress_shoes((128, 78, 46)))


def noite(p):
    """The evening on the square: he in a light suit without a tie, she in a dress as red as the walls of Pompeii or as green as a bottle."""
    if p.her:
        ink = one_of(p.who, "night", POMPEII, (28, 82, 66), (40, 34, 40), (120, 36, 78))
        return wears(dict(dress(ink), cut=dict(satin=0.34, belted=True, sleeved=True, band=(0.034, 0.0066, 0.0), longer=0.10, wider=-0.25)), None, heels((206, 160, 88)))
    ink = one_of(p.who, "suit", (178, 160, 130), (70, 96, 138), (112, 118, 104), (52, 60, 86))
    jacket, below = suit(ink, MILK)
    return wears(jacket, below, dress_shoes((118, 70, 42)))


def vespa(p):
    """On the scooter: a jacket of brown leather over a light polo neck, jeans, soft shoes."""
    return wears(long_over("leather", one_of(p.who, "skin", (118, 70, 42), (84, 50, 36), (146, 92, 54)), one_of(p.who, "polo", MILK, (226, 210, 180), (54, 70, 100))), jeans("blue" if not p.her else "light"),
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


CITY = dict(name="rome", called="Roma", looks={
    "passeio": dict(of=passeio, called="walk", formal=1, out=True, warm=0), "noite": dict(of=noite, called="night", formal=2, out=True, warm=0),
    "vespa": dict(of=vespa, called="scooter", formal=0, out=True, warm=1), "outono": dict(of=outono, called="autumn", formal=2, out=True, warm=2),
    "domingo": dict(of=domingo, called="sunday", formal=1, out=True, warm=1)})
