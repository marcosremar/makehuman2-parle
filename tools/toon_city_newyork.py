"""
    License information: data/licenses/makehuman_license.txt

    What people wear in New York, for `toon_cities`: the street in autumn, the snow, the office in Manhattan, Brooklyn on a Saturday, a night out.
"""
from toon_city import curly, in_the_pocket, with_on
from toon_outer import BELTED
from toon_people import BLACK, NAVY, WHITE, dots, dress, dress_shoes, heels, jeans, made, sneakers, suit, tee, trousers, wears
from toon_wardrobe import CHARCOAL, MILK, STONE, apart_from, boots, calm, darker, deep, jeans_for, layer, light, lighter, one_of, with_a_tie

CAMEL, TAXI, OLIVE, RUST, FOREST, STEEL = (184, 140, 92), (246, 190, 44), (92, 96, 62), (168, 78, 44), (36, 74, 58), (150, 152, 160)


def long_over(kind, cloth, under, **more):
    """A coat of `toon_outer` over a jumper with a polo neck."""
    cut = more.pop("cut", None)
    return made(kind, cloth, more, cut, under=made("blouse", under, {}))


def rua(p):
    """The street in autumn: a bomber whose sleeves are of another colour, dark jeans and white shoes."""
    ink = one_of(p.who, "bomber", NAVY, (122, 30, 42), FOREST, (38, 38, 44), deep(p.own, 0.24))
    sleeves = one_of(p.who, "sleeves", MILK, (222, 206, 176), (196, 198, 204))
    return wears(layer("bomber", ink, dict(patch="newyork-letra"), trim=ink, rib_stripe=sleeves, sleeves=sleeves, button=MILK, back="newyork-costas"), jeans_for(ink, "dark", "black") if not p.her else jeans("black" if light(ink) > 0.14 else "light"), sneakers(MILK, detail=ink))


def inverno(p):
    """Snow: a quilted jacket full of down, a thick scarf, dark trousers and boots."""
    ink = one_of(p.who, "puffer", (190, 38, 44), (28, 30, 36), (30, 66, 120), TAXI, (212, 100, 40), (46, 92, 84))
    scarf = apart_from(ink, one_of(p.who, "scarf", (214, 204, 184), (156, 40, 48), (70, 78, 92)), (214, 204, 184), (60, 64, 74))
    return wears(layer("puffer", ink, dict(band=0.010)), jeans("dark" if light(ink) > 0.16 and ink[2] < 100 else "black"), boots((66, 46, 36)),
                 worn=with_on(p, scarf=dict(cloth=scarf), **({} if curly(p) else dict(beanie=dict(cloth=scarf, stripe=darker(scarf, 0.35), pom=scarf if p.her else None)))))


def escritorio(p):
    """To the office through Manhattan: a long coat of wool over a polo neck, trousers with a crease, polished shoes."""
    ink = one_of(p.who, "coat", CAMEL, (58, 60, 68), (34, 42, 64), (108, 104, 100))
    under = MILK if light(ink) < 0.35 else (44, 42, 46)
    legs = made("suit_trousers", (44, 46, 54) if light(ink) > 0.28 else (92, 92, 98), {})
    return wears(long_over("overcoat", ink, under, button=darker(ink, 0.45), **(dict(cut=BELTED, buckle=darker(ink, 0.3)) if p.her else {})), legs, heels((40, 30, 30)) if p.her else dress_shoes((54, 34, 26)))


def brooklyn(p):
    """Saturday in Brooklyn: a jacket of denim, black trousers or jeans of another wash, shoes with a colour."""
    return wears(layer("denim_jacket", (72, 98, 134), button=(176, 122, 74), thread=(204, 156, 92)), trousers(one_of(p.who, "legs", (46, 46, 52), (150, 126, 92), (86, 88, 62))),
                 sneakers(one_of(p.who, "feet", MILK, (176, 44, 44), (44, 46, 54)), detail=MILK),
                 worn=with_on(p, **(dict(beanie=dict(cloth=one_of(p.who, "beanie", RUST, FOREST, TAXI))) if not curly(p) and one_of(p.who, "on", True, False) else {})))


def noite(p):
    """A night out: she in the little black dress or one as deep as wine, he in a dark suit with a narrow tie."""
    if p.her:
        ink = one_of(p.who, "night", (30, 28, 34), (104, 20, 40), (24, 74, 62), (34, 36, 84))
        gold = (206, 168, 98)
        # Tied behind the neck, with bare shoulders and a narrow skirt, all of one heavy crepe.
        cut = dict(belted=True, sleeved=False, band=(0.022, 0.0050, 0.0), longer=0.10 if p.years < 50 else 0.20, wider=-0.45, gathered=1.0, blind=True, fabric="fine_jersey")
        gown = dress(ink)
        return wears(dict(gown, colours={**gown["colours"], "band": (190, 150, 84), "button": (242, 212, 142)}, cut=cut), None, heels((214, 172, 96)), worn=with_on(p, hoops=None, studs=dict(colour=gold)))
    ink = one_of(p.who, "suit", (34, 36, 44), (32, 40, 66), (74, 26, 36))
    jacket, below = with_a_tie(suit(ink, MILK), one_of(p.who, "tie", (26, 26, 32), (108, 26, 42)))
    jacket = in_the_pocket(jacket, (244, 242, 236))
    return wears(jacket, below, dress_shoes((30, 26, 26)))


def parque(p):
    """A run through the park on a cold morning: a hooded jumper with the name of the park, track trousers with a stripe, a knitted cap."""
    ink = one_of(p.who, "hoodie", (150, 154, 162), FOREST, NAVY, (196, 88, 52))
    legs = (44, 46, 54) if light(ink) > 0.08 else (150, 152, 160)
    return wears(layer("hoodie", ink, trim=darker(ink, 0.12), cord=MILK, lining=darker(ink, 0.25), front="newyork-parque"), trousers(legs, side=MILK if light(legs) < 0.3 else NAVY), sneakers(MILK, detail=RUST),
                 worn=with_on(p, **({} if curly(p) else dict(beanie=dict(cloth=RUST if ink != (196, 88, 52) else NAVY)))))


def forest(b, ink, second):
    """Tall houses behind the round heads of trees."""
    for left, right, top in ((0.10, 0.19, 0.20), (0.21, 0.29, 0.10), (0.31, 0.42, 0.24), (0.53, 0.60, 0.04), (0.62, 0.74, 0.18), (0.76, 0.84, 0.12), (0.86, 0.93, 0.26)):
        b.shape([(left, 0.44), (left, top), (right, top), (right, 0.44)], second)
    b.shape([(0.555, 0.05), (0.565, 0.0), (0.575, 0.05)], second)
    for x, y, wide in ((0.08, 0.40, 0.19), (0.24, 0.36, 0.22), (0.42, 0.39, 0.20), (0.58, 0.35, 0.23), (0.76, 0.38, 0.21), (0.92, 0.40, 0.19)):
        b.disc(x, y, wide, ink)
    b.shape([(0.0, 0.40), (1.0, 0.40), (1.0, 0.48), (0.0, 0.48)], ink)


CITY = dict(name="newyork", called="Nova York", draped=1.5, simulated=1.0, sculpted=1.0, slack=1.0, looks={
    "rua": dict(of=rua, called="street", formal=1, out=True, warm=1), "inverno": dict(of=inverno, called="winter", formal=1, out=True, warm=2),
    "escritorio": dict(of=escritorio, called="office", formal=2, out=True, warm=2), "brooklyn": dict(of=brooklyn, called="weekend", formal=0, out=True, warm=1),
    "noite": dict(of=noite, called="night", formal=2, out=True, warm=0),
    "parque": dict(of=parque, called="park", formal=0, out=True, warm=1)}, drawings={"forest": (0.48, forest)},
    prints={"newyork-parque": dict(lines=(("CENTRAL PARK", (244, 238, 222)),), font="heavy", wide=0.20, drawing="forest", ink=(108, 154, 104), second=(236, 226, 204), share=0.94, share_of_height=0.112),
            "newyork-letra": dict(lines=(("N", (244, 238, 222)),), font="letter", wide=0.090, share_of_height=0.060),
            "newyork-costas": dict(lines=(("NEW YORK", (244, 238, 222)), ("BROOKLYN", (244, 238, 222), 0.55)), font="letter", wide=0.22, share_of_height=0.108)})
