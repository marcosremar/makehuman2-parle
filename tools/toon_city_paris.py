"""
    License information: data/licenses/makehuman_license.txt

    What people wear in Paris, for `toon_cities`: quiet colours and one that speaks, navy, camel, black and off-white, wool and a silk at the neck.

      passeio    a walk along the river: the striped top of the sailors, a beret or a scarf
      cafe       a table outside in autumn: a coat, a scarf wound twice, dark trousers
      noite      dinner and the theatre: the little black dress; a dark suit without a tie
      domingo    Sunday at the market and in the park: a fine jumper over a checked skirt or corduroy trousers, a flat cap
      livraria   who sells books by the river: small checks, a kerchief of silk
      padaria    who bakes the bread: a white jacket, a striped apron, a cap of flour-white cloth
"""
from toon_city import aproned, curly, dress, flats, loafers, plaid, shirt, small_check, tucked, tweed, unlike, with_on
from toon_people import checks, dots, dress_shoes, heels, jeans, sneakers, stripes, suit, trousers, wears
from toon_wardrobe import CHARCOAL, MILK, STONE, apart_from, calm, coat, deep, layer, one_of, skirt, with_a_tie

MARINE, CAMEL, ROUGE, BORDEAUX, FOREST, SLATE, ECRU = (30, 42, 78), (182, 138, 92), (182, 36, 46), (112, 30, 46), (40, 72, 58), (84, 98, 116), (238, 230, 212)
COGNAC, INK_SHOE = (128, 78, 46), (38, 32, 30)


def passeio(p):
    ink = one_of(p.who, "marin", MARINE, MARINE, ROUGE, FOREST, (34, 34, 40))
    top = layer("long_tee", stripes((MILK, 2.2), (ink, 1), repeat=0.036, level=True), trim=MILK)
    accent = apart_from(ink, *one_of(p.who, "accent", (ROUGE, MARINE), (CAMEL, MARINE), (MARINE, ROUGE)))
    if p.her:
        on = dict(scarf=dict(cloth=accent, small=True)) if curly(p) else dict(beret=dict(cloth=accent))
        below = skirt(one_of(p.who, "below", MARINE, CHARCOAL, CAMEL), longer=0.10, wider=0.30) if one_of(p.who, "skirt", True, False) else jeans("dark")
        top, below = tucked(top, below) if below["kind"] == "skirt" else (top, below)
        return wears(top, below, flats(one_of(p.who, "flats", INK_SHOE, BORDEAUX, COGNAC)), worn=with_on(p, **on))
    on = dict(scarf=dict(cloth=accent)) if one_of(p.who, "on", True, False) or curly(p) else dict(beret=dict(cloth=accent, side=-1))
    return wears(top, one_of(p.who, "below", jeans("dark"), trousers((70, 78, 96)), trousers(STONE)), sneakers(MILK, detail=ink), worn=with_on(p, **on))


def cafe(p):
    wool = one_of(p.who, "coat", CAMEL, (44, 50, 66), (92, 96, 104), FOREST) if not p.her else one_of(p.who, "coat", CAMEL, BORDEAUX, (44, 50, 66), (156, 164, 170))
    under = ECRU if wool != ECRU else MARINE
    scarf = apart_from(wool, *one_of(p.who, "scarf", (ROUGE, ECRU), (SLATE, ROUGE), (BORDEAUX, SLATE), ((206, 166, 74), MARINE)))
    cloth = one_of(p.who, "check", scarf, plaid(scarf, deep(scarf, 0.22), ECRU, ECRU), stripes((scarf, 5), (ECRU, 1), repeat=0.075, level=True))
    below = unlike(wool, jeans("black") if p.manner in ("young", "sporty") else trousers(CHARCOAL), trousers((176, 160, 136)))
    shoes = loafers((58, 40, 34)) if p.her else dress_shoes((74, 48, 34))
    return wears(coat(wool, under, long=1.10 if p.her else 1.03), below, shoes, worn=with_on(p, scarf=dict(cloth=cloth, fringe=scarf, long=0.42)))


def noite(p):
    if p.her:
        ink = one_of(p.who, "noite", (30, 30, 36), (30, 30, 36), BORDEAUX, (28, 40, 72), (26, 66, 58))
        # Bare shoulders and one heavy crepe from the neck to a narrow hem; or a wide neckline, small sleeves and a skirt that swings.
        full = one_of(p.who, "wide", True, False) or p.years >= 50
        cut = dict(belted=True, band=(0.024, 0.0052, 0.0), fabric="crepe", satin=0.18, longer=0.16 if p.years >= 50 else 0.06)
        cut.update(dict(sleeved=True, round=(0.0235, 0.0600, 2.4, 0.0112), sleeve_long=0.34, wider=0.45) if full else dict(sleeved=False, wider=-0.40))
        gown = dress(ink)
        return wears(dict(gown, colours={**gown["colours"], "band": deep(ink, 0.10)}, cut=cut), None, heels((34, 30, 32) if ink != BORDEAUX else (70, 24, 32)), worn=with_on(p, hoops=None, studs=dict(colour=(246, 242, 234))))
    ink = one_of(p.who, "suit", (34, 36, 46), (30, 40, 70), (58, 60, 68), (70, 32, 42))
    jacket, below = suit(ink, one_of(p.who, "under", MILK, (40, 42, 50), (206, 216, 232)))
    if one_of(p.who, "tie", True, False):
        jacket, below = with_a_tie((jacket, below), one_of(p.who, "tie colour", (112, 34, 48), (40, 74, 96)))
    return wears(jacket, below if ink != (70, 32, 42) else trousers((32, 32, 38)), dress_shoes(INK_SHOE))


def domingo(p):
    wool = one_of(p.who, "jumper", (156, 72, 58), FOREST, (206, 166, 74), SLATE, (222, 208, 184), BORDEAUX)
    jumper = layer("jumper", wool, trim=deep(calm(wool, 0.1), 0.42))
    if p.her:
        ground = apart_from(wool, (200, 186, 160), (60, 66, 84))
        cloth = one_of(p.who, "check", small_check(ECRU, (60, 52, 48)), tweed(ground, tuple(int(0.72 * part) for part in ground)), plaid((120, 96, 74), (60, 52, 60), ECRU, (176, 62, 48)))
        return wears(jumper, skirt(cloth, longer=0.25, wider=-0.10), loafers((86, 44, 36)), worn=with_on(p, **({} if curly(p) else dict(beret=dict(cloth=deep(wool, 0.30))))))
    corduroy = apart_from(wool, (120, 88, 62), (74, 80, 96), STONE)
    jumper = layer("jumper", tweed(wool, deep(calm(wool, 0.1), 0.20)), trim=deep(calm(wool, 0.1), 0.42))
    return wears(jumper, trousers(corduroy), dress_shoes((92, 58, 40)), worn=with_on(p, **({} if curly(p) else dict(flatcap=dict(cloth=tweed((140, 130, 118), (92, 84, 76)))))))


def livraria(p):
    silk = one_of(p.who, "silk", dots(ROUGE, ECRU, repeat=0.022), dots(MARINE, ECRU, repeat=0.022), dots((44, 104, 92), ECRU, repeat=0.022))
    if p.her:
        top = shirt(one_of(p.who, "blouse", ECRU, (196, 210, 226), stripes((MILK, 3), ((120, 146, 180), 1), repeat=0.026)))
        return wears(*tucked(top, skirt(one_of(p.who, "below", FOREST, MARINE, (128, 74, 52)), longer=0.35, wider=0.35)), flats(COGNAC), worn=with_on(p, scarf=dict(cloth=silk, small=True)))
    top = shirt(checks((222, 226, 230), (120, 140, 168), (60, 74, 104), repeat=0.040))
    return wears(top, trousers(one_of(p.who, "below", (120, 88, 62), (70, 78, 96), (96, 100, 84))), dress_shoes((92, 58, 40)), worn=with_on(p, scarf=dict(cloth=silk, small=True)))


def padaria(p):
    apron = one_of(p.who, "apron", MARINE, BORDEAUX, (74, 84, 92))
    top = aproned(layer("whites", (246, 244, 240), button=(70, 72, 80), trim=apron), apron, 0.82, waist=p.her, stripes=((226, 226, 222), 0.030, 0.0030))
    return wears(top, trousers(small_check((226, 226, 224), (96, 100, 110), repeat=0.024)), loafers((44, 44, 50)) if p.her else sneakers((44, 44, 50), sole=(44, 44, 50)),
                 worn=with_on(p, **({} if curly(p) else dict(beret=dict(cloth=(246, 244, 240), band=apron, wide=0.85)))))


CITY = dict(name="paris", called="Paris", draped=1.5, simulated=1.0, sculpted=1.0, looks={
    "passeio": dict(of=passeio, called="walk", formal=1, out=True, warm=1), "cafe": dict(of=cafe, called="café", formal=1, out=True, warm=2), "noite": dict(of=noite, called="evening", formal=2, out=True, warm=1),
    "domingo": dict(of=domingo, called="sunday", formal=1, out=True, warm=2), "livraria": dict(of=livraria, called="bookseller", formal=1, out=True, warm=1, trade=True),
    "padaria": dict(of=padaria, called="baker", formal=1, out=False, warm=1, trade=True)})
