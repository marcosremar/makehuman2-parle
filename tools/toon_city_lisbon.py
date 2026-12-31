"""
    License information: data/licenses/makehuman_license.txt

    What people wear in Lisbon and along the coast of Portugal, for `toon_cities`: the blue of painted tiles, sun-bleached white, ochre, wine red, and the wool of the fishing towns.

      azulejo    a day on the hills: a dress or a shirt of the cloth of painted tiles
      eletrico   up the lanes with the tram: a T-shirt with the yellow tram, light trousers
      fado       a night of song: black, with a fringed scarf in wine red; a dark suit
      santos     the feast of June in the streets: sardines on the chest, a kerchief, small checks
      pescador   the harbour: the checked shirt, a dark sash and a flat cap or a kerchief
      inverno    wind from the ocean: white wool stitched with small signs in red and black
      tasca      who serves in the tavern: tiles on the apron side of blue and white
"""
from toon_city import aproned, curly, dress, flats, loafers, plaid, shirt, tucked, tweed, unlike, with_on
from toon_people import WHITE, checks, dress_shoes, heels, jeans, pattern, sandals, shorts, sneakers, suit, tee, trousers, wears
from toon_wardrobe import MILK, deep, layer, lighter, one_of, skirt, wellingtons, with_a_tie

TILE_BLUE, PALE_BLUE, OCHRE, WINE_RED, OLIVE, TRAM, BRICK, NIGHT, CORK, SAND_ = (30, 80, 158), (142, 182, 220), (232, 176, 62), (124, 30, 48), (104, 110, 70), (246, 190, 36), (196, 86, 56), (30, 34, 50), (178, 128, 84), (214, 196, 162)
# The flowers stitched on a shawl or on a Sunday apron.
STITCHED = dict(petals=((226, 104, 92), (238, 200, 150), (232, 150, 60)), heart=(250, 222, 130), leaf=(96, 128, 74))


def tiled(p, dark=False, repeat=0.115):
    if dark:
        return pattern("azulejo", dict(cloth=(28, 62, 128), ink=(244, 242, 236), wash=(120, 160, 206), third=OCHRE), repeat=repeat)
    ink, wash, third = one_of(p.who, "tile", (TILE_BLUE, PALE_BLUE, OCHRE), (TILE_BLUE, PALE_BLUE, OCHRE), ((34, 112, 96), (150, 204, 184), OCHRE), ((30, 80, 158), (250, 212, 120), BRICK))
    return pattern("azulejo", dict(cloth=(246, 244, 236), ink=ink, wash=wash, third=third), repeat=repeat)


def azulejo(p):
    cloth = tiled(p, dark=one_of(p.who, "dark", False, True, False))
    if p.her:
        return wears(dict(dress(cloth), cut={**cloth["cut"], "belted": True, "sleeved": True, "band": (0.034, 0.0066, 0.0), "longer": 0.20, "wider": 0.60}), None, sandals(CORK))
    return wears(shirt(cloth), unlike(cloth, one_of(p.who, "below", trousers(SAND_), trousers((244, 240, 230)), shorts(SAND_)), trousers(SAND_), trousers((150, 122, 90))), sneakers(MILK, detail=TILE_BLUE))


def eletrico(p):
    ink = one_of(p.who, "tee", MILK, (92, 138, 160), NIGHT)
    top = tee(ink, trim=TRAM if ink != MILK else TILE_BLUE, front="lisbon-eletrico")
    if p.her:
        if one_of(p.who, "below", "jeans", "skirt") == "skirt":
            return wears(*tucked(top, skirt(TRAM if ink != MILK else TILE_BLUE, longer=0.0, wider=0.45)), sneakers(MILK, detail=TRAM))
        return wears(top, jeans("light"), sneakers(MILK, detail=TRAM))
    return wears(top, trousers(SAND_) if ink != MILK else jeans("blue"), sneakers(MILK, detail=TRAM))


def fado(p):
    if p.her:
        how = dict(belted=True, sleeved=True, band=(0.034, 0.0066, 0.0), longer=0.65, wider=0.35)
        shawl = one_of(p.who, "shawl", WINE_RED, (156, 36, 46), (34, 78, 74))
        return wears(dict(dress((44, 44, 54)), cut=how), None, heels((34, 30, 32)), worn=with_on(p, shawl=dict(cloth=shawl, fringe=deep(shawl, 0.20), flowers=STITCHED)))
    # Who plays the guitar for her: a white shirt and a dark red tie, or the shirt itself in that red.
    jacket, below = with_a_tie(suit((66, 68, 84), MILK), WINE_RED) if one_of(p.who, "tie", True, False, True) else suit((66, 68, 84), (124, 30, 48))
    return wears(jacket, below, dress_shoes((34, 30, 30)))


def santos(p):
    kerchief = dict(cloth=pattern("dots", dict(cloth=one_of(p.who, "kerchief", (190, 40, 48), (34, 112, 72)), dot=WHITE), repeat=0.026), small=True)
    top = tee(one_of(p.who, "tee", MILK, (166, 206, 214), (250, 214, 120)), trim=TILE_BLUE, front="lisbon-sardinhas")
    if p.her:
        small = checks((244, 240, 232), (206, 60, 60), (190, 40, 48), repeat=0.030)
        return wears(*tucked(top, skirt(small, longer=0.0, wider=0.75), band=(190, 40, 48)), sandals(CORK), worn=with_on(p))
    # On a broad chest the kerchief would lie over the first sardine.
    return wears(top, jeans("light"), sneakers(TILE_BLUE), worn=with_on(p) if curly(p) else with_on(p, hat=dict(shape="straw", colour=(230, 200, 142), band=kerchief["cloth"]["colours"]["cloth"])))


def pescador(p):
    cloth, stripe, other, line = one_of(p.who, "plaid", ((170, 44, 48), NIGHT, (236, 226, 204), OCHRE), ((52, 84, 128), NIGHT, (222, 214, 196), (196, 70, 60)), ((60, 98, 78), (30, 44, 48), (232, 222, 196), OCHRE))
    checked = plaid(cloth, stripe, other, line)
    if p.her:
        # The bright wide skirts of the fishing towns, with an apron over them.
        top = aproned(shirt((244, 240, 230)), (40, 44, 62), 0.62, waist=p.her, pocket=None, flowers=STITCHED)
        return wears(top, skirt(checked, longer=0.10, wider=0.35), flats((60, 44, 38)), worn=with_on(p, scarf=dict(cloth=pattern("dots", dict(cloth=OCHRE, dot=WHITE), repeat=0.03), small=True)))
    on = dict(sash=dict(cloth=NIGHT, high=0.085, at=0.17, end=0.22))
    return wears(shirt(checked), trousers((62, 62, 70)), wellingtons((52, 58, 60)), worn=with_on(p, **on, **({} if curly(p) else dict(flatcap=dict(cloth=(52, 56, 68))))))


def inverno(p):
    wool = pattern("stitched", dict(cloth=(240, 234, 220), first=(176, 36, 44), second=(40, 40, 50)), repeat=0.26)
    top = layer("jumper", wool, trim=(240, 234, 220) if one_of(p.who, "trim", True, False) else (176, 36, 44))
    on = {} if curly(p) else dict(beret=dict(cloth=(150, 34, 44))) if p.her else dict(flatcap=dict(cloth=tweed((96, 98, 108), (58, 60, 70))))
    return wears(top, jeans("dark") if one_of(p.who, "below", True, False) else trousers((62, 62, 72)), loafers((92, 56, 40)) if p.her else dress_shoes((92, 56, 40)), worn=with_on(p, **on))


def tasca(p):
    ink = one_of(p.who, "ink", TILE_BLUE, WINE_RED, OLIVE)
    shoes = loafers((44, 46, 56)) if p.her else dress_shoes((44, 36, 34))
    # (The blue of the tiles was loud on so much cloth: a washed indigo.)
    apron = (62, 82, 124) if ink == TILE_BLUE else deep(ink, 0.30)
    return wears(aproned(shirt(checks((238, 238, 234), lighter(ink, 0.55), ink, repeat=0.036)), apron, 0.86, waist=p.her), trousers(NIGHT), shoes)


def tram(b, ink, body, glass):
    """An old tram from in front: a round roof, one lamp, three windows."""
    b.shape([(0.22, 0.20), (0.78, 0.20), (0.82, 0.90), (0.18, 0.90)], body)
    b.shape([(0.18, 0.20), (0.26, 0.12), (0.74, 0.12), (0.82, 0.20)], ink)
    b.shape([(0.20, 0.50), (0.80, 0.50), (0.815, 0.62), (0.185, 0.62)], glass)
    for left, right in ((0.25, 0.37), (0.40, 0.60), (0.63, 0.75)):
        b.shape([(left, 0.25), (right, 0.25), (right, 0.46), (left, 0.46)], ink)
    b.disc(0.50, 0.70, 0.15, glass)
    b.disc(0.50, 0.70, 0.09, ink)
    b.shape([(0.16, 0.86), (0.84, 0.86), (0.80, 0.95), (0.20, 0.95)], ink)
    b.line([(0.50, 0.12), (0.62, 0.03)], 0.022, ink)
    b.line([(0.08, 0.02), (0.92, 0.02)], 0.018, ink)


def sardines(b, ink, second, third):
    """Three sardines one over the other, each in its colours."""
    import math
    for row, (skin, mark) in enumerate(((ink, second), (second, ink), (third, ink))):
        y, way = 0.11 + 0.20 * row, 1 if row % 2 == 0 else -1
        at = lambda x: 0.5 + way * (x - 0.5)
        outline = [(at(0.06 + 0.74 * t / 20), y - 0.075 * math.sin(math.pi * (t / 20) ** 0.8)) for t in range(21)]
        b.shape(outline + [(x, 2 * y - z) for x, z in reversed(outline)], skin)
        b.shape([(at(0.76), y), (at(0.96), y - 0.075), (at(0.90), y), (at(0.96), y + 0.075)], skin)
        b.disc(at(0.14), y - 0.012, 0.026, mark)
        b.line([(at(0.22), y - 0.045), (at(0.235), y), (at(0.22), y + 0.045)], 0.012, mark)
        for x in (0.32, 0.42, 0.52, 0.62):
            b.line([(at(x), y - 0.022), (at(x + 0.035), y), (at(x), y + 0.022)], 0.012, mark)


CITY = dict(name="lisbon", called="Lisboa", draped=1.5, simulated=1.0, sculpted=1.0, looks={
    "azulejo": dict(of=azulejo, called="tiles", formal=1, out=True, warm=0), "eletrico": dict(of=eletrico, called="tram", formal=0, out=True, warm=0), "fado": dict(of=fado, called="night of song", formal=2, out=True, warm=1),
    "santos": dict(of=santos, called="june feast", formal=0, out=True, warm=0), "pescador": dict(of=pescador, called="harbour", formal=1, out=True, warm=1, trade=True),
    "inverno": dict(of=inverno, called="winter", formal=1, out=True, warm=2), "tasca": dict(of=tasca, called="tavern", formal=1, out=False, warm=0, trade=True)},
    prints={
        "lisbon-eletrico": dict(lines=(("LISBOA", (232, 104, 60)),), font="narrow", wide=0.132, drawing="tram", ink=(40, 48, 66), body=TRAM, glass=(250, 246, 236), share=0.95, share_of_height=0.076),
        "lisbon-sardinhas": dict(lines=(("SARDINHA", TILE_BLUE), ("no pão", (200, 60, 56), 0.62)), font="narrow", wide=0.136, drawing="sardines", ink=TILE_BLUE, second=(214, 84, 60), third=(40, 126, 112), share=0.96, share_of_height=0.089)},
    drawings={"tram": (0.98, tram), "sardines": (0.62, sardines)})
