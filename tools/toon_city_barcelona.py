"""
    License information: data/licenses/makehuman_license.txt

    What people wear in Barcelona, for `toon_cities`: linen and light cotton, white, sea and terracotta, and the coloured tiles of its houses.

      passeio    the boulevard to the sea: linen, light trousers or a wide skirt
      mosaico    a summer's day among the tiled houses: a shirt or a dress of a mosaic of broken tiles
      praia      the bar on the beach: stripes, shorts, rope-coloured shoes
      noite      late supper: a red or a dark dress; an open shirt under a light jacket
      castell    who climbs the towers of people at the feast: a plain shirt, white trousers and the broad black sash
      bairro     the lanes of the old town: a T-shirt with the flower of the pavement, denim
      vermute    who pours the vermouth: a striped shirt and a long apron
"""
from toon_city import aproned, curly, dress, flats, loafers, rope_soles, shirt, tucked, unlike, with_on
from toon_people import WHITE, denim_shorts, dots, dress_shoes, heels, jeans, pattern, sandals, shorts, slides, sneakers, stripes, suit, tee, trousers, wears
from toon_wardrobe import MILK, apart_from, deep, lighter, one_of, skirt

TERRACOTTA, SEA, OCHRE, SAGE, SUNSET, LINEN, SANDY, NIGHT = (200, 96, 62), (32, 112, 152), (228, 170, 62), (122, 150, 120), (232, 124, 84), (240, 232, 214), (208, 186, 150), (34, 42, 66)
ROPE = (214, 188, 140)


def tiles(p, ground=(246, 242, 232)):
    """The mosaic, in one of four choices of colours."""
    first, second, third, fourth = one_of(p.who, "tiles", ((34, 118, 168), (120, 190, 214), (240, 160, 60), (250, 214, 110)), ((38, 138, 120), (130, 196, 150), (250, 206, 90), (226, 104, 72)),
                                          ((214, 88, 62), (246, 160, 86), (250, 212, 120), (60, 130, 160)), ((62, 74, 140), (120, 150, 210), (238, 122, 130), (250, 206, 110)))
    return pattern("trencadis", dict(cloth=ground, first=first, second=second, third=third, fourth=fourth), repeat=0.20, seed=5 + len(p.who) % 3)


def passeio(p):
    if p.her:
        ink = one_of(p.who, "skirt", TERRACOTTA, SEA, SAGE, OCHRE)
        # A sun hat, or a neckerchief for whom it would press the hair.
        band = apart_from(ink, OCHRE, TERRACOTTA)
        over = dict(scarf=dict(cloth=dots(band, MILK), small=True)) if curly(p) else dict(hat=dict(shape="straw", colour=(230, 200, 142), band=ink))
        return wears(*tucked(tee(stripes((MILK, 4), (lighter(ink, 0.15), 1), repeat=0.030, level=True), trim=MILK), skirt(ink, longer=0.45, wider=0.75)), flats((150, 104, 66)), worn=with_on(p, **over))
    ink = one_of(p.who, "linen", (152, 190, 208), LINEN, SAGE, (236, 190, 160))
    return wears(shirt(ink), trousers(apart_from(ink, SANDY, (92, 110, 134))), rope_soles(one_of(p.who, "shoe", NIGHT, (150, 60, 50), (92, 110, 134))))


def mosaico(p):
    if p.her:
        return wears(dict(dress(tiles(p)), cut={**tiles(p)["cut"], "belted": True, "sleeved": True, "band": (0.034, 0.0066, 0.0), "longer": 0.15, "wider": 0.60}), None, sandals((150, 104, 66)))
    return wears(shirt(tiles(p)), unlike(tiles(p), one_of(p.who, "below", trousers(LINEN), shorts(LINEN), jeans("light")), trousers((150, 122, 90))), rope_soles((246, 242, 232)))


def praia(p):
    ink = one_of(p.who, "sea", SEA, TERRACOTTA, NIGHT, (40, 130, 118))
    cloth = stripes((MILK, 3), (ink, 1), repeat=0.045, level=True)
    if p.her:
        return wears(tee(cloth, trim=ink), denim_shorts("light") if p.years < 50 else shorts(LINEN), sandals(ROPE))
    return wears(tee(cloth, trim=ink), {**shorts(ink, waistband=ink), "cut": dict(over_knee=0.060, tails=0.060, bow=True)}, slides((150, 104, 66)), worn=with_on(p, **({} if curly(p) else dict(hat=dict(shape="straw", colour=(230, 200, 142), band=ink)))))


def noite(p):
    if p.her:
        ink = one_of(p.who, "noite", (190, 34, 44), (34, 34, 40), (190, 34, 44), (24, 84, 96), (214, 96, 60))
        # As the dresses of those who dance.
        cloth = dots(ink, MILK, repeat=0.044)
        how = dict(cloth["cut"], belted=True, sleeved=True, round=(0.0235, 0.0600, 2.4, 0.0112), sleeve_long=0.34, band=(0.040, 0.0066, 0.0), longer=0.34, wider=0.90)
        return wears(dict(dress({**cloth, "colours": {**cloth["colours"], "band": (34, 30, 34) if ink != (34, 34, 40) else (190, 34, 44)}}), cut=how), None, heels(deep(ink, 0.16)))
    ink = one_of(p.who, "jacket", (206, 190, 160), (74, 92, 120), (46, 52, 66), (150, 84, 62))
    jacket, below = suit(ink, one_of(p.who, "under", MILK, (40, 44, 56)))
    return wears(jacket, trousers(apart_from(ink, (52, 58, 76), LINEN)), dress_shoes((96, 58, 38)))


def castell(p):
    ink = one_of(p.who, "colla", (178, 40, 48), (34, 110, 74), (36, 92, 156), (120, 60, 130), (222, 128, 40), (24, 124, 130))
    kerchief = pattern("dots", dict(cloth=(178, 40, 48) if ink != (178, 40, 48) else (32, 34, 44), dot=WHITE), repeat=0.026)
    return wears(shirt(ink), trousers((244, 242, 236)), rope_soles((244, 242, 236)), worn=with_on(p, sash=dict(cloth=(30, 30, 36), high=0.115, at=0.24, end=0.24, side=1 if p.her else -1), scarf=dict(cloth=kerchief, small=True)))


def bairro(p):
    ink = one_of(p.who, "tee", (92, 104, 116), TERRACOTTA, NIGHT, (52, 120, 112))
    if p.her:
        # (Light lines on the dark cloth, and small: big circles were cut by every fold of the skirt.)
        floor = pattern("panot", dict(cloth=ink, ink=lighter(ink, 0.72)), repeat=0.056)
        return wears(*tucked(tee(MILK, trim=ink, front="barcelona-flor"), skirt(floor, longer=0.05, wider=0.20), band=ink), rope_soles(ink))
    return wears(tee(ink, front="barcelona-bairro"), one_of(p.who, "below", jeans("light"), jeans("dark")) if ink != NIGHT else jeans("light"), sneakers(MILK, detail=ink))


def vermute(p):
    ink = one_of(p.who, "apron", (120, 34, 44), (38, 66, 58), (52, 58, 76))
    cloth = stripes((MILK, 3), (lighter(ink, 0.25), 1), repeat=0.030)
    top = aproned(shirt(cloth), ink, 0.90, waist=p.her)
    return wears(top, trousers((40, 42, 50)), loafers((40, 34, 34)) if p.her else dress_shoes((40, 34, 34)))


CITY = dict(name="barcelona", called="Barcelona", draped=1.5, simulated=1.0, sculpted=1.0, looks={
    "passeio": dict(of=passeio, called="walk", formal=1, out=True, warm=0), "mosaico": dict(of=mosaico, called="mosaic", formal=1, out=True, warm=0), "praia": dict(of=praia, called="beach bar", formal=0, out=True, warm=0),
    "noite": dict(of=noite, called="evening", formal=2, out=True, warm=1), "castell": dict(of=castell, called="human towers", formal=1, out=True, warm=0),
    "bairro": dict(of=bairro, called="old town", formal=0, out=True, warm=0), "vermute": dict(of=vermute, called="vermouth bar", formal=1, out=False, warm=0, trade=True)},
    prints={
        "barcelona-flor": dict(lines=(("BARCELONA", (72, 84, 96)),), font="narrow", wide=0.128, drawing="tile flower", ink=(200, 96, 62), share=0.62, share_of_height=0.084),
        "barcelona-bairro": dict(lines=(("BARRI", (250, 246, 236)), ("GÒTIC", (250, 206, 110))), font="narrow", wide=0.185, drawing="arches gate", ink=(250, 246, 236), share=0.52, share_of_height=0.112)})


def tile_flower(b, ink):
    """The flower of the pavement: four round petals, a ring in each, in a square with round corners."""
    b.line([(0.06, 0.06), (0.94, 0.06), (0.94, 0.94), (0.06, 0.94), (0.06, 0.06)], 0.05, ink)
    for x, y in ((0.5, 0.29), (0.5, 0.71), (0.29, 0.5), (0.71, 0.5)):
        b.disc(x, y, 0.33, ink)
    for x, y in ((0.5, 0.27), (0.5, 0.73), (0.27, 0.5), (0.73, 0.5)):
        b.disc(x, y, 0.15, (0, 0, 0, 0))
    b.disc(0.5, 0.5, 0.13, (0, 0, 0, 0))
    b.disc(0.5, 0.5, 0.07, ink)


def arches_gate(b, ink):
    """Three pointed windows side by side, the middle one taller."""
    import math
    for middle, wide, top in ((0.17, 0.24, 0.30), (0.50, 0.30, 0.06), (0.83, 0.24, 0.30)):
        half, spring = wide / 2, top + 0.9 * wide
        left = [(middle - half, 0.96), (middle - half, spring)]
        arc = [(middle + half - wide * math.cos(turn), spring - wide * math.sin(turn) * 1.02) for turn in [math.radians(6 * step) for step in range(11)]]
        right = [(2 * middle - x, y) for x, y in reversed(left + arc)]
        b.line(left + arc + right, 0.040, ink)
        b.line([(middle, 0.96), (middle, spring - 0.05)], 0.024, ink)
        b.line([(middle - half, spring + 0.10), (middle + half, spring + 0.10)], 0.024, ink)
    b.line([(0.02, 0.96), (0.98, 0.96)], 0.045, ink)


CITY["drawings"] = {"tile flower": (1.0, tile_flower), "arches gate": (1.0, arches_gate)}
