"""
    License information: data/licenses/makehuman_license.txt

    Who wears what in the cartoon cast: data only, one entry a person, for the clothes step (`toon_clothes`). Who is not here keeps the old clothes.

    An entry names up to three garments: `top` (on the trunk), `bottom` (on the legs) and `shoes`. Who goes without one does not name it: no `top` on a man
    in trunks, no `bottom` under a dress. What the file has and the entry does not name stays as it was. Each garment is told in these words:

      kind      what it is, see below
      pattern   what is on its cloth, or what cloth it is; shoes have none
      colours   red, green and blue, 0..255, each under its name: those of the kind and those of the pattern
      shade     how much darker red, green and blue get where little light comes, 0..1 each, (1, 1, 1) if it is not told: less of one keeps that colour in the shade
      cut       measures for this person alone, in metres or as the table of the kind has them (`TOPS`, `LEGS`, `SHOES` in the modules)

    The old cast wears what was cut out of the clothes it came in: jersey, camp_shirt, tank, sundress, bermudas, slacks, trunks, cross_straps, plimsolls. The people of Rio, who have a whole skin,
    wear what is cut out of the body: tee, shirt, suit, blazer, dress, trousers, suit_trousers, jeans, denim_shorts, shorts, sandals, sneakers, slides, dress_shoes, heels.

    Patterns that repeat all over a cloth (`toon_patterns`), on a tee, a shirt, a jacket, a dress and shorts, besides `plain`
        promenade   two waves over each other: `wave`
        foliage     leaves that lie every way: `leaf`, `other`, `third`
        slivers     small slivers, some in twos as wings: `leaf`, `other`, `third`
        chintz      big flowers, leaves between them: `flower`, `other`, `third`, `leaf`, `middle`
        tiedye      clouds that go over into each other: `leaf`, `other`, `third`
        stripes     as broad as each other: `stripe`
        checks      broad bands up and across, a thin line between: `stripe`, `line`
        dots        round ones in rows: `dot`
        confetti    spots of three sizes strewn about: `dot`, `fleck`
        leopard     open rings round a heart: `spot`, `heart`
        houndstooth small checks whose corners break into teeth: `stripe`
        herringbone rows of slanting threads, one this way and the next that: `stripe`
        plaid       a tartan of three colours over the cloth: `stripe`, `other`, `line`
        stitched    small signs sewn in rows, every other one moved on by half a step: `first`, `second`
        azulejo     the painted tiles of Lisbon: `ink`, `wash`
        trencadis   broken tiles, as on the benches of Barcelona: `first`, `second`, `third`, `fourth`
        panot       the flower on the paving stones of Barcelona: `ink`

    `top` (modules `toon_tops`, `toon_jackets`, `toon_dresses`)
      tee         a T-shirt of the people of Rio. Colours: `cloth`; may be told: `trim` (neck band and ends of the sleeves), `sleeves`
      shirt       theirs with buttons, open at the neck, the sleeves turned up: `cloth`, `button`; may be told: `collar`, `placket`, `cuffs`, `yoke`
      suit        a man's jacket with two buttons over a shirt: `cloth`; may be told: `button`, `tie`, `tie_stripe` across that, and `square`, silk in the breast pocket
      blazer      a woman's open one over a blouse with a small V: as a suit
      coat        a long one over a low polo neck, for men and women: as a suit
      jumper      a knitted one with ribbed ends (this and the next six are of `toon_layers`): as a tee
      hoodie      with a hood and a pouch: as a tee, and `lining` of the hood, `cord`
      long_tee    a T-shirt with long sleeves: as a tee
      track_top   of a track suit, zipped up: `side` two stripes down the sleeves, `zip`
      raincoat    of rubber, with a hood: `button`, `lining`
      whites      the jacket of a cook, with two rows of buttons: `button`
      scrubs      what nurses and doctors wear, with a V at the neck: as a tee
                  any of these seven, a tee or a shirt may have an apron over them: its colour `apron` (`shade`: the hollow beside its strings), and in `cut` apron=dict(long=how far down to the knee, 0..1);
                  `gathers` and `folds` (metres), a `bow` before, `stripes` (colour, how far apart, how wide)
      puffer      a quilted jacket with a zip and a collar that stands: `cloth`; may be told: `zip`, `lining`, `trim`; `cut=dict(band=0.034)` ends it in a band
      bomber      with ribs at the neck, the cuffs and the hem: `cloth`, `trim` (the ribs); may be told: `sleeves`, `rib_stripe` (two stripes in the ribs), `button`, `zip`;
                  `cut=dict(closes="zip")` closes it with that and not with press studs, `patch=dict(...)` sews a print on the breast
      denim_jacket  a turned-down collar, two pockets with flaps on the breast, sewn twice: `cloth`; may be told: `thread`, `button`, `lining`
      overcoat    of wool, to the knee, one row of buttons over a polo neck: `cloth`; may be told: `button`
      trench      of gabardine, two rows of buttons, a belt with its buckle: `cloth`, `buckle`; may be told: `button`
      leather     a short jacket with lapels, open, with slanting zips: `cloth`; may be told: `zip`
                  these six are in `toon_outer`; the sides give way to the arms that hang beside them
      dress       tied at the neck, gathered at the waist, to the middle of the thigh: `cloth`
      swim        a woman's plain and sporty short top with broad straps, for the water (`toon_swim`): `cloth`; may be told: `edge` (the bindings and the band)
      jersey      a T-shirt with a ribbed band that lies round the base of the neck; `cut=dict(neck="high")` has it stand on the neck. Colours: `cloth`
        stripes     level all round, up to a plain yoke: `stripe`
        plain       of one colour
        palms       palm trees all over it: `palm`
        club        a football shirt with broad upright stripes and a shield: `second`, `line` (the narrow stripes, the shield), `trim`; shoulders and sleeves
                    without stripes for who names `yoke`
      tank        a top without sleeves, its edges bound, for a man. Colours: `cloth`
        plain       knitted in ribs that go up it
      sundress    without sleeves, a wide neckline, close to the body down to the waist, for a woman. `cut=dict(over_knee=0.05)` ends it 5 cm over the joint of the
                  knee, `skirt=(0.27, 0.05, 8)` makes it wide from the waist on: all round by 0.27 of its length at the hem, which goes in 8 waves, 0.05 of its own
                  width deep (see `TOPS`). Colours: `cloth`
        flowers     small ones and dots all over: `flower`, `other` (every second one), `middle`
        diamonds    in rows, small ones between them: `diamond`, `inner`, `line`
      camp_shirt  short sleeves, a turned-down collar, the first buttons open over a T-shirt: `cloth`, `button`, `under` (the T-shirt). `cut=dict(open=0.07)` opens
                  it less, `long=0.86` makes the sleeves long, down to that share of the forearm
        checks      threads across the cloth: `dark`, `light`
        lines       fine ones, up the shirt: `line`
        plain       of one colour
      Every top may also name `inside`, the wrong side of its cloth, where that is not the colour of the right one. A plain jersey, one with palms, a tank top and a
      sundress may name `trim`, the colour of the bands and of the ends of the sleeves; a shirt with lines or a plain one `pen`, and there is a pen in its pocket; a
      plain one `sign` and `mark`, and there is an oval sign with a leaf in the place of the pocket.
      `cut=dict(fall=0.6)` for who is older or heavier: 0 goes in at the waist with the body, as it is if nothing is told, and 1 hangs straight.
    `bottom` (module `toon_legs`)
      bermudas    a woman's to the middle of the thigh, the hem rolled up, or plain with `cut=dict(cuff=None)`; a man's loose and to the knee. Colours: `cloth`
      slacks      to the shoe, a woman's close to the leg, a man's slim; with `cut=dict(fall=1.0)` they hang straight from the knee down and lie on the shoe.
                  Colours: `cloth`
        denim       paler where it wears, with a thread one sees: `worn`, `thread`
        chino       plain, with pockets behind that button: `horn` (the button)
        leaves      as chino, printed all over with leaves: `horn`, `leaf` (whole ones), `frond` (feathered ones under them)
      trousers    long ones cut out of the body: `cloth`, and as slacks; plain ones may name `side` (a stripe down the leg) and `button`
                  and with a pattern of `toon_patterns` all over, as pyjamas and cooks have them
      suit_trousers  pressed, what goes with a suit or a blazer: `cloth`
      skirt       (`toon_skirts`) from round the hips to wide folds, by `longer` and `wider` in `cut`, from -1 to 1: `cloth`; may be told: `band` (the waistband)
      jeans       as slacks, close to the leg
      denim_shorts  as slacks, over the knee
      shorts      loose, gathered in a band, over the knee: `cloth`, `cord`; may be told: `side`, `hem`, `waistband`
      trunks      loose and to the knee, gathered in a band that lies on the skin, for a man without a top. Colours: `cloth`, `cord` (tied in the band)
        plain       of one colour
        waves       level lines round the legs, drawn as with a brush: `wave`
      swim        a woman's high shorts to the upper thigh, with the top of the same name: `cloth`; may be told: `edge`, `cord`
    `shoes` (module `toon_shoes`)
      cross_straps  a flat sole and two straps crossed over the instep: `shoe`, `insole`, `stitch`
      plimsolls   low, with laces: `shoe`, `rubber`, `sole` (what treads), `tab` (at the heel), `line` (round the sole), `sock`, `lace`
      sandals     a thick sole and two broad straps laid over each other: `strap`, `shoe`, `insole`
      slides      the same with one broad strap
      boots       heavy ones up to the calf, under the trousers: `shoe`
      wellingtons  of rubber, up to the calf, with the trousers in them: `shoe`
      sneakers    padded, with laces that cross; a woman's on a high sole: `shoe`, `detail`, `sole`
      dress_shoes  a man's to a suit, and heels, a woman's: `shoe`, all else in darker shades of it
      heels       with a pin of a heel: `shoe`
      slipons     canvas shoes without laces, an elastic at either side: `shoe`, `rubber`, `sole` (what treads), `gore` (the elastic), `inside`
      loafers     the same in leather, on a thin sole, with an apron sewn in over the toes: `shoe`, `rubber`, `sole`, `inside`
      flats       cut out down to the toes, with a little bow: `shoe`, `sole`, `bow` (and the band round the opening)
      flipflops   a soft sole and a strap from between the toes to either side: `shoe` (the side of the sole), `insole`, `strap`

    A kind has measures by the sex of who wears it, and not every one has them for both yet: `tests/test_toon_outfits.py` says so, and whatever else is wrong with an entry.
"""

OUTFITS = {
    "lucia": dict(
        top=dict(kind="jersey", pattern="stripes", cut=dict(neck="high"), shade=(1.0, 0.97, 0.86), colours=dict(cloth=(240, 238, 231), stripe=(62, 84, 122))),
        bottom=dict(kind="bermudas", pattern="denim", shade=(1.0, 0.92, 0.80), colours=dict(cloth=(104, 129, 158), worn=(155, 175, 188), thread=(214, 164, 92))),
        shoes=dict(kind="cross_straps", colours=dict(shoe=(211, 2, 5), insole=(170, 1, 8), stitch=(248, 112, 82)))),
    "carlos": dict(
        top=dict(kind="camp_shirt", pattern="checks", shade=(1.0, 0.86, 0.90),
                 colours=dict(cloth=(76, 186, 100), dark=(38, 104, 66), light=(218, 240, 188), inside=(60, 142, 82), button=(244, 240, 226), under=(240, 239, 233))),
        bottom=dict(kind="slacks", pattern="chino", shade=(0.92, 1.0, 0.96), colours=dict(cloth=(77, 29, 27), horn=(57, 27, 24))),
        shoes=dict(kind="plimsolls", colours=dict(shoe=(178, 178, 186), rubber=(246, 246, 244), sole=(140, 140, 148), tab=(112, 112, 122), line=(112, 112, 122),
                                                 sock=(236, 236, 232), lace=(246, 246, 244)))),
    "claudia": dict(
        top=dict(kind="jersey", pattern="plain", shade=(1.0, 0.86, 0.92), colours=dict(cloth=(48, 160, 110), trim=(26, 112, 78))),
        bottom=dict(kind="slacks", pattern="denim", shade=(1.0, 0.92, 0.80), colours=dict(cloth=(65, 91, 127), worn=(121, 149, 176), thread=(208, 160, 94))),
        shoes=dict(kind="slipons",
                   colours=dict(shoe=(205, 188, 158), rubber=(242, 238, 228), sole=(184, 164, 132), gore=(166, 146, 114), inside=(188, 170, 138)))),
    "juliana": dict(
        top=dict(kind="jersey", pattern="plain", shade=(0.96, 1.0, 0.82), colours=dict(cloth=(180, 146, 226), trim=(246, 242, 250))),
        bottom=dict(kind="slacks", pattern="denim", shade=(1.0, 0.98, 0.90), colours=dict(cloth=(142, 134, 82), worn=(190, 184, 130), thread=(208, 188, 122))),
        shoes=dict(kind="slipons",
                   colours=dict(shoe=(236, 235, 236), rubber=(250, 250, 247), sole=(196, 196, 200), gore=(198, 198, 204), inside=(220, 220, 222)))),
    "renata": dict(
        top=dict(kind="jersey", pattern="plain", shade=(0.96, 1.0, 0.82), colours=dict(cloth=(180, 146, 226), trim=(124, 84, 182))),
        bottom=dict(kind="slacks", pattern="denim", shade=(1.0, 0.92, 0.80),
                    colours=dict(cloth=(92, 117, 148), worn=(149, 170, 187), thread=(212, 168, 104))),
        shoes=dict(kind="slipons",
                   colours=dict(shoe=(237, 238, 232), rubber=(250, 250, 246), sole=(194, 198, 194), gore=(200, 204, 200), inside=(222, 224, 218)))),
    "lia": dict(
        top=dict(kind="jersey", pattern="plain", shade=(1.0, 0.96, 0.90), colours=dict(cloth=(244, 241, 240), trim=(44, 122, 118))),
        bottom=dict(kind="slacks", pattern="chino", shade=(1.0, 0.97, 0.94), colours=dict(cloth=(29, 67, 76), horn=(196, 178, 140))),
        shoes=dict(kind="flats", colours=dict(shoe=(222, 194, 154), sole=(116, 88, 62), bow=(202, 168, 122)))),
    "helena": dict(
        top=dict(kind="jersey", pattern="plain", shade=(1.0, 0.96, 0.88), colours=dict(cloth=(245, 243, 236), trim=(52, 70, 128))),
        bottom=dict(kind="slacks", pattern="chino", shade=(1.0, 0.97, 0.94), colours=dict(cloth=(29, 42, 77), horn=(50, 56, 65))),
        shoes=dict(kind="flats", colours=dict(shoe=(104, 88, 66), sole=(48, 38, 30), bow=(82, 66, 48)))),
    "roberto": dict(
        bottom=dict(kind="slacks", pattern="chino", cut=dict(fall=1.0), shade=(0.96, 0.98, 1.0), colours=dict(cloth=(29, 31, 30), horn=(60, 61, 60))),
        shoes=dict(kind="loafers", colours=dict(shoe=(33, 27, 36), rubber=(20, 17, 22), sole=(13, 11, 16), inside=(84, 72, 66)))),
    "leo": dict(
        bottom=dict(kind="slacks", pattern="chino", shade=(0.96, 0.98, 1.0), colours=dict(cloth=(29, 31, 28), horn=(60, 61, 58))),
        shoes=dict(kind="loafers", colours=dict(shoe=(27, 27, 33), rubber=(16, 16, 21), sole=(11, 10, 13), inside=(78, 76, 82)))),
    "seu-jorge": dict(
        bottom=dict(kind="slacks", pattern="denim", cut=dict(fall=1.0), shade=(0.94, 1.0, 0.94),
                    colours=dict(cloth=(64, 136, 122), worn=(132, 186, 168), thread=(214, 186, 120))),
        shoes=dict(kind="loafers", colours=dict(shoe=(126, 38, 58), rubber=(62, 30, 34), sole=(40, 22, 24), inside=(164, 106, 92)))),
    "seu-manoel": dict(
        bottom=dict(kind="slacks", pattern="denim", cut=dict(fall=1.0), shade=(1.0, 0.92, 0.80),
                    colours=dict(cloth=(72, 104, 152), worn=(134, 162, 196), thread=(208, 160, 94))),
        shoes=dict(kind="loafers", colours=dict(shoe=(128, 80, 42), rubber=(64, 42, 28), sole=(44, 30, 22), inside=(172, 126, 82)))),
    "seu-ze": dict(
        bottom=dict(kind="slacks", pattern="denim", cut=dict(fall=1.0), shade=(1.0, 0.97, 0.86),
                    colours=dict(cloth=(145, 136, 60), worn=(196, 187, 111), thread=(212, 190, 118))),
        shoes=dict(kind="plimsolls",
                   colours=dict(shoe=(40, 62, 116), rubber=(244, 243, 238), sole=(176, 180, 188), tab=(26, 42, 84), line=(26, 42, 84), sock=(236, 236, 232),
                                lace=(240, 240, 238)))),
    "paulo": dict(
        bottom=dict(kind="slacks", pattern="chino", shade=(1.0, 0.92, 0.98), colours=dict(cloth=(86, 38, 78), horn=(52, 28, 48))),
        shoes=dict(kind="plimsolls",
                   colours=dict(shoe=(178, 178, 186), rubber=(246, 246, 244), sole=(140, 140, 148), tab=(112, 112, 122), line=(112, 112, 122),
                                sock=(236, 236, 232), lace=(246, 246, 244)))),
    "marcelo": dict(
        bottom=dict(kind="slacks", pattern="chino", shade=(0.98, 0.92, 1.0), colours=dict(cloth=(70, 36, 92), horn=(44, 26, 58))),
        shoes=dict(kind="plimsolls",
                   colours=dict(shoe=(178, 178, 186), rubber=(246, 246, 244), sole=(140, 140, 148), tab=(112, 112, 122), line=(112, 112, 122),
                                sock=(236, 236, 232), lace=(246, 246, 244)))),
    "andre": dict(
        bottom=dict(kind="slacks", pattern="chino", shade=(1.0, 0.97, 0.88), colours=dict(cloth=(73, 67, 25), horn=(48, 42, 20))),
        shoes=dict(kind="plimsolls",
                   colours=dict(shoe=(178, 178, 186), rubber=(246, 246, 244), sole=(140, 140, 148), tab=(112, 112, 122), line=(112, 112, 122),
                                sock=(236, 236, 232), lace=(246, 246, 244)))),
    "heitor": dict(
        bottom=dict(kind="slacks", pattern="chino", cut=dict(fall=1.0), shade=(1.0, 0.94, 0.86), colours=dict(cloth=(136, 100, 58), horn=(88, 62, 38))),
        shoes=dict(kind="plimsolls",
                   colours=dict(shoe=(40, 87, 116), rubber=(244, 243, 238), sole=(176, 180, 188), tab=(25, 57, 81), line=(25, 57, 81), sock=(236, 236, 232),
                                lace=(240, 240, 238)))),
    "peladeiro": dict(
        bottom=dict(kind="slacks", pattern="chino", shade=(0.96, 0.98, 1.0), colours=dict(cloth=(30, 30, 32), horn=(61, 60, 62))),
        shoes=dict(kind="plimsolls",
                   colours=dict(shoe=(36, 32, 27), rubber=(238, 236, 230), sole=(120, 116, 108), tab=(25, 22, 19), line=(25, 22, 19), sock=(70, 70, 74),
                                lace=(226, 224, 218)))),
    "seu-nelson": dict(
        bottom=dict(kind="slacks", pattern="chino", cut=dict(fall=1.0), shade=(0.96, 0.98, 1.0), colours=dict(cloth=(30, 30, 32), horn=(61, 60, 62))),
        shoes=dict(kind="plimsolls",
                   colours=dict(shoe=(34, 26, 28), rubber=(238, 238, 236), sole=(112, 112, 118), tab=(23, 18, 21), line=(23, 18, 21), sock=(70, 70, 74),
                                lace=(226, 226, 226)))),
    "vendedor-mate": dict(
        top=dict(kind="jersey", pattern="plain", shade=(0.80, 0.96, 1.0), colours=dict(cloth=(243, 124, 32), trim=(252, 240, 214))),
        bottom=dict(kind="bermudas", pattern="chino", shade=(0.92, 0.96, 1.0), colours=dict(cloth=(248, 245, 234), horn=(220, 214, 200))),
        shoes=dict(kind="plimsolls",
                   colours=dict(shoe=(186, 186, 190), rubber=(246, 246, 244), sole=(150, 150, 156), tab=(128, 128, 136), line=(128, 128, 136),
                                sock=(150, 152, 158), lace=(246, 246, 244)))),
    "bia": dict(
        top=dict(kind="jersey", pattern="palms", shade=(1.0, 0.88, 0.86), colours=dict(cloth=(30, 172, 186), palm=(250, 250, 246), trim=(250, 250, 246))),
        bottom=dict(kind="bermudas", pattern="chino", shade=(0.96, 0.98, 1.0), colours=dict(cloth=(23, 23, 23), horn=(64, 63, 58)), cut=dict(cuff=None)),
        shoes=dict(kind="cross_straps", colours=dict(shoe=(19, 19, 20), insole=(13, 13, 15), stitch=(85, 84, 84)))),
    "fabio": dict(
        bottom=dict(kind="trunks", pattern="plain", shade=(0.92, 1.0, 1.0), colours=dict(cloth=(204, 29, 35), cord=(146, 14, 22))),
        shoes=dict(kind="flipflops", colours=dict(shoe=(40, 40, 44), insole=(58, 58, 62), strap=(30, 30, 34)))),
    "banhista": dict(
        bottom=dict(kind="trunks", pattern="plain", shade=(0.96, 0.92, 1.0), colours=dict(cloth=(177, 241, 26), cord=(246, 246, 240))),
        shoes=dict(kind="flipflops", colours=dict(shoe=(34, 162, 240), insole=(64, 194, 255), strap=(0, 150, 226)))),
    "surfista": dict(
        bottom=dict(kind="trunks", pattern="waves", shade=(1.0, 0.94, 0.90), colours=dict(cloth=(30, 85, 101), cord=(18, 52, 62), wave=(238, 242, 240))),
        shoes=dict(kind="flipflops", colours=dict(shoe=(0, 130, 52), insole=(39, 158, 78), strap=(0, 121, 44)))),
    "tiao": dict(
        top=dict(kind="tank", pattern="plain", shade=(1.0, 0.95, 0.88), colours=dict(cloth=(243, 243, 238), trim=(28, 150, 158))),
        bottom=dict(kind="bermudas", pattern="leaves", shade=(0.94, 1.0, 0.96),
                    colours=dict(cloth=(32, 178, 187), leaf=(24, 111, 67), frond=(63, 157, 72), horn=(24, 88, 72))),
        shoes=dict(kind="flipflops", colours=dict(shoe=(238, 238, 232), insole=(246, 246, 240), strap=(236, 236, 232)))),
    "artista": dict(
        top=dict(kind="tank", pattern="plain", shade=(1.0, 0.95, 0.88), colours=dict(cloth=(243, 243, 238), trim=(76, 160, 52))),
        bottom=dict(kind="bermudas", pattern="leaves", shade=(0.94, 1.0, 0.96),
                    colours=dict(cloth=(79, 187, 32), leaf=(97, 112, 23), frond=(158, 135, 64), horn=(74, 62, 34))),
        shoes=dict(kind="flipflops", colours=dict(shoe=(238, 238, 232), insole=(246, 246, 240), strap=(236, 236, 232)))),
    "guia": dict(
        bottom=dict(kind="bermudas", pattern="chino", shade=(1.0, 0.96, 0.84), colours=dict(cloth=(31, 72, 190), horn=(27, 50, 125))),
        shoes=dict(kind="flipflops", colours=dict(shoe=(29, 41, 98), insole=(47, 67, 144), strap=(16, 32, 87)))),
    "mariana": dict(
        shoes=dict(kind="flipflops", colours=dict(shoe=(240, 112, 162), insole=(248, 160, 194), strap=(222, 98, 142)))),
    "ivone": dict(
        shoes=dict(kind="cross_straps", colours=dict(shoe=(255, 219, 0), insole=(222, 179, 6), stitch=(255, 255, 152)))),
    "sandra": dict(
        shoes=dict(kind="cross_straps", colours=dict(shoe=(240, 240, 234), insole=(214, 208, 196), stitch=(196, 190, 178)))),
    "dona-rosa": dict(
        shoes=dict(kind="cross_straps", colours=dict(shoe=(160, 88, 40), insole=(122, 64, 30), stitch=(226, 170, 112)))),
    "dona-marta": dict(
        shoes=dict(kind="cross_straps", colours=dict(shoe=(108, 76, 30), insole=(80, 54, 24), stitch=(190, 150, 92)))),
}
