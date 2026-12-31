"""
    License information: data/licenses/makehuman_license.txt

    New people for `toon_new`: data only. None of them is one of the forty-three of `toon_people`, none is made from a person, a file or a picture of any other program: each was thought up and written
    down here in words, in December 2026, and what is said by hand of a face was chosen by eye on our own heads.

    An entry has the words of `toon_people.PEOPLE`, and
      years, form     as in `toon_people.WORDS`
      face            what no word says: `row`, as a line of `toon_words.OWN`; and numbers laid over the finished ones: `head` (`toon_heads.FORM`), `eyes` (`toon_heads.LOOK`), `paint`
      finish          how hair and hair line are worked, as in `toon_people.OWN` (without it: by the kind of hair)
      in_dresses      a dress stays one in the three looks, too (that of the forty-three is there a T-shirt and shorts)
      taste           how they dress, as in `toon_wardrobe.TASTE`

    STYLE is what all new people share, and why they look friendlier than a head told in words alone: the corners of the mouth go up a little and its line is less of a bow, or a face at rest looks sullen; the
    nose of a woman is smaller; the lashes of a woman are longer towards the outer corner.
"""
from toon_people import (
    BLACK, BROWN, CORAL, CREAM, GOLD, GREY, INK, JET, NAVY, ORANGE, PINE, RED, SAND, TEAL, WHITE, WINE, checks, denim_shorts, dress, flipflops, jeans, sandals, shirt, shorts,
    sneakers, stripes, swim, tee, trousers, wears)

STYLE = {
    "female": dict(row=dict(head=dict(smile=0.035, nose=-0.02, wing=-0.015), eye=dict(open=0.05)), head=dict(relief=dict(corner_up=0.035, bow=-0.012)), eyes=dict(card=((0.040, 0.075, 0.165, 0.03, 0.995), ()))),
    "male": dict(row=dict(head=dict(smile=0.025)), head=dict(relief=dict(corner_up=0.030, bow=-0.008)))}

# Hair that falls straight (`toon_hair_rio.long_waves` without its swing): long, and cut at the jaw.
STRAIGHT = dict(swing=0.0, uneven=0.6, along=0.12, first_ones=10)
BOB = dict(swing=0.0, along=0.12, first_ones=10, hem=148.5, inward=2.0, wider=0.12, uneven=0.25)

NEW = {
    "nina": dict(
        name="Nina", job="baker", sex="female", years=27, form="slim, long neck, heart-shaped face, small nose, snub nose, large eyes, pointed chin",
        tone="fair-rosy", eyes="green", brows=dict(thick=0.85, arch=1.15, colour=(140, 70, 40)), scalp=dict(line="soft", colour=(140, 60, 32)), freckles=60,
        hair=dict(style="waves", colour=(160, 70, 36), tip=(200, 104, 56), long=31), finish=dict(scalp=dict(line="parted"), hair=dict(STRAIGHT, swing=0.045, hem=136.0)),
        face=dict(row=dict(face=(0.85, 0.88, 0.94, 1.03, 1.07, 1.05, 1, 1), head=dict(chin=-0.05, tip=-0.03, wing=-0.01), more=dict(nose_tip_up=0.5, nose_hollow=0.4), eye=dict(size=0.05), brows=dict(up=0.02)), paint=dict(lip=(232, 136, 124), lip_up=(206, 106, 96))),
        taste=("young", (70, 120, 96), CORAL),
        looks=dict(trabalho=wears(tee(stripes((WHITE, 2), ((70, 120, 96), 1))), trousers(SAND), sneakers(WHITE)),
                   casa=wears(tee((70, 120, 96)), jeans("light"), sneakers(WHITE)), praia=wears(*swim((70, 120, 96), edge=CREAM), flipflops((70, 120, 96), insole=WHITE)))),
    "aisha": dict(
        name="Aisha", job="architect", sex="female", years=34, form="tall, slim, long neck, long face, high cheekbones, full lips, broad nose, slanted eyes",
        tone="deep", eyes="dark", brows=dict(thick=1.0, arch=1.15, colour=INK), scalp=dict(line="soft", colour=INK),
        hair=dict(style="afro", colour=JET, tall=4.6, clump=1.2, grid=24), worn=dict(hoops=dict(size=2.2, colour=GOLD)),
        face=dict(row=dict(face=(1.0, 0.94, 0.90, 0.92, 1.0, 1.05, 1, 1), head=dict(chin=0.07, mouth=0.04, corner=0.02, nose=0.01), lips=(1.25, 1.2), cushion=(1.2, 1.2), eye=dict(open=-0.05, slant=0.02))),
        taste=("bold", (236, 170, 50), WINE), in_dresses=True,
        looks=dict(trabalho=wears(tee(CREAM), trousers(WINE), sneakers(WHITE)), casa=wears(dress((236, 170, 50)), shoes=sandals(BROWN)), praia=wears(*swim(WINE, edge=GOLD), flipflops(GOLD, insole=WINE)))),
    "yumi": dict(
        name="Yumi", job="illustrator", sex="female", years=24, form="short, slim, round face, small nose, flat nose, small mouth, slanted eyes, a little full cheeks",
        tone="fair", eyes="dark", brows=dict(thick=1.0, arch=0.8, colour=INK), scalp=dict(line="soft", colour=(40, 29, 30)),
        hair=dict(style="waves", colour=(44, 32, 34), long=13), finish=dict(scalp=dict(line="parted"), hair=dict(BOB)), worn=dict(glasses=dict(shape="round", colour=(120, 40, 50))),
        face=dict(row=dict(face=(1.0, 1.03, 1.10, 1.10, 1.06, 1.02, 1, 1), head=dict(chin=-0.07, nose=-0.02, tip=-0.05, corner=0.02, smile=0.03), eye=dict(open=-0.12, slant=0.03, lid=-0.9), brows=dict(up=0.025)), paint=dict(lip=(226, 120, 122), lip_up=(196, 92, 96))),
        taste=("young", (236, 150, 160), NAVY),
        looks=dict(trabalho=wears(tee(stripes((WHITE, 2), (NAVY, 1))), jeans("dark"), sneakers(RED)), casa=wears(tee((236, 150, 160)), denim_shorts("light"), sneakers(WHITE)),
                   praia=wears(*swim(NAVY, edge=WHITE), flipflops(NAVY, insole=WHITE)))),
    "greta": dict(
        name="Greta", job="bookseller", sex="female", years=62, form="tall, long face, narrow face, high cheekbones, thin lips, long nose, a little narrow eyes",
        tone="fair-rosy", eyes="blue", brows=dict(thick=0.8, arch=1.0, colour=(150, 140, 132)), scalp=dict(line="soft", colour=(140, 134, 128)),
        hair=dict(style="waves", colour=(148, 142, 136), tip=(182, 176, 170), long=13), finish=dict(scalp=dict(line="parted"), hair=dict(BOB, hem=150.0, wider=0.2)),
        face=dict(row=dict(face=(0.92, 0.92, 0.92, 0.93, 1.0, 1, 1, 1), head=dict(chin=0.06, nose=0.02, wing=-0.02, smile=0.02))),
        worn=dict(glasses=dict(shape="square", colour=(60, 70, 96))), taste=("classic", (70, 90, 130), CREAM),
        looks=dict(trabalho=wears(tee((70, 90, 130)), trousers(GREY), sneakers(BROWN)), casa=wears(tee(CREAM), jeans("blue"), sneakers(WHITE)), praia=wears(*swim(TEAL, edge=WHITE), flipflops(TEAL, insole=WHITE)))),
    "paloma": dict(
        name="Paloma", job="singer", sex="female", years=39, form="full, broad hips, large bust, square face, full lips, wide mouth, large eyes",
        tone="tanned", eyes="honey", brows=dict(thick=1.25, arch=1.1, colour=(44, 28, 22)), scalp=dict(line="soft", colour=(40, 26, 20)),
        hair=dict(style="ponytail", colour=(58, 38, 28), tip=(96, 60, 38), long=26, tie=RED), worn=dict(hoops=dict(size=2.0, colour=GOLD)),
        face=dict(row=dict(face=(1.18, 1.18, 1.14, 1.08, 1.02, 1, 1, 1), head=dict(corner=0.035, chin_wide=0.08, smile=0.03), lips=(1.0, 1.0), more=dict(jaw_corner=0.4)), paint=dict(lip=(196, 62, 66), lip_up=(170, 48, 54))),
        taste=("bold", RED, GOLD), in_dresses=True,
        looks=dict(trabalho=wears(dress(RED), shoes=sandals(GOLD)), casa=wears(tee(CORAL), jeans("dark"), sneakers(WHITE)), praia=wears(*swim(RED, edge=GOLD), flipflops(RED, insole=GOLD)))),
    "caio": dict(
        name="Caio", job="cook", sex="male", years=31, form="strong, broad shoulders, square face, strong jaw, broad chin, large nose, deep-set eyes",
        tone="olive", eyes="green", brows=dict(thick=1.35, arch=0.85, colour=(46, 30, 24)), scalp=dict(line="straight", colour=(52, 34, 26)), beard=dict(kind="full", strength=0.8, colour=(58, 38, 28)),
        hair=dict(style="short", colour=(60, 38, 28), way="back", lift=2.0, quiff=0.6),
        face=dict(row=dict(face=(1.22, 1.25, 1.18, 1.10, 1.03, 1, 1, 1), head=dict(corner_out=0.02, chin_wide=0.1, tip=0.03))), taste=("classic", (40, 70, 110), SAND),
        looks=dict(trabalho=wears(shirt(WHITE), trousers(BLACK), sneakers(BLACK)), casa=wears(tee((40, 70, 110)), jeans("dark"), sneakers(WHITE)), praia=wears(bottom=shorts((40, 70, 110), side=WHITE), shoes=flipflops(BLACK, insole=GREY)))),
    "kenji": dict(
        name="Kenji", job="musician", sex="male", years=27, form="tall, slim, long face, narrow face, high cheekbones, thin nose, slanted eyes, pointed chin",
        tone="fair", eyes="dark", brows=dict(thick=1.15, arch=0.8, colour=INK), scalp=dict(line="straight", colour=INK), hair=dict(style="short", colour=(42, 32, 32), way="front", lift=2.2, quiff=1.0),
        face=dict(row=dict(face=(0.84, 0.86, 0.90, 0.95, 1.02, 1.03, 1, 1), head=dict(chin=0.05), eye=dict(open=-0.20, slant=0.035, lid=-0.8))), taste=("young", (60, 60, 70), TEAL),
        looks=dict(trabalho=wears(tee(BLACK), jeans("black"), sneakers(WHITE)), casa=wears(tee(TEAL), jeans("black"), sneakers(WHITE)), praia=wears(bottom=shorts(TEAL, side=WHITE), shoes=flipflops(TEAL, insole=WHITE)))),
    "samuel": dict(
        name="Samuel", job="teacher", sex="male", years=63, form="full, broad shoulders, round face, full cheeks, broad nose, full lips, smiling mouth",
        tone="deep-warm", eyes="dark", brows=dict(thick=1.2, arch=1.0, colour=(150, 146, 142)), beard=dict(kind="full", strength=0.95, colour=(232, 226, 222)), hair=dict(style="bald"),
        worn=dict(glasses=dict(shape="round", colour=(60, 44, 34))), face=dict(row=dict(face=(1.12, 1.15, 1.15, 1.10, 1.04, 1, 1, 1), head=dict(smile=0.02, chin=-0.04))), taste=("classic", (150, 70, 50), CREAM),
        looks=dict(trabalho=wears(shirt((150, 70, 50)), trousers(SAND), sneakers(BROWN)), casa=wears(shirt(checks((60, 96, 90), (40, 66, 64), CREAM)), jeans("dark"), sneakers(BROWN)),
                   praia=wears(bottom=shorts((150, 70, 50), side=CREAM), shoes=flipflops(BROWN, insole=SAND)))),
    "malik": dict(
        name="Malik", job="dancer", sex="male", years=22, form="tall, athletic, oval face, soft jaw, high cheekbones, broad nose, very full lips, large eyes",
        tone="dark", eyes="brown", brows=dict(thick=1.0, arch=1.0, colour=INK), scalp=dict(line="straight", colour=INK), hair=dict(style="dreads", colour=(58, 38, 28), tip=(150, 100, 56), long=17),
        face=dict(row=dict(face=(0.92, 0.92, 0.95, 0.99, 1.02, 1.02, 1, 1), eye=dict(size=0.06, open=0.08), head=dict(chin=-0.03))), taste=("young", ORANGE, NAVY),
        looks=dict(trabalho=wears(tee(ORANGE), trousers(NAVY), sneakers(WHITE)), casa=wears(tee(WHITE), jeans("blue"), sneakers(ORANGE)), praia=wears(bottom=shorts(ORANGE, side=NAVY), shoes=flipflops(NAVY, insole=ORANGE)))),
    "olavo": dict(
        name="Olavo", job="gardener", sex="male", years=48, form="stout, round belly, broad face, full cheeks, round nose, large nose, small eyes",
        tone="fair-rosy", eyes="blue", brows=dict(thick=1.4, arch=0.9, colour=(150, 84, 44)), scalp=dict(line="receding", colour=(130, 72, 40)), beard=dict(kind="full", strength=0.85, colour=(168, 88, 44)),
        hair=dict(style="short", colour=(160, 84, 44), way="side", lift=1.4), face=dict(row=dict(face=(1.12, 1.14, 1.14, 1.12, 1.08, 1.02, 1, 1), more=dict(nose_tip_big=0.4))), taste=("classic", PINE, SAND),
        looks=dict(trabalho=wears(shirt(checks((150, 50, 44), (90, 34, 36), CREAM)), jeans("dark"), sneakers(BROWN)), casa=wears(tee(PINE), jeans("blue"), sneakers(BROWN)),
                   praia=wears(bottom=shorts(PINE, side=CREAM), shoes=flipflops(PINE, insole=SAND)))),
}
