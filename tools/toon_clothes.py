"""
    License information: data/licenses/makehuman_license.txt

    The clothes step of the pilot (`toon_pilot`): the outfit a character came with, cut and sewn anew on the body the step before left.

    The clothes of the cast lie on maps that stretch: stripes broke at the sides, the collars stood off the neck and every edge was as thin
    as paper. Here a garment is a few clean grids of threads (a trunk of two panels, sleeves, legs, a band, a collar) fitted to measures of the
    old garment and of the skin under it, as a tailor would do it. The same grids are laid flat in metres, so that a stripe is a straight line on
    the map and level on the body, and colour, seams, folds and shade are painted there by rule. No file is read: every shape and every
    colour is written here or measured on the character.

    Who wears what is in `toon_outfits`, in words; the words are looked up in the modules of the garments: `toon_tops` (what is on the trunk), `toon_legs` and
    `toon_shoes`, which stand on the library `toon_tailor`. All of them are numpy alone. This module puts a person's clothes together (`cut_and_painted`) and
    `apply` reads the character out of the scene and puts the new clothes in it. Who has no outfit keeps the old clothes.
"""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_drape  # noqa: E402
import toon_finer  # noqa: E402
import toon_hang  # noqa: E402
import toon_sculpt  # noqa: E402
import toon_sculpt_tops  # noqa: E402
import toon_slack  # noqa: E402
import toon_wrap  # noqa: E402
import toon_dresses  # noqa: E402
import toon_jackets  # noqa: E402
import toon_layers  # noqa: E402
import toon_legs  # noqa: E402
import toon_neck  # noqa: E402
import toon_outer  # noqa: E402
import toon_shoes  # noqa: E402
import toon_skirts  # noqa: E402
import toon_tops  # noqa: E402
import toon_prints  # noqa: E402
import toon_tailor  # noqa: E402
import toon_under  # noqa: E402
import toon_weave  # noqa: E402
from toon_bare import keep_bare  # noqa: E402, F401 - the pilot calls it with this step
from toon_outfits import OUTFITS  # noqa: E402
from toon_tailor import (  # noqa: E402
    SIZE, eased, UP, Rounds, Sheet, axes_of, but_the_chin, calmer, carried, dot, evened_weights, filled, flattened, follows, laid_on, larger, mesh_of, near, normals_of, notches_filled, open_rings, open_sky, pieces_of, places_of, rounds, samples, shaded,
    spots_beside, spread, standing, strongest, tucked, under_edge, unfolded, unit)

try:
    import toon_swim  # noqa: E402
except ModuleNotFoundError:
    # Swimwear is not in this repository: who asks for it is told so (`missing`), everybody else is dressed without it.
    toon_swim = SimpleNamespace(TOPS={}, BOTTOMS={})

# Where the words of an outfit are looked up.
GARMENTS = {"top": {**toon_tops.KINDS, **toon_jackets.KINDS, **toon_layers.KINDS, **toon_outer.KINDS, **toon_dresses.KINDS, **toon_swim.TOPS}, "bottom": {**toon_legs.KINDS, **toon_skirts.KINDS, **toon_swim.BOTTOMS}, "shoes": toon_shoes.KINDS}


# What an outfit tells of a garment beside its pattern, its colours and its cut.
TOLD = {"pattern": "pattern", "bands": "bands", "front": "front", "back": "back", "pocket": "pocket", "under": "inner"}
# How much light a garment throws back before it takes on the colour of the cloth ("Specular IOR Level"; 0.5, what Blender gives, is a smooth plastic). It is white light, from all of
# the sky: a red (206, 38, 48) came out with 57 of green and 70 of blue. Leather and rubber keep a little. A kind may say its own (`shine`).
SHINE = {"top": 0.0, "bottom": 0.0, "shoes": 0.2}
# How much weaker the lines of seams and edges are on white cloth than on dark, for the people who are dressed anew (see `toon_tailor.calmer`).
CALM = 0.70
# Folds on our own figures: how much deeper and broader than the tables tell (`toon_tailor.FOLDED`).
OUR_FOLDS = 1.9, 1.35
# The T-shirt under an open shirt nobody told the colour of.
WHITE = (244, 243, 240)
# How rough satin is: a garment whose cut says `satin`, how much it shines, has it instead of the roughness of its pattern.
SATIN = 0.56
# How far (metres) what is on the legs goes up at the least under a top that hangs over it. Of three centimetres as one stands nothing was left behind on who sits or squats: one saw a strip of the back.
# And never less far up than so much over the joints of the hips, where trousers end that are worn by themselves: about there who sits bends.
UNDER_TOP, OVER_HIPS = 0.062, 0.080


def shine_of(word, garment):
    """The shine of a garment of an outfit: what its kind says, or what its sort has."""
    return garment.get("cut", {}).get("satin", getattr(GARMENTS[word][garment["kind"]], "shine", SHINE[word]))


# ---- the clothes of a person

def evenly_woven(cloth, m):
    """The legs of trousers that lie close to the leg laid flat anew, each thread by its own way up. By that of the side seam alone, which the front of a thigh does not run along, the cloth on the map was drawn
    out over the thigh to three times its length, and its weave to a wavy ring."""
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        flattened(cloth, (name,), {name: unit(np.gradient(cloth.at[grid], axis=0))}, grid[0], {name: grid.shape[1] // 2}, 5.0)


def gathered_in(cloth, look, over=0.050, off=0.0050):
    """The ends of trousers that are in rubber boots, laid close round the shin: right over the rim, within `over` metres, what is too much of the leg is taken together in a few soft folds. As wide in the shaft as
    they hang, the boot that goes round them was a bucket."""
    foot, knee, skin = look.joints["LeftFoot"], look.joints["LeftLeg"], look.skin
    rim = foot[2] + toon_shoes.SHOES["wellingtons"]["tall"] * (knee[2] - foot[2])
    some = np.unique(np.concatenate([piece.grid[piece.grid >= 0] for piece in cloth.pieces.values()]))
    some = some[cloth.at[some, 2] < rim + over]
    shin = SimpleNamespace(points=skin.points, triangles=skin.triangles[(skin.points[skin.triangles][..., 2] < knee[2] + 0.05).all(axis=1)])
    triangle, shares, place = near(cloth.at[some], shin, 8)
    way = unit((shares[:, :, None] * skin.normals[shin.triangles[triangle]]).sum(axis=1))
    much = eased((rim + over - cloth.at[some, 2]) / over)
    side = np.sign(cloth.at[some, 0])
    turn = np.arctan2(*(cloth.at[some, :2] - np.stack([side * (foot[0] + knee[0]) / 2, 0 * side + (foot[1] + knee[1]) / 2], axis=1)).T)
    folds = 0.0026 * np.cos(6 * turn + side) * np.exp(-((cloth.at[some, 2] - rim - 0.022) / 0.014) ** 2)
    far = np.maximum(dot(cloth.at[some] - place, way), 0)
    cloth.at[some] += (folds - much * np.maximum(far - off, 0))[:, None] * way


def into_a_boot(look, garment, how):
    """The measures of long trousers whose ends are in rubber boots, or those they had: from the knee down close to the leg, and ending in the middle of the shaft. (Hung over it they left of a boot nothing but
    its foot, and that was a lump.)"""
    if not garment or garment["kind"] != "wellingtons" or not how.get("loose") or how.get("creased"):
        return how
    foot, knee = look.joints["LeftFoot"], look.joints["LeftLeg"]
    table = toon_legs.WIDE if how["loose"] == "wide" else how["loose"]
    # (Close to it from over the rim on: that is a third of the way down the shin, and the shaft goes round what is in it.)
    close = lambda level, wide: wide + (min(wide, 5.0) - wide) * float(eased((level - 0.92) / 0.30))
    # (`over` is a share of the height of who wears them.)
    floor, tall = look.skin.points[:, 2].min(), np.ptp(look.skin.points[:, 2])
    return {**how, "loose": tuple((level, close(level, wide), nearer * (1 - float(eased((level - 0.92) / 0.30)))) for level, wide, nearer in table), "longer": 0.0, "cuff": None,
            "over": (foot[2] - floor + 0.30 * (knee[2] - foot[2])) / tall, "falls": 0.0, "hangs": 0.0, "room": 0.003,
            # (Shorter, so with fewer threads: as many as down to the shoe lay so close at the top of the thigh that they ran into each other, and the weave was drawn out there to a wavy ring.)
            "low": int(round(0.68 * how["low"]))}


def cut_all(look):
    """What a person wears on the trunk and on the legs, cut: {"top", "bottom": (`Cloth`, its cut, the measures)}, each only if they wear one. The top comes
    first: what is on the legs goes up under it and keeps inside of it. And a long leg goes round the shoe it ends on."""
    outfit, made, over = OUTFITS[look.name], {}, None
    measures = lambda kind, garment: {**kind.how[look.sex], **garment.get("cut", {}), **{name: garment[word] for word, name in TOLD.items() if word in garment}, "colours": garment["colours"]}
    if "top" in outfit:
        kind = GARMENTS["top"][outfit["top"]["kind"]]
        how = measures(kind, outfit["top"])
        if toon_tops.for_sport(outfit):
            how["sport"] = True
        if "bottom" not in outfit and look.bottom:
            # What stays on the legs as it was has no skin above its edge: the top has to come down over it.
            how["covers"] = max(open_rings(look.bottom), key=lambda ring: ring[:, 2].mean())[:, 2].min() - 0.015
        cloth, over = kind.cut(look, how)
        over.goes_over = getattr(look, "whole", False) and "thick" in how
        over.belly = bool(how.get("paunch"))
        if over.goes_over and "bottom" in outfit and outfit["bottom"]["kind"] in toon_legs.KINDS and not hasattr(over, "lapel"):
            toon_tops.room_for_the_hips(cloth, over, how, look)
        made["top"] = cloth, over, how
    if "bottom" in outfit:
        kind = GARMENTS["bottom"][outfit["bottom"]["kind"]]
        how = measures(kind, outfit["bottom"])
        # (No modelled folds in a rubber boot: the shaft goes round what is in it, and stood open like a funnel round them.)
        how = how if (outfit.get("shoes") or {}).get("kind") == "wellingtons" else toon_sculpt.asked(outfit["bottom"]["kind"], how)
        if over and getattr(look, "whole", False) and "waist_in" in how and not how.get("belted"):
            # A long shirt ends near the fork, and there is no hip to cut trousers on so low: under it they go up farther.
            # (What lies on the skin, as swimwear, says itself where it ends.)
            how["waist_in"] = max(how["waist_in"], *((UNDER_TOP, look.joints["LeftUpLeg"][2] + OVER_HIPS - over.hem) if how["waist_in"] > 0 else ()), fork_of(look) + 0.080 - over.hem)
        if over and not {"over", "over_knee", "belted"} & set(how):
            # (What is cut from the body itself goes up under the top by its own measures.)
            look.bottom = toon_legs.raised(look, over, over.hem + how["waist_in"])
        booted = into_a_boot(look, outfit.get("shoes"), how)
        made["bottom"] = (*kind.cut(look, booted, over, None if booted is not how else toon_shoes.in_a_leg(look, outfit.get("shoes"))), booted)
        if booted is not how:
            gathered_in(made["bottom"][0], look)
            evenly_woven(*made["bottom"][:2])
            # What the shaft of the boot has to go round.
            leg = made["bottom"][0]
            faces = leg.triangles()
            look.in_boot = SimpleNamespace(points=leg.at.copy(), triangles=faces[(leg.at[faces][..., 0] > 0).all(axis=1)])
    if {"top", "bottom"} <= set(made) and "under hem" in made["top"][0].pieces:
        toon_jackets.blouse_in(made["top"][0], made["bottom"][0])
    for _, cut, _ in made.values():
        cut.whole = getattr(look, "whole", False)
    if hangs(look, made):
        toon_tops.over_the_legs(*made["top"], made["bottom"][0])
    elif "bottom" in made and made["bottom"][2].get("belted"):
        # (Only the trunk of it: a sleeve that hangs beside the belt was squeezed under it from the elbow down, and stood out like a wing.)
        top = made["top"][0]
        sleeves = np.setdiff1d(np.arange(len(top.at)), toon_tops.of_the_trunk(top))
        stays = top.at[sleeves].copy()
        toon_skirts.tucked_in(*made["top"][:2], *made["bottom"][:2])
        top.at[sleeves] = stays
    return made


def hangs(look, made):
    """Whether a top of cloth hangs over what is on the legs of a person with whole skin. (Swimwear lies on the skin, and has neither a thickness of its own nor a hem.)"""
    return {"top", "bottom"} <= set(made) and getattr(look, "whole", False) and "thick" in made["top"][2] and not made["bottom"][2].get("belted")


def fork_of(look):
    """The height of the skin between the legs."""
    at = look.skin.points
    middle = at[(np.abs(at[:, 0]) < 0.012) & (at[:, 2] > look.joints["LeftLeg"][2] + 0.05)]
    return middle[:, 2].min()


def inks(garment):
    """The colours of a garment by their names, with those of what is worn under it. Buttons nobody told the colour of are a little darker than their cloth, on white cloth hardly."""
    own = garment["colours"]
    darker = lambda cloth: tuple((0.80 + 0.14 * (sum(cloth) / 765) ** 2) * part for part in cloth)
    colours = {"button": darker(own["cloth"]), "under": WHITE, **own}
    drawn = sorted((sum(own[word]), word) for word in ("cloth", "dark", "light", "stripe", "line") if word in own)
    if {"dark", "line"} & set(own) and drawn[-1][0] > 700 and sum(colours["button"]) > 600 and drawn[0][0] < 450:
        # Pale buttons on a check with white in it were gone wherever one fell on that: there they are of its darkest thread.
        colours["button"] = tuple(0.80 * part for part in own[drawn[0][1]])
    # (The thread a button is sewn on with, darker than that or, on a dark one, paler; the metal of a zip.)
    horn = colours["button"]
    colours["button thread"] = tuple(0.42 * part for part in horn) if sum(horn) > 210 else tuple(70 + 0.8 * part for part in horn)
    colours["zip metal"] = own.get("zip") or (206, 208, 214)
    if "under" in garment:
        inner = garment["under"]["colours"]
        colours.update({"under": inner["cloth"], "under button": inner.get("button", darker(inner["cloth"])), "under collar": toon_jackets.collar_of(garment["under"])})
    return colours


def cut_and_painted(look, size=SIZE):
    """The clothes of this person but the shoes: {"top", "bottom": what the scene needs of each}, their maps `size` points wide."""
    outfit, hung, made = OUTFITS[look.name], hung_on(look), {}
    for word, part in hung.items():
        colours = inks(outfit[word])
        sheet = laid_out(part, colours, size)
        pattern = painted(hung, word, outfit[word], sheet, colours)
        made[word] = SimpleNamespace(cloth=part.cloth, sheet=sheet, cut=part.cut, how=part.how, rough=SATIN if part.how.get("satin") else pattern.rough, follow=toon_prints.riding(part.cloth, part.follow))
    return made


def hung_on(look):
    """The clothes of this person but the shoes, cut and hung, before any paint: {"top", "bottom": the cloth, its cut, the measures, the weights, how much light comes to each
    place (0..1)}. Nothing here asks what colour or which pattern a garment has, or how large its map is."""
    cuts, hung = cut_all(look), {}
    ways = goings(look, cuts)
    if "bottom" in cuts and getattr(look, "whole", False) and not getattr(cuts["bottom"][1], "short", True):
        toon_legs.shut_below(*cuts["bottom"][:2], standing(cuts["bottom"][0].at, ways["bottom"], look))
    if hangs(look, cuts) and not hasattr(cuts["top"][1], "lapel"):
        # (A jacket is cut round at its corners.)
        toon_tops.level_hem(*cuts["top"][:2], standing(cuts["top"][0].at, ways["top"], look), cuts["top"][2].get("tail", (0.0, 2)), bell=bool(cuts["top"][2].get("swing")))
        if hasattr(cuts["bottom"][1], "left"):
            toon_tops.on_the_seat(*cuts["top"], cuts["bottom"][0], look)
        toon_tops.over_the_legs(*cuts["top"], cuts["bottom"][0])
        if getattr(look, "whole", False) and hasattr(cuts["bottom"][1], "left"):
            toon_tops.to_the_figure(*cuts["top"], cuts["bottom"][0], look, ways["top"], ways["bottom"])
        if cuts["bottom"][2].get("bow") == "over":
            own, beside = toon_legs.tied_over(cuts["bottom"][0], cuts["top"][0])
            ways["bottom"][own] = ways["top"][beside]
    if "top" in cuts and cuts["top"][2].get("ribbed"):
        toon_layers.gathered(*cuts["top"], cuts["bottom"][0] if "bottom" in cuts else None, look, ways["top"], ways.get("bottom"))
    if hangs(look, cuts) and "hem" in cuts["top"][0].pieces and not hasattr(cuts["top"][1], "lapel"):
        toon_tops.folded_again(*cuts["top"][:2], cuts["top"][2]["thick"])
        if hasattr(cuts["bottom"][1], "left"):
            ways["top"] = toon_tops.on_the_lap(*cuts["top"], ways["top"], cuts["bottom"][0], ways["bottom"], look)
    if hangs(look, cuts) and getattr(cuts["bottom"][1], "lap", False) and "front" in cuts["top"][0].pieces:
        ways["bottom"] = toon_legs.under_the_shirt(*cuts["bottom"][:2], look, ways["bottom"], cuts["top"][0], ways["top"])
    if hangs(look, cuts) and hasattr(cuts["bottom"][1], "left") and "front" in cuts["top"][0].pieces:
        toon_legs.one_side(*cuts["bottom"][:2], cuts["top"][0], look, ways["bottom"], ways["top"])
    apron = cuts["top"][2].get("apron") if "top" in cuts and "bottom" in cuts else None
    tie = lambda: toon_layers.tied_over(*cuts["top"], ways["top"], cuts["bottom"][0], ways["bottom"], look)
    if apron and not apron.get("pleats"):
        ways["top"] = tie()
    if "top" in cuts and getattr(cuts["top"][1], "skirt", None):
        # A dress is level at its hem as well.
        toon_tops.level_hem(*cuts["top"][:2], standing(cuts["top"][0].at, ways["top"], look), high=cuts["top"][1].skirt, mean=True)
    for word in ("bottom", "top"):
        if word in cuts and cuts[word][2].get("simulated"):
            below = [(standing(cuts["bottom"][0].at, ways["bottom"], look), cuts["bottom"][0].triangles())] if word == "top" and "bottom" in cuts else []
            if word == "bottom" and "top" in cuts and cuts["bottom"][2].get("belted"):
                # (What is tucked in under a belt lies under it.)
                places, faces = standing(cuts["top"][0].at, ways["top"], look), cuts["top"][0].triangles()
                high = standing(cuts["bottom"][0].at, ways["bottom"], look)[np.unique(cuts["bottom"][0].pieces["band"].grid), 2].max() if "band" in cuts["bottom"][0].pieces else -np.inf
                below = [(places, faces[(places[faces, 2] < high).all(axis=1)])]
            band = cuts["bottom"][0].pieces.get("band") if word == "top" and below and cuts["bottom"][2].get("belted") else None
            toon_drape.simulated(*cuts[word], ways[word], look, below, None if band is None else below[0][0][np.unique(band.grid), 2].max())
        elif word == "top" and word in cuts and cuts[word][2].get("modelled"):
            toon_sculpt_tops.modelled(*cuts[word], ways[word], look)
        elif word == "top" and word in cuts and cuts[word][2].get("slack"):
            toon_slack.loosened(*cuts[word], ways[word], look)
        elif word in cuts and cuts[word][2].get("finer"):
            if word == "top" and cuts[word][2].get("zips") and "bottom" in cuts and hasattr(cuts["bottom"][1], "left"):
                toon_outer.over_the_band(cuts[word][0], look, ways[word], cuts["bottom"][0], ways["bottom"])
            if hasattr(cuts[word][0], "hangs"):
                toon_hang.hung(cuts[word][0], ways[word], look, cuts[word][2])
            else:
                cuts[word][0].finer = toon_finer.parted(cuts[word][0])
            if cuts[word][2].get("sleeve_slack") and hasattr(cuts[word][0], "finer") and "left" in cuts[word][0].pieces:
                toon_slack.sleeves_loosened(*cuts[word], look)
        elif word in cuts and cuts[word][2].get("sculpted"):
            hem = cuts["top"][0].pieces["front"].grid[0] if "top" in cuts and "front" in cuts["top"][0].pieces else []
            toon_sculpt.sculpted(*cuts[word], ways[word], look, standing(cuts["top"][0].at[hem], ways["top"][hem], look)[:, 2].min() if len(hem) else np.inf)
    if apron and apron.get("pleats"):
        # (One that lies close is tied on last: what is under it has its folds by now, and came through it in specks.)
        ways["top"] = tie()
    around = np.concatenate([samples(look.skin, 1)] + [samples(SimpleNamespace(points=cloth.at, triangles=cloth.triangles())) for cloth, _, _ in cuts.values()])
    for word, (cloth, cut, how) in cuts.items():
        light = open_sky(cloth.at, cloth.normals(), around)[:, None]
        edges = cloth.edges()
        for _ in range(3):
            light = light + 0.5 * (cloth.mean(light, edges) - light)
        if hasattr(cloth, "fallen"):
            # (The sky a fold hides in its own hollow is left out in part: it stained the cloth.)
            light = 1 - 0.6 * (1 - light)
        # An edge that stands off what is under it catches the light: the shade lies beside it, not on it.
        for rim, inside in getattr(cut, "rims", []):
            light[rim] = np.maximum(light[rim], light[inside])
        # What one looks at in an opening keeps only a part of the shade in there.
        for name, share in getattr(cut, "lit", {}).items():
            some = np.unique(cloth.pieces[name].grid)[1 if (cloth.pieces[name].grid < 0).any() else 0:]
            light[some] = 1 - share * (1 - light[some])
        cut.stood = standing(cloth.at, ways[word], look)
        hung[word] = SimpleNamespace(cloth=cloth, cut=cut, how=how, follow=ways[word], light=light, calm=CALM if getattr(look, "whole", False) else 0.0,
                                     over=list(getattr(cut, "over", [])))
    return hung


def laid_out(part, colours, size=SIZE, like=None):
    """The map of a garment (one of `hung_on`) before it is painted, `size` points wide: its pieces side by side, and for each point the place of the cloth there, at rest and as one
    stands, and the light on it. Those are taken from `like`, a map of the same cut and size, if there is one."""
    cloth, tint = part.cloth, lambda name: np.array(colours[name if name in colours else "cloth"], np.float32) / 255
    sheet = Sheet(cloth, tint("inside" if "inside" in colours else "cloth"), {name: tint(name) for name in sorted(set(cloth.plain.values()) - {None})}, size=size)
    sheet.calm = part.calm
    if like is None:
        places, there = spread(sheet, np.concatenate([cloth.at, part.light, part.cut.stood], axis=1))
        sheet.places, sheet.stood, sheet.there, sheet.light = places[..., :3], places[..., 4:], there, np.where(there, places[..., 3], 1.0)
    else:
        sheet.places, sheet.stood, sheet.there, sheet.light = like.places, like.stood, like.there, like.light
    return sheet


def painted(hung, word, garment, sheet, colours, how=None):
    """Paints the map of a garment as the outfit tells (`garment`); what of the table of its kind was used comes back."""
    part, pattern = hung[word], GARMENTS[word][garment["kind"]].patterns[garment["pattern"]]
    # (A painter adds the edges it knows of to those of the cut, and may be called again.)
    part.cut.over = list(part.over)
    pattern.paint(sheet, part.cloth, part.cut, how or part.how, colours)
    if "apron" in part.cloth.pieces:
        toon_layers.paint_apron(sheet, part.cloth, part.how, colours)
    toon_weave.dyed(sheet, toon_weave.dye_of(sheet, part.cloth, toon_weave.fabric_of(garment["kind"], part.how)))
    before = sheet.colour.copy()
    in_the_light(hung, word, garment, sheet, pattern)
    sheet.colour = before * clean_shade(before, sheet.colour / np.maximum(before, 1e-4))
    if hasattr(part.cloth, "fallen"):
        toon_drape.told_on(sheet, part.cloth)
    if part.how.get("gathered") and word == "top" and hasattr(part.cut, "knot"):
        toon_wrap.from_the_knot(sheet, part)
    if part.how.get("wrapped") and word == "top":
        toon_wrap.told_on(sheet, part, hung.get("bottom"))
    if hasattr(getattr(part.cloth, "hangs", None), "stood"):
        toon_hang.told_on(sheet, part.cloth)
    if hasattr(part.cloth, "modelled"):
        toon_sculpt_tops.told_on(sheet, part.cloth)
    if hasattr(part.cloth, "slack"):
        toon_slack.told_on(sheet, part.cloth)
    if hasattr(part.cloth, "sculpted"):
        toon_sculpt.told_on(sheet, part.cloth, part.how)
    edged(hung, word, sheet)
    return pattern


def clean_shade(colour, shade):
    """The shade that lies on cloth of a `colour` (both maps, x 3): on white and pale cloth lighter and cooler, for what light comes into a fold there is that of the sky and of the cloth beside it. The warm grey that
    gives a coloured shirt its depth was a stain on a white one."""
    pale = eased((colour.min(axis=-1, keepdims=True) - 0.60) / 0.20)
    dark = 1 - shade
    clean = np.maximum(dark.mean(axis=-1, keepdims=True), 0) * np.float32((0.77, 0.73, 0.65)) + np.minimum(dark, 0)
    return (1 - (1 - pale) * dark - pale * np.where(dark.mean(axis=-1, keepdims=True) > 0, clean, dark)).astype(np.float32)


def in_the_light(hung, word, garment, sheet, pattern):
    """The shade of the folds and of what stands over the cloth, and the cloth itself (`toon_weave`)."""
    if getattr(hung[word].cut, "soft", None):
        toon_tops.softly_folded(sheet, hung[word].cloth, hung[word].cut)
    shaded(sheet, larger(sheet.light), garment.get("shade", (1.0, 1.0, 1.0)), hollow=pattern.hollow, back=getattr(pattern, "back", 1.0))
    # Last: the shade of the folds is taken from the relief, and the ribs of a cloth are none.
    toon_weave.laid_on(sheet, hung[word].cloth, toon_weave.fabric_of(garment["kind"], hung[word].how))


def edged(hung, word, sheet):
    """The shade right under the edges that lie over the cloth."""
    cut = hung[word].cut
    for line in getattr(cut, "over", []):
        under_edge(sheet, line, *getattr(cut, "shade_over", ()))
    if word == "bottom" and "top" in hung and not hung[word].how.get("belted"):
        # The hem of the top throws its shade on what goes up under it. (That of a bodice lies inside of the skirt: its shade came through as a dirty line under the belt.)
        over = hung["top"].cut
        under_edge(sheet, hung["top"].cloth.at[np.concatenate([over.front[0], over.back[0, 1:]])], wide=0.014)


# ---- the paint taken apart: the same garment in other colours, at once

# How strong an ink is while the paint is taken apart: what makes cloth paler, as the washing of denim does, must not come up to white there.
FAINT = 0.25


def slots(how, colours):
    """Every colour a garment is painted with, each by a name of its own: those of the outfit (see `inks`), those of its bands and those of what is worn under it."""
    out = dict(colours)
    for number, (_, _, band) in enumerate(how.get("bands", ())):
        out.update({f"band {number} {name}": colour for name, colour in band["colours"].items()} if isinstance(band, dict) else {f"band {number}": band})
    if isinstance(how.get("inner"), dict):
        out.update({f"inner {name}": colour for name, colour in how["inner"]["colours"].items()})
    return {name: colour for name, colour in out.items() if np.shape(colour) == (3,)}


def filled_in(how, colours, values):
    """The measures and the colours of a garment with other values in their slots, as its painter wants them."""
    take = lambda front, some: {name: values.get(front + name, colour) for name, colour in some.items()}
    how = {**how, "colours": take("", how["colours"])}
    if "bands" in how:
        how["bands"] = [(low, high, {**band, "colours": take(f"band {number} ", band["colours"])} if isinstance(band, dict) else values[f"band {number}"])
                        for number, (low, high, band) in enumerate(how["bands"])]
    if isinstance(how.get("inner"), dict):
        own = how["inner"]
        how["inner"] = {**own, "colours": take("inner ", own["colours"])}
        if own["pattern"] != "plain" and "collar" not in own["colours"]:
            # The painter would look for the lightest of these.
            how["inner"]["colours"]["collar"] = values["under collar"]
    return how, take("", colours)


def taken_apart(hung, word, garment, size=SIZE, like=None):
    """The paint of a garment as sums of its colours, by the painter that makes the file: `names` of the inks, how much of each lies on every point of the map (`shares`, size x size x
    inks), what has colours of its own, like a printed picture (`rest`, size x size x 3), the shade along the seams (`lines`), that of folds and sky (`shade`), that under the edges
    (`over`), and the `sheet`, whose bump is that of the garment. The painter runs once with every ink black and once for every three of them, one red, one green, one blue."""
    part, colours, pattern = hung[word], inks(garment), GARMENTS[word][garment["kind"]].patterns[garment["pattern"]]
    names = list(slots(part.how, colours))
    shares, rest = np.zeros((size, size, len(names)), np.float32), None
    for start in range(-3, len(names), 3):
        values = {name: (0.0, 0.0, 0.0) for name in names}
        for number, name in enumerate(names[start:start + 3] if start >= 0 else ()):
            values[name] = tuple(255 * FAINT * np.eye(3)[number])
        how, mine = filled_in(part.how, colours, values)
        sheet = laid_out(part, mine, size, like)
        like, sheet.lines, part.cut.over = sheet, np.zeros((size, size), np.float32), list(part.over)
        pattern.paint(sheet, part.cloth, part.cut, how, mine)
        if "apron" in part.cloth.pieces:
            toon_layers.paint_apron(sheet, part.cloth, how, mine)
        if start < 0:
            dye = toon_weave.dye_of(sheet, part.cloth, toon_weave.fabric_of(garment["kind"], part.how))
        toon_weave.dyed(sheet, dye)
        if start < 0:
            rest, lines, first = sheet.colour, sheet.lines, sheet
            sheet.colour = np.ones((size, size, 3), np.float32)
            in_the_light(hung, word, garment, sheet, pattern)
            shade, sheet.lines = sheet.colour, np.zeros((size, size), np.float32)
            edged(hung, word, sheet)
            over = sheet.lines
        else:
            here = names[start:start + 3]
            shares[..., start:start + len(here)] = ((sheet.colour - rest) / FAINT)[..., :len(here)]
    return SimpleNamespace(names=names, shares=shares, rest=rest if rest.any() else None, lines=lines, shade=shade, over=over, calm=part.calm, sheet=first, rough=pattern.rough)


def coloured(apart, how, colours):
    """The map of a garment (size x size x 3, 0..1) in the colours it is told, out of its paint taken apart: what `cut_and_painted` paints, to a point or two of 255."""
    told = slots(how, colours)
    colour = apart.shares @ (np.array([told[name] for name in apart.names], np.float32) / 255)
    if apart.rest is not None:
        colour += apart.rest
    colour *= (1 - apart.lines * calmer(apart, colour))[..., None]
    colour *= clean_shade(colour, apart.shade)
    colour *= (1 - apart.over * calmer(apart, colour))[..., None]
    return colour


def goings(look, cuts):
    """The weights of the clothes, {"top", "bottom": places x bones}. The hem of a top goes as the trousers it hangs over: there is no skin under either, and what each took from its
    old garment let the waistband come out at the back as soon as the hips tipped."""
    ways = {word: follows(cloth, look, word) for word, (cloth, _, _) in cuts.items()}
    below = GARMENTS["bottom"][OUTFITS[look.name]["bottom"]["kind"]] if "bottom" in ways else None
    if hasattr(below, "goes"):
        # A skirt is drawn on who stands by weights of its own; with others it was not what had been drawn, and lay in a fold in the middle of the front.
        ways["bottom"] = below.goes(*cuts["bottom"][:2], look, ways["bottom"])
    if "bottom" in ways and getattr(look, "whole", False) and getattr(cuts["bottom"][1], "of_body", False) and not cuts["bottom"][1].short:
        ways["bottom"] = toon_legs.off_the_foot(ways["bottom"], cuts["bottom"][1], look.bones)
    if "bottom" in ways and getattr(look, "whole", False) and OUTFITS[look.name]["bottom"]["kind"] in toon_legs.ON_THE_LAP:
        ways["bottom"] = toon_legs.on_the_lap(*cuts["bottom"][:2], look, ways["bottom"])
    kind = GARMENTS["top"][OUTFITS[look.name]["top"]["kind"]] if "top" in ways else None
    # (A long coat asks what it hangs over: `toon_outer.beside_the_arms`.)
    look.worn_below = SimpleNamespace(points=cuts["bottom"][0].at, triangles=cuts["bottom"][0].triangles(), weights=ways["bottom"]) if "bottom" in ways else None
    if getattr(cuts["top"][0] if "top" in cuts else None, "evened", False) is True or (hangs(look, cuts) and hasattr(cuts["bottom"][1], "left") and toon_tops.falls_soft(*cuts["top"][1:])):
        # What is formed on who stands has to know how it will go then: a share of the forearms, taken away only later, had moved its sides by two centimetres.
        cloth = cuts["top"][0]
        ways["top"] = armless(ways["top"], cloth.at, np.unique(cloth.triangles("front", "back")), look)
    if hasattr(kind, "goes"):
        # A dress says by itself how its skirt goes with the legs.
        ways["top"] = kind.goes(*cuts["top"][:2], look, ways["top"])
    elif kind:
        cloth, low = cuts["top"][0], look.bottom
        if "bottom" in ways:
            low = SimpleNamespace(points=cuts["bottom"][0].at, triangles=cuts["bottom"][0].triangles(), weights=ways["bottom"])
        if low:
            # (A shirt over a belly hangs well before the thighs, and yet they lift it as they come forward.)
            ways["top"] = strongest(carried(cloth.at, ways["top"], low, *((0.030, 0.060) if getattr(look, "whole", False) else (0.016, 0.030))))
        if getattr(look, "whole", False):
            if "thick" in cuts["top"][2] and hasattr(cuts["top"][1], "left"):
                ways["top"] = toon_tops.with_the_arm(cloth, cuts["top"][2], ways["top"])
            hip = look.joints["LeftUpLeg"][0]
            ways["top"] = strongest(on_both_legs(cloth.at, ways["top"], look.bones, hip))
            if getattr(cuts["bottom"][1] if "bottom" in cuts else None, "lap", False) and "front" in cloth.pieces:
                # (A shirt over a belly is near to the lap in some places and not in the next: it came up in dents.)
                close = eased((cloth.at[cloth.pieces["front"].grid[0], 2].max() + 0.16 - cloth.at[:, 2]) / 0.06)[:, None]
                ways["top"] = (1 - close) * ways["top"] + close * evened_weights(cloth, ways["top"], rounds=24)
                ways["top"] = strongest(ways["top"])
            if "bottom" in ways and not hasattr(below, "goes"):
                # So does the seat it hangs over, or that came out under the hem in the middle of the back; at the fork each leg is by itself.
                at, own = cuts["bottom"][0].at, ways["bottom"]
                above = eased((at[:, 2] - fork_of(look)) / 0.05)[:, None]
                ways["bottom"] = strongest((1 - above) * own + above * on_both_legs(at, own, look.bones, hip))
    if "top" in ways and "bottom" in cuts and cuts["bottom"][2].get("belted") and "band" in cuts["bottom"][0].pieces:
        # What is tucked in under a belt goes as the belt: with its own weights a corner of it came out over that at the side, as the arms came down.
        cloth, low = cuts["top"][0], cuts["bottom"][0]
        band = SimpleNamespace(points=low.at, triangles=low.triangles("band"))
        some = toon_tops.of_the_trunk(cloth)
        some = some[np.isfinite(cloth.at[some]).all(axis=1) & (cloth.at[some, 2] < low.at[np.unique(low.pieces["band"].grid), 2].max() + 0.040)]
        if len(some):
            triangle, shares, _ = near(cloth.at[some], band)
            much = (1 - eased((cloth.at[some, 2] - low.at[np.unique(low.pieces["band"].grid), 2].max()) / 0.040))[:, None]
            ways["top"][some] = strongest((1 - much) * ways["top"][some] + much * (shares[:, :, None] * ways["bottom"][band.triangles[triangle]]).sum(axis=1))
    if hasattr(kind, "settles"):
        # A jacket gives way to the arms that hang beside it.
        kind.settles(*cuts["top"][:2], look, ways["top"])
    return ways


def on_both_legs(at, follow, bones, wide):
    """The weights of a top whose hem hangs down to the legs. How much of a place goes with the legs stays as it is, but from the one leg to the other it changes evenly, `wide` to both sides
    of the middle (from hip joint to hip joint): a shirt is one cloth, and with each half on a leg of its own the hem broke in two behind."""
    left, right = (np.array([bone.startswith(side) and "Leg" in bone for bone in bones]) for side in ("Left", "Right"))
    share = eased(0.5 + 0.5 * at[:, 0] / wide)
    both, middle = follow[:, left | right].sum(axis=1), np.abs(at[:, 0]) < wide
    out = follow.copy()
    out[np.ix_(middle, left | right)] = 0
    out[middle, bones.index("LeftUpLeg")] = (both * share)[middle]
    out[middle, bones.index("RightUpLeg")] = (both * (1 - share))[middle]
    return out


def covering(made):
    """The garments as `tucked` wants them: only what covers, and the places of the rounds the skin comes out of. What looks at the skin is no cover, and skin that is well under it would count
    as far over it: the folded edges, a rolled hem, what closes a wide leg inside."""
    out = []
    for word, part in made.items():
        names = [name for name in part.cloth.pieces if name.split(" ")[0] in ("front", "back", "left", "right", "band", "bib") and not {"hem", "cuff", "inside"} & set(name.split(" "))]
        bare, whole = bool(getattr(part.cut, "edges", None)), getattr(part.cut, "whole", False)
        # Of whole skin the trunk goes in under the trunk and each arm under its own sleeve: beside each other the one is as near as the other.
        sides = [[name for name in names if name.split(" ")[0] == side] for side in ("left", "right")] if whole and word == "top" else []
        for some in ([name for name in names if not any(name in side for side in sides)], *filter(None, sides)):
            faces = part.cloth.triangles(*some)
            if bare:
                # Beside a band on bare skin what is near its lip, that goes down into the skin, is in sight: the lip covers nothing.
                faces = faces[~np.isin(faces, toon_tops.lips_of(part.cloth, part.cut)).any(axis=1)]
            if getattr(part.cut, "seen_into", None):
                # One looks into a wide leg, up to where it is closed inside: the skin there stays as well.
                faces = faces[~np.isin(faces, np.concatenate(part.cut.seen_into)).any(axis=1)]
            out.append((part.cloth.at, faces, np.concatenate([part.cloth.at[ring] for ring in part.cut.open]), bare, whole, hasattr(part.cloth, "fallen") or hasattr(part.cloth, "sculpted")))
        if whole and hasattr(part.cloth, "stand"):
            # The neck goes in under the stand of a collar, from its rim down. (The faces of the stand look at the neck.)
            stand = part.cloth.stand
            faces = part.cloth.triangles("collar")
            out.append((part.cloth.at, faces[np.isin(faces, stand).all(axis=1)][:, ::-1], part.cloth.at[np.concatenate([stand[::-1, 0], stand[0], stand[:, -1]])], False, True))
    return out


def giving(look, made):
    """The skin that goes in under the cloth however far it stands over it (a bool per point), for `tucked`: that of nape and shoulders under a top, and that of hips and legs in what is on them."""
    gives = toon_legs.skin_inside(look, made["bottom"].cut) if "bottom" in made else np.zeros(len(look.skin.points), bool)
    if "top" not in made:
        return gives
    if getattr(look, "whole", False) and "left" in made["top"].cloth.pieces:
        # The cloth spans the hollows beside the arms and lies smooth over what bulges there.
        holes = made["top"].cloth.at[np.concatenate([made["top"].cloth.pieces[name].grid[-1] for name in ("left", "right")])]
        beside = np.sqrt(((look.skin.points[:, None] - holes[None]) ** 2).sum(axis=-1)).min(axis=1) < 0.10
        cut, how = made["top"].cut, made["top"].how
        if hasattr(cut, "lapel"):
            # (But not the neck that comes out of an open collar: on who has narrow shoulders it is as near to the armholes, and was drawn down into the jacket in a crease at either side.)
            beside &= cut.collar.height(look.skin.points) < how["band_up"] + how["band"]
        gives = gives | beside
    # A cut that is firm over more of the skin says so itself.
    return gives | (made["top"].cut.gives if hasattr(made["top"].cut, "gives") else toon_tops.under_the_neckline(look, made["top"].cut, made["top"].how))


def beside_the_band(look, top, step, reach=0.060, under=0.0015, rounds_=6):
    """The skin on the slope from the neck to the shoulders once more, up to `reach` from the neckline. It goes with neck, collar bone and arm at once, and the cloth over it with a mean of
    them: where it was under the cloth at rest it stood out as the arms came down. Here it is asked face by face, not only at its corners, at rest and as one stands, and goes in until all
    of it lies `under` the cloth. Also returns what had stood out: how many places, how far at the most (metres), and how many are left."""
    cloth, skin = top.cloth, look.skin
    faces = cloth.triangles(*[name for name in ("front", "back") if name in cloth.pieces])
    line, place = cloth.at[top.cut.neck], places_of(skin.points)
    close = np.sqrt(((skin.points[skin.triangles].mean(axis=1)[:, None] - line[None]) ** 2).sum(axis=-1)).min(axis=1) < reach + 0.015
    some = skin.triangles[close & (skin.weights[:, list(look.bones).index("Head")][skin.triangles].max(axis=1) < 0.5)]
    within = np.array([(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]) / 4
    normal = normals_of(cloth.at, faces)
    poses = [(cloth.at, lambda points: points), (standing(cloth.at, top.follow, look), lambda points: standing(points, skin.weights, look))]
    first, left, step = (0, 0.0), 0, step.copy()
    for turn in range(rounds_):
        need, way, met = np.zeros(place.max() + 1), np.zeros((place.max() + 1, 3)), []
        for at, posed in poses:
            here = np.einsum("sk,tkx->tsx", within, posed(skin.points + step)[some])
            triangle, shares, on = near(here.reshape(-1, 3), SimpleNamespace(points=at, triangles=faces))
            out = unit((shares[:, :, None] * normals_of(at, faces)[faces[triangle]]).sum(axis=1))
            gap = here.reshape(-1, 3) - on
            over = dot(gap, out)
            stands = (over > -under) & (over < 0.030) & (np.linalg.norm(gap - over[:, None] * out, axis=1) < 0.0008)
            stands &= np.sqrt(((cloth.at[faces[triangle, 0]][:, None] - line[None]) ** 2).sum(axis=-1)).min(axis=1) < reach
            met.append(over[stands & (over > 0)])
            inward = -unit((shares[:, :, None] * normal[faces[triangle]]).sum(axis=1))
            for place_, far, to in zip(place[some][np.flatnonzero(stands) // len(within)], over[stands] + under, inward[stands]):
                for one in place_:
                    if far > need[one]:
                        need[one], way[one] = far, to
        left = sum(len(part) for part in met)
        if not turn:
            first = left, max([part.max() for part in met if len(part)], default=0.0)
        if not need.any():
            break
        # A corner in sight, in the opening, only by little.
        still = np.linalg.norm(step, axis=1) < 1e-5
        step += np.minimum(1.2 * need[place], np.where(still, 0.004, 1.0))[:, None] * way[place]
    return step, (*first, left)


def inside_the_sleeves(look, top, some, room=0.027):
    """Which of these points of the skin are not beyond the hem of a sleeve, on the arm that comes out of it: that is as bare as it is, however near to it the cloth of the trunk hangs."""
    skin, bones = look.skin, list(look.bones)
    arm = np.asarray(skin.weights)[some][:, [number for number, bone in enumerate(bones) if any(word in bone for word in ("Arm", "Hand", "Elbow", "Wrist"))]].sum(axis=1)
    out = np.ones(len(some), bool)
    for name, side, ring in (("left", "Left", top.cut.left), ("right", "Right", top.cut.right)):
        joint, elbow = look.joints[side + "Arm"], look.joints[side + "ForeArm"]
        way = unit((elbow - joint)[None])[0]
        hem = ((top.cloth.at[top.cloth.pieces[name].grid[0]] - joint) @ way).min()
        mine = (skin.points[some, 0] > 0) == (joint[0] > 0)
        out &= ~(mine & (arm > 0.35) & ((skin.points[some] - joint) @ way > hem - room))
    return out


def flakes_in(look, top, step, wide=0.10, under=0.0030, times=4):
    """The steps with the last points round the armholes that nothing drew in, a flake of skin on the cloth beside a full chest: each goes to the middle of those beside it, which are under the cloth."""
    if getattr(top.cut, "left", None) is None or "left" not in top.cloth.pieces:
        return step
    skin, cloth, step = look.skin, top.cloth, step.copy()
    away = lambda places, line: np.concatenate([np.sqrt(((some[:, None] - line[None]) ** 2).sum(axis=-1)).min(axis=1) for some in np.array_split(places, len(places) // 500 + 1)])
    edges = cloth.at[np.concatenate([top.cut.neck, top.cut.front[0], top.cut.back[0], *(cloth.pieces[name].grid[0] for name in ("left", "right"))])]
    some = np.flatnonzero(away(skin.points, cloth.at[np.concatenate([top.cut.left, top.cut.right])]) < wide)
    some = some[away(skin.points[some], edges) > 0.027]
    some = some[inside_the_sleeves(look, top, some)]
    if not len(some):
        return step
    faces = cloth.triangles("front", "back", "left", "right")
    normals, place = normals_of(cloth.at, faces), places_of(skin.points)
    pairs = np.concatenate([skin.triangles[:, [0, 1]], skin.triangles[:, [1, 2]], skin.triangles[:, [2, 0]]])
    pairs = place[np.concatenate([pairs, pairs[:, ::-1]])]
    for _ in range(times):
        at = skin.points + step
        triangle, shares, on = near(at[some], SimpleNamespace(points=cloth.at, triangles=faces))
        out = unit((shares[:, :, None] * normals[faces[triangle]]).sum(axis=1))
        over = np.unique(place[some[dot(at[some] - on, out) > -under]])
        if not len(over):
            break
        mean, many = np.zeros((place.max() + 1, 3)), np.zeros(place.max() + 1)
        good = pairs[np.isin(pairs[:, 0], over) & ~np.isin(pairs[:, 1], over)]
        one = np.zeros((place.max() + 1, 3))
        one[place] = at
        np.add.at(mean, good[:, 0], one[good[:, 1]])
        np.add.at(many, good[:, 0], 1)
        go = np.isin(place, over) & (many[place] > 0)
        step[go] = mean[place[go]] / many[place[go], None] - skin.points[go]
    return step


def folded_in(look, top, step, ways, wide=0.10, under=0.0060, by=0.0060, times=10):
    """The steps with the skin round the armholes far enough under the cloth as one stands as well: what goes with arm and trunk at once (`ways`, of `as_the_cloth`) folds before the armpit as
    the arm comes down, not quite as the cloth does, and a flake of it stood out of the sleeve. Face by face, into the cloth, until none is in sight."""
    if getattr(top.cut, "left", None) is None or "left" not in top.cloth.pieces:
        return step
    skin, cloth, step = look.skin, top.cloth, step.copy()
    away = lambda places, line: np.concatenate([np.sqrt(((some[:, None] - line[None]) ** 2).sum(axis=-1)).min(axis=1) for some in np.array_split(places, len(places) // 500 + 1)])
    edges = cloth.at[np.concatenate([top.cut.neck, top.cut.front[0], top.cut.back[0], *(cloth.pieces[name].grid[0] for name in ("left", "right"))])]
    rings = [cloth.at[ring] for ring in (top.cut.left, top.cut.right)]
    close = away(skin.points, np.concatenate(rings)) < wide
    close[close] = away(skin.points[close], edges) > 0.027
    close[close] = inside_the_sleeves(look, top, np.flatnonzero(close))
    # (Never the head: a round jaw is near the shoulders of somebody with a short neck, and was drawn down into a high collar in flaps.)
    close &= np.asarray(skin.weights)[:, list(look.bones).index("Head")] < 0.05
    some = skin.triangles[close[skin.triangles].all(axis=1)]
    if not len(some):
        return step
    arm = ways[:, [any(word in bone for word in ("Arm", "Hand", "Elbow", "Wrist", "ShoulderHelper")) for bone in look.bones]].sum(axis=1)
    place, faces = places_of(skin.points), cloth.triangles("front", "back", "left", "right")
    middle = np.where(skin.points[:, :1] > 0, rings[0].mean(axis=0), rings[1].mean(axis=0))
    level = normals_of(cloth.at, faces)
    within = np.array([(a, b, 3 - a - b) for a in range(4) for b in range(4 - a)]) / 3
    poses = [(cloth.at, lambda points: points), (standing(cloth.at, top.follow, look), lambda points: standing(points, ways, look))]
    for _ in range(times):
        out, inward = np.zeros(place.max() + 1, bool), np.zeros((place.max() + 1, 3))
        for at, posed in poses:
            here = np.einsum("sk,tkx->tsx", within, posed(skin.points + step)[some]).reshape(-1, 3)
            triangle, shares, on = near(here, SimpleNamespace(points=at, triangles=faces))
            normal = unit((shares[:, :, None] * normals_of(at, faces)[faces[triangle]]).sum(axis=1))
            over = (dot(here - on, normal) > -under).reshape(len(some), -1).any(axis=1)
            out[place[some[over]]] = True
            # (Into the cloth it is nearest to, that of the arm or that of the trunk, as they are at rest.)
            own = -(shares[:, :, None] * level[faces[triangle]]).sum(axis=1).reshape(len(some), -1, 3).mean(axis=1)
            for corner in range(3):
                np.add.at(inward, place[some[over, corner]], own[over])
        # (Not what goes with the trunk: drawn up to the middle of the armhole, by 50 mm, it lay in the fold of the armpit and came out of it as soon as the arms went ahead.)
        go = out[place] & (arm > 0.45)
        if not go.any():
            break
        step[go] += by * unit(0.7 * unit(inward[place[go]]) + 0.3 * unit((middle - skin.points - step)[go]))
    return step


def half_of(turn):
    """Half of a turn (3 x 3), as the helper of a shoulder goes."""
    one, _, two = np.linalg.svd(turn + np.eye(3))
    return one @ two


# How arms go, for `inside_in_every_pose`: where the upper one points to (aside, ahead, up), how far it turns about itself from where it hangs (degrees, inwards), and how far the collar
# bone goes up and back with it. As one stands and talks they turn in by half a right angle and more, as one walks they go behind one, as one waves they turn out. A collar bone moves the
# joint of the arm by up to five centimetres, and the hem of a short sleeve over the seam behind it.
ARMS_GO = ((0.24, 0.0, -0.97, 0, 0, 0), (0.41, 0.25, -0.88, 58, 0, 0), (0.41, 0.22, -0.89, 60, 8, 28), (0.57, 0.15, -0.81, 62, -5, 18), (0.57, 0.02, -0.82, 50, 3, 28), (0.50, -0.35, -0.80, 45, -4, 20),
           (0.75, 0.33, -0.56, -20, 12, 26), (0.68, 0.58, -0.45, 5, 20, 20), (0.86, 0.50, 0.05, -30, 10, 12), (0.86, 0.50, -0.09, -55, 14, 14), (0.42, 0.91, -0.05, 25, 12, 10), (0.98, 0.05, -0.2, -15, 18, 26),
           (0.55, 0.20, 0.80, 0, 20, 5), (0.44, -0.45, -0.78, 70, 2, 9), (0.44, -0.42, -0.79, 82, -7, 22))


def about(axis, degrees):
    """The turn about an axis (3 x 3)."""
    cross = np.cross(np.eye(3), np.asarray(axis, float))
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def arms_gone(look, go=ARMS_GO):
    """For each way `go` says, and first as the body is made, how the skin and the cloth go: a function of their weights that gives (turns n x 3 x 3, shifts n x 3). The helper in the shoulder
    turns half as far as the arm, as the player has it: taken for the collar bone, as in `standing`, it leaves the armpit where no clip has it."""
    poses, turns = [lambda weights: (np.tile(np.eye(3), (len(weights), 1, 1)), np.zeros((len(weights), 3)))], getattr(look, "turns", None) or {}
    for aside, ahead, high, twist, up, back in go:
        bones = []
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            collar, joint = look.joints[side + "Shoulder"], look.joints[side + "Arm"]
            hangs = turns.get(side + "Shoulder", np.eye(3)) @ turns.get(side + "Arm", np.eye(3))
            first = about((0, 0, 1), sign * back) @ about((0, 1, 0), -sign * up) @ turns.get(side + "Shoulder", np.eye(3))
            one, two = unit(np.stack([hangs @ (look.joints[side + "ForeArm"] - joint), (sign * aside, -ahead, high)]))
            axis = np.cross(one, two)
            swing = about(unit(axis[None])[0], np.degrees(np.arctan2(np.linalg.norm(axis), one @ two))) if np.linalg.norm(axis) > 1e-6 else np.eye(3)
            whole = about(two, sign * twist) @ swing @ hangs
            half = first @ half_of(first.T @ whole)
            for words, turn in ((("Arm", "ForeArm", "Hand", "Elbow", "Wrist"), whole), (("ShoulderHelper",), half)):
                bones.append((np.array([bone.startswith(tuple(side + word for word in words)) for bone in look.bones]), turn, collar + first @ (joint - collar) - turn @ joint))
            bones.append((np.array([bone == side + "Shoulder" for bone in look.bones]), first, collar - first @ collar))

        def pose(weights, bones=bones):
            shares = np.stack([weights[:, mine].sum(axis=1) for mine, _, _ in bones], axis=1)
            left = 1 - shares.sum(axis=1)
            return np.einsum("nb,bij->nij", shares, np.stack([turn for _, turn, _ in bones])) + left[:, None, None] * np.eye(3), shares @ np.stack([shift for _, _, shift in bones])
        poses.append(pose)
    return poses


def closed_up(faces):
    """The open edges of a garment from hand to hand, one list for each opening (places, each with the one before it): what `outside_of` shuts them with."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = edges[edges[:, 0] != edges[:, 1]]
    there = set(map(tuple, edges))
    edges = np.array([edge for edge in map(tuple, edges) if edge[::-1] not in there]).reshape(-1, 2)
    label = {one: one for one in edges.ravel()}
    for _ in range(len(edges)):
        before = dict(label)
        for one, two in edges:
            label[one] = label[two] = min(label[one], label[two])
        if label == before:
            break
    names = np.array([label[one] for one in edges[:, 0]])
    return [edges[names == name] for name in np.unique(names)]


def lids_of(points, openings):
    """What a garment is shut with at its openings (`closed_up`): the corners of triangles (n x 3 x 3), from the edge of each to its middle."""
    return np.concatenate([np.stack([np.broadcast_to(points[edges[:, 1]].mean(axis=0), (len(edges), 3)), points[edges[:, 1]], points[edges[:, 0]]], axis=1) for edges in openings])


def outside_of(points, sheet, openings):
    """Which points are out of a garment shut at its openings (`closed_up`): a line from each to one side goes as often into it as out of it. In a fold the nearest cloth may be that of the
    other side, and says nothing."""
    corners = [sheet.points[sheet.triangles], lids_of(sheet.points, openings)]
    # The line is a little aslant, or it met the edges of cloth that is drawn square to it.
    slant = lambda places: np.stack([places[..., 1] + 0.0371 * places[..., 0], places[..., 2] - 0.0233 * places[..., 0], places[..., 0]], axis=-1)
    corners, points, times = slant(np.concatenate(corners)), slant(points), np.zeros(len(points))
    low, high, order = corners.min(axis=1), corners.max(axis=1), np.argsort(points[:, 1])
    for start in range(0, len(points), 200):
        mine = order[start:start + 200]
        some = points[mine][:, None]
        beside = np.flatnonzero((high[:, 1] >= some[0, 0, 1]) & (low[:, 1] <= some[-1, 0, 1]))
        least, most = low[beside], high[beside]
        one, face = np.nonzero((some[..., 0] >= least[:, 0]) & (some[..., 0] <= most[:, 0]) & (some[..., 1] >= least[:, 1]) & (some[..., 1] <= most[:, 1]) & (some[..., 2] <= most[:, 2]))
        one, face = mine[one], beside[face]
        flat = corners[face] - points[one][:, None]
        turn = np.stack([flat[:, a, 0] * flat[:, b, 1] - flat[:, a, 1] * flat[:, b, 0] for a, b in ((1, 2), (2, 0), (0, 1))], axis=1)
        whole = turn.sum(axis=1)
        met = ((turn > 0).all(axis=1) | (turn < 0).all(axis=1)) & ((turn * flat[:, :, 2]).sum(axis=1) * np.sign(whole) > 0)
        np.add.at(times, one[met], np.sign(whole[met]))
    return np.abs(times) < 0.5


def inside_in_every_pose(look, top, step, ways, wide=0.10, under=0.0015, by=0.004, times=24, most=0.040):
    """The steps with the skin round the armholes inside of the cloth however the arms go (`ARMS_GO`), not only as one stands (`folded_in`). Under the arm a short sleeve is hardly longer than its
    hem is wide: there the skin goes from the joint, where `to_the_joints` put it, to the hem in one large face, and as the cloth folds between hem and seam that face lay across the fold, in
    sight over the trim; and the corners beside the hem were never asked. Here every face is, all over, and where it is out of the cloth its corners go back into it: by the way they
    are out in that pose, turned back to the one they are made in. Beside the hem, where one looks in, less and less, and nothing at the edge itself."""
    cut, cloth = top.cut, top.cloth
    if getattr(cut, "left", None) is None or "left" not in cloth.pieces:
        return step
    faces = cloth.triangles("front", "back", "left", "right")
    openings = closed_up(faces)
    if len(openings) != 4:
        # Neck, hem and two sleeves. What is open down the front cannot be shut without going through the body, and has long sleeves or a shirt under it.
        return step
    skin, first = look.skin, step
    away = lambda places, line: np.concatenate([np.sqrt(((some[:, None] - line[None]) ** 2).sum(axis=-1)).min(axis=1) for some in np.array_split(places, len(places) // 500 + 1)])
    edges = cloth.at[np.concatenate([cut.neck, cut.front[0], cut.back[0], *(cloth.pieces[name].grid[0] for name in ("left", "right"))])]
    close = away(skin.points, cloth.at[np.concatenate([cut.left, cut.right])]) < wide
    close &= np.asarray(skin.weights)[:, list(look.bones).index("Head")] < 0.05
    # Not what is beyond the hem of a sleeve, asked beside that hem: it is cut aslant, and under the arm it is a finger nearer to the trunk or farther out than on top.
    arm = np.asarray(skin.weights)[:, [any(word in bone for word in ("Arm", "Hand", "Elbow", "Wrist")) for bone in look.bones]].sum(axis=1) > 0.35
    for name, side, sign in (("left", "Left", 1), ("right", "Right", -1)):
        hem, mine = cloth.at[cloth.pieces[name].grid[0]], np.flatnonzero(close & arm & (skin.points[:, 0] * sign > 0))
        beside = np.linalg.norm(skin.points[mine][:, None] - hem[None], axis=2).argmin(axis=1)
        close[mine] = (skin.points[mine] - hem[beside]) @ (look.joints[side + "ForeArm"] - look.joints[side + "Arm"]) < 0
    # (A face that goes out over the hem is asked as well, as far as it is under the cloth: what it has inside gives way, not what is in sight.)
    some = skin.triangles[close[skin.triangles].any(axis=1)]
    within = np.array([(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]) / 4
    spread = lambda values, faces: np.einsum("sk,tkx->tsx", within, values[faces]).reshape(-1, 3)
    if not len(some):
        return step
    asked = (away(spread(skin.points, some), edges) > 0.006).reshape(len(some), -1)
    place = places_of(skin.points)
    free = np.zeros(place.max() + 1)
    free[place[close]] = eased((away(skin.points[close], edges) - 0.004) / 0.008)
    whole = np.unique(place, return_index=True)[1]
    at_rest, with_arm = skin.points[whole], eased((ways[whole][:, [any(word in bone for word in ("Arm", "Hand", "Elbow", "Wrist", "ShoulderHelper")) for bone in look.bones]].sum(axis=1) - 0.5) / 0.2)[:, None]
    joints = np.where(at_rest[:, :1] > 0, look.joints["LeftArm"], look.joints["RightArm"])
    poses = []
    for pose in arms_gone(look):
        (turn, shift), (cloth_turn, cloth_shift) = pose(ways), pose(top.follow)
        at = np.einsum("nij,nj->ni", cloth_turn, cloth.at) + cloth_shift
        poses.append((turn, shift, SimpleNamespace(points=at, triangles=faces)))
    for _ in range(times):
        total, count = np.zeros((place.max() + 1, 3)), np.zeros(place.max() + 1)
        for turn, shift, sheet in poses:
            here = spread(np.einsum("nij,nj->ni", turn, skin.points + step) + shift, some)[asked.ravel()]
            out = np.flatnonzero(outside_of(here, sheet, openings))
            if not len(out):
                continue
            gap = near(here[out], sheet)[2] - here[out]
            # What came out through the mouth of a sleeve is an arm, and none of it goes back.
            lids = lids_of(sheet.points, openings)
            lid = near(here[out], SimpleNamespace(points=lids.reshape(-1, 3), triangles=np.arange(3 * len(lids)).reshape(-1, 3)))[2] - here[out]
            through = dot(gap, gap) < dot(lid, lid)
            out, gap = out[through], gap[through]
            # Out by next to nothing is still the way it came, a little under the cloth.
            gap += under * unit(gap)
            whose, share = np.flatnonzero(asked)[out] // len(within), within[np.flatnonzero(asked)[out] % len(within)]
            for corner in range(3):
                points = some[whose, corner]
                np.add.at(total, place[points], share[:, [corner]] * np.einsum("nji,nj->ni", turn[points], gap))
                np.add.at(count, place[points], share[:, corner])
        go = total / np.maximum(count, 1e-9)[:, None]
        far = np.linalg.norm(go, axis=1)
        # (What goes with the arm goes to its joint: one pose would have it forwards and the next one back, and it stayed between them. There it is inside in all of them.)
        go += with_arm * (far[:, None] * unit(joints - at_rest - step[whole]) - go)
        moves = far * free > 1e-5
        if not moves.any():
            break
        step = step + ((free * np.minimum(1.5, by / np.maximum(far, 1e-9)))[:, None] * go)[place]
        more = step - first
        step = first + more * np.minimum(1, most / np.maximum(np.linalg.norm(more, axis=1), 1e-9))[:, None]
        # The next time only what has moved.
        again = moves[place[some]].any(axis=1)
        some, asked = some[again], asked[again]
    return step


def none_turned_over(look, top, step, reach=0.070, apart=0.010, rounds_=4):
    """The steps with none beside the neckline that turns a face of the skin over: a point that had gone 5 cm where those round it went 2 lay beyond them, and as the head nodded its two faces
    were a dark nick in the neck. The corner that goes most unlike the others of such a face, by more than `apart` metres, goes as those round it do."""
    if getattr(top.cut, "neck", None) is None:
        # (A dress on straps has no neckline.)
        return step
    skin, place, step = look.skin, places_of(look.skin.points), step.copy()
    faces, line = skin.triangles, top.cloth.at[top.cut.neck]
    faces = faces[np.sqrt(((skin.points[faces].mean(axis=1)[:, None] - line[None]) ** 2).sum(axis=-1)).min(axis=1) < reach]
    sides = place[np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])]
    sides = np.unique(np.concatenate([sides, sides[:, ::-1]]), axis=0)
    across = lambda at: np.cross(at[faces[:, 1]] - at[faces[:, 0]], at[faces[:, 2]] - at[faces[:, 0]])
    for _ in range(rounds_):
        over = faces[dot(across(skin.points), across(skin.points + step)) < 0]
        unlike = np.linalg.norm(3 * step[over] - step[over].sum(axis=1, keepdims=True), axis=2) / 2
        worst = np.unique(place[over[np.arange(len(over)), unlike.argmax(axis=1)]][unlike.max(axis=1, initial=0) > apart])
        if not len(worst):
            break
        one = np.zeros((place.max() + 1, 3))
        one[place] = step
        some = sides[np.isin(sides[:, 0], worst) & ~np.isin(sides[:, 1], worst)]
        many, total = np.bincount(some[:, 0], minlength=len(one)), np.zeros_like(one)
        np.add.at(total, some[:, 0], one[some[:, 1]])
        go = np.isin(place, worst) & (many[place] > 0)
        step[go] = total[place[go]] / many[place[go], None]
    return step


def with_their_folds(skin, step, rounds=4):
    """The steps with the small folds of the skin that lie inside of what goes in: before the arm the skin turns in on itself, and what of it looks inwards does not look the way the cloth does and stayed. Its face was then
    in front of those round it, and stood out through the chest of a coat as two pale specks. Skin beside an open edge looks the same way as what goes in next to it, and stays."""
    faces, step = skin.triangles, step.copy()
    pairs = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    far, outer = np.linalg.norm(step, axis=1), skin.normals.copy()
    for _ in range(rounds):
        some = pairs[(far[pairs[:, 0]] < 1e-5) & (far[pairs[:, 1]] > 0.008)]
        count, normal, more = np.bincount(some[:, 0], minlength=len(step)), np.zeros_like(step), np.zeros_like(step)
        np.add.at(normal, some[:, 0], outer[some[:, 1]])
        np.add.at(more, some[:, 0], step[some[:, 1]])
        fold = np.flatnonzero((count > 0) & (dot(skin.normals, normal) < 0))
        if not len(fold):
            break
        step[fold], outer[fold] = more[fold] / count[fold][:, None], unit(normal[fold])
        far = np.linalg.norm(step, axis=1)
    return step


def drawn_in(look, made):
    """How far each point of the skin goes in under these clothes (n x 3). Nothing of the head does: what stands high round a neck comes near a low chin, and drew it in."""
    step = with_their_folds(look.skin, tucked(covering(made), look.skin, gives=giving(look, made)))
    if "top" in made and getattr(look, "whole", False):
        step = round_the_armholes(look, made["top"], step) if getattr(made["top"].cut, "arm", None) else in_the_armpits(look.skin, made["top"].cloth, step)
        step = flakes_in(look, made["top"], step)
        if not hasattr(made["top"].cut, "gives"):
            # (A dress that is tied round the neck says itself what of the skin goes in.)
            step, look.stood_out = beside_the_band(look, made["top"], step)
    if "top" in made and hasattr(made["top"].cut, "vee"):
        step = step * (1 - shown_in(look.skin.points, made["top"].cut.vee))[:, None]
    return np.where(look.skin.weights[:, [list(look.bones).index("Head")]] > 0.5, 0, step)


def shown_in(points, line, soft=0.008):
    """How much each point of the skin is seen in the open neck of a shirt (0..1), whose edges are `line`, places from one side by the point at the bottom to the other: there it stays as it is,
    and the more the farther inside of the edge."""
    low = line[:, 2].argmin()
    sides = [part[np.argsort(part[:, 2])] for part in (line[:low + 1], line[low:])]
    left, right = (np.interp(points[:, 2], part[:, 2], part[:, 0]) for part in sides)
    ahead = points[:, 1] < line[:, 1].max() + 0.004
    return np.where(ahead & (points[:, 2] > line[low, 2]), eased(np.minimum(points[:, 0] - left, right - points[:, 0]) / soft), 0.0)


def as_the_cloth(look, made, step, reach=(0.015, 0.040), most=0.035):
    """What each point of the skin goes with (n x bones) once these clothes are on: one that has gone in under a garment (`step`, of `drawn_in`) goes in every pose as the cloth over it, from
    `reach`[1] metres inside an open edge on altogether, and nearer than `reach`[0] as it did. The skin of an arm goes with the arm alone as far up as the armpit, the sleeve there with arm
    and trunk: as strong arms came down flakes of skin stood out of the sleeves behind. Whoever wants the bare skin back needs the old ones (`toon_bare`)."""
    skin, old = look.skin, np.asarray(look.skin.weights, float)
    out, nearest, gone = old.copy(), np.full(len(old), most), np.flatnonzero(np.linalg.norm(step, axis=1) > 1e-4)
    for word, part in made.items():
        for points, triangles, edge, *_ in covering({word: part}) if len(gone) else []:
            triangle, shares, place = near(skin.points[gone], SimpleNamespace(points=points, triangles=triangles), 12)
            normal = unit((shares[:, :, None] * normals_of(points, triangles)[triangles[triangle]]).sum(axis=1))
            far = np.linalg.norm(skin.points[gone] - place, axis=1)
            # Of the trunk and the arm beside it each has its own cloth: the one that looks the same way.
            here = np.flatnonzero((far < nearest[gone]) & (dot(skin.normals[gone], normal) > 0))
            some = gone[here]
            inside = np.concatenate([np.sqrt(((rows[:, None] - edge[None]) ** 2).sum(axis=-1)).min(axis=1) for rows in np.array_split(skin.points[some], max(len(some) // 500, 1))])
            much = eased((inside - reach[0]) / (reach[1] - reach[0]))[:, None]
            out[some] = (1 - much) * old[some] + much * (shares[here][:, :, None] * part.follow[triangles[triangle[here]]]).sum(axis=1)
            nearest[some] = far[here]
    for part in made.values():
        for some, corners, shares, inside in getattr(part.cut, "lining", ()):
            much = eased((inside - reach[0]) / (reach[1] - reach[0]))[:, None]
            out[some] = (1 - much) * old[some] + much * (shares[:, :, None] * part.follow[corners]).sum(axis=1)
        if len(getattr(part.cut, "loose", ())):
            out = between(skin, part.cut.loose, out)
    # What goes with the head stays with it: a round chin is near the armholes of somebody small, and one point of it that went with the shoulder stood out as a thorn whenever the head was held otherwise.
    head = old[:, [list(look.bones).index("Head")]]
    out = out + eased(head / 0.10) * (old - out)
    moved = np.abs(out - old).max(axis=1) > 1e-6
    out[moved] = strongest(out[moved])
    return out


def to_the_joints(look, made, step, ways, much=0.80, aside=0.020, mixed=(0.45, 0.60), alone=0.04, reach=(0.0145, 0.028), near_=(0.090, 0.130), up=(-0.010, 0.030), down=(0.050, 0.090), most=0.90):
    """The steps with the skin under the armholes of a top drawn in out of the way of its folds. Skin that goes with arm and trunk at once (`ways`, of `as_the_cloth`) is thrown into a
    deep fold before the armpit as the arm comes up, together with the cloth over it: 8 mm under the sheet it lay beside the fold, or its large faces stretched right across it, in sight. So
    what goes mostly with the arm (from `mixed`[0] to [1], though not what goes with the arm but for `alone` or less) goes `much` of the way to the joint of the arm, which stays when the arm
    turns: nearer to it the fold is the same one, only smaller, and lies inside that of the cloth. What goes mostly with the trunk may not, halfway to the joint it would come out where the fold
    is: it goes `aside` metres towards the middle of the body, off the side the arm comes down on, and none that is `down` under the armhole. Nothing nearer than `reach` to an open edge,
    farther than `near_` from a seam, or `up` over the joint."""
    top = made.get("top")
    if top is None or any(not hasattr(top.cut, word) for word in ("left", "right", "neck", "front", "back")) or not {"left", "right"} <= set(top.cloth.pieces):
        return step
    skin, cloth, cut, step = look.skin, top.cloth, top.cut, step.copy()
    away = lambda places, line: np.sqrt(((places[:, None] - line[None]) ** 2).sum(axis=-1)).min(axis=1)
    left = skin.points[:, :1] > 0
    joints = np.where(left, look.joints["LeftArm"], look.joints["RightArm"])
    covered = (np.linalg.norm(step, axis=1) > 1e-4) | (np.abs(ways - skin.weights).max(axis=1) > 1e-6)
    some = np.flatnonzero(covered & (np.linalg.norm(skin.points - joints, axis=1) < 0.25))
    if not len(some):
        return step
    arms = [any(word in bone for word in ("Arm", "Hand", "Elbow", "Wrist", "ShoulderHelper")) for bone in look.bones]
    arm = ways[some][:, arms].sum(axis=1)
    ring, way = cloth.at[np.concatenate([cut.left, cut.right])], joints[some] - skin.points[some] - step[some]
    mostly = eased((arm - mixed[0]) / (mixed[1] - mixed[0]))
    share = eased((up[1] + way[:, 2]) / (up[1] - up[0]))
    share *= eased((inside_of(cloth, cut, skin.points[some], skin.weights[some][:, arms].sum(axis=1) > 0.5) - reach[0]) / (reach[1] - reach[0]))
    share *= eased((near_[1] - away(skin.points[some], ring)) / (near_[1] - near_[0]))
    much = much + (most - much) * eased((0.70 - arm) / 0.15)
    low = ring[:, 2].min() - skin.points[some, 2]
    step[some] += (share * mostly * eased((1 - arm) / alone) * much)[:, None] * way
    share *= eased((down[1] - low) / (down[1] - down[0]))
    step[some, 0] += share * (1 - mostly) * np.where(left[some, 0], -aside, aside)
    return step


def inside_of(cloth, cut, places, sleeve):
    """How far places are from the open edges of what they lie under, by whether each belongs to an arm (`sleeve`): neckline and hem for the trunk, the end of the sleeve for an
    arm. The side of the breast is a finger's breadth from the end of a sleeve and yet never in sight, as the arm in it is."""
    ends = np.concatenate([cloth.pieces[name].grid[0] for name in ("left", "right")])
    out = np.zeros(len(places))
    for some, edge in ((sleeve, ends), (~sleeve, np.concatenate([cut.neck, cut.front[0], cut.back[0]]))):
        out[some] = np.concatenate([np.sqrt(((part[:, None] - cloth.at[edge][None]) ** 2).sum(axis=-1)).min(axis=1) for part in np.array_split(places[some], some.sum() // 500 + 1)])
    return out


def round_the_armholes(look, top, step, wide=0.10, clear=0.006, times=3):
    """The steps of `tucked` with all skin within `wide` metres of the armholes of short sleeves `clear` under the cloth, whatever way it looks: the folds of a thick arm look at the trunk
    or at each other, and stood out of the sheet that spans them. What belongs to an arm goes under the sleeve and what of the trunk lies over the armpit; what belongs to the trunk under
    that and the beginning of the sleeves. Below the shoulders the skin goes over from the one to the other right under the seam: a face from sleeve to back hung out of the valley between
    them. `lining` of the cut: which place of the cloth each lies under, for `as_the_cloth`."""
    skin, cloth, cut, step = look.skin, top.cloth, top.cut, step.copy()
    ring = cloth.at[np.concatenate([cut.left, cut.right])]
    away = lambda places, line: np.concatenate([np.sqrt(((some[:, None] - line[None]) ** 2).sum(axis=-1)).min(axis=1) for some in np.array_split(places, len(places) // 500 + 1)])
    arms = skin.weights[:, ["Arm" in bone or "Hand" in bone for bone in look.bones]].sum(axis=1) >= 0.5
    close = away(skin.points, ring) < wide
    edges = cloth.at[np.concatenate([cut.neck, cut.front[0], cut.back[0], *(cloth.pieces[name].grid[0] for name in ("left", "right"))])]
    sleeves, trunk = cloth.triangles("left", "right"), cloth.triangles("front", "back")
    normals, from_ring = cloth.normals("front", "back", "left", "right"), away(cloth.at, ring)
    over = trunk[(cloth.at[trunk][:, :, 2] > ring[:, 2].min() + 0.005).all(axis=1) & (from_ring[trunk] < 0.06).all(axis=1)]
    cut.lining, left = [], [np.zeros(0, int)]
    for mine, faces in ((close & arms, np.concatenate([sleeves, over])), (close & ~arms, np.concatenate([trunk, sleeves[(from_ring[sleeves] < 0.04).all(axis=1)]]))):
        some = np.flatnonzero(mine)
        if not len(some):
            continue
        inside = away(skin.points[some], edges)
        much, sheet = eased((inside - 0.012) / 0.015), SimpleNamespace(points=cloth.at, triangles=faces)
        for number in range(times + 1):
            at = skin.points[some] + step[some]
            triangle, shares, place = near(at, sheet, 12)
            normal = unit((shares[:, :, None] * normals[faces[triangle]]).sum(axis=1))
            high = dot(at - place, normal)
            # Past the edge of the sheet nothing lies over the skin.
            under = np.linalg.norm(at - place - high[:, None] * normal, axis=1) < np.maximum(0.004, 0.5 * np.abs(high))
            if number < times:
                step[some] -= (np.maximum(high + clear, 0) * much * under)[:, None] * normal
        cut.lining.append((some[under], faces[triangle[under]], shares[under], inside[under]))
        left.append(some[~under & (inside > 0.027)])
    cut.loose = np.concatenate(left)
    edges = np.concatenate([skin.triangles[:, [0, 1]], skin.triangles[:, [1, 2]], skin.triangles[:, [2, 0]]])
    some = np.unique(edges[(arms[edges[:, 0]] != arms[edges[:, 1]]) & close[edges].all(axis=1)])
    # The seams, five places to each of their stretches.
    one, two = (np.concatenate([np.roll(hole, -turn) for hole in (cut.left, cut.right)]) for turn in (0, 1))
    part = np.tile(np.arange(5) / 5, len(one))[:, None]
    one, two = np.repeat(one, 5), np.repeat(two, 5)
    line = (1 - part) * cloth.at[one] + part * cloth.at[two]
    apart = np.sqrt((((skin.points + step)[some][:, None] - line[None]) ** 2).sum(axis=-1))
    to = apart.argmin(axis=1)
    here = (apart.min(axis=1) < 0.05) & (line[to, 2] < cloth.at[cut.left[len(cut.left) // 2], 2] - 0.02)
    some, to = some[here], to[here]
    step[some] = line[to] - 1.3 * clear * unit((1 - part[to]) * normals[one[to]] + part[to] * normals[two[to]]) - skin.points[some]
    cut.lining.append((some, np.stack([one[to], two[to], two[to]], axis=1), np.concatenate([1 - part[to], part[to], 0 * part[to]], axis=1), np.full(len(some), 1.0)))
    cut.loose = np.setdiff1d(cut.loose, some)
    return between(skin, cut.loose, skin.points + step) - skin.points


def between(skin, some, values, times=60):
    """`values` (n x k) with those of `some` points of the skin evened out between their neighbours', which stay."""
    out, free = np.array(values, float), np.zeros(len(skin.points), bool)
    free[some] = True
    place = places_of(skin.points)
    edges = np.concatenate([skin.triangles[:, [0, 1]], skin.triangles[:, [1, 2]], skin.triangles[:, [2, 0]]])
    edges = np.unique(np.sort(place[edges], axis=1), axis=0)
    first = np.unique(place, return_index=True)[1]
    loose, at = np.zeros(place.max() + 1, bool), out[first]
    np.logical_or.at(loose, place, free)
    edges = edges[loose[edges].any(axis=1)]
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(at)), 1)[:, None]
    for _ in range(times if len(edges) else 0):
        total = np.zeros_like(at)
        np.add.at(total, edges[:, 0], at[edges[:, 1]])
        np.add.at(total, edges[:, 1], at[edges[:, 0]])
        at[loose] = (total / count)[loose]
    return np.where(loose[place][:, None], at[place], out)


def in_the_armpits(skin, cloth, step, deep=0.012, reach=(0.030, 0.050)):
    """The steps of `tucked` with the skin in the armpits drawn in as well: it looks at no cloth but at the skin over against it, so it was left alone, and with the arms down it came out
    behind, between the sleeve and the trunk. `reach`: how near the lower half of the armhole all of it goes in, and where none does any more."""
    step = step.copy()
    for name in ("left", "right"):
        if name not in cloth.pieces:
            continue
        rows = cloth.at[cloth.pieces[name].grid]
        low = np.concatenate([rows[-1, :rows.shape[1] // 4 + 1], rows[-1, -(rows.shape[1] // 4 + 1):]])
        some = np.flatnonzero((np.linalg.norm(skin.points - low.mean(axis=0), axis=1) < 0.15) & (np.linalg.norm(step, axis=1) < 1e-6))
        far, open_ = (np.linalg.norm(skin.points[some][:, None] - ring[None], axis=2).min(axis=1) for ring in (low, rows[0]))
        # Beside the hem of a short sleeve one sees it.
        much = deep * eased((reach[1] - far) / (reach[1] - reach[0])) * eased((open_ - 0.012) / 0.015)
        step[some] = -skin.normals[some] * much[:, None]
    return step


# ---- in Blender

# The clips in which a person stands or goes with both arms down: the pose the pattern of a top must look right in.
STANDS = ("idle", "walk")


def mean_turn(quaternions):
    """The turn in the middle of some (n x 4, w first), as a matrix."""
    quaternions = np.asarray(quaternions, float)
    quaternions = quaternions * np.where(quaternions @ quaternions[0] < 0, -1.0, 1.0)[:, None]
    w, x, y, z = unit(quaternions.mean(axis=0))
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def arm_turns(scene, moments=4):
    """How shoulders and arms are turned from their rest, each against the bone it hangs on, in the middle of the clips a person stands in: {bone: 3 x 3 about
    its joint, in the axes of the world}. Empty where a character has none of these clips."""
    import parle_clips
    curves = [(action, scene.curves(action)) for action in scene.actions() if parle_clips.clip_name(action).lower() in STANDS]
    out = {}
    for name in ("LeftShoulder", "LeftArm", "RightShoulder", "RightArm"):
        found = []
        for action, table in curves:
            four = table.get((name, "rotation_quaternion"), {})
            if len(four) == 4:
                first, last = action.frame_range
                found += [[four[axis].evaluate(first + (last - first) * at / moments) for axis in range(4)] for at in range(moments)]
        if found:
            rest = np.array(scene.rig.matrix_world)[:3, :3] @ np.array(scene.rig.data.bones[name].matrix_local)[:3, :3]
            rest = rest / np.linalg.norm(rest, axis=0)
            out[name] = rest @ mean_turn(found) @ rest.T
    return out


def armpit(look):
    """How low the armpit is: where the sleeves of the old top are sewn to its trunk. If it has none, the first thing straight under the joint of the arm, the top or
    the skin: under the old clothes there is no skin, so neither of them is there on everybody. That is within 25 mm of the seam on who has one."""
    trunk, sleeves = (set(map(tuple, np.round(look.top.points[some], 4))) for some in (look.top.part == 0, look.top.part > 0))
    if trunk & sleeves:
        return min(place[2] for place in trunk & sleeves)
    down, lowest = axes_of(np.array([0.0, 1.0, 0.0]), -UP), []
    for side in ("Left", "Right"):
        joint, elbow = look.joints[side + "Arm"], look.joints[side + "ForeArm"]
        met = [rounds(surface, joint, down, np.zeros(1), np.zeros(1), outer=False)[0, 0] for surface in (look.top, look.skin)]
        lowest.append(joint[2] - min([far for far in met if np.isfinite(far)], default=0.4 * np.linalg.norm(elbow - joint)))
    return min(lowest)


# How near to the old top the torn edge of the skin is (metres): on nobody of the cast more than 25 mm away, and the corners of the mouth not nearer than 60.
TORN = 0.035


# How high over the joint of the neck the collar of a shirt is sewn on, by the angle from the front round to the back (degrees), as shares of how thick the neck
# is there (its mean radius): as on Carlos, whose old one lay well.
LIES = {0: -0.50, 45: -0.25, 90: 0.08, 135: 0.15, 180: 0.10}
# A ring that went round the chin, and not round the neck behind it, gives itself away: one step from a place to the next is so many times as long as most.
JUMP = 2.3


def collar_of(look):
    """The ring of the old collar (n x 3), or None: an open shirt has none, for its edge goes down the front and round the hem; and a hole in a sleeve may lie nearer
    to the neck."""
    neck, found = look.joints["Neck"], []
    for ring in open_rings(look.top):
        way = ring[:, :2] - neck[:2]
        turn = np.sort(np.arctan2(way[:, 0], way[:, 1]))
        if np.diff(np.append(turn, turn[0] + 2 * np.pi)).max() < np.radians(120) and np.linalg.norm(way, axis=1).max() < 0.16:
            found.append(ring)
    return min(found, key=lambda ring: np.linalg.norm(ring.mean(axis=0) - neck)) if found else None


def neckline_of(look):
    """The ring where the collar of a shirt is sewn on (n x 3), found on the skin (`LIES`): the old collars stand higher up the neck on one man than on another. The joint of the
    neck lies somewhere in it, on some people far in front, and tells no more than how high. A full chin may come down as low as this before a short neck: then the ring is found
    anew without it, and `look.low_chin` tells it to whoever measures the neck after this."""
    turn, axes, middle = np.linspace(-np.pi, np.pi, 20, endpoint=False), axes_of((0, 0, 1)), look.joints["Neck"]
    chin = getattr(look, "low_chin", False)

    def cut(heights):
        far = rounds(look.skin, middle, axes, heights, outer=False)
        return filled(but_the_chin(far) if chin else far)

    for _ in range(2):
        far = cut([0.0])
        middle = Rounds(middle, axes, [0.0], far).at(0.0, turn).mean(axis=0)
    thick, heights = far.mean(), np.linspace(-0.8, 0.4, 13) * far.mean()
    high = thick * np.interp(np.abs(turn), np.radians(list(LIES)), list(LIES.values()))
    ring = Rounds(middle, axes, heights, cut(heights)).at(high, turn, 0.008)
    step = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1)
    if chin or step.max() < JUMP * np.median(step):
        return ring
    look.low_chin = True
    return neckline_of(look)


def prepared(look):
    """What the cutting reads off the old clothes, once: which part of the top is a sleeve (1 left, 2 right, 0 the trunk), how low the
    armpit is, the ring of the old collar, the normals of the skin. Who wears no top, or nothing on the legs, has None there. The skin gets the faces that close the notches
    in its torn edge under the top (`mend`), and lies without folds where the old collar hid it (`eased`, how far its points went). If the new top is one that is cut from the
    old one laid down on the body (`laid` in its `KINDS`), that is what stands for the old one from here on."""
    if look.bottom:
        look.bottom.part = pieces_of(look.bottom)
    look.mend, look.eased = np.zeros((0, 3), np.int64), np.zeros(look.skin.points.shape)
    if look.top:
        # Round the neck and the joints of the arms, where the edge of a top may lie on the skin.
        reach = 1.2 * np.linalg.norm(look.joints["LeftArm"] - look.joints["Neck"])
        near = np.min([np.linalg.norm(look.skin.points - look.joints[name], axis=1) for name in ("Neck", "LeftArm", "RightArm")], axis=0) < reach
        # Of its open edges only the one that is torn under the old top: the mouth is another, and so near to the neck that its corners were closed as well.
        head = look.skin.weights[:, [number for number, bone in enumerate(look.bones) if bone.startswith("Head")]].sum(axis=1)
        torn = np.flatnonzero(near & (head < 0.5))
        torn = torn[np.linalg.norm(look.skin.points[torn] - laid_on(look.top, look.skin.points[torn], 0.0), axis=1) < TORN]
        look.mend = notches_filled(look.skin, np.isin(np.arange(len(near)), torn))
        look.skin.triangles = np.concatenate([look.skin.triangles, look.mend])
        arm, piece = look.joints["LeftArm"][0], pieces_of(look.top)
        look.top.part = np.zeros(len(piece), np.int64)
        for number in np.unique(piece):
            x = look.top.points[piece == number][:, 0]
            if x.min() > 0.4 * arm or x.max() < -0.4 * arm:
                look.top.part[piece == number] = 1 if x.mean() > 0 else 2
        kind = GARMENTS["top"].get(OUTFITS.get(look.name, {}).get("top", {}).get("kind"))
        if getattr(kind, "laid", False) and not getattr(look, "whole", False):
            # (What stands for the old top of a whole skin lies on it as it is.)
            look.top = toon_under.laid_down(look)
        look.pit = armpit(look)
        old = None if getattr(kind, "sewn", False) else collar_of(look)
        look.collar = neckline_of(look) if old is None else old
        # What the old collar hid of the neck and a lower one shows, without its folds; some of them run on a little over its edge.
        middle = look.collar.mean(axis=0)
        up = np.linalg.svd(look.collar - middle)[2][2]
        under = (look.skin.points - middle) @ (up * np.sign(up[2])) < 0.020
        look.eased = unfolded(look.skin, near & under & (np.abs(look.skin.points[:, 0]) < 0.8 * arm))
        look.skin.points = look.skin.points + look.eased
    look.skin.normals = normals_of(look.skin.points, look.skin.triangles, places_of(look.skin.points))
    return look


def all_round(surface, place):
    """Whether a surface goes all round a place, on its height."""
    return bool(np.isfinite(rounds(surface, place, axes_of(UP), [place[2]])).all())


def gathered(scene):
    """What the cutting needs of the character, as plain numbers, in metres in the world at rest."""
    bones = [bone.name for bone in scene.rig.data.bones]

    def joined(objs):
        if not objs:
            return None
        points, triangles, weights, start = [], [], [], 0
        for obj in objs:
            points.append(scene.points(obj))
            triangles.append(scene.triangles(obj)[0] + start)
            start += len(points[-1])
            names = {group.index: bones.index(group.name) for group in obj.vertex_groups if group.name in bones}
            share = np.zeros((len(points[-1]), len(bones)))
            for vertex in obj.data.vertices:
                for group in vertex.groups:
                    if group.group in names:
                        share[vertex.index, names[group.group]] = group.weight
            weights.append(share / np.maximum(share.sum(axis=1, keepdims=True), 1e-9))
        return SimpleNamespace(points=np.concatenate(points), triangles=np.concatenate(triangles), weights=np.concatenate(weights))

    pieces = lambda word: [obj for obj in scene.garments if obj.name.startswith(word)]
    look = SimpleNamespace(name=scene.name, sex=scene.sex, bones=bones, joints=scene.joints(), turns=arm_turns(scene),
                           top=joined(pieces("Outfit_Top")), bottom=joined(pieces("Outfit_Bottom")),
                           skin=joined([scene.body]), shoes=joined(pieces("Footwear")))
    if scene.who:
        # The file somebody of Rio starts from is of another person: what that one wore may be longer or shorter, or not there. Where the skin is whole (`toon_whole`) a top is
        # cut by that alone.
        look.whole = all_round(look.skin, look.joints["Spine2"])
        if look.whole:
            look.top = None
        look = importlib.import_module("toon_stand_in").measured(look, OUTFITS[scene.name])
    return prepared(look)


def sewn(obj, places, triangles):
    """Adds faces to a mesh between points it has (n x 3 of their numbers; `places` are those of all its points in metres): with the material of a face beside, on the map where
    that one goes on (`spots_beside`), and no point new, so weights and shape keys stay as they are."""
    import bmesh
    mesh = obj.data
    mesh.calc_loop_triangles()

    def read(some, word, wide=1, kind=np.int64):
        out = np.empty(wide * len(some), kind)
        some.foreach_get(word, out)
        return out.reshape(-1, wide) if wide > 1 else out

    faces, loops = read(mesh.loop_triangles, "vertices", 3), read(mesh.loop_triangles, "loops", 3)
    material = read(mesh.polygons, "material_index")[read(mesh.loop_triangles, "polygon_index")]
    spots = {layer.name: spots_beside(places, faces, read(layer.data, "uv", 2, np.float32)[loops], material, triangles) for layer in mesh.uv_layers}
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    for row, corners in enumerate(triangles.tolist()):
        face = bm.faces.new([bm.verts[number] for number in corners])
        face.smooth = True
        for name, (flat, beside) in spots.items():
            face.material_index = int(material[beside[row]])
            for loop, spot in zip(face.loops, flat[row]):
                loop[bm.loops.layers.uv[name]].uv = spot
    bm.to_mesh(mesh)
    bm.free()
    obj.data.update()


def hang(obj, bones, old, new, least=1e-4):
    """Gives the points of a mesh other weights (n x bones), those that change; which ones did comes back (a bool per point)."""
    groups = {group.name: group for group in obj.vertex_groups}
    points, changed = np.nonzero(np.abs(new - old) > least)
    for point, bone in zip(points.tolist(), changed.tolist()):
        name, share = bones[bone], float(new[point, bone])
        if share > least:
            (groups.get(name) or groups.setdefault(name, obj.vertex_groups.new(name=name))).add([point], share, "REPLACE")
        elif name in groups:
            groups[name].remove([point])
    return np.bincount(points, minlength=len(old)) > 0


def evened_up(at, grids, belt, pit):
    """The sides of a trunk without the step the elbows left in them."""
    for grid in grids:
        # (What is tucked in under a belt stays as it was tucked in.)
        rows = [row for row in range(len(grid)) if (grid[row] >= 0).all() and belt < at[grid[row], 2].mean() < pit - 0.02]
        if len(rows) < 3:
            continue
        for column in [*range(8), *range(grid.shape[1] - 8, grid.shape[1])]:
            thread, share = grid[rows, column], 1.0 - min(column, grid.shape[1] - 1 - column) / 8
            for _ in range(24):
                at[thread[1:-1], :2] += share * 0.5 * ((at[thread[:-2], :2] + at[thread[2:], :2]) / 2 - at[thread[1:-1], :2])


def armless(follow, at, trunk, look):
    """The weights of a trunk without those of the arms, from the armpit down over a hand's breadth."""
    arms = np.array([bone.startswith(("LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand", "LeftElbow", "RightElbow", "LeftWrist", "RightWrist")) for bone in look.bones])
    follow, much = follow.copy(), np.zeros(len(follow))
    much[trunk] = eased((look.pit - 0.02 - at[trunk, 2]) / 0.07)
    follow[:, arms] *= (1 - much)[:, None]
    total = follow.sum(axis=1, keepdims=True)
    return np.where(total > 1e-3, follow / np.maximum(total, 1e-3), follow)


def off_the_arms(look, made):
    """The trunk of a top goes with no forearm. As a body is made its elbows are near the waist, and the cloth there took a share of them: with the arms down it stood out in a notch at each side."""
    part = made.get("top")
    if part is None:
        return
    grids = [part.cloth.pieces[name].grid for name in ("front", "back") if name in part.cloth.pieces]
    trunk = np.unique(np.concatenate([grid.ravel() for grid in grids]))
    trunk = trunk[trunk >= 0]
    arms = np.array([bone.startswith(("LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand", "LeftElbow", "RightElbow", "LeftWrist", "RightWrist")) for bone in look.bones])
    follow = part.follow = np.array(part.follow, float)
    # The elbow left its mark in the form as well, a step in the line of the waist: up the sides each thread is evened out from hem to armpit. (Not of a dress, which is cut to a waist: that was ironed out.)
    at, below = part.cloth.at, made.get("bottom")
    belted = below is not None and below.how.get("belted") and "band" in below.cloth.pieces
    belt = below.cloth.at[np.unique(below.cloth.pieces["band"].grid), 2].max() + 0.015 if belted else -np.inf
    # (`evened` is True: every cloth has a method of that name, and asked for that alone no top at all was evened out. A coat or a quilted jacket did that before it got its form at the sides, which was ironed out here.)
    # (Nor of what an apron is tied over: its sides, drawn in under the band, went up and in again, and the trousers came through.)
    if "strap" not in part.cloth.pieces and getattr(part.cloth, "evened", False) is not True and not hasattr(part.cloth, "apron"):
        evened_up(at, grids, belt, look.pit)
        if below is not None and getattr(part.cut, "straight", 0):
            toon_tops.over_what_is_worn(part.cloth, part.cut, below.cloth, look, follow, below.follow)
    # From the armpit down over a hand's breadth.
    much = np.zeros(len(follow))
    much[trunk] = eased((look.pit - 0.02 - part.cloth.at[trunk, 2]) / 0.07)
    follow[:, arms] *= (1 - much)[:, None]
    # And a long sleeve goes with no trunk from the middle of the upper arm on: at the elbow it was left hanging at the waist.
    trunks = np.array([bone.startswith(("Hips", "Spine", "Neck")) or "UpLeg" in bone for bone in look.bones])
    for name, side in (("left", "Left"), ("right", "Right")):
        for piece in [piece for piece in part.cloth.pieces if piece.split()[0] == name]:
            some = np.unique(part.cloth.pieces[piece].grid)
            some = some[some >= 0]
            way = look.joints[side + "ForeArm"] - look.joints[side + "Arm"]
            down = ((part.cloth.at[some] - look.joints[side + "Arm"]) @ way) / (way @ way)
            follow[np.ix_(some, np.flatnonzero(trunks))] *= (1 - eased((down - 0.40) / 0.25))[:, None]
    total = follow.sum(axis=1, keepdims=True)
    lost = total[:, 0] < 1e-3
    follow[~lost] /= total[~lost]
    if lost.any():
        follow[lost] = 0
        follow[lost, list(look.bones).index("Spine1")] = 1


def bare_arms(look, made, step):
    """The steps without those of the arms below their short sleeves: the elbow of a stout man rests on the side of his tee as he is made, was taken for skin under it, and stood out as a black thorn."""
    long = made["top"].how.get("sleeve_long") if "top" in made else None
    if not long:
        return step
    out, loose = step.copy(), getattr(made["top"].cut, "loose", np.zeros(0, int))
    for side in ("Left", "Right"):
        arm = [number for number, bone in enumerate(look.bones) if bone.startswith((side + "Arm", side + "ForeArm", side + "Hand", side + "ElbowHelper", side + "WristHelper"))]
        way = look.joints[side + "ForeArm"] - look.joints[side + "Arm"]
        down = ((look.skin.points - look.joints[side + "Arm"]) @ way) / (way @ way)
        bare = (np.asarray(look.skin.weights)[:, arm].sum(axis=1) > 0.5) & (down > long + 0.12)
        out[bare] = 0
        loose = loose[~bare[loose]] if len(loose) else loose
        made["top"].cut.lining = [tuple(part[~bare[row[0]]] for part in row) for row in getattr(made["top"].cut, "lining", ())]
    made["top"].cut.loose = loose
    return out


def gently(points, step, near=0.0020, more=0.25):
    """The skin goes in under a hem little by little: at the most `near` metres at its edge, and `more` for each metre farther in. All at once it left a hole under the cuff of short trousers, through
    which one saw what is behind the leg: the first row of faces under the cloth ran straight into the thigh."""
    far, bare = np.linalg.norm(step, axis=1), np.abs(step).max(axis=1) < 1e-4
    some = np.flatnonzero(~bare)
    if not len(some) or not bare.any():
        return step
    apart = np.concatenate([np.sqrt(((points[few, None] - points[bare][None]) ** 2).sum(axis=2).min(axis=1)) for few in np.array_split(some, len(some) // 300 + 1)])
    out = step.copy()
    out[some] *= (np.minimum(far[some], near + more * np.maximum(apart - 0.012, 0)) / far[some])[:, None]
    return out


def eased_in(look, made, step):
    """The steps `gently`, but for the skin that nobody can look at from under a hem."""
    # (In a long sleeve a wrist goes in as deep as it can: the cuff lies close round it.)
    deep = np.asarray(look.skin.weights)[:, [number for number, bone in enumerate(look.bones) if "Arm" in bone or "Hand" in bone or "Wrist" in bone or "Elbow" in bone]].sum(axis=1) > 0.5
    height = look.skin.points[:, 2]
    if "top" in made and hasattr(made["top"].cut, "lapel"):
        # (Under a jacket nobody looks in under the cloth: between its edge and the blouse there is skin that did not go in, and held back what is beside it it came out through the blouse.)
        # (But round the neck one sees the skin go in: in one step its shade ran up over the collar, dark cracks in the throat of who has a full one.)
        deep |= (height > look.pit - 0.05) & (made["top"].cut.collar.height(look.skin.points) < made["top"].how["band_up"] - 0.010)
    below = made["bottom"].cut if "bottom" in made else None
    if getattr(below, "under", False):
        # (Nor over the fork of the legs, if their hem is well below that: the skin right in the fork stays, and held back beside it a heavy belly stood out through the trousers.)
        deep |= toon_legs.skin_inside(look, below) & (height > max(below.crotch[2], below.hem_low + 0.10))
    return np.where(deep[:, None], step, gently(look.skin.points, step))


def apply(scene):
    """Takes the old clothes off and puts the new ones on. Who has no outfit here keeps what they wear, and so does a garment the outfit says nothing of."""
    if scene.name not in OUTFITS:
        scene.say(f"no pattern for {scene.name}: the clothes stay as they are")
        return
    # First, for what is cut from the skin goes as it does.
    toon_neck.apply(scene)
    before, stood = scene.points(scene.body), scene.joints()
    look, outfit, new = gathered(scene), OUTFITS[scene.name], []
    # For `keep_bare`: what goes in below, and what is only known at the end.
    scene.skin_whole, scene.came_in = bool(getattr(look, "whole", False)), None
    if look.shoes is not None:
        scene.came_in = SimpleNamespace(points=look.shoes.points.copy(), triangles=look.shoes.triangles.copy(), weights=look.shoes.weights.copy(), bones=list(look.bones))
    toon_tailor.FOLDED[:] = OUR_FOLDS if scene.name.startswith("parle-") else (1.0, 1.0)
    try:
        made = cut_and_painted(look)
    finally:
        toon_tailor.FOLDED[:] = 1.0, 1.0
    if "top" not in made:
        # The old top stays, or there is none: nothing of the neck comes in sight that was not.
        look.mend, look.skin.points, look.eased = look.mend[:0], look.skin.points - look.eased, 0 * look.eased
    if scene.name.startswith("parle-"):
        off_the_arms(look, made)
    step = drawn_in(look, made)
    parts = {word: (part, mesh_of(part.cloth, part.sheet, part.follow)) for word, part in made.items()}
    if "shoes" in outfit:
        shoe = toon_shoes.shod(look, outfit["shoes"])
        parts["shoes"] = shoe, toon_shoes.pair_of(look, shoe)
        foot = tucked(toon_shoes.covered_foot(shoe), look.skin, 0.012, -0.02, more=0.0)
        step = np.where((np.linalg.norm(foot, axis=1) > np.linalg.norm(step, axis=1))[:, None], foot, step)
    if scene.name.startswith("parle-"):
        step = bare_arms(look, made, step)
        step = eased_in(look, made, step)
    if getattr(look, "stood_out", (0,))[0]:
        scene.say("skin that stood over the cloth beside the neckline: {} places by up to {:.1f} mm, now {}".format(look.stood_out[0], 1000 * look.stood_out[1], look.stood_out[2]))
    if len(look.mend):
        sewn(scene.body, look.skin.points, look.mend)
        scene.say(f"notches in the torn edge of the skin closed with {len(look.mend)} triangles")
    # (A torn skin has none under the clothes.)
    ways = as_the_cloth(look, made, step) if getattr(look, "whole", False) else None
    if ways is not None:
        step = to_the_joints(look, made, step, ways)
        if "top" in made:
            step = none_turned_over(look, made["top"], inside_in_every_pose(look, made["top"], folded_in(look, made["top"], step, ways), ways))
    scene.move(scene.body, step + look.eased)
    if ways is not None:
        scene.hung = SimpleNamespace(bones=list(look.bones), weights=np.array(look.skin.weights, float), changed=hang(scene.body, look.bones, look.skin.weights, ways))
    scene.say(f"skin tucked in under the cloth: {int((np.abs(step).max(axis=1) > 1e-4).sum())} points, by up to {1000 * np.linalg.norm(step, axis=1).max():.0f} mm")
    for word, name in (("top", "Outfit_Top"), ("bottom", "Outfit_Bottom"), ("shoes", "Footwear")):
        if word not in parts:
            continue
        part, (points, faces, uv, follow) = parts[word]
        old = [obj for obj in scene.garments if obj.name.startswith(name)]
        was = sum(len(scene.triangles(obj)[0]) for obj in old)
        stay = {slot.material for obj in scene.meshes if obj not in old for slot in obj.material_slots}
        for obj in old:
            # A removed mesh leaves its material behind, and with it the name the new one is to have in the file.
            for slot in obj.material_slots:
                if slot.material and slot.material not in stay:
                    slot.material.name = "old"
            scene.remove(obj)
        material = scene.material(f"Roupa_{word}", roughness=part.rough)
        next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED").inputs["Specular IOR Level"].default_value = shine_of(word, outfit[word])
        obj = scene.add_mesh(name, points, faces, uv=uv, material=material, weights={bone: follow[:, number] for number, bone in enumerate(look.bones) if follow[:, number].any()})
        new.append(obj)
        scene.write_map(obj, part.sheet.colour, name=f"{scene.name}-{word}")
        scene.write_map(obj, part.sheet.normal_map(), "Normal", name=f"{scene.name}-{word}-relevo")
        scene.say(f"{name}: {was} triangles before, {len(scene.triangles(obj)[0])} now; map {part.sheet.size} at {part.sheet.scale / 1000:.2f} points a millimetre")
    if scene.who:
        # An outfit of Rio is all they wear: a man on the beach has no top, though the one his file is of came in one.
        for obj in [obj for obj in scene.garments if obj not in new]:
            scene.remove(obj)
    if "shoes" in parts:
        # In high heels the body stands higher, with all that is on it by now.
        toon_shoes.raised(scene, parts["shoes"][0])
    joints = scene.joints()
    scene.tucked, scene.lifted = scene.points(scene.body) - before, {name: joints[name] - place for name, place in stood.items()}
