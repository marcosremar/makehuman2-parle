"""What the light of the game does not do, written into the file for the game (numpy and scipy): the last step of `toon_game.py`.

The player draws no shadow of one part of a person on another and no darkness where little light gets in, throws the relief of a cloth away when it is faint on the whole of its map, and
does not know "no gloss" (`KHR_materials_specular`). It also draws colours stronger than they are painted: of the colours of the wardrobe one in four lost one of its three lights
altogether, and a pink shirt shone like a sign. A person who looks right in the editor so came out flat there: a chin without a shade under it, hair in one piece, cloth like plastic.
Here

  - every point of skin, hair, clothes and shoes gets the share of the sky it sees past all the others (`COLOR_0`, which the player multiplies the colour with),
  - the relief of a cloth is made strong enough to be seen, and to be kept,
  - what was to have no gloss is told to be rough, and what shines is not told smoother than the player takes,
  - every picture of colours is painted by so much weaker as the player makes it stronger.

The finished file, which the editor reads, stays as it is.

License information: data/licenses/makehuman_license.txt
"""
import io

import numpy as np

import toon_glb
from toon_tailor import eased, open_sky

# What gets shade, by how the name of its mesh begins: how dark it is where no light comes at all, and how much of each colour goes with it. Shade on skin is red, for light goes a little way
# through it. The clothes have the light of the sky in their paint already (`toon_tailor.shaded`), so little is added.
SHADE = {"Body": (0.62, (0.80, 1.0, 1.08)), "Acc_Hair": (0.70, (1.0, 1.0, 1.0)), "Outfit_": (0.20, (1.0, 1.0, 1.0)), "Footwear": (0.30, (1.0, 1.0, 1.0))}
# A point that an expression moves so far (metres) has no shade of its own from what lies beside it at rest: lips part, lids shut.
MOVES = 0.0015, 0.0060
# The player leaves a relief out whose normals lean less than KEPT (their mean over all of the map; AIM leaves a little to spare). Half of a map and more is empty, and that counted too: the folds
# of a shirt were gone for the bare field beside them. So the empty part, FAR points of the map and more from any cloth, leans as much as it takes, up to LEANS; nobody sees it.
KEPT, AIM, LEANS, FAR = 0.09, 0.10, 0.85, 12
# And how far the normals of the cloth itself should lean (the mean), told by the `scale` of the map, `MOST` times what is painted at the most: faint folds are lost in the light of the game.
CLOTH, MOST = 0.08, 2.0
ROUGH = 0.95
# What is told smoother than SHINES the player makes wholly dull as it reads the file: leather came out as suede, a polished shoe as felt. So nothing worn is told smoother than that; and as the player does not know how
# much light a thing throws back either, one that throws back less is told rougher, by up to so much more.
SHINES, FAINTER, WORN = 0.50, 0.20, ("Roupa_", "Toon_")
# What undoes the colour grade of the player (more contrast, more of every colour): how much of a colour's distance from grey is left, and the power its light is raised to, about a middle
# grey. Chosen on a hundred colours of the wardrobe, drawn by the player's own renderer: the mean error in tone (CIELAB a, b) fell from 6.4 to 3.8 in the light of a shop and from 4.4 to 3.2
# in the street, and the colours with one light at nothing from 25 in 100 to 3. With PALER at 0.85 the shop came out nearer still, and a yellow dull.
PALER, FLATTER, GREY = 0.89, 0.93, 0.18
# Skin is mended by this share of that: wholly undone it looked grey beside the warm rooms of the game.
SKIN = ("Body",), 0.4


def samples(points, triangles, longest=0.006):
    """Points all over a surface, none much farther than `longest` from the next: its corners and as many in each triangle as it takes."""
    out = [points[np.unique(triangles)]]
    a, b, c = (points[triangles[:, corner]] for corner in range(3))
    parts = np.ceil(np.maximum.reduce([np.linalg.norm(one - two, axis=1) for one, two in ((a, b), (b, c), (c, a))]) / longest).astype(int)
    for many in np.unique(parts):
        some = parts == many
        for i in range(many):
            for j in range(many - i):
                s, t = (i + 1 / 3) / many, (j + 1 / 3) / many
                out.append(a[some] * (1 - s - t) + b[some] * s + c[some] * t)
    return np.concatenate(out)


def eased_over(values, triangles, place, rounds=2):
    """Values of points evened out along the edges of their surface; points at one place count as one."""
    many = place.max() + 1
    mean = np.bincount(place, values, many) / np.maximum(np.bincount(place, minlength=many), 1)
    edges = place[np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])]
    both = np.concatenate([edges, edges[:, ::-1]])
    beside = np.bincount(both[:, 0], minlength=many)
    for _ in range(rounds):
        around = np.bincount(both[:, 0], mean[both[:, 1]], many) / np.maximum(beside, 1)
        mean = np.where(beside > 0, 0.5 * (mean + around), mean)
    return mean[place]


def told(name):
    """The shade a mesh gets, by its name, or None: eyes, teeth and brows get none."""
    return next((SHADE[start] for start in SHADE if name.startswith(start)), None)


def shaded(doc, binary):
    """Gives every mesh of `SHADE` the light its points get past the whole person, as colours of its points. How dark each came out: {mesh: the mean and the least of its light}."""
    import toon_game

    binary, parts, said = bytearray(binary), [], {}
    for name, mesh in toon_game.meshes_of(doc).items():
        for part in mesh["primitives"]:
            if told(name) or name.startswith("Acc_"):
                read = lambda word: toon_glb.to_blender(toon_glb.accessor(doc, binary, part["attributes"][word]).astype(float))
                parts.append((name, part, read("POSITION"), read("NORMAL"), toon_glb.accessor(doc, binary, part["indices"]).reshape(-1, 3).astype(int)))
    if not parts:
        return binary, said
    around = np.concatenate([samples(points, triangles) for _, _, points, _, triangles in parts])
    for name, part, points, normals, triangles in parts:
        if not told(name):
            continue
        deep, tint = told(name)
        # The two sides of a cloth meet at its hem: they are told apart by where they look, or the dark within comes round the edge.
        place = np.unique(np.concatenate([np.round(points, 5), np.sign(np.round(normals, 1))], axis=1), axis=0, return_inverse=True)[1].ravel()
        light = eased_over(open_sky(points, normals, around), triangles, place)
        moved = np.zeros(len(points))
        for target in part.get("targets", ()):
            moved = np.maximum(moved, np.linalg.norm(toon_glb.accessor(doc, binary, target["POSITION"]), axis=1))
        light = light + (1 - light) * eased((moved - MOVES[0]) / (MOVES[1] - MOVES[0]))
        colour = np.clip(1 - deep * (1 - light)[:, None] ** 1.2 * np.asarray(tint), 0, 1)
        said[name] = float(light.mean()), float(light.min())
        doc["accessors"].append({"componentType": 5121, "normalized": True, "count": len(points), "type": "VEC4"})
        part["attributes"]["COLOR_0"] = len(doc["accessors"]) - 1
        toon_game.put(doc, binary, part["attributes"]["COLOR_0"], np.rint(255 * np.concatenate([colour, np.ones((len(points), 1))], axis=1)).astype(np.uint8))
    return binary, said


def picture_of(doc, binary, number):
    """An image of the file, by its number."""
    from PIL import Image

    view = doc["bufferViews"][doc["images"][number]["bufferView"]]
    start = view.get("byteOffset", 0)
    return Image.open(io.BytesIO(bytes(binary[start:start + view["byteLength"]])))


def put_picture(doc, binary, number, picture):
    """Another picture in the place of an image of the file, written the way that one was."""
    kept, entry = io.BytesIO(), doc["images"][number]
    picture.save(kept, **({"format": "JPEG", "quality": 93, "subsampling": 0} if entry["mimeType"] == "image/jpeg" else {"format": "PNG", "optimize": True}))
    binary.extend(b"\0" * (-len(binary) % 4))
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(kept.getvalue())})
    binary.extend(kept.getvalue())
    entry["bufferView"] = len(doc["bufferViews"]) - 1


def leaning(picture):
    """The mean of how far the normals of a map lean, as the player reckons it."""
    return float(np.linalg.norm(np.asarray(picture.convert("RGB").resize((128, 128)), float)[..., :2] / 127.5 - 1, axis=2).mean())


def used(doc, binary, material, size, far=0):
    """Which points of a map (`size`: wide, high) the meshes of a material lie on, and those up to `far` from them."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import distance_transform_edt

    plan = Image.new("1", size)
    draw = ImageDraw.Draw(plan)
    for mesh in doc["meshes"]:
        for part in mesh["primitives"]:
            if part.get("material") == material and "TEXCOORD_0" in part["attributes"]:
                places = toon_glb.accessor(doc, binary, part["attributes"]["TEXCOORD_0"]) * size
                for corners in places[toon_glb.accessor(doc, binary, part["indices"]).reshape(-1, 3).astype(int)]:
                    draw.polygon([tuple(corner) for corner in corners], fill=1, outline=1)
    there = np.asarray(plan)
    return distance_transform_edt(~there) <= far if there.any() else there


def relieved(doc, binary):
    """Makes the relief of the clothes strong enough to be seen and kept by the player: {material: what was done}."""
    from PIL import Image

    said = {}
    for number, material in enumerate(doc.get("materials", ())):
        relief = material.get("normalTexture")
        if not relief:
            continue
        image = doc["textures"][relief["index"]]["source"]
        picture = picture_of(doc, binary, image).convert("RGB")
        ways = np.asarray(picture, float)[..., :2] / 127.5 - 1
        on = used(doc, binary, number, picture.size)
        lean = float(np.linalg.norm(ways[on], axis=1).mean()) if on.any() else 0.0
        if lean < 0.002:
            continue
        scale = relief["scale"] = round(relief.get("scale", 1.0) * float(np.clip(CLOTH / lean, 1, MOST)), 3)
        whole, empty = leaning(picture) * scale, ~used(doc, binary, number, picture.size, FAR)
        if whole < AIM and empty.any():
            # In the least lean of the field there is: one plain colour, which takes no room in the file.
            slope = min((AIM - whole) / empty.mean() / scale + 0.01, LEANS / scale, 0.9)
            points = np.array(picture)
            points[empty] = np.rint(127.5 * (1 + np.array((slope, 0, np.sqrt(1 - slope ** 2)))))
            put_picture(doc, binary, image, Image.fromarray(points))
            whole = leaning(picture_of(doc, binary, image)) * scale
        said[material["name"]] = f"relief of the cloth {lean:.3f}, told {scale:.1f} times as strong; of the whole map {whole:.3f}" + ("" if whole >= KEPT else ", TOO FAINT for the player")
    return said


def held(colour, much=1.0):
    """Colours (sRGB, 0..1) as they have to be painted to look, after the grade of the player, as they are given; `much`: by how much of the way."""
    colour = np.asarray(colour, float)
    light = np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)
    light = GREY * (light / GREY) ** (1 - much * (1 - FLATTER))
    grey = (light @ (0.2126, 0.7152, 0.0722))[..., None]
    light = np.clip(grey + (light - grey) * (1 - much * (1 - PALER)), 0, 1)
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-9) ** (1 / 2.4) - 0.055)


def repainted(doc, binary):
    """Every picture that gives a colour painted as `held` says; pictures of relief stay as they are. How many there were."""
    from PIL import Image

    import toon_game

    skin = {part.get("material") for name, mesh in toon_game.meshes_of(doc).items() if name in SKIN[0] for part in mesh["primitives"]}
    of_skin = {doc["textures"][doc["materials"][number]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"] for number in skin
               if number is not None and "baseColorTexture" in doc["materials"][number].get("pbrMetallicRoughness", {})}
    looks = [material.get("pbrMetallicRoughness", {}) for material in doc.get("materials", ())]
    pictures = {doc["textures"][look["baseColorTexture"]["index"]]["source"] for look in looks if "baseColorTexture" in look}
    steps = np.arange(256) / 255
    for number in sorted(pictures):
        picture = picture_of(doc, binary, number)
        clear = picture.convert("RGBA").getchannel("A") if "A" in picture.getbands() else None
        points = np.asarray(picture.convert("RGB"))
        out = Image.fromarray(np.rint(255 * held(steps[points], SKIN[1] if number in of_skin else 1.0)).astype(np.uint8))
        if clear is not None:
            out.putalpha(clear)
        put_picture(doc, binary, number, out)
    for look in looks:
        if "baseColorFactor" in look and "baseColorTexture" not in look:
            # (This one is told in light, not as a picture is.)
            light = np.asarray(look["baseColorFactor"][:3], float)
            told_ = held(np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-9) ** (1 / 2.4) - 0.055))
            look["baseColorFactor"] = [*np.where(told_ <= 0.04045, told_ / 12.92, ((told_ + 0.055) / 1.055) ** 2.4).round(5).tolist(), look["baseColorFactor"][3]]
    return len(pictures)


def for_its_light(doc, binary):
    """The whole of it, on a file as it is read: (its bytes, what was done to each material)."""
    binary, light = shaded(doc, binary)
    painted = repainted(doc, binary)
    said = {"colours": f"{painted} pictures", **{name: f"light {mean:.2f}, {least:.2f} at the least" for name, (mean, least) in light.items()}, **relieved(doc, binary)}
    for material in doc.get("materials", ()):
        look = material.get("pbrMetallicRoughness", {})
        gloss = material.get("extensions", {}).get("KHR_materials_specular", {}).get("specularFactor", 1)
        if gloss == 0:
            look["roughnessFactor"] = max(look.get("roughnessFactor", 1.0), ROUGH)
        elif look.get("roughnessFactor", 1.0) < SHINES and material.get("name", "").startswith(WORN):
            look["roughnessFactor"] = round(SHINES + FAINTER * (1 - min(gloss, 1)), 3)
    return binary, said
