"""
    License information: data/licenses/makehuman_license.txt

    The colour of the skin from the neck down, for people who come from `toon_start`: their map is one even tone, painted with their head. This step lays over it what makes a body look warm and alive,
    by rules chosen by eye: redder and a little darker at knees, elbows, knuckles, fingertips, toes and heels, and where a limb turns away from the front; lighter in the palms and
    under the feet. Matt. The head keeps what `toon_heads` painted, and neck and body the same tone as it.

    Everything is a factor on the colour that is there, so it goes with every tone.
"""
import numpy as np

# How much of red, green and blue is left at the strongest of each rule. A blush takes blue and green and hardly any red.
WARM, SHADE, PALE = np.array([0.965, 0.80, 0.755]), np.array([0.86, 0.765, 0.735]), np.array([1.10, 1.115, 1.12])
# What lies over all of the skin, head and body alike: the one place where the tone of
# everybody is set. Warm golden brown on the open planes: the paint of the heads leans to red, and red belongs only where the blood shows (ears, nose, cheeks, lids, knuckles, knees, elbows).
GOLD = np.array([0.995, 1.045, 0.945])
# The sun lies on face and arms: a shade darker and redder there than on the legs.
SUNNED, LEGS = np.array([0.970, 0.935, 0.91]), np.array([0.985, 0.955, 0.935])
SIDES = ("Left", "Right")


def soft(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def ball(points, middle, reach):
    """1 at a place, softly down to 0 at `reach` metres from it."""
    return soft(1 - np.linalg.norm(points - middle, axis=1) / reach)


def shares(points, normals, joints, on):
    """How much each rule counts at each point (n): {"warm", "shade", "pale"}. Points at rest in metres, the face to -y; `on(bone)`: how much of a point hangs on a bone."""
    warm, shade, pale = (np.zeros(len(points)) for _ in range(3))
    tall = joints["Head"][2]
    for side in SIDES:
        at = lambda name: joints[side + name]
        # The knee from in front, the elbow from behind, the heel from below and behind.
        knee, elbow, ankle = at("Leg"), at("ForeArm"), at("Foot")
        warm += 0.65 * ball(points, knee + (0, -0.05, 0.005), 0.075 * tall / 1.45) * soft(-normals[:, 1] + 0.3)
        bend = elbow - (at("Arm") + at("Hand")) / 2
        bend = bend / max(np.linalg.norm(bend), 1e-9)
        warm += 0.6 * ball(points, elbow + 0.03 * bend, 0.075) * soft(normals @ bend + 0.4)
        warm += 0.6 * ball(points, ankle + (0, 0.05, -0.045), 0.065)
        for part in ("Foot",):
            warm += 0.35 * ball(points, ankle + ((1 if side == "Left" else -1) * 0.03, 0, 0), 0.035)
        toes = on(side + "ToeBase")
        warm += 0.5 * soft(toes)
        hand = sum(on(bone) for bone in joints if bone.startswith(side + "Hand"))
        palm = np.cross(at("HandIndex1") - at("Hand"), at("HandPinky1") - at("Hand"))
        palm *= (1 if side == "Left" else -1) / np.linalg.norm(palm)
        # The side of the hand the thumb closes to is the palm: `palm` is turned to it by where the thumb's end lies.
        if (at("HandThumb4") - at("Hand")) @ palm < 0:
            palm = -palm
        inside = soft((normals @ palm + 0.1) / 0.7)
        pale += 0.75 * hand * inside
        sole = soft((-normals[:, 2] - 0.35) / 0.5) * (on(side + "Foot") + toes)
        pale += 0.8 * sole
        for finger in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
            for number, much, reach in ((1, 0.55, 0.018), (2, 0.6, 0.014), (3, 0.4, 0.012), (4, 0.75, 0.018)):
                warm += much * ball(points, at(f"Hand{finger}{number}"), reach) * (1 - 0.6 * inside)
        warm += 0.12 * hand * (1 - inside)
        # A soft shade between the fingers and between the toes.
        across = at("HandIndex1") - at("HandPinky1")
        fingers = sum(on(f"{side}Hand{finger}{number}") for finger in ("Index", "Middle", "Ring", "Pinky") for number in (1, 2, 3))
        shade += 0.8 * fingers * soft((np.abs(normals @ across) / np.linalg.norm(across) - 0.35) / 0.6) + 0.7 * soft(toes) * soft((np.abs(normals[:, 0]) - 0.3) / 0.6)
        # Where a limb turns away to its sides and its back.
        leg = on(side + "UpLeg") + on(side + "Leg")
        arm = on(side + "Arm") + on(side + "ForeArm")
        aside = 1 - np.abs(normals[:, 1])
        shade += 0.55 * leg * soft((aside - 0.25) / 0.75) + 0.30 * leg * soft(normals[:, 1])
        shade += 0.35 * arm * soft(normals[:, 1] * 0.7 - normals[:, 2] * 0.7)
    trunk = sum(on(bone) for bone in ("Hips", "Spine", "Spine1", "Spine2"))
    shade += 0.25 * trunk * soft(np.abs(normals[:, 0]))
    head = on("Head") + on("Neck")
    stays = 1 - soft(head)
    return {name: np.clip(some, 0, 1) * stays for name, some in (("warm", warm), ("shade", shade), ("pale", pale))}


def factors(found):
    """The factor on the colour of each point (n x 3)."""
    out = np.ones((len(found["warm"]), 3))
    for name, colour in (("shade", SHADE), ("warm", WARM), ("pale", PALE)):
        out *= 1 + found[name][:, None] * (colour - 1)
    return out


def on_map(uv, size, some=600):
    """`toon_skin.texels` a few triangles at a time: (texels, faces, shares) again and again. All at once a head on a large map took twelve gigabytes."""
    import toon_skin

    # (Between lip and mouth some faces of the plain skin reach across the whole map: nothing of theirs is told here.)
    wide = np.ptp(uv, axis=1).prod(axis=1)
    order = np.argsort(-wide)[(wide > 0.004).sum():]
    for few in np.array_split(order, len(order) // some + 1):
        held, face, share = toon_skin.texels(uv[few], size)
        yield held, few[face], share


def larger(image, size):
    """An image (rows x columns x 3) made `size` wide, straight between its points."""
    at = np.clip((np.arange(size) + 0.5) * len(image) / size - 0.5, 0, len(image) - 1)
    low = np.minimum(at.astype(int), len(image) - 2)
    share = at - low
    rows = image[low] * (1 - share)[:, None, None] + image[low + 1] * share[:, None, None]
    return rows[:, low] * (1 - share)[None, :, None] + rows[:, low + 1] * share[None, :, None]


def under_the_hair(scene, image):
    """Paints the skin under the hair in its colour, up to the edge `toon_hair_scalp` draws: so the edge is a clean line however coarse the locks end, and no bare skin shows between them."""
    who = scene.who or {}
    look, scalp_of = who.get("hair") or {}, who.get("scalp") or {}
    if look.get("style", "bald") == "bald" and not scalp_of.get("fade"):
        return
    import toon_hair_rio
    import toon_hair_scalp

    at, points = scene.marks(), scene.points(scene.body)
    triangles, loops = scene.triangles(scene.body)
    scalp = toon_hair_scalp.Scalp(points, triangles, (at.middle, at.unit), scene.points(scene.brows)[:, 2].max(), toon_hair_rio.look_of(who)["line"])
    # The bare notch before the ear stood up behind the sideburn like the tip of an elf's.
    scalp.close_notch()
    scalp.close_over_ear()
    uv = np.empty(2 * len(scene.body.data.loops))
    scene.body.data.uv_layers.active.data.foreach_get("uv", uv)
    high = (points[triangles][:, :, 2] > at.chin[2]).all(axis=1) & ~scene.lining()[triangles].any(axis=1)
    # The new lids lie on the map where faces that are folded away have their places too: round the eyes nothing is painted, nor right beside.
    near = np.min([np.linalg.norm(points - eye, axis=1) for eye, _ in scene.balls()], axis=0)[triangles].max(axis=1) < 0.62 * at.unit
    eyes = np.zeros(image.shape[:2], bool)
    for held, _, _ in on_map(uv.reshape(-1, 2)[loops[near]], len(image)):
        eyes.reshape(-1)[held] = True
    for _ in range(4):
        eyes = eyes | np.roll(eyes, 1, 0) | np.roll(eyes, -1, 0) | np.roll(eyes, 1, 1) | np.roll(eyes, -1, 1)
    eyes = eyes.reshape(-1)
    ink = np.array(scalp_of.get("colour") or look.get("colour") or (40, 30, 26), float) / 255
    flat, most = image.reshape(-1, 3), np.zeros(image.shape[0] * image.shape[1])
    # (Laid on once, when all is known: a pixel at the rim of two triangles comes twice, and painted twice the net of the skin showed as dark scratches.)
    for held, face, share in on_map(uv.reshape(-1, 2)[loops[high]], len(image)):
        places = (points[triangles[high]][face] * share[..., None]).sum(axis=1)
        much = toon_hair_scalp.painted(scalp, places, scalp_of.get("fade"), scalp_of.get("strength"))
        much[eyes[held]] = 0
        np.maximum.at(most, held, much)
    flat += most[:, None] * (ink - flat)


def nails(scene, image, much=0.75):
    """The nails of fingers and toes: rosy and lighter than the skin, a little darker where they begin."""
    import toon_skin

    size, flat = len(image), image.reshape(-1, 3)
    rows, columns = np.mgrid[0:size, 0:size]
    share = toon_skin.nail_share(np.stack([(columns.ravel() + 0.5) / size, (rows.ravel() + 0.5) / size], axis=1))
    some = np.flatnonzero(share > 0)
    own = flat[some]
    rosy = np.clip(own * (1.10, 1.06, 1.08) + (0.055, 0.020, 0.025), 0, 1)
    flat[some] += much * share[some][:, None] * (rosy - own)


def apply(scene):
    body = scene.body
    points, normals, joints = scene.points(body), scene.normals(body), scene.joints()
    known = {}

    def on(bone):
        if bone not in known:
            known[bone] = scene.share(body, bone, children=False) if bone in scene.rig.data.bones else np.zeros(len(points))
        return known[bone]

    found = factors(shares(points, normals, joints, on))
    legs = soft(sum(on(side + bone) for side in SIDES for bone in ("UpLeg", "Leg", "Foot", "ToeBase")) + 0.5 * on("Hips"))[:, None]
    found = found * (SUNNED + legs * (LEGS - SUNNED))
    image = scene.read_map(body)[:, :, :3]
    size = image.shape[0]
    # The rules are soft and the points far apart: a quarter of the map tells them as well, and the rim of each piece takes the factor of its neighbour, or a seam shows as a pale line.
    small = size // 4
    triangles, loops = scene.triangles(body)
    uv = np.empty(2 * len(body.data.loops))
    body.data.uv_layers.active.data.foreach_get("uv", uv)
    laid, there = np.zeros((small * small, 3)), np.zeros(small * small, bool)
    for held, face, share in on_map(uv.reshape(-1, 2)[loops], small, 3000):
        laid[held], there[held] = (found[triangles[face]] * share[..., None]).sum(axis=1), True
    laid, there = laid.reshape(small, small, 3), there.reshape(small, small)
    for _ in range(4):
        around = sum(np.roll(laid * there[..., None], step, axis=axis) for step in (-1, 1) for axis in (0, 1))
        count = sum(np.roll(there.astype(float), step, axis=axis) for step in (-1, 1) for axis in (0, 1))
        new = ~there & (count > 0)
        laid[new] = around[new] / count[new][:, None]
        there = there | new
    laid[~there] = 1
    laid = larger(laid, size)
    image = np.clip(image * laid * GOLD, 0, 1)
    under_the_hair(scene, image)
    nails(scene, image)
    scene.write_map(body, image)
    shader = scene.shader(body)
    shader.inputs["Roughness"].default_value = 0.72
    # No shine at all: it is white light, a grey veil over a dark skin, and brows and lashes were grey by it.
    shader.inputs["Specular IOR Level"].default_value = 0.0
    for part in (scene.brows, scene.eyes):
        scene.shader(part).inputs["Specular IOR Level"].default_value = 0.0
    scene.say(f"the body warmed and shaded on its own tone; the map {size} wide")
