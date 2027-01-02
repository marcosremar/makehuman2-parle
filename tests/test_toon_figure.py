"""The figures of our own people (`toon_figure`), their beards (`toon_whiskers`) and the colour of their skin (`toon_tone`): numpy alone, MakeHuman's free data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import toon_figure  # noqa: E402
import toon_heads  # noqa: E402
import toon_start  # noqa: E402
import toon_tone  # noqa: E402
import toon_whiskers  # noqa: E402
import toon_words  # noqa: E402

PEOPLE = {"larissa": "female", "gabriela": "female", "rafael": "male", "tiao": "male"}
made = {name: toon_start.shaped(sex, True, name) for name, sex in PEOPLE.items()}


def heads(name):
    points = made[name]
    at = toon_heads.marks_of(toon_start.to_blender(points))
    chin = at.middle[2] + toon_heads.shape.known(at).foot[2] * at.unit
    top = points[:toon_start.SKIN, 1].max()
    return top / (top - chin)


def test_they_are_drawn_figures():
    """Between six and seven heads and a half tall, as the words want them, both sides alike and the feet on the floor."""
    for name, points in made.items():
        assert 5.0 < heads(name) < 7.6, (name, heads(name))
        assert np.isfinite(points).all() and abs(points[:toon_start.SKIN, 1].min()) < 0.004, name
        joints = toon_start.joints_of(points)
        assert all(np.allclose(joints["Left" + bone] * (-1, 1, 1), joints["Right" + bone]) for bone in ("Arm", "Hand", "Leg", "Foot")), name


def test_who_is_broad_where():
    width = lambda name, bone: made[name] is not None and toon_start.joints_of(made[name])["Left" + bone][0]
    assert width("rafael", "Arm") > width("tiao", "Arm") and width("rafael", "Arm") > width("larissa", "Arm")

    def deep(name):
        joints, points = toon_start.joints_of(made[name]), made[name][:toon_start.SKIN]
        level = joints["LeftUpLeg"][1] + 0.35 * (joints["Neck"][1] - joints["LeftUpLeg"][1])
        some = points[(np.abs(points[:, 1] - level) < 0.02) & (np.abs(points[:, 0]) < 0.08)]
        return np.ptp(some[:, 2])
    assert deep("tiao") > 1.5 * deep("rafael"), "the belly carries the shirt"


def test_the_belly_of_a_fat_man_goes_ahead():
    """Measured on fat people he is there 0.8 to 1 times as deep as broad; ours was an egg, 0.71 at the lowest ribs, and stood out to the sides."""
    for name in ("manoel", "valdir", "tiao"):
        points = toon_start.shaped(toon_heads.PEOPLE_AND_TARGETS[name]["sex"], variant=name) if name not in made else made[name]
        joints = toon_start.joints_of(points)
        weights = toon_start.weights_of(points, joints)[:toon_start.SKIN]
        trunk = weights[:, [toon_start.NUMBER[bone] for bone in ("Hips", "Spine", "Spine1", "Spine2", "LeftUpLeg", "RightUpLeg")]].sum(axis=1) > 0.6
        level = (points[:toon_start.SKIN, 1] - joints["LeftUpLeg"][1]) / (joints["Neck"][1] - joints["LeftUpLeg"][1])
        at = lambda one: points[:toon_start.SKIN][trunk & (np.abs(level - one) < 0.035)]
        belly, chest, hips = at(0.22), at(0.62), at(-0.10)
        assert 0.85 < np.ptp(belly[:, 2]) / np.ptp(belly[:, 0]) < 1.15, name
        assert belly[:, 2].max() > chest[:, 2].max() + 0.05 and np.ptp(belly[:, 0]) < 1.15 * np.ptp(hips[:, 0]), name


def test_a_woman_has_a_neck():
    """From the chin to the pit of the throat a fifth to a third of a head, neither less (chin and collar met) nor more (a pole): longer on the tall and slim, shorter on the stout; chest and shoulders know nothing of it."""
    def neck(points):
        at = toon_heads.marks_of(toon_start.to_blender(points))
        foot = toon_heads.shape.known(at).foot
        _, pit, high = toon_figure.throat_of(points, at, foot)
        return (foot[2] - pit) / high
    for name in ("larissa", "gabriela", "rafael"):
        assert 0.21 < neck(made[name]) < 0.355, (name, neck(made[name]))
    for name in ("tiao", "kaua", "katia"):
        least, most = {"tiao": (0.155, 0.20), "kaua": (0.30, 0.355), "katia": (0.205, 0.23)}[name]
        assert least < neck(made[name] if name in made else toon_start.shaped(toon_heads.PEOPLE_AND_TARGETS[name]["sex"], variant=name)) < most, name
    short = made["larissa"].copy()
    under = np.full(toon_start.SKIN, -1.0)
    assert toon_figure.raised(short, under, (0.5 * neck(short), 2 * neck(short))) is short, "between the two it stays as it is"
    # (By nothing but heights: what is over the foot of the chin is head, and under it hangs the neck.)
    at = toon_heads.marks_of(toon_start.to_blender(short))
    foot = at.middle[2] + toon_heads.shape.known(at).foot[2] * at.unit
    longer = toon_figure.raised(short, (foot - short[:toon_start.SKIN, 1]) / at.unit, (0.32, 0.32))
    pit = at.middle[2] + toon_figure.throat_of(short, at, toon_heads.shape.known(at).foot)[1] * at.unit
    low = short[:toon_start.SKIN, 1] < pit
    assert np.array_equal(longer[:toon_start.SKIN][low], short[:toon_start.SKIN][low]) and abs(neck(longer) - 0.32) < 0.01, neck(longer)
    head = short[:toon_start.SKIN, 1] > foot
    assert np.ptp((longer - short)[:toon_start.SKIN][head & (np.abs(short[:toon_start.SKIN, 0]) < 0.08), 1]) < 1e-6, "the head goes up as one"
    was, now = (toon_start.joints_of(points) for points in (short, longer))
    assert np.allclose(was["LeftArm"], now["LeftArm"]) and np.allclose(was["LeftShoulder"], now["LeftShoulder"]) and now["Head"][1] > was["Head"][1] + 0.005
    words = [toon_words.figure_of("female", toon_words.summed([(toon_words.WORDS[word], 1.0) for word in line]))["neck"][0] for line in (["stout"], ["short neck"], [], ["long neck"], ["tall", "slim"])]
    assert words[0] < words[2] and words[1] < words[2] < words[3] and words[2] < words[4] and 0.21 <= min(words) and max(words) <= 0.27, words


def test_the_shoulders_of_a_woman_have_a_point():
    """From beside the neck the line falls softly to over the arm and only there steeply. Of somebody stout with narrow shoulders it fell in one slope of 42 degrees from the neck to the sleeve (Kátia, 2027-01-01)."""
    def falls(points):
        joints = toon_start.joints_of(points)
        line = toon_figure.line_over(points, joints, toon_start.weights_of(points, joints), (0.5, 1.2, 1.6))
        return (line[0] - line[1]) / (0.7 * joints["LeftArm"][0]), (line[1] - line[2]) / (0.4 * joints["LeftArm"][0])
    told = toon_figure.shouldered
    for name in ("katia", "marta", "ana", "rosa"):
        now = toon_start.shaped("female", variant=name)
        toon_figure.shouldered = lambda points: points
        try:
            toon_start.shaped.cache_clear()
            was = toon_start.shaped("female", variant=name)
        finally:
            toon_figure.shouldered = told
            toon_start.shaped.cache_clear()
        (line, over), before = falls(now), falls(was)[0]
        print(f"    {name}: falls {before:.2f} before, {line:.2f} now, {over:.2f} over the arm")
        assert line < np.tan(np.radians(28)) and line < before and over > 1.1 * line, (name, before, line, over)
        joints, old = toon_start.joints_of(now), toon_start.joints_of(was)
        assert np.allclose(joints["Neck"], old["Neck"], atol=0.002) and np.allclose(joints["Head"], old["Head"], atol=0.002) and 0 < joints["LeftArm"][1] - old["LeftArm"][1] < toon_figure.SHOULDER_UP * old["LeftArm"][0], name
        assert np.allclose(joints["LeftArm"] - joints["LeftHand"], old["LeftArm"] - old["LeftHand"], atol=0.004), "the arm goes up as one piece"
    toon_figure.shouldered = None
    try:
        assert np.array_equal(toon_start.shaped.__wrapped__("male", True, "tiao"), made["tiao"]), "a man knows nothing of it"
    finally:
        toon_figure.shouldered = told


def test_a_skull_is_a_ball_on_a_neck():
    """Seen from the side the nape goes in under the skull on everybody, by a tenth of a head and more against the line from the skull to the back between the shoulders: on the heavy men it was a straight line from the
    crown to the collar (0.06 to 0.075). It is drawn in there alone: throat, shoulders and back stay to a hundredth of a millimetre, a neck is as long as it was, and who has a nape is left alone."""
    before, raised, flat = {}, toon_figure.raised, toon_figure.flat_behind

    def seen(points, under, long):
        before["it"] = raised(points, under, long)
        return before["it"]

    def drawn_in(points, sex, name):
        """(The upper back of a man is the next step, and has a test of its own.)"""
        before["drawn in"] = points
        return flat(points, sex, name)

    toon_figure.raised, toon_figure.flat_behind = seen, drawn_in
    try:
        for name, sex in {"tiao": "male", "manoel": "male", "valdir": "male", "beto": "male", "pedro": "male", "katia": "female", "larissa": "female"}.items():
            now = toon_start.shaped.__wrapped__(sex, True, name)  # (Anew: what is kept from before knows nothing of the step between.)
            at = toon_heads.marks_of(toon_start.to_blender(now))
            foot = toon_heads.shape.known(at).foot
            _, pit, high = toon_figure.throat_of(now, at, foot)
            levels, depth = toon_figure.nape_of(now, at, foot, high)
            skull, back = (int(np.flatnonzero(some)[depth[some].argmin()]) for some in (levels > 0.3, (levels > -0.62) & (levels < -0.40)))
            some = np.arange(back, skull)
            hollow = (depth[some] - np.interp(levels[some], levels[[back, skull]], depth[[back, skull]])).max()
            print(f"    {name}: a hollow of {hollow:.3f} of a head")
            assert hollow > 0.10, (name, hollow)
            was, step = before["it"], np.abs(before["drawn in"] - before["it"]).max(axis=1)
            up = (was[:, 1] - at.middle[2] - foot[2] * at.unit) / (high * at.unit)
            ahead = was[:, 2] > toon_start.joints_of(was)["Neck"][2]
            assert step[(up < -0.50) | ahead].max() < 1e-5 and np.allclose(toon_figure.throat_of(was, at, foot), (_, pit, high)), name
            assert name not in ("katia", "larissa") or step.max() == 0, (name, step.max())
    finally:
        toon_figure.raised, toon_figure.flat_behind = raised, flat


def test_nobody_stands_swaybacked():
    """The small of the back lies in by no more than a tenth of the trunk from the line over seat and blades: the women had 0.115 to 0.145, and seen from the side their seat and the hem of every shirt stood out behind. And it is
    done by the levels sliding over each other: who had it right already is not touched, and nobody gets broader or slimmer."""
    for name in ("katia", "marta", "ana", "juliana", "larissa", "carlos", "tiao"):
        sex = PEOPLE.get(name) or toon_heads.PEOPLE_AND_TARGETS[name]["sex"]
        points = made[name] if name in made else toon_start.shaped(sex, variant=name)
        joints = toon_start.joints_of(points)
        weights = toon_start.weights_of(points, joints)
        deep = toon_figure.hollow_of(points, joints, weights)[1].max()
        assert (0.07 if sex == "female" else 0.04) < deep < 0.095, (name, deep)
        if sex == "male":
            assert toon_figure.calmed(points, joints, weights) is points, name
    # A back hollowed out by hand comes back, and nothing but what lies ahead or behind changes.
    points = made["larissa"]
    joints = toon_start.joints_of(points)
    weights = toon_start.weights_of(points, joints)
    long = joints["Neck"][1] - joints["LeftUpLeg"][1]
    level = (points[:, 1] - joints["LeftUpLeg"][1]) / long
    trunk = weights[:, [toon_start.NUMBER[bone] for bone in ("Hips", "Spine", "Spine1", "Spine2")]].sum(axis=1)
    bent = points + (0.05 * long * np.exp(-((level - 0.35) / 0.15) ** 2) * trunk)[:, None] * (0, 0, 1)
    calm = toon_figure.calmed(bent, joints, weights)
    was, now = (toon_figure.hollow_of(one, joints, weights)[1].max() for one in (bent, calm))
    assert was > 0.115 and now < 0.095, (was, now)
    assert np.array_equal(calm[:, :2], bent[:, :2])
    still = (level > 1.02) | (level < -1.2)
    assert np.abs(calm[still] - bent[still]).max() < 1e-4, "head and feet stay where they are"


def test_a_back_that_stands_is_not_tipped_over():
    """A movement lays each bone of the back as it leans on whoever it was made for: 15 degrees ahead over the hips. The joints of a woman lay on a plumb line, so it tipped her waist and chest over the seat by as much. A man's too: the stripes of his
    shirt climbed behind and the upper back was a hump."""
    lean = lambda joints, low, high: np.degrees(np.arctan2(joints[high][2] - joints[low][2], joints[high][1] - joints[low][1]))
    for name, sex in PEOPLE.items():
        if name == "gabriela":
            continue
        raw = toon_start.joints_of(made[name])
        joints = toon_start.upright(raw, sex, name)
        wanted = {("Spine", "Spine1"): 6, ("Spine1", "Spine2"): -2, ("Spine2", "Neck"): -10}
        for bones, much in wanted.items():
            assert abs(lean(joints, *bones) - much) < 0.5, (name, bones, lean(joints, *bones))
        assert all(np.allclose(joints[bone][:2], raw[bone][:2]) for bone in ("Spine", "Spine1", "Spine2")) and np.allclose(joints["Neck"], raw["Neck"]), name


def test_a_man_has_no_hump_under_the_nape():
    """The blades stood out behind the nape by a twelfth of the trunk. Only the upper back moves, forwards, by a centimetre and a half at the most, and who has less than that of a hump stays as he is."""
    at = lambda points: (lambda joints: (joints, toon_start.weights_of(points, joints)))(toon_start.joints_of(points))
    flat, names = toon_figure.flat_behind, ("tiao", "carlos", "ze", "manoel")
    try:
        toon_figure.flat_behind = lambda points, *_: points
        before = {name: toon_start.shaped.__wrapped__("male", True, name) for name in names}
    finally:
        toon_figure.flat_behind = flat
    for name in names[:3]:
        joints, weights = at(before[name])
        after = flat(before[name], "male", name)
        was, now = (toon_figure.blades_of(points, joints, weights) for points in (before[name], after))
        print(f"    {name}: {was:.3f} -> {now:.3f} of the trunk, by {1000 * (after - before[name])[:, 2].max():.0f} mm")
        assert was > 0.07 and now < 0.068, (name, was, now)
        moved, level = after - before[name], (before[name][:, 1] - joints["LeftUpLeg"][1]) / (joints["Neck"][1] - joints["LeftUpLeg"][1])
        assert np.abs(moved[:, :2]).max() == 0 and moved[:, 2].min() >= 0 and moved[:, 2].max() < 0.02, name
        assert np.abs(moved[(level < 0.40) | (level > 0.95)]).max() == 0, (name, "the root of the nape stays: a jacket's collar hangs on it, and the shirt's came out through it")
        made = toon_start.shaped("male", variant=name)
        assert abs(toon_figure.blades_of(made, *at(made)) - now) < 0.005, "and so he is made"
    assert np.abs(flat(before["manoel"], "male", "manoel") - before["manoel"]).max() == 0


def test_a_limb_tapers():
    """The girth of a leg never grows from the hip to the knee, and the ankle is its slimmest place."""
    for name, sex in PEOPLE.items():
        table = np.array(toon_figure.told(sex, name)["leg"])
        places = np.linspace(table[0, 0], 2, 60)
        girth = toon_figure.curve_through(table[:, 0], table[:, 1], places)
        assert (np.diff(girth[places < 1]) <= 1e-9).all() and girth.argmin() > 50, name


def test_the_palms_look_at_the_thighs():
    # The game takes the turn of a hand from the rest: with the thumb 20 degrees up every palm looked ahead.
    for name, points in made.items():
        joints = toon_start.joints_of(points)
        assert all(abs(np.degrees(toon_figure.roll_of(joints, side)) - 5) < 2 for side in ("Left", "Right")), name


def test_who_has_no_figure_stays_as_makehuman_has_them():
    plain = toon_start.shaped("female", False)
    assert np.array_equal(plain, toon_start.shaped("female", False, "redonda")) and toon_figure.scale_of("redonda") == 1.0


def test_a_beard_lies_where_it_should():
    at = toon_heads.marks_of(toon_start.to_blender(made["rafael"]))
    known = toon_heads.shape.known(at)
    chin, lip, brow = (np.array([[0.0, known.foot[1], known.foot[2] + 0.10]]), np.array([[0.0, -0.3, 0.6 * known.under + 0.4 * known.mouth]]), np.array([[0.2, -0.1, 0.3]]))
    for kind in ("full", "goatee"):
        beard = dict(kind=kind, strength=0.8)
        much = [toon_whiskers.share(place, known, beard)[0] for place in (chin, lip, brow)]
        assert much[0] > 0.5 and much[1] > 0.3 and much[2] == 0, (kind, much)
    assert not toon_whiskers.share(chin, known, dict(kind="none")).any()


def test_the_lids_reach_over_no_map():
    """A face of the new lids lay across the whole map and showed what is painted there."""
    skin = toon_start.made("female", "larissa").parts[0]
    assert np.ptp(skin.flat[skin.faces], axis=1).max() < 0.25


def test_skin_is_warm_at_the_knee_and_pale_in_the_palm():
    found = {name: np.array([value]) for name, value in (("warm", 1.0), ("shade", 0.0), ("pale", 0.0))}
    warm = toon_tone.factors(found)[0]
    assert warm[0] > warm[1] > warm[2] and (toon_tone.factors({**found, "warm": np.zeros(1), "pale": np.ones(1)}) > 1).all()


def test_a_bust_is_round_and_no_cone():
    """From the side it came to a tip 3 cm high, which every tee hung from (2026-12-26)."""
    def line(side):
        kept = toon_figure.FIGURES["larissa"]
        toon_figure.FIGURES["larissa"] = {**kept, "side": side}
        try:
            points = toon_start.shaped.__wrapped__("female", False, "larissa")  # (Not the one that is kept.)
        finally:
            toon_figure.FIGURES["larissa"] = kept
        joints, skin = toon_start.joints_of(points), points[:toon_start.SKIN]
        skin = skin[np.abs(skin[:, 0]) < 0.6 * joints["LeftArm"][0]]
        hip, long = joints["LeftUpLeg"][1], joints["Neck"][1] - joints["LeftUpLeg"][1]
        return np.array([skin[np.abs(skin[:, 1] - level) < 0.012, 2].max() for level in hip + long * np.arange(0.55, 0.84, 0.03)])

    side = toon_figure.FIGURES["larissa"]["side"]
    bend = lambda values: np.abs(np.diff(values, 2)).max()
    cone, round_ = line({word: told for word, told in side.items() if word != "round"}), line(side)
    assert bend(round_) < 0.75 * bend(cone), (bend(round_), bend(cone))
    # (Rounded, and not flat: something of it is left.)
    assert np.ptp(round_) > 0.5 * np.ptp(cone)


def test_the_nails_lie_on_the_ends_of_fingers_and_toes():
    import toon_skin

    person = toon_start.made("female", "larissa")
    skin, ends = person.parts[0], [place for name, place in person.joints.items() if name.endswith("4") and "Hand" in name or name.endswith("Toe_End")]
    # As the file is opened in Blender: v from below.
    middles = (skin.flat * (1, -1) + (0, 1))[skin.faces].mean(axis=1)
    some = toon_skin.nail_share(middles) > 0.5
    places = skin.points[skin.faces[some]].mean(axis=1)
    far = np.min([np.linalg.norm(places - end, axis=1) for end in ends], axis=0)
    assert some.sum() >= 20 and np.quantile(far, 0.9) < 0.055, (some.sum(), far.max())


if __name__ == "__main__":
    wanted = sys.argv[1:]
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not wanted or any(word in name for word in wanted)):
            test()
            print("ok", name)
    print("toon_figure: all passed")
