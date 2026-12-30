"""What the people of Rio wear as long as the real thing cannot be made (`tools/toon_stand_in.py`): run with `python tests/test_toon_stand_in.py` (numpy only, half a minute).

Whoever stands in the table of people has to come out of the chain in every look: an outfit that cannot be sewn stops the run after three minutes of work on
the body. And what a lane hands in must take over by itself, garment by garment, without a change here."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_toon_outfits as outfits  # noqa: E402
import toon_clothes  # noqa: E402
import toon_dressed as made_up  # noqa: E402
import toon_hair  # noqa: E402
import toon_people  # noqa: E402
import toon_stand_in as stand_in  # noqa: E402
from toon_tailor import open_rings  # noqa: E402

EVERYBODY = [f"{name}-{look}" for name in toon_people.PEOPLE for look in toon_people.LOOKS]
# What the table says of a garment that the modules of the cast before do not read.
LATER = {"front", "back", "pocket", "bands", "under"}


def test_everybody_can_be_dressed():
    found = []
    for name in EVERYBODY:
        who = toon_people.person(name)
        outfits.CAST[name] = who["sex"]
        told = {word: {key: value for key, value in garment.items() if key not in LATER} for word, garment in stand_in.outfit(who).items()}
        found += [line for line in outfits.wrong(name, told) if "`cut` has" not in line and "nothing asks for" not in line]
        assert set(told) == set(who["outfit"]), "a garment for each that is told, and none more"
    assert not found, "\n  " + "\n  ".join(found[:20])


def test_what_the_modules_know_goes_as_it_is_told():
    who = toon_people.person("rio-ana-casa")
    kinds = toon_clothes.GARMENTS["shoes"]
    kinds["slides"] = SimpleNamespace(how={"female": {}, "male": {}}, colours=("strap", "shoe", "insole"))
    try:
        slides = dict(kind="slides", colours=dict(strap=(1, 2, 3), shoe=(4, 5, 6), insole=(7, 8, 9)))
        who["outfit"]["shoes"] = slides
        assert stand_in.outfit(who)["shoes"] is slides and "slides" not in stand_in.missing(who)
        del kinds["slides"]
        assert stand_in.outfit(who)["shoes"]["kind"] == "sandals" and "slides" in stand_in.missing(who)
    finally:
        kinds.pop("slides", None)


def test_the_head():
    for name in EVERYBODY:
        who = toon_people.person(name)
        style, numbers = stand_in.hair(who)
        assert (style is None) == (who["hair"]["style"] == "bald")
        if style:
            palette = np.array([colour for _, colour in numbers["palette"]])
            assert palette.min() >= 0 and palette.max() <= 1 and (palette[-1] > palette[0]).all(), f"{name}: from the dark root to the tip, 0 to 1"
        on, ears = stand_in.worn(who)
        assert bool(on) == bool({"glasses", "cap", "hat"} & set(who["worn"]) or who["hair"]["style"] == "turban"), name
        assert bool(ears) == bool({"hoops", "studs"} & set(who["worn"])), name


def whole(sex):
    """The made-up person with all of their skin and nothing on, as `gathered` has them."""
    skin = made_up.worn(*made_up.surface(made_up.far, (-0.45, -0.25, -0.02), (0.45, 0.2, 1.75)), lambda p: np.ones(len(p), bool))
    turns = made_up.person(sex).turns
    shoes = made_up.person(sex).shoes
    return SimpleNamespace(sex=sex, name="lucia" if sex == "female" else "carlos", joints=made_up.JOINTS, bones=list(made_up.JOINTS), turns=turns, skin=skin, shoes=shoes, top=None, bottom=None)


def test_a_garment_out_of_the_skin():
    joints = made_up.JOINTS
    for sex, kind, lowest in (("female", "shorts", 0.86 - 0.40 * 0.40), ("male", "shorts", 0.86 - 0.72 * 0.40), ("male", "trousers", 0.11)):
        look = stand_in.measured(whole(sex), dict(top=dict(kind="tee"), bottom=dict(kind=kind)))
        # The made-up skin has a slit or two of three points, where a face without a size was left out.
        assert sum(len(ring) > 9 for ring in open_rings(look.top)) == 4, "open at the neck, below and at the end of each sleeve; closed where the sleeves are set in"
        assert abs(look.bottom.points[:, 2].min() - lowest) < 0.04 and abs(look.bottom.points[:, 2].max() - (0.86 + stand_in.RIM)) < 0.03, (sex, kind)
        off = made_up.far(look.top.points)
        assert 0.004 < np.median(off) < 0.012, f"it stands off the skin as the old ones did: {np.median(off)}"
        arm = joints["LeftForeArm"] - joints["LeftArm"]
        sleeve = look.top.points[look.top.points[:, 0] > joints["LeftArm"][0] + 0.03]
        assert 0.35 < ((sleeve - joints["LeftArm"]) @ arm / (arm @ arm)).max() < stand_in.SLEEVE + 0.12, "short sleeves"
        # And the new clothes can be cut on it.
        look = toon_clothes.prepared(look)
        assert set(np.unique(look.top.part)) == {0, 1, 2} and 1.12 < look.pit < 1.27, look.pit
        cloth, cut, _ = toon_clothes.cut_all(look)["top"]
        assert np.isfinite(cloth.at).all() and 0.78 < cut.hem < 1.02, "it ends on the hips"
    came = whole("male")
    came.top = came.bottom = SimpleNamespace(points=np.zeros((3, 3)), triangles=np.array([[0, 1, 2]]))
    look = stand_in.measured(came, dict(bottom=dict(kind="trousers")))
    assert look.top is None and len(look.bottom.points) > 100, "what the file came in is not asked, nor is a garment nobody told of"


def test_cloth_goes_straight_across_a_hollow():
    """A trunk with two hills in front and a groove behind: the cloth lies on the hills and spans what is between them."""
    turn, high = np.meshgrid(np.linspace(-np.pi, np.pi, 121)[:-1], np.linspace(0.9, 1.5, 61), indexing="ij")
    hills = 0.045 * (np.exp(-((turn - 0.45) / 0.22) ** 2) + np.exp(-((turn + 0.45) / 0.22) ** 2)) * np.exp(-((high - 1.25) / 0.05) ** 2)
    far = 0.12 + hills - 0.02 * np.exp(-((np.abs(turn) - np.pi) / 0.15) ** 2)
    points = np.stack([1.3 * far * np.sin(turn), -far * np.cos(turn), high], axis=2)
    number = np.arange(turn.size).reshape(turn.shape)
    one, two, three, four = (some.ravel() for some in (number[:, :-1], np.roll(number, -1, 0)[:, :-1], np.roll(number, -1, 0)[:, 1:], number[:, 1:]))
    trunk = SimpleNamespace(points=points.reshape(-1, 3), triangles=np.concatenate([np.stack([one, two, three], 1), np.stack([one, three, four], 1)]), weights=np.ones((turn.size, 1)))
    cloth = stand_in.spanned(trunk, dict(LeftArm=np.array([0.25, 0.0, 1.45]))).points.reshape(points.shape)
    at = lambda angle, height: (np.abs(turn[:, 0] - angle).argmin(), np.abs(high[0] - height).argmin())
    between, hill, spine = at(0.0, 1.25), at(0.45, 1.25), at(-np.pi, 1.1)
    assert points[between][1] - points[hill][1] > 0.012, "between the hills the skin lies deeper"
    assert abs(cloth[between][1] - cloth[hill][1]) < 0.003 and np.linalg.norm(cloth[hill] - points[hill]) < 0.002, "and the cloth goes from the one to the other"
    assert cloth[spine][1] - points[spine][1] > 0.012, "nor does it go into the groove of the spine"
    assert np.abs(cloth[:, high[0] > 1.435] - points[:, high[0] > 1.435]).max() < 1e-9 and np.abs(cloth[..., 2] - points[..., 2]).max() < 1e-9, "over the arms it stays"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("toon_stand_in: all passed")
