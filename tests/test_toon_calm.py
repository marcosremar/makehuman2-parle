"""
    License information: data/licenses/makehuman_license.txt

    What `tools/toon_relief.py` does to the skin at the end and by a word of the head: `calmed` lays it to rest as a sheet of spring steel (a flat sheet stays flat, a small bump goes, a large dome
    stays, what is held does not move, a finer net gives the same answer); the strokes that are counted times `low_cheeks` and `beside_nose` are nothing for who has none of either; and
    `nose_hollow` of a person moves the bridge of the nose and not its tip.   Run: python tests/test_toon_calm.py   (half a minute; numpy and scipy alone)
"""
import copy
import functools
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tools")]
import toon_heads  # noqa: E402
import toon_relief as relief  # noqa: E402
import toon_start  # noqa: E402
import toon_words  # noqa: E402

LONG = 0.04                                                        # as the forms tell it for the middle of a face


def sheet(many, form, half=1.0):
    """A net of `many` x `many` squares cut in triangles, two eye distances wide, as high as `form` (of aside, up) says; and how far each point is from its rim."""
    line = np.linspace(-half, half, many + 1)
    x, z = (one.ravel() for one in np.meshgrid(line, line))
    number = np.arange((many + 1) ** 2).reshape(many + 1, many + 1)
    a, b, c, d = (one.ravel() for one in (number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]))
    return np.column_stack([x, -form(x, z), z]), np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]), half - np.maximum(np.abs(x), np.abs(z))


def bump_of(wide, high):
    return lambda x, z: high * np.exp(-(x * x + z * z) / (2 * wide * wide))


def test_a_flat_sheet_stays_flat():
    local, faces, rim = sheet(40, lambda x, z: 0.1 * x + 0.05 * z)
    out = relief.calmed(local, faces, np.where(rim > 0.1, LONG, 0.0))
    assert np.abs(out - local).max() < 2e-4, np.abs(out - local).max()


def test_a_small_bump_goes_and_a_large_dome_stays():
    held = lambda rim: np.where(rim > 0.1, LONG, 0.0)
    local, faces, rim = sheet(80, bump_of(0.02, 0.02))
    left = -relief.calmed(local, faces, held(rim))[:, 1].min()
    assert left < 0.3 * 0.02, f"of a bump of 0.02 there is {left:.4f} left"
    local, faces, rim = sheet(40, lambda x, z: 0.30 * np.cos(np.pi * x / 2) * np.cos(np.pi * z / 2))
    out = relief.calmed(local, faces, held(rim))
    assert np.abs(out - local).max() < 0.01 * 0.30, f"the dome went {np.abs(out - local).max():.4f}"


def test_what_is_held_does_not_move():
    chance = np.random.default_rng(3)
    local, faces, rim = sheet(40, bump_of(0.05, 0.03))
    local[:, 1] += chance.normal(0, 0.004, len(local))
    held = (rim < 0.1) | (np.hypot(local[:, 0] - 0.3, local[:, 2]) < 0.15)
    out = relief.calmed(local, faces, np.where(held, 0.0, LONG))
    assert np.abs(out - local)[held].max() < 1e-6 and np.abs(out - local)[~held].max() > 0.004


def test_a_finer_net_gives_the_same():
    form, places = bump_of(0.06, 0.03), []
    for many in (40, 80):
        local, faces, rim = sheet(many, form)
        out = relief.calmed(local, faces, np.where(rim > 0.1 - 1e-9, LONG, 0.0)).reshape(many + 1, many + 1, 3)
        places.append(out[:: many // 40, :: many // 40])
    went = np.abs(places[0][..., 1] + form(places[0][..., 0], places[0][..., 2])).max()
    assert went > 0.002, "nothing was done to compare"
    assert np.abs(places[0] - places[1]).max() < 0.10 * went, f"{np.abs(places[0] - places[1]).max():.5f} apart, of {went:.5f}"


# ---- strokes and words on a head

@functools.lru_cache(maxsize=None)
def asked(sex, who):
    """What `toon_relief.shaped` is asked for a head: (the skin before it, its numbers, what is known of it, its lips)."""
    kept, before = [], relief.shaped

    def seen(*all_):
        kept.append(copy.deepcopy(all_))
        return before(*all_)

    relief.shaped = seen
    try:
        toon_start.shaped(sex, variant=who)
    finally:
        relief.shaped = before
    return kept[-1]


def skin_with(sex, who, words, relief_words=()):
    """The skin of that head with other words of its own and other numbers of its relief."""
    local, style, known, lips = asked(sex, who)
    style = {**{word: value for word, value in style.items() if word not in words or words[word] is not None}, **{word: value for word, value in words.items() if value is not None}}
    return relief.shaped(local, {**style, "relief": {**style["relief"], **dict(relief_words)}}, known, lips)[0]


def nothing_for_most(word, strokes):
    for sex, who in (("female", "larissa"), ("male", "rafael")):
        none, zero, much = skin_with(sex, who, {word: 0.0}, {strokes: ()}), skin_with(sex, who, {word: 0.0}), skin_with(sex, who, {word: 1.0})
        assert np.array_equal(none, zero), f"{who}: {strokes} do something with {word} 0"
        assert np.array_equal(zero, skin_with(sex, who, {word: None})), f"{who}: without a word of {word} it is not 0"
        assert np.abs(much - zero).max() > 0.01, f"{who}: {strokes} do nothing with {word} 1"


def test_no_low_cheeks_no_cheek_strokes():
    nothing_for_most("low_cheeks", "cheek_strokes")


def test_not_beside_the_nose_no_nose_strokes():
    nothing_for_most("beside_nose", "nose_strokes")


def test_a_hollow_nose_keeps_its_tip():
    for sex, who in (("female", "larissa"), ("male", "rafael")):
        local, style, known, lips = asked(sex, who)
        front = []
        for much in (0.0, 1.0):
            told = toon_words.nose_told(style["relief"], {"nose_hollow": much})
            style_ = {**style, "relief": told}
            style_ = {**style_, "relief": relief.numbers(style_, lips)}
            field = relief.Field(local, ~relief.inside() & (local[:, 1] < 0.4), style_)
            # The profile of the nose: from far ahead of the face back to its surface, height by height.
            high, back = np.linspace(-style["nose"] - 0.05, -0.12, 30), np.linspace(-1.2, 0.3, 1501)
            place = np.stack(np.broadcast_arrays(0.0, back[None], high[:, None]), axis=-1).reshape(-1, 3)
            off = field.nose(place).reshape(len(high), -1)
            front.append(back[(off < 0).argmax(axis=1)])
        went, over = front[1] - front[0], high + style["nose"]
        assert went.max() > 0.02 and 0.10 < over[went.argmax()], f"{who}: the bridge went {went.max():.3f}, {over[went.argmax()]:.2f} over the tip"
        assert np.abs(went[over < 0.02]).max() < 0.003, f"{who}: the tip went {np.abs(went[over < 0.02]).max():.4f}"


def test_the_lower_lip_is_red_inside_and_the_neck_is_not():
    """An open mouth shows the back of the lower lip: red as its front, and not the brown of the line. Told so by which side of the mouth a place is on, no other place of the head takes that red."""
    local, style, known, lips = asked("female", "larissa")
    field = relief.Field(local, ~relief.inside() & (local[:, 1] < 0.4), {**style, "relief": relief.numbers(style, lips)})
    plain, lip, x = np.array((200.0, 140, 115)), (240.0, 140, 126), np.array([0.0, 0.1, 0.2])
    back = field.lip(x, True)[2]
    place = lambda y, z: np.column_stack([x, back + y, field.meet(x) + z])
    red = lambda at, low: relief.lips_painted(field, at, np.tile(plain, (len(at), 1)), lip, (158, 82, 66), None, np.full(len(at), low))
    inner = red(place(0.05, 0.002), True)
    assert np.abs(inner - lip).max() < 12, inner
    assert np.allclose(red(place(2.0, -0.05), True), plain) and np.allclose(red(place(0.0, -0.40), True), plain), "the nape or the chin is red"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
