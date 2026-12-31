"""What the light of the game does not do, written into the file for the game (`tools/toon_lit.py`), on a tube with a sleeve round its middle: run with `python tests/test_toon_lit.py`
(numpy, scipy and Pillow)."""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_glb  # noqa: E402
import toon_lit  # noqa: E402
from test_toon_game import small_file  # noqa: E402
from toon_dressed import run_all  # noqa: E402

PINK = (230, 40, 120)


def dressed_file(lean=0.1, keys=1, half=0.5):
    """The body and the top of `small_file` with materials: the top lies on `half` of its map, whose normals lean by `lean` there and not at all beside it."""
    doc, binary = small_file(keys)
    doc.update(images=[], textures=[], materials=[])

    def picture(points, kind="image/png"):
        kept = io.BytesIO()
        Image.fromarray(np.asarray(points, np.uint8)).save(kept, "PNG" if kind == "image/png" else "JPEG")
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=len(kept.getvalue())))
        binary.extend(kept.getvalue())
        doc["images"].append(dict(bufferView=len(doc["bufferViews"]) - 1, mimeType=kind))
        doc["textures"].append(dict(source=len(doc["images"]) - 1))
        return dict(index=len(doc["textures"]) - 1)

    relief = np.zeros((256, 256, 3)) + (127.5, 127.5, 255)
    relief[:, :int(256 * half)] = 127.5 * (1 + np.array((lean, 0, np.sqrt(1 - lean ** 2))))
    colour = np.zeros((64, 64, 3)) + PINK
    dull = {"KHR_materials_specular": {"specularFactor": 0}}
    doc["materials"] = [dict(name="Human.body", pbrMetallicRoughness=dict(baseColorTexture=picture(colour), roughnessFactor=0.7)),
                        dict(name="Roupa_top", pbrMetallicRoughness=dict(baseColorTexture=picture(colour), roughnessFactor=0.6), normalTexture=picture(np.rint(relief)), extensions=dull)]
    for number, mesh in enumerate(doc["meshes"]):
        part = mesh["primitives"][0]
        points = toon_glb.accessor(doc, binary, part["attributes"]["POSITION"])
        turn = np.arange(len(points)) % 24 / 23
        uv = np.stack([turn * half, (points[:, 1] - points[:, 1].min()) / np.ptp(points[:, 1])], axis=1).astype(np.float32)
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=uv.nbytes))
        binary.extend(uv.tobytes())
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"]) - 1, componentType=5126, count=len(uv), type="VEC2"))
        part["attributes"]["TEXCOORD_0"], part["material"] = len(doc["accessors"]) - 1, number
    return doc, binary


def test_there_is_shade_where_the_sleeve_keeps_the_light_off():
    doc, binary = small_file(keys=0)
    binary, said = toon_lit.shaded(doc, binary)
    part = doc["meshes"][0]["primitives"][0]
    colour = toon_glb.accessor(doc, binary, part["attributes"]["COLOR_0"])
    high = toon_glb.accessor(doc, binary, part["attributes"]["POSITION"])[:, 1]
    assert colour.shape == (len(high), 4) and (colour[:, 3] == 1).all()
    under, bare = colour[(high > 0.45) & (high < 0.55), :3].mean(axis=0), colour[(high > 0.9) & (high < 0.99), :3].mean(axis=0)
    assert under.max() < 0.6 and bare.min() > 0.9, (under, bare)
    assert under[0] > under[2] + 0.1, "the shade on skin is red"
    outer = toon_glb.accessor(doc, binary, doc["meshes"][1]["primitives"][0]["attributes"]["COLOR_0"])[:, :3]
    assert outer.min() >= 1 - toon_lit.SHADE["Outfit_"][0] - 0.01, "cloth has shade in its paint already"
    assert set(said) == {"Body", "Outfit_Top"}


def test_what_an_expression_moves_has_no_shade():
    """The key moves the body by a centimetre at its top and not at all at its foot: under the sleeve that is five millimetres."""
    seen = []
    for keys in (0, 1):
        doc, binary = small_file(keys)
        binary, _ = toon_lit.shaded(doc, binary)
        attributes = doc["meshes"][0]["primitives"][0]["attributes"]
        high = toon_glb.accessor(doc, binary, attributes["POSITION"])[:, 1]
        seen.append(toon_glb.accessor(doc, binary, attributes["COLOR_0"])[(high > 0.62) & (high < 0.66), 1].mean())
    assert seen[1] > 0.95 > 0.7 > seen[0], seen


def test_the_player_keeps_a_faint_relief():
    doc, binary = dressed_file(lean=0.05)
    before = toon_lit.leaning(toon_lit.picture_of(doc, binary, 2))
    assert before < toon_lit.KEPT, "as it is painted the player leaves it out"
    said = toon_lit.relieved(doc, binary)
    relief, picture = doc["materials"][1]["normalTexture"], toon_lit.picture_of(doc, binary, 2)
    assert toon_lit.leaning(picture) * relief["scale"] >= toon_lit.KEPT, said
    points = np.asarray(picture)
    assert np.abs(points[:, :128].astype(int) - np.rint(127.5 * (1 + 0.05))[None, None])[..., 0].max() <= 1, "the cloth is as it was painted"
    assert 1 < relief["scale"] <= toon_lit.MOST


def test_trousers_that_fill_their_map_are_kept_too():
    """The legs of a suit leave an eighth of their map empty: that has to lean a lot."""
    doc, binary = dressed_file(lean=0.02, half=0.83)
    said = toon_lit.relieved(doc, binary)["Roupa_top"]
    assert "TOO FAINT" not in said, said


def test_a_strong_relief_stays_as_it_is():
    doc, binary = dressed_file(lean=0.3)
    size = len(binary)
    toon_lit.relieved(doc, binary)
    assert doc["materials"][1]["normalTexture"]["scale"] == 1 and len(binary) == size


def test_it_says_when_a_relief_is_lost():
    """A map without an empty part has nowhere to lean."""
    doc, binary = dressed_file(lean=0.02, half=1.0)
    assert "TOO FAINT" in toon_lit.relieved(doc, binary)["Roupa_top"]


def test_colours_are_weaker_and_greys_stay_grey():
    greys = np.linspace(0, 1, 9)[:, None] * np.ones(3)
    assert np.ptp(toon_lit.held(greys), axis=1).max() < 1e-6 and (np.diff(toon_lit.held(greys)[:, 0]) > 0).all()
    assert np.allclose(toon_lit.held(greys)[[0, -1]], ((0, 0, 0), (1, 1, 1)), atol=0.09)
    pink = np.array(PINK) / 255
    assert np.ptp(toon_lit.held(pink)) < np.ptp(pink) and toon_lit.held(pink)[1] > pink[1] + 0.05
    assert np.allclose(toon_lit.held(pink, 0.0), pink, atol=1e-3)


def test_what_shines_is_not_smoother_than_the_player_takes():
    """Under a half the player makes a thing wholly dull: a jacket of leather came out as suede."""
    def told(name, rough, gloss):
        doc, binary = dressed_file()
        doc["materials"][1].update(name=name, extensions={"KHR_materials_specular": {"specularFactor": gloss}})
        doc["materials"][1]["pbrMetallicRoughness"]["roughnessFactor"] = rough
        toon_lit.for_its_light(doc, binary)
        return doc["materials"][1]["pbrMetallicRoughness"]["roughnessFactor"]
    leather, shoes = told("Roupa_top", 0.36, 0.9), told("Roupa_shoes", 0.42, 0.5)
    assert 0.5 <= leather < shoes < 0.7
    assert told("Roupa_top", 0.52, 0.4) == 0.52 and told("Human.teeth_base", 0.4, 1.0) == 0.4, "nothing else is changed"


def test_the_whole_of_it():
    doc, binary = dressed_file()
    binary, said = toon_lit.for_its_light(doc, binary)
    body, top = (np.asarray(toon_lit.picture_of(doc, binary, number).convert("RGB"))[5, 5] for number in (0, 1))
    assert PINK[1] < body[1] < top[1], "skin is mended less than cloth"
    look = [material["pbrMetallicRoughness"]["roughnessFactor"] for material in doc["materials"]]
    assert look == [0.7, toon_lit.ROUGH], "what had no gloss is rough, for the player does not know the other word"
    assert "COLOR_0" in doc["meshes"][0]["primitives"][0]["attributes"] and "Roupa_top" in said


if __name__ == "__main__":
    run_all(globals(), "toon_lit")
