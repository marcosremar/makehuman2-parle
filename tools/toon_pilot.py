"""
    License information: data/licenses/makehuman_license.txt

    The pilot of the cartoon cast: takes a finished character of the cast, applies the steps that are asked for (body, marks, clothes, eyes,
    mouth, skin, what is worn on the head, hair, and last the shape somebody gave them with the sliders of the editor), each towards a
    cartoon drawn with care, and writes it again. The sources that
    build a body from zero (`.local`, `tmp/body-kits`) are not on every machine, so it starts from the GLB. Run inside Blender:

      blender -b --factory-startup -t 4 --python-exit-code 1 -P tools/toon_pilot.py -- <source.glb> <result.glb> [options]
        --steps eyes,skin             only these (all by default; "none" for the chain with no step); they run in the order of STEPS, for somebody of Rio of OF_RIO
        --photos FOLDER               photographs of the file it wrote, read again: what the game will show (`toon_photo`)
        --views frente,perfil         which photographs (`toon_photo.VIEWS`)
        --no-export                   no file: the photographs are of what is in Blender, for a quicker look
        --clips idle,walk             with --no-export: only these clips. The step of the body goes through all sixty, each by itself, and that is half its time;
                                      the figure and how it stands in the clips that are left are the same
        --blend FILE                  the scene as a .blend, to look into
        --exact                       the check asks for the shape and the clips to be the source's own
        --sex female|male, --old      for a character that is not in WOMEN / OLD
        --as rio-ana-casa             one of the new people of Rio in one of their looks (`toon_people`), or a person of the editor by the path of their JSON:
                                      sex, age and all that a step looks up come from their entry. The source may be left out: it is the file of the old cast
                                      they are made from. Beside <result.glb> then lies <result>.json, the person as the editor opens them, and
                                      <result>.bare.npz, their skin as it was before the clothes went over it, to cut others by (`toon_clothes.keep_bare`)

    Nothing of the file one starts from stays in silence: whoever has hair or clothes that no step can make is not made at all, and that is said before the first
    step and not after minutes of work (`settle`). Only to compare, TOON_KEEP_OLD=clothes,hair lets those steps leave what the file came with; <result>.json then
    says so ("kept_old"). A document may name the file it starts from (`start`: a path, also from where the document lies, or a name in the folder of the cast).

    `tools/toon_bench.py` runs this for the two characters of the pilot, photographs, measures and lays the sheets.

    A step is a module `tools/toon_<name>.py` with `apply(scene)`; `scene` is the `Scene` below. A step not written yet is skipped. A
    step keeps the names of the bones, every shape key and its name, every clip, one skin per mesh, metres, and the face to -y.

    Who looks something up for a person asks `scene.who` first: it is the entry of somebody of Rio, and None for the cast of before, who stand in the lists
    of the steps under `scene.name`. What is of the body and not of the clothes goes by `scene.person`, one for the three looks. Those of Rio begin with the
    step WHOLE: they are made from the file with the nearest face, and most of these have no skin under what they wore. The hair and all that the file wears
    on the head, the neck and the shoulders is taken off as it is opened, and its clothes go when the step `clothes` has measured them. That one comes after all
    the steps of the head: none of these looks at a garment, so what they leave is kept and serves the three looks, and a new shirt takes only the clothes again.

    What a step can count on: the points it reads are at rest, in metres and in the world (the skeleton of the cast carries a scale of
    its own, 0.93 on Lúcia and 0.89 on Carlos: `obj.data.vertices` are not metres). What it must not do: weld the points of the
    body. The file splits a point at each seam of the map, and the fork tells the lining of the mouth from the face by that split
    (`parle_mouth.mouth_piece`); to smooth over a seam, use `scene.smoothed`, which takes the points at one place as one.
"""
import hashlib
import importlib
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import parle_clips  # noqa: E402
import parle_close_normals  # noqa: E402
import parle_mouth  # noqa: E402
import parle_polish  # noqa: E402
import parle_rig  # noqa: E402
import parle_style  # noqa: E402
import toon_glb  # noqa: E402
import toon_run  # noqa: E402

# The last one, `toon_own`, bends the finished figure by what `shape` says in the document of a person, as the editor shows it on the screen, and leaves alone who has none.
STEPS = ("body", "marks", "clothes", "eyes", "smile", "skin", "worn", "hair", "own")
# Those of the new people of Rio: one more before all the others, and what differs from look to look last.
WHOLE = "whole"
OF_RIO = (WHOLE, "body", "marks", "eyes", "smile", "skin", "clothes", "worn", "hair", "own")
# Of who comes from `toon_start` head, lids, eyes, lips and brows are finished (`toon_heads`), and so is the figure (`toon_figure`): no step draws over them. `plain` is there for who asks
# for it: the plain clothes, to judge a body by.
FROM_START, PLAIN = ("tone", "clothes", "worn", "hair"), "plain"
# The cast by sex and age: the file does not say it.
WOMEN = {"dona-rosa", "dona-marta", "lucia", "helena", "bia", "ivone", "juliana", "claudia", "lia", "mariana", "renata", "sandra"}
MEN = {"andre", "artista", "banhista", "carlos", "fabio", "guia", "heitor", "leo", "marcelo", "paulo", "peladeiro", "roberto", "seu-jorge", "seu-manoel", "seu-nelson", "seu-ze", "surfista", "tiao", "vendedor-mate"}
OLD = {"dona-marta", "seu-jorge", "seu-manoel", "seu-nelson", "seu-ze"}
GARMENTS = ("Outfit_", "Footwear", "Acc_Apron", "Acc_Badge")
# The turn from Blender's axes (z up, the face to -y) to the file's (y up, the face to +z), for the bones that have no parent.
TO_FILE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
CHANNELS = (("location", "translation", 3), ("rotation_quaternion", "rotation", 4), ("scale", "scale", 3))
# A mesh whose points went further than this gets its normals worked out again before the export.
MOVED_M = 1e-5
JPEG_QUALITY = 92
# To be raised when `imported` changes what it leaves in Blender: the scenes kept from before are then not opened any more.
KEPT = 1
# The step LONG takes longer than all the others together, and most runs are made to look at one of those: the scene is kept as it leaves it, too
# (`Scene.keep`), for the last KEPT_EACH ways it was written. Of the people of Rio it is kept a second time after HEAD, the last step of what their three looks
# have in common, and once between the two, after FACE: who tries another skin or another hair in the editor does not wait a minute for the eyes and the mouth.
# As 43 scenes with all the clips would take a gigabyte, of each of them only the last one stays, as many as go into KEPT_RIO bytes for each of the three: eight,
# or everybody with the clips of a picture.
LONG, FACE, HEAD, KEPT_EACH, KEPT_RIO = "body", "smile", "skin", 2, 200e6
# How this file itself opens a scene, moves what is in it and lays it down: one more for every change here after which a kept scene would come out otherwise. Its text does
# not count (`written_so`): with it, every line that was added at the end of the chain, an option or a way to export, made all the bodies once more, of up to half an hour each.
LAID = 1
# Where somebody only stands (`Scene.arms_beside`): how far forearms and hands keep off the body and what is worn on it (metres), how often the arms are opened and looked at again, at which
# shares of a clip, and how squarely a point has to lie behind a face to be inside: beside the rim of a hem it is not.
ARMS_OFF_M, ARMS_ROUNDS, ARMS_AT, ARMS_SQUARE = 0.003, 5, (0.0, 0.25, 0.5, 0.75), 0.7
# On every mesh of a kept scene: whether it has the shape it came with (0), another one (1), or was made by a step (2).
MARK, CHANGED, MADE = "toon_changed", 1, 2
# What a head does not go by, though its steps reach it by an `import`: the table of all the people (what it says of this one counts by itself) and what is worn.
BESIDE = {"toon_people", "toon_worn", "toon_jewels", "toon_towel"}
# The steps that put something of ours in the place of what the file wore.
INSTEAD = ("clothes", "hair")
# What is said of somebody of Rio and a kept scene does not go by: who chooses another tone or another hair, here or in the editor, does not pay for the body once more. What comes
# after a head (`shape` and `mix`, the editor's, are put on at the very end); what only the skin goes by (the name too: the freckles are sown by it); and what the eyes go by besides.
# A word that is in none of them counts for all.
NO_HEAD = {"look", "looks", "outfit", "worn", "job", "code", "begun", "shape", "mix", "years", "form", "start"}
NO_FACE = NO_HEAD | {"name", "beard", "scalp", "hair", "wrinkles", "freckles", "blush", "makeup", "tattoos"}
UNHEARD = {LONG: NO_FACE | {"tone", "eyes", "brows"}, FACE: NO_FACE, HEAD: NO_HEAD}
IMPORTS = re.compile(rb"^[ \t]*(?:from[ \t]+(\w[\w.]*)[ \t]+import\b|import[ \t]+([^\n#;]+))", re.M)
# Lines that are nothing but a comment.
COMMENTS = re.compile(rb"^[ \t]*#[^\n]*(?:\n|\Z)", re.M)


def sex_of(name):
    """The passers-by have it in their names: carioca-m12 is a woman (mulher), carioca-h05 a man (homem)."""
    return "female" if name in WOMEN or name.startswith("carioca-m") else "male"


def somebody(name):
    """The entry of somebody of Rio in one look. The table is loaded by hand: with an `import` every word changed in it, a colour of a T-shirt, would be
    another way to write the step LONG (`written_so`), and all the bodies would be made again."""
    who = importlib.import_module("toon_people").person(name)
    if who is None:
        raise KeyError(f"{name} is nobody of Rio: those are called rio-<name>-<look>")
    return who


def ours(who):
    """Whether somebody is one of our own (`parle-...`), made from the file of `toon_start`."""
    return bool(who) and who["person"].startswith("parle-")


def start_of(who, named=""):
    """The file somebody is made from: the one their document names, else that of their base in the old cast."""
    start = who.get("start")
    if not start:
        return str(toon_run.CAST / f"cast-{who['base']}.glb")
    for path in (Path(named).parent / start, toon_run.CAST / start, toon_run.CAST / f"{start}.glb", toon_run.CAST / f"cast-{start}.glb"):
        if path.is_file():
            return str(path)
    raise SystemExit(f"there is no file {start} to start from, neither beside the document nor in {toon_run.CAST}")


def keeps_old():
    """The steps that may leave what the file came with (TOON_KEEP_OLD), to compare."""
    return set(os.environ.get("TOON_KEEP_OLD", "").replace(",", " ").split())


def settle(name, who, steps):
    """Before anything is done: the entry with all that its hair and its clothes leave open decided (`settled` of the step), since the skin already goes by it; and a stop if
    something is told that cannot be made (`missing`), all of it in one go."""
    wrong = []
    for step in INSTEAD:
        module = step_module(step) if step in steps else None
        if who and hasattr(module, "settled"):
            who, said = module.settled(who)
            if said:
                print(f"  {step}: {said}", flush=True)
        lacks = module.missing(name, who) if hasattr(module, "missing") else None
        if lacks and step not in keeps_old():
            wrong.append(f"{step}: {lacks}")
    if wrong:
        raise SystemExit(f"{name} cannot be made. {'; '.join(wrong)} (TOON_KEEP_OLD={','.join(INSTEAD)} keeps what the file came with, to compare)")
    return who


def asked_once(field):
    """A rule of space for `parle_polish.warp`, which asks it where the points of a mesh go at rest and then in each of its shape keys: nine in ten lie in a key where
    they rest, and are not asked for again. (With 73 keys on a body that was half the time of the step `body` for a face by measures.)"""
    known = []

    def asked(points):
        if not known:
            known.extend((points, field(points)))
            return known[1]
        some, placed = (points != known[0]).any(axis=1), known[1].copy()
        if some.any():
            placed[some] = field(points[some])
        return placed

    return asked


class Scene:
    """A finished character in Blender, for the steps of the pilot. Everything it gives back is in metres, in the world, at rest,
    the face to -y; right and left are the character's own (right is -x).

    Parts (objects of Blender): `rig`, `body` (all the skin and the lining of the mouth), `eyes` (both globes, one object), `brows`,
    `teeth`, `tongue`; and lists: `hair`, `garments` (clothes and shoes), `worn` (glasses and the like), `meshes` (all of them).
    About the person: `name` ("lucia", "rio-ana-casa"), `sex` ("female", "male"), `old`, `kind` (as `parle_style`: "female", "male-old"...),
    `who` (the entry of somebody of Rio, None for the cast of before) and `person` ("rio-ana"; of the others the name).

    With `begun`, the steps after which the chain it is opened for finds the scene kept (`stages`): a finished character of the cast is opened as the last of
    them left it that is kept (`self.begun` says which, "" for none), and `chain` keeps it after the others."""

    def __init__(self, source, sex=None, old=None, begun=(), who=None, clips=()):
        self.source, self.who, self.few = str(source), who, tuple(sorted(clips))
        # The steps that left what the file came with (they say so themselves; `keeps_old`).
        self.kept_old = []
        self.name = f"{who['person']}-{who['look']}" if who else Path(source).stem.removeprefix("cast-")
        self.person = who["person"] if who else self.name
        if who:
            sex, old = sex or who["sex"], who["old"] if old is None else old
        elif not sex and self.name not in WOMEN | MEN and not self.name.startswith("carioca-"):
            print(f"  NOBODY KNOWN by the name {self.name}: taken for a young man (--sex, --old)", flush=True)
        self.sex = sex or sex_of(self.name)
        self.old = self.name in OLD if old is None else old
        self.kind = self.sex + ("-old" if self.old else "")
        doc = toon_glb.read(source)[0]
        self.clip_names = [clip["name"] for clip in doc.get("animations", [])]
        self.fps = clip_rate(doc)
        self.kept = {step: kept_as(self.source, self.fps, self.kept_word(step)) for step in begun}
        self.begun = next((step for step in reversed(begun) if self.kept[step] and self.kept[step].exists()), "")
        if self.begun:
            bpy.ops.wm.open_mainfile(filepath=str(self.kept[self.begun]), load_ui=False)
        else:
            imported(self.source, self.fps)
        self.rig = next(obj for obj in bpy.data.objects if obj.type == "ARMATURE")
        if self.few:
            self.leave_clips(self.few)
        self.rest()
        order = {node["name"]: number for number, node in enumerate(doc["nodes"])}
        self.meshes = sorted((obj for obj in bpy.data.objects if obj.type == "MESH" and obj.find_armature() is self.rig), key=lambda obj: order.get(obj.name, len(order)))
        part = lambda word: next((obj for obj in self.meshes if word in obj.name.lower()), None)
        self.body, self.eyes, self.brows, self.teeth, self.tongue = (part(word) for word in ("body", "low-poly", "eyebrow", "teeth", "tongue"))
        self.hair = [obj for obj in self.meshes if toon_glb.part_of("", obj.name) == "hair"]
        self.garments = [obj for obj in self.meshes if obj.name.startswith(GARMENTS)]
        face = (self.body, self.eyes, self.brows, self.teeth, self.tongue)
        self.worn = [obj for obj in self.meshes if obj not in face and obj not in self.hair and obj not in self.garments]
        missing = [word for word, obj in zip(("body", "eyes", "brows", "teeth", "tongue"), face) if obj is None]
        if missing:
            raise ValueError(f"{self.source} has no {', '.join(missing)}: not a character of the cast")
        # The names of the fork's own steps on a body, which some of its functions read.
        self.body["parle_kind"] = self.kind
        for obj in [*self.hair, *self.worn] if who and not self.begun else ():
            self.remove(obj)
        self._was = {obj.name: None if obj.get(MARK) else self.points(obj) for obj in self.meshes if obj.get(MARK) != MADE}
        self._places, self._joined = {}, {}

    def say(self, *words):
        print("   ", *words, flush=True)

    def leave_clips(self, names):
        """Takes every clip but these off the skeleton: for pictures, never for a file."""
        stays = lambda action: parle_clips.clip_name(action).lower() in names
        for action in parle_polish.clip_actions(self.rig):
            if not stays(action):
                bpy.data.actions.remove(action)
        for track in [track for track in self.rig.animation_data.nla_tracks if not any(strip.action for strip in track.strips)]:
            self.rig.animation_data.nla_tracks.remove(track)
        left = {action.name for action in parle_polish.clip_actions(self.rig)}
        self.clip_names = [name for name in self.clip_names if name in left]

    def rest(self):
        """The skeleton in its rest pose, with no clip playing: what is evaluated is the shape the points have."""
        if self.rig.animation_data:
            self.rig.animation_data.action = None
        for bone in self.rig.pose.bones:
            bone.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()

    # ---- points and shape keys

    def points(self, obj, key=None):
        """The points of a mesh at rest (n x 3), or in one of its shape keys at full weight."""
        return parle_polish.to_world(obj, parle_polish.read(obj.data.shape_keys.key_blocks[key])) if key else parle_polish.rest_points(obj)

    def keys(self, obj):
        """The names of the shape keys of a mesh, without the rest."""
        return [block.name for block in obj.data.shape_keys.key_blocks[1:]] if obj.data.shape_keys else []

    def shape(self, obj, key):
        """How far a shape key takes each point from the rest (n x 3)."""
        return self.points(obj, key) - self.points(obj)

    def reshape(self, obj, key, step):
        """Writes a shape key anew: `step` (n x 3) is how far it takes each point from the rest. The rest and the other keys stay."""
        parle_polish.write(obj.data.shape_keys.key_blocks[key], parle_polish.to_local(obj, self.points(obj) + step))
        obj.data.update()

    def move(self, obj, step, only=None):
        """Every point goes by its `step` (n x 3), at rest and in every shape key alike, so each key keeps the move it makes: what to
        use for a change that is a list of steps. `only` accepts the names of the keys that go with the rest; the others stay where
        they are in space (a lid whose blink has to go on ending at the same place)."""
        turn = np.linalg.inv(np.array(obj.matrix_world)[:3, :3]).T
        local = np.asarray(step, float) @ turn
        for block in obj.data.shape_keys.key_blocks if obj.data.shape_keys else ():
            if block == obj.data.shape_keys.reference_key or only is None or only(block.name):
                parle_polish.write(block, parle_polish.read(block) + local)
        parle_polish.write(obj.data.vertices, parle_polish.read(obj.data.vertices) + local)
        obj.data.update()

    def warp(self, field, objs=None, kept=parle_polish.keeps_its_move):
        """`field` (points n x 3 -> points n x 3, a rule of space) applied to every mesh, or to `objs`, at rest and in every shape key
        (`parle_polish.warp`): a lid still shuts on the globe that grew. The keys `kept` accepts, by default those of the mouth,
        keep the move they had: a mouth in a face made shorter would open less."""
        for obj in self.meshes if objs is None else objs:
            if len(obj.data.vertices):
                parle_polish.warp(obj, asked_once(field), kept)

    # ---- where things are

    def balls(self):
        """The ball of each eye globe, as (middle, radius): the character's right one (-x) first. What the fork calls `balls` or `eyes`."""
        return parle_polish.eye_balls(self.eyes)

    def marks(self):
        """The landmarks now, read off the mesh at every call: `right`, `left` (the middles of the eye globes), `radius` (of a
        globe), `middle` (between them), `unit` (how far apart they are: count everything on a face in it), `nose` (the tip), `chin`,
        `crown` (the top of the skull, skin and not hair), `floor` (under the shoes), `head` (chin to crown), `stature`, `heads`."""
        lowest = min(self.points(obj)[:, 2].min() for obj in self.meshes if len(obj.data.vertices))
        found = toon_glb.marks(self.points(self.body), self.points(self.eyes), lowest)
        (found.right, first), (found.left, second) = self.balls()
        found.middle, found.unit, found.radius = (found.right + found.left) / 2, float(np.linalg.norm(found.left - found.right)), (first + second) / 2
        return found

    def face(self, local=False):
        """The tip of the nose and the balls of the eyes, as the fork's rules for a face take them: (tip, [(middle, radius), (middle,
        radius)]). In the world for the ones that are given points of the world (`parle_style`, `parle_polish`), or with `local` in the
        body's own axes, for the ones that read the points of the mesh themselves (`parle_face.paint_face`, `parle_paint`'s shares):
        given the wrong ones, those find no face and break."""
        balls = self.balls()
        tip = parle_style.nose_tip(self.points(self.body), balls)
        if not local:
            return tip, balls
        size = float(np.linalg.norm(np.array(self.body.matrix_world)[:3, 0]))
        inside = lambda point: parle_polish.to_local(self.body, np.asarray(point, float)[None])[0]
        return inside(tip), [(inside(centre), radius / size) for centre, radius in balls]

    def share(self, obj, *bones, children=True):
        """How much of each point follows those bones (0..1), from its weights; with `children`, and all that hangs from them."""
        names = set(bones)
        for bone in bones if children else ():
            names |= {child.name for child in self.rig.data.bones[bone].children_recursive}
        return parle_polish.group_share(obj, names)

    def lining(self):
        """Which points of the body are the inside of the mouth (bool, n), which no step on the skin should smooth or paint."""
        found = parle_polish.mouth_lining(self.body, self.meshes)
        return np.zeros(len(self.body.data.vertices), bool) if found is None else found

    def places(self, obj):
        """The points of a mesh that are one, split by the file at a seam of the map: the number of the place of each point."""
        kept = self._places.get(obj.name)
        if kept is None or len(kept) != len(obj.data.vertices):
            shapes = [self.points(obj)] + [self.points(obj, key) for key in self.keys(obj)]
            self._places[obj.name] = toon_glb.places(*shapes)
        return self._places[obj.name]

    def edges(self, obj):
        """The edges of a mesh between its places (m x 2 numbers of places): over a seam of the map the skin goes on."""
        pairs = np.empty(2 * len(obj.data.edges), np.int64)
        obj.data.edges.foreach_get("vertices", pairs)
        return self._once("edges", obj, pairs, toon_glb.joined_edges)

    def border(self, obj):
        """Which points lie on an open edge of the mesh (bool, n), a seam of the map not being one: the ring of the neck under a
        collar, the wrist under a sleeve. Smoothed, they come out of what covers them."""
        return self._once("border", obj, self.triangles(obj)[0], lambda triangles, place: toon_glb.open_places(triangles, place)[place])

    def _once(self, what, obj, faces, rule):
        """`rule(faces, places)` of a mesh, worked out again only when its faces or its places are others than the last time: the edges of a body were sorted
        anew for every step that evens something out."""
        place, kept = self.places(obj), self._joined.get((what, obj.name))
        if kept is None or kept[0] is not place or not np.array_equal(kept[1], faces):
            kept = self._joined[what, obj.name] = place, faces, rule(faces, place)
        return kept[2].copy()

    def smoothed(self, obj, points, weight, rounds=25, keep_volume=True, rule=None):
        """`points` (n x 3) of a mesh evened out along its edges by the `weight` of each (n, 0..1), over the seams of the map too, the
        open edges staying. With `keep_volume` small forms go and the big one stays (`parle_style.smoothed`), else folds melt
        (`parle_style.relaxed`). `rule` is another of that kind (points, edges, weight, rounds): `parle_style.hollows_filled`."""
        place, edges = self.places(obj), self.edges(obj)
        rule = rule or (parle_style.smoothed if keep_volume else parle_style.relaxed)
        weight = np.where(self.border(obj), 0.0, weight)
        return rule(toon_glb.by_place(points, place), edges, toon_glb.by_place(weight, place), rounds)[place]

    def normals(self, obj):
        """The normal of each point (n x 3), one for all the points of a place."""
        count = len(obj.data.loops)
        found, point = np.empty(3 * count), np.empty(count, np.int64)
        obj.data.corner_normals.foreach_get("vector", found)
        obj.data.loops.foreach_get("vertex_index", point)
        place = self.places(obj)
        total = np.zeros((place.max() + 1, 3))
        np.add.at(total, place[point], found.reshape(-1, 3) @ np.array(obj.matrix_world)[:3, :3].T)
        return (total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12))[place]

    def triangles(self, obj):
        """The triangles of a mesh as points (t x 3) and as corners (t x 3, for what lives on the corners, like the map)."""
        obj.data.calc_loop_triangles()
        points, loops = (np.empty(3 * len(obj.data.loop_triangles), np.int64) for _ in range(2))
        obj.data.loop_triangles.foreach_get("vertices", points)
        obj.data.loop_triangles.foreach_get("loops", loops)
        return points.reshape(-1, 3), loops.reshape(-1, 3)

    def tree(self, *objs):
        """A tree of the surface of those meshes at rest (`mathutils.bvhtree`), for rays and nearest places."""
        points, faces, start = [], [], 0
        for obj in objs:
            points.append(self.points(obj))
            faces.append(self.triangles(obj)[0] + start)
            start += len(points[-1])
        return BVHTree.FromPolygons(np.concatenate(points).tolist(), np.concatenate(faces).tolist())

    # ---- the skeleton and its clips

    def joints(self):
        """Where the joint of each bone rests, by the name of the bone."""
        world = np.array(self.rig.matrix_world)
        return {bone.name: world[:3, :3] @ np.array(bone.head_local) + world[:3, 3] for bone in self.rig.data.bones}

    def move_joints(self, places):
        """Sets joints down at new places ({bone: point}). Each bone goes whole, so it keeps the heading it rests with and every clip
        turns it as before; a bone that is not named goes with its parent. The skin does not follow: move it with the same rule.
        Each clip slides a bone about its joint: `scale_slide` where the size of what slides changed (the hips over shorter legs)."""
        world, back = np.array(self.rig.matrix_world), np.array(self.rig.matrix_world.inverted())
        bpy.context.view_layer.objects.active = self.rig
        bpy.ops.object.mode_set(mode="EDIT")
        bones, steps = self.rig.data.edit_bones, {}
        for bone in bones:
            # Blender lists a parent before its children.
            at = world[:3, :3] @ np.array(bone.head) + world[:3, 3]
            steps[bone.name] = np.asarray(places[bone.name], float) - at if bone.name in places else steps[bone.parent.name] if bone.parent else np.zeros(3)
        ends = [(bone, np.array(bone.head) + back[:3, :3] @ steps[bone.name], np.array(bone.tail) + back[:3, :3] @ steps[bone.name]) for bone in bones]
        for bone in bones:
            bone.use_connect = False
        for bone, head, tail in ends:
            bone.head, bone.tail = head, tail
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()

    def actions(self):
        """The clips (actions of Blender), in the order of the file."""
        found = {action.name: action for action in parle_polish.clip_actions(self.rig)}
        return [found[name] for name in self.clip_names if name in found] + [action for name, action in sorted(found.items()) if name not in self.clip_names]

    def curves(self, action):
        """The curves of a clip: {(bone, "location" | "rotation_quaternion" | "scale"): {axis: curve}}."""
        table = {}
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        if curve.data_path.startswith('pose.bones["'):
                            table.setdefault((curve.data_path.split('"')[1], curve.data_path.rsplit(".", 1)[-1]), {})[curve.array_index] = curve
        return table

    def scale_slide(self, bone, times):
        """How far every clip slides a bone about its joint, times `times`."""
        for action in self.actions():
            for curve in self.curves(action).get((bone, "location"), {}).values():
                keys = np.empty(2 * len(curve.keyframe_points))
                curve.keyframe_points.foreach_get("co", keys)
                keys[1::2] *= times
                curve.keyframe_points.foreach_set("co", keys)
                curve.update()

    # ---- materials and maps

    def shader(self, obj, slot=0):
        """The Principled node of a material of a mesh."""
        return next(node for node in obj.material_slots[slot].material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")

    def image(self, obj, socket="Base Color", slot=0):
        """The image that feeds a socket of the shader ("Base Color", "Normal", "Roughness"), or None."""
        todo, seen = [link.from_node for link in self.shader(obj, slot).inputs[socket].links], set()
        while todo:
            node = todo.pop()
            if node.type == "TEX_IMAGE":
                return node.image
            if node not in seen:
                seen.add(node)
                todo += [link.from_node for item in node.inputs for link in item.links]
        return None

    def read_map(self, obj, socket="Base Color", slot=0):
        """The pixels of that image (rows from the bottom x columns x 4, 0..1, in the file's own values: sRGB for a colour)."""
        return np.array(parle_polish.image_pixels(self.image(obj, socket, slot)), np.float32)

    def write_map(self, obj, pixels, socket="Base Color", slot=0, name=None, seen_through="MASK"):
        """Puts new pixels (rows x columns x 3 or 4) where an image fed that socket, as an image of its own: other materials that
        show the old one keep it. With no image there yet, one is made and linked. A colour with see-through parts (a fourth number
        under 1) has them cut out at half ("MASK": cards of hair, which a phone then draws in the right order) or blended ("BLEND":
        lashes), unless the material already says how; the file holds it as PNG, and every other map as JPEG."""
        pixels = np.asarray(pixels, np.float32)
        old = self.image(obj, socket, slot)
        seethrough = pixels.shape[2] == 4 and bool((pixels[:, :, 3] < 0.999).any())
        if pixels.shape[2] == 3:
            pixels = np.concatenate([pixels, np.ones(pixels.shape[:2] + (1,), np.float32)], axis=2)
        new = bpy.data.images.new(name or f"{old.name if old else obj.name}-toon", pixels.shape[1], pixels.shape[0], alpha=seethrough)
        new.colorspace_settings.name = "sRGB" if socket == "Base Color" else "Non-Color"
        new.pixels.foreach_set(np.clip(pixels, 0, 1).ravel())
        new.pack()
        tree, shader = obj.material_slots[slot].material.node_tree, self.shader(obj, slot)
        fed = [node for node in tree.nodes if old and node.type == "TEX_IMAGE" and node.image == old and socket in self._feeds(shader, node)]
        if not fed:
            fed, out = [tree.nodes.new("ShaderNodeTexImage")], None
            if socket == "Normal":
                bump = tree.nodes.new("ShaderNodeNormalMap")
                tree.links.new(fed[0].outputs["Color"], bump.inputs["Color"])
                out = bump.outputs["Normal"]
            tree.links.new(out or fed[0].outputs["Color"], shader.inputs[socket])
        for node in fed:
            node.image = new
        if seethrough and socket == "Base Color" and not shader.inputs["Alpha"].links:
            # Without this link the export takes the colour alone, as a JPEG, and what was cut out comes back as solid squares.
            out = fed[0].outputs["Alpha"]
            if seen_through == "MASK":
                cut = tree.nodes.new("ShaderNodeMath")
                cut.operation = "GREATER_THAN"
                cut.inputs[1].default_value = 0.5
                tree.links.new(out, cut.inputs[0])
                out = cut.outputs[0]
            tree.links.new(out, shader.inputs["Alpha"])
        return new

    def _feeds(self, shader, node):
        """The names of the sockets of the shader an image node reaches."""
        found, todo = set(), [node]
        while todo:
            for item in todo.pop().outputs:
                for link in item.links:
                    if link.to_node == shader:
                        found.add(link.to_socket.name)
                    else:
                        todo.append(link.to_node)
        return found

    def canvas(self, obj, values, size=1024):
        """A value of each point (n) spread over the map of the mesh: size x size, rows from the bottom, NaN where no face lies."""
        points, loops = self.triangles(obj)
        uv = np.empty(2 * len(obj.data.loops))
        obj.data.uv_layers.active.data.foreach_get("uv", uv)
        return parle_mouth.shade_map(size, size, uv.reshape(-1, 2)[loops], np.asarray(values, float)[points])

    def material(self, name, colour=(0.8, 0.8, 0.8), roughness=0.7, two_sided=True, shine=0.0):
        """A new plain material (linear colour) that the export understands; give it to `add_mesh` and paint it with `write_map`. `shine` is how much light it throws
        back white whatever its colour; one that says nothing has 0.5, and no `roughness` takes that away: a grey veil, 3 % of white, over all that is dark or strong.
        Rafael's hair came out (72, 61, 61) for (56, 40, 34), and the owner's people have no such veil. Leather may ask for 0.2, plastic and glass for more."""
        made = bpy.data.materials.new(name)
        made.use_nodes = True
        made.use_backface_culling = not two_sided
        shader = next(node for node in made.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        shader.inputs["Base Color"].default_value = (*colour, 1)
        shader.inputs["Roughness"].default_value = roughness
        shader.inputs["Specular IOR Level"].default_value = shine
        shader.inputs["Metallic"].default_value = 0
        return made

    # ---- meshes that come and go

    def add_mesh(self, name, points, faces, uv=None, material=None, weights=None, bone="Head"):
        """A new mesh on the character (points n x 3 in the world, faces as lists of points, `uv` n x 2 per point or one row per corner of
        the faces in their order): it hangs whole from `bone`, or by `weights` ({bone: n shares}). A hair has to be named "Acc_Hair_..."
        for the bench and the game to know it as hair."""
        mesh = bpy.data.meshes.new(name)
        local = parle_polish.to_local(self.rig, np.asarray(points, float))
        mesh.from_pydata(local.tolist(), [], [list(map(int, face)) for face in faces])
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.parent = self.rig
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
        if uv is not None:
            uv = np.asarray(uv, float)
            if len(uv) == len(mesh.vertices) and len(uv) != len(mesh.loops):
                point = np.empty(len(mesh.loops), np.int64)
                mesh.loops.foreach_get("vertex_index", point)
                uv = uv[point]
            mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.ravel())
        if material is not None:
            mesh.materials.append(material)
        for name_of, share in (weights or {bone: np.ones(len(mesh.vertices))}).items():
            group = obj.vertex_groups.new(name=name_of)
            share = np.asarray(share, float)
            values, rounded = np.unique(np.round(share[share > 1e-4], 4)), np.round(share, 4)
            # The points of each weight, from one sorting: looked for value by value, a jacket took seven seconds.
            order = np.argsort(rounded, kind="stable")
            for value, first, last in zip(values.tolist(), *(np.searchsorted(rounded[order], values, side) for side in ("left", "right"))):
                group.add(order[first:last].tolist(), value, "REPLACE")
        obj.modifiers.new("Armature", "ARMATURE").object = self.rig
        mesh.validate()
        mesh.update()
        # Blender works out where a new object stands only when it is told to: before that its points read as the skeleton's own.
        bpy.context.view_layer.update()
        self.meshes.append(obj)
        (self.hair if toon_glb.part_of("", name) == "hair" else self.garments if name.startswith(GARMENTS) else self.worn).append(obj)
        return obj

    def remove(self, obj):
        """Takes a mesh off the character. Never one that carries shape keys the rest does not have."""
        for part in (self.meshes, self.hair, self.garments, self.worn):
            if obj in part:
                part.remove(obj)
        bpy.data.objects.remove(obj, do_unlink=True)

    # ---- the end

    def kept_word(self, step=LONG):
        """What tells the scene that step leaves from any other of this file: how it and those before it are written, for whom and with which clips; and of somebody
        of Rio all that is said of them but what they wear, which their three looks have in common, and what no `import` leads to: their own measures, the body that
        lends its skin, and the colours their words mean. Colours and hair are none of the body's affair; the skin has the scalp in the colour of the hair."""
        kind = self.kind + ",".join(self.few)
        if not self.who:
            return f"-{step}-{written_so(step, kind)}"
        said = {word: value for word, value in self.who.items() if word not in UNHEARD[step]}
        measures, lent = getattr(step_module("face"), "table_of", None), getattr(step_module(WHOLE), "WHOLE", None)
        said["measures"] = [measures(which, self.person) for which in ("BODIES", "FACES")] if measures else None
        said["lent"] = hashlib.md5(lent.read_bytes()).hexdigest() if lent else None
        if step != LONG:
            table = importlib.import_module("toon_people")
            said["colours"] = table.TONES.get(self.who["tone"]), table.EYES.get(self.who["eyes"])
        return f"-{self.person}-{step}-{written_so(','.join(OF_RIO[:OF_RIO.index(step) + 1]), kind + json.dumps(said, sort_keys=True))}"

    def lay_down(self, path):
        """Writes the scene to be opened again in the middle of a chain: a mark on every mesh, and in it the maps that were painted here, which are only in memory."""
        for obj in self.meshes:
            obj[MARK] = MADE if obj.name not in self._was else CHANGED if self.changed(obj) else 0
        for image in bpy.data.images:
            if image.has_data and (image.is_dirty or image.source == "GENERATED"):
                image.pack()
        keep_scene(path, compress=True)

    def keep(self, step):
        """Keeps the scene as that step left it, for the next chain that begins like this one. Only what the last ways of writing it left stays."""
        path = self.kept.get(step)
        if path is None:
            return
        self.lay_down(path)
        of = lambda path: path.stem.rpartition("-")[0]
        others = sorted(path.parent.glob(f"cast-*-rio-*-{step}-*.blend" if self.who else f"{of(path)}-*.blend"), key=lambda path: path.stat().st_mtime, reverse=True)
        stay = others[:KEPT_EACH]
        if self.who:
            stay = [path for number, path in enumerate(others) if of(path) not in map(of, others[:number])]
            stay = stay[:max(1, int((np.cumsum([path.stat().st_size for path in stay]) <= KEPT_RIO).sum()))]
        for path in set(others) - set(stay):
            try:
                path.unlink()
            except OSError:
                pass  # somebody has it open: it goes the next time

    def changed(self, obj):
        """Whether the shape of a mesh is no longer the one of the source."""
        was = self._was.get(obj.name)
        return was is None or len(was) != len(obj.data.vertices) or bool(np.abs(self.points(obj) - was).max() > MOVED_M)

    def finish(self):
        """The normals of what moved, worked out again on the shape the game will play, as the fork does last on a body it builds: the
        skin one at each place (`parle_polish.seamless_normals`), the clothes from their faces, each garment one object again
        (`parle_polish.garment_normals`), the rest one at each place for each side of it (`sided_normals`). What did not move keeps its
        own. (The fork turns the skin under the chin forward as well, `parle_face.soften_under_chin`: here that made the lower edge of
        every jaw 10 to 15 % lighter than its shape is, so faces had no clear end below, 2026-12-25.)"""
        self.rest()
        moved = [obj.name for obj in self.meshes if obj.name in self._was and self.changed(obj)]
        if self.body.name in moved:
            parle_polish.drop_custom_normals(self.body)
            parle_polish.seamless_normals(self.body)
        if any(obj.name in moved for obj in self.garments):
            parle_polish.garment_normals(self.garments)
            self.meshes, self.garments = list(self.alive(self.meshes)), list(self.alive(self.garments))
        for obj in self.garments:
            if obj.name.startswith("Footwear") and obj.name not in self._was:
                # (New shoes are cut into pieces for their map alone, and leather and rubber shine: with a normal for each side of a cut a heel was light on one side of a line and dark on the other.)
                self.sided_normals(obj)
        for obj in self.meshes:
            if obj.name in moved and obj is not self.body and obj not in self.garments:
                parle_polish.drop_custom_normals(obj)
                self.sided_normals(obj)
        self.say("normals worked out again on", ", ".join(moved) or "nothing")

    def sided_normals(self, obj):
        """One normal at each place of what is worn, for each side of it (`toon_glb.sided_normals`)."""
        mesh = obj.data
        point, corners = np.empty(len(mesh.loops), np.int64), np.empty(3 * len(mesh.loops))
        many, faces = np.empty(len(mesh.polygons), np.int64), np.empty(3 * len(mesh.polygons))
        mesh.loops.foreach_get("vertex_index", point)
        mesh.corner_normals.foreach_get("vector", corners)
        mesh.polygons.foreach_get("loop_total", many)
        mesh.polygons.foreach_get("normal", faces)
        corners, own = corners.reshape(-1, 3), np.repeat(faces.reshape(-1, 3), many, axis=0)
        # On the rim of a sheet one point serves both sides, and its normal is that of one of them: the other was lit from behind there.
        lost = (corners * own).sum(axis=1) < 0.3
        corners[lost] = own[lost]
        _, place = np.unique(np.round(self.points(obj), 5), axis=0, return_inverse=True)
        mesh.normals_split_custom_set(toon_glb.sided_normals(corners, place.ravel()[point]).tolist())
        mesh.update()

    def arms_beside(self):
        """Where somebody only stands the arms hang beside what is worn: a clip has them at one angle for everybody, and a broad person in a wide tee had the forearms in it, 34 mm
        deep. All of these clips open by the same, or an arm would swing when the game goes from one to the other, and by no more than the fork opens those of its cast; whose arms
        are free keeps them as they are. Movements are led out one by one, by `toon_clear`."""
        standing, wide = [action for action in self.actions() if parle_clips.clip_name(action) in parle_rig.STANDING], 0.0
        body, arm = parle_clips.arm_parts(self.rig, False)
        for _ in range(ARMS_ROUNDS if standing and body and arm else 0):
            more = min(self.arms_in(standing, body), parle_rig.ARM_OPENING_MOST - wide)
            if more < 0.002:
                break
            parle_clips.open_arms(self.rig, standing, more)
            wide += more
        self.rest()
        if wide:
            self.say(f"arms: {np.degrees(wide):.1f} degrees farther out where they only hang")
        return wide

    def arms_in(self, clips, body):
        """How much farther out the arms would have to hang (radians) for the skin of forearms and hands to be beside everything of `body` (`parle_clips.arm_parts`) in these clips."""
        joints, need = self.joints(), 0.0
        low = min(joints[side + "Leg"][2] for side in ("Left", "Right"))
        heights = {obj.name: self.points(obj)[:, 2] for obj, _ in body}
        body = [(obj, {face for face in faces if (heights[obj.name][list(obj.data.polygons[face].vertices)] > low).all()}) for obj, faces in body]
        body = [(obj, faces) for obj, faces in body if faces]
        names, follows = [group.name for group in self.body.vertex_groups], {"Left": [], "Right": []}
        for vertex in self.body.data.vertices:
            share = {side: sum(entry.weight for entry in vertex.groups if names[entry.group].startswith((side + "ForeArm", side + "Hand", side + "ElbowHelper", side + "WristHelper"))) for side in follows}
            for side in follows:
                if share[side] > 0.5:
                    follows[side].append(vertex.index)
        for _ in parle_clips.clip_poses(self.rig, clips, ARMS_AT):
            trees, graph = parle_clips.posed_trees(body), bpy.context.evaluated_depsgraph_get()
            shown = self.body.evaluated_get(graph)
            mesh = shown.to_mesh()
            for side, points in follows.items():
                shoulder = (self.rig.matrix_world @ self.rig.pose.bones[side + "Arm"].head).z
                for point in (shown.matrix_world @ mesh.vertices[index].co for index in points):
                    for tree in trees:
                        where, normal, _, far = tree.find_nearest(point)
                        out = (point - where).dot(normal)
                        if far < parle_rig.INSIDE_MOST_M and out < -ARMS_SQUARE * far and shoulder - point.z > 0.05:
                            need = max(need, (ARMS_OFF_M - out) / (shoulder - point.z))
            shown.to_mesh_clear()
        return need

    def alive(self, objs):
        """Those of the objects Blender still has: a join takes the others away, and to touch one of them is an error."""
        there = set(bpy.data.objects)
        for obj in objs:
            try:
                if obj in there:
                    yield obj
            except ReferenceError:
                continue

    def clips(self):
        """The clips as the file wants them (`toon_glb.add_clips`): each bone's place, turn and size against its parent, from the
        curves Blender holds and the bones as they rest now. A curve that is neither straight nor stepped is read at every frame."""
        rests = {}
        for bone in self.rig.data.bones:
            at = np.array(bone.matrix_local, float)
            at = np.linalg.inv(np.array(bone.parent.matrix_local, float)) @ at if bone.parent else np.vstack([TO_FILE @ at[:3], at[3]])
            rests[bone.name] = at[:3, :3], at[:3, 3], np.array(Matrix(at[:3, :3].tolist()).to_quaternion(), float)
        out = {}
        for action in self.actions():
            table, channels = self.curves(action), []
            for bone in self.rig.data.bones:
                turn, place, quaternion = rests[bone.name]
                for path, target, width in CHANNELS:
                    curves = table.get((bone.name, path))
                    if not curves:
                        continue
                    frames, values, way = curve_values(curves, width, {"location": 0.0, "scale": 1.0}.get(path))
                    if path == "location":
                        values = place + values @ turn.T
                    elif path == "rotation_quaternion":
                        values = toon_glb.quaternion_times(quaternion, values)
                        values = (values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12))[:, [1, 2, 3, 0]]
                    channels.append((bone.name, target, frames / self.fps, values, way))
            out[action.name] = channels
        return out

    def save(self, path):
        """Writes the character: Blender's own exporter for the shape and the materials, `toon_glb.add_clips` for the clips; and beside it the skin without the clothes, where
        the step that put them on has said how far they took it (`tucked`)."""
        self.rest()
        names = {obj.name for obj in self.meshes} | {self.rig.name}
        bpy.ops.object.select_all(action="DESELECT")
        for obj in bpy.data.objects:
            obj.select_set(obj.name in names)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True, export_skins=True, export_morph=True, export_animations=False,
                                  export_image_format="JPEG", export_image_quality=JPEG_QUALITY)
        doc, binary = toon_glb.read(path)
        toon_glb.add_clips(doc, binary, self.clips())
        # Blender takes the normals of `mouthClose` from that key alone, a crumpled chin; the player shows it under `jawOpen` only.
        parle_close_normals.patch(doc, binary)
        toon_glb.write(path, doc, toon_glb.for_the_player(doc, binary))
        if getattr(self, "tucked", None) is not None:
            step_module("clothes").keep_bare(self, path)


def imported(source, fps):
    """The file in a Blender with nothing else in it. Every run of the chain begins here, and to import a character of the cast takes six
    to ten seconds: the scene is kept as a .blend in TOON_OUT/cache, under the size and the date of the file, and opened from there
    the next time. Only for the finished cast, which nobody writes; any other file is imported each time."""
    kept = kept_as(source, fps)
    if kept and kept.exists():
        bpy.ops.wm.open_mainfile(filepath=str(kept), load_ui=False)
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # The importer lays the keys on frames by the rate of the scene: at the rate the clips were written they fall on whole frames.
    bpy.context.scene.render.fps = fps
    # "BLENDER" keeps the frame of each bone as the file has it, so a bone goes back out as it came in.
    bpy.ops.import_scene.gltf(filepath=str(source), bone_heuristic="BLENDER", disable_bone_shape=True)
    if kept:
        keep_scene(kept)


def kept_as(source, fps, word=""):
    """Where the scene of a character of the finished cast is kept, or None for any other file."""
    if Path(source).resolve().parent != toon_run.CAST.resolve():
        return None
    about = Path(source).stat()
    return toon_run.OUT / "cache" / f"{Path(source).stem}-{about.st_size}-{about.st_mtime_ns}-{fps}-{bpy.app.version_string.split()[0]}-{KEPT}{word}.blend"


def keep_scene(path, compress=False):
    """Writes what is in Blender under a name of its own until it is whole: two runs may be keeping the same character at the same time."""
    half = path.with_name(f"{path.stem}-{os.getpid()}.part.blend")
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(half), copy=True, compress=compress)
    try:
        os.replace(half, path)
    except OSError:
        # Windows keeps a file somebody has open: the other run has kept it already.
        half.unlink(missing_ok=True)


def named(text):
    """The modules a file of Python imports, by the lines that begin with the word. To take the forty files of the chain apart (`ast`) costs a run ten seconds before it has
    begun, and twice that with two scenes kept; a line of a docstring that begins the same way names a module that is not there, or one too many."""
    return {part.split()[0].split(b".")[0].decode() for one, some in IMPORTS.findall(text) for part in (one or some).split(b",") if part.split()}


def written_so(step, kind, folder=TOOLS):
    """A word for how a step (or some, "whole,body") is written now, and for whom: it changes with any module of the fork that the step or this file reaches by an
    import (but for those BESIDE), but not with its comments; of this file only what LAID says counts. Who tries a step out puts a module of their own in the place of one of
    these, so the file of the one that is loaded counts."""
    left, found = [*(f"toon_{name}" for name in step.split(",")), Path(__file__).stem], {}
    while left:
        name = left.pop()
        path = Path(folder) / f"{name}.py"
        if name in found or name in BESIDE or not path.exists():
            continue
        path = Path(getattr(sys.modules.get(name), "__file__", None) or path)
        found[name] = COMMENTS.sub(b"", path.read_bytes().replace(b"\r\n", b"\n"))
        left += named(found[name])
        if name == Path(__file__).stem:
            found[name] = str(LAID).encode()
    return hashlib.md5(kind.encode() + b"".join(name.encode() + found[name] for name in sorted(found))).hexdigest()[:12]


def clip_rate(doc):
    """The frames a second the clips of a file were written at, from the longest list of times of its first clip; 24 with no clip."""
    for clip in doc.get("animations", []):
        entry = max((doc["accessors"][sampler["input"]] for sampler in clip["samplers"]), key=lambda found: found["count"])
        if entry["count"] > 2 and entry["max"][0] > entry["min"][0]:
            return int(round((entry["count"] - 1) / (entry["max"][0] - entry["min"][0])))
    return 24


def curve_values(curves, width, missing):
    """The frames, the values (n x width) and the way between them ("LINEAR", "STEP") of the curves of one channel ({axis: curve}). An
    axis with no curve holds `missing`, or, for a turn (None), the turn that turns nothing."""
    found, ways = {}, set()
    for axis, curve in curves.items():
        count = len(curve.keyframe_points)
        keys, way = np.empty(2 * count), np.empty(count, np.int32)
        curve.keyframe_points.foreach_get("co", keys)
        curve.keyframe_points.foreach_get("interpolation", way)
        found[axis] = keys.reshape(-1, 2)
        ways |= set(way[:-1].tolist() if count > 1 else [0])
    frames = np.unique(np.concatenate([keys[:, 0] for keys in found.values()]))
    empty = lambda axis: missing if missing is not None else (1.0, 0.0, 0.0, 0.0)[axis]
    if ways - {0, 1}:
        frames = np.arange(np.floor(frames[0]), np.ceil(frames[-1]) + 1)
        values = np.stack([[curves[axis].evaluate(frame) for frame in frames] if axis in curves else np.full(len(frames), empty(axis)) for axis in range(width)], axis=1)
        return frames, values, "LINEAR"
    if ways == {0}:
        pick = lambda keys: keys[np.clip(np.searchsorted(keys[:, 0], frames, side="right") - 1, 0, None), 1]
        return frames, np.stack([pick(found[axis]) if axis in found else np.full(len(frames), empty(axis)) for axis in range(width)], axis=1), "STEP"
    return frames, np.stack([np.interp(frames, found[axis][:, 0], found[axis][:, 1]) if axis in found else np.full(len(frames), empty(axis)) for axis in range(width)], axis=1), "LINEAR"


def step_module(name, folder=TOOLS):
    """The module of a step, or None when it is not written yet."""
    return importlib.import_module(f"toon_{name}") if (Path(folder) / f"toon_{name}.py").exists() else None


def options(words):
    """The words after `--` as (source, result, options)."""
    asked = SimpleNamespace(steps=None, photos=None, views=None, export=True, blend=None, exact=False, sex=None, old=None, who=None, named="", clips=())
    plain, left = [], list(words)
    while left:
        word = left.pop(0)
        if word == "--steps":
            asked.steps = [name for name in left.pop(0).split(",") if name not in ("", "none")]
        elif word in ("--photos", "--blend", "--sex"):
            setattr(asked, word[2:], left.pop(0))
        elif word == "--as":
            asked.named = left.pop(0)
            try:
                asked.who = somebody(asked.named)
            except KeyError as wrong:
                raise SystemExit(wrong.args[0]) from None
        elif word in ("--views", "--clips"):
            setattr(asked, word[2:], left.pop(0).split(","))
        elif word == "--no-export":
            asked.export = False
        elif word in ("--exact", "--old"):
            setattr(asked, word[2:], True)
        elif word.startswith("--"):
            raise SystemExit(f"no option {word}")
        else:
            plain.append(word)
    known = FROM_START if ours(asked.who) else OF_RIO if asked.who else STEPS
    asked.steps = list(known) if asked.steps is None else asked.steps
    known = ("tone", PLAIN, "worn", "hair") if ours(asked.who) and PLAIN in asked.steps else known
    unknown = [name for name in asked.steps if name not in known]
    if asked.who and len(plain) == 1:
        plain.insert(0, start_of(asked.who, asked.named))
    if unknown or len(plain) != 2:
        raise SystemExit(f"steps are {', '.join(known)}, not {unknown}" if unknown else "wanted: <source.glb> <result.glb>")
    if asked.clips and asked.export:
        raise SystemExit("--clips is for pictures (--no-export): a file has all the clips of its source")
    asked.steps = [name for name in known if name in asked.steps]
    return plain[0], plain[1], asked


def stages(steps, who=None):
    """The steps of a chain after which its scene is kept: LONG, and of somebody of Rio FACE and HEAD, if the chain has all that goes before them."""
    if ours(who):
        return []
    order, some = (OF_RIO, (LONG, FACE, HEAD)) if who else (STEPS, (LONG,))
    return [name for name in some if tuple(steps[:order.index(name) + 1]) == order[:order.index(name) + 1]]


def chain(scene, steps):
    """Runs the steps that are written, one after the other; gives back the names of those that ran, and of those the scene was opened with (`begun`)."""
    ran, opened, kept = [], getattr(scene, "begun", ""), getattr(scene, "kept", {})
    for name in steps:
        module = step_module(name)
        if module is None:
            print("STEP", name, "is not written yet: skipped", flush=True)
            continue
        start = time.time()
        print("STEP", name, flush=True)
        if opened:
            print("    opened as it was kept", flush=True)
            opened = opened if name != opened else ""
        else:
            module.apply(scene)
            if name in kept:
                scene.keep(name)
        print("STEP", name, "done in", round(time.time() - start, 1), "s", flush=True)
        ran.append(name)
    return ran


def main(words):
    source, result, asked = options(words)
    start = time.time()
    who = asked.who
    asked.who = settle(f"{who['person']}-{who['look']}" if who else Path(source).stem.removeprefix("cast-"), who, asked.steps)
    scene = Scene(source, asked.sex, asked.old, stages(asked.steps, asked.who), asked.who, asked.clips)
    at = scene.marks()
    print("OPEN", scene.name, scene.kind, f"in {time.time() - start:.1f} s: {at.stature:.3f} m, {at.heads:.2f} heads, eyes {1000 * at.unit:.1f} mm apart, globes of {1000 * at.radius:.1f} mm", flush=True)
    # What no step can make yet for somebody of Rio: the nearest things there are.
    helper = step_module("stand_in") if scene.who else None
    if helper:
        helper.prepare(scene)
    ran = chain(scene, asked.steps)
    if ran:
        scene.finish()
        scene.arms_beside()
    if asked.blend:
        bpy.ops.wm.save_as_mainfile(filepath=asked.blend)
    good = True
    if asked.export:
        start = time.time()
        scene.save(result)
        print("SAVED", result, f"in {time.time() - start:.1f} s", flush=True)
        good = toon_glb.report(source, result, asked.exact)
        beside, left = Path(result).with_suffix(".json"), {"kept_old": sorted(set(scene.kept_old))} if scene.kept_old else {}
        if not scene.who:
            beside.write_text(json.dumps({"source": source, "steps": ran, "ok": good, **left}), encoding="utf-8")
        elif beside.resolve() != Path(asked.named).resolve():
            # Never over the document they were made from: that one is somebody's own.
            person = importlib.import_module("toon_people").document(scene.who)
            beside.write_text(json.dumps({**person, **left}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    name = scene.name
    if asked.photos:
        # By its name, as the table: how a character is photographed says nothing of a body that was kept (`written_so` goes by the imports).
        toon_photo = importlib.import_module("toon_photo")

        if asked.export:
            toon_photo.shoot_file(result, asked.photos, name, asked.views)
        else:
            toon_photo.shoot(asked.photos, name, asked.views)
    print("PILOT", "ok" if good else "WRONG", name, "steps", ",".join(ran) or "none", flush=True)
    if not good:
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:])
