#!/usr/bin/env python3
"""
    License information: data/licenses/makehuman_license.txt

    A character of this program as an avatar that signs Libras: from a finished GLB to a VRM 1.0 file that needs nothing done to it any more (`core/toon/libras_vrm.py` tells what is done).

      python tools/libras_vrm.py <in.glb> <out.vrm> --licence URL [--hands 1.2] [--name NAME] [--author NAME]... [--credit TEXT]
      python tools/libras_vrm.py --person female|male <out.vrm> --licence URL [the same]        the plain person of `toon_start`, made here from MakeHuman alone: no Blender, no other file

    <in.glb>      with the names of Mixamo for its bones (the cartoon editor, the cast) or those of the MakeHuman default rig (the export of the program), its textures in the file
    --licence     the address of the licence of the avatar; may be left out if the file says it
    --hands       how much larger the hands are made; 1 leaves them as they are. What the file says it has already (the editor writes it for `libras_hands`) counts
    --credit      whose work the parts of the avatar are, kept in the file as `copyrightInformation`

    What the avatar will do without is said on stderr, a line each. Who can not sign, for want of a bone, is refused with the name of what is missing (exit 1).
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.toon import libras_vrm, places  # noqa: E402

PEOPLE = {"female": "mulher", "male": "homem"}
# What `toon_start` reads, by its own account.
CREDIT = "Base mesh hm08, shapes, rig and face units: MakeHuman team, CC0. Mouth shapes (faceunits01): Mika Suominen, CC0. Head, eyes, teeth and pictures: made by tools/toon_start.py of makehuman2-parle."


def person(sex, folder):
    """The plain person of `toon_start`, as a GLB in that folder."""
    subprocess.run([sys.executable, str(places.tools() / "toon_start.py"), str(folder), "--only", sex], check=True, stdout=sys.stderr)
    return Path(folder) / f"{PEOPLE[sex]}.glb"


def main(words=None):
    ask = argparse.ArgumentParser(description="A character as an avatar that signs Libras (VRM 1.0).")
    ask.add_argument("files", nargs="+", metavar="FILE", help="<in.glb> <out.vrm>, or <out.vrm> alone with --person")
    ask.add_argument("--person", choices=PEOPLE, help="make the plain person of toon_start and take that")
    ask.add_argument("--licence", "--license", help="address of the licence of the avatar")
    ask.add_argument("--hands", type=float, default=1.2, help="how much larger the hands are made (1.2)")
    ask.add_argument("--shade", type=float, default=1.0, help="how much of the light its colours give back (1; 0.5 for the lamps of ucast.me)")
    ask.add_argument("--name", help="name of the avatar (that of the file)")
    ask.add_argument("--author", action="append", help="who made it; may be given more than once")
    ask.add_argument("--credit", help="whose work its parts are")
    told = ask.parse_args(words)
    if len(told.files) != (1 if told.person else 2):
        ask.error("wanted: <in.glb> <out.vrm>, or --person female|male <out.vrm>")
    if not 0.5 <= told.hands <= 2:
        ask.error("--hands is a factor between 0.5 and 2")
    if not 0.2 <= told.shade <= 1:
        ask.error("--shade is a share between 0.2 and 1")
    places.tools()
    import toon_glb
    out = Path(told.files[-1])
    with tempfile.TemporaryDirectory(prefix="libras-") as folder:
        try:
            source = person(told.person, folder) if told.person else Path(told.files[0])
            doc, binary, said = libras_vrm.to_vrm(*toon_glb.read(source), name=told.name or out.stem, licence=told.licence, authors=told.author, credit=told.credit or (CREDIT if told.person else None),
                                                   hands=told.hands, shade=told.shade)
        except (ValueError, OSError) as error:
            print(f"{told.files[0]}: {error}", file=sys.stderr)
            return 1
    toon_glb.write(out, doc, binary)
    for line in said:
        print("warning:", line, file=sys.stderr)
    vrm, extras = doc["extensions"]["VRMC_vrm"], doc["asset"]["extras"]["libras"]
    names = [name for kind in ("preset", "custom") for name in vrm["expressions"].get(kind, ())]
    print(f"{out}: {len(vrm['humanoid']['humanBones'])} bones, {len(names)} expressions ({', '.join(names)}), hands x{extras['hands']:g}, reach {extras['reach']}, body x{extras['bodyScale']}, "
          f"{out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
