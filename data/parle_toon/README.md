# Cartoon head targets (CC0)

From the MakeHuman community asset pack `cartoon01` (https://static.makehumancommunity.org/assets/assetpacks/cartoon01.html,
file `cartoon01_cc0.zip`, downloaded 2026-11-15 with the owner's yes). All CC0 per the pack's `packs/cartoon01.json`:

- `sonntag78_toonify_head.target` — sonntag78, "makes the head more like a toon".
- `spamrakuen_toon_eyes_and_slim_body_head_only.target` — spamrakuen.
- `spamrakuen_anime_stylized_enhanced_head_only.target` — spamrakuen.

Targets of the hm08 base mesh (index dx dy dz, decimetres, y up), mixed in by `tools/parle_toon.py`.

# Two whole bodies: `whole.npz`

A man and a woman with no part of the skin missing, for `tools/toon_whole.py`, which puts back what the old clothes of a finished character hid.

Made from this fork's own work alone: the hm08 base mesh of MakeHuman (`data/base/hm08/base.obj`) in the shapes of finished characters of the cast. What several of
them show of their skin was brought onto one skeleton and averaged (`banhista`, `surfista`, `fabio`; `ivone`, `sandra`). What none of the men shows, the hips under
their trunks, is MakeHuman's own male shape, fitted to the skin round about and drawn to its edge. Both halves were made even, the narrow folds in the fork of the legs
and between the toes opened, and the chest left plain: the bodies are there to be dressed.

`male`, `female`: the 13380 points in the order of `base.obj`, in 1/16000 m, z up, the face to -y; `male_joints`, `female_joints`: where the bones named in `bones`
begin, in metres; `bone`, `share`: the four bones each point hangs on and how much, out of 255, the same for both.

`.gitignore` leaves out every `.npz`: after a change it goes in with `git add -f`.
