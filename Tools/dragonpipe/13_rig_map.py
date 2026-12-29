"""Write final/rig_map.md from skeleton.json (chains grouped by name prefix, Kor Pence format)."""
import sys, json, re, datetime
from mh_common import *
B = json.load(open(WORK / 'skeleton.json'))
chains = {}
for b in B:
    n = b['name']; side = n[-1] if re.search(r'_[LR]$', n) else '-'
    base = n[:-2] if side != '-' else n
    key = re.sub(r'_\d\d$', '', base)
    chains.setdefault((key, side), []).append(b)
rows = []
for (key, side), bs in chains.items():
    rows.append(f"| {key} | {side} | {' , '.join('`' + b['name'] + '`' for b in bs)} | `{bs[0]['parent']}` | {bs[0]['kind']} |")
txt = f"""# {NAME} rig map (chain -> bones)

Source: `skeleton.json` ({len(B)} bones), generated {datetime.date.today()}.
Coordinates: glTF Y-up metres, dragon faces +Z, left = +X. The root bone sits on the ground under the feet
(source ground y = {GROUND}); exported files place the root at the origin, so the feet stand on y = 0.
Kinds: `seg` = region/deform bone, `loc` = local additive influence (radius r, max weight m), `lid` = eyelid shell (rigid,
rotates about the eye centre), `rigid` = eyeball (pivot = eye centre, +Y = gaze), `none` = root.
Skin: geodesic regions + family blend, max 4 influences per vertex, weights sum to 1.
Names are ASCII, sides `_L` (+X) / `_R` (-X). IK Retargeter: use the first column as chain names.

| Retarget chain | Side | Bones (root -> tip) | Parent | Kind |
|---|---|---|---|---|
""" + '\n'.join(rows) + f"""

## Counts
- total bones: {len(B)}
- neck: {sum(1 for b in B if b['name'].startswith('neck_'))}, tail: {sum(1 for b in B if b['name'].startswith('tail_'))}, tongue: {sum(1 for b in B if b['name'].startswith('tongue_'))}
- wing per side: root, upperarm, forearm, hand, 3 fingers x 3, 3 membrane helpers x 2, 1 corrective
- toes per foot: 4 x 3 bones + claw

## Clips (30 fps, in place, root under the feet)
idle, walk, run, sleep, roar, wing_flap_loop, takeoff, glide, land, eat_headshake, tail_wag, blink
"""
(OUT).mkdir(exist_ok=True); (OUT / 'rig_map.md').write_text(txt, encoding='utf8'); print(len(rows), 'chains')
