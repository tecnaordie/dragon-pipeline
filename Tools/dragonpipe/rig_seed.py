"""Seed species/<species>.rig.json from a measure.json (../dragonforge/measure_model.py) (landmarks in GLB coordinates).
usage: set DRAGONPIPE_SPECIES=<species_age>, then: py rig_seed.py <path to measure.json>
Writes the measured parts (spine, neck, tail, legs axes, wing arm/fingers); the rest (toes, horns, frills, face-local bones)
gets defaults relative to those and MUST be checked on the overlay (11_overlay.py) and edited in the json by hand.
Wing fingers are re-ordered so that finger 1 is the INNER one (nearest the body), like the rig expects."""
import sys, json, numpy as np
from settings import FINGERS, SCRIPTS, SPECIES

M = json.load(open(sys.argv[1]))['landmarks_glb']
arr = lambda k: np.array(M[k], float)
def along(P, n, z0=None, z1=None):
    """n points equally spaced by arc length on polyline P"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)
R = lambda a: [[round(float(v), 5) for v in p] for p in np.atleast_2d(a)]
trunk = arr('trunk')
neck = arr('neck')
tail = arr('tail')
pelvis = arr('pelvis')[0]
chest = arr('chest')[0]
# Forge landmark chains can arrive in either sample order; anchor them at anatomy.
if np.linalg.norm(trunk[0] - pelvis) > np.linalg.norm(trunk[-1] - pelvis):
    trunk = trunk[::-1]
if np.linalg.norm(neck[0] - chest) > np.linalg.norm(neck[-1] - chest):
    neck = neck[::-1]
if np.linalg.norm(tail[0] - pelvis) > np.linalg.norm(tail[-1] - pelvis):
    tail = tail[::-1]
spine_points = along(trunk, 5)
rig = {'note': 'seeded by rig_seed.py from ' + str(sys.argv[1])}
rig['pelvis'] = R(spine_points[:2])
rig['spine'] = R(spine_points[1:])
rig['neck'] = R(along(neck, 7))
rig['head_tail'] = R(arr('head_center'))[0]
rig['tail'] = R(along(tail, 15))
W = {}
for side in ('L',):
    root = arr(f'wing_{side}_root')[0]; wrist = arr(f'wing_{side}_wrist')[0]; arm = arr(f'wing_{side}_arm')
    elbow = arm[np.argmax(np.linalg.norm(np.cross(arm - root, wrist - root), axis=1))]      # arm point farthest from the root-wrist line
    fin = sorted((arr(f'wing_{side}_finger_{i}') for i in range(1, FINGERS + 1)),
                 key=lambda finger: abs(finger[-1, 0] - root[0]))
    tips = [f[-1] for f in fin]
    fingers = []
    for f in fin:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f, axis=0), axis=1))]; t = s[-1] * np.array([0, 0.4, 0.72, 1.0])
        fingers.append(R(np.stack([np.interp(t, s, f[:, k]) for k in range(3)], 1)))
    # membrane notch: between neighbouring tips, pulled 40 % towards the wrist; the inner one between body and inner tip
    notch = [R(0.5 * (tips[i] + tips[i + 1]) * 0.6 + 0.4 * wrist)[0] for i in range(len(tips) - 1)]
    if tips: notch.insert(0, R(0.5 * (root + tips[0]) * 0.55 + 0.45 * arm[len(arm) // 2])[0])      # no fingers (stub-wing species): no membrane notches
    W = dict(root=R(root)[0], elbow=R(elbow)[0], wrist=R(wrist)[0], hand_tail=R(wrist + (wrist - elbow) / np.linalg.norm(wrist - elbow) * 0.05)[0], fingers=fingers, notch=notch)
rig['wing'] = W
rig['front_leg_axis'] = R(arr('front_L_axis')); rig['hind_leg_axis'] = R(arr('hind_L_axis'))
out = SCRIPTS / 'species' / (SPECIES + '.rig.json')
if out.exists(): print('exists, writing .seed.json instead'); out = out.with_suffix('.seed.json')
out.write_text(json.dumps(rig, indent=1)); print('wrote', out)
