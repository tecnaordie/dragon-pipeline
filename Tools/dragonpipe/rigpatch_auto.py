"""Generate species/<sp>.rigpatch.json (the by-eye rig parts the Forge seed does not measure) from landmarks, so an adult starts
from sane values; then check them on the overlay (11_overlay.py) and edit the json by hand.  usage: py rigpatch_auto.py <sp> [--keep]
Needs: species/<sp>.rig.json (rig_seed), species/<sp>.json, WORK/face_meta.json (run 03 first; falls back to species eye centres).
Front/hind leg chains are placed at the same HEIGHT FRACTIONS as the hatchling rigs (clavicle / shoulder / elbow / wrist ...) and take x,z from the
measured leg axis.  Head bones come from the eye centre and the snout tip (config mouth.open / eyes), horns and frills are offsets from the head.
--keep: do not overwrite an existing rigpatch."""
import sys, json, pathlib, numpy as np
d = pathlib.Path(__file__).resolve().parent / 'species'; sp = sys.argv[1]
out = d / f'{sp}.rigpatch.json'
if out.exists() and '--keep' in sys.argv: raise SystemExit('rigpatch exists, kept')
r = json.load(open(d / f'{sp}.rig.json')); S = json.load(open(d / f'{sp}.json'))
from mh_common import WORK
try: E = json.load(open(WORK / 'face_meta.json'))['eyes']['L']['center']
except Exception: E = S['eyes']['L']['center']; E = [abs(E[0]) + 0.03, E[1], E[2]]
ec = np.array(E, float); gy = float(S['ground_y'])
FA = np.array(r['front_leg_axis']); HA = np.array(r['hind_leg_axis'])
chest_y = r['spine'][-1][1]; spine_z = r['spine'][-1][2]; H = chest_y - gy
R = lambda a: [round(float(v), 4) for v in a]
def pt(A, n, xs=1.0):
    y = gy + n * H; o = np.argsort(A[:, 1]); return [float(np.interp(y, A[o, 1], A[o, 0])) * xs, y, float(np.interp(y, A[o, 1], A[o, 2]))]
P = {}
# front leg (fractions of the chest height, from the hatchling rigs)
cl0 = pt(FA, 1.045); cl0[0] *= 0.5; cl0[2] = spine_z
sh = pt(FA, 0.864); el = pt(FA, 0.523); wr = pt(FA, 0.25); he = pt(FA, 0.136)
tf_z = he[2] + 0.04; x0 = he[0]
L = dict(clavicle=[R(cl0), R(sh)], upperarm=[R(sh), R(el)], forearm=[R(el), R(wr)], hand=[R(wr), R(he)],
         shoulder_corrective=[R(sh), R([sh[0] + 0.075, sh[1], sh[2]]), 0.09, 0.3],
         toes_front=dict(tips=[R([x0 + o, gy + 0.003, tf_z]) for o in (-0.068, -0.023, 0.022, 0.067)], base_y=round(he[1], 4), base_z=round(he[2], 4), frac=0.55, x0=round(x0, 4), claw=[0, 0.018, -0.028]))
hp = pt(HA, 0.84); kn = pt(HA, 0.545); an = pt(HA, 0.27); ba = pt(HA, 0.09); be = pt(HA, 0.045)
hx0 = ba[0]
L.update(hip_corrective=[R(hp), R([hp[0] + 0.07, hp[1], hp[2]]), 0.10, 0.3], thigh=[R(hp), R(kn)], shin=[R(kn), R(an)], foot=[R(an), R(ba)], ball=[R(ba), R(be)],
         toes_hind=dict(tips=[R([hx0 + o, gy + 0.003, be[2] + 0.03]) for o in (-0.060, -0.015, 0.030, 0.075)], base_y=round(ba[1], 4), base_z=round(ba[2], 4), frac=0.5, x0=round(hx0, 4), claw=[0, 0.018, -0.026]))
# head (y up, +z forward): offsets from the eye centre / snout tip
tip_z = S['mouth'].get('open', {}).get('line', [[0, 0, 0.8]])[-1][0] if S.get('mouth', {}).get('open') else ec[2] + 0.14
ey, ez, ex = ec[1], ec[2], ec[0]
L.update(brow=[R([ex + 0.01, ey + 0.035, ez - 0.02]), R([ex + 0.03, ey + 0.04, ez + 0.01]), 0.06, 0.6],
         cheek=[R([ex + 0.04, ey - 0.09, ez - 0.10]), R([ex + 0.05, ey - 0.09, ez - 0.07]), 0.06, 0.55],
         nostril=[R([0.02, ey - 0.05, tip_z - 0.03]), R([0.022, ey - 0.05, tip_z - 0.012]), 0.025, 0.6],
         horn=[R([ex + 0.05, ey + 0.06, ez - 0.07]), R([ex + 0.07, ey + 0.10, ez - 0.10]), R([ex + 0.09, ey + 0.14, ez - 0.13]), R([ex + 0.10, ey + 0.18, ez - 0.15])],
         ear_frill=[R([ex + 0.09, ey - 0.01, ez - 0.14]), R([ex + 0.20, ey + 0.03, ez - 0.20])])
w = r['wing']; wroot = np.array(w['root'])
P = dict(crest=[R([0, ey + 0.07, ez - 0.10]), R([0, ey + 0.10, ez - 0.28])],
         chest_breath=[R([0, chest_y - 0.08, spine_z - 0.08]), R([0, chest_y - 0.19, spine_z - 0.01]), 0.14, 0.5],
         belly_breath=[R([0, r['spine'][0][1] - 0.11, r['spine'][0][2]]), R([0, r['spine'][0][1] - 0.21, r['spine'][0][2]]), 0.15, 0.5],
         neckbase_corrective=[R([0, chest_y - 0.02, spine_z - 0.06]), R([0, chest_y + 0.05, spine_z - 0.04]), 0.2, 0.3],
         wing_snap=dict(xmin=0.22, zmax=0.50, ymax=0.60, radius=0.025),
         wing=dict(root_bone=[R([0.06, wroot[1] - 0.01, wroot[2] + 0.0]), R(wroot)], root_corr=[R(wroot + np.array([0.1, -0.05, -0.05])), R(wroot + np.array([0.15, 0.0, -0.1])), 0.07, 0.3]),
         L=L)
json.dump(P, open(out, 'w'), indent=1); print('wrote', out)
