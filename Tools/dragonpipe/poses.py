"""Pose building blocks (asset space, world axes: +Y up, +Z forward, +X = dragon's left)."""
import numpy as np
from rig_core import *
from rig_core import _aim

X, Y, Z = np.eye(3)
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def mx(v): return np.array([-v[0], v[1], v[2]], float)          # mirror a direction / point to the right side
def rest_dir(n): i = NI[n]; return unit(T[i] - H[i])

# membrane bones: express each rest direction as a blend of two neighbour bone directions
_MEMB = {}
for k in range(1, FINGERS + 1):
    for j in ('01', '02'):
        a = 'wing_finger_1_01' if k == 1 else f'wing_finger_{k - 1}_{"01" if j == "01" else "02"}'
        b = f'wing_finger_{k}_{"01" if j == "01" else "02"}'
        if k == 1: a, b = 'wing_upperarm', 'wing_finger_1_' + ('01' if j == '01' else '02')
        da = -rest_dir(a + '_L') if k == 1 else rest_dir(a + '_L'); db = rest_dir(b + '_L'); dm = rest_dir(f'wing_membrane_{k}_{j}_L')
        co = np.linalg.lstsq(np.c_[da, db], dm, rcond=None)[0]
        _MEMB[(k, j)] = (a, b, k == 1, co)


def wing(side, upper=None, fore=None, hand=None, fingers=None, spread_curl=0.0, extra=None):
    """directions are given for the LEFT wing; the right wing is mirrored.  None keeps the rest direction."""
    f = (lambda v: unit(v)) if side == 'L' else (lambda v: mx(unit(v)))
    d = {}
    rd = lambda n: rest_dir(n + '_L')
    dirs = {'wing_upperarm': upper, 'wing_forearm': fore, 'wing_hand': hand}
    for n, v in dirs.items(): dirs[n] = rd(n) if v is None else unit(v)
    fing = [None] * FINGERS if fingers is None else fingers
    if len(fing) != FINGERS:        # pose tables are authored for 3 fingers: resample the directions (inner -> outer) for other counts
        n_, g_ = len(fing), []
        for i in range(FINGERS):
            u = i * (n_ - 1) / max(FINGERS - 1, 1); a_, b_ = int(np.floor(u)), min(int(np.floor(u)) + 1, n_ - 1); w_ = u - a_
            va, vb = fing[a_], fing[b_]
            g_.append(None if va is None or vb is None else unit((1 - w_) * unit(va) + w_ * unit(vb)))
        fing = g_
    for k, direction in enumerate(fing, 1):
        first = f'wing_finger_{k}_01'
        reference = REST[NI[first + '_L']]
        aimed = reference.copy()
        if direction is not None:
            _aim(aimed, direction)
        rotation = aimed[:3, :3] @ reference[:3, :3].T
        for j in range(1, 4):
            n = f'wing_finger_{k}_{j:02d}'
            dirs[n] = rd(n) if direction is None else rotation @ rd(n)
    for (k, j), (a, b, inv, co) in _MEMB.items():
        da = -dirs[a] if inv else dirs[a]; dirs[f'wing_membrane_{k}_{j}'] = unit(co[0] * da + co[1] * dirs[b])
    for n, v in dirs.items(): d[f'{n}_{side}'] = {'aim': f(v)}
    return d


def both_wings(**kw):
    d = wing('L', **kw); d.update(wing('R', **kw)); return d


def plant_legs(lift=0.0, front_off=(0, 0, 0), hind_off=(0, 0, 0), sides=('L', 'R'), per_side=None):
    """IK the four legs so wrists/ankles land on their rest spots (+ offsets); feet keep their rest orientation"""
    d = {}
    for s in sides:
        sg = 1 if s == 'L' else -1
        fo = np.array(front_off, float); ho = np.array(hind_off, float)
        if per_side and s in per_side: fo = fo + np.array(per_side[s].get('front', (0, 0, 0))); ho = ho + np.array(per_side[s].get('hind', (0, 0, 0)))
        d[f'upperarm_{s}'] = {'ik': (H[NI[f'hand_{s}']] + fo + [0, lift, 0], np.array([0, 0, -1.0]))}
        d[f'hand_{s}'] = {'keep': True}
        d[f'thigh_{s}'] = {'ik': (H[NI[f'foot_{s}']] + ho + [0, lift, 0], np.array([0, 0.2, 1.0]))}
        d[f'foot_{s}'] = {'keep': True}
    return d


def merge(*ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            o = out.setdefault(k, {})
            for kk, vv in v.items():
                if kk in ('w', 'wl'): o.setdefault(kk, []).extend(vv)
                else: o[kk] = vv
    return out


def chain_rot(names_, axis, total_deg, weights=None):
    w = np.ones(len(names_)) if weights is None else np.asarray(weights, float); w = w / w.sum()
    return {n: {'w': [(axis, total_deg * wi)]} for n, wi in zip(names_, w)}


NECK = [f'neck_{i:02d}' for i in range(1, 7)]
TAIL = [f'tail_{i:02d}' for i in range(1, 15)]
SPINE = ['spine_01', 'spine_02', 'spine_03']
FW = FAMILY_WINGS = None


def lids(close_u=0.0, close_l=0.0):
    """eyelid closing: 0 = rest (hidden), 1 = fully closed (angles from face_meta)"""
    FM = json.load(open(WORK / 'face_meta.json')); d = {}
    for s in ('L', 'R'):
        e = FM['eyes'][s]; ax = np.array(e['lid_axis_right'])
        d[f'eyelid_upper_{s}'] = {'wl': [(ax, e['lids']['Upper']['close_rotation_deg'] * close_u)]}
        d[f'eyelid_lower_{s}'] = {'wl': [(ax, e['lids']['Lower']['close_rotation_deg'] * close_l)]}
    return d


def jaw_open(deg):
    return {'jaw': {'w': [(X, deg)]}}       # +deg about +X swings the chin down
