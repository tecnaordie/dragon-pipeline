"""Twelve clips at 30 fps, in place (root bone fixed at the origin under the feet).
Each clip is a function of time -> pose (poses.py vocabulary), solved with FK/IK and stored as per-frame local
joint TRS (glTF convention: translation/rotation of each joint relative to its parent).
Output: WORK/clips.npz  (<clip>__t [F,NB,3], <clip>__r [F,NB,4] xyzw), qa/clips.json (frames, loop, ground check)."""
import sys, json, numpy as np
from poses import *

FPS = 30
TAU = 2 * np.pi
def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
def seg(t, a, b): return ease((t - a) / max(b - a, 1e-9))

# Wing key poses use roll angles per chain segment and a shared yaw.
ANIM = CFG.get('animation', {})
SCALE = ANIM.get('motion_scale', 1.0)
WREST = dict(upper=None, fore=None, hand=None, fingers=[None] * FINGERS)

def _vec(w, key, i=None):
    v = w[key] if i is None else w['fingers'][i]
    if v is not None: return unit(v)
    n = {'upper': 'wing_upperarm', 'fore': 'wing_forearm', 'hand': 'wing_hand'}.get(key, f'wing_finger_{(i or 0) + 1}_01')
    return rest_dir(n + '_L')
def wmix(a, b, t):
    out = {k: unit((1 - t) * _vec(a, k) + t * _vec(b, k)) for k in ('upper', 'fore', 'hand')}
    out['fingers'] = [unit((1 - t) * _vec(a, 'fingers', i) + t * _vec(b, 'fingers', i)) for i in range(FINGERS)]
    return out
def wings(w, asym=0.0):
    return both_wings(upper=w['upper'], fore=w['fore'], hand=w['hand'], fingers=w['fingers'])
def rotz(v, deg):
    """rotate a left-wing direction about the world Z axis (dragon forward): + lifts the wing tip (left wing tip has x>0)"""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); return unit((v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]))
def roty(v, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); return unit((v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c))
def wroll(a_up, a_fore, a_hand, a_fing, yaw=0.0):
    """Rigid-wing pose: every bone keeps its REST direction and is only rolled about the forward axis by its own absolute angle (deg).
    Equal angles = rigid flap of the rest-spread wing (zero membrane stretch); angle differences bend the chain smoothly (fold)."""
    r = lambda v, a: roty(rotz(v, a), yaw)      # yaw > 0 sweeps the wing back, < 0 forward
    return dict(upper=r(_vec(WREST, 'upper'), a_up), fore=r(_vec(WREST, 'fore'), a_fore), hand=r(_vec(WREST, 'hand'), a_hand),
                fingers=[r(_vec(WREST, 'fingers', i), a_fing) for i in range(FINGERS)])
def wsway(w, up=0, fore=0, hand=0, fing=0):
    """add small roll angles (deg) on top of any wing pose"""
    return dict(upper=rotz(_vec(w, 'upper'), up), fore=rotz(_vec(w, 'fore'), fore), hand=rotz(_vec(w, 'hand'), hand),
                fingers=[rotz(_vec(w, 'fingers', i), fing) for i in range(FINGERS)])
def wing_key(key, default):
    spec = ANIM.get('wing_keys', {}).get(key, default)
    return spec if isinstance(spec, dict) else wroll(*spec)


WOPEN = wing_key('open', (12, 8, 5, 5, -8))
WUP = wing_key('up', (28, 22, 16, 12, 8))
WFOLD = wing_key('fold', (24, 15, 6, -5, 40))
WGLIDE = wing_key('glide', (4, 2, 0, 0, -4))
WBRAKE = wing_key('brake', (24, 20, 15, 12, -20))

WING_FLAP = dict(top=50.0, bottom=-30.0, yaw=(10.0, -20.0), fold=(22.0, 28.0, 35.0), lag=(0.0, 0.07, 0.13, 0.19)) | ANIM.get('wing_flap', {})   # deg; fold = extra wrist/hand/finger flex on the up stroke; lag = cycle fraction per segment
def flap(ph, amt=1.0):
    """ph in [0,1): 0 top -> 0.5 bottom -> 1 top. Shoulder rolls, each segment lags the previous (whip), elbow/wrist/fingers fold on the up stroke.
    amt<1 shrinks the stroke towards the mid angle (shallower near the ground)."""
    mid, amp = 0.5 * (WING_FLAP['top'] + WING_FLAP['bottom']), 0.5 * (WING_FLAP['top'] - WING_FLAP['bottom'])
    ang, fld = [], []
    for lag in WING_FLAP['lag']:
        c = np.cos(TAU * (ph - lag)); ang.append(mid + amt * amp * c); fld.append(0.5 + 0.5 * c)
    f = WING_FLAP['fold']
    yaw = amt * (0.5 * (WING_FLAP['yaw'][0] + WING_FLAP['yaw'][1]) + 0.5 * (WING_FLAP['yaw'][0] - WING_FLAP['yaw'][1]) * np.cos(TAU * (ph - 0.03)))
    return wroll(ang[0], ang[1] - amt * f[0] * fld[1], ang[2] - amt * f[1] * fld[2], ang[3] - amt * f[2] * fld[3], yaw)

def breath(t, rate=0.33, amp=1.0):
    s = np.sin(TAU * rate * t)
    return {'chest_breath': {'move': (0, -0.004 * amp * s, 0.0015 * amp * s)}, 'belly_breath': {'move': (0, -0.003 * amp * s, 0)},
            'spine_03': {'w': [(X, -0.6 * amp * s)]}}

def legs_gait(ph, stride, lift, duty, pairs, bounce=0.0):
    """ph: cycle phase 0..1; pairs: phase offset per leg; returns plant_legs per-side offsets"""
    per = {}
    for s in ('L', 'R'):
        d = {}
        for leg in ('front', 'hind'):
            p = (ph + pairs[(leg, s)]) % 1
            if p < duty:            # stance: foot moves back on the ground
                u = p / duty; z = stride * (0.5 - u); y = 0
            else:                   # swing: lift and bring forward
                u = (p - duty) / (1 - duty); z = stride * (-0.5 + ease(u)); y = lift * np.sin(np.pi * u)
            d[leg] = (0, y, z)
        per[s] = d
    return plant_legs(per_side=per)

# ---------------- clips: name -> (frames, loop, fn(t_seconds, u_normalised))
def idle(t, u):
    sw = np.sin(TAU * u)
    return merge(breath(t, 1 / 3), chain_rot(NECK, Y, 4 * sw), {'head': {'w': [(Y, 3 * sw), (X, 2 * np.sin(TAU * 2 * u))]}},
                 chain_rot(TAIL, Y, 14 * np.sin(TAU * u + 0.6), np.linspace(0.6, 1.4, 14)), wings(wmix(WREST, WFOLD, 0.12 + 0.05 * np.sin(TAU * u))),
                 plant_legs(), lids(*(2 * [float(np.clip(1 - abs(u - 0.62) / 0.05, 0, 1))])))

# secondary wing motion (deg, phase) for [shoulder, forearm, hand, fingers]: each segment lags the previous one; the body bounces twice per cycle
WALK_SWAY = ANIM.get('walk_sway', [(3, .4), (6, .9), (9, 1.4), (10, 1.9)])
RUN_SWAY = ANIM.get('run_sway', [(1.5, .4), (2.5, .9), (3.5, 1.4), (4, 1.9)])
WALK = dict(stride=.16, lift=.05, fold=.25) | ANIM.get('walk', {})
RUN = dict(stride=.26, lift=.08, fold=.6) | ANIM.get('run', {})
JAW_ROAR = ANIM.get('jaw_roar_deg', 38.0)
SLEEP_LID = ANIM.get('sleep_lid_overlap', 1.25)
CURL = dict(drop=.085, spine_yaw=40, neck_pitch=28, neck_yaw=75,
            head=(15, 20, 0), tail_yaw=-175, fold=.85,
            front=(-.05, 0, .10), hind=(-.05, 0, .12)) | ANIM.get('sleep', {})

def walk(t, u):
    pairs = {('front', 'L'): 0.0, ('hind', 'R'): 0.0, ('front', 'R'): 0.5, ('hind', 'L'): 0.5}
    b = np.cos(TAU * 2 * u)
    return merge({'pelvis': {'move': (0, 0.006 * b, 0), 'w': [(Z, 3 * np.sin(TAU * u)), (Y, 3 * np.sin(TAU * u))]}},
                 chain_rot(SPINE, Y, -4 * np.sin(TAU * u)), chain_rot(NECK, Y, 3 * np.sin(TAU * u)), chain_rot(NECK, X, 2 * b),
                 chain_rot(TAIL, Y, 16 * np.sin(TAU * u - 1.2), np.linspace(0.5, 1.5, 14)), breath(t, 0.5, 0.6),
                 wings(wsway(wmix(WREST, WFOLD, WALK['fold']), *[a * np.sin(TAU * 2 * u + p) for a, p in WALK_SWAY])), legs_gait(u, SCALE * WALK['stride'], SCALE * WALK['lift'], 0.62, pairs))

def run(t, u):
    pairs = {('front', 'L'): 0.0, ('front', 'R'): 0.08, ('hind', 'L'): 0.5, ('hind', 'R'): 0.58}
    c = np.cos(TAU * u)
    return merge({'pelvis': {'move': (0, 0.02 * max(0, np.sin(TAU * u)), 0), 'w': [(X, 5 * c)]}}, chain_rot(SPINE, X, -6 * c),
                 chain_rot(NECK, X, 6 * c), {'head': {'w': [(X, -5 * c)]}}, chain_rot(TAIL, X, -8 * c), chain_rot(TAIL, Y, 8 * np.sin(TAU * u)),
                 wings(wsway(wmix(WREST, WFOLD, RUN['fold']), *[a * np.sin(TAU * 2 * u + p) for a, p in RUN_SWAY])), legs_gait(u, SCALE * RUN['stride'], SCALE * RUN['lift'], 0.42, pairs), breath(t, 1.2, 1.2))

def sleep(t, u):
    s = np.sin(TAU * u)
    c = CURL
    front, hind = SCALE * np.array(c['front']), SCALE * np.array(c['hind'])
    feet = {'L': {'front': front, 'hind': hind}, 'R': {'front': mx(front), 'hind': mx(hind)}}
    return merge({'pelvis': {'move': (0, -SCALE * c['drop'], 0), 'w': [(X, 4)]}},
                 chain_rot(SPINE, X, 4), chain_rot(SPINE, Y, c['spine_yaw']),
                 chain_rot(NECK, X, c['neck_pitch'], [1, 1, 1, 1.2, 1.3, 1.4]),
                 chain_rot(NECK, Y, c['neck_yaw'], [.6, .8, 1, 1.2, 1.3, 1.3]),
                 {'head': {'w': list(zip((X, Y, Z), c['head']))}},
                 chain_rot(TAIL, Y, c['tail_yaw'], np.linspace(.6, 1.4, len(TAIL))),
                 chain_rot(TAIL[:4], X, 10), wings(wmix(WREST, WFOLD, c['fold'])),
                 plant_legs(per_side=feet), lids(SLEEP_LID, SLEEP_LID),
                 breath(t, .25, 1.6 + .2 * s))


def roar(t, u):
    a = seg(u, 0.0, 0.25) - seg(u, 0.75, 1.0)          # main roar weight
    pre = seg(u, 0.0, 0.15) * (1 - seg(u, 0.15, 0.3))   # anticipation (head down)
    sh = np.sin(TAU * 6 * u) * a
    return merge({'spine_03': {'w': [(X, -6 * a + 4 * pre)]}}, chain_rot(NECK, X, -18 * a + 10 * pre), {'head': {'w': [(X, -4 * a + 8 * pre), (Z, 2 * sh)]}},
                 jaw_open(JAW_ROAR * a), chain_rot(['tongue_01', 'tongue_02', 'tongue_03', 'tongue_04'], X, -14 * a, [0.4, 1, 1.2, 1.4]),
                 wings(wmix(WREST, WOPEN, 0.9 * a)), chain_rot(TAIL[:6], X, -10 * a), chain_rot(TAIL, Y, 6 * sh, np.linspace(0.5, 1.5, 14)),
                 plant_legs(), breath(t, 0.4, 0.5 + a), lids(-0.15 * a, -0.1 * a))

def wing_flap_loop(t, u):
    b = np.cos(TAU * u)
    return merge(airborne(FLY + 0.01 * b, 1.0), wings(flap(u)), chain_rot(NECK, X, 3 * b), chain_rot(TAIL, X, 4 * b), breath(t, 1, 0.8))

FLY = SCALE * ANIM.get('flight_height', .42)   # pelvis lift while airborne (root stays on the ground: in place)
def airborne(h, tuck):
    return merge({'pelvis': {'move': (0, h, 0), 'w': [(X, -6 * tuck)]}},
                 {f'upperarm_{s}': {'w': [(X, -28 * tuck)]} for s in 'LR'}, {f'forearm_{s}': {'w': [(X, 35 * tuck)]} for s in 'LR'},
                 {f'thigh_{s}': {'w': [(X, 24 * tuck)]} for s in 'LR'}, {f'shin_{s}': {'w': [(X, -35 * tuck)]} for s in 'LR'},
                 {f'foot_{s}': {'w': [(X, 35 * tuck)]} for s in 'LR'}, chain_rot(TAIL, X, -6 * tuck))

def takeoff(t, u):
    crouch = seg(u, 0.0, 0.2) * (1 - seg(u, 0.2, 0.35)); up = seg(u, 0.25, 0.75)
    fl = flap((u * 3.0) % 1, 0.35 + 0.65 * up) if u > 0.2 else wmix(WREST, WUP, seg(u, 0, 0.2))
    w = wmix(fl, WGLIDE, seg(u, 0.85, 1.0))
    body = airborne(FLY * up, up) if up > 0 else {}
    legs = plant_legs(lift=-0.0) if up == 0 else {}
    return merge({'pelvis': {'move': (0, -0.07 * crouch, 0)}}, body, legs, chain_rot(NECK, X, 8 * crouch - 10 * up), wings(w), breath(t, 1.2, 1))

def glide(t, u):
    b = np.sin(TAU * u)
    return merge(airborne(FLY + 0.015 * b, 1.0), wings(wmix(WGLIDE, WOPEN, 0.3 + 0.1 * b)), {'pelvis': {'w': [(Z, 5 * b)]}},
                 chain_rot(NECK, X, -6), chain_rot(NECK, Z, -3 * b), chain_rot(TAIL, Y, 8 * np.sin(TAU * u + 1)), breath(t, 0.5, 0.6))

def land(t, u):
    down = seg(u, 0.1, 0.7); impact = seg(u, 0.6, 0.72) * (1 - seg(u, 0.72, 1.0))
    w = wmix(WGLIDE, WBRAKE, seg(u, 0.0, 0.35)); w = wmix(w, flap((u * 3) % 1, 0.35 + 0.65 * (1 - down)), seg(u, 0.3, 0.45) * (1 - seg(u, 0.6, 0.75)))
    w = wmix(w, WREST, seg(u, 0.7, 1.0))
    if down < 1: body = airborne(FLY * (1 - down), 1 - down)
    else: body = merge({'pelvis': {'move': (0, -0.06 * impact, 0)}}, plant_legs())
    return merge(body, wings(w), chain_rot(NECK, X, 10 * impact - 6 * (1 - down)), breath(t, 1.2, 1))

def eat_headshake(t, u):
    dn = seg(u, 0.0, 0.2) * (1 - seg(u, 0.55, 0.7)); bite = 0.5 - 0.5 * np.cos(TAU * 3 * seg(u, 0.15, 0.55))
    # no side-to-side shake: it reads as "I do not like this food". Run dragonpipe/eat_happy.py on the finished GLB for chewing, swallow, happy eyes, nod and tail wag
    return merge({'spine_03': {'w': [(X, 8 * dn)]}}, chain_rot(NECK, X, 30 * dn, [0.6, 0.8, 1, 1.2, 1.3, 1.4]), {'head': {'w': [(X, 12 * dn)]}},
                 jaw_open(16 * bite * dn), {f'clavicle_{s}': {'w': [(X, 4 * dn)]} for s in 'LR'},
                 chain_rot(TAIL, Y, 10 * np.sin(TAU * 2 * u)), plant_legs(front_off=(0, 0, 0)), wings(wmix(WREST, WFOLD, 0.2)), breath(t, 0.5, 0.7))

def tail_wag(t, u):
    return merge(chain_rot(TAIL, Y, 1, None), {n: {'w': [(Y, 6.5 * np.sin(TAU * u - 0.45 * i) * (0.6 + 0.08 * i))]} for i, n in enumerate(TAIL)},
                 {'pelvis': {'w': [(Y, -2 * np.sin(TAU * u))]}}, chain_rot(NECK, Y, 2 * np.sin(TAU * u)), plant_legs(), breath(t, 0.5, 0.7),
                 wings(wmix(WREST, WFOLD, 0.1)))

def blink(t, u):
    c = ease(u / 0.25) if u < 0.25 else 1.0 if u < 0.5 else 1 - ease((u - 0.5) / 0.5)   # fast close, hold, slower open (moonfix)
    return lids(1.12 * c, 1.12 * c)

CLIPS = {'idle': (90, True, idle), 'walk': (32, True, walk), 'run': (20, True, run), 'sleep': (120, True, sleep),
         'roar': (60, False, roar), 'wing_flap_loop': (24, True, wing_flap_loop), 'takeoff': (45, False, takeoff),
         'glide': (60, True, glide), 'land': (45, False, land), 'eat_headshake': (75, False, eat_headshake),
         'tail_wag': (40, True, tail_wag), 'blink': (12, False, blink)}

if __name__ == '__main__':
    import time
    from mh_common import read, acc
    t0 = time.time()
    g, b = read(WORK / 'hero_face.glb'); WZ = np.load(WORK / 'weights.npz')
    nd = [n for n in g['nodes'] if n.get('name') == f'{NAME}_Body'][0]
    P = acc(g, b, g['meshes'][nd['mesh']]['primitives'][0]['attributes']['POSITION']).astype(np.float64)
    rng = np.random.default_rng(0); sub = rng.choice(len(P), min(len(P), 60000), replace=False)
    Ps, Js, Ws = P[sub], WZ[f'{NAME}_Body__J'][sub].astype(np.int64), WZ[f'{NAME}_Body__W'][sub]
    out = {}; rep = {}
    for name, (nf, loop, fn) in CLIPS.items():
        Tt = np.zeros((nf, NB, 3), np.float32); Rr = np.zeros((nf, NB, 4), np.float32); low = []
        for k in range(nf):
            u = k / nf if loop else k / (nf - 1); Wp = solve(fn(k / FPS, u))
            for i, (tr, q) in enumerate(local_mats(Wp)): Tt[k, i] = tr; Rr[k, i] = q
            if k % 3 == 0: low.append(float((lbs(Ps, Js, Ws, skin_mats(Wp))[:, 1] + OFFSET[1]).min()))
        # keep quaternion sign continuity
        for k in range(1, nf):
            flip = (Rr[k] * Rr[k - 1]).sum(1) < 0; Rr[k, flip] *= -1
        Tt[:, NI['root']] = LOCAL[NI['root']][:3, 3]          # in place: root never moves
        out[name + '__t'], out[name + '__r'] = Tt, Rr
        rep[name] = dict(frames=nf, fps=FPS, seconds=round(nf / FPS, 2), loop=loop, lowest_body_y_mm=round(min(low) * 1000, 1),
                         highest_lowest_y_mm=round(max(low) * 1000, 1))
        print(name, rep[name], f'{time.time()-t0:.0f}s', flush=True)
    np.savez(WORK / 'clips.npz', **out); jdump(rep, QA / 'clips.json')
