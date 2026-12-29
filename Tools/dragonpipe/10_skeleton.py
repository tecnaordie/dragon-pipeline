"""Dragon skeleton as data (glTF Y-up metres, faces +Z, its left = +X). Every joint position comes from species/<species>.rig.json
(seeded by rig_seed.py from a Dragonforge measure.json, hand-checked on the overlay) and face_meta.json (face parts).
Topology is fixed so weights / poses / clips work for every species:
  root, pelvis, spine_01..03, neck_01..06, head, jaw, tongue_01..04, tail_01..14, 3 breath/corrective locs, crest_01, 2 lip mids
  per side: eye, eyelid_upper/lower, brow, cheek, nostril, lip_corner, lip_upper/lower, horn_01..03, ear_frill,
  clavicle, upperarm, forearm, hand, shoulder_corrective, 4 front toes (3 + claw), hip_corrective, thigh, shin, foot, ball,
  4 hind toes, wing_root, wing_root_corrective, wing_upperarm/forearm/hand, wing_finger_k_01..03 (k = 1 inner .. FINGERS), wing_membrane_k_01..02
Each bone: name, parent, head, tail, kind, optional xref (local X hint), r/m for 'loc' bones.
kind: none (root), seg (region deform), loc (local additive influence), lid (eyelid, rigid on lid shells), rigid (eyeball)."""
import sys, json, numpy as np
from mh_common import *
from scipy.spatial import cKDTree

FM = json.load(open(WORK / 'face_meta.json'))
RIG = json.load(open(SCRIPTS / 'species' / (SPECIES + '.rig.json')))
B = []
def bone(name, parent, head, tail, kind='seg', **kw):
    B.append(dict(name=name, parent=parent, head=[float(v) for v in head], tail=[float(v) for v in tail], kind=kind, **kw)); return name
def lerp(a, b, t): return (1 - t) * np.asarray(a, float) + t * np.asarray(b, float)
def chain(prefix, parent, pts, kind='seg', **kw):
    names = []
    for i in range(len(pts) - 1):
        names.append(bone(f'{prefix}_{i + 1:02d}', parent, pts[i], pts[i + 1], kind, **kw)); parent = names[-1]
    return names
def spec(name, parent, key, bonef=bone, **kw):
    """loc bone from rig[key] = [head, tail, r, m]"""
    h, t, r, m = RIG[key]; return bonef(name, parent, h, t, kind='loc', r=r, m=m, **kw)

# ---------------- centre line
bone('root', None, (0, GROUND, 0.18), (0, GROUND, 0.38), kind='none')
bone('pelvis', 'root', *RIG['pelvis'])
spine = chain('spine', 'pelvis', RIG['spine'])
neck = chain('neck', spine[-1], RIG['neck'])
bone('head', neck[-1], RIG['neck'][-1], RIG['head_tail'])
JH = FM['jaw_hinge']; MO = FM['mouth']
bone('jaw', 'head', JH, (0, MO['lip_y_center'] - 0.02, MO['crease_z_center'] + 0.005))
tz = np.linspace(MO['tongue_z'][0] + 0.004, MO['tongue_z'][1] - 0.004, 5)
chain('tongue', 'jaw', [(0, MO['tongue_y'] + 0.002 * (i == 4), z) for i, z in enumerate(tz)])
tail = chain('tail', 'pelvis', RIG['tail'])
spec('chest_breath', spine[-1], 'chest_breath'); spec('belly_breath', spine[0], 'belly_breath'); spec('neckbase_corrective', spine[-1], 'neckbase_corrective')
bone('crest_01', 'head', *RIG['crest'])
ly = MO['lip_y_center']; cz = MO['crease_z_center']
bone('lip_upper_mid', 'head', (0, ly + 0.008, cz + 0.02), (0, ly + 0.008, cz + 0.045), kind='loc', r=0.03, m=0.6, side='up')
bone('lip_lower_mid', 'jaw', (0, ly - 0.012, cz + 0.005), (0, ly - 0.012, cz + 0.03), kind='loc', r=0.03, m=0.6, side='lo')

# ---------------- left side (mirrored)
L = []
def lb(name, parent, head, tail, kind='seg', **kw): L.append(dict(name=name, parent=parent, head=[float(v) for v in head], tail=[float(v) for v in tail], kind=kind, **kw))
def lspec(name, parent, key, **kw):
    h, t, r, m = RIG['L'][key]; lb(name, parent, h, t, kind='loc', r=r, m=m, **kw)
E = FM['eyes']['L']; EC = np.array(E['center']); RG = np.array(E['lid_axis_right']); FW = np.array(E['lid_fwd']); UP = np.array(E['lid_up'])
lb('eye', 'head', EC, EC + 0.05 * np.array(E['gaze']), kind='rigid', xref=RG.tolist())
for nm, lid in (('eyelid_upper', 'Upper'), ('eyelid_lower', 'Lower')):
    ed = E['lids'][lid]['rest_edge_rad']; lb(nm, 'head', EC, EC + 0.05 * (FW * np.cos(ed) + UP * np.sin(ed)), kind='lid', xref=RG.tolist(), lid=lid)
lspec('brow', 'head', 'brow'); lspec('cheek', 'head', 'cheek'); lspec('nostril', 'head', 'nostril')
cx_, cy_, cz_ = MO['corner_x'] - 0.02, MO['corner_y'], MO['corner_z']
lb('lip_corner', 'head', (cx_, cy_, cz_), (cx_ + 0.01, cy_, cz_ + 0.02), kind='loc', r=0.03, m=0.6)
lb('lip_upper', 'head', (0.045, ly + 0.008, cz + 0.02), (0.048, ly + 0.008, cz + 0.04), kind='loc', r=0.028, m=0.6, side='up')
lb('lip_lower', 'jaw', (0.045, ly - 0.012, cz), (0.048, ly - 0.012, cz + 0.02), kind='loc', r=0.028, m=0.6, side='lo')
hp = RIG['L']['horn']; lb('horn_01', 'head', hp[0], hp[1]); lb('horn_02', 'horn_01_L', hp[1], hp[2]); lb('horn_03', 'horn_02_L', hp[2], hp[3])
lb('ear_frill', 'head', *RIG['L']['ear_frill'])
# front leg
lb('clavicle', spine[-1], *RIG['L']['clavicle']); lb('upperarm', 'clavicle_L', *RIG['L']['upperarm'])
lb('forearm', 'upperarm_L', *RIG['L']['forearm']); lb('hand', 'forearm_L', *RIG['L']['hand'])
lspec('shoulder_corrective', 'clavicle_L', 'shoulder_corrective')
def toes(kind_, tips, par0, base_y, base_z, frac, x0, claw):
    for i, tip in enumerate(tips):
        tip = np.array(tip); base = np.array([x0 + (tip[0] - x0) * frac, base_y, base_z])
        cb = tip + np.array(claw); pts = [base, lerp(base, cb, 0.45), lerp(base, cb, 0.78), cb]; par = par0
        for j in range(3): lb(f'toe_{kind_}_{i + 1}_{j + 1:02d}', par, pts[j], pts[j + 1]); par = f'toe_{kind_}_{i + 1}_{j + 1:02d}_L'
        lb(f'claw_{kind_}_{i + 1}', par, cb, tip)
tf = RIG['L']['toes_front']; toes('front', tf['tips'], 'hand_L', tf['base_y'], tf['base_z'], tf['frac'], tf['x0'], tf['claw'])
# hind leg
lspec('hip_corrective', 'pelvis', 'hip_corrective')
lb('thigh', 'pelvis', *RIG['L']['thigh']); lb('shin', 'thigh_L', *RIG['L']['shin']); lb('foot', 'shin_L', *RIG['L']['foot']); lb('ball', 'foot_L', *RIG['L']['ball'])
th = RIG['L']['toes_hind']; toes('hind', th['tips'], 'ball_L', th['base_y'], th['base_z'], th['frac'], th['x0'], th['claw'])
# wing: FINGERS fingers (1 = inner).  wrist = knuckle where the arm bone ends, tips = trailing-edge minima, notches = maxima between them
W = RIG['wing']; WR, EL, HB = W['wrist'], W['elbow'], W['hand_tail']
lb('wing_root', spine[-1], *W['root_bone'])
lb('wing_root_corrective', 'wing_root_L', *W['root_corr'][:2], kind='loc', r=W['root_corr'][2], m=W['root_corr'][3])
lb('wing_upperarm', 'wing_root_L', W['root'], EL)
lb('wing_forearm', 'wing_upperarm_L', EL, WR)
lb('wing_hand', 'wing_forearm_L', WR, HB)
assert len(W['fingers']) == FINGERS == len(W['notch']), 'wing_fingers in the species json must match the rig'
for i, pts in enumerate(W['fingers']):
    pts = [np.array(p) for p in pts]; pts[0] = np.array(HB); par = 'wing_hand_L'
    for j in range(3): lb(f'wing_finger_{i + 1}_{j + 1:02d}', par, pts[j], pts[j + 1], snap=True); par = f'wing_finger_{i + 1}_{j + 1:02d}_L'
for i, end in enumerate(W['notch']):
    a = np.array(EL) if i == 0 else np.array(HB); par = 'wing_forearm_L' if i == 0 else 'wing_hand_L'
    st, md, en = lerp(a, end, 0.30), lerp(a, end, 0.65), lerp(a, end, 0.97)
    lb(f'wing_membrane_{i + 1}_01', par, st, md); lb(f'wing_membrane_{i + 1}_02', f'wing_membrane_{i + 1}_01_L', md, en)


def mirror():
    out = []
    for side, sx in (('L', 1), ('R', -1)):
        Es = FM['eyes'][side]
        for b in L:
            q = json.loads(json.dumps(b)); q['name'] = b['name'] + '_' + side
            if q['parent'].endswith('_L'): q['parent'] = q['parent'][:-2] + '_' + side
            q['head'] = [sx * b['head'][0], b['head'][1], b['head'][2]]; q['tail'] = [sx * b['tail'][0], b['tail'][1], b['tail'][2]]
            if 'xref' in b: q['xref'] = Es['lid_axis_right']
            if side == 'R' and b['name'] in ('eye', 'eyelid_upper', 'eyelid_lower'):    # exact right-eye data, not a mirror
                c = np.array(Es['center']); q['head'] = c.tolist()
                if b['name'] == 'eye': q['tail'] = (c + 0.05 * np.array(Es['gaze'])).tolist()
                else:
                    ed = Es['lids']['Upper' if 'upper' in b['name'] else 'Lower']['rest_edge_rad']
                    q['tail'] = (c + 0.05 * (np.array(Es['lid_fwd']) * np.cos(ed) + np.array(Es['lid_up']) * np.sin(ed))).tolist()
            out.append(q)
    return out


if __name__ == '__main__':
    allb = B + mirror()
    names = [b['name'] for b in allb]; assert len(names) == len(set(names))
    for b in allb: assert b['parent'] is None or b['parent'] in names, b
    # snap inner wing-finger joints onto the finger ridge (centroid of nearby wing vertices)
    sn = RIG['wing_snap']; p = np.load(WORK / 'p.npy'); wm = (np.abs(p[:, 0]) > sn['xmin']) & (p[:, 2] < sn['zmax']) & (p[:, 1] < sn['ymax']); T = cKDTree(p[wm]); P = p[wm]
    for b in allb:
        if b.get('snap') and not b['name'].endswith(('_03_L', '_03_R')):
            idx = T.query_ball_point(b['tail'], sn['radius'])
            if idx:
                c = P[idx].mean(0).tolist(); b['tail'] = c
                for c2 in allb:
                    if c2['parent'] == b['name'] and c2.get('snap'): c2['head'] = c
    jdump(allb, WORK / 'skeleton.json'); jdump(allb, OUT / 'skeleton.json')
    print(len(allb), 'bones')
