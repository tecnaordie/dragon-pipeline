"""Pose test: FK/IK + linear blend skinning on the hero (same maths as the glTF skin), stretch / tear report,
posed GLBs rendered in Blender (Eevee).  usage: python 14_pose_test.py [pose names...]"""
import sys, json, subprocess, numpy as np
from poses import *
from scipy.spatial import cKDTree

POSES = {
    'rest': {},
    'tpose': both_wings(upper=(1, 0.05, 0), fore=(1, 0, -0.05), hand=(1, 0, -0.1), fingers=[(0.35, 0, -0.94), (0.75, 0, -0.66), (1, 0, -0.3)]),
    'wings_open': both_wings(upper=(0.85, 0.5, -0.15), fore=(1, 0.15, -0.25), hand=(1, 0, -0.3), fingers=[(0.25, -0.92, -0.2), (0.75, -0.55, -0.35), (1, -0.05, -0.35)]),
    'wings_folded': both_wings(upper=(0.3, 0.15, -0.94), fore=(0.15, 0.3, 0.94), hand=(0.15, 0.0, -1), fingers=[(0.12, -0.55, -0.83), (0.13, -0.35, -0.93), (0.12, -0.1, -0.99)]),
    'neck_left90': merge({'spine_01': {'w': [(Y, 6)]}, 'spine_02': {'w': [(Y, 8)]}, 'spine_03': {'w': [(Y, 8)]}}, chain_rot(NECK, Y, 50, [0.6, 0.8, 1, 1.2, 1.3, 1.3]), {'head': {'w': [(Y, 18)]}}, plant_legs()),
    'neck_right90': merge({'spine_01': {'w': [(Y, -6)]}, 'spine_02': {'w': [(Y, -8)]}, 'spine_03': {'w': [(Y, -8)]}}, chain_rot(NECK, Y, -50, [0.6, 0.8, 1, 1.2, 1.3, 1.3]), {'head': {'w': [(Y, -18)]}}, plant_legs()),
    'tail_curl': merge(chain_rot(TAIL, Y, 200, np.linspace(0.6, 1.4, 14)), chain_rot(TAIL[:4], X, -12)),
    'sit': merge({'pelvis': {'w': [(X, -22)], 'move': (0, -0.10, -0.02)}}, chain_rot(NECK, X, 12), {'head': {'w': [(X, 8)]}},
                 chain_rot(TAIL[:5], X, 20), plant_legs()),
    'roar': merge({'spine_03': {'w': [(X, -6)]}}, chain_rot(NECK, X, -18), {'head': {'w': [(X, -4)]}}, jaw_open(30),
                  chain_rot(['tongue_01', 'tongue_02', 'tongue_03', 'tongue_04'], X, -14, [0.4, 1, 1.2, 1.4]),
                  both_wings(upper=(0.8, 0.55, -0.2), fore=(1, 0.25, -0.2), hand=(1, 0.05, -0.3), fingers=[(0.3, -0.9, -0.3), (0.75, -0.5, -0.4), (1, 0, -0.35)]),
                  chain_rot(TAIL[:6], X, -10)),
    'blink': lids(1, 1),
}
VIEWS = {  # camera directions per pose (glTF world, the asset is placed with the root at the origin)
    'rest': [('34', (0.7, 0.35, 1))], 'tpose': [('front', (0, 0.1, 1)), ('top', (0, 1, 0.001)), ('34', (0.7, 0.35, 1))],
    'wings_open': [('front', (0, 0.1, 1)), ('34', (0.7, 0.35, 1)), ('back34', (-0.6, 0.4, -1))],
    'wings_folded': [('34', (0.7, 0.35, 1)), ('side', (1, 0.1, 0)), ('back34', (-0.6, 0.5, -1))],
    'neck_left90': [('34', (0.7, 0.35, 1)), ('top', (0, 1, 0.001)), ('front', (0, 0.1, 1))],
    'neck_right90': [('34', (-0.7, 0.35, 1)), ('top', (0, 1, 0.001)), ('front', (0, 0.1, 1))],
    'tail_curl': [('top', (0, 1, 0.001)), ('back34', (-0.6, 0.5, -1))], 'sit': [('side', (1, 0.05, 0)), ('34', (0.7, 0.3, 1)), ('front', (0, 0.1, 1))],
    'roar': [('34', (0.7, 0.2, 1)), ('head', (0.35, 0.15, 1)), ('headside', (1, 0.05, 0.05)), ('headlow', (0.1, -0.35, 1)), ('headfront', (0, 0.0, 1)), ('side', (1, 0.05, 0))], 'blink': [('head', (0.2, 0.1, 1))]}

g0, b0 = read(WORK / 'hero_face.glb'); WZ = np.load(WORK / 'weights.npz')
MESH = {}
for nd in g0['nodes']:
    if 'mesh' not in nd: continue
    pr = g0['meshes'][nd['mesh']]['primitives'][0]
    P = acc(g0, b0, pr['attributes']['POSITION'])[:, :3].astype(np.float64) + np.array(nd.get('translation', [0, 0, 0]))
    MESH[nd['name']] = dict(P=P, N=acc(g0, b0, pr['attributes']['NORMAL']).astype(np.float64), J=WZ[nd['name'] + '__J'].astype(np.int64), W=WZ[nd['name'] + '__W'], prim=pr, node=nd)
BODY = MESH[f'{NAME}_Body']; BF = acc(g0, b0, BODY['prim']['indices']).reshape(-1, 3).astype(np.int64)
LAB = np.load(WORK / 'labels.npy')
bt = cKDTree(BODY['P'])
PAIRS = {}
for n in [m_ for m_ in ('Eye_socket_L', 'Eye_socket_R', 'Mouth_Interior_Lining') if m_ in MESH]:
    k = 240 if 'socket' in n else 200; d, i = bt.query(MESH[n]['P'][:k]); PAIRS[n] = (np.arange(k), i, d)


def area(v): return np.linalg.norm(np.cross(v[BF[:, 1]] - v[BF[:, 0]], v[BF[:, 2]] - v[BF[:, 0]]), axis=1)
A0 = area(BODY['P']); OKF = A0 > 1e-11


def evaluate(name, pose, write_glb=True):
    Wp = solve(pose); S = skin_mats(Wp); posed = {}
    for n, m in MESH.items(): posed[n] = lbs(m['P'], m['J'], m['W'], S, m['N'])
    q = posed[f'{NAME}_Body'][0].astype(np.float64); r = area(q) / np.maximum(A0, 1e-14)
    rep = {'pose': name}
    for key, sel in (('stretched_x3', OKF & (r > 3)), ('collapsed_0.15', OKF & (r < 0.15)), ('stretched_x2', OKF & (r > 2)), ('collapsed_0.33', OKF & (r < 1 / 3))):
        f = np.flatnonzero(sel); bc = np.bincount(LAB[BF[f, 0]], minlength=NB)
        rep[key] = dict(faces=int(len(f)), pct=round(100 * len(f) / OKF.sum(), 4), top=[(names[i], int(bc[i])) for i in np.argsort(-bc)[:5] if bc[i]])
    tear = {}
    for n, (ia, ib, d0) in PAIRS.items():
        gap = np.linalg.norm(posed[n][0][ia] - q[ib], axis=1) - d0; tear[n] = round(float(np.abs(gap).max() * 1000), 3)
    rep['rim_gap_change_mm'] = tear
    # foot contact: lowest body point relative to the ground (world y = 0)
    rep['lowest_y_mm'] = round(float((q[:, 1] + OFFSET[1]).min() * 1000), 1)
    if write_glb:
        g = json.loads(json.dumps(g0)); data = bytearray(b0)
        for nd in g['nodes']:
            if 'mesh' not in nd: continue
            n = nd['name']; pr = g['meshes'][nd['mesh']]['primitives'][0]; pq, pn = posed[n]
            nd.pop('translation', None)
            pr['attributes']['POSITION'] = add_acc(g, data, (pq + OFFSET).astype(np.float32), 5126, 'VEC3', True)
            pr['attributes']['NORMAL'] = add_acc(g, data, pn.astype(np.float32), 5126, 'VEC3')
        write(WORK / 'posed' / f'{name}.glb', g, data)
    return rep


if __name__ == '__main__':
    sel = sys.argv[1:] or list(POSES)
    (WORK / 'posed').mkdir(exist_ok=True); out_dir = QA / 'poses'; out_dir.mkdir(exist_ok=True)
    reps = []; batches = []
    for n in sel:
        rep = evaluate(n, POSES[n]); reps.append(rep); print(json.dumps(rep), flush=True)
        vs = []
        for vn, d in VIEWS[n]:
            if vn.startswith('head'):
                Wp = solve(POSES[n]); hc = Wp[NI['head']][:3, 3] + OFFSET + Wp[NI['head']][:3, :3] @ np.array([0, 0.18, 0.12])
                vs.append(dict(name=f'{n}_{vn}', target=(hc if vn != 'headfront' else Wp[NI['jaw']][:3, 3] + OFFSET + Wp[NI['head']][:3, :3] @ np.array([0, -0.02, 0.15])).tolist(), dir=list(d), ortho=0.75 if vn != 'headfront' else 0.3, res=[900, 900]))
            else:
                vs.append(dict(name=f'{n}_{vn}', target=[0, 0.68, -0.15], dir=list(d), ortho=2.4, res=[900, 900]))
        batches.append(dict(glb=str(WORK / 'posed' / f'{n}.glb'), views=vs))
    old = json.loads((QA / 'pose_report.json').read_text()) if (QA / 'pose_report.json').exists() else []
    old = [r for r in old if r['pose'] not in sel] + reps; jdump(old, QA / 'pose_report.json')
    job = dict(out_dir=str(out_dir), engine='EEVEE', batches=batches); (WORK / 'posed' / 'job.json').write_text(json.dumps(job))
    r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python', str(SCRIPTS / 'bl_render.py'), '--', str(WORK / 'posed' / 'job.json')], capture_output=True, text=True)
    print([l for l in r.stdout.splitlines() if 'wrote' in l or 'Error' in l][-30:])
    for n in sel: (WORK / 'posed' / f'{n}.glb').unlink(missing_ok=True)
