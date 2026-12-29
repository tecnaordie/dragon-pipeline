"""Data-driven weight repair (from the Moon fix): measure edge stretch of the hero body over all clips, relax the skin weights only around
stretched edges (implicit diffusion, 12 hops), repeat.  Run after 12_weights + 15_clips, then rebuild: 16_build_gltf.py hero / game.
usage: py 20_relax_weights.py [iterations=4] [thr=2.0] [frames_per_clip=8] [hops=12] [tau=400] [min_edge_m=0.0005]
in/out: WORK/weights.npz (the first run keeps WORK/weights_orig.npz and always restarts from it), qa/relax_log.json.
The face region (CFG['face_box'] = [xabs_max, ymin, ymax, zmin]) is frozen: parts derived from the body (sockets, lips, teeth) keep their weights."""
import sys, time, json, numpy as np
from rig_core import *
from stretch_core import *
from wing_rule import *
IT = int(sys.argv[1]) if len(sys.argv) > 1 else 4; THR = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0; NF = int(sys.argv[3]) if len(sys.argv) > 3 else 8
HOPS = int(sys.argv[4]) if len(sys.argv) > 4 else 12; TAU = float(sys.argv[5]) if len(sys.argv) > 5 else 400.0; MINL = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0005
t0 = time.time()
CLN = ['idle', 'walk', 'run', 'sleep', 'roar', 'wing_flap_loop', 'takeoff', 'glide', 'land', 'eat_headshake', 'tail_wag', 'blink']
CL = np.load(WORK / 'clips.npz')
import shutil
if not (WORK / 'weights_orig.npz').exists(): shutil.copy(WORK / 'weights.npz', WORK / 'weights_orig.npz')
WZ = dict(np.load(WORK / 'weights_orig.npz'))
g, b = read(WORK / 'hero_face.glb'); nd = [n for n in g['nodes'] if n.get('name') == f'{NAME}_Body'][0]; pr = g['meshes'][nd['mesh']]['primitives'][0]
P = (acc(g, b, pr['attributes']['POSITION']).astype(np.float64) + np.array(nd.get('translation', [0, 0, 0]))); F = acc(g, b, pr['indices']).reshape(-1, 3).astype(np.int64)
wid = np.load(WORK / 'body_wid.npy'); NV = wid.max() + 1
first = np.zeros(NV, np.int64); first[wid[::-1]] = np.arange(len(wid))[::-1]
Q = P[first].astype(np.float32); J = WZ[f'{NAME}_Body__J'][first].astype(np.int64); W = WZ[f'{NAME}_Body__W'][first].astype(np.float32)
E = edge_list(F, wid); L0 = np.linalg.norm(Q[E[:, 0]] - Q[E[:, 1]], axis=1); ok = L0 > MINL; print('verts', NV, 'edges', len(E), 'measured', int(ok.sum()), f'{time.time()-t0:.0f}s', flush=True)
fb = CFG.get('face_box', [0.17, 0.0, 0.45, 0.60]); FACE = (Q[:, 2] > fb[3]) & (np.abs(Q[:, 0]) < fb[0]) & (Q[:, 1] > fb[1]) & (Q[:, 1] < fb[2])
Ek, L0k = E[ok], L0[ok].astype(np.float32); REST_inv = np.linalg.inv(REST)
frames = {c: [fk_skin(par, REST_inv, CL[c + '__t'][f], CL[c + '__r'][f]).astype(np.float32) for _, f in sample_frames(CL, [c], NF)] for c in CLN}
log = []
labF = np.load(WORK / 'labels.npy').astype(np.int64)[first]; HNm = headneck_mask(Q, labF, names, H, T)   # wing rule: re-applied after every relax step
def measure(J, W):
    per = {}; any_bad = np.zeros(len(Ek), bool)
    for c in CLN:
        r = max_edge_ratio(Q, J, W, Ek, L0k, frames[c]); per[c] = (100 * float((r > 3).mean()), float(r.max()), 100 * float((r > 2).mean())); any_bad |= r > THR
    return per, any_bad
for it in range(IT + 1):
    per, bad = measure(J, W); print(f'iter {it} {time.time()-t0:.0f}s offenders(>{THR}x any clip) {int(bad.sum())}', flush=True)
    for c, (p3, mx, p2) in per.items(): print(f'   {c:15s} >3x {p3:7.4f}%  >2x {p2:7.4f}%  max {mx:7.2f}')
    log.append({c: dict(pct_gt3=v[0], max=v[1], pct_gt2=v[2]) for c, v in per.items()})
    if it == IT or all(v[0] < 0.05 and v[1] < 4 for v in per.values()): break
    J, W, n = relax_weights_implicit(J, W, Ek, np.flatnonzero(bad), NB, frozen=FACE, hops=HOPS, tau=TAU); J, W = zero_wing(J.astype(np.int64), W, HNm, names, labF); print('   relaxed verts', n, flush=True)
WZ[f'{NAME}_Body__J'] = J[wid].astype(np.uint16); WZ[f'{NAME}_Body__W'] = W[wid]
np.savez(WORK / 'weights.npz', **WZ); jdump(log, QA / 'relax_log.json'); print('saved', f'{time.time()-t0:.0f}s')
