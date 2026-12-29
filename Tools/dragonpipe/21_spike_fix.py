"""Spike fix (see body). Data-driven weight repair (from the Moon fix): measure edge stretch of the hero body over all clips, relax the skin weights only around
stretched edges (implicit diffusion, 12 hops), repeat.  Run after 12_weights + 15_clips, then rebuild: 16_build_gltf.py hero / game.
usage: py 20_relax_weights.py [iterations=4] [thr=2.0] [frames_per_clip=8] [hops=12] [tau=400] [min_edge_m=0.0005]
in/out: WORK/weights.npz (the first run keeps WORK/weights_orig.npz and always restarts from it), qa/relax_log.json.
The face region (CFG['face_box'] = [xabs_max, ymin, ymax, zmin]) is frozen: parts derived from the body (sockets, lips, teeth) keep their weights."""
import sys, time, json, numpy as np
from rig_core import *
from stretch_core import *
from wing_rule import *
IT = 0; THR = 2.0; NF = 8
HOPS = 12; TAU = 400.0; MINL = 0.0005
t0 = time.time()
CLN = ['idle', 'walk', 'run', 'sleep', 'roar', 'wing_flap_loop', 'takeoff', 'glide', 'land', 'eat_headshake', 'tail_wag', 'blink']
CL = np.load(WORK / 'clips.npz')
import shutil

WZ = dict(np.load(WORK / 'weights.npz'))
g, b = read(WORK / 'hero_face.glb'); nd = [n for n in g['nodes'] if n.get('name') == f'{NAME}_Body'][0]; pr = g['meshes'][nd['mesh']]['primitives'][0]
P = (acc(g, b, pr['attributes']['POSITION']).astype(np.float64) + np.array(nd.get('translation', [0, 0, 0]))); F = acc(g, b, pr['indices']).reshape(-1, 3).astype(np.int64)
wid = np.load(WORK / 'body_wid.npy'); NV = wid.max() + 1
first = np.zeros(NV, np.int64); first[wid[::-1]] = np.arange(len(wid))[::-1]
Q = P[first].astype(np.float32); J = WZ[f'{NAME}_Body__J'][first].astype(np.int64); W = WZ[f'{NAME}_Body__W'][first].astype(np.float32)
E = edge_list(F, wid); L0 = np.linalg.norm(Q[E[:, 0]] - Q[E[:, 1]], axis=1); ok = L0 > MINL; print('verts', NV, 'edges', len(E), 'measured', int(ok.sum()), f'{time.time()-t0:.0f}s', flush=True)
fb = CFG.get('face_box', [0.17, 0.0, 0.45, 0.60]); FACE = (Q[:, 2] > fb[3]) & (np.abs(Q[:, 0]) < fb[0]) & (Q[:, 1] > fb[1]) & (Q[:, 1] < fb[2])
Ek, L0k = E[ok], L0[ok].astype(np.float32); REST_inv = np.linalg.inv(REST)
frames = {c: [fk_skin(par, REST_inv, CL[c + '__t'][f], CL[c + '__r'][f]).astype(np.float32) for _, f in sample_frames(CL, [c], NF)] for c in CLN}

labF = np.load(WORK / 'labels.npy').astype(np.int64)[first]; HNm = headneck_mask(Q, labF, names, H, T)
"""
21_spike_fix: after 20_relax_weights, find isolated needle vertices (posed position far from the mean of its neighbours, beyond the rest offset,
in any clip frame) and replace their weights (+1 hop) by the neighbour average. usage: py 21_spike_fix.py [thr_m=0.02] [rounds=3]
"""
THRM = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0; RND = int(sys.argv[2]) if len(sys.argv) > 2 else 3; R_ = float(sys.argv[3]) if len(sys.argv) > 3 else 0.03
A = sp.coo_matrix((np.ones(2 * len(Ek)), (np.r_[Ek[:, 0], Ek[:, 1]], np.r_[Ek[:, 1], Ek[:, 0]])), shape=(NV, NV)).tocsr()
Ar = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
DEG = np.asarray(A.sum(1)).ravel(); off0 = np.where(DEG > 0, np.linalg.norm(Q - Ar @ Q, axis=1), 1e9)
CLS = ['sleep', 'wing_flap_loop', 'takeoff', 'roar']
for rd in range(RND):
    rr = np.zeros(len(Ek), np.float32)
    for c in CLS: rr = np.maximum(rr, max_edge_ratio(Q, J, W, Ek, L0k, frames[c]))
    bad_e = np.flatnonzero(rr > THRM); print('round', rd, 'edges >', THRM, 'x:', len(bad_e), 'max', float(rr.max()), flush=True)
    if not len(bad_e): break
    J, W, n = relax_weights_implicit(J, W, Ek, bad_e, NB, frozen=FACE, hops=40, tau=3000.0); J, W = zero_wing(J.astype(np.int64), W, HNm, names, labF); print('  relaxed verts', n, flush=True)
WZ[f'{NAME}_Body__J'] = J[wid].astype(np.uint16); WZ[f'{NAME}_Body__W'] = W[wid]
np.savez(WORK / 'weights.npz', **WZ); print('saved', f'{time.time()-t0:.0f}s')
