"""Geometric pruning of skin influences (generic: only needs skeleton.json + the body weights).
Root cause it fixes: long geodesic diffusion leaked distant bones (wing upperarm/forearm on the back of the head/neck) into 4-way even blends;
neighbouring vertices then kept different top-4 sets and the far bone's big motion tore the edge (50-200x in sleep).
Rule: influence of bone b on vertex v is faded out when seg_dist(v,b) > K*dmin(v) + MARGIN (dmin = nearest seg bone). Smooth fade width FADE.
usage: py 21_prune_weights.py [K=1.6] [MARGIN=0.03] [FADE=0.02]   in: WORK/weights_orig.npz  out: WORK/weights.npz (reads WORK/weights_orig.npz, made on first run)"""
import sys, time, numpy as np
from rig_core import *
from stretch_core import top4
import scipy.sparse as sp
K = float(sys.argv[1]) if len(sys.argv) > 1 else 1.6; MARGIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03; FADE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
import shutil
if not (WORK / 'weights_orig.npz').exists(): shutil.copy(WORK / 'weights.npz', WORK / 'weights_orig.npz')
t0 = time.time(); WZ = dict(np.load(WORK / 'weights_orig.npz'))     # always start from the 12_weights output
g, b = read(WORK / 'hero_face.glb'); nd = [n for n in g['nodes'] if n.get('name') == f'{NAME}_Body'][0]; pr = g['meshes'][nd['mesh']]['primitives'][0]
P = (acc(g, b, pr['attributes']['POSITION']).astype(np.float64) + np.array(nd.get('translation', [0, 0, 0]))).astype(np.float32)
J = WZ[f'{NAME}_Body__J'].astype(np.int64); W = WZ[f'{NAME}_Body__W'].astype(np.float32); NV = len(P)
kinds = [bn['kind'] for bn in BONES]; seg_ids = [i for i in range(NB) if kinds[i] == 'seg' and not names[i].startswith('tongue')]
def segdist(Pp, i):
    a, c = H[i].astype(np.float32), T[i].astype(np.float32); ab = c - a; t = np.clip(((Pp - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(Pp - (a + t[:, None] * ab), axis=1)
dmin = np.full(NV, 9.0, np.float32)
for i in seg_ids: dmin = np.minimum(dmin, segdist(P, i))
print('dmin done', f'{time.time()-t0:.0f}s', 'median mm', float(np.median(dmin)) * 1000, flush=True)
lim = K * dmin + MARGIN; D = np.zeros((NV, 4), np.float32)
for i in np.unique(J):
    if kinds[i] != 'seg' or names[i].startswith('tongue') or names[i] == 'jaw': D[J == i] = -1; continue      # loc/lid/jaw: keep
    rows = np.flatnonzero((J == i).any(1)); d = segdist(P[rows], i)
    for k in range(4):
        mk = J[rows, k] == i; D[rows[mk], k] = d[mk]
fade = np.where(D < 0, 1.0, np.clip((lim[:, None] - D) / FADE + 0.5, 0, 1)).astype(np.float32)
fb = CFG.get('face_box', [0.17, 0.0, 0.45, 0.60]); FACE = (P[:, 2] > fb[3]) & (np.abs(P[:, 0]) < fb[0]) & (P[:, 1] > fb[1]) & (P[:, 1] < fb[2])     # face parts copy these weights: untouched
fade[FACE] = 1.0
W2 = W * fade; dead = W2.sum(1) < 0.2 * np.maximum(W.sum(1), 1e-9); W2[dead] = W[dead]; lost = 1 - W2.sum(1) / np.maximum(W.sum(1), 1e-9)
print('verts losing >5% weight', int((lost > 0.05).sum()), 'of', NV, ' any pruned', int((fade < 0.999).any(1).sum()), flush=True)
W2 /= np.maximum(W2.sum(1, keepdims=True), 1e-9)
bad = W2.sum(1) < 0.5
print('degenerate', int(bad.sum()))
WZ[f'{NAME}_Body__J'] = J.astype(np.uint16); WZ[f'{NAME}_Body__W'] = W2
np.savez(WORK / 'weights.npz', **WZ); print('saved', f'{time.time()-t0:.0f}s')

