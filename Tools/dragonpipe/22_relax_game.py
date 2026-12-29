"""Relax skin weights of the game meshes (proxy, lod1..3) around stretched edges. Cheap (67k verts), runs on every LOD.
Flow: 16_build_gltf.py game (writes WORK/game_<k>.npz) -> 22_relax_game.py -> 16_build_gltf.py game (picks WORK/game_relaxed_<k>.npz).
Seam duplicates (UV splits) are welded by position so they keep identical weights.
usage: py 22_relax_game.py [iterations=8] [thr=2.0] [frames_per_clip=10] [hops=10] [tau=60]"""
import sys, time, numpy as np
from rig_core import *
from stretch_core import *
IT = int(sys.argv[1]) if len(sys.argv) > 1 else 8; THR = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0; NF = int(sys.argv[3]) if len(sys.argv) > 3 else 10
HOPS = int(sys.argv[4]) if len(sys.argv) > 4 else 10; TAU = float(sys.argv[5]) if len(sys.argv) > 5 else 60.0
CLN = ['idle', 'walk', 'run', 'sleep', 'roar', 'wing_flap_loop', 'takeoff', 'glide', 'land', 'eat_headshake', 'tail_wag', 'blink']
CL = np.load(WORK / 'clips.npz'); RI = np.linalg.inv(REST)
frames = {c: [fk_skin(par, RI, CL[c + '__t'][f], CL[c + '__r'][f]).astype(np.float32) for _, f in sample_frames(CL, [c], NF)] for c in CLN}
fb = CFG.get('face_box', [0.17, 0.0, 0.45, 0.60])
for k in ('proxy', 'lod1', 'lod2', 'lod3'):
    t0 = time.time(); d = np.load(WORK / f'game_{k}.npz'); P, J0, W0, F = d['P'], d['J'].astype(np.int64), d['W'].astype(np.float32), d['F']
    key = np.round(P * 1e5).astype(np.int64); _, first, wid = np.unique(key, axis=0, return_index=True, return_inverse=True); wid = wid.ravel()
    Q = P[first].astype(np.float32); J = J0[first]; W = W0[first]; E = edge_list(F, wid)
    L0 = np.linalg.norm(Q[E[:, 0]] - Q[E[:, 1]], axis=1); ok = L0 > 1e-4; Ek, L0k = E[ok], L0[ok].astype(np.float32)
    FACE = (Q[:, 2] > fb[3]) & (np.abs(Q[:, 0]) < fb[0]) & (Q[:, 1] > fb[1]) & (Q[:, 1] < fb[2])
    log = []; best = (1e18, J, W)
    for it in range(IT + 1):
        worst = np.zeros(len(Ek), np.float32); p3 = {}
        for c in CLN:
            r = max_edge_ratio(Q, J, W, Ek, L0k, frames[c]); p3[c] = (round(100 * float((r > 3).mean()), 3), round(float(r.max()), 1)); worst = np.maximum(worst, r)
        bad = worst > THR; log.append(p3); score = float((worst > 3).sum()) + 0.01 * float(worst.max())
        if score < best[0]: best = (score, J.copy(), W.copy())      # relaxation is not monotonic on coarse meshes: keep the best iteration (iteration 0 = the plain transfer)
        print(k, 'iter', it, 'offenders', int(bad.sum()), 'flap', p3['wing_flap_loop'], 'run', p3['run'], 'land', p3['land'], f'{time.time()-t0:.0f}s', flush=True)
        if it == IT or not bad.any(): break
        J, W, n = relax_weights_implicit(J, W, Ek, np.flatnonzero(bad), NB, frozen=FACE, hops=HOPS, tau=TAU)
    J, W = best[1], best[2]; print(k, 'kept best score', round(best[0], 1))
    np.savez(WORK / f'game_relaxed_{k}.npz', P=P, J=J[wid].astype(np.uint16), W=W[wid]); jdump(log, QA / f'relax_game_{k}.json')
