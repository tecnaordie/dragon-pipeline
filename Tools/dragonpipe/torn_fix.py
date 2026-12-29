"""Smooth skin weights round the last few torn edges of the rigposes poses (proxy only). usage: DRAGONPIPE_SPECIES=dragon_j_adult py torn_fix.py <game.glb>  (in place)"""
import sys, pathlib, numpy as np
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from rigposes import GlbRig, Poser, skin, stretch
from mh_common import write, acc
from mouth import replace

p = sys.argv[1]
for it in range(6):
    G = GlbRig(p); g = G.g; name = next(k for k in G.meshes if k.endswith('_Proxy')); m = G.meshes[name]; P, F, J, W = (m[k] for k in 'PFJW'); poses = Poser(G).poses(); e = np.unique(np.sort(np.r_[F[:, :2], F[:, 1:], F[:, ::2]], 1), axis=0)
    L = np.linalg.norm(P[e[:, 0]]-P[e[:, 1]], axis=1); size = np.ptp(P, axis=0).max(); bad = np.zeros(len(e), bool)
    for S in poses.values(): Q = skin(m, S@G.ibm); l = np.linalg.norm(Q[e[:, 0]]-Q[e[:, 1]], axis=1); bad |= (l > 3*L) & (l-L > .004*size)
    print(it, 'torn edges', int(bad.sum()), {k: v['edges'] for k, v in stretch(G, m, poses).items() if v['edges']})
    if not bad.any(): break
    assert bad.sum() < 60, 'too many: not a local defect'
    # weld by position so both sides of a uv seam get the same weights
    _, w = np.unique(np.round(P/1e-5).astype(np.int64), axis=0, return_inverse=True); w = w.ravel(); n = w.max()+1; ew = w[e]
    D = np.zeros((n, len(G.jnames))); np.add.at(D, (w[:, None], J), W); D /= D.sum(1, keepdims=True); X = D.copy(); sel = np.zeros(n, bool)
    for a, b in ew[bad]: X[a], X[b] = .75*D[a]+.25*D[b], .75*D[b]+.25*D[a]; sel[[a, b]] = True      # pull the two ends together; smoothing the patch around them tears its border
    k = np.flatnonzero(sel[w]); X = X[w[k]]; o = np.argsort(-X, 1)[:, :4]; v = np.take_along_axis(X, o, 1); v /= v.sum(1, keepdims=True); J[k] = o; W[k] = v
    at = g['meshes'][g['nodes'][m['node']]['mesh']]['primitives'][0]['attributes']
    J0, W0 = acc(g, G.b, at['JOINTS_0']), acc(g, G.b, at['WEIGHTS_0']); assert W0.dtype == np.float32
    write(p, g, replace(g, bytes(G.b), {at['JOINTS_0']: J.astype(J0.dtype), at['WEIGHTS_0']: W.astype(np.float32)}))
