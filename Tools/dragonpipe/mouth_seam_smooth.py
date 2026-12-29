"""Smooth the ragged free edges inside an open mouth (where the sculpted mouth wall was split between head and jaw). All LODs, in place.
usage: DRAGONPIPE_SPECIES=dragon_j_adult py mouth_seam_smooth.py <game.glb> cx,cy,cz hx,hy,hz [amount]"""
import sys, pathlib, numpy as np
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from glbskin import GlbRig
from mh_common import write, acc
from mouth import replace
p = sys.argv[1]; c, h = (np.array([float(x) for x in a.split(',')]) for a in sys.argv[2:4]); G = GlbRig(p); g = G.g; swap = {}; head, jaw = G.jnames.index('head'), G.jnames.index('jaw')
for me in g['meshes']:
    pr = me['primitives'][0]; at = pr['attributes']; P = acc(g, G.b, at['POSITION']).astype(float); F = acc(g, G.b, pr['indices']).reshape(-1, 3).astype(int); u, w = np.unique(np.round(P/1e-6).astype(np.int64), axis=0, return_inverse=True); w = w.ravel(); n = len(u); X = np.zeros((n, 3)); X[w] = P; f = w[F]
    J, W = acc(g, G.b, at['JOINTS_0']).astype(int), acc(g, G.b, at['WEIGHTS_0']); rigid = np.zeros(n, bool)      # teeth, tongue: one-bone parts keep their shape
    e = np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [0, 2]]], 1); ue, k = np.unique(e, axis=0, return_counts=True); lab = np.arange(n)
    while True:
        nl = lab.copy(); np.minimum.at(nl, ue[:, 0], lab[ue[:, 1]]); np.minimum.at(nl, ue[:, 1], lab[ue[:, 0]]); nl = nl[nl]
        if (nl == lab).all(): break
        lab = nl
    big = lab == np.bincount(lab).argmax(); b = ue[k == 1]; b = b[big[b].all(1) & (np.abs(X[b]-c) < h).all(2).all(1)]; on = np.zeros(n, bool); on[b] = True; deg = np.bincount(b.ravel(), minlength=n); free = deg == 2; Y = X.copy()
    for _ in range(max(2, int((int(sys.argv[4]) if len(sys.argv) > 4 else 60)*min(1, (free.sum()/110)**2)*(1 if len(F) > 30000 else .4)))):
        s = np.zeros((n, 3)); np.add.at(s, b[:, 0], Y[b[:, 1]]); np.add.at(s, b[:, 1], Y[b[:, 0]]); Y[free] = .5*Y[free]+.5*s[free]/2
    D = Y-X; fix = on.copy(); near = on.copy(); A = np.r_[ue, ue[:, ::-1]]
    for ring in range(3):      # carry the move into the wall behind the edge
        s = np.zeros((n, 3)); q = np.zeros(n); np.add.at(s, A[:, 0], D[A[:, 1]]); np.add.at(q, A[:, 0], 1); t = ~fix & big; D[t] = .6*(s/np.maximum(q, 1)[:, None])[t]
    swap[at['POSITION']] = (P+D[w]).astype(np.float32); print(me['name'], 'edge vertices', int(free.sum()), 'max move mm', round(float(np.linalg.norm(D, axis=1).max()*1000), 1))
write(p, g, replace(g, bytes(G.b), swap))
