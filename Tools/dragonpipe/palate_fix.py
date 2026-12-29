"""DragonG hatchling: the back edge of the sculpted palate followed the jaw and hung down as a ragged strip. Keep it on the head and trim the edge smooth.
usage: DRAGONPIPE_SPECIES=dragon_j_adult py palate_fix.py <game.glb> x_half z_max y_min y_max  (rest-pose box, in place, all LODs)"""
import sys, pathlib, numpy as np
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from glbskin import GlbRig
from mh_common import write, acc
from mouth import replace
p = sys.argv[1]; xh, zm, y0, y1 = map(float, sys.argv[2:6]); G = GlbRig(p); g = G.g; swap = {}; head = G.jnames.index('head')
for me in g['meshes']:
    at = me['primitives'][0]['attributes']; P = acc(g, G.b, at['POSITION']).astype(float); J = acc(g, G.b, at['JOINTS_0']).copy(); W = acc(g, G.b, at['WEIGHTS_0']).copy(); F = acc(g, G.b, me['primitives'][0]['indices']).reshape(-1, 3).astype(int)
    u, w = np.unique(np.round(P/1e-6).astype(np.int64), axis=0, return_inverse=True); w = w.ravel(); n = len(u); X = np.zeros((n, 3)); X[w] = P; f = w[F]; e = np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [0, 2]]], 1); ue, k = np.unique(e, axis=0, return_counts=True); lab = np.arange(n)
    while True:
        nl = lab.copy(); np.minimum.at(nl, ue[:, 0], lab[ue[:, 1]]); np.minimum.at(nl, ue[:, 1], lab[ue[:, 0]]); nl = nl[nl]
        if (nl == lab).all(): break
        lab = nl
    big = lab == np.bincount(lab).argmax(); xx = np.clip((xh-abs(X[:, 0]))/.02, 0, 1); on = big & (X[:, 2] < zm) & (X[:, 2] > zm-.13) & (X[:, 1] > y0) & (X[:, 1] < y1); a = np.where(on, xx, 0)[w]; k = a > 0
    M = np.zeros((k.sum(), len(G.jnames))); np.add.at(M, (np.arange(k.sum())[:, None], J[k]), W[k]); M *= (1-a[k])[:, None]; M[:, head] += a[k]; o = np.argsort(-M, 1)[:, :4]; v = np.take_along_axis(M, o, 1); J[k] = o; W[k] = v/v.sum(1, keepdims=True); swap[at['JOINTS_0']] = J; swap[at['WEIGHTS_0']] = W; print(me['name'], 'vertices to head', int(k.sum()))
write(p, g, replace(g, bytes(G.b), swap))
