"""Shards of skin between chest and front legs (and belly and thighs): neighbours that follow different bones are pulled into spikes when the legs fold.
Finds the edges that stretch most over the resting and running clips and spreads the weights around them smoothly over the surface. Weights only, all LODs, wings and paws untouched.
usage: py stretch_relax.py <in.glb> <out.glb>      prints edges stretched over the limit before and after"""
import sys, numpy as np
from scipy.sparse import coo_matrix, diags
from gfix import Edit, weld
from soft import Poser, skin
KEEP = ('wing', 'finger', 'mem', 'foot', 'ball', 'toe', 'claw', 'hand', 'head', 'jaw', 'neck', 'eye', 'lid', 'tail'); LIM = 1.8
POSES = [('lie', 1.), ('sleep', 1.), ('sit', 1.), ('sit_down', 1.), ('lie_down', 1.), ('run', .1), ('run', .3), ('walk', .3), ('walk', .7), ('glide', 0.)]


def relax(E, m, S, rounds=8):
    P = m['P']; w = weld(P); n = w.max()+1; Q = np.zeros((n, 3)); Q[w] = P; nb = len(E.G.jnames); A = np.zeros((len(P), nb)); np.add.at(A, (np.arange(len(P))[:, None], m['J']), m['W']); W = np.zeros((n, nb)); np.add.at(W, w, A); W /= W.sum(1, keepdims=True); W0 = W.copy()
    k = np.array([b.startswith(KEEP) for b in E.G.jnames]); z0, z1 = E.H[E.ix['thigh_L'], 2], E.H[E.ix['upperarm_L'], 2]; d = z1-z0; ok = (W[:, k].sum(1) < .05) & (Q[:, 2] > z0-.3*d) & (Q[:, 2] < z1+.5*d) & (Q[:, 1] < E.H[E.ix['spine_02'], 1])
    F = w[m['F']]; e = np.unique(np.sort(np.r_[F[:, :2], F[:, 1:], F[:, ::2]], 1), axis=0); e = e[e[:, 0] != e[:, 1]]; L = np.linalg.norm(Q[e[:, 0]]-Q[e[:, 1]], axis=1); size = np.ptp(P, 0).max(); v = 1/(L+1e-4); K = coo_matrix((np.r_[v, v], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); K = diags(1/(np.asarray(K.sum(1)).ravel()+1e-9)) @ K; h = np.c_[Q, np.ones(n)]; use = ok[e].all(1)
    def excess(W):
        x = np.zeros(len(e))
        for M in S: q = np.einsum('nb,bij,nj->ni', W, M[:, :3], h, optimize=True); x = np.maximum(x, np.linalg.norm(q[e[:, 0]]-q[e[:, 1]], axis=1)-LIM*L)
        return np.where(use, x, 0)
    x = excess(W); a = (int((x > .01*size).sum()), float(x.max()/size)); best = (x.clip(0).sum(), W)
    for _ in range(rounds):
        b = np.zeros(n); b[e[x > .003*size].ravel()] = 1
        if not b.any(): break
        for _ in range(4): b = np.maximum(b, .8*np.minimum(1, (K @ b)*3))                      # soft area around the bad edges
        b = (b*ok)[:, None]
        for _ in range(12): W = W*(1-.7*b)+.7*b*(K @ W)
        x = excess(W); s = x.clip(0).sum()
        if s < best[0]: best = (s, W)
    W = best[1]; x = excess(W); t = W[w]; J = np.argsort(-t, 1)[:, :4]; V = np.take_along_axis(t, J, 1); ch = np.abs(W-W0).max(1)[w] > 1e-4; m['J'][ch] = J[ch]; m['W'][ch] = (V/V.sum(1, keepdims=True))[ch]
    return a, (int((x > .01*size).sum()), float(x.max()/size)), int(ch.sum())


if __name__ == '__main__':
    E = Edit(sys.argv[1]); p = Poser(E.G); S = [p.clip(c, t) @ E.G.ibm for c, t in POSES if c in E.G.anims]
    r = {k.rsplit('_', 1)[-1]: relax(E, m, S) for k, m in E.mesh.items()}; E.save(sys.argv[2]); print(sys.argv[1].split('/')[-1][:-4], '(stretched edges, worst) before, after, vertices:', r); assert all(v[1][0] <= v[0][0] for v in r.values())
