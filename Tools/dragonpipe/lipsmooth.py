"""Two small Proxy repairs of a finished game GLB; run lod_rebuild.py afterwards.
 lip: evens out a jagged lower-lip rim (visible only when the mouth opens): the strip of jaw vertices that touches the upper lip in rest is relaxed (Taubin steps, so the lip does not shrink back)
 eye: skin triangles around the eye that sample a wrong colour (odd=red mouth, blue iris, dark) take the uv of the nearest good neighbour (not lower than .95 eye radius: the mouth roof is there)
usage: py lipsmooth.py <in.glb> <out.glb> [iterations=20] [band=.018] [odd=red|blue|dark|no] [near=0: only farther than near*eye radius]"""
import sys, numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from gfix import *


def lip(E, m, it, band):
    w = weld(m['P']); n = w.max()+1; X = np.zeros((n, 3)); X[w] = m['P']; low = np.array([q.startswith(('jaw', 'lip_lower')) for q in E.G.jnames]); up = np.array([q.startswith(('head', 'lip_upper')) for q in E.G.jnames])
    a, b = [np.bincount(w, (m['W']*g[m['J']]).sum(1), n)/np.bincount(w, minlength=n) for g in (low, up)]; zc = min(E.H[E.ix['lip_corner_'+q], 2] for q in 'LR'); f = w[m['F']]; e = np.unique(np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]], 1), axis=0); e = e[e[:, 0] != e[:, 1]]
    A = coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1); u = np.flatnonzero((b > .6) & (X[:, 2] > zc)); v = np.flatnonzero((a > .6) & (X[:, 2] > zc+.01*E.size))
    sh = shells(w, m['F']); c = np.bincount(sh)[sh]; big = np.zeros(n, bool); big[w[c > 400]] = True; v = v[big[v]]                 # teeth are small shells: they would shrink
    d = cKDTree(X[u]).query(X[v])[0]; k = np.zeros(n); k[v] = np.clip(2*(1-d/(band*E.size)), 0, 1); Y = X.copy()
    for i in range(2*it): Y += (-.52 if i % 2 else .5)*k[:, None]*(A @ Y/deg[:, None]-Y)
    D = Y-X; l = np.linalg.norm(D, axis=1); Y = X+D*np.minimum(1, .012*E.size/np.maximum(l, 1e-9))[:, None]
    m['P'] = Y[w]; print('lip vertices', int((k > 0).sum()), 'largest move mm', round(float(np.linalg.norm(Y-X, axis=1).max()*1000), 1))


def eye(E, m, odd='red', near=0.):
    T = E.maps['basecolor'].astype(int); S = len(T); no = [i for i, n in enumerate(E.G.jnames) if n.startswith(('eye', 'jaw', 'lip', 'tongue'))]
    for q in 'LR':
        dom = E.dom(m); skin_ = ~np.isin(dom, no); c = m['P'][m['F']].mean(1)
        o, r = ball(E, m, q); l = np.linalg.norm(c-o, axis=1); f = np.flatnonzero((l < 1.7*r) & (l > near*r) & (c[:, 1] > o[1]-.95*r) & skin_[m['F']].all(1)); g = np.random.default_rng(0).dirichlet((1, 1, 1), 12); t = np.clip((np.einsum('kj,njd->nkd', g, m['uv'][m['F'][f]])*S).astype(int), 0, S-1); C = T[t[..., 1], t[..., 0]]; x, lo, share = {'red': (C[..., 0]-C[..., 1], 15, .1), 'blue': (C[..., 2]-C[..., 0], 55, .1), 'dark': (60-C.max(2), 0, .25)}[odd]; bad = (x > lo).mean(1) > share; good = (x < lo-15).all(1)
        if not bad.any(): continue
        j = f[good][cKDTree(c[f[good]]).query(c[f[bad]])[1]]; v = m['F'][f[bad]].ravel(); n = len(m['P'])
        for k in ('P', 'N', 'J', 'W'): m[k] = np.r_[m[k], m[k][v]]
        m['uv'] = np.r_[m['uv'], np.repeat(m['uv'][m['F'][j]].mean(1), 3, 0)]; m['F'][f[bad]] = np.arange(len(v)).reshape(-1, 3)+n; print(q, 'recoloured', int(bad.sum()))


if __name__ == '__main__':
    o = dict(a.split('=') for a in sys.argv[3:]); E = Edit(sys.argv[1]); m = E.mesh[E.px]
    if int(o.get('iterations', 20)): lip(E, m, int(o.get('iterations', 20)), float(o.get('band', .018)))
    if o.get('odd', 'red') != 'no': eye(E, m, o.get('odd', 'red'), float(o.get('near', 0)))
    E.save(sys.argv[2])
