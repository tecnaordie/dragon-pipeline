"""Extra edge loops where the wing arm meets the body (Proxy only; every other vertex, uv and texel stays as it is). Each face of the bend zone is split
at its edge middles; neighbours are split to match, so there are no cracks. New points lie on the curved surface (Phong tessellation) and blend the weights
of their edge. Run lod_rebuild.py afterwards.   usage: py shoulder_loop.py <in.glb> <out.glb> [levels=1] [curve=.6] [relax=0] [reach=.7]"""
import sys, numpy as np
from gfix import *


def split(m, zone, curve):
    w = weld(m['P']); n = w.max()+1; N = np.zeros((n, 3)); np.add.at(N, w, m['N']); N /= np.linalg.norm(N, axis=1)[:, None]+1e-12; F = m['F']; key = lambda a, b: np.minimum(w[a], w[b]).astype(np.int64)*n+np.maximum(w[a], w[b])
    cut = np.unique(np.concatenate([key(F[zone, i], F[zone, (i+1) % 3]) for i in range(3)])); mark = np.stack([np.isin(key(F[:, i], F[:, (i+1) % 3]), cut) & (w[F[:, i]] != w[F[:, (i+1) % 3]]) for i in range(3)], 1); new = {}; add = []; out = [F[~mark.any(1)]]; o = len(m['P'])
    def mid(a, b):
        k = (min(a, b), max(a, b))
        if k not in new: new[k] = o+len(add); add.append(k)
        return new[k]
    T = []
    for f in np.flatnonzero(mark.any(1)):
        a = F[f]; c = mark[f]; s = c.sum()
        if s == 3: x, y, z = mid(a[0], a[1]), mid(a[1], a[2]), mid(a[2], a[0]); T += [(a[0], x, z), (x, a[1], y), (z, y, a[2]), (x, y, z)]
        elif s == 1: i = int(c.argmax()); p, q, r = a[i], a[(i+1) % 3], a[(i+2) % 3]; x = mid(p, q); T += [(p, x, r), (x, q, r)]
        else: i = int((~c).argmax()); p, q, r = a[i], a[(i+1) % 3], a[(i+2) % 3]; x, y = mid(q, r), mid(r, p); T += [(p, q, x), (p, x, y), (y, x, r)]
    A = np.array(add); a, b = A.T; P = (m['P'][a]+m['P'][b])/2; pr = lambda i: P-((P-m['P'][i])*N[w[i]]).sum(1)[:, None]*N[w[i]]; Q = P*(1-curve)+curve*(pr(a)+pr(b))/2; ok = (N[w[a]]*N[w[b]]).sum(1) > .35; P = np.where(ok[:, None], Q, P)      # sharp scale edges stay sharp
    J, W = np.zeros((len(A), 4), int), np.zeros((len(A), 4))
    for i, (p, q) in enumerate(A):
        d = {}
        for v in (p, q):
            for j, x in zip(m['J'][v], m['W'][v]): d[j] = d.get(j, 0)+x/2
        t = sorted(d.items(), key=lambda z: -z[1])[:4]; J[i, :len(t)] = [z[0] for z in t]; W[i, :len(t)] = [z[1] for z in t]
    W /= W.sum(1, keepdims=True); nn = m['N'][a]+m['N'][b]; m['P'] = np.r_[m['P'], P]; m['N'] = np.r_[m['N'], nn/(np.linalg.norm(nn, axis=1)[:, None]+1e-12)]; m['uv'] = np.r_[m['uv'], (m['uv'][a]+m['uv'][b])/2]; m['J'] = np.r_[m['J'], J]; m['W'] = np.r_[m['W'], W]; m['F'] = np.r_[out[0], np.array(T)]


def relax(E, m, k, it):
    """spread the bend over the new loops: weights of the zone (strength k per vertex) move toward the mean of their neighbours"""
    from scipy.sparse import coo_matrix, csr_matrix
    w = weld(m['P']); n = w.max()+1; nj = len(E.G.jnames); _, r = np.unique(w, return_index=True); D = np.zeros((n, nj)); np.add.at(D, (np.repeat(np.arange(n), 4), m['J'][r].ravel()), m['W'][r].ravel()); f = w[m['F']]; e = np.unique(np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]], 1), axis=0); e = e[e[:, 0] != e[:, 1]]
    A = coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); K = k[r]; z = np.flatnonzero(K > 0); A = csr_matrix(A[z]); g = np.maximum(np.asarray(A.sum(1)), 1)
    for _ in range(it): D[z] += .6*K[z, None]*(A @ D/g-D[z])
    q = np.flatnonzero(K[w] > 0); t = np.argsort(-D[w[q]], 1)[:, :4]; x = np.take_along_axis(D[w[q]], t, 1); m['J'][q] = t; m['W'][q] = x/x.sum(1, keepdims=True)


if __name__ == '__main__':
    o = dict(a.split('=') for a in sys.argv[3:]); E = Edit(sys.argv[1]); m = E.mesh[E.px]; f0 = len(m['F'])
    for _ in range(int(o.get('levels', 1))):
        z = np.zeros(len(m['P']), bool)
        for q in 'LR':
            arm = np.array([n.startswith('wing_') and n.endswith('_'+q) and not n.startswith(('wing_root', 'wing_scapula')) for n in E.G.jnames]); a = (m['W']*arm[m['J']]).sum(1); L = np.linalg.norm(E.H[E.ix['wing_forearm_'+q]]-E.H[E.ix['wing_upperarm_'+q]]); d = np.linalg.norm(m['P']-E.H[E.ix['wing_upperarm_'+q]], axis=1); z |= (a > .04) & (a < .97) & (d < .75*L)
        split(m, z[m['F']].any(1), float(o.get('curve', .6)))
    if int(o.get('relax', 0)):
        k = np.zeros(len(m['P'])); C = m['P']
        for q in 'LR': L = np.linalg.norm(E.H[E.ix['wing_forearm_'+q]]-E.H[E.ix['wing_upperarm_'+q]]); k = np.maximum(k, np.clip(2.2*(1-np.linalg.norm(C-E.H[E.ix['wing_upperarm_'+q]], axis=1)/(float(o.get('reach', .7))*L)), 0, 1))
        relax(E, m, k, int(o['relax']))
    w = weld(m['P']); e = open_edges(w, m['F']); w0 = weld(E.G.meshes[E.px]['P']); e0 = open_edges(w0, E.G.meshes[E.px]['F']); print('triangles', f0, '->', len(m['F']), 'open edges', len(e0), '->', len(e)); E.save(sys.argv[2])
