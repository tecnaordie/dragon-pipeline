"""Shells and open edge loops of a game mesh around the face. module + usage: py topo.py <model>..."""
import sys, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def weld(P, tol=1e-6):
    _, w = np.unique(np.round(P/tol).astype(np.int64), axis=0, return_inverse=True); return w.ravel()


def shells(w, F):
    E = np.r_[F[:, :2], F[:, 1:]]; n = w.max()+1; _, l = connected_components(coo_matrix((np.ones(len(E)), (w[E[:, 0]], w[E[:, 1]])), shape=(n, n)), directed=False); return l[w]


def open_edges(w, F):
    """directed corner-vertex pairs (a, b) of edges used by one face only"""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); W = w[e]; ok = W[:, 0] != W[:, 1]; e, W = e[ok], W[ok]; k = np.sort(W, 1); k = k[:, 0].astype(np.int64)*(w.max()+1)+k[:, 1]
    _, i, c = np.unique(k, return_inverse=True, return_counts=True); return e[c[i.ravel()] == 1]


def loops(w, e):
    """group open edges into connected loops"""
    if not len(e): return []
    v, i = np.unique(w[e], return_inverse=True); i = i.reshape(-1, 2); _, l = connected_components(coo_matrix((np.ones(len(i)), (i[:, 0], i[:, 1])), shape=(len(v), len(v))), directed=False); return [e[l[i[:, 0]] == k] for k in range(l.max()+1)]


if __name__ == '__main__':
    from soft import View, glb, ADULTS, HATCH
    import cells as C
    for n in [y for x in sys.argv[1:] for y in dict(adults=ADULTS, hatch=HATCH).get(x, [x])]:
        V = View(glb(n)); m = V.m; w = weld(m['P']); s = shells(w, m['F']); J = V.G.jnames; dom = m['J'][np.arange(len(s)), m['W'].argmax(1)]; H = V.P.H; h = V.P.ix; back = {}
        for c in C.FACE:
            im, st = V.cell(c); q = st['K'] > 0; f, k = np.unique(st['I'][q & (st['I'] >= 0)], return_counts=True)
            for a, b in zip(s[m['F'][f, 0]], k): back[a] = back.get(a, 0)+int(b)
        e = open_edges(w, m['F']); L = [x for x in loops(w, e) if len(x) > 5]; print('==', n, len(m['F']), 'tris, shells', s.max()+1, 'open edges', len(e))
        for a, b in sorted(back.items(), key=lambda t: -t[1])[:4]: v = np.flatnonzero(s == a); print('  back px', b, 'shell', a, 'tris', int((s[m['F'][:, 0]] == a).sum()), 'bone', J[np.bincount(dom[v]).argmax()])
        for x in sorted(L, key=len, reverse=True)[:14]:
            c = m['P'][x[:, 0]].mean(0); d = {b: np.linalg.norm(c-H[h[b]])/V.size for b in ('eye_L', 'eye_R', 'jaw', 'head') if b in h}; b = min(d, key=d.get); print('  loop', len(x), 'shell', s[x[0, 0]], 'tris', int((s[m['F'][:, 0]] == s[x[0, 0]]).sum()), 'near', b, round(d[b], 3), 'dom', J[np.bincount(dom[x[:, 0]]).argmax()], 'ext', (np.ptp(m['P'][x[:, 0]], axis=0)/V.size).round(3))
