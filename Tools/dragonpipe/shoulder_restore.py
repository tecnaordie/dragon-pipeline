"""Undo shoulder_loop.py on a finished model: near the wing shoulders every face that the reference does not have is replaced by the reference's own faces
(with their uvs, normals and weights). Then the bend is spread by real distance, so short edges stay together. Proxy only: run lod_rebuild.py after it.
Why: the loops of 2026-12-23 tore 8-13x in walk, flap and sleep and let the inner membrane skins cross (dragon_c_adult).
usage: py shoulder_restore.py <in.glb> <reference.glb> <out.glb> [spread=.015] [reach=.75]      spread = smoothing length in body sizes, 0 = off"""
import sys, numpy as np
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import splu
from gfix import Edit, weld, open_edges


def spread_weights(E, m, spread, reach):
    nj = len(E.G.jnames); w = weld(m['P']); n = w.max()+1; _, r = np.unique(w, return_index=True); P = m['P'][r]; D = np.zeros((n, nj)); np.add.at(D, (np.repeat(np.arange(n), 4), m['J'][r].ravel()), m['W'][r].ravel()); K = np.zeros(n)
    for q in 'LR': c = E.H[E.ix['wing_upperarm_'+q]]; L = np.linalg.norm(E.H[E.ix['wing_forearm_'+q]]-c); K = np.maximum(K, np.clip(2.2*(1-np.linalg.norm(P-c, axis=1)/(reach*L)), 0, 1))
    e = w[np.r_[m['F'][:, :2], m['F'][:, 1:], m['F'][:, [0, 2]]]]; e = np.unique(np.sort(e, 1), axis=0); e = e[e[:, 0] != e[:, 1]]; l = np.maximum(np.linalg.norm(P[e[:, 0]]-P[e[:, 1]], axis=1), 2e-4*E.size); k = (spread*E.size/l)**2; A = coo_matrix((np.r_[k, k], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); deg = np.bincount(e.ravel(), minlength=n)
    v = np.flatnonzero(K > 0); x = np.setdiff1d(np.arange(n), v); Lp = (diags(np.asarray(A.sum(1)).ravel())-A).tocsr()[v]; Kv = diags(K[v]/deg[v]); D[v] = splu((identity(len(v))+Kv @ Lp[:, v]).tocsc()).solve(D[v]-Kv @ (Lp[:, x] @ D[x])); D = np.maximum(D, 0)
    q = np.flatnonzero(K[w] > 0); X = D[w[q]]; t = np.argsort(-X, 1)[:, :5]; x = np.take_along_axis(X, t, 1); x = np.maximum(x[:, :4]-x[:, 4:], 0); m['J'][q] = t[:, :4]; m['W'][q] = x/x.sum(1, keepdims=True)


def main(src, ref, dst, spread='.015', reach='.75'):
    E = Edit(src); R = Edit(ref); m, o = E.mesh[E.px], R.mesh[R.px]; assert E.G.jnames == R.G.jnames; f0 = len(m['F']); e0 = len(open_edges(weld(m['P']), m['F'])); key = lambda a: [tuple(sorted(map(tuple, t))) for t in np.round(a['P']/1e-5).astype(int)[a['F']]]; km, ko = key(m), key(o); sm, so = set(km), set(ko)
    near = lambda a: np.min([np.linalg.norm(a['P'][a['F']].mean(1)-E.H[E.ix['wing_upperarm_'+q]], axis=1)/np.linalg.norm(E.H[E.ix['wing_forearm_'+q]]-E.H[E.ix['wing_upperarm_'+q]]) for q in 'LR'], axis=0) < 1.25
    out = np.array([k not in so for k in km]) & near(m); new = np.array([k not in sm for k in ko]) & near(o); E.drop(m, out); F = o['F'][new]; u, i = np.unique(F, return_inverse=True); n = len(m['P'])
    for k in ('P', 'N', 'uv', 'J', 'W'): m[k] = np.r_[m[k], o[k][u]]
    m['F'] = np.r_[m['F'], i.reshape(-1, 3)+n]; w = weld(m['P'], 1e-5)
    pos = {}                                                                 # vertices that stayed take the reference weights too (the old relax changed them)
    for v, p in enumerate(np.round(o['P']/1e-5).astype(int)): pos[tuple(p)] = v
    d = np.min([np.linalg.norm(m['P']-E.H[E.ix['wing_upperarm_'+q]], axis=1)/np.linalg.norm(E.H[E.ix['wing_forearm_'+q]]-E.H[E.ix['wing_upperarm_'+q]]) for q in 'LR'], axis=0); c = 0
    for v in np.flatnonzero(d < 1.25):
        k = pos.get(tuple(np.round(m['P'][v]/1e-5).astype(int)))
        if k is not None: m['J'][v], m['W'][v] = o['J'][k], o['W'][k]; c += 1
    if float(spread): spread_weights(E, m, float(spread), float(reach))
    print('faces out', int(out.sum()), 'in', int(new.sum()), 'triangles', f0, '->', len(m['F']), 'weights from reference', c, 'open edges', e0, '->', len(open_edges(weld(m['P']), m['F']))); E.save(dst)


if __name__ == '__main__': main(*sys.argv[1:4], **dict(a.split('=') for a in sys.argv[4:]))
