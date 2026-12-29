"""How many edges of the outer wings (forearm and beyond) go through the body, the tail or the other wing, per clip (LOD3, worst of n keys, 'hits@frame').
usage: py wing_hits.py <glb> [clip,clip] [--n 12]"""
import sys, pathlib, numpy as np, numba as nb
from glbskin import GlbRig
from rigposes import Poser, skin


@nb.njit(cache=True, parallel=True)
def hits(A, B, T):
    lo = np.minimum(np.minimum(T[:, 0], T[:, 1]), T[:, 2]); hi = np.maximum(np.maximum(T[:, 0], T[:, 1]), T[:, 2]); out = np.zeros(len(A), np.int64)
    for i in nb.prange(len(A)):
        a = A[i]; d = B[i]-a
        for f in range(len(T)):
            if max(a[0], B[i, 0]) < lo[f, 0] or min(a[0], B[i, 0]) > hi[f, 0] or max(a[1], B[i, 1]) < lo[f, 1] or min(a[1], B[i, 1]) > hi[f, 1] or max(a[2], B[i, 2]) < lo[f, 2] or min(a[2], B[i, 2]) > hi[f, 2]: continue
            e, g = T[f, 1]-T[f, 0], T[f, 2]-T[f, 0]; p = np.cross(d, g); q = (e*p).sum()
            if abs(q) < 1e-14: continue
            s = a-T[f, 0]; u = (s*p).sum()/q
            if u < 0 or u > 1: continue
            r = np.cross(s, e); v = (d*r).sum()/q; t = (g*r).sum()/q
            if v >= 0 and u+v <= 1 and t >= 0 and t <= 1: out[i] = 1; break
    return out.sum()


def parts(G):
    """LOD3 mesh, wing edges per side, wing triangles per side, body triangles"""
    m = next(v for k, v in G.meshes.items() if k.endswith('LOD3')); F = m['F']; d = m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]
    side = np.array([x[-1] if x.startswith(('wing_forearm', 'wing_hand', 'wing_finger', 'wing_membrane')) else 'i' if x.startswith(('wing', 'clavicle', 'shoulder')) else 'b' for x in G.jnames])[d]
    W = {q: F[(side[F] == q).all(1)] for q in 'LR'}; assert len(W['L']) and len(W['R']), 'no wing bones found'
    return m, {q: np.unique(np.sort(np.r_[w[:, :2], w[:, 1:], w[:, [0, 2]]], 1), axis=0) for q, w in W.items()}, W, F[(side[F] == 'b').all(1)]


def touch(p, M, both=False):
    m, E, W, body = p; q = np.ascontiguousarray(skin(m, M)); b = int(sum(hits(q[e[:, 0]], q[e[:, 1]], q[body]) for e in E.values())); o = int(hits(q[E['L'][:, 0]], q[E['L'][:, 1]], q[W['R']]))
    return (b, o) if both else b+o


def check(path, clips=None, n=12):
    G = GlbRig(path); P = Poser(G); p = parts(G); res = {}
    for c in clips or G.anims:
        r = [(*touch(p, P.clip(c, float(t)) @ G.ibm, True), round(t*30)) for t in np.linspace(0, G.duration(c), n)]; b = max(r, key=lambda x: x[0]); o = max(r, key=lambda x: x[1]); res[c] = f'body {b[0]}@{b[2]} wing {o[1]}@{o[2]}'
    return res


if __name__ == '__main__':
    a = sys.argv[1:]; n = int(a.pop(a.index('--n')+1)) if '--n' in a else 12; a = [x for x in a if x != '--n']; print(pathlib.Path(a[0]).name[:-9], '|', '; '.join(f'{k}: {v}' for k, v in check(a[0], a[1].split(',') if len(a) > 1 else None, n).items()))
