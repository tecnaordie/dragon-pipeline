"""How many edges of a wing go through another, non-neighbouring part of the SAME wing (the two membrane skins swapping places), Proxy mesh.
Edges that already cross in the rest pose (sculpt) are counted separately.   usage: py wing_self.py <glb> [clip@t,...] [mesh=Proxy]"""
import sys, pathlib, numpy as np, numba as nb
from glbskin import GlbRig
from rigposes import Poser, skin
from topo import weld
POSES = 'rest idle@0 walk@.57 run@.3 glide@0 wing_flap_loop@.3 wing_flap_loop@.7 takeoff@.5 land@1 sleep@1 folded'.split()


@nb.njit(cache=True, parallel=True)
def cross_(A, B, a, b, T, tv, order, x0, wmax):
    """edge i (points A,B, welded ids a,b) against triangles sorted by min x"""
    out = np.zeros(len(A), np.uint8)
    for i in nb.prange(len(A)):
        lx, hx = min(A[i, 0], B[i, 0]), max(A[i, 0], B[i, 0]); k = np.searchsorted(x0, lx-wmax)
        ly, hy, lz, hz = min(A[i, 1], B[i, 1]), max(A[i, 1], B[i, 1]), min(A[i, 2], B[i, 2]), max(A[i, 2], B[i, 2]); dx, dy, dz = B[i, 0]-A[i, 0], B[i, 1]-A[i, 1], B[i, 2]-A[i, 2]
        while k < len(T) and x0[k] <= hx:
            t = T[k]; f = tv[k]; k += 1
            if max(t[0, 0], t[1, 0], t[2, 0]) < lx or max(t[0, 1], t[1, 1], t[2, 1]) < ly or min(t[0, 1], t[1, 1], t[2, 1]) > hy or max(t[0, 2], t[1, 2], t[2, 2]) < lz or min(t[0, 2], t[1, 2], t[2, 2]) > hz: continue
            if a[i] == f[0] or a[i] == f[1] or a[i] == f[2] or b[i] == f[0] or b[i] == f[1] or b[i] == f[2]: continue
            e0, e1, e2 = t[1, 0]-t[0, 0], t[1, 1]-t[0, 1], t[1, 2]-t[0, 2]; g0, g1, g2 = t[2, 0]-t[0, 0], t[2, 1]-t[0, 1], t[2, 2]-t[0, 2]
            p0, p1, p2 = dy*g2-dz*g1, dz*g0-dx*g2, dx*g1-dy*g0; q = e0*p0+e1*p1+e2*p2
            if abs(q) < 1e-18: continue
            s0, s1, s2 = A[i, 0]-t[0, 0], A[i, 1]-t[0, 1], A[i, 2]-t[0, 2]; u = (s0*p0+s1*p1+s2*p2)/q
            if u < 0 or u > 1: continue
            r0, r1, r2 = s1*e2-s2*e1, s2*e0-s0*e2, s0*e1-s1*e0; v = (dx*r0+dy*r1+dz*r2)/q; h = (g0*r0+g1*r1+g2*r2)/q
            if v >= 0 and u+v <= 1 and h > 0 and h < 1: out[i] = 1; break
    return out


class Wing:
    def __init__(s, G, mesh='Proxy', m=None):
        s.G = G; s.m = m = m or next(v for k, v in G.meshes.items() if k.endswith('_'+mesh)); w = s.w = weld(m['P']); s.p = {}
        for q in 'LR':
            b = np.array([n.startswith('wing_') and n.endswith('_'+q) and not n.startswith(('wing_root', 'wing_scapula')) for n in G.jnames]); v = (m['W']*b[m['J']]).sum(1) > .5; F = m['F'][v[m['F']].all(1)]
            E = np.unique(np.sort(np.r_[F[:, :2], F[:, 1:], F[:, [0, 2]]], 1), axis=0); _, i = np.unique(np.sort(w[E], 1), axis=0, return_index=True); s.p[q] = (E[i], F)

    def hits(s, M, q):
        Q = skin(s.m, M @ s.G.ibm); E, F = s.p[q]; T = Q[F]; x = T[..., 0].min(1); o = np.argsort(x); wm = float((T[..., 0].max(1)-x).max())
        return cross_(Q[E[:, 0]], Q[E[:, 1]], s.w[E[:, 0]], s.w[E[:, 1]], T[o], s.w[F][o], o, x[o], wm).astype(bool)


def poses(G, P, names):
    lib = None; out = {}
    for n in names:
        c, _, t = n.partition('@')
        if c == 'rest': out[n] = P.rest
        elif c in G.anims: out[n] = P.clip(c, float(t or 0))
        else: lib = lib or P.poses(); out[n] = lib[c]
    return out


def check(path, names=POSES, mesh='Proxy'):
    G = GlbRig(path); P = Poser(G); W = Wing(G, mesh); M = poses(G, P, ['rest', *names]); r = {}; base = {q: W.hits(M['rest'], q) for q in 'LR'}
    for n in names: r[n] = sum(int((W.hits(M[n], q) & ~base[q]).sum()) for q in 'LR') if n != 'rest' else sum(int(b.sum()) for b in base.values())
    return r


if __name__ == '__main__':
    a = sys.argv[1:]; print(pathlib.Path(a[0]).name[:-9], check(a[0], a[1].split(',') if len(a) > 1 and a[1] else POSES, a[2] if len(a) > 2 else 'Proxy'), flush=True)
