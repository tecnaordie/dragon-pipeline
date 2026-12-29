"""Give the two skins of a wing membrane the same weights at opposite points, so a folded wing cannot push one skin through the other.
Each thin-skin vertex looks straight through the wing (inverse normal) and is tied to the point it hits; one sparse solve then spreads the weights evenly
over each panel, from finger to finger. Arm and finger ribs keep their weights.
Tested 2026-12-26: helps dragon_h (patchy weights), makes dragon_c worse. Compare with wing_self.py before keeping the result. Proxy only: run lod_rebuild.py after it.
usage: py skin_pair.py <in.glb> <out.glb> [lam=300] [near=.003] [far=.012] [thin=.007] [thick=.014] [tie=4]
lam = how far weights spread; near/far = distance from a finger bone where the panel starts, thin/thick = wing thickness (body sizes)"""
import sys, numpy as np, numba as nb
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import splu
from gfix import Edit, weld


@nb.njit(cache=True, parallel=True)
def through(P, D, T, N, own, tw, side, tside, far):
    """nearest triangle behind each point: (triangle, barycentric v, w, distance)"""
    n = len(P); f_ = np.full(n, -1, np.int64); bc = np.zeros((n, 2)); ds = np.full(n, far)
    for i in nb.prange(n):
        for f in range(len(T)):
            if tside[f] != side[i] or D[i] @ N[f] < .3: continue              # the skin behind faces away from us
            e = T[f, 1]-T[f, 0]; g = T[f, 2]-T[f, 0]; s = P[i]-T[f, 0]
            if abs(s[0]) > 4*far and abs(s[1]) > 4*far: continue
            if tw[f, 0] == own[i] or tw[f, 1] == own[i] or tw[f, 2] == own[i]: continue
            p0, p1, p2 = D[i, 1]*g[2]-D[i, 2]*g[1], D[i, 2]*g[0]-D[i, 0]*g[2], D[i, 0]*g[1]-D[i, 1]*g[0]; q = e[0]*p0+e[1]*p1+e[2]*p2
            if abs(q) < 1e-18: continue
            u = (s[0]*p0+s[1]*p1+s[2]*p2)/q
            if u < -1e-4 or u > 1.0001: continue
            r0, r1, r2 = s[1]*e[2]-s[2]*e[1], s[2]*e[0]-s[0]*e[2], s[0]*e[1]-s[1]*e[0]; v = (D[i, 0]*r0+D[i, 1]*r1+D[i, 2]*r2)/q
            if v < -1e-4 or u+v > 1.0001: continue
            h = (g[0]*r0+g[1]*r1+g[2]*r2)/q
            if -.0005 < h < ds[i]: ds[i] = h; f_[i] = f; bc[i, 0] = u; bc[i, 1] = v
    return f_, bc, ds


def fingers(E, q):
    """bone segments of the wing arm and the fingers"""
    H, ix, par = E.H, E.ix, E.G.parent; node = {j: k for k, j in enumerate(E.G.joints)}; out = []
    for n, i in ix.items():
        if n.startswith(('wing_finger', 'wing_hand', 'wing_forearm', 'wing_upperarm')) and n.endswith('_'+q):
            p = node.get(par.get(E.G.joints[i]), -1)
            if p >= 0 and E.G.jnames[p].startswith(('wing_finger', 'wing_hand', 'wing_forearm', 'wing_upperarm')): out.append((H[p], H[i]))
            if n.startswith('wing_finger') and not any(par.get(j) == E.G.joints[i] for j in E.G.joints): out.append((H[i], H[i]+.8*(H[i]-H[p])))      # last joint to the tip
    return out


def pair(E, m, lam=300., near=.003, far=.012, thin=.007, thick=.014, tie=4.):
    nj = len(E.G.jnames); w = weld(m['P']); n = w.max()+1; _, r = np.unique(w, return_index=True); P = m['P'][r]; F = w[m['F']]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    D = np.zeros((n, nj)); np.add.at(D, (np.repeat(np.arange(n), 4), m['J'][r].ravel()), m['W'][r].ravel()); D0 = D.copy()
    fn = np.cross(P[F[:, 1]]-P[F[:, 0]], P[F[:, 2]]-P[F[:, 0]]); N = np.zeros((n, 3))
    for k in range(3): np.add.at(N, F[:, k], fn)
    N /= np.linalg.norm(N, axis=1)[:, None]+1e-15; fn /= np.linalg.norm(fn, axis=1)[:, None]+1e-15; side = np.zeros(n, int); dist = np.full(n, 1e9)
    for q, c in (('L', 1), ('R', 2)):
        b = np.array([x.startswith('wing_') and x.endswith('_'+q) and not x.startswith(('wing_root', 'wing_scapula')) for x in E.G.jnames]); side[D @ b > .5] = c
        for a, e in fingers(E, q): t = np.clip((P-a) @ (e-a)/((e-a) @ (e-a)+1e-12), 0, 1); d = np.linalg.norm(P-a-t[:, None]*(e-a), axis=1); dist = np.where(side == c, np.minimum(dist, d), dist)
    v = np.flatnonzero(side); fs = side[F]; ok = (fs[:, 0] > 0) & (fs[:, 0] == fs[:, 1]) & (fs[:, 0] == fs[:, 2]); T = F[ok]
    f, bc, d = through(P[v], -N[v], P[T], fn[ok], v, T, side[v], fs[ok, 0], .03*E.size); hit = f >= 0; v, f, bc, d = v[hit], f[hit], bc[hit], d[hit]/E.size; B = np.c_[1-bc.sum(1), bc]; tf = T[f]
    e = np.unique(np.sort(np.r_[F[:, :2], F[:, 1:], F[:, [0, 2]]], 1), axis=0); ln = np.linalg.norm(P[e[:, 0]]-P[e[:, 1]], axis=1)/E.size; c = np.minimum(.0065/np.maximum(ln, 1e-4), 8); A = coo_matrix((np.r_[c, c], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    s = np.flatnonzero(side); h = np.zeros(n); g = np.zeros(n); h[v] = np.minimum(d, .03); g[v] = 1; R = coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    for _ in range(12):                                                                    # points whose ray missed: thickness of their neighbours
        k = np.flatnonzero((g == 0) & (side > 0) & (R @ g > 0)); h[k] = (R[k] @ (h*g))/(R[k] @ g); g[k] = 1
    st = lambda x: np.clip(x, 0, 1)**2*(3-2*np.clip(x, 0, 1)); K = np.zeros(n); K[s] = g[s]*st((thick-h[s])/(thick-thin))*st((dist[s]/E.size-near)/(far-near)); K[s] = np.maximum(K[s], 0)
    C = coo_matrix((np.full(3*len(v), tie)*B.ravel(), (np.repeat(v, 3), tf.ravel())), shape=(n, n)).tocsr(); A = A+C+C.T; z = np.flatnonzero(K > .001); Lz = (diags(np.asarray(A.sum(1)).ravel())-A).tocsr()[z]; Kz = diags(lam*K[z]/np.maximum(1e-3, 1-K[z]*.999))
    o = np.setdiff1d(np.arange(n), z); D[z] = splu((identity(len(z))+Kz @ Lz[:, z]).tocsc()).solve(D[z]-Kz @ (Lz[:, o] @ D[o])); D = np.maximum(D, 0)
    ch = np.flatnonzero(np.abs(D-D0).max(1) > 1e-5); q = np.flatnonzero(np.isin(w, ch)); X = D[w[q]]; t = np.argsort(-X, 1)[:, :5]; x = np.take_along_axis(X, t, 1); x = np.maximum(x[:, :4]-x[:, 4:], 0)      # soft cut at four bones: a bone fades to zero before it drops out
    x[x.sum(1) == 0] = 1; m['J'][q] = t[:, :4]; m['W'][q] = x/x.sum(1, keepdims=True); return len(v), len(z), len(ch), round(float(np.abs(D-D0).sum(1)[ch].mean()), 3)


if __name__ == '__main__':
    o = {k: float(x) for k, x in (a.split('=') for a in sys.argv[3:])}; E = Edit(sys.argv[1]); print('pairs, membrane, changed vertices, mean change', pair(E, E.mesh[E.px], **o)); E.save(sys.argv[2])
