"""Rebuild LOD1-3 of a finished game GLB from its own Proxy (LOD0 geometry and all textures stay untouched).
Why: the old LODs were decimated in the rest pose only, where the lips touch. Skin, lining and lips were merged across the closed
mouth, so roar tore them. Here every collapse is measured in several poses at once (roar, blink, wings, sleep ...), the face gets a
higher weight, and a UV that would leave its atlas island is penalised.  A collapse moves a vertex onto its neighbour, so bones,
weights and positions are always copies of real Proxy vertices.
usage: py lod_rebuild.py <in.glb> <out.glb> [LOD1,LOD2,LOD3]      self test: py lod_rebuild.py --test"""
import os, sys
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np, numba as nb
POSES = ['rest@0', 'roar@1.2', 'roar@.6', 'blink@.18', 'glide@0', 'wing_flap_loop@.3', 'sleep@.5', 'sleep@1', 'run@.2', 'eat_headshake@.5']
FACE_W = dict(LOD1=6., LOD2=12., LOD3=25.)            # weight of the squared error on eyes, lids, lips, tongue, teeth
MIN_T = dict(LOD1=0, LOD2=0, LOD3=12000)              # the old LOD3 (5-6k) had too few triangles for a mouth that opens; 8000 still cut the eye rims
EYE_W = dict(LOD1=1e5, LOD2=1e5, LOD3=1e5)            # visible part of the eyeballs: kept as it is, so the iris edge stays round; the hidden part is nearly free
OFF = .008                                            # a texel outside its island costs as much as this deviation (fraction of body size)


@nb.njit(cache=True)
def plane(Q, v, n, d, w):
    a, b, c = n[0], n[1], n[2]
    Q[v, 0] += w*a*a; Q[v, 1] += w*a*b; Q[v, 2] += w*a*c; Q[v, 3] += w*a*d; Q[v, 4] += w*b*b; Q[v, 5] += w*b*c; Q[v, 6] += w*b*d; Q[v, 7] += w*c*c; Q[v, 8] += w*c*d; Q[v, 9] += w*d*d


@nb.njit(cache=True)
def quad(q, x):
    return q[0]*x[0]*x[0]+2*q[1]*x[0]*x[1]+2*q[2]*x[0]*x[2]+2*q[3]*x[0]+q[4]*x[1]*x[1]+2*q[5]*x[1]*x[2]+2*q[6]*x[1]+q[7]*x[2]*x[2]+2*q[8]*x[2]+q[9]


@nb.njit(cache=True)
def adj(F, n):
    p = np.zeros(n+1, np.int64)
    for f in F:
        for v in f: p[v+1] += 1
    p = np.cumsum(p); q = p.copy(); a = np.zeros(3*len(F), np.int64)
    for i in range(len(F)):
        for v in F[i]: a[q[v]] = i; q[v] += 1
    return p, a


@nb.njit(cache=True)
def shared(F, p, a, u, v):
    c = 0
    for i in range(p[u], p[u+1]):
        f = F[a[i]]
        if f[0] == v or f[1] == v or f[2] == v: c += 1
    return c


@nb.njit(cache=True)
def init(X, F):
    n = X.shape[1]; Q = np.zeros((X.shape[0], n, 10)); p, a = adj(F, n); B = np.zeros(n, np.bool_)
    for f in range(len(F)):
        for k in range(3):
            if shared(F, p, a, F[f, k], F[f, (k+1) % 3]) != 2: B[F[f, k]] = True; B[F[f, (k+1) % 3]] = True
    for s in range(X.shape[0]):
        for f in range(len(F)):
            A, b, c = X[s, F[f, 0]], X[s, F[f, 1]], X[s, F[f, 2]]; m = np.cross(b-A, c-A); l = np.sqrt((m**2).sum())
            if l < 1e-14: continue
            m = m/l
            for k in range(3): plane(Q[s], F[f, k], m, -(m*A).sum(), l/6)
            for k in range(3):
                i, j = F[f, k], F[f, (k+1) % 3]
                if shared(F, p, a, i, j) == 2: continue
                e = X[s, j]-X[s, i]; L = (e**2).sum()
                if L < 1e-16: continue
                h = np.cross(e, m); h = h/np.sqrt((h**2).sum()+1e-30)
                plane(Q[s], i, h, -(h*X[s, i]).sum(), L); plane(Q[s], j, h, -(h*X[s, i]).sum(), L)
    return Q, B


@nb.njit(cache=True)
def newuv(X0, F, UV, C, p, a, f, k, v):
    """uv of vertex v on the island of face f; returns (uv, distance to the face's own flat mapping, in world units)"""
    A, b, c = X0[F[f, 0]], X0[F[f, 1]], X0[F[f, 2]]; e1, e2 = b-A, c-A; d1, d2 = UV[f, 1]-UV[f, 0], UV[f, 2]-UV[f, 0]
    g11, g12, g22 = (e1*e1).sum(), (e1*e2).sum(), (e2*e2).sum(); det = g11*g22-g12*g12; ua = abs(d1[0]*d2[1]-d1[1]*d2[0]); q = UV[f, k].copy(); flat = ua < 1e-12 or det < 1e-4*g11*g22+1e-30
    if not flat:
        r = X0[v]-A; r1, r2 = (r*e1).sum(), (r*e2).sum(); s = (g22*r1-g12*r2)/det; t = (g11*r2-g12*r1)/det; q = UV[f, 0]+s*d1+t*d2
    best = 1e9; o = q.copy(); found = False
    for i in range(p[v], p[v+1]):
        h = a[i]
        if C[h] != C[f]: continue
        for j in range(3):
            if F[h, j] == v:
                d = ((UV[h, j]-q)**2).sum()
                if d < best: best = d; o = UV[h, j].copy(); found = True
    if flat: return o, 0., True
    sc = np.sqrt(np.sqrt(det)/ua); return o, (np.sqrt(best)*sc if found else 0.), False


@nb.njit(cache=True)
def offchart(M, c, u0, u1, u2):
    S = M.shape[0]; bad = 0; n = 0
    for i in range(5):
        for j in range(5-i):
            s, t = i/4., j/4.; q = u0*(1-s-t)+u1*s+u2*t; q = q+(((u0+u1+u2)/3)-q)*.04
            x, y = int(q[0]*S), int(q[1]*S); n += 1
            if x < 0 or y < 0 or x >= S or y >= S or M[y, x] != c: bad += 1
    return bad/n


@nb.njit(cache=True)
def cost(X, F, UV, C, Q, B, W, p, a, M, off2, u, v, out):
    nsh = 0; tex = 0.
    for i in range(p[u], p[u+1]):
        g = F[a[i]]
        if g[0] == v or g[1] == v or g[2] == v: nsh += 1
    if B[u] and nsh == 2: return 1e30
    com = 0                                                   # link condition: common neighbours = shared faces
    seen = np.zeros(64, np.int64); ns = 0
    for i in range(p[u], p[u+1]):
        for w in F[a[i]]:
            if w == u or w == v: continue
            dup = False
            for z in range(ns):
                if seen[z] == w: dup = True; break
            if dup or ns == 64: continue
            seen[ns] = w; ns += 1
            for j in range(p[v], p[v+1]):
                h = F[a[j]]
                if h[0] == w or h[1] == w or h[2] == w: com += 1; break
    if com != nsh or ns == 64: return 1e30
    for i in range(p[u], p[u+1]):
        f = a[i]; g = F[f]
        if g[0] == v or g[1] == v or g[2] == v: continue
        k = 0 if g[0] == u else (1 if g[1] == u else 2); x, y = g[(k+1) % 3], g[(k+2) % 3]
        for j in range(p[v], p[v+1]):                         # would lie on an existing face
            h = F[a[j]]
            if (h[0] == x or h[1] == x or h[2] == x) and (h[0] == y or h[1] == y or h[2] == y): return 1e30
        ar = 0.
        for s in range(X.shape[0]):
            e = X[s, y]-X[s, x]; o = np.cross(e, X[s, u]-X[s, x]); m = np.cross(e, X[s, v]-X[s, x]); lo, lm = np.sqrt((o**2).sum()), np.sqrt((m**2).sum())
            L = max((e**2).sum(), ((X[s, v]-X[s, x])**2).sum(), ((X[s, v]-X[s, y])**2).sum())
            if s == 0: ar = max(lo, lm)/2
            for w in (x, y):                                  # an edge that newly tears long in some pose
                g0 = np.sqrt(((X[s, v]-X[s, w])**2).sum())-3*np.sqrt(((X[0, v]-X[0, w])**2).sum()); g1 = np.sqrt(((X[s, u]-X[s, w])**2).sum())-3*np.sqrt(((X[0, u]-X[0, w])**2).sum())
                if g0 > max(g1, 0.)+1.25*np.sqrt(off2): return 1e30
            if lo < 2e-3*(e**2).sum(): continue               # already a needle: no direction to keep
            if (o*m).sum() < .3*lo*lm or lm < 1e-2*L: return 1e30
        q, d, flat = newuv(X[0], F, UV, C, p, a, f, k, v); out[i-p[u]] = q; tex += ar*d*d
        if not flat: tex += ar*off2*offchart(M, C[f], q, UV[f, (k+1) % 3], UV[f, (k+2) % 3])
    g = 0.
    for s in range(X.shape[0]): g += max(quad(Q[s, u], X[s, v]), 0.)
    return (g+2*tex)*W[u]+1e-12*((X[0, u]-X[0, v])**2).sum()


@nb.njit(cache=True, parallel=True)
def evaluate(X, F, UV, C, Q, B, W, p, a, M, off2, dirty, best, to):
    for u in nb.prange(X.shape[1]):
        if not dirty[u]: continue
        b = 1e30; t = -1; out = np.zeros((p[u+1]-p[u], 2))
        for i in range(p[u], p[u+1]):
            for v in F[a[i]]:
                if v == u: continue
                c = cost(X, F, UV, C, Q, B, W, p, a, M, off2, u, v, out)
                if c < b: b = c; t = v
        best[u] = b; to[u] = t


@nb.njit(cache=True)
def run(X, F, UV, C, tw, Q, B, W, M, off2, target):
    n = X.shape[1]; dirty = np.ones(n, np.bool_); best = np.full(n, 1e30); to = np.full(n, -1, np.int64)
    for it in range(400):
        tot = len(F)+tw.sum()
        if tot <= target: break
        p, a = adj(F, n); out = np.zeros((4096, 2)); evaluate(X, F, UV, C, Q, B, W, p, a, M, off2, dirty, best, to)
        o = np.argsort(best); k = 0
        while k < n and best[o[k]] < 1e29: k += 1
        if k == 0: break
        lim = best[o[min(k-1, max(k//5, 20))]]; lock = np.zeros(n, np.bool_); done = 0; dead = np.zeros(len(F), np.bool_)
        for z in range(k):
            u = o[z]; v = to[u]
            if best[u] > lim or tot <= target: break
            busy = lock[u] or lock[v]
            for w in (u, v):
                for i in range(p[w], p[w+1]):
                    for x in F[a[i]]: busy = busy or lock[x]
            if busy: continue
            cost(X, F, UV, C, Q, B, W, p, a, M, off2, u, v, out)
            for w in (u, v):
                for i in range(p[w], p[w+1]):
                    for x in F[a[i]]: lock[x] = True
            for i in range(p[u], p[u+1]):
                f = a[i]; g = F[f]
                if g[0] == v or g[1] == v or g[2] == v: dead[f] = True; tot -= 1+tw[f]; continue
                j = 0 if g[0] == u else (1 if g[1] == u else 2); F[f, j] = v; UV[f, j] = out[i-p[u]]
            Q[:, v] += Q[:, u]; B[v] = B[v] or B[u]; W[v] = max(W[v], W[u]*.5); done += 1
        if not done: break
        dirty[:] = lock
        for f in range(len(F)):
            if lock[F[f, 0]] or lock[F[f, 1]] or lock[F[f, 2]]:
                for x in F[f]: dirty[x] = True
        F, UV, C, tw = F[~dead], UV[~dead], C[~dead], tw[~dead]
    return F, UV, C, tw


def charts(cl, F, UV, S=2048):
    """uv island per face and a label map (islands that share one painted patch get one label)"""
    import cv2
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy import ndimage as ndi
    key = np.c_[cl[F].ravel(), np.round(UV.reshape(-1, 2)*16384).astype(np.int64)]; _, w = np.unique(key, axis=0, return_inverse=True); w = w.reshape(-1, 3); n = w.max()+1
    _, l = connected_components(coo_matrix((np.ones(2*len(w)), (np.r_[w[:, 0], w[:, 1]], np.r_[w[:, 1], w[:, 2]])), shape=(n, n)), directed=False); c = l[w[:, 0]]
    M = np.full((S, S), -1, np.int32); par = np.arange(c.max()+1); ar = np.zeros(len(par))
    def root(i):
        while par[i] != i: i = par[i]
        return i
    for k, fs in enumerate(np.split(np.argsort(c, kind='stable'), np.cumsum(np.bincount(c))[:-1])):
        t = UV[fs]*S; lo = np.maximum(np.floor(t.min((0, 1))).astype(int)-1, 0); hi = np.minimum(np.ceil(t.max((0, 1))).astype(int)+2, S)
        if (hi <= lo).any(): continue
        m = np.zeros((hi[1]-lo[1], hi[0]-lo[0]), np.uint8); cv2.fillPoly(m, list(np.floor(t-lo).astype(np.int32)), 1) if len(fs) < 2 else [cv2.fillConvexPoly(m, q, 1) for q in np.floor(t-lo).astype(np.int32)]
        R = M[lo[1]:hi[1], lo[0]:hi[0]]; old, cnt = np.unique(R[(m > 0) & (R >= 0)], return_counts=True)
        for o, q in zip(old, cnt):
            if q > .3*min(m.sum(), ar[o]): par[root(k)] = root(o)
        R[(m > 0)] = k; ar[k] = m.sum()
    par = np.array([root(i) for i in range(len(par))]); M = np.where(M >= 0, par[np.maximum(M, 0)], -1)
    d, (iy, ix) = ndi.distance_transform_edt(M < 0, return_indices=True); return par[c], np.where(d < 3, M[iy, ix], -1).astype(np.int64)


def pull_in(M, C, UV):
    """faces that still sample texels outside their island: shrink the UV triangle around a point inside it (blurrier, but the right colour)"""
    n = 0
    for f in range(len(UV)):
        t = UV[f]; ua = abs(np.cross(np.r_[t[1]-t[0], 0], np.r_[t[2]-t[0], 0])[2])
        if ua < 1e-12 or offchart(M, C[f], t[0], t[1], t[2]) <= .07: continue
        n += 1; A = np.r_[t, t[[1, 2, 0]]*.5+t*.5, t.mean(0)[None]]; done = False
        for k in (.75, .5, .3, .15, .05, .01):
            b = [offchart(M, C[f], *(a+(t-a)*k)) for a in A]; i = int(np.argmin(b))
            if b[i] <= .07: UV[f] = A[i]+(t-A[i])*k; done = True; break
        if not done:
            y, x = np.nonzero(M == C[f])
            if len(y): i = ((x+.5-A[6, 0]*len(M))**2+(y+.5-A[6, 1]*len(M))**2).argmin(); UV[f] = (np.array([x[i], y[i]])+.5)/len(M)
    return n


def cluster(P, X, tol):
    """same place in rest AND in every pose = one vertex (touching lips stay two)"""
    from topo import weld
    w = weld(P); o = np.argsort(w, kind='stable'); cl = np.full(len(P), -1); n = 0
    for g in np.split(o, np.flatnonzero(np.diff(w[o]))+1):
        g = list(g)
        while g:
            r = g[0]; d = np.abs(X[:, g]-X[:, r][:, None]).max((0, 2)); k = d < tol; cl[np.array(g)[k]] = n; n += 1; g = [i for i, z in zip(g, k) if not z]
    return cl


def rebuild(m, X, imp, target, size, maps=None):
    """m = Proxy mesh dict (P N uv J W F), X posed positions (poses, verts, 3), imp weight per vertex -> new mesh dict"""
    cl = cluster(m['P'], X, 1e-4*size); n = cl.max()+1; rep = np.full(n, -1); rep[cl[::-1]] = np.arange(len(cl))[::-1]
    F = cl[m['F']]; UV = m['uv'][m['F']]; ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); F, UV = F[ok], UV[ok]
    _, i, inv, c = np.unique(np.sort(F, 1), axis=0, return_index=True, return_inverse=True, return_counts=True); inv = inv.ravel()
    par = lambda f: (np.argsort(f, 1) @ [1, 3, 9]); odd = np.isin(par(F), par(np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]]))); has = np.zeros((len(i), 2), bool); has[inv, odd.astype(int)] = True
    F, UV, tw = F[i], UV[i], has.all(1).astype(np.int64)                      # a face and its reversed copy = one face with a flag
    C, M = maps if maps else charts(np.arange(n), F, UV); XX = X[:, rep].astype(float); w = np.zeros(n); np.maximum.at(w, cl, imp)
    Q, B = init(XX, F); F, UV, C, tw = run(XX, F.copy(), UV.copy(), C.astype(np.int64), tw, Q, B, w, M, (OFF*size)**2, target); fixed = pull_in(M, C, UV); print('  uv pulled back in', fixed, 'faces', flush=True)
    fn = np.cross(XX[0][F[:, 1]]-XX[0][F[:, 0]], XX[0][F[:, 2]]-XX[0][F[:, 0]]); fn /= np.linalg.norm(fn, axis=1)[:, None]+1e-20
    o = np.argsort(cl, kind='stable'); st = np.searchsorted(cl[o], np.arange(n+1)); src = np.zeros(F.shape, int)
    for f in range(len(F)):                                                  # corner normal: the Proxy normal at that vertex that fits the face best
        for k in range(3): g = o[st[F[f, k]]:st[F[f, k]+1]]; src[f, k] = g[(m['N'][g] @ fn[f]).argmax()]
    s, uv = src.ravel(), UV.reshape(-1, 2); f = np.arange(len(s)).reshape(-1, 3); t = f[tw > 0][:, ::-1]; N = np.r_[m['N'][s], -m['N'][t.ravel()*0+s[t.ravel()]]]; f = np.r_[f, np.arange(t.size).reshape(-1, 3)+len(s)]; s, uv = np.r_[s, s[t.ravel()]], np.r_[uv, uv[t.ravel()]]
    r = rep[cl[s]]; _, i, inv = np.unique(np.c_[r, np.round(uv*1e6), np.round(N*1e3)].astype(np.int64), axis=0, return_index=True, return_inverse=True); s = r[i]
    return dict(P=m['P'][s], N=N[i], uv=uv[i], J=m['J'][s], W=m['W'][s], F=inv.ravel()[f])


def unblack(E, lods):
    """LOD triangles that show never-baked black texels where the Proxy shows colour take the UV of the nearest clean Proxy triangle"""
    from scipy.spatial import cKDTree
    B = E.maps['basecolor'].max(2) <= 6; S = len(B); rng = np.random.default_rng(0)
    def sample(m, k):
        g = rng.dirichlet((1, 1, 1), k); F = m['F']; u = np.clip((np.einsum('kj,njd->nkd', g, m['uv'][F])*S).astype(int), 0, S-1); return np.einsum('kj,njd->nkd', g, m['P'][F]), B[u[..., 1], u[..., 0]]
    nor = lambda m: (lambda n: n/(np.linalg.norm(n, axis=1)[:, None]+1e-20))(np.cross(m['P'][m['F'][:, 1]]-m['P'][m['F'][:, 0]], m['P'][m['F'][:, 2]]-m['P'][m['F'][:, 0]]))
    px = E.mesh[E.px]; Q, b = sample(px, 8); T = cKDTree(Q.reshape(-1, 3)); b_ = b.ravel(); ok = np.flatnonzero(~b.any(1)); C = cKDTree(px['P'][px['F'][ok]].mean(1)); pn = nor(px)[ok]
    for k in lods:
        m = E.mesh[next(x for x in E.mesh if x.endswith(k))]; R, a = sample(m, 60); f, i = np.nonzero(a)
        if not len(f): continue
        f = f[~b_[T.query(R[f, i], k=4)[1]].any(1)]; bad = np.flatnonzero(np.bincount(f, minlength=len(m['F'])) >= 2)
        if not len(bad): continue
        c, n = m['P'][m['F'][bad]].mean(1), nor(m)[bad]; j = C.query(c, k=24)[1]; j = j[np.arange(len(bad)), ((pn[j]*n[:, None]).sum(2) > .5).argmax(1)]; v = m['F'][bad].ravel(); o = len(m['P'])
        t = px['P'][px['F'][ok[j]]]; q = m['P'][m['F'][bad]]; best = np.stack([np.linalg.norm(q-np.roll(t, r, 1), axis=2).sum(1) for r in range(3)]).argmin(0); uv = px['uv'][px['F'][ok[j]]]
        for w in ('P', 'N', 'J', 'W'): m[w] = np.r_[m[w], m[w][v]]
        m['uv'] = np.r_[m['uv'], np.concatenate([np.roll(x, r, 0) for x, r in zip(uv, best)])]; m['F'][bad] = np.arange(len(v)).reshape(-1, 3)+o; print(k, 'black triangles re-mapped', len(bad), flush=True)


def main(src, dst, lods=('LOD1', 'LOD2', 'LOD3')):
    from gfix import Edit
    from soft import View, skin
    E = Edit(src); V = View(src); m = E.mesh[E.px]; X = np.stack([m['P'] if c == 'rest@0' else skin(m, V.bones(c.split('@')[0], float(c.split('@')[1])) @ E.G.ibm) for c in POSES])
    nm = np.array([j.startswith(('eye', 'jaw', 'lip', 'tongue', 'teeth', 'tooth')) for j in E.G.jnames]); a = (m['W']*nm[m['J']]).sum(1); jc = E.H[E.ix['jaw']]; r = 1.35*max(np.linalg.norm(E.H[E.ix[q]]-jc) for q in ('eye_L', 'eye_R')); near = np.clip(1.6-np.linalg.norm(m['P']-jc, axis=1)/r, 0, .6)/.6; hd = (m['W']*np.array([j.startswith(('head', 'eye', 'jaw', 'lip', 'tongue', 'cheek', 'brow', 'nose', 'snout')) for j in E.G.jnames])[m['J']]).sum(1)
    import cells
    eye = np.isin(E.dom(m), [E.ix['eye_L'], E.ix['eye_R']]); see = np.zeros(len(eye), bool); see[m['F'][np.unique(np.concatenate([V.ids(m, c)[0] for c in cells.FACE+cells.TWIN]))].ravel()] = True
    for k in lods:
        n = next(x for x in E.mesh if x.endswith(k)); old = E.mesh[n]; T = max(len(old['F']), MIN_T[k]); w = 1+(FACE_W[k]-1)*np.maximum(np.clip(a, 0, 1), .5*near*hd); w[eye] = np.where(see[eye], EYE_W[k], .05)
        new = rebuild(m, X, w, T, E.size); new['node'] = old['node']; E.mesh[n] = new; print(n, len(old['F']), '->', len(new['F']), 'tris', len(old['P']), '->', len(new['P']), 'verts', flush=True)
    unblack(E, lods); del E.mesh[E.px]; E.save(dst)            # the Proxy accessors stay byte-identical


def test():
    g = np.linspace(-1, 1, 41); x, y = np.meshgrid(g, g); P = np.c_[x.ravel(), y.ravel(), .2*np.cos(x.ravel()*2)]; i = (np.arange(40)[:, None]*41+np.arange(40)).ravel(); F = np.r_[np.c_[i, i+1, i+42], np.c_[i, i+42, i+41]]; uv = (P[:, :2]+1)*.4+.1
    N = np.tile([0, 0, 1.], (len(P), 1)); Q = P.copy(); Q[P[:, 1] > .025, 1] += 1                      # second pose pulls the upper half away
    m = dict(P=P, N=N, uv=uv, J=np.zeros((len(P), 4), int), W=np.tile([1, 0, 0, 0.], (len(P), 1)), F=np.r_[F, F[:, ::-1]]); r = rebuild(m, np.stack([P, Q]), np.ones(len(P)), 400, 2.)
    assert len(r['F']) <= 400 and np.allclose(r['P'].min(0)[:2], -1) and np.allclose(r['P'].max(0)[:2], 1); a = np.cross(r['P'][r['F'][:, 1]]-r['P'][r['F'][:, 0]], r['P'][r['F'][:, 2]]-r['P'][r['F'][:, 0]]); assert abs(a.sum(0)).max() < 1e-9 and abs((a[:, 2] > 0).mean()-.5) < 1e-9
    assert np.abs(r['uv']-((r['P'][:, :2]+1)*.4+.1)).max() < 1e-3; print('ok', len(r['F']))


if __name__ == '__main__': test() if sys.argv[1] == '--test' else main(sys.argv[1], sys.argv[2], *([sys.argv[3].split(',')] if len(sys.argv) > 3 else []))
