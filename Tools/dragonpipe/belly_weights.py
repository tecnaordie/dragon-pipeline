"""The belly must follow the spine, not the legs. Where the belly midline was bound to the thighs and upper arms it creased into flat plates as soon as a leg moved.
The belly midline gets spine weights, legs and flanks keep theirs, and everything between is filled smoothly over the surface (harmonic weights). All LODs, weights only.
usage: py belly_weights.py <in.glb> <out.glb>      prints the leg share on the midline before and after (tail to chest)"""
import sys, numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from gfix import Edit, weld
LOW = ('forearm', 'hand', 'elbow', 'shin', 'foot', 'ball', 'knee', 'heel', 'toe', 'claw')
LIMB = ('thigh', 'shin', 'foot', 'ball', 'toe', 'claw', 'upperarm', 'forearm', 'hand', 'clavicle', 'knee', 'elbow', 'hip', 'shoulder', 'heel')


def trunk(E, z):
    """spine weights at depth z, with a share of the breathing bones"""
    k = [n for n in ('pelvis', 'spine_01', 'spine_02', 'spine_03', 'spine_05', 'neck_01') if n in E.ix]; c = E.H[[E.ix[n] for n in k], 2]; W = np.zeros((len(z), len(E.G.jnames)))
    for i, n in enumerate(k): W[:, E.ix[n]] = np.interp(z, c, np.eye(len(k))[i])
    for n in ('belly_breath', 'chest_breath'):
        if n in E.ix: g = .3*np.exp(-((z-E.H[E.ix[n], 2])/(.45*(c[-1]-c[0])))**2); W *= 1-g[:, None]; W[:, E.ix[n]] += g
    return W


def fix(E, m, soft=.5):
    H = lambda n: E.H[E.ix[n]]; P = m['P']; w = weld(P); n = w.max()+1; Q = np.zeros((n, 3)); Q[w] = P; W = np.zeros((n, len(E.G.jnames))); A = np.zeros((len(P), W.shape[1])); np.add.at(A, (np.arange(len(P))[:, None], m['J']), m['W']); np.add.at(W, w, A); W /= W.sum(1, keepdims=True)
    L = np.array([b.startswith(LIMB) for b in E.G.jnames]); hx = min(abs(H('thigh_L')[0]), abs(H('upperarm_L')[0])); z0, z1 = H('pelvis')[2], H('upperarm_L')[2]; top = H('spine_02')[1]; x, y, z = Q.T
    low = W[:, np.array([b.startswith(LOW) for b in E.G.jnames])].sum(1) > .15                                                   # skin of the lower legs is never belly: thick legs reach the midline and would be torn to shards
    c = np.linspace(z0-.25*(z1-z0), z1+.55*(z1-z0), 30); a = (np.abs(x) < .4*hx) & ~low; yb = np.full(len(c), np.nan)                       # belly line: lowest midline point along the body
    for i, k in enumerate(c):
        q = a & (np.abs(z-k) < .04) & (y < top) & (y > top-1.6*(top-E.belly))
        if q.any(): yb[i] = y[q].min()
    ok = np.isfinite(yb); b = np.interp(z, c[ok], yb[ok]); inz = (z > c[0]) & (z < c[-1])
    mid = inz & (np.abs(x) < .45*hx) & (y < b+.35*(top-b)) & (y > b-.04) & ~low                                                         # becomes spine
    free = inz & (y < b+.75*(top-b)) & (y > b-.03) & (np.abs(x) < 1.25*hx) & ~mid & ~low                                                   # filled in between
    fade = np.clip(np.minimum((z-c[0]), (c[-1]-z))/(.18*(z1-z0)), 0, 1)[:, None]; T = W.copy(); T[mid] = (W*(1-fade)+trunk(E, z)*fade)[mid]
    F = w[m['F']]; e = np.unique(np.sort(np.r_[F[:, :2], F[:, 1:], F[:, ::2]], 1), axis=0); e = e[e[:, 0] != e[:, 1]]; v = 1/(np.linalg.norm(Q[e[:, 0]]-Q[e[:, 1]], axis=1)+1e-4); K = coo_matrix((np.r_[v, v], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); D = np.asarray(K.sum(1)).ravel()+1e-9; f = np.flatnonzero(free); g = np.flatnonzero(~free)
    lim = np.clip((b-y)/.03+np.abs(x)/hx-.45, 0, None)*soft+.02                                                                   # a little pull to the old weights, growing toward the legs
    M = diags(D[f]*(1+lim[f]))-K[f][:, f]; T[f] = splu(M.tocsc()).solve(K[f][:, g] @ T[g]+(D[f]*lim[f])[:, None]*W[f]); T = np.clip(T, 0, None)
    for s, q in ((1, '_R'), (-1, '_L')): j = L & np.array([k.endswith(q) for k in E.G.jnames]); T[np.ix_(free | mid, j)] *= np.clip(1-s*x[free | mid]/(.4*hx), 0, 1)[:, None]   # no weight from the leg of the other side
    t = T[w]; J = np.argsort(-t, 1)[:, :4]; V = np.take_along_axis(t, J, 1); ch = (free | mid)[w]; m['J'][ch] = J[ch]; m['W'][ch] = (V/V.sum(1, keepdims=True))[ch]; near = mid & (np.abs(x) < .35*hx); q = near[w]; return (A[q][:, L].sum(1).mean(), t[q][:, L].sum(1).mean(), int(ch.sum())) if q.any() else None


if __name__ == '__main__':
    E = Edit(sys.argv[1]); p = E.mesh[E.px]['P']; hx = abs(E.H[E.ix['thigh_L'], 0]); z0, z1 = E.H[E.ix['pelvis'], 2], E.H[E.ix['upperarm_L'], 2]; a = (np.abs(p[:, 0]) < .3*hx) & (p[:, 2] > z0) & (p[:, 2] < z1); lo = [p[a & (np.abs(p[:, 2]-k) < .03), 1].min() for k in np.linspace(z0, z1-.1*(z1-z0), 8) if (a & (np.abs(p[:, 2]-k) < .03)).any()]; E.belly = float(np.median(lo))
    r = {k.rsplit('_', 1)[-1]: fix(E, m) for k, m in E.mesh.items()}; E.save(sys.argv[2]); print(sys.argv[1].split('/')[-1][:-4], 'leg share on the belly midline before, after, vertices changed:', {k: v and tuple(np.round(v, 2).tolist()) for k, v in r.items()}); assert all(v is None or v[1] < .3 for v in r.values())
