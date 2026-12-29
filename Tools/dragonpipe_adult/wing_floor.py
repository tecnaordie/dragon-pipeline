"""Keep the wing tips above the floor in sit_down, sit, lie_down, lie, sleep and wake: both upper arms pitch up around the shoulder by the smallest angle that clears it, eased in and out.
sit gets one constant angle; sit_down ends on it and lie_down starts from it, the other clip ends stay as they were, so nothing jumps.
usage: py wing_floor.py <in.glb> <out.glb>"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from old_clips import *
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"dragonpipe"))
import wing_hits
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
GAP = .3; CLIPS = 'sit sit_down lie_down lie sleep wake'.split()


class Lift:
    def __init__(s, V):
        P, m = V.P, V.m; s.V, s.P = V, P; wing = np.array([n.startswith('wing_') for n in P.n]); paw = np.array([any(k in n for k in ('foot', 'toe', 'paw', 'claw')) and not n.startswith('wing') for n in P.n]); part = lambda b: (m['W']*b[m['J']]).sum(1) > .5
        s.up = [P.ix['wing_upperarm_'+x] for x in 'LR']; s.sub = [np.array([u in chain(P, j) for j in range(len(P.n))]) for u in s.up]; s.w = part(wing); s.y = np.quantile(skin(m, P.clip('idle', 0) @ V.G.ibm)[part(paw), 1], .005)

    def pose(s, M, a):
        M = M.copy()
        for u, sub in zip(s.up, s.sub): R = np.eye(4); R[:3, :3] = Q.from_rotvec([np.radians(a), 0, 0]).as_matrix(); c = M[u, :3, 3].copy(); R[:3, 3] = c-R[:3, :3] @ c; M[sub] = R @ M[sub]
        return M

    def low(s, M, a=0): return float((skin(s.V.m, s.pose(M, a) @ s.V.G.ibm)[s.w, 1].min()-s.y)/s.V.size*100)

    def need(s, M):
        if s.low(M) >= GAP: return 0.
        lo, hi = 0., 16.
        for _ in range(7): a = (lo+hi)/2; lo, hi = (lo, a) if s.low(M, a) >= GAP else (a, hi)
        return hi


def apply(src, dst):
    V = View(src); G, P = V.G, V.P; L = Lift(V); g, b = read(src); b = bytearray(b); wb = [int(i) for i in np.flatnonzero([n.startswith('wing_') for n in P.n])]; done = {}; hold = 0.
    for an in sorted((a for a in g['animations'] if a['name'] in CLIPS), key=lambda a: CLIPS.index(a['name'])):
        c = an['name']; ch = {(x['target']['node'], x['target']['path']): x for x in an['channels']}; tin = an['samplers'][ch[G.joints[P.ix['wing_upperarm_L']], 'rotation']['sampler']]['input']; ts = G._cacc(tin).ravel(); K = np.unique(np.r_[np.arange(0, len(ts), 2), len(ts)-1]); M = [P.clip(c, float(t)) for t in ts]; a = np.interp(np.arange(len(ts)), K, [L.need(M[k]) for k in K])
        if c == 'sit': hold = a.max(); a[:] = hold
        elif a.max() == 0 and not (hold and c in ('sit_down', 'lie_down')): continue
        else:
            n = max(6, len(ts)//8); first, last = hold if c == 'lie_down' else 0, hold if c == 'sit_down' else 0; e = np.r_[np.full(3*n, first), maximum_filter1d(a, n+1), np.full(3*n, last)]
            if last: e[-4*n:] = np.maximum(e[-4*n:], last)
            if first: e[:4*n] = np.maximum(e[:4*n], first)
            a = gaussian_filter1d(e, n/3)[3*n:-3*n]; f = np.arange(len(a))/n; S = lambda x: (lambda x: x*x*(3-2*x))(np.clip(x, 0, 1)); a = first+(a-first)*S(f); a = last+(a-last)*S(f[::-1])      # exact at both ends
        if a.max() == 0: continue
        write_tracks(g, b, G, P, an, ch, tin, np.stack([L.pose(m, x) for m, x in zip(M, a)]), wb); done[c] = round(float(a.max()), 1)
    save(g, b, dst); H = View(dst); N = Lift(H)
    for c in CLIPS:
        if c in H.G.anims: t = np.linspace(0, float(H.G.duration(c)), 25); print(c, 'lift deg', done.get(c, 0), 'lowest wing point % of size: before', round(min(L.low(P.clip(c, x)) for x in t), 2), 'after', round(min(N.low(H.P.clip(c, x)) for x in t), 2))
    E = lambda c, x: H.P.clip(c, x*float(H.G.duration(c)))[wb, :3, 3]; F = lambda c, x: P.clip(c, x*float(G.duration(c)))[wb, :3, 3]; d = lambda f, *k: round(float(np.linalg.norm(f(*k[:2])-f(*k[2:]), axis=1).max()/V.size*100), 2)
    print('joins, before and after (% of size)', {f'{p}>{q}': (d(F, p, 1, q, 0), d(E, p, 1, q, 0)) for p, q in (('idle', 'sit_down'), ('sit_down', 'sit'), ('sit', 'lie_down'), ('lie_down', 'lie'), ('sleep', 'wake'), ('wake', 'idle')) if p in H.G.anims and q in H.G.anims})
    h = [wing_hits.parts(x) for x in (G, H.G)]; print('contacts before/after', {c: tuple(max(wing_hits.touch(k, X.P.clip(c, float(t)) @ X.G.ibm) for t in np.linspace(0, float(G.duration(c)), 9)) for k, X in zip(h, (V, H))) for c in done})


if __name__ == '__main__': apply(*sys.argv[1:3])
