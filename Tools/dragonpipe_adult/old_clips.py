"""Old ground clips on the wing with bones on the struts. Run strut_rig.py on the old model first: it carries every clip over by rotation, which misses the old look where the old fingers were bent off their struts.
Here the wing joints are turned (never stretched) until the wing skin lies as near as possible to the old model's wing. Every key is solved from the same start, so equal poses in two clips stay equal and nothing jumps. Flight clips stay as carried over.
usage: py old_clips.py <old.glb> <rigged.glb> <out.glb>      (idle2, idle3, idle4 and idle_old are dropped: one idle per model)
       py old_clips.py --strip <in.glb> <out.glb>            (only drops the extra idles)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from strut_rig import *
from fold_tight import FLIGHT
from adult_eyes import compact
EXTRA = 'idle2 idle3 idle4 idle_old'.split(); STEP = 4


class Fit:
    def __init__(s, V, w, bones, keep=.01):
        s.P, s.ibm, s.bones = V.P, V.G.ibm, bones; P, m = s.P, V.m; n = len(P.n); s.I = np.flatnonzero(w); s.I = s.I[::max(1, len(s.I)//1600)]; I = s.I
        W = np.zeros((len(I), n)); np.add.at(W, (np.arange(len(I))[:, None], m['J'][I]), m['W'][I]); s.use = np.flatnonzero(W.any(0)); s.W = W[:, s.use]; s.X = np.c_[m['P'][I], np.ones(len(I))]
        up = np.zeros((n, n), bool)
        for j in range(n):
            i = j
            while i >= 0: up[j, i] = True; i = P.par[i]
        s.U = up[np.ix_(s.use, bones)].astype(float); s.WU = s.W @ s.U; s.order = sorted(np.flatnonzero(up[:, bones].any(1)), key=lambda j: up[j].sum()); s.lam = keep*len(I)*(V.size*.1)**2

    def __call__(s, M0, target, n=25):
        """turns (matrices in the frame of each bone) that bring the skin to target; pulled a little towards no turn"""
        M = M0.copy(); T = target[s.I]; L = {j: np.linalg.inv(M0[s.P.par[j]]) @ M0[j] for j in s.order}; L0 = {j: v.copy() for j, v in L.items()}; C = np.tile(np.eye(3), (len(s.bones), 1, 1)); A = np.zeros((len(s.I), 3, 3*len(s.bones)))
        for _ in range(n):
            B = np.einsum('jab,vb->vja', (M @ s.ibm)[s.use], s.X)[..., :3]; WB = (s.W[..., None]*B).transpose(0, 2, 1); r = T-WB.sum(2); S = WB @ s.U-s.WU[:, None]*M[s.bones, :3, 3].T; x, y, z = S[:, 0], S[:, 1], S[:, 2]
            A[:, 0, 1::3], A[:, 0, 2::3] = z, -y; A[:, 1, 0::3], A[:, 1, 2::3] = -z, x; A[:, 2, 0::3], A[:, 2, 1::3] = y, -x
            turn = np.einsum('kab,kb->ka', M[s.bones, :3, :3], Q.from_matrix(C).as_rotvec()); J = A.reshape(-1, A.shape[-1]); d = np.linalg.solve(J.T @ J+s.lam*np.eye(J.shape[1]), J.T @ r.ravel()-s.lam*turn.ravel()).reshape(-1, 3); d *= min(1, .3/np.abs(d).max())
            for k, i in enumerate(s.bones): C[k] = (Q.from_matrix(C[k])*Q.from_rotvec(np.linalg.solve(M[i, :3, :3], d[k]))).as_matrix(); L[i][:3, :3] = L0[i][:3, :3] @ C[k]
            for j in s.order: M[j] = M[s.P.par[j]] @ L[j]
            if np.abs(d).max() < 3e-4: break
        return C


def off(O, N, w, c, t): e = np.linalg.norm(skin(O.m, O.P.clip(c, t) @ O.G.ibm)-skin(N.m, N.P.clip(c, t) @ N.G.ibm), axis=1)[w]/O.size*100; return [round(float(v), 2) for v in (e.mean(), np.quantile(e, .99), e.max())]


def apply(old, cur, dst):
    O, N = View(old), View(cur); G, P = N.G, N.P; assert O.P.n == P.n and np.abs(O.m['P']-N.m['P']).max() < 1e-6
    wing = np.array([n.startswith('wing_') for n in P.n]); w = (N.m['W']*wing[N.m['J']]).sum(1) > .5; bones = [i for i, n in enumerate(P.n) if n.startswith(('wing_upperarm', 'wing_forearm', 'wing_hand', 'wing_finger'))]; wb = sorted(np.flatnonzero(wing), key=lambda j: len(chain(P, j))); F = Fit(N, w, bones)
    g, b = read(cur); b = bytearray(b); g['animations'] = [a for a in g['animations'] if a['name'] not in EXTRA]; ground = [a['name'] for a in g['animations'] if a['name'] not in FLIGHT]; assert set(ground) <= set(O.G.anims)
    for an in g['animations']:
        c = an['name']
        if c in FLIGHT: continue
        ch = {(x['target']['node'], x['target']['path']): x for x in an['channels']}; tin = an['samplers'][ch[G.joints[P.ix['wing_finger_1_01_L']], 'rotation']['sampler']]['input']; ts = G._cacc(tin).ravel(); A = np.stack([P.clip(c, float(t)) for t in ts]); B = A.copy()
        K = np.unique(np.r_[np.arange(0, len(ts), STEP), len(ts)-1]); C = np.stack([F(A[k], skin(O.m, O.P.clip(c, float(ts[k])) @ O.G.ibm)) for k in K]); V = Q.from_matrix(C.reshape(-1, 3, 3)).as_rotvec().reshape(len(K), -1); V = np.stack([np.interp(np.arange(len(ts)), K, v) for v in V.T], 1).reshape(len(ts), -1, 3)
        for i in wb:
            Z = np.linalg.inv(A[:, P.par[i]]) @ A[:, i]
            if i in bones: Z[:, :3, :3] = Z[:, :3, :3] @ Q.from_rotvec(V[:, bones.index(i)]).as_matrix()
            B[:, i] = B[:, P.par[i]] @ Z
        write_tracks(g, b, G, P, an, ch, tin, B, wb)
    save(g, b, dst); H = View(dst); T = {c: float(H.G.duration(c)) for c in H.G.anims}; half = {c: (off(O, N, w, c, T[c]/2), off(O, H, w, c, T[c]/2)) for c in ground}; worst = {c: max(off(O, H, w, c, f*T[c])[0] for f in (0, .2, .4, .6, .8, 1)) for c in ground}
    print('idle, wing skin against the old model (mean, 99%, max, % of the size): carried', off(O, N, w, 'idle', 0), 'fitted', off(O, H, w, 'idle', 0)); print('mean per clip, worst of 6 times', worst)
    for c in T: assert np.abs(H.P.clip(c, .3*T[c])[~wing]-O.P.clip(c, .3*T[c])[~wing]).max() < 2e-4, c
    q = P.par[P.ix['wing_upperarm_L']]; X = lambda V, c, t: (lambda M: (np.linalg.inv(M[q]) @ M)[wing, :3, 3])(V.P.clip(c, t)); far = lambda V, c, t: round(float(np.linalg.norm(X(V, c, t)-X(V, 'idle', 0), axis=1).max())/N.size*100, 1)
    print('first/last frame against idle, old model then new (biggest wing joint distance, %)', {c: ((far(O, c, 0), far(O, c, T[c])), (far(H, c, 0), far(H, c, T[c]))) for c in ground})
    e, l = [max(np.linalg.norm(np.diff(np.stack([X(V, c, t) for t in np.arange(0, T[c], 1/30)]), axis=0), axis=2).max()/N.size*100 for c in ground) for V in (O, H)]; print('fastest wing joint per frame, old', round(e, 2), 'new', round(l, 2))


def chain(P, j): return [j]+(chain(P, P.par[j]) if P.par[j] >= 0 else [])


def save(g, b, dst):
    g['asset'].get('extras', {}).update({}); [g['asset'].get('extras', {}).pop(k, None) for k in ('idle2', 'idle3', 'idle4')]; pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True); write(dst, g, compact(g, bytes(b), {}))


def strip(src, dst):
    g, b = read(src); g['animations'] = [a for a in g['animations'] if a['name'] not in EXTRA]; save(g, b, dst); A, B = Poser(GlbRig(src)), Poser(GlbRig(dst)); assert set(A.G.anims)-set(EXTRA) == set(B.G.anims)
    for c in B.G.anims: assert max(np.abs(A.clip(c, t)-B.clip(c, t)).max() for t in np.linspace(0, float(A.G.duration(c)), 5)) < 1e-6, c
    print('stripped, left', list(B.G.anims))


if __name__ == '__main__': strip(*sys.argv[2:4]) if sys.argv[1] == '--strip' else apply(*sys.argv[1:4])
