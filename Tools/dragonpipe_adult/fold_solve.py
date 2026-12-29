"""Closed wing of a finished adult: upper arm back along the flank, forearm folded forward on top of it, fingers back in a nearly shut fan. All joints turn inside one wing plane,
so no finger can pass another. Seven numbers, searched per model: no contact with the body, fewest crossings of the membrane with itself, wrist low, wing close to the body.
  a = upper arm above the back direction, e = angle left at the elbow, t = trailing finger away from the forearm, k = share of the fan that stays open, y = tips outwards, l = lower edge outwards, h = hand turned in towards the tail   (degrees, k 0..1)
usage: py fold_solve.py <in_game.glb> <out_game.glb>        module: Fold(P).local(x) -> local matrices of the wing bones, Solver.search()"""
import os, sys, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent/'dragonpipe'))
from glbskin import GlbRig
from rigposes import Poser, rot, unit, skin, frame
from wing_self import Wing
from wing_fold import Panels
import wing_hits
from scipy.spatial.transform import Rotation as Q
from mh_common import read, write, add_acc
FLY = 'wing_flap_loop glide hover dive bank_l bank_r sleep'.split()
LO, HI = np.array([-12, 32, 2, .16, 0, -5., -10]), np.array([38, 62, 30, .5, 25, 40., 45]); X0 = np.array([12, 45, 8, .3, 6, 14., 0]); N = len(X0)


class Fold:
    def __init__(s, P):
        s.P = P; s.Z = Panels(P); ix, H = P.ix, P.H; s.k = max(int(n.split('_')[2]) for n in P.n if n.startswith('wing_finger_')); s.bones = [i for i, n in enumerate(P.n) if n.startswith('wing_')]; s.d = {}
        for q in 'LR':
            h = lambda n: H[ix[n+'_'+q]]; up, fo = h('wing_forearm')-h('wing_upperarm'), h('wing_hand')-h('wing_forearm'); g = [h(f'wing_finger_{f}_02')-h('wing_hand') for f in range(1, s.k+1)]; n0 = unit(np.cross(h('wing_hand')-h('wing_upperarm'), np.mean(g, 0)))
            ang = lambda a, b: np.degrees(np.arctan2(n0 @ np.cross(a, b), a @ b-(a @ n0)*(b @ n0))); phi = np.array([ang(-fo, v) for v in g]); s.d[q] = n0, ang(fo, -up), phi, up

    def world(s, x):
        """the fold on the resting body"""
        a, e, t, k, y, l, hi = x; P = s.P; aim, turn = {}, {}
        for q, m in (('L', 1), ('R', -1)):
            n0, e0, phi, up = s.d[q]; psi, lam = np.radians(y), np.radians(l); b = np.array([m*np.sin(psi), 0, -np.cos(psi)]); T = np.array([-m*np.sin(lam), np.cos(lam), 0]); T = unit(T-b*(T @ b)); r = np.radians(a); d = np.cos(r)*b+np.sin(r)*T
            turn['wing_forearm_'+q] = rot(n0, e0-np.sign(e0)*e); sg = np.sign(phi[np.abs(phi).argmax()]); o = np.argsort(np.abs(phi)); p0 = phi[o[0]]; D = sg*t+(phi-p0)*k-phi; lead = o[-1]
            c = np.cross(b, T)*s.sign(q); A = frame(d, c) @ frame(up, n0).T @ turn['wing_forearm_'+q]; aim['wing_upperarm_'+q] = ('wing_forearm_'+q, d, n0, c)
            turn['wing_hand_'+q] = A.T @ rot(T, m*hi) @ A @ rot(n0, D[lead]); turn.update({f'wing_finger_{f+1}_01_{q}': rot(n0, D[f]-D[lead]) for f in range(s.k)})
        return P.solve(turn, aim, ())

    def sign(s, q):
        """which way the plane normal must point so that the forearm folds up, not down"""
        n0, e0, *_ = s.d[q]; return np.sign(e0)

    def local(s, x, skins=True):
        W = s.world(x); W = s.Z.fix(W) if skins else W; return {i: np.linalg.inv(W[s.P.par[i]]) @ W[i] for i in s.bones}

    def put(s, W, L):
        W = W.copy()
        for i in s.bones: W[i] = W[s.P.par[i]] @ L[i]
        return W


class Solver:
    def __init__(s, G, bodies, floor=None):
        """bodies: world poses the fold must fit (idle, or lying with the tail round), floor: lowest height allowed"""
        s.G = G; s.P = P = Poser(G); s.F = Fold(P); s.B = bodies; s.pt = wing_hits.parts(G); s.W = Wing(G, 'LOD2'); s.floor = floor; m = s.pt[0]; s.size = float(np.ptp(m['P'], axis=0).max()); d = m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]
        s.wv = {k: v[np.isin(d, [i for i in s.F.bones if P.n[i][5:10] not in ('scapu', 'root_', 'root')])] for k, v in m.items() if k in 'PJW'}; s.n = 0; s.b0 = [sum(int(s.W.hits(P.rest, q).sum()) for q in 'LR')]

    def terms(s, x, skins=True):
        L = s.F.local(x, skins); r = np.zeros(6); s.n += 1
        for B in s.B:
            M = s.F.put(B, L); b, o = wing_hits.touch(s.pt, M @ s.G.ibm, True); q = skin(s.wv, M @ s.G.ibm); sh = B[[s.P.ix['wing_upperarm_L'], s.P.ix['wing_upperarm_R']], :3, 3].mean(0); r += [b+o, sum(int(s.W.hits(M, k).sum()) for k in 'LR')-s.b0[0], (np.percentile(q[:, 1], 99)-sh[1])/s.size, np.percentile(np.abs(q[:, 0]-sh[0]), 98)/s.size, 0 if s.floor is None else (q[:, 1] < s.floor).sum(), s.dip(M)]
        return r/len(s.B)

    def dip(s, M):
        """how far the fingers point down, degrees"""
        d = np.mean([unit(M[s.P.ix[f'wing_finger_{f}_03_{q}'], :3, 3]-M[s.P.ix['wing_hand_'+q], :3, 3]) for f in range(1, s.F.k+1) for q in 'LR'], 0); return -np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2])))

    def cost(s, x, x1=None):
        h, c, up, out, fl, dip = s.terms(x); return .03*min(h, 40)+.003*h+.0003*max(c, 0)+6.*max(up-.09, 0)+4.*max(out-.13, 0)+.03*fl+.03*max(0, dip-20)+.03*max(0, 4-dip)+(0 if x1 is None else .25*np.abs((x-x1)/(HI-LO)).sum())

    def search(s, x0=X0, n=260, near=False, seed=0):
        r = np.random.default_rng(seed); x1 = np.array(x0, float) if near else None; best = min(((s.cost(x, x1), x) for x in ([np.array(x0, float)] if near else [X0, *(LO+(HI-LO)*r.random((30, N)))])), key=lambda q: q[0]); step = .25
        for i in range(n):
            x = np.clip(best[1]+r.normal(size=N)*(r.random(N) < .5)*step*(HI-LO), LO, HI); c = s.cost(x, x1)
            if c < best[0]: best = c, x
            elif i % 25 == 24: step *= .82
        return best


def apply(src, dst, n=320, seeds=2):
    """solves the closed wing on the idle body and puts it into every clip in place of the old idle fold. Where a clip opens the wings (takeoff, land) the change fades with the way the wings are open; flight clips stay"""
    G = GlbRig(src); P = Poser(G); I = P.clip('idle', 0); W0 = [P.clip(c, float(t)) for c in ('walk', 'run') for t in np.linspace(0, G.duration(c), 3)[:2]]; S = Solver(G, [I]); best = min((S.search(n=n, seed=k) for k in range(seeds)), key=lambda q: q[0]); S.B = [I, *W0]; c, x = S.search(best[1], 120, True); L1 = S.F.local(x)
    g, b = read(src); b = bytearray(b); par = P.par; note = []; L0 = {i: np.linalg.inv(I[par[i]]) @ I[i] for i in S.F.bones}; D = {i: L0[i][:3, :3].T @ L1[i][:3, :3] for i in S.F.bones}; ang = lambda R: np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1)-1)/2, -1, 1))); key = [P.ix[f'{k}_{q}'] for q in 'LR' for k in ('wing_upperarm', 'wing_forearm', 'wing_hand', *(f'wing_finger_{f}_01' for f in range(1, S.F.k+1)))]
    for an in g['animations']:
        if an['name'] in FLY: continue
        ch = {(q['target']['node'], q['target']['path']): q for q in an['channels']}; tin = an['samplers'][ch[G.joints[key[0]], 'rotation']['sampler']]['input']; ts = G._cacc(tin).ravel(); M = np.stack([P.clip(an['name'], float(t)) for t in ts]); L = {i: np.linalg.inv(M[:, par[i]]) @ M[:, i] for i in S.F.bones}
        far = np.mean([ang(np.einsum('ji,fjk->fik', L0[i][:3, :3], L[i][:, :3, :3])) for i in key], 0); u = np.clip((far-1)/(.35*far.max()-1), 0, 1) if far.max() > 10 else np.clip((far-6)/24, 0, 1); w = 1-u*u*(3-2*u);   # roar, takeoff, land: back on the old open pose early, half-kept folds pushed the wrists through the head
        note.append(f"{an['name']} {w.min():.2f}-{w.max():.2f}")
        if w.max() == 0: continue
        for i in S.F.bones:
            q = (Q.from_matrix(L[i][:, :3, :3])*Q.from_rotvec(np.outer(w, Q.from_matrix(D[i]).as_rotvec()))).as_quat(); t = L[i][:, :3, 3]+w[:, None]*(L1[i][:3, 3]-L0[i][:3, 3])
            for f in range(1, len(q)): q[f] *= -1 if q[f] @ q[f-1] < 0 else 1
            for path, v, v0 in (('rotation', q, None), ('translation', t, L[i][:, :3, 3])):
                if v0 is not None and np.abs(v-v0).max() < 1e-6: continue
                an['samplers'].append(dict(input=tin, output=add_acc(g, b, v.astype(np.float32), 5126, 'VEC4' if path == 'rotation' else 'VEC3'), interpolation='LINEAR')); j = G.joints[i]
                if (j, path) in ch: ch[j, path]['sampler'] = len(an['samplers'])-1
                else: an['channels'].append(dict(sampler=len(an['samplers'])-1, target=dict(node=j, path=path)))
    g['asset']['extras'] = dict(fold=np.round(x, 3).tolist()); write(dst, g, b); print(pathlib.Path(src).name[:-9], 'cost', round(c, 3), 'fold', x.round(2).tolist(), 'body, self, up, out, floor, dip', S.terms(x).round(2).tolist(), '\n   share of the new fold:', ', '.join(note), flush=True)
    H = Poser(GlbRig(dst)); J = H.clip('idle', 0); assert np.abs(J-S.F.put(I, L1)).max() < 2e-3


if __name__ == '__main__': apply(sys.argv[1], sys.argv[2])
