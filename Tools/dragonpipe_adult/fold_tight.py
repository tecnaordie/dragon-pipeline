"""Compact closed wings for a finished adult: elbow and wrist shut, fan nearly closed, fingers along the back towards the tail. Clip data only (mesh, weights, bones and clip lengths stay).
One fold is solved per resting body (idle+walk+run, sit, lie, sleep); every ground clip gets the change old fold -> new fold on top of its own small wing motion. Resting transitions blend the
changes with the same timing rest_clips.py used; roar, takeoff and land leave the fold as the wings open; flight clips stay.
usage: py fold_tight.py <in_game.glb> <out_game.glb> [a=lo:hi ...]      (numbers = search range of one parameter, for a model that needs it; from=<solved.glb> reuses its folds and only writes the clips again)
check: fold_check.py <old.glb> <new.glb>"""
import os, sys, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parent.parent/'dragonpipe')]
import json
from scipy.ndimage import gaussian_filter1d
from fold_solve import *
import rest_clips as RC
FLIGHT = 'wing_flap_loop glide hover dive bank_l bank_r'.split(); OPENS = 'roar takeoff land'.split()
# a upper arm above the back direction, e angle left at the elbow, g leading finger below the back direction, y tips outwards, l lower edge outwards, h hand turned in, c finger joints curl down, s fingers splay sideways, w forearm (wrist) turned out, o1.. share of each finger gap that stays open, lowest gap first (skin tied to one finger needs room or it sticks out over the next)
NAMES = 'a e g y l h c s w'.split(); BOX = dict(a=(-25, 25), e=(16, 34), g=(-10, 26), y=(-5, 30), l=(-8, 45), h=(-15, 45), c=(0, 5), s=(-6, 6), w=(-5, 25), o=(.05, .6)); START = [0, 26, 12, 12, 10, 8, 2, 0, 5]; TILT = dict(sit=-38, lie=-18, sleep=-18)   # g may go up this far where the chest is pitched


class Tight(Fold):
    def world(s, x):
        (a, e, g, y, l, hi, c, sp, w), op = x[:9], x[9:]; P = s.P; aim, turn = {}, {}
        for q, m in (('L', 1), ('R', -1)):
            n0, e0, phi, up = s.d[q]; psi, lam = np.radians(y), np.radians(l); b = np.array([m*np.sin(psi), 0, -np.cos(psi)]); T = np.array([-m*np.sin(lam), np.cos(lam), 0]); T = unit(T-b*(T @ b)); r = np.radians(a); d = np.cos(r)*b+np.sin(r)*T
            sg = np.sign(phi[np.abs(phi).argmax()]); o = np.argsort(np.abs(phi)); p0 = phi[o[0]]; lead = o[-1]; F = np.zeros(s.k); F[o] = p0+np.r_[0, np.cumsum(np.diff(phi[o])*op)]; t = e-a-g-abs(F[lead]-p0); D = sg*t+F-p0-phi
            cc = np.cross(b, T)*s.sign(q); A0 = frame(d, cc) @ frame(up, n0).T; turn['wing_forearm_'+q] = A0.T @ rot(T, m*w) @ A0 @ rot(n0, e0-np.sign(e0)*e); A = A0 @ turn['wing_forearm_'+q]; aim['wing_upperarm_'+q] = ('wing_forearm_'+q, d, n0, cc); turn['wing_hand_'+q] = A.T @ rot(T, m*(hi-w)) @ A @ rot(n0, D[lead])
            for f in range(s.k):
                v = unit(P.H[P.ix[f'wing_finger_{f+1}_02_{q}']]-P.H[P.ix['wing_hand_'+q]]); turn[f'wing_finger_{f+1}_01_{q}'] = rot(n0, D[f]-D[lead]) @ rot(np.cross(n0, v), sp*(list(o).index(f)/max(s.k-1, 1)-.5))
                for j in (2, 3): turn[f'wing_finger_{f+1}_0{j}_{q}'] = rot(n0, -sg*c)
        return P.solve(turn, aim, ())


class Close(Solver):
    def __init__(s, G, bodies, box, floor=None):
        super().__init__(G, bodies, floor); s.F = Tight(s.P); s.box(box)
        ix = s.P.ix; s.leg = [(ix['seat'], ix['stirrup_'+q]) for q in 'LR'] if 'seat' in ix and 'stirrup_L' in ix else []

        ph = {q: s.F.d[q][2] for q in 'LR'}; m = s.pt[0]; d = np.array(s.P.n)[m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]]; s.fan = {}
        for q in 'LR': f = int(np.abs(ph[q]).argmax())+1; s.fan[q] = f, np.flatnonzero([n.startswith(('wing_finger', 'wing_membrane')) and n[-1] == q and not n.startswith((f'wing_finger_{f}_', 'wing_membrane_1_')) for n in d])
        s.out = np.flatnonzero([n.startswith('wing_') and n[5:9] not in ('scap', 'root') for n in d])

    def box(s, box): s.names = NAMES+[f'o{i+1}' for i in range(s.F.k-1)]; s.lo, s.hi = np.array([box.get(n, box['o'] if n[0] == 'o' else None) for n in s.names], float).T

    def poke(s, M, V):
        """how far membrane sticks out over the leading finger, share of the size"""
        r = 0.; H = lambda n, q: M[s.P.ix[f'{n}_{q}'], :3, 3]
        for q, (f, m) in s.fan.items():
            h, a, b = H('wing_hand', q), H(f'wing_finger_{f}_02', q), H(f'wing_finger_{f}_03', q); i = s.P.ix['wing_hand_'+q]; n = M[i, :3, :3] @ s.P.rest[i, :3, :3].T @ s.F.d[q][0]; d = unit(b-h); u = unit(np.cross(n, d))*np.sign(s.F.d[q][2][f-1]); p = np.stack([h, a, b, b+(b-a)])-h; v = V[m]-h; x = v @ d; o = np.argsort(p @ d)
            r = max(r, float(np.percentile((v @ u-np.interp(x, (p @ d)[o], (p @ u)[o]))[x > .1*s.size], 99.5)))
        return r/s.size

    def of(s, B, M, skins=False):
        """(body hits, wing-wing hits, skin crossings above the sculpt, height over the shoulder, half width, vertices under the floor, wing vertices in the rider's legs, membrane over the leading finger) of a posed model"""
        m, E, T, body = s.pt; V = np.ascontiguousarray(skin(m, M @ s.G.ibm)); b = sum(int(wing_hits.hits(V[e[:, 0]], V[e[:, 1]], V[body])) for e in E.values()); o = int(wing_hits.hits(V[E['L'][:, 0]], V[E['L'][:, 1]], V[T['R']])); q = V[s.out]; sh = B[[s.P.ix['wing_upperarm_L'], s.P.ix['wing_upperarm_R']], :3, 3].mean(0); r = 0
        for i, j in s.leg: p0, d = B[i, :3, 3], B[j, :3, 3]-B[i, :3, 3]; u = np.clip((q-p0) @ d/(d @ d), 0, 1); r += int((np.linalg.norm(q-p0-u[:, None]*d, axis=1) < .018*s.size).sum())
        return np.array([b, o, sum(int(s.W.hits(M, k).sum()) for k in 'LR')-s.b0[0] if skins else 0, (np.percentile(q[:, 1], 99)-sh[1])/s.size, np.percentile(np.abs(q[:, 0]-sh[0]), 98)/s.size, 0 if s.floor is None else (q[:, 1] < s.floor).sum(), r, s.poke(M, V)], float)

    def terms(s, x): L = s.F.local(x); R = np.array([s.of(B, s.F.put(B, L)) for B in s.B]); return (R.mean(0)+R.max(0))/2      # the worst frame counts: a swinging tail or a floor met on the way down

    def cost(s, x, x1=None):
        b, o, c, up, out, fl, r, pk = s.terms(x); fan = sum(np.abs(np.diff(np.sort(np.abs(s.F.d['L'][2]))))*x[9:]); h = b+3*o; return .02*min(h, 40)+.012*h+.02*min(o, 40)+4*max(up-.07, 0)+16*max(out-.115, 0)+.05*min(fl, 30)+.01*fl+.012*r+20*max(pk-s.pk0, 0)+.014*fan+.004*max(0, -x[2])+.01*max(0, -x[0]-x[2]-18)+(0 if x1 is None else .2*np.abs((x-x1)/(s.hi-s.lo)).sum())

    def refine(s, best, n, r, x1=None):
        w = s.hi-s.lo; step = .25
        for i in range(n):
            x = np.clip(best[1]+r.normal(size=len(w))*(r.random(len(w)) < .35)*step*w, s.lo, s.hi); c = s.cost(x, x1)
            if c < best[0]: best = c, x
            elif i % 25 == 24: step *= .82
        return best

    def near(s, x, n=240): return s.refine((s.cost(x, x), x), n, np.random.default_rng(0), x)

    def search(s, extra=()):
        """many starts, the best four are worked out, the best one is finished"""
        r = np.random.default_rng(1); k = s.F.k-1; w = s.hi-s.lo; X = [np.clip(x, s.lo, s.hi) for x in (np.r_[START, np.full(k, .15)], *(np.r_[a, 33, -6, 28, -8, h, 0, 1.5, 17, np.full(k, o)] for a in (-10, 15) for h in (25, 40) for o in (.12, .35)), *extra)]+[s.lo+w*r.random(len(w))*np.r_[np.ones(9), np.full(k, .5)] for _ in range(130)]; top = sorted(((s.cost(x), x) for x in X), key=lambda q: q[0])[:4]
        return s.refine(min((s.refine(q, 130, r) for q in top), key=lambda q: q[0]), 180, r)


LEAD = 4      # frames: the wings lift before the hips reach the floor, and stay lifted a little longer when rising


def apply(src, dst, reuse=None, **box):
    G = GlbRig(src); P = Poser(G); box = {**BOX, **box}; g0 = P.H[P.ix['root'], 1]; key = [P.clip(*q) for q in (('idle', 0), ('sit', 0), ('lie', 0), ('sleep', 0))]; go = [P.clip(c, float(t)) for c in ('walk', 'run') for t in np.linspace(0, G.duration(c), 5)[:4]]; S = Close(G, [key[0], go[1], go[6]], box); size = S.size; S.floor = g0+.15*size; S.pk0 = max(.014, 1.1*S.of(key[0], key[0])[7])   # standing: tips stay above the hocks
    old = json.loads(json.dumps(read(reuse)[0]['asset']['extras']['fold_tight'])) if reuse else None      # an earlier solution, only the clips are written again
    if old: x = np.array(old[0]); c = 0.
    else: c, x = S.search(); S.B = [key[0], *go]; c, x = S.near(x, 150)
    print('   cost', round(c, 2)); X_ = [x]; name = pathlib.Path(src).name[:-9]; loc = lambda M: {i: np.linalg.inv(M[P.par[i]]) @ M[i] for i in S.F.bones}
    say = lambda t, M, B: print(f'   {t}', dict(zip('body wing skins up out floor rider poke'.split(), S.of(B, M, True).round(3).tolist())), flush=True)
    print(name, 'idle', x.round(2).tolist(), flush=True); S.floor = g0+.004*size
    for k in (1, 2, 3):
        if old: X_.append(np.array(old[k])); continue
        S.B = [key[k], *(P.clip(d, q*G.duration(d)) for d, q in {1: [('sit_down', .8)], 2: [('lie_down', .8)], 3: []}[k])]; S.box({**box, 'g': (min(box['g'][0], TILT[('sit', 'lie', 'sleep')[k-1]]), box['g'][1])}); r = S.near(X_[0]); r = (S.cost(r[1]), r[1]); r = r if r[0] < 1.1*c+.1 else min(r, S.search((r[1], X_[-1])), key=lambda q: q[0]); X_.append(r[1]); print(f'   {("sit", "lie", "sleep")[k-1]} cost {r[0]:.2f} {r[1].round(2).tolist()}', flush=True)
    L0, L1 = [loc(M) for M in key], [S.F.local(x) for x in X_]
    for k, n in enumerate(('idle', 'sit', 'lie', 'sleep')): say(n+' was', key[k], key[k]); say(n+' now', S.F.put(key[k], L1[k]), key[k])
    # the change per bone and key: turn after the old one, shift in the parent
    rv = {i: np.stack([Q.from_matrix(L0[k][i][:3, :3].T @ L1[k][i][:3, :3]).as_rotvec() for k in range(4)]) for i in S.F.bones}; sh = {i: np.stack([L1[k][i][:3, 3]-L0[k][i][:3, 3] for k in range(4)]) for i in S.F.bones}
    for i in rv:                                                             # neighbouring keys turn the same way round
        for k in (1, 2, 3):
            v, a = rv[i][k], np.linalg.norm(rv[i][k])
            if a > 1e-6 and np.linalg.norm(v-2*np.pi*v/a-rv[i][k-1]) < np.linalg.norm(v-rv[i][k-1]): rv[i][k] = v-2*np.pi*v/a
    place = dict(upperarm=0, forearm=.3, hand=.55); ang = lambda R: np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1)-1)/2, -1, 1))); probe = [P.ix[f'{k}_{q}'] for q in 'LR' for k in ('wing_upperarm', 'wing_forearm', 'wing_hand', *(f'wing_finger_{f}_01' for f in range(1, S.F.k+1)))]
    g, b = read(src); b = bytearray(b); par = P.par; new = {}
    for an in g['animations']:
        cl = an['name']
        if cl in FLIGHT: continue
        ch = {(q['target']['node'], q['target']['path']): q for q in an['channels']}; tin = an['samplers'][ch[G.joints[probe[0]], 'rotation']['sampler']]['input']; ts = G._cacc(tin).ravel(); M = np.stack([P.clip(cl, float(t)) for t in ts]); L = {i: np.linalg.inv(M[:, par[i]]) @ M[:, i] for i in S.F.bones}; w = np.ones(len(ts)); at = lambda i: np.zeros(len(ts))
        if cl in ('sit', 'lie', 'sleep'): at = lambda i, v=dict(sit=1., lie=2., sleep=3.)[cl]: np.full(len(ts), v)
        elif cl in ('sit_down', 'lie_down', 'wake'):
            N = round(ts[-1]*30); f = getattr(RC, cl); us = [f(float(np.clip(t*30+(-LEAD if cl == 'wake' else LEAD), 0, N)), N)[0] for t in ts]; at = lambda i: np.clip([u('wing', place.get(P.n[i].split('_')[1], 0 if P.n[i].startswith(('wing_scapula', 'wing_root')) else .9)) for u in us], 0, 3)
        elif cl in OPENS:
            far = np.mean([ang(np.einsum('ji,fjk->fik', L0[0][i][:3, :3], L[i][:, :3, :3])) for i in probe], 0); u = np.clip((far-1)/(.8*far.max()-1), 0, 1); w = 1-u*u*(3-2*u); m = 8; w = np.clip(gaussian_filter1d(np.pad(w, m, 'reflect', reflect_type='odd'), 2.5)[m:-m], 0, 1)      # no snap; first and last frame exact
        A = M.copy()
        for i in S.F.bones:
            v = at(i); k = np.minimum(v.astype(int), 2); f = (v-k)[:, None]; R = L[i][:, :3, :3] @ Q.from_rotvec(w[:, None]*(rv[i][k]*(1-f)+rv[i][k+1]*f)).as_matrix(); t = L[i][:, :3, 3]+w[:, None]*(sh[i][k]*(1-f)+sh[i][k+1]*f); q = Q.from_matrix(R).as_quat()
            for j in range(1, len(q)): q[j] *= -1 if q[j] @ q[j-1] < 0 else 1
            Z = np.tile(np.eye(4), (len(ts), 1, 1)); Z[:, :3, :3] = R; Z[:, :3, 3] = t; A[:, i] = A[:, par[i]] @ Z; n = G.joints[i]
            for path, val in (('rotation', q), ('translation', t)):
                if path == 'translation' and (n, path) not in ch and np.abs(t-P_rest(G, n)).max() < 1e-6: continue
                an['samplers'].append(dict(input=tin, output=add_acc(g, b, val.astype(np.float32), 5126, 'VEC4' if path == 'rotation' else 'VEC3'), interpolation='LINEAR'))
                if (n, path) in ch: ch[n, path]['sampler'] = len(an['samplers'])-1
                else: an['channels'].append(dict(sampler=len(an['samplers'])-1, target=dict(node=n, path=path)))
        used = sorted({q['sampler'] for q in an['channels']}); an['samplers'] = [an['samplers'][u] for u in used]; [q.update(sampler=used.index(q['sampler'])) for q in an['channels']]; new[cl] = ts, A
    g['asset']['extras'] = {**g['asset'].get('extras', {}), 'fold_tight': [np.round(x, 3).tolist() for x in X_]}; pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True); write(dst, g, RC.compact(g, bytes(b), {}))
    H = Poser(GlbRig(dst)); assert H.n == P.n and list(H.G.anims) == list(G.anims)
    for cl, (ts, A) in new.items(): assert np.abs(np.stack([H.clip(cl, float(t)) for t in ts])-A).max() < 3e-3, cl


def P_rest(G, n): return np.array(G.nodes[n].get('translation', [0, 0, 0]), float)


if __name__ == '__main__': apply(*sys.argv[1:3], **{'reuse' if k == 'from' else k: v if k == "from" else tuple(float(z) for z in v.split(':')) for k, v in (q.split('=') for q in sys.argv[3:])})
