"""The raised Z fold ("Bekleme 4") as THE closed wing: `idle` gets it with its slow breath, walk, run, resting, waking, take-off, landing and every other ground clip get the same fold, so nothing jumps; flight clips stay.
Run strut_rig.py first. One fold is solved per resting body (idle+walk+run, sit, lie, sleep), as near as possible to the approved Night / DragonA fold and free of the body, the other wing, the floor and the rider's legs.
The old idle stays as `idle_old`; the trial clips idle2, idle3, idle4 are dropped.
usage: py strut_fold.py <rigged.glb> <out.glb> [name=value ...]      value = start of a fold number (fixed with "!": a=30!), sit.a=.. / lie.a=.. / sleep.a=.. for one body"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from idle2 import *
from fold_tight import *
import fold_tight as FT, wing_hits
# the reference fold (night idle4 as it looked with the bones on the struts), measured on the new rig
BASE = dict(a=38.1, e=55.3, g1=-2.2, g2=25, g3=40.9, d1=6.9, d2=4.1, d3=-2, y=.9, l=-1.8, h=10.6, w=7.9, sag=0, right=dict(a=-3, e=3, g2=3, g3=4), breath=(1.5, 1, 1))
# hatchlings: a big head or mane sits where the adult wrist goes, so the same fold lies lower, further back and a little wider (chosen by eye from a grid of 24)
HATCH = {**BASE, **dict(a=28, e=45, g1=-8, g2=18, g3=35, y=28, w=0)}
FREE = 'a e g1 g2 g3 d1 y l h w'.split(); WIDE = np.array([18, 18, 12, 12, 12, 5, 14, 14, 14, 12.]); KEYS = 'idle sit lie sleep'.split()


class Raise(Close):
    def __init__(s, G, bodies): super().__init__(G, bodies, {**BOX}); s.F = Shut(s.P); s.fix = {}; s.pk0 = .02

    def p(s, x, base): return {**base, **dict(zip(FREE, map(float, x))), **s.fix}

    def cost(s, x, base, x0, why=False):
        L = s.F.local(s.p(x, base)); R = np.array([s.of(B, s.F.put(B, L)) for B in s.B]); b, o, _, up, out, fl, r, pk = (R.mean(0)+R.max(0))/2; h = b+3*o
        t = dict(hits=.03*min(h, 40)+.012*h, floor=.05*min(fl, 30)+.01*fl, rider=.01*r, out=12*max(out-.21, 0), high=8*max(up-.2, 0), skin=12*max(pk-.03, 0), far=1.6*float((((np.asarray(x)-x0)/WIDE)**2).mean())); return (sum(t.values()), {k: round(float(v), 2) for k, v in t.items() if v > .005}, R.max(0).round(3).tolist()) if why else sum(t.values())

    def fit(s, base, starts, n, seed=0):
        r = np.random.default_rng(seed); x0 = np.array([base[k] for k in FREE], float); f = lambda x: s.cost(x, base, x0); best = min(((f(x), x) for x in starts), key=lambda q: q[0]); step = .5
        for i in range(n):
            x = best[1]+r.normal(size=len(x0))*(r.random(len(x0)) < .4)*step*WIDE; x[1] = max(x[1], 26); c = f(x)
            if c < best[0]: best = c, x
            elif i % 20 == 19: step *= .85
        return best


def part(G, P, bones, cl, ts, A):
    """Between two resting folds the wings can brush each other or the body: swing both a little outwards there, softly, by the smallest amount that clears."""
    pt = wing_hits.parts(G); f = np.unique(np.linspace(0, len(ts)-1, min(len(ts), 32)).astype(int)); count = lambda X: np.array([sum(wing_hits.touch(pt, X[k] @ G.ibm, True)) for k in f]); h0 = h = count(A); best = A
    if h0.max() <= 8: return A
    w = np.interp(np.arange(len(ts)), f, (h0 > 3).astype(float)); m = len(w); w = np.maximum.reduce([np.roll(np.pad(w, m), j)[m:-m] for j in range(-4, 5)]); w = np.clip(gaussian_filter1d(w, 5, mode='nearest')*1.15, 0, 1); w *= np.clip(np.minimum(np.arange(m), np.arange(m)[::-1])/6, 0, 1)      # the ends stay in the shared fold
    best_ = lambda n: (n.max() > 5, n.sum()); dd = 0, ''
    for d, mode in [(d, m) for d in ((2, 4) if cl in ('walk', 'run', 'idle') else (3, 6, 9, 12, 16)) for m in ('tips out', 'wrists out', 'roll out')]:
        ax, s_ = {'tips out': ([0, 1., 0], 1), 'wrists out': ([0, 1., 0], -1), 'roll out': ([0, 0, 1.], 1)}[mode]
        X = A.copy()
        for q, sg in (('L', -1), ('R', 1)):
            own = [i for i in bones if P.n[i].endswith('_'+q)]; c = A[:, P.ix['wing_upperarm_'+q], :3, 3]
            for k in np.flatnonzero(w > 1e-3): R = np.eye(4); R[:3, :3] = rot(np.array(ax), s_*sg*d*w[k]); R[:3, 3] = c[k]-R[:3, :3] @ c[k]; X[k, own] = R @ X[k, own]
        n = count(X)
        if best_(n) < best_(h): best, h, dd = X, n, (d, mode)
        if n.max() <= 5: break
    if h.sum() > .7*h0.sum(): print('   not parted', cl, 'contacts stay', int(h0.max())); return A                       # not worth a visible swing
    print('   parted', cl, 'contacts', int(h0.max()), 'to', int(h.max()), 'with', *dd); return best


def apply(src, dst, **o):
    G = GlbRig(src); P = Poser(G); sp = pathlib.Path(dst).stem.replace('_game', ''); have = [k for k in KEYS if k in G.anims]; key = {k: P.clip(k, 0) for k in have}; go = [P.clip(c, float(t)) for c in ('walk', 'run') for t in np.linspace(0, G.duration(c), 4)[:3]]; go += [P.clip(c, f*float(G.duration(c))) for c, f in (('eat_headshake', .35), ('eat_headshake', .65), ('sit_down', .3)) if c in G.anims]; S = Raise(G, [key['idle'], *go]); g0 = P.H[P.ix['root'], 1]; S.floor = g0+.03*S.size      # bodies: heads that turn need room too
    young = 'hatchling' in sp; base = {**(HATCH if young else BASE), **o.get('idle', {})}; other = {**(BASE if young else CLIPS['dragon_a_adult:idle4'])}; S.fix = o.get('fix', {}); vec = lambda p: np.array([p[k] for k in FREE], float); sol = {}; n = int(o.get('n', 170))
    if o.get('exact'): sol['idle'] = base; S_ = None; x = None
    else: c, x = S.fit(base, [vec(base), vec(other), (vec(base)+vec(other))/2], n)
    if x is not None: sol['idle'] = S.p(x, base)
    say = lambda k: print('  ', k, {q: round(v, 1) for q, v in sol[k].items() if q in FREE}, *S.cost(vec(sol[k]), sol[k], vec(base), True), flush=True)
    print(sp, 'start', *S.cost(vec(base), base, vec(base), True)); say('idle'); S.floor = g0+.004*S.size
    for k, near_ in (('sit', ('sit_down', .8)), ('lie', ('lie_down', .8)), ('sleep', None)):
        if k not in have: sol[k] = sol['idle']; key[k] = key['idle']; continue
        S.B = [P.clip(k, f*float(G.duration(k))) for f in (0, .25, .5, .75)]+([P.clip(near_[0], near_[1]*float(G.duration(near_[0])))] if near_ and near_[0] in G.anims else []); b = {**sol['idle'], **o.get(k, {})}; x0 = vec(b); t = {'sit': 25, 'lie': 12, 'sleep': 12}[k]; tilt = x0.copy(); tilt[2:5] -= t; sol[k] = S.p(S.fit(b, [x0, tilt, tilt+(x0-tilt)/2], n//2)[1], b); say(k)
    loc = lambda M: {i: np.linalg.inv(M[P.par[i]]) @ M[i] for i in S.F.bones}; L0, L1 = [loc(key[k]) for k in KEYS], [S.F.local(sol[k]) for k in KEYS]
    rv, sh = {}, {}
    for i in S.F.bones:
        v = np.stack([Q.from_matrix(L0[k][i][:3, :3].T @ L1[k][i][:3, :3]).as_rotvec() for k in range(4)]); sh[i] = np.stack([L1[k][i][:3, 3]-L0[k][i][:3, 3] for k in range(4)])
        for k in (1, 2, 3):
            a = np.linalg.norm(v[k])
            if a > 1e-6 and np.linalg.norm(v[k]-2*np.pi*v[k]/a-v[k-1]) < np.linalg.norm(v[k]-v[k-1]): v[k] -= 2*np.pi*v[k]/a
        rv[i] = v
    g, b = read(src); b = bytearray(b); old = json.loads(json.dumps(next(a for a in g['animations'] if a['name'] == 'idle'))); old['name'] = 'idle_old'; g['animations'] = [a for a in g['animations'] if a['name'] not in ('idle2', 'idle3', 'idle4', 'idle_old')]; new = {}
    place = dict(upperarm=0, forearm=.3, hand=.55); ang = lambda R: np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1)-1)/2, -1, 1))); probe = [P.ix[f'{k}_{q}'] for q in 'LR' for k in ('wing_upperarm', 'wing_forearm', 'wing_hand', *(f'wing_finger_{f}_01' for f in range(1, S.F.k+1)))]; ba, bf, bt = base['breath']
    for an in g['animations']:
        cl = an['name']
        if cl in FT.FLIGHT: continue
        ch = {(q['target']['node'], q['target']['path']): q for q in an['channels']}; tin = an['samplers'][ch[G.joints[probe[0]], 'rotation']['sampler']]['input']; ts = G._cacc(tin).ravel(); M = np.stack([P.clip(cl, float(t)) for t in ts]); L = {i: np.linalg.inv(M[:, P.par[i]]) @ M[:, i] for i in S.F.bones}; w = np.ones(len(ts)); at = lambda i: np.zeros(len(ts))
        if cl in KEYS[1:]: at = lambda i, v=float(KEYS.index(cl)): np.full(len(ts), v)
        elif cl in ('sit_down', 'lie_down', 'wake'): N = round(ts[-1]*30); f = getattr(RC, cl); us = [f(float(np.clip(t*30+(-LEAD if cl == 'wake' else LEAD), 0, N)), N)[0] for t in ts]; at = lambda i: np.clip([u('wing', place.get(P.n[i].split('_')[1], 0 if P.n[i].startswith(('wing_scapula', 'wing_root')) else .9)) for u in us], 0, 3)
        elif cl != 'idle':
            c0 = {i: L0[0][i] for i in S.F.bones}
            if young: r_ = -1 if cl == 'land' else 0; c0 = {i: L[i][r_] for i in S.F.bones}      # the old hatchling clips each hold the wings a little differently: count motion from the clip's own closed frame
            far = np.mean([ang(np.einsum('ji,fjk->fik', c0[i][:3, :3], L[i][:, :3, :3])) for i in probe], 0)
            if far.max() > (3 if young and cl in ('takeoff', 'land') else 15): u = np.clip((far-1)/(.8*far.max()-1), 0, 1); w = 1-u*u*(3-2*u); m = 8; w = np.minimum.accumulate(w) if young and cl == 'takeoff' else np.minimum.accumulate(w[::-1])[::-1] if young and cl == 'land' else w; w = np.clip(gaussian_filter1d(np.pad(w, m, 'reflect', reflect_type='odd'), 2.5)[m:-m], 0, 1); print('   opens', cl, round(float(far.max())), 'deg, weight of the fold first/least/last', w[[0, w.argmin(), -1]].round(2))
        if young and cl not in KEYS+['sit_down', 'lie_down', 'wake']:                              # ... and play that motion on the shared fold, blending back to the old wing only where it opens
            for i in S.F.bones:
                T = L[i].copy(); D = Q.from_matrix(L0[0][i][:3, :3] @ c0[i][:3, :3].T @ T[:, :3, :3]); d = (Q.from_matrix(T[:, :3, :3]).inv()*D).as_rotvec(); L[i][:, :3, :3] = T[:, :3, :3] @ Q.from_rotvec(w[:, None]*d).as_matrix(); L[i][:, :3, 3] += w[:, None]*(L0[0][i][:3, 3]-c0[i][:3, 3])
        if cl == 'idle': L = {i: np.repeat(L0[0][i][None], len(ts), 0) for i in S.F.bones}
        A = M.copy(); ph = 2*np.pi*(ts-ts[0])/(ts[-1]-ts[0])
        for i in S.F.bones:
            v = at(i); k = np.minimum(v.astype(int), 2); f = (v-k)[:, None]; Z = np.tile(np.eye(4), (len(ts), 1, 1)); Z[:, :3, :3] = L[i][:, :3, :3] @ Q.from_rotvec(w[:, None]*(rv[i][k]*(1-f)+rv[i][k+1]*f)).as_matrix(); Z[:, :3, 3] = L[i][:, :3, 3]+w[:, None]*(sh[i][k]*(1-f)+sh[i][k+1]*f); n = P.n[i]
            if cl == 'idle':                                                   # one slow breath per loop: ribs lift the wing, the fan follows late, the tips last
                j = int(n[-4:-2]) if n.startswith('wing_finger') else 0; amp, lag = (ba, 0) if n.startswith('wing_upperarm') else (bf, .9+.15*int(n[12])) if j == 1 else (bt, 1+.6*j-.6+.15*int(n[12])) if j else (0, 0)
                if amp: Z[:, :3, :3] = Z[:, :3, :3] @ P.rest[i, :3, :3].T @ np.stack([rot(S.F.d[n[-1]][0], amp*(np.sin(q-lag)+np.sin(lag))) for q in ph]) @ P.rest[i, :3, :3]      # starts exactly in the shared fold
            A[:, i] = A[:, P.par[i]] @ Z
        A = part(G, P, S.F.bones, cl, ts, A)
        write_tracks(g, b, G, P, an, ch, tin, A, S.F.bones); new[cl] = ts, A
    g['animations'].insert(1+[a['name'] for a in g['animations']].index('idle'), old); g['asset']['extras'] = {**{k: v for k, v in g['asset'].get('extras', {}).items() if k not in ('idle2', 'idle3', 'idle4')}, 'strut_fold': sol}; pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True); write(dst, g, RC.compact(g, bytes(b), {}))
    H = Poser(GlbRig(dst)); wing = np.array([n.startswith('wing_') for n in P.n])
    for cl, (ts, A) in new.items(): B = np.stack([H.clip(cl, float(t)) for t in ts]); e = np.abs(B-A).max(); assert e < 3e-3, (cl, e); e = max(np.abs(B[k]-P.clip(cl, float(ts[k])))[~wing].max() for k in (0, len(ts)//2)); assert e < 2e-4, (cl, e)
    for cl in set(FT.FLIGHT) & set(G.anims): assert np.abs(H.clip(cl, .4)-P.clip(cl, .4)).max() < 2e-4, cl
    I = H.clip('idle', 0); q0 = P.par[P.ix['wing_scapula_L']] if 'wing_scapula_L' in P.ix else P.par[S.F.bones[0]]; print('   first/last frame of each clip against idle (biggest wing joint distance, % of the size):', {c: [round(float(np.linalg.norm((np.linalg.inv(X[q0]) @ X)[wing, :3, 3]-(np.linalg.inv(I[q0]) @ I)[wing, :3, 3], axis=1).max()/S.size*100), 1) for X in (H.clip(c, 0), H.clip(c, float(G.duration(c))))] for c in new})


from strut_rig import write_tracks
if __name__ == '__main__':
    o = {}
    for q in sys.argv[3:]:
        k, v = q.split('='); body, k = k.split('.') if '.' in k else ('idle', k)
        if k in ('n', 'exact'): o[k] = float(v)
        elif v.endswith('!'): o.setdefault('fix', {})[k] = float(v[:-1]); o.setdefault('idle', {})[k] = float(v[:-1])
        else: o.setdefault(body, {})[k] = float(v)
    apply(*sys.argv[1:3], **o)
