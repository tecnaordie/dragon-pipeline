"""Extra idle clips: body motion of `idle`, wings shut tight. `idle2` = low long fold, `idle3` = bird fold (arm back, forearm forward, short finger bundle back on the outside; the hand bone is scaled to half, a fold alone cannot shorten the fingers), `idle4` = raised Z fold (upper arm back and up, forearm forward and up, wrist = top of the wing, full size fingers fan back and down; right side a little different, deeper breath). Clip data only, every other clip stays byte for byte.
Fold: wrist low beside the shoulder, every finger segment gets its own angle in the wing plane (so differently curved fingers lie parallel and point back), membrane bones hang down a little.
usage: py idle2.py <in_game.glb> <out_game.glb> [idle2|idle3|idle4]      checks itself: old clips and meshes untouched, body = idle, loop closed"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fold_tight import *
# degrees. a upper arm above the back direction, e angle left at the elbow, g1..g3 finger segments of the top finger below the back direction, d1..d3 each next finger lower by this,
# y tips outwards, l lower edge outwards, h hand turned in, w wrist out; sag = drop of the membrane between the fingers, share of the size
NIGHT = dict(a=-11, e=14.5, g1=-10.5, g2=8.3, g3=22.7, d1=7.4, d2=4.2, d3=2, y=2.3, l=8.7, h=6, w=20, sag=.017)
# k size of the hand with all fingers, m1 size of the inner membrane bones, right = added on the right side, breath = degrees up and down of upper arm, finger roots, finger ends
CLIPS = dict(idle2=NIGHT, idle3=dict(a=0, e=8, g1=5, g2=15, g3=28, d1=8, d2=4, d3=-2, y=-7, l=-14, h=-9, w=13, sag=0, k=.5, m1=.5),
             idle4=dict(a=38, e=55, g1=0, g2=31, g3=46, d1=9, d2=0, d3=-4, y=1, l=-2, h=5, w=6, sag=0, right=dict(a=-3, e=3, g2=3, g3=4), breath=(1.5, 1, 1)))
# other bodies, <species>:<clip>. dragon_a: forearm 1.8x the upper arm, so the wrist stays low (under the jaw) and the elbow stands out
CLIPS['dragon_a_adult:idle4'] = dict(a=28, e=37.7, g1=-2, g2=23.6, g3=43.8, d1=6.5, d2=-.3, d3=-2, y=22.6, l=-10, h=19.2, w=19.8, sag=0, right=dict(a=-4, e=2.3, g2=2, g3=3), breath=(1.5, 1, 1))


class Shut(Tight):
    def __init__(s, P):
        super().__init__(P); m = next(v for k, v in P.G.meshes.items() if k.endswith('_Proxy')); dom = m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]; s.rho = {}; s.size = float(np.ptp(m['P'], axis=0).max())
        for q in 'LR':
            n0 = s.d[q][0]; fo = P.H[P.ix['wing_hand_'+q]]-P.H[P.ix['wing_forearm_'+q]]
            for f in range(1, s.k+1):
                i = [P.ix[f'wing_finger_{f}_0{j}_{q}'] for j in (1, 2, 3)]; tip = m['P'][dom == i[2]]; tip = tip[np.linalg.norm(tip-P.H[i[2]], axis=1).argmax()]; tip = np.array(P.G.g['asset'].get('extras', {}).get('strut_tips', {}).get(f'{f}{q}', tip)); pts = [P.H[i[0]], P.H[i[1]], P.H[i[2]], tip]
                s.rho[q, f] = [np.degrees(np.arctan2(n0 @ np.cross(-fo, v), -fo @ v-(fo @ n0)*-(v @ n0))) for v in np.diff(pts, axis=0)]

    def world(s, p0):
        P = s.P; aim, turn = {}, {}
        for q, m in (('L', 1), ('R', -1)):
            p = p0 if q == 'L' else {**p0, **{k: p0[k]+v for k, v in p0.get('right', {}).items()}}; n0, e0, phi, up = s.d[q]; psi, lam, r = np.radians([p['y'], p['l'], p['a']]); b = np.array([m*np.sin(psi), 0, -np.cos(psi)]); T = np.array([-m*np.sin(lam), np.cos(lam), 0]); T = unit(T-b*(T @ b)); d = np.cos(r)*b+np.sin(r)*T
            sg = np.sign(phi[np.abs(phi).argmax()]); rank = np.argsort(np.argsort(-np.abs(phi)))                       # 0 = top finger
            cc = np.cross(b, T)*s.sign(q); A0 = frame(d, cc) @ frame(up, n0).T; turn['wing_forearm_'+q] = A0.T @ rot(T, m*p['w']) @ A0 @ rot(n0, e0-np.sign(e0)*p['e']); A = A0 @ turn['wing_forearm_'+q]; aim['wing_upperarm_'+q] = ('wing_forearm_'+q, d, n0, cc)
            D = np.array([[sg*(p['e']-p['a']-p[f'g{j}']-rank[f]*p[f'd{j}'])-s.rho[q, f+1][j-1] for j in (1, 2, 3)] for f in range(s.k)]); D = (D+180) % 360-180; hand = D[rank == 0][0, 0]
            turn['wing_hand_'+q] = A.T @ rot(T, m*(p['h']-p['w'])) @ A @ rot(n0, hand)
            for f in range(s.k):
                for j, t in enumerate(np.diff(np.r_[hand, D[f]])): turn[f'wing_finger_{f+1}_0{j+1}_{q}'] = rot(n0, t)
        return P.solve(turn, aim, ())

    def put2(s, B, p, L=None):
        """the fold on a posed body, membranes hanging"""
        W = s.put(B, L or s.local(p))
        for i, n in enumerate(s.P.n):
            if n.startswith('wing_membrane'): W[i, 1, 3] -= p['sag']*s.size*(1.5 if '_02_' in n else .7)
        return W


def apply(src, dst, name='idle2'):
    p = CLIPS.get(pathlib.Path(src).stem.replace('_game', ':')+name, CLIPS[name])
    G = GlbRig(src); P = Poser(G); F = Shut(P); assert name not in G.anims; g, b = read(src); b = bytearray(b); L = F.local(p); ba, bf, bt = p.get('breath', (.7, .5, 0)); small = {**{P.ix['wing_hand_'+q]: p.get('k', 1) for q in 'LR'}, **{i: p.get('m1', 1) for i, n in enumerate(P.n) if n.startswith('wing_membrane_1_')}}; n_old = len(b); old = json.dumps(g['animations'])
    an = json.loads(json.dumps(next(a for a in g['animations'] if a['name'] == 'idle'))); an['name'] = name; ch = {(q['target']['node'], q['target']['path']): q for q in an['channels']}
    tin = an['samplers'][ch[G.joints[P.ix['wing_upperarm_L']], 'rotation']['sampler']]['input']; ts = G._cacc(tin).ravel(); u = 2*np.pi*(ts-ts[0])/(ts[-1]-ts[0]); A = []
    for t, k in zip(ts, u):                                                    # one slow breath per loop: ribs lift the wing, the fan follows late, the skin last
        l = {i: M.copy() for i, M in L.items()}
        for q, m in (('L', 1), ('R', -1)):
            for f in (1, 2, 3, 4)[:F.k]:
                i = P.ix[f'wing_finger_{f}_01_{q}']; l[i][:3, :3] = l[i][:3, :3] @ (P.rest[i, :3, :3].T @ rot(F.d[q][0], bf*np.sin(k-.9-.15*f)) @ P.rest[i, :3, :3])
                for j, i in enumerate((P.ix[f'wing_finger_{f}_02_{q}'], P.ix[f'wing_finger_{f}_03_{q}']) if bt else ()): l[i][:3, :3] = l[i][:3, :3] @ (P.rest[i, :3, :3].T @ rot(F.d[q][0], bt*np.sin(k-1.6-.6*j-.15*f)) @ P.rest[i, :3, :3])
            i = P.ix['wing_upperarm_'+q]; l[i][:3, :3] = l[i][:3, :3] @ (P.rest[i, :3, :3].T @ rot(F.d[q][0], ba*np.sin(k)) @ P.rest[i, :3, :3])
        for i, k_ in small.items(): l[i][:3, :3] = l[i][:3, :3]*k_
        A.append(F.put2(P.clip('idle', float(t)), {**p, 'sag': p['sag']*(1+.15*np.sin(k-1.4))}, l))
    A = np.stack(A); A[-1] = A[0] if np.abs(P.clip('idle', float(ts[-1]))-P.clip('idle', float(ts[0]))).max() < 1e-4 else A[-1]
    for i in F.bones:
        Z = np.linalg.inv(A[:, P.par[i]]) @ A[:, i]; sc = np.linalg.norm(Z[:, :3, :3], axis=1); Z[:, :3, :3] /= sc[:, None]; q = Q.from_matrix(Z[:, :3, :3]).as_quat(); n = G.joints[i]
        for j in range(1, len(q)): q[j] *= -1 if q[j] @ q[j-1] < 0 else 1
        for path, v, ty in (('rotation', q, 'VEC4'), ('translation', Z[:, :3, 3], 'VEC3'), ('scale', sc, 'VEC3')):
            if path == 'translation' and (n, path) not in ch and np.abs(v-P_rest(G, n)).max() < 1e-6: continue
            if path == 'scale' and (n, path) not in ch and np.abs(v-1).max() < 1e-5: continue
            an['samplers'].append(dict(input=tin, output=add_acc(g, b, v.astype(np.float32), 5126, ty), interpolation='LINEAR')); s = len(an['samplers'])-1
            if (n, path) in ch: ch[n, path]['sampler'] = s
            else: an['channels'].append(dict(sampler=s, target=dict(node=n, path=path)))
    used = sorted({c['sampler'] for c in an['channels']}); an['samplers'] = [an['samplers'][k] for k in used]; [c.update(sampler=used.index(c['sampler'])) for c in an['channels']]
    k = max(i for i, a in enumerate(g['animations']) if a['name'] in ('idle', 'idle2', 'idle3')); g['animations'].insert(k+1, an); g['asset']['extras'] = {**g['asset'].get('extras', {}), name: p}; pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True); write(dst, g, bytes(b))
    g2, b2 = read(dst); assert bytes(b2[:n_old]) == bytes(b[:n_old]) and json.dumps([a for a in g2['animations'] if a['name'] != name]) == old, 'an old clip changed'
    H = Poser(GlbRig(dst)); wing = np.array([n.startswith('wing_') for n in P.n]); at = lambda R, c, t: R.clip(c, float(t))
    for t, M in zip(ts, A): W = at(H, name, t); assert np.abs(W-M).max() < 3e-3 and np.abs((W-at(P, 'idle', t))[~wing]).max() < 1e-4, t
    print(name, round(float(ts[-1]), 3), 's, loop gap', float(np.abs(at(H, name, ts[-1])-at(H, name, ts[0])).max().round(6)), 'biggest wing step per frame', float((np.linalg.norm(np.diff(A[:, wing][:, :, :3, 3], axis=0), axis=2).max()/F.size*100).round(3)), '%')


if __name__ == '__main__': apply(*sys.argv[1:4])
